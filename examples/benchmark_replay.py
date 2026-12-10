#!/Users/yusong/miniforge3/bin/python
"""Run paired Rayleigh PSO routes and a frozen, disjoint validation route."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import re
from time import perf_counter

import numpy as np
import torch

from rayleigh_pso.forward import GuidedForward, PhysicalForward, REPLAY_MODES
from rayleigh_pso.inversion import Observation, invert, write_json
from rayleigh_pso.models import BOUNDS, DEFAULT_PRIOR, N_PARAMETERS, full_layers, shen
from rayleigh_pso.native import DEFAULT_NATIVE_DIR


def load_sites(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    sites = {}
    for record in records:
        name, seed = record["site"], record["seed"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in sites:
            raise ValueError("site IDs must be safe and unique")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("every site must have an explicit nonnegative seed")
        source = path.parent / record["input"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if record.get("sha256", digest) != digest:
            raise ValueError(f"observation checksum differs for {name}")
        sites[name] = dict(seed=seed, obs=Observation.load(source), sha256=digest)
    if not sites or len({site["seed"] for site in sites.values()}) != len(sites):
        raise ValueError("a nonempty manifest with distinct site seeds is required")
    return sites


def solve_cell(solver, record, directory, args, *, stage, mode, site, seed, started=None):
    if started is None:
        started = perf_counter()
    result = invert(solver, record["obs"], output=directory, particles=args.particles, iterations=args.iterations,
                    seed=seed)
    total_wall = perf_counter() - started
    trace, summary = result.trajectory, result.summary
    stats = dict(stage=stage, mode=mode, site=site, seed=seed, controls_sha256=summary["controls_sha256"],
                 first_evaluations=int(trace["local_evaluations"][0]),
                 first10_evaluations=int(trace["local_evaluations"][:10].sum()),
                 total_evaluations=summary["equation_evaluations"], global_window_slots=summary["global_window_slots"],
                 first_fallback_slots=int(trace["fallback_slots"][0]), fallback_slots=summary["fallback_slots"],
                 window_slots=summary["window_slots"], first10_s=float(trace["elapsed_s"][min(9, args.iterations - 1)]),
                 training_s=summary["training_s"], solve_s=summary["wall_s"], end_to_end_s=total_wall,
                 best_wrms=summary["best_wrms"], final_valid_models=int(trace["valid_models"][-1]))
    write_json(directory / "metrics.json", stats)
    print(f"{stage} {site} {mode} first={stats['first_evaluations']} "
          f"early={stats['first10_evaluations']} wall={total_wall:.3f}s", flush=True)
    return stats


def online_route(stage, names, sites, options, args):
    solvers = {mode: GuidedForward(**options, replay=mode, seed=args.guide_seed) for mode in REPLAY_MODES}
    rows = []
    for index, name in enumerate(names):
        order = REPLAY_MODES[index % len(REPLAY_MODES):] + REPLAY_MODES[:index % len(REPLAY_MODES)]
        for mode in order:
            record = sites[name]
            directory = args.output / stage / mode / name
            rows.append(solve_cell(solvers[mode], record, directory, args, stage=stage, mode=mode, site=name,
                                   seed=record["seed"]))
    return rows


def frozen_route(holdout, training, sites, options, args):
    checkpoints = {mode: args.output / "blind-train" / mode / training[-1] / "guide_after.pt"
                   for mode in REPLAY_MODES}
    rows = []
    for index, name in enumerate(holdout):
        order = REPLAY_MODES[index % len(REPLAY_MODES):] + REPLAY_MODES[:index % len(REPLAY_MODES)]
        for mode in order:
            started = perf_counter()
            solver = GuidedForward(**options, checkpoint=checkpoints[mode], frozen=True)
            rows.append(solve_cell(solver, sites[name], args.output / "holdout" / mode / name, args,
                                   stage="holdout", mode=mode, site=name,
                                   seed=sites[name]["seed"] + args.holdout_seed_offset, started=started))
    return rows


def physical_audit(sites, options, args):
    first = next(iter(sites))
    solver = GuidedForward(**options, replay="both", seed=args.guide_seed)
    directory = args.output / "bootstrap"
    invert(solver, sites[first]["obs"], particles=args.particles, iterations=args.iterations,
           seed=sites[first]["seed"], output=directory)
    audit = GuidedForward(**options, checkpoint=directory / "guide_after.pt", frozen=True)
    rng = np.random.default_rng(596613)
    if args.prior == shen.PRIOR:
        cases = {"wide": shen.initial_positions(rng, 4096)}
        near = shen.initial_positions(rng, 512)
    else:
        with np.load(Path(__file__).with_name("reference_curves.npz"), allow_pickle=False) as ref:
            examples = dict(zip(ref["cases"], ref["theta"]))
        cases = {"wide": rng.random((4096, N_PARAMETERS))}
        for case in ("lvz", "soft"):
            cases[case] = np.clip(examples[case] + rng.normal(0., .08, (512, N_PARAMETERS)), 0., 1.)
        near = rng.random((512, N_PARAMETERS))
        near[:, 8:12] = .65 + .35 * near[:, 8:12]
    near[:, -1] *= .12
    cases["near_cutoff"] = near

    physical = PhysicalForward(**{
        key: options[key] for key in ("periods", "backend", "workers", "native_dir", "cuda_threads", "prior")
    })
    table, samples = {}, {}
    for name, theta in cases.items():
        audit.reset_history()
        ref = physical.solve(full_layers(theta, args.prior))
        guided = audit.solve(theta)
        common = ref["valid"] & guided["valid"]
        delta = np.abs(guided["c"] - ref["c"])
        wrong = common & (delta > 3e-6 + 2e-6 * np.abs(ref["c"]))
        mismatch = guided["valid"] != ref["valid"]
        table[name] = dict(models=len(theta), wrong_slots=int(wrong.sum()), validity_mismatch=int(mismatch.sum()),
                           common_missing=int((~guided["valid"] & ~ref["valid"]).sum()),
                           max_delta_km_s=float(delta[common].max(initial=0.)),
                           unhinted_evaluations=ref["n_eval"], guided_evaluations=guided["n_eval"],
                           fallback_slots=guided["fallback_slots"], global_window_slots=guided["global_window_slots"])
        samples.update({f"{name}_{key}": value for key, value in
                        (("theta", theta), ("unhinted", ref["c"]), ("guided", guided["c"]), ("bad", wrong | mismatch))})
        print(name, table[name], flush=True)
    np.savez_compressed(args.output / "physical-audit.npz", **samples)
    write_json(args.output / "physical-audit.json", table)
    if any(row["wrong_slots"] or row["validity_mismatch"] or not row["global_window_slots"] for row in table.values()):
        raise RuntimeError("physical audit did not pass; see physical-audit.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="ordered site, input, seed and optional SHA256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("all", "route", "blind", "audit"), default="all")
    parser.add_argument("--holdout", nargs="+", default=[])
    parser.add_argument("--blind-train-count", type=int, default=12)
    parser.add_argument("--holdout-seed-offset", type=int, default=1000000)
    parser.add_argument("--route-limit", type=int)
    parser.add_argument("--particles", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--training-policy", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--guide-seed", type=int, default=2025)
    parser.add_argument("--prior", choices=BOUNDS, default=DEFAULT_PRIOR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cuda-threads", type=int, default=16)
    parser.add_argument("--native-dir", type=Path, default=DEFAULT_NATIVE_DIR)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    sites = load_sites(args.manifest)
    holdout = list(dict.fromkeys(args.holdout))
    training = sorted(set(sites) - set(holdout), key=lambda name: sites[name]["seed"])[:args.blind_train_count]
    if args.phase in ("all", "blind") and (not holdout or not set(holdout) <= sites.keys()
                                           or args.blind_train_count < 1 or not training):
        parser.error("frozen evaluation needs known holdout sites and a nonempty disjoint training route")
    if set(record["seed"] for record in sites.values()) & {
            sites[name]["seed"] + args.holdout_seed_offset for name in holdout if name in sites}:
        parser.error("holdout seeds must be independent of route seeds")
    if args.route_limit is not None and args.route_limit < 1:
        parser.error("route limit must be positive")
    if args.phase in ("all", "blind"):
        period_source = (sites[name]["obs"].periods for name in training)
    else:
        period_source = (record["obs"].periods for record in sites.values())
    periods = np.unique(np.concatenate(list(period_source)))
    if any(not np.isin(record["obs"].periods, periods).all() for record in sites.values()):
        parser.error("the training sites must cover the configured period grid")
    options = dict(periods=periods, prior=args.prior, workers=args.workers, backend=args.backend,
                   cuda_threads=args.cuda_threads, native_dir=args.native_dir, training_policy=args.training_policy)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", dict(host=platform.node(), platform=platform.platform(),
               numpy=np.__version__, torch=torch.__version__, periods=periods.tolist(),
               manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
               sites={name: dict(seed=record["seed"], sha256=record["sha256"]) for name, record in sites.items()},
               route=list(sites)[:args.route_limit], blind_train=training, holdout=holdout,
               arguments={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}))

    if args.phase == "audit":
        physical_audit(sites, options, args)
        return
    metrics = []
    if args.phase in ("all", "route"):
        metrics.extend(online_route("route", list(sites)[:args.route_limit], sites, options, args))
    if args.phase in ("all", "blind"):
        metrics.extend(online_route("blind-train", training, sites, options, args))
        metrics.extend(frozen_route(holdout, training, sites, options, args))
    with (args.output / "metrics.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)


if __name__ == "__main__":
    main()
