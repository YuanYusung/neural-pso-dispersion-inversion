#!/Users/yusong/miniforge3/bin/python
"""Benchmark independent restart batches and re-evaluate every winner on a reference CPU build."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rayleigh_pso.forward import GuidedForward, PackedGroupVelocity, PhysicalForward
from rayleigh_pso.inversion import JointObservation, Observation, invert_batch, joint_wrms, measurement_columns
from rayleigh_pso.models import full_layers, shen


def make_solver(obs, seed, options, control):
    """Keep the same root-search kernels while removing selected learned predictions."""
    if control == "both":
        return GuidedForward.from_observation(obs, seed=seed, replay="both", **options)
    if control == "local":
        return GuidedForward.from_observation(obs, seed=seed, replay="local", **options)
    # No neural inference on the GPU for the two non-neural controls.
    shared = dict(options, seed=seed, cuda_guide=False)
    if control == "depth":
        return GuidedForward.from_observation(obs, frozen=True, replay="off", **shared)
    if __package__:
        from .benchmark_fixed_trajectories import calibration_control
    else:
        from benchmark_fixed_trajectories import calibration_control
    return calibration_control(obs.periods, dict(shared, group_periods=obs.group_periods))


def verify(theta, obs, bounds, native_dir, workers):
    if not shen.admissible(theta, bounds).all():
        raise RuntimeError("winner outside the regional prior")
    opts = dict(prior=shen.PRIOR, native_dir=native_dir, workers=workers)
    materials = full_layers(theta, shen.PRIOR, bounds=bounds)
    phase = PhysicalForward(obs.periods, **opts).solve(materials)
    group = PackedGroupVelocity(obs.group_periods, polish=False, analytic=False, **opts).solve(
        materials, phase["c"][:, measurement_columns(obs.periods, obs.group)])
    cols = measurement_columns(obs.periods, obs.phase)
    score = joint_wrms(phase["c"][:, cols], phase["valid"][:, cols],
                       group["u"], group["group_valid"], obs)[0]
    if not np.isfinite(score).all():
        raise RuntimeError("unresolved reference curve")
    return score


def benchmark(args, row):
    obs = JointObservation(*(Observation(*np.array(row[key], dtype=float).T) for key in ("phase", "group")))
    bounds = shen.regional_bounds(row["parameter_bounds"])
    cuda = args.backend == "cuda"
    options = dict(native_dir=args.native_dir, backend=args.backend, prior=shen.PRIOR, bounds=bounds,
                   workers=args.workers, cuda_threads=32, cpu_group_analytic=args.cpu_group_analytic,
                   cuda_group_analytic=args.cuda_group_analytic)
    if args.cuda_preview:
        options["cuda_preview"] = True
    start_seed = row["seed_start"]
    seeds = np.arange(start_seed, start_seed + args.restarts)
    chunks = [part.tolist() for part in np.array_split(seeds, args.streams)]
    # Initialize serially because torch's RNG context is shared across threads.
    warm = make_solver(obs, start_seed, options, args.guide_control)
    invert_batch(warm, obs, [start_seed], particles=100, iterations=5)
    del warm
    solvers = [make_solver(obs, part[0], options, args.guide_control) for part in chunks]
    if cuda:
        torch.cuda.synchronize()
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []

    def lane(index):
        if len(cpus) >= args.workers * args.streams:
            os.sched_setaffinity(0, cpus[index*args.workers:(index+1)*args.workers])
        torch.init_num_threads()
        runs, models = [], []
        with torch.cuda.stream(torch.cuda.Stream()) if cuda else nullcontext():
            for i in range(0, len(chunks[index]), args.batch):
                selection = chunks[index][i:i+args.batch]
                result = invert_batch(solvers[index], obs, selection, particles=100, iterations=100)
                runs.append(result.summary)
                models.append(result.trajectory["best_theta"][-1])
        return runs, np.concatenate(models)

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=args.streams) as pool:
        lanes = list(pool.map(lane, range(args.streams)))
    wall = perf_counter() - started
    runs = [r for summaries, _ in lanes for r in summaries]
    theta = np.concatenate([winners for _, winners in lanes])
    controls = [digest for r in runs for digest in r["controls_sha256"]]
    costs = np.concatenate([r["best_wrms"] for r in runs])
    scores = verify(theta, obs, bounds, args.reference_dir, args.workers)
    audited_wall = perf_counter() - started
    total = sum(r["equation_evaluations"] for r in runs)
    group = sum(r["group_evaluations"] for r in runs)
    if any(r["scan_evaluations"] + r["refine_evaluations"] + r["group_evaluations"]
           != r["equation_evaluations"] for r in runs):
        raise RuntimeError("inconsistent work counts")
    summary = dict(site=row["site"], device=torch.cuda.get_device_name() if cuda else "cpu",
                   torch=torch.__version__, cpus=cpus, models=len(seeds)*10000, wall_s=wall,
                   audited_wall_s=audited_wall, models_per_s=len(seeds)*10000/wall,
                   training_s=sum(r["training_s"] for r in runs),
                   equation_evaluations=total, phase_evaluations=total-group, group_evaluations=group,
                   group_failed_slots=sum(r["group_failed_slots"] for r in runs),
                   wrms_min=float(scores.min()), wrms_median=float(np.median(scores)),
                   max_search_score_error=float(np.max(np.abs(costs-scores))))
    for key in ("optimizer_steps", "fit_models", "global_optimizer_steps", "gpu_rejected_evaluations",
                "gpu_seed_evaluations", "preview_evaluations", "preview_retained_slots"):
        summary[key] = sum(r["training"].get(key, 0) for r in runs)
    print(json.dumps(summary), flush=True)
    dest = args.output / row["site"]
    np.savez_compressed(str(dest) + ".npz",
                        seeds=seeds, controls_sha256=controls, theta=theta, search=costs, reference=scores)
    details = dict(summary=summary, options=vars(args), runs=runs)
    Path(str(dest) + ".json").write_text(json.dumps(details, indent=2, default=str, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--sites", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-group-analytic", action=argparse.BooleanOptionalAction)
    parser.add_argument("--cuda-group-analytic", action=argparse.BooleanOptionalAction)
    parser.add_argument("--cuda-preview", action="store_true")
    parser.add_argument("--training-policy", choices=("efficient",), help=argparse.SUPPRESS)
    parser.add_argument("--guide-control", default="both", choices=("both", "local", "calibrated", "depth"),
                        help="compare both guides, local only, calibration with RLS, or the depth prior alone")
    parser.add_argument("--restarts", default=100, type=int)
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--streams", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    if min(args.batch, args.streams, args.workers) < 1 or args.restarts < args.streams:
        parser.error("use positive sizes and at least one restart per stream")
    if args.backend != "cuda" and (args.cuda_preview or args.cuda_group_analytic):
        parser.error("CUDA options require --backend cuda")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    grid = {r["site"]: r for r in json.loads(args.grid.read_text())["sites"]}
    if len(args.sites) != len(set(args.sites)) or any(s not in grid or Path(s).name != s for s in args.sites):
        parser.error("use distinct site names from the grid")
    args.output.mkdir(parents=True, exist_ok=False)
    for site in args.sites:
        benchmark(args, grid[site])


if __name__ == "__main__":
    main()
