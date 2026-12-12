#!/Users/yusong/miniforge3/bin/python
"""Compare NN and disba phase roots with packed group velocity on a Shen grid node."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from rayleigh_pso.disba_forward import DisbaGroupForward
from rayleigh_pso.forward import GuidedForward, PackedGroupVelocity, PhysicalForward
from rayleigh_pso.inversion import (JointObservation, Observation, invert, joint_wrms,
                                    measurement_columns, write_json)
from rayleigh_pso.models import full_layers, shen


TIME_FIELDS = ("wall_s", "layer_s", "phase_s", "group_s", "guide_s", "training_s", "other_s")


def load_observation(path):
    with np.load(path, allow_pickle=False) as data:
        phase = Observation(data["phase_periods"], data["phase_observed"], data["phase_sigma"])
        group = Observation(data["group_periods"], data["group_observed"], data["group_sigma"])
    return JointObservation(phase, group)


def costs(result, obs):
    columns = measurement_columns(obs.periods, obs.phase)
    return joint_wrms(result["c"][:, columns], result["valid"][:, columns],
                      result["u"], result["group_valid"], obs)


def validate_physics(obs, options, disba, theta):
    """Check the variable-layer packed solve and Richardson reference against stock phase roots."""
    models = full_layers(theta, shen.PRIOR)
    packed = PhysicalForward(obs.periods, **options).solve(models)
    group = PackedGroupVelocity(obs.group_periods, polish=False, analytic=False, **options)
    columns = measurement_columns(obs.periods, obs.group)
    packed.update(group.solve(models, packed["c"][:, columns]))
    reference = disba.solve(theta)
    report = {}
    for key, mask in (("c", "valid"), ("u", "group_valid")):
        common = packed[mask] & reference[mask]
        if not common.any():
            raise RuntimeError(f"no common valid {key} roots")
        error = np.abs(packed[key][common] - reference[key][common])
        report[key] = dict(common=int(common.sum()), rms_km_s=float(np.sqrt(np.mean(error**2))),
                           max_km_s=float(error.max()), status_disagreements=int(
                               np.count_nonzero(packed[mask] != reference[mask])))
    return report


def sweep(method, solver, obs, seeds, args, partial):
    rows, winners = [], []
    previous_weights = None
    for index, seed in enumerate(seeds, 1):
        result = invert(solver, obs, particles=args.particles, iterations=args.iterations, seed=seed)
        s = result.summary
        if index > 1 and s["weights_before"] != previous_weights:
            raise RuntimeError("Local Guide did not inherit the previous run's trained weights")
        previous_weights = s["weights_after"]
        winners.append(result.trajectory["best_theta"][-1])
        rows.append(dict(method=method, restart=index, seed=seed, models=s["models"],
                         joint_wrms_pso=s["best_wrms"], phase_wrms_pso=s["best_phase_wrms"],
                         group_wrms_pso=s["best_group_wrms"], wall_s=s["wall_s"], layer_s=s["layer_s"],
                         phase_s=s["wall_breakdown_s"]["phase_wall_s"], group_s=s["wall_breakdown_s"]["group_wall_s"],
                         guide_s=s["wall_breakdown_s"]["guide_s"] + s["wall_breakdown_s"]["feedback_s"],
                         training_s=s["training_s"], other_s=sum(s["wall_breakdown_s"][k] for k in
                                                               ("setup_s", "fitness_s", "move_s", "other_s")),
                         phase_equations=(s["equation_evaluations"] - s["group_evaluations"]
                                          if method == "nn" else None),
                         group_equations=s["group_evaluations"], group_failed_slots=s["group_failed_slots"],
                         minimum_valid_models=int(result.trajectory["valid_models"].min()),
                         controls_sha256=s["controls_sha256"], weights_before=s["weights_before"],
                         weights_after=s["weights_after"], optimizer_steps=s["optimizer_steps_total"],
                         global_steps=s["transfer"].get("global_steps", 0)))
        with partial.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(row=rows[-1], theta=winners[-1].tolist())) + "\n")
        if index == 1 or index == len(seeds) or index % 10 == 0:
            print(f"{method:5s} {index:3d}/{len(seeds)}   WRMS {s['best_wrms']:.6f}   "
                  f"{sum(row['wall_s'] for row in rows):.2f} s cumulative", flush=True)
    return rows, np.stack(winners)


def rescore(rows, models, obs, disba):
    result = disba.solve(models)
    joint, phase, group = costs(result, obs)
    if not np.isfinite(joint).all():
        raise RuntimeError("stock disba could not score all of the retained PSO winners")
    for row, j, c, u in zip(rows, joint, phase, group):
        row.update(joint_wrms=float(j), phase_wrms=float(c), group_wrms=float(u))
    return dict(theta=models, joint=joint, phase=phase, group=group,
                c=result["c"][:, measurement_columns(obs.periods, obs.phase)], u=result["u"])


def cohort_summary(rows, scores):
    order = np.argsort(scores["joint"], kind="stable")
    rank = (len(order) + 1) // 2
    timings = {key: sum(row[key] for row in rows) for key in TIME_FIELDS}
    best, selected = rows[order[0]], rows[order[rank - 1]]
    return dict(restarts=len(rows), models=sum(row["models"] for row in rows), timing_s=timings,
                selected_rank=rank, selected_row=int(order[rank - 1]), selected_seed=selected["seed"],
                selected_wrms={key: selected[f"{key}_wrms"] for key in ("joint", "phase", "group")},
                best_seed=best["seed"], best_wrms=best["joint_wrms"],
                phase_equations=(sum(row["phase_equations"] for row in rows) if rows[0]["method"] == "nn" else None),
                group_equations=sum(row["group_equations"] for row in rows),
                group_failed_slots=sum(row["group_failed_slots"] for row in rows),
                optimizer_steps=rows[-1]["optimizer_steps"], global_steps=rows[-1]["global_steps"])


def run(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    obs = load_observation(args.input)
    options = dict(workers=args.workers, native_dir=args.native_dir, prior=shen.PRIOR)
    args.output.mkdir(parents=True, exist_ok=False)
    partial = args.output / "progress.jsonl"
    guided = GuidedForward.from_observation(obs, **options, seed=args.seed, replay="both")
    probe = shen.initial_positions(np.random.default_rng(89761), 64)
    with DisbaGroupForward(obs.periods, obs.group_periods, **options) as disba:
        started = perf_counter()
        validation = validate_physics(obs, options, disba, probe)
        validation["seconds_including_warmup"] = perf_counter() - started
        print(json.dumps(validation), flush=True)
        nn_rows, nn_models = sweep("nn", guided, obs, range(args.seed, args.seed + args.nn), args, partial)
        guided.save_checkpoint(args.output / "guide_after.pt")
        disba_rows, disba_models = sweep("disba", disba, obs, range(args.seed, args.seed + args.disba), args, partial)
        for a, b in zip(nn_rows, disba_rows):
            if a["controls_sha256"] != b["controls_sha256"]:
                raise RuntimeError("paired swarm initializations or PSO random draws differ")
        nn = rescore(nn_rows, nn_models, obs, disba)
        baseline = rescore(disba_rows, disba_models, obs, disba)
        records = nn_rows + disba_rows
        with (args.output / "per-run.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        np.savez_compressed(args.output / "winners.npz", **{f"{kind}_{key}": value
                            for kind, data in (("nn", nn), ("disba", baseline)) for key, value in data.items()})
        summary = dict(particles=args.particles, iterations=args.iterations, workers=args.workers,
                       cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                       host=platform.node(), platform=platform.platform(), observation=obs.fingerprint(),
                       periods=dict(phase=obs.phase.periods.tolist(), group=obs.group.periods.tolist()),
                       parameter_names=shen.PARAMETERS, prior_bounds=shen.BOUNDS.tolist(),
                       screening=validation, stock_disba=disba.transfer_status(), kernel_sha256=guided.kernel_sha256,
                       cohorts=dict(nn=cohort_summary(nn_rows, nn), disba=cohort_summary(disba_rows, baseline)))
        write_json(args.output / "comparison.json", summary)
        print(json.dumps(summary["cohorts"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--native-dir", type=Path, default=Path("build/native"))
    parser.add_argument("--seed", type=int, default=2068)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--particles", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--nn", type=int, default=100)
    parser.add_argument("--disba", type=int, default=10)
    args = parser.parse_args()
    if min(args.nn, args.disba) < 1:
        parser.error("each cohort needs at least one restart")
    run(args)
