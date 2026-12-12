#!/Users/yusong/miniforge3/bin/python
"""Replay real PSO particle trajectories to isolate the cost of guided phase root searches."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rayleigh_pso.forward import GuidedForward, PhysicalForward
from rayleigh_pso.inversion import JointObservation, Observation, invert
from rayleigh_pso.models import full_layers, shen


def record(solver, observation, seed, particles, iterations):
    batches = []
    solve = solver.solve

    def capture(theta):
        batches.append(theta.copy())
        return solve(theta)

    solver.solve = capture
    try:
        result = invert(solver, observation, seed=seed, particles=particles, iterations=iterations)
    finally:
        solver.solve = solve
    return np.stack(batches), result.summary["controls_sha256"]


def replay(solver, batches, *, reference=None, bounds=None):
    """Time an entire trajectory, excluding comparison with the reference curves."""
    physical = reference is None
    if not physical:
        solver.reset_history(iterations=len(batches))
    start = perf_counter()
    if physical:
        solved = [solver.solve(full_layers(x, shen.PRIOR, bounds=bounds)) for x in batches]
        training, finish = {}, 0.
    else:
        solved = [solver.solve(x) for x in batches]
        end = perf_counter()
        training = solver.finish()
        finish = perf_counter() - end
    elapsed = perf_counter() - start
    c = np.stack([r["c"] for r in solved])
    counts = np.array([r["n_eval"] for r in solved])
    metrics = dict(models=int(np.prod(c.shape[:2])), evaluations=int(counts.sum()),
                   initial=int(counts[0]), generations_2_10=int(counts[1:10].sum()),
                   later=int(counts[10:].sum()), elapsed_s=elapsed,
                   training_s=sum(r.get("training_s", 0.) for r in solved) + finish,
                   steps=training.get("optimizer_steps", 0), global_steps=training.get("global_optimizer_steps", 0))
    if not physical:
        valid = np.isfinite(reference)
        metrics["mask_disagreements"] = int(np.count_nonzero(valid != np.isfinite(c)))
        metrics["max_phase_error"] = float(np.nanmax(np.abs(c - reference)))
        metrics["outliers"] = int(np.count_nonzero(np.abs(c - reference) > 1e-8))
    return c, metrics


def calibration_control(periods, options):
    """Keep feedback, calibration and per-particle RLS, suppress both neural heads."""
    solver = GuidedForward(periods, **options, replay="local")
    guide = solver.guide

    def update(x, base, scale, roots, valid, **_):
        holdout = slice(guide.training_count(len(x)), None)
        guide.calibrate(x[holdout], base[holdout], scale[holdout], roots[holdout], valid[holdout])

    # Benchmark-only instance overrides. A zero output gives the depth prior
    # and the initial, untrained width. Calibration can still adjust the radii.
    guide.forward = lambda x: x.new_zeros((*x.shape[:-1], 2))
    guide.fit = update
    return solver


def benchmark(row, args):
    bounds = shen.regional_bounds(row["parameter_bounds"])
    obs = JointObservation(*(Observation(*np.array(row[name], dtype=float).T) for name in ("phase", "group")))
    source = dict(prior=shen.PRIOR, native_dir=args.reference_dir, workers=args.workers)
    options = dict(source, native_dir=args.native_dir, bounds=bounds, seed=row["seed_start"])
    # Record using the default CPU joint inversion. Group velocities are never
    # evaluated during the phase-only replay, including the unhinted reference.
    recorder = GuidedForward.from_observation(obs, **options)
    reference = PhysicalForward(obs.periods, **source)
    methods = {
        "depth_only": GuidedForward(obs.periods, **options, frozen=True, replay="off"),
        "efficient": GuidedForward(obs.periods, **options),
    }
    if args.local_ablation:
        methods["calibrated_rls"] = calibration_control(obs.periods, options)
        methods["efficient_local"] = GuidedForward(obs.periods, **options, replay="local")
    rows = []
    for restart in range(args.restarts):
        seed = row["seed_start"] + restart
        batches, controls = record(recorder, obs, seed, args.particles, args.iterations)
        signature = sha256(batches).hexdigest()
        curves, base = replay(reference, batches, bounds=bounds)
        results = {"ordered": base}
        names = list(methods)
        for name in names[restart % len(names):] + names[:restart % len(names)]:
            _, results[name] = replay(methods[name], batches, reference=curves)
            if sha256(batches).hexdigest() != signature:
                raise RuntimeError(f"{name} changed the particle inputs")
        rows.append(dict(seed=seed, controls_sha256=controls, theta_sha256=signature, methods=results))
        print(row["site"], seed, {key: r["evaluations"] for key, r in results.items()}, flush=True)
    path = args.output / (row["site"] + ".json")
    path.write_text(json.dumps(dict(site=row["site"], periods=obs.periods.tolist(), options=vars(args),
                                    observation_sha256=obs.fingerprint(), runs=rows),
                               indent=2, default=str, allow_nan=False) + "\n")
    if any(m.get("mask_disagreements", 0) or m.get("outliers", 0)
           for run in rows for m in run["methods"].values()):
        raise RuntimeError(f"phase disagreement, inspect {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--sites", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--restarts", type=int, default=2)
    parser.add_argument("--particles", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--local-ablation", action="store_true",
                        help="include a calibrated non-neural control and the Local Guide without Global Guide")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    grid = {r["site"]: r for r in json.loads(args.grid.read_text())["sites"]}
    if args.restarts < 1 or len(set(args.sites)) != len(args.sites) or any(
            s not in grid or Path(s).name != s for s in args.sites):
        parser.error("use positive restart counts and distinct site names from the grid")
    args.output.mkdir(parents=True, exist_ok=False)
    for site in args.sites:
        benchmark(grid[site], args)


if __name__ == "__main__":
    main()
