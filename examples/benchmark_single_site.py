#!/Users/yusong/miniforge3/bin/python
"""Time a full joint Shen inversion against stock disba on identical PSO controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from rayleigh_pso.forward import GuidedForward, PackedGroupVelocity, PhysicalForward
from rayleigh_pso.inversion import (JointObservation, Observation, invert_batch, joint_wrms,
                                    measurement_columns, write_json)
from rayleigh_pso.models import full_layers, shen


class StockDisba:
    """Call both public Dunkin M0 classes, optionally changing only the group step."""

    backend = "disba"
    prior = shen.PRIOR
    guide = SimpleNamespace(steps=0, fingerprint=lambda: None)

    def __init__(self, obs, bounds, workers, *, dt=.025):
        import disba
        from disba._cps import _surf96
        import numba

        self.disba = disba
        self.version = disba.__version__
        self.numba = numba.__version__
        self.kernel_sha256 = sha256(Path(_surf96.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.periods, self.group_periods = obs.phase.periods, obs.group.periods
        self.bounds, self.threads = bounds, workers
        if not 0. < dt < 1.:
            raise ValueError("disba's relative frequency increment must be between 0 and 1")
        self.dt = float(dt)
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def reset_history(self):
        self.exceptions = 0

    def finish(self):
        return {}

    def transfer_status(self):
        return dict(disba=self.version, numba=self.numba, dc=.005, dt=self.dt, dispersion_errors=self.exceptions,
                    equation_evaluations_counted=False)

    def _curves(self, profiles, group):
        cls = self.disba.GroupDispersion if group else self.disba.PhaseDispersion
        periods = self.group_periods if group else self.periods
        options = dict(dt=self.dt) if group else {}

        def evaluate(profile):
            result = np.full(len(periods), np.nan)
            try:
                curve = cls(*profile, algorithm="dunkin", dc=.005, **options)(periods, mode=0, wave="rayleigh")
            except self.disba.DispersionError:
                return result, 1
            result[np.searchsorted(periods, curve.period)] = curve.velocity
            return result, 0

        rows, errors = zip(*self.pool.map(evaluate, profiles))
        self.exceptions += sum(errors)
        curves = np.stack(rows)
        valid = np.isfinite(curves) & (curves > 0.)
        if not group:
            valid &= curves < profiles[:, 2, -1:]
        return curves, valid

    def solve(self, theta):
        start = perf_counter()
        layers = full_layers(theta, self.prior, bounds=self.bounds)
        profiles = np.ascontiguousarray(layers.transpose(0, 2, 1))
        ready = perf_counter()
        c, valid = self._curves(profiles, False)
        mid = perf_counter()
        u, group_valid = self._curves(profiles, True)
        end = perf_counter()
        # Stock disba has no public equation counters. Do not time instrumented
        # roots or report an artificial zero as the baseline work.
        return dict(c=c, valid=valid, u=u, group_valid=group_valid, group_s=end-mid,
                    phase_wall_s=mid-ready, group_wall_s=end-mid, layer_s=ready-start,
                    forward_s=end-ready, kernel_s=end-ready, training_s=0.,
                    group_failed_slots=int((~group_valid).sum()), n_eval=0, group_evaluations=0,
                    fallback_slots=0, window_slots=0, global_window_slots=0)


def reference_scores(theta, obs, bounds, native_dir, workers):
    """Common unhinted FP64 phase and Richardson group re-evaluation."""
    if not shen.admissible(theta, bounds).all():
        raise RuntimeError("winner outside the specified regional prior")
    opts = dict(workers=workers, native_dir=native_dir, prior=shen.PRIOR)
    models = full_layers(theta, shen.PRIOR, bounds=bounds)
    phase = PhysicalForward(obs.periods, **opts).solve(models)
    gc = measurement_columns(obs.periods, obs.group)
    group = PackedGroupVelocity(obs.group_periods, polish=False, analytic=False, **opts).solve(
        models, phase["c"][:, gc])
    pc = measurement_columns(obs.periods, obs.phase)
    return joint_wrms(phase["c"][:, pc], phase["valid"][:, pc], group["u"], group["group_valid"], obs)[0]


def profile_guides(solver):
    """Measure nested calls. These durations are already in guide_s and training_s."""
    times = {}

    def measure(module, name, label):
        run = getattr(module, name)
        times[label] = 0.

        @wraps(run)
        def timed(*args, **kwargs):
            start = perf_counter()
            result = run(*args, **kwargs)
            times[label] += perf_counter() - start
            return result

        setattr(module, name, timed)

    for label, guide in (("local", solver.guide), ("global", solver.global_guide)):
        measure(guide, "hints", label + "_hints_s")
        measure(guide, "fit", label + "_fit_s")
    return times


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    row = next(r for r in json.loads(args.grid.read_text())["sites"] if r["site"] == args.site)
    obs = JointObservation(*(Observation(*np.array(row[name], dtype=float).T) for name in ("phase", "group")))
    bounds = shen.regional_bounds(row["parameter_bounds"])
    seed_start = row["seed_start"] if args.seed_start is None else args.seed_start
    seeds = np.arange(seed_start, seed_start + args.restarts)
    args.output.mkdir(parents=True, exist_ok=False)
    read_s = perf_counter() - start
    with ExitStack() as stack:
        def make():
            if args.method == "disba":
                solver = StockDisba(obs, bounds, args.workers, dt=.025 if args.disba_dt is None else args.disba_dt)
                stack.callback(solver.pool.shutdown)
                return solver
            return GuidedForward.from_observation(obs, prior=shen.PRIOR, bounds=bounds,
                                                  native_dir=args.native_dir, workers=args.workers,
                                                  seed=int(seeds[0]), backend=args.method, cuda_threads=32)

        # Warm libraries, not the measured network. Discard all pilot weights.
        start = perf_counter()
        pilot = make()
        invert_batch(pilot, obs, [int(seeds[0])], particles=100, iterations=4)
        if args.method == "disba":
            pilot.pool.shutdown()
        del pilot
        warm_s = perf_counter() - start
        start = perf_counter()
        solver = make()
        init_s = perf_counter() - start
        guide_times = profile_guides(solver) if args.method != "disba" else {}
        print(f"{args.method} warmup {warm_s:.3f}s, setup {init_s:.3f}s", flush=True)
        parts, curves, controls, costs, records = [], [], [], [], []
        io_s = 0.
        start = perf_counter()
        for i in range(0, len(seeds), args.batch):
            selection = seeds[i:i+args.batch].tolist()
            result = invert_batch(solver, obs, selection, particles=100, iterations=100)
            s = result.summary
            breakdown = s["wall_breakdown_s"]
            if min(breakdown.values()) < -1e-7 or abs(sum(breakdown.values()) - s["wall_s"]) > 1e-6:
                raise RuntimeError("timing blocks overlap")
            if args.method == "disba":
                s["equation_evaluations"] = s["group_evaluations"] = None
            elif s["scan_evaluations"] + s["refine_evaluations"] + s["group_evaluations"] != s["equation_evaluations"]:
                raise RuntimeError("inconsistent evaluation counters")
            parts.append(breakdown)
            records.append(s)
            curves.append(result.trajectory["best_theta"][-1])
            controls.extend(s["controls_sha256"])
            costs.extend(s["best_wrms"])
            stamp = perf_counter()
            np.savez(args.output / f"batch-{i:03d}.npz", theta=curves[-1], controls=s["controls_sha256"],
                     seeds=selection, search=s["best_wrms"], best_cost=result.trajectory["best_cost"],
                     best_theta=result.trajectory["best_theta"], best_c=result.trajectory["best_c"][-1],
                     best_u=result.trajectory["best_u"][-1])
            write_json(args.output / f"batch-{i:03d}.json", s)
            print(f"{len(costs)}/{len(seeds)} restarts, PSO {sum(sum(r.values()) for r in parts):.3f}s", flush=True)
            io_s += perf_counter() - stamp
        driver_s = perf_counter() - start - io_s
        # Each batch has the same inner PSO timer regardless of driver I/O.
        solve_s = sum(r["wall_s"] for r in records)
        stamp = perf_counter()
        scores = reference_scores(np.concatenate(curves), obs, bounds, args.reference_dir, args.workers)
        audit_s = perf_counter() - stamp
        if not np.isfinite(scores).all():
            raise RuntimeError("unresolved winner in independent re-evaluation")
        timing = {k: sum(b[k] for b in parts) for k in parts[0]}
        if abs(solve_s - sum(timing.values())) > 1e-6:
            raise RuntimeError("inconsistent aggregate timing")
        if guide_times:
            for detail, parent in (("hints", "guide_s"), ("fit", "training_s")):
                elapsed = sum(guide_times[g + "_" + detail + "_s"] for g in ("local", "global"))
                if elapsed > timing[parent] + 1e-6:
                    raise RuntimeError(f"inconsistent nested timer in {parent}")
        summary = dict(method=args.method, site=args.site, periods=[len(obs.phase.periods), len(obs.group.periods)],
                       observation=obs.fingerprint(), bounds=sha256(bounds.tobytes()).hexdigest(),
                       python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                       cpu_set=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
                       workers=args.workers, seed_start=int(seeds[0]), restarts=args.restarts, batch=args.batch,
                       models=len(seeds)*10000,
                       solver=solver.transfer_status(), kernel=solver.kernel_sha256, wall_s=solve_s,
                       blocks_s=timing, load_s=read_s, warmup_s=warm_s, init_s=init_s, batch_output_s=io_s,
                       batch_overhead_s=driver_s-solve_s, estimated_million_s=solve_s*100/len(seeds),
                       audit_s=audit_s, group_kernel_s=sum(r["group_s"] for r in records),
                       guide_detail_s=guide_times,
                       local_steps=sum(r["training"].get("optimizer_steps", 0) for r in records),
                       global_steps=sum(r["training"].get("global_optimizer_steps", 0) for r in records),
                       equation_evaluations=None if args.method == "disba" else sum(r["equation_evaluations"] for r in records),
                       group_evaluations=None if args.method == "disba" else sum(r["group_evaluations"] for r in records),
                       failed_group_slots=sum(r["group_failed_slots"] for r in records),
                       wrms_best=float(scores.min()), wrms_median=float(np.median(scores)),
                       max_search_error=float(np.max(np.abs(scores-costs))))
        if args.compare:
            other = json.loads((args.compare / "summary.json").read_text())
            if other["method"] != "disba":
                raise RuntimeError("--compare needs a stock disba run")
            for k in ("site", "observation", "bounds", "cpu_set", "workers", "restarts", "batch", "models"):
                if summary[k] != other[k]:
                    raise RuntimeError(f"mismatched {k}")
            with np.load(args.compare / "paired.npz") as saved:
                np.testing.assert_array_equal(saved["controls"], controls)
                np.testing.assert_array_equal(saved["seeds"], seeds)
                error = np.abs(saved["scores"] - scores)
                summary.update(speedup=other["wall_s"]/solve_s, comparison_disba_dt=other["solver"].get("dt", .025),
                               max_paired_wrms=float(error.max()), median_paired_wrms=float(np.median(error)))
        np.savez(args.output / "paired.npz", controls=controls, seeds=seeds, scores=scores, search=costs)
        write_json(args.output / "summary.json", summary)
        print(json.dumps({k: v for k, v in summary.items() if k not in ("observation", "bounds", "kernel", "cpu_set")}),
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--site", default="112_29")
    parser.add_argument("--method", choices=("disba", "cpu", "cuda"), required=True)
    parser.add_argument("--workers", default=24, type=int)
    parser.add_argument("--seed-start", type=int, help="first PSO seed (defaults to the site's seed)")
    parser.add_argument("--disba-dt", type=float, help="relative frequency step for disba group only (default 0.025)")
    parser.add_argument("--restarts", default=10, type=int)
    parser.add_argument("--batch", default=10, type=int)
    parser.add_argument("--native-dir", default=Path("build/native"), type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--compare", type=Path, help="output of a completed --method disba run")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if min(args.batch, args.restarts, args.workers) < 1:
        parser.error("workers, restarts and batch must all be positive")
    if args.seed_start is not None and args.seed_start < 0:
        parser.error("--seed-start must be nonnegative")
    if args.disba_dt is not None and (args.method != "disba" or not 0. < args.disba_dt < 1.):
        parser.error("--disba-dt requires --method disba and a step between 0 and 1")
    run(args)
