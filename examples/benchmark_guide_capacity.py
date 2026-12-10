#!/Users/yusong/miniforge3/bin/python
"""Compare warm-started Local Guide architectures on the CPU phase-velocity PSO."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from disba import PhaseDispersion

from rayleigh_pso.forward import GuidedForward, PhysicalForward, _OnlineTraining
from rayleigh_pso.guide import GUIDE_ARCHITECTURES, GUIDE_INPUT_SIZE, LEGACY_GUIDE_ARCHITECTURE, LiveBracketGuide
from rayleigh_pso.inversion import Observation, invert, write_json, wrms
from rayleigh_pso.models import full_layers


BUDGETS = ("adaptive", "denser", "local", "global", "handoff")


class PriorAdaptiveTraining(_OnlineTraining):
    """Use the adaptive schedule from before the 96x3-specific tuning."""

    capacity_aware = False


class DenserTraining(PriorAdaptiveTraining):
    """Shorten the planned interval and allow a larger sample per update."""

    def configure(self, size, iterations):
        super().configure(size, iterations)
        self.warm_interval = max(2048, 3 * self.warm_interval // 4)
        self.refresh_interval = min(self.warm_interval, max(4096, self.warm_interval // 2))
        self.needs_refresh = self.refresh_interval < self.warm_interval
        self.row_limit = min(128, (4 * self.row_limit + 2) // 3)
        self.steady_rows = self.row_limit


def prepare(obs, args, architecture, budget):
    refined = budget in ("global", "handoff")
    solver = GuidedForward(obs.periods, native_dir=args.native_dir, workers=args.workers, seed=args.guide_seed,
                           checkpoint=args.checkpoint, replay="both", training_policy="adaptive",
                           guide_architecture=architecture if refined else LEGACY_GUIDE_ARCHITECTURE)
    if not refined:
        solver.guide = solver.guide.expanded(architecture, args.guide_seed)
        budget_type = {"adaptive": PriorAdaptiveTraining, "denser": DenserTraining, "local": _OnlineTraining}[budget]
        training = budget_type(solver.guide, solver.local_replay, solver.global_guide, solver.device, "adaptive")
        training.restore(solver._training.state_dict(solver.prior), solver.prior)
        solver._training = training
    return solver


def compare(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    obs = Observation.load(args.input)
    reference = PhysicalForward(obs.periods, native_dir=args.native_dir, workers=args.workers)
    reference.solve(full_layers(np.random.default_rng(177).random((128, 13))))
    base = LiveBracketGuide.load(args.checkpoint, obs.periods, torch.device("cpu"))
    x = torch.from_numpy(np.random.default_rng(3906).normal(size=(32, len(obs.periods), GUIDE_INPUT_SIZE))
                         .astype(np.float32))
    with torch.no_grad():
        before = base(x)
    report = dict(observation=obs.fingerprint(), checkpoint_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(),
                  particles=args.particles, iterations=args.iterations, seed=args.seed, guide_seed=args.guide_seed,
                  workers=args.workers,
                  torch=str(torch.__version__), rows=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    for case in args.cases:
        architecture, budget = case.split("/")
        started = perf_counter()
        solver = prepare(obs, args, architecture, budget)
        setup_s = perf_counter() - started
        with torch.no_grad():
            after = solver.guide(x)
            torch.testing.assert_close(after, before, atol=2e-6, rtol=2e-6)
            initial_delta = float((after - before).abs().max())
        early = []
        solve = solver.solve

        def capture_early(theta):
            batch = solve(theta)
            if len(early) < 10:
                early.append((theta, batch["c"], batch["valid"]))
            return batch

        solver.solve = capture_early
        calibrated_head = solver.global_guide.residual_weights is not None
        handoff = patch("rayleigh_pso.forward.GLOBAL_HANDOFF_GENERATIONS", 1) if budget == "global" else nullcontext()
        with handoff:
            result = invert(solver, obs, particles=args.particles, iterations=args.iterations, seed=args.seed,
                            capture_final=True)
        s, t = result.summary, result.trajectory
        # All verification calls are outside both the timed PSO and its evaluation count.
        max_delta = 0.
        for theta, c, valid in [*early, (t["final_theta"], t["final_c"], t["final_valid"])]:
            checked = reference.solve(full_layers(theta, solver.prior))
            np.testing.assert_array_equal(valid, checked["valid"])
            np.testing.assert_allclose(c, checked["c"], atol=3e-6, rtol=2e-6, equal_nan=True)
            delta = np.abs(c[valid] - checked["c"][valid]).max(initial=0.)
            max_delta = max(max_delta, float(delta))
        model = full_layers(t["best_theta"][-1:], solver.prior)[0]
        stock = PhaseDispersion(*model.T, algorithm="dunkin", dc=.005)(obs.periods, mode=0, wave="rayleigh")
        np.testing.assert_array_equal(stock.period, obs.periods)
        velocity = stock.velocity[None]
        score = float(wrms(velocity, np.isfinite(velocity), obs)[0])
        training = s["training"]
        row = dict(case=case, local_parameters=sum(p.numel() for p in solver.guide.parameters()),
                   setup_s=setup_s, fitted_global_residual=calibrated_head,
                   initial_max_output_delta=initial_delta, controls_sha256=s["controls_sha256"],
                   kernel_sha256=s["kernel_sha256"], best_theta_sha256=sha256(t["best_theta"][-1].tobytes()).hexdigest(),
                   stock_wrms=score, updates=training["updates"], fit_models=training["fit_models"],
                   steps=training["optimizer_steps"], global_steps=training["global_optimizer_steps"],
                   evaluations=s["equation_evaluations"], evaluations_by_generation=t["local_evaluations"].tolist(),
                   first_evaluations=int(t["local_evaluations"][0]),
                   first10_evaluations=int(t["local_evaluations"][:10].sum()),
                   first10_s=float(t["elapsed_s"][min(9, args.iterations - 1)]),
                   fallback_slots=s["fallback_slots"], kernel_s=s["kernel_s"], training_s=s["training_s"],
                   forward_s=s["forward_s"], wall_s=s["wall_s"],
                   checked_models=(len(early) + 1) * args.particles, max_checked_root_delta=max_delta)
        report["rows"].append(row)
        write_json(args.output, report)
        print(case, row["first_evaluations"], row["first10_evaluations"], row["evaluations"],
              score, row["training_s"], row["wall_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "checkpoint", "native-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--particles", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2068)
    parser.add_argument("--guide-seed", type=int, default=701)
    original = [a + "/" + b for a in GUIDE_ARCHITECTURES for b in BUDGETS[:2]]
    cases = original + ["96x3/" + b for b in BUDGETS[2:]]
    parser.add_argument("--cases", nargs="+", choices=cases, default=original)
    compare(parser.parse_args())
