"""Independent particle swarms with a common guide and a CUDA-resident objective."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .inversion import (InversionResult, PSO_COEFFICIENTS, controls, measurement_columns, validate_run)


def invert_resident_group(solver, observation, seeds, *, particles, iterations, capture_final=False):
    """Advance independent swarms together. Only controls and final traces cross the host boundary."""
    if not solver.cuda_resident:
        raise ValueError("resident inversion requires a CUDA-resident solver")
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("at least one swarm is required")
    for seed in seeds:
        validate_run(particles, iterations, seed)
    device = solver.device
    started = perf_counter()
    solver.reset_history(iterations=iterations)
    weights_before = solver.guide.fingerprint()
    cols = measurement_columns(solver.periods, observation)
    if not isinstance(cols, slice):
        cols = torch.tensor(cols, device=device)
    observed = torch.tensor(observation.observed, device=device)
    sigma = torch.tensor(observation.sigma, device=device)
    points, velocities, randoms, digests = zip(*(controls(seed, particles, iterations, solver.prior) for seed in seeds))
    x, velocity, uniforms = (torch.from_numpy(np.stack(values)).to(device) for values in (points, velocities, randoms))
    swarms, _, dims = x.shape
    index = torch.arange(swarms, device=device)
    best = x.new_full((swarms,), torch.inf)
    best_theta = x[:, 0].clone()
    best_curves = x.new_full((swarms, len(solver.periods)), torch.nan)
    personal = x.clone()
    personal_cost = x.new_full((swarms, particles), torch.inf)
    inertia, cognitive, social = PSO_COEFFICIENTS

    trace = {name: [] for name in ("best_cost", "best_theta", "best_c", "valid_models", "local_evaluations",
                                   "fallback_slots", "window_slots", "global_window_slots")}
    timing = {key: [] for key in ("kernel", "forward", "layer", "training")}
    started_event = torch.cuda.Event(enable_timing=True)
    started_event.record()
    generation_end = []
    for generation in range(iterations):
        solved = solver.solve_device(x.reshape(-1, dims), validate=False)
        residual = (solved["c"][:, cols] - observed) / sigma
        usable = (solved["valid"][:, cols] & residual.isfinite()).all(1).reshape(swarms, particles)
        rms = residual.square().mean(1).sqrt().reshape(swarms, particles)
        cost = torch.where(usable, rms, torch.inf)
        improve = cost < personal_cost
        personal = torch.where(improve[..., None], x, personal)
        personal_cost = torch.minimum(personal_cost, cost)
        winning = cost.argmin(dim=1)
        winning_cost = cost[index, winning]
        better = winning_cost < best
        best = torch.minimum(best, winning_cost)
        best_theta = torch.where(better[:, None], x[index, winning], best_theta)
        rows = index * particles + winning
        best_curves = torch.where(better[:, None], solved["c"][rows], best_curves)
        if generation == 0 and not best.isfinite().all():
            raise RuntimeError("the first swarm has no particle with all observation periods resolved")
        for name, value in (("best_cost", best), ("best_theta", best_theta), ("best_c", best_curves[:, cols]),
                            ("valid_models", usable.sum(1)), ("local_evaluations", solved["n_eval"])):
            trace[name].append(value)
        for name in ("fallback_slots", "window_slots", "global_window_slots"):
            trace[name].append(solved[name])
        for key in timing:
            timing[key].append(solved[key + "_events"])
        if generation + 1 < iterations:
            r1, r2 = uniforms[:, generation].unbind(dim=1)
            velocity = inertia * velocity + cognitive * r1 * (personal - x) + social * r2 * (best_theta[:, None] - x)
            proposal = x + velocity
            x = torch.where((proposal < 0.) | (proposal > 1.), proposal.remainder(1.), proposal)
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        generation_end.append(end)

    finish_start, finish_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    finish_start.record()
    training = solver.finish()
    finish_end.record()
    torch.cuda.current_stream(device).synchronize()
    wall = perf_counter() - started
    trajectory = {key: torch.stack(values).cpu().numpy() for key, values in trace.items()}
    trajectory.update({key + "_s": np.array([a.elapsed_time(b) / 1000. for a, b in events])
                       for key, events in timing.items()})
    trajectory["training_s"][-1] += finish_start.elapsed_time(finish_end) / 1000.
    elapsed = np.array([started_event.elapsed_time(end) / 1000. for end in generation_end])
    elapsed[-1] = wall
    trajectory.update(elapsed_s=elapsed, periods=observation.periods,
                      observed=observation.observed, sigma=observation.sigma, solver_periods=solver.periods,
                      best_solver_c=best_curves.cpu().numpy(), best_solver_valid=best_curves.isfinite().cpu().numpy())
    if capture_final:
        trajectory["final_theta"] = x.cpu().numpy()
        trajectory["final_c"] = solved["c"][:, cols].reshape(swarms, particles, -1).cpu().numpy()
        trajectory["final_valid"] = solved["valid"][:, cols].reshape(swarms, particles, -1).cpu().numpy()
        trajectory["final_wrms"] = cost.cpu().numpy()
    summary = dict(seeds=list(seeds), particles=particles, iterations=iterations,
                   models=swarms * particles * iterations, prior=solver.prior, backend="cuda", cuda_resident=True,
                   threads=solver.threads, kernel_sha256=solver.kernel_sha256, controls_sha256=list(digests),
                   observation_sha256=observation.fingerprint(), best_wrms=trajectory["best_cost"][-1].tolist(),
                   wall_s=wall, weights_before=weights_before, weights_after=solver.guide.fingerprint(),
                   optimizer_steps_total=solver.guide.steps, training=training, transfer=solver.transfer_status(),
                   equation_evaluations=int(trajectory["local_evaluations"].sum()))
    for key in ("fallback_slots", "window_slots", "global_window_slots", "layer_s", "forward_s",
                "kernel_s", "training_s"):
        summary[key] = trajectory[key].sum().item()
    return InversionResult(trajectory, summary)


def invert_resident(solver, observation, *, particles, iterations, seed, output=None, capture_final=False):
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
    group = invert_resident_group(solver, observation, (seed,), particles=particles, iterations=iterations,
                                  capture_final=capture_final)
    for name in ("best_cost", "best_theta", "best_c", "valid_models"):
        group.trajectory[name] = group.trajectory[name][:, 0]
    for name in ("best_solver_c", "best_solver_valid"):
        group.trajectory[name] = group.trajectory[name][0]
    if capture_final:
        for name in ("final_theta", "final_c", "final_valid", "final_wrms"):
            group.trajectory[name] = group.trajectory[name][0]
    group.summary.pop("seeds")
    group.summary.update(seed=seed, controls_sha256=group.summary["controls_sha256"][0],
                         best_wrms=group.summary["best_wrms"][0])
    if output is not None:
        group._write(output, solver)
    return group
