"""Global-best PSO and sequential transfer across observed dispersion curves."""

from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .forward import GuidedForward, period_grid
from .models import BOUNDS, DEFAULT_PRIOR, shen
from .native import DEFAULT_NATIVE_DIR


DEFAULT_SEED = 2025
DEFAULT_PARTICLES = 1024
DEFAULT_ITERATIONS = 100
PSO_COEFFICIENTS = (.5, .5, .5)
EVALUATION_DIAGNOSTICS = ("scan_evaluations", "refine_evaluations", "window_evaluations",
                          "fallback_evaluations", "reused_evaluations")
FORWARD_TIMES = ("phase_wall_s", "group_wall_s", "guide_s", "feedback_s")


def _array_digest(arrays):
    digest = sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


@dataclass(frozen=True)
class Observation:
    """Measured velocities and positive one-sigma errors in km/s."""

    periods: np.ndarray
    observed: np.ndarray
    sigma: np.ndarray

    def __post_init__(self):
        periods = period_grid(self.periods)
        observed, sigma = (np.asarray(a, dtype=np.float64) for a in (self.observed, self.sigma))
        if observed.shape != periods.shape or sigma.shape != periods.shape:
            raise ValueError("periods, observed and sigma must be vectors of the same length")
        usable = np.isfinite(observed) & np.isfinite(sigma) & (sigma > 0.)
        if not usable.any():
            raise ValueError("no observations have a finite measurement and a positive uncertainty")
        for key, array in zip(("periods", "observed", "sigma"), (periods, observed, sigma)):
            clean = array[usable]
            clean.setflags(write=False)
            object.__setattr__(self, key, clean)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["periods"], data["observed"], data["sigma"])

    def fingerprint(self):
        return _array_digest((self.periods, self.observed, self.sigma))


@dataclass(frozen=True)
class JointObservation:
    """Phase and group observations, each on its own period grid."""

    phase: Observation
    group: Observation

    @cached_property
    def periods(self):
        """Period grid needed to solve both sets of measurements."""
        periods = np.union1d(self.phase.periods, self.group.periods)
        periods.setflags(write=False)
        return periods

    @property
    def group_periods(self):
        return self.group.periods

    def fingerprint(self):
        return sha256((self.phase.fingerprint() + self.group.fingerprint()).encode("ascii")).hexdigest()


def controls(seed, particles, iterations, prior, *, bounds=None):
    rng = np.random.default_rng(seed)
    box = BOUNDS[prior] if bounds is None else bounds
    dimensions = len(box)
    if prior == shen.PRIOR:
        x = shen.initial_positions(rng, particles, box)
    else:
        x = rng.uniform(size=(particles, dimensions))
    # Initialize velocities in physical units and map them into the unit prior.
    velocity = rng.uniform(size=x.shape) / (box[:, 1] - box[:, 0])
    uniforms = rng.uniform(size=(iterations - 1, 2, particles, dimensions))
    return x, velocity, uniforms, _array_digest((x, velocity, uniforms))


def wrms(c, valid, observation):
    """Reject any particle missing a period used in the objective."""
    # Preserve the PSO summation order of the original period-mask indexing.
    residual = np.subtract(c, observation.observed, order="F")
    np.divide(residual, observation.sigma, out=residual)
    complete = np.all(valid & np.isfinite(residual), axis=1)
    np.square(residual, out=residual)
    return np.where(complete, np.sqrt(residual.mean(axis=1)), np.inf)


def joint_wrms(c, valid, u, group_valid, observation):
    """Combine the normalized phase and group residuals, one weight per datum."""
    phase = wrms(c, valid, observation.phase)
    group = wrms(u, group_valid, observation.group)
    n_phase, n_group = len(observation.phase.periods), len(observation.group.periods)
    joint = np.sqrt((n_phase*phase**2 + n_group*group**2)/(n_phase+n_group))
    return joint, phase, group


def validate_run(particles, iterations, seed):
    if not isinstance(particles, int) or particles < 2:
        raise ValueError("particles must be an integer of at least two")
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("PSO seed must be a nonnegative integer")


def write_json(path, contents):
    with TemporaryDirectory(prefix=".json-", dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        temporary.write_text(json.dumps(contents, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                             encoding="utf-8")
        temporary.replace(path)


def measurement_columns(periods, observation):
    if np.array_equal(periods, observation.periods):
        return slice(None)
    positions = np.searchsorted(periods, observation.periods)
    if np.any(positions == len(periods)) or not np.array_equal(periods[positions], observation.periods):
        raise ValueError("the forward solver must contain every effective observation period")
    return positions


@dataclass
class InversionResult:
    trajectory: dict
    summary: dict

    def _write(self, path, solver):
        with TemporaryDirectory(prefix=".result-", dir=path) as folder:
            temporary = Path(folder)
            np.savez_compressed(temporary / "trajectory.npz", **self.trajectory)
            files = ["trajectory.npz", "summary.json"]
            if hasattr(solver, "save_checkpoint"):
                solver.save_checkpoint(temporary / "guide_after.pt")
                files.insert(1, "guide_after.pt")
            write_json(temporary / "summary.json", self.summary)
            for name in files:
                (temporary / name).replace(path / name)


def retain_audit_models(audit, theta, forward, generation):
    for name, key in (("fallback", "model_fallback_evaluations"), ("cutoff", "model_cutoff_brackets")):
        scores = forward[key]
        particle = int(np.argmax(scores))
        score = int(scores[particle])
        if score > 0 and (name not in audit or score > audit[name]["score"]):
            audit[name] = dict(score=score, generation=generation, particle=particle, theta=theta[particle].copy(),
                               c=forward["c"][particle].copy(), valid=forward["valid"][particle].copy())


def invert(solver, observation, *, particles=DEFAULT_PARTICLES, iterations=DEFAULT_ITERATIONS,
           seed=DEFAULT_SEED, output=None, capture_final=False):
    """Invert one observation with fresh particles and the solver's current guide."""
    if getattr(solver, "cuda_resident", False):
        if isinstance(observation, JointObservation):
            raise ValueError("joint phase and group inversion requires the hybrid solver")
        from .device_pso import invert_resident
        return invert_resident(solver, observation, particles=particles, iterations=iterations, seed=seed,
                               output=output, capture_final=capture_final)
    validate_run(particles, iterations, seed)
    return _invert_batch(solver, observation, (seed,), particles, iterations, output, capture_final, single=True)


def invert_batch(solver, observation, seeds, *, particles=DEFAULT_PARTICLES, iterations=DEFAULT_ITERATIONS,
                 output=None, capture_final=False):
    """Solve independent swarms concurrently, with one guide and one forward batch per generation.

    The seeds define the order of the swarm axis in the trajectory and summary.
    Particle controls and best models are independent. Guide updates use feedback
    from the combined batch and may differ from a sequence of calls to invert().
    """
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("at least one swarm is required")
    for seed in seeds:
        validate_run(particles, iterations, seed)
    if getattr(solver, "cuda_resident", False):
        if isinstance(observation, JointObservation):
            raise ValueError("joint phase and group inversion requires the hybrid solver")
        from .device_pso import invert_resident_group
        if output is not None:
            output = Path(output)
            output.mkdir(parents=True, exist_ok=False)
        result = invert_resident_group(solver, observation, seeds, particles=particles, iterations=iterations,
                                       capture_final=capture_final)
        if output is not None:
            result._write(output, solver)
        return result
    return _invert_batch(solver, observation, seeds, particles, iterations, output, capture_final, single=False)


def _invert_batch(solver, observation, seeds, particles, iterations, output, capture_final, *, single):
    joint = isinstance(observation, JointObservation)
    phase = observation.phase if joint else observation
    columns = measurement_columns(solver.periods, phase)
    if joint:
        if getattr(solver, "group_periods", None) is None:
            raise ValueError("joint inversion requires a group velocity solver")
        group_columns = measurement_columns(solver.group_periods, observation.group)
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)

    if isinstance(solver, GuidedForward):
        solver.reset_history(iterations=iterations)
    else:
        solver.reset_history()
    weights_before = solver.guide.fingerprint()
    started = perf_counter()
    box = getattr(solver, "bounds", BOUNDS[solver.prior])
    swarms, dimensions = len(seeds), len(box)
    shape = (swarms, particles, dimensions)
    x, velocity = np.empty(shape), np.empty(shape)
    uniforms = np.empty((iterations - 1, 2, *shape))
    digests = []
    for index, seed in enumerate(seeds):
        initial, speed, random, digest = controls(seed, particles, iterations, solver.prior, bounds=box)
        x[index], velocity[index], uniforms[:, :, index] = initial, speed, random
        digests.append(digest)
    x, velocity = x.reshape(-1, dimensions), velocity.reshape(-1, dimensions)
    offsets = np.arange(swarms) * particles
    personal = x.copy()
    personal_cost = np.full(len(x), np.inf)
    global_cost = np.full(swarms, np.inf)
    best_x = np.empty((swarms, dimensions))
    best_solver_c = np.empty((swarms, len(solver.periods)))
    best_solver_valid = np.empty(best_solver_c.shape, dtype=bool)
    if joint:
        best_u = np.empty((swarms, len(observation.group.periods)))
        best_phase_wrms, best_group_wrms = np.empty(swarms), np.empty(swarms)
    audit = {}
    trace = {key: [] for key in ("best_cost", "best_theta", "best_c", "elapsed_s", "valid_models",
                                "local_evaluations", "fallback_slots", "window_slots", "global_window_slots", "layer_s",
                                "forward_s", "kernel_s", "training_s")}
    group_metrics = ("group_s", "group_evaluations", "group_failed_slots")
    if joint:
        trace.update({key: [] for key in ("best_u", "best_phase_wrms", "best_group_wrms", *group_metrics)})
    inertia, cognitive, social = PSO_COEFFICIENTS
    setup_s = perf_counter() - started
    fitness_s = move_s = 0.
    for generation in range(iterations):
        forward = solver.solve(x)
        begin = perf_counter()
        c, valid = forward["c"][:, columns], forward["valid"][:, columns]
        if joint:
            u, group_valid = forward["u"][:, group_columns], forward["group_valid"][:, group_columns]
            cost, phase_cost, group_cost = joint_wrms(c, valid, u, group_valid, observation)
        else:
            cost = wrms(c, valid, phase)
        finite = np.isfinite(cost)
        better = cost < personal_cost
        personal[better] = x[better]
        personal_cost[better] = cost[better]
        winners = offsets + cost.reshape(swarms, particles).argmin(axis=1)
        improved = cost[winners] < global_cost
        rows = winners[improved]
        global_cost[improved] = cost[rows]
        best_x[improved] = x[rows]
        best_solver_c[improved] = forward["c"][rows]
        best_solver_valid[improved] = forward["valid"][rows]
        if joint:
            best_u[improved] = u[rows]
            best_phase_wrms[improved], best_group_wrms[improved] = phase_cost[rows], group_cost[rows]
        if generation == 0 and not np.isfinite(global_cost).all():
            failed = [str(s) for s, good in zip(seeds, np.isfinite(global_cost)) if not good]
            raise RuntimeError(f"no initial particle resolves all observation periods for seed(s) {', '.join(failed)}")
        fitness_s += perf_counter() - begin
        for key in FORWARD_TIMES:
            if key in forward:
                trace.setdefault(key, []).append(forward[key])
        for key, value in (
            ("best_cost", global_cost.copy()), ("best_theta", best_x.copy()), ("best_c", best_solver_c[:, columns].copy()),
            ("valid_models", finite.reshape(swarms, particles).sum(axis=1)), ("local_evaluations", forward["n_eval"]),
        ):
            trace[key].append(value)
        for key in ("fallback_slots", "window_slots", "global_window_slots", "layer_s", "forward_s", "kernel_s",
                    "training_s"):
            trace[key].append(forward[key])
        if joint:
            trace["best_u"].append(best_u.copy())
            trace["best_phase_wrms"].append(best_phase_wrms.copy())
            trace["best_group_wrms"].append(best_group_wrms.copy())
            for key in group_metrics:
                trace[key].append(forward[key])
        if "scan_evaluations" in forward:
            for key in EVALUATION_DIAGNOSTICS:
                trace.setdefault(key, []).append(forward[key])
            if output is not None:
                retain_audit_models(audit, x, forward, generation + 1)
        if generation + 1 < iterations:
            begin = perf_counter()
            r1, r2 = uniforms[generation].reshape(2, -1, dimensions)
            toward_best = (best_x[:, None] - x.reshape(shape)).reshape(-1, dimensions)
            velocity = inertia * velocity + cognitive * r1 * (personal - x) + social * r2 * toward_best
            if solver.prior == shen.PRIOR:
                proposed = shen.feasible_step(x, x + velocity, box)
                velocity = proposed - x
                x = proposed
            else:
                x = x + velocity
                outside = (x < 0.) | (x > 1.)
                np.remainder(x, 1., out=x, where=outside)
            move_s += perf_counter() - begin
        trace["elapsed_s"].append(perf_counter() - started)

    begin = perf_counter()
    training = solver.finish()
    if isinstance(solver, GuidedForward):
        trace["training_s"][-1] += perf_counter() - begin
    trace["elapsed_s"][-1] = perf_counter() - started
    summary = dict(
        particles=particles, iterations=iterations, models=swarms * particles * iterations, prior=solver.prior,
        backend=solver.backend, threads=solver.threads, kernel_sha256=solver.kernel_sha256,
        observation_sha256=observation.fingerprint(), wall_s=trace["elapsed_s"][-1], weights_before=weights_before,
        weights_after=solver.guide.fingerprint(), optimizer_steps_total=solver.guide.steps, training=training,
        equation_evaluations=sum(trace["local_evaluations"]), fallback_slots=sum(trace["fallback_slots"]),
        window_slots=sum(trace["window_slots"]), global_window_slots=sum(trace["global_window_slots"]),
        transfer=solver.transfer_status(), forward_s=sum(trace["forward_s"]),
        kernel_s=sum(trace["kernel_s"]), layer_s=sum(trace["layer_s"]), training_s=sum(trace["training_s"]),
    )
    if "scan_evaluations" in trace:
        summary.update({key: sum(trace[key]) for key in EVALUATION_DIAGNOSTICS})
    if "phase_wall_s" in trace:
        # Charge asynchronous work to its submission and exposed wait only.
        # Device events can overlap feedback/training and are reported separately.
        parts = dict(setup_s=setup_s, layer_s=summary["layer_s"], fitness_s=fitness_s,
                     move_s=move_s, training_s=summary["training_s"])
        parts.update({key: sum(trace.get(key, ())) for key in FORWARD_TIMES})
        parts["other_s"] = summary["wall_s"] - sum(parts.values())
        summary["wall_breakdown_s"] = parts
    swarm_traces = ["best_cost", "best_theta", "best_c", "valid_models"]
    trajectory = dict({key: np.asarray(value) for key, value in trace.items()}, periods=phase.periods,
                      observed=phase.observed, sigma=phase.sigma, solver_periods=solver.periods,
                      best_solver_c=best_solver_c, best_solver_valid=best_solver_valid)
    if joint:
        group = observation.group
        summary.update({key: sum(trace[key]) for key in group_metrics})
        swarm_traces += ["best_u", "best_phase_wrms", "best_group_wrms"]
        trajectory.update(group_periods=group.periods, group_observed=group.observed, group_sigma=group.sigma)
    final = {}
    if capture_final:
        final.update(final_theta=x, final_c=c, final_valid=valid, final_wrms=cost)
        if joint:
            final.update(final_u=u, final_group_valid=group_valid)
        trajectory.update({key: value.reshape(swarms, particles, *value.shape[1:]).copy()
                           for key, value in final.items()})
    if single:
        for key in swarm_traces:
            trajectory[key] = trajectory[key][:, 0]
        for key in ("best_solver_c", "best_solver_valid", *final):
            trajectory[key] = trajectory[key][0]
        summary.update(seed=seeds[0], controls_sha256=digests[0], best_wrms=float(global_cost[0]))
        if joint:
            summary.update(best_phase_wrms=float(best_phase_wrms[0]), best_group_wrms=float(best_group_wrms[0]))
    else:
        summary.update(seeds=list(seeds), controls_sha256=digests, best_wrms=global_cost.tolist())
        if joint:
            summary.update(best_phase_wrms=best_phase_wrms.tolist(), best_group_wrms=best_group_wrms.tolist())
    if audit:
        trajectory["audit_kind"] = np.asarray(list(audit))
        for key in ("theta", "c", "valid", "score", "generation", "particle"):
            trajectory[f"audit_{key}"] = np.asarray([model[key] for model in audit.values()])
    result = InversionResult(trajectory, summary)
    if output is not None:
        result._write(output, solver)
    return result


def dispersion_order(observations):
    """Return the fixed-start path and the symmetric combined-error distances."""
    observations = list(observations)
    if not observations or any(not np.array_equal(obs.periods, observations[0].periods) for obs in observations):
        raise ValueError("dispersion ordering requires the same effective period vector at every site")
    phases, sigma = (np.stack([getattr(obs, key) for obs in observations]) for key in ("observed", "sigma"))
    distances = np.zeros((len(observations), len(observations)))
    for i in range(len(observations) - 1):
        delta = (phases[i] - phases[i + 1:]) / np.hypot(sigma[i], sigma[i + 1:])
        distances[i, i + 1:] = distances[i + 1:, i] = np.sqrt(np.mean(delta**2, axis=1))
    if not np.isfinite(distances).all():
        raise ValueError("nonfinite dispersion distance; check the observed velocities and uncertainties")

    remaining = set(range(1, len(distances)))
    path = [0]
    while remaining:
        following = min(remaining, key=lambda j: (distances[path[-1], j], j))
        path.append(following)
        remaining.remove(following)
    while True:
        best, reversal = -1e-12, None
        for i in range(1, len(path) - 1):
            previous, first = path[i - 1], path[i]
            for j in range(i + 1, len(path)):
                last = path[j]
                change = distances[previous, last] - distances[previous, first]
                if j + 1 < len(path):
                    following = path[j + 1]
                    change += distances[first, following] - distances[last, following]
                if change < best:
                    best, reversal = change, (i, j)
        if reversal is None:
            return path, distances
        i, j = reversal
        path[i:j + 1] = reversed(path[i:j + 1])


def invert_route(sites, output, *, order="dispersion", seed=DEFAULT_SEED, particles=DEFAULT_PARTICLES,
                 iterations=DEFAULT_ITERATIONS, backend="cpu", native_dir=DEFAULT_NATIVE_DIR, workers=8,
                 cuda_threads=16, prior=DEFAULT_PRIOR, checkpoint=None, replay=None, frozen=False,
                 cuda_resident=False, on_cell=None, training_policy=None, guide_architecture=None):
    """Run (site ID, Observation) pairs with one continually updated guide."""
    validate_run(particles, iterations, seed)
    sites = list(sites)
    if not sites:
        raise ValueError("a route must contain at least one site")
    names, observations = zip(*sites)
    if any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in names):
        raise ValueError("site IDs must start with a letter or digit and use only letters, digits, _, . or -")
    if len(set(names)) != len(names):
        raise ValueError("route site IDs must be unique")
    if order == "dispersion":
        sequence, distances = dispersion_order(observations)
        jumps = [float(distances[a, b]) for a, b in zip(sequence, sequence[1:])]
        periods = observations[0].periods
    elif order == "input":
        sequence, jumps = list(range(len(sites))), None
        periods = np.unique(np.concatenate([obs.periods for obs in observations]))
    else:
        raise ValueError("route order must be dispersion or input")

    solver = GuidedForward(periods, backend=backend, native_dir=native_dir, workers=workers,
                           cuda_threads=cuda_threads, prior=prior, seed=seed, checkpoint=checkpoint,
                           replay=replay, frozen=frozen, cuda_resident=cuda_resident,
                           training_policy=training_policy, guide_architecture=guide_architecture)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    seeds = {name: seed + i for i, name in enumerate(names)}
    route = dict(
        order=order, input_order=list(names), visit_order=[names[i] for i in sequence], seeds=seeds,
        periods=periods.tolist(), adjacent_dispersion_distances=jumps, completed=[],
        backend=backend, threads=solver.threads, kernel_sha256=solver.kernel_sha256, prior=prior,
        initial_guide_weights=solver.guide.fingerprint(), particles=particles, iterations=iterations,
        replay=solver.replay_mode, frozen=solver.frozen, guide_architecture=solver.guide.architecture,
        observations={name: obs.fingerprint() for name, obs in sites},
    )
    route_path = output / "route.json"
    write_json(route_path, route)
    for i in sequence:
        name, observation = sites[i]
        result = invert(solver, observation, particles=particles, iterations=iterations, seed=seeds[name],
                        output=output / name)
        route["completed"].append(name)
        write_json(route_path, route)
        if on_cell is not None:
            on_cell(name, result.summary)
    return route
