"""Global-best PSO and sequential transfer across observed dispersion curves."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .forward import GuidedForward, period_grid
from .models import BOUNDS, DEFAULT_PRIOR, N_PARAMETERS
from .native import DEFAULT_NATIVE_DIR


DEFAULT_SEED = 2025
DEFAULT_PARTICLES = 1024
DEFAULT_ITERATIONS = 100
PSO_COEFFICIENTS = (.5, .5, .5)


def _array_digest(arrays):
    digest = sha256()
    for array in arrays:
        digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class Observation:
    """Measured phase velocities and positive one-sigma errors in km/s."""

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


def controls(seed, particles, iterations, prior):
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(particles, N_PARAMETERS))
    # Initialize velocities in physical units and map them into the unit prior.
    velocity = rng.uniform(size=x.shape) / np.diff(BOUNDS[prior], axis=1).ravel()
    uniforms = rng.uniform(size=(iterations - 1, 2, particles, N_PARAMETERS))
    return x, velocity, uniforms, _array_digest((x, velocity, uniforms))


def wrms(c, valid, observation):
    """Reject any particle missing a period used in the objective."""
    # Preserve the PSO summation order of the original period-mask indexing.
    residual = (np.asfortranarray(c) - observation.observed) / observation.sigma
    complete = np.all(valid & np.isfinite(residual), axis=1)
    return np.where(complete, np.sqrt(np.mean(residual**2, axis=1)), np.inf)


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
            solver.save_checkpoint(temporary / "guide_after.pt")
            write_json(temporary / "summary.json", self.summary)
            for name in ("trajectory.npz", "guide_after.pt", "summary.json"):
                (temporary / name).replace(path / name)


def invert(solver, observation, *, particles=DEFAULT_PARTICLES, iterations=DEFAULT_ITERATIONS,
           seed=DEFAULT_SEED, output=None):
    """Invert one observation with fresh particles and the solver's current guide."""
    validate_run(particles, iterations, seed)
    columns = measurement_columns(solver.periods, observation)
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)

    solver.reset_history()
    weights_before = solver.guide.fingerprint()
    started = perf_counter()
    x, velocity, uniforms, control_sha256 = controls(seed, particles, iterations, solver.prior)
    personal = x.copy()
    personal_cost = np.full(particles, np.inf)
    global_cost = np.inf
    trace = {key: [] for key in ("best_cost", "best_theta", "best_c", "elapsed_s", "valid_models",
                                "local_evaluations", "fallback_slots", "window_slots", "global_window_slots", "layer_s",
                                "forward_s", "kernel_s", "training_s")}
    inertia, cognitive, social = PSO_COEFFICIENTS
    for generation in range(iterations):
        forward = solver.solve(x)
        c, valid = forward["c"][:, columns], forward["valid"][:, columns]
        cost = wrms(c, valid, observation)
        finite = np.isfinite(cost)
        better = cost < personal_cost
        personal[better] = x[better]
        personal_cost[better] = cost[better]
        winner = int(np.argmin(cost))
        if cost[winner] < global_cost:
            global_cost, best_x, best_c = cost[winner], x[winner].copy(), c[winner].copy()
        if not np.isfinite(global_cost):
            raise RuntimeError("the first swarm has no particle with all observation periods resolved")
        for key, value in (
            ("best_cost", global_cost), ("best_theta", best_x), ("best_c", best_c),
            ("valid_models", int(finite.sum())), ("local_evaluations", forward["n_eval"]),
        ):
            trace[key].append(value)
        for key in ("fallback_slots", "window_slots", "global_window_slots", "layer_s", "forward_s", "kernel_s",
                    "training_s"):
            trace[key].append(forward[key])
        if generation + 1 < iterations:
            r1, r2 = uniforms[generation]
            velocity = inertia * velocity + cognitive * r1 * (personal - x) + social * r2 * (best_x - x)
            proposal = x + velocity
            x = np.where((proposal < 0) | (proposal > 1), proposal % 1, proposal)
        trace["elapsed_s"].append(perf_counter() - started)

    begin = perf_counter()
    training = solver.finish()
    trace["training_s"][-1] += perf_counter() - begin
    trace["elapsed_s"][-1] = perf_counter() - started
    summary = dict(
        seed=seed, particles=particles, iterations=iterations, models=particles * iterations, prior=solver.prior,
        backend=solver.backend, threads=solver.threads, kernel_sha256=solver.kernel_sha256,
        controls_sha256=control_sha256, observation_sha256=observation.fingerprint(),
        best_wrms=float(global_cost), wall_s=trace["elapsed_s"][-1], weights_before=weights_before,
        weights_after=solver.guide.fingerprint(), optimizer_steps_total=solver.guide.steps, training=training,
        equation_evaluations=sum(trace["local_evaluations"]), fallback_slots=sum(trace["fallback_slots"]),
        window_slots=sum(trace["window_slots"]), global_window_slots=sum(trace["global_window_slots"]),
        transfer=solver.transfer_status(), forward_s=sum(trace["forward_s"]),
        kernel_s=sum(trace["kernel_s"]), layer_s=sum(trace["layer_s"]), training_s=sum(trace["training_s"]),
    )
    result = InversionResult(
        dict({key: np.asarray(value) for key, value in trace.items()}, periods=observation.periods,
             observed=observation.observed, sigma=observation.sigma, solver_periods=solver.periods),
        summary,
    )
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
                 cuda_threads=16, prior=DEFAULT_PRIOR, checkpoint=None, replay=None, frozen=False, on_cell=None):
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
                           replay=replay, frozen=frozen)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    seeds = {name: seed + i for i, name in enumerate(names)}
    route = dict(
        order=order, input_order=list(names), visit_order=[names[i] for i in sequence], seeds=seeds,
        periods=periods.tolist(), adjacent_dispersion_distances=jumps, completed=[],
        backend=backend, threads=solver.threads, kernel_sha256=solver.kernel_sha256, prior=prior,
        initial_guide_weights=solver.guide.fingerprint(), particles=particles, iterations=iterations,
        replay=solver.replay_mode, frozen=solver.frozen,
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
