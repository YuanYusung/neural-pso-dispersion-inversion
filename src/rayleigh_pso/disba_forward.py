"""Unmodified disba phase dispersion with the packed implicit group solver."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .forward import PackedGroupVelocity, period_grid
from .models import BOUNDS, DEFAULT_PRIOR, full_layers
from .native import DEFAULT_NATIVE_DIR


class DisbaGroupForward:
    """Reuse disba Rayleigh M0 roots for CPU phase/group modeling and inversion."""

    backend = "disba-packed-group"

    def __init__(self, periods, group_periods, *, workers=8, native_dir=DEFAULT_NATIVE_DIR, prior=DEFAULT_PRIOR,
                 analytic=True):
        from disba import DispersionError, PhaseDispersion

        if prior not in BOUNDS:
            raise ValueError(f"unknown model prior {prior!r}")
        self.periods, self.group_periods = period_grid(periods), period_grid(group_periods)
        self._columns = np.searchsorted(self.periods, self.group_periods)
        if (np.any(self._columns == len(self.periods))
                or not np.array_equal(self.periods[self._columns], self.group_periods)):
            raise ValueError("group periods must be included in the phase solve grid")
        self._group = PackedGroupVelocity(self.group_periods, workers=1, native_dir=native_dir, prior=prior,
                                          analytic=analytic)
        self.group_method = "analytic_fp64" if analytic else "stencil"
        self.threads, self.prior = workers, prior
        self._group_solve = partial(self._group.solve, validate=False)
        self._phase_solver, self._dispersion_error = PhaseDispersion, DispersionError
        source_path = Path(import_module("disba._cps._surf96").__file__)
        self.disba_sha256 = sha256(source_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.kernel_sha256 = sha256(self._group.path.read_bytes()).hexdigest()
        self.disba_version = version("disba")
        self.guide = SimpleNamespace(steps=0, fingerprint=lambda: None)
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self.reset_history()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._pool.shutdown()

    def reset_history(self):
        self.models = self.phase_retries = 0
        self.phase_s = 0.

    def finish(self):
        return {}

    def transfer_status(self):
        return dict(disba_version=self.disba_version, disba_phase_sha256=self.disba_sha256,
                    models_evaluated=self.models, phase_retries=self.phase_retries, phase_s=self.phase_s,
                    phase_evaluations_counted=False, cpu_group_method=self.group_method)

    def _phase(self, model):
        solver = self._phase_solver(*np.ascontiguousarray(model.T), algorithm="dunkin", dc=.005)
        phase = np.full_like(self.periods, np.nan)

        def evaluate(periods):
            answer = solver(periods, mode=0, wave="rayleigh")
            phase[np.searchsorted(self.periods, answer.period)] = answer.velocity

        try:
            evaluate(self.periods)
            return phase, 0
        except self._dispersion_error:
            for i in range(len(self.periods)):
                try:
                    evaluate(self.periods[i:i+1])
                except self._dispersion_error:
                    continue
            return phase, len(self.periods)

    def solve(self, theta):
        started = perf_counter()
        models = full_layers(theta, self.prior)
        layer_s = perf_counter() - started
        started = perf_counter()
        values, retries = zip(*self._pool.map(self._phase, models))
        phase_s = perf_counter() - started
        c = np.stack(values)
        valid = np.isfinite(c) & (c > 0.) & (c < models[:, -1:, 2])
        c = np.where(valid, c, np.nan)
        group_started = perf_counter()
        # Both stages use the same workers, so an idle OpenMP team cannot
        # contend with disba's threads during the next phase search.
        chunks = min(self.threads, len(models))
        parts = list(self._pool.map(self._group_solve, np.array_split(models, chunks),
                                   np.array_split(c[:, self._columns], chunks)))
        group = dict(u=np.concatenate([part["u"] for part in parts]),
                     group_valid=np.concatenate([part["group_valid"] for part in parts]),
                     group_evaluations=sum(part["group_evaluations"] for part in parts),
                     group_failed_slots=sum(part["group_failed_slots"] for part in parts),
                     group_s=perf_counter()-group_started)
        forward_s = perf_counter() - started
        self.phase_s += phase_s
        self.phase_retries += sum(retries)
        self.models += len(models)
        return dict(c=c, valid=valid, **group, n_eval=group["group_evaluations"], layer_s=layer_s,
                    forward_s=forward_s, kernel_s=phase_s+group["group_s"], training_s=0.,
                    phase_wall_s=phase_s, group_wall_s=group["group_s"],
                    fallback_slots=0, window_slots=0, global_window_slots=0)
