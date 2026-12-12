"""Whole-curve Rayleigh bracket predictions without particle history."""

from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F

from .models import N_PARAMETERS
from .replay import ReplayBuffer


GLOBAL_CAPACITY = 8192
CALIBRATION_CAPACITY = 1024
VELOCITY_CENTER = 3.5
VELOCITY_SCALE = .5
WIDTH_SCALE = .04


class GlobalBracketGuide(nn.Module):
    """Learn absolute phase velocities and half-widths on one period grid."""

    def __init__(self, periods, seed, device, *, replay_device="cpu", refine=False, parameters=N_PARAMETERS):
        super().__init__()
        self.count, self.device = len(periods), device
        self.parameters_in = parameters
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed % (1 << 64))
            self.network = nn.Sequential(nn.Linear(parameters, 128), nn.SiLU(),
                                         nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2 * self.count))
        self.network.to(device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=.002, foreach=True)
        self.replay = ReplayBuffer(GLOBAL_CAPACITY, seed % (1 << 64), device=replay_device)
        self.calibration = ReplayBuffer(CALIBRATION_CAPACITY, (seed + 1) % (1 << 64), device=replay_device)
        self.steps = 0
        self.window_scale = self.radius = None
        self.refine = refine
        self.residual_weights = None
        self.cross_terms = torch.triu_indices(parameters, parameters, device=device) if refine else None

    @property
    def ready(self):
        return self.radius is not None

    def _base_prediction(self, theta):
        center, width = self.network(2. * theta.to(torch.float32) - 1.).chunk(2, dim=1)
        return VELOCITY_CENTER + VELOCITY_SCALE * center, .0025 + WIDTH_SCALE * F.softplus(width)

    def _quadratic_features(self, theta):
        x = 2. * theta.to(torch.float32) - 1.
        a, b = self.cross_terms
        return torch.cat((torch.ones_like(x[:, :1]), x, x[:, a] * x[:, b]), dim=1)

    def forward(self, theta):
        center, width = self._base_prediction(theta)
        if self.residual_weights is not None:
            center = center + self._quadratic_features(theta) @ self.residual_weights
        return center, width

    @torch.no_grad()
    def hints(self, theta):
        center, width = self(theta)
        width = (width * self.window_scale).clamp(.0025, .25)
        valid = center.isfinite() & (center > 0.) & width.isfinite()
        # The solver can tighten a first-period hint in place. A one-model
        # expansion is already contiguous and would alias the calibration.
        radii = self.radius.expand_as(center).clone(memory_format=torch.contiguous_format)
        return (torch.where(valid, center, torch.nan).to(torch.float64).contiguous(),
                torch.where(valid, width, torch.nan).to(torch.float64).contiguous(), radii)

    def observe(self, theta, roots, valid):
        """Add first-generation rows solved without any windows."""
        rows = valid.any(1).nonzero(as_tuple=True)[0]
        data = theta[rows].to(torch.float32), roots[rows].to(torch.float32), valid[rows]
        # A row belongs to just one reservoir for its entire lifetime.
        held = torch.arange(len(rows), device=rows.device) % 8 == 0
        if len(rows) == 1 and not len(self.replay):
            held.zero_()
        self.calibration.append(tuple(value[held] for value in data))
        self.replay.append(tuple(value[~held] for value in data))

    def fit(self, *, steps, batch_size=128):
        if not len(self.replay):
            return
        for _ in range(steps):
            theta, roots, valid = self.replay.sample(batch_size, self.device)
            center, width = self._base_prediction(theta)
            error = torch.where(valid, center - torch.nan_to_num(roots), 0.)
            normalized = error / WIDTH_SCALE
            absolute = F.smooth_l1_loss(normalized, torch.zeros_like(error), reduction="none", beta=.5)
            width_error = (error.detach().abs() - width) / WIDTH_SCALE
            pinball = torch.maximum(.9 * width_error, -.1 * width_error)
            total = ((absolute + .2 * pinball) * valid).sum() / valid.sum().clamp_min(1)
            first = absolute[:, 0].sum() / valid[:, 0].sum().clamp_min(1)
            pairs = valid[:, 1:] & valid[:, :-1]
            change = normalized[:, 1:] - normalized[:, :-1]
            curve = F.smooth_l1_loss(change, torch.zeros_like(change), reduction="none", beta=.5)
            total = total + .4 * first + .35 * (curve * pairs).sum() / pairs.sum().clamp_min(1)
            self.optimizer.zero_grad(set_to_none=True)
            total.backward()
            self.optimizer.step()
            self.steps += 1
        self.calibrate()

    @torch.no_grad()
    def calibrate(self):
        if len(self.calibration) < 4:
            return
        held_out = self.calibration.evenly_spaced if self.refine else self.calibration.sample
        theta, roots, valid = held_out(CALIBRATION_CAPACITY, self.device)
        center, width = self._base_prediction(theta)
        error = torch.where(valid, roots - center, torch.nan)
        if self.refine:
            error = self._calibrate_residual(theta, error)
        scale = torch.nanquantile(error.abs() / width, .96, dim=0)
        self.window_scale = scale.nan_to_num(nan=4.).clamp(1., 5.)
        previous_error = torch.diff(error, dim=1).abs()
        radius = torch.nanquantile(previous_error, .9, dim=0) if self.count > 1 else error.new_empty(0)
        first = torch.nanquantile(error[:, 0].abs(), .7).nan_to_num(nan=.08).clamp(.008, .18)
        self.radius = torch.cat((first.reshape(1), radius.nan_to_num(nan=.025).clamp(.004, .025))).double()

    def _calibrate_residual(self, theta, error):
        self.residual_weights = None
        if len(self.replay) < 64 or len(theta) < 16:
            return error
        x, roots, valid = self.replay.evenly_spaced(1024, self.device)
        center, _ = self._base_prediction(x)
        features = self._quadratic_features(x)
        diagonal = torch.eye(features.shape[1], device=self.device, dtype=features.dtype)
        errors = torch.where(valid, roots - center, 0.)
        rows = []
        for used, target in zip(valid.T.split(32), errors.T.split(32)):
            design = features[None] * used[:, :, None]
            penalty = .015 * used.sum(1).clamp_min(1)
            gram = design.mT @ design + penalty[:, None, None] * diagonal
            fit = torch.linalg.solve(gram, design.mT @ target[..., None])
            rows.append(fit.squeeze(-1))
        coefficients = torch.cat(rows).T.contiguous()
        corrected = error - self._quadratic_features(theta) @ coefficients

        # Fit on replay, accept against independent roots. Both the first
        # bracket and the period-to-period continuation must benefit.
        first = torch.nanquantile(error[:, 0].abs(), .9)
        next_first = torch.nanquantile(corrected[:, 0].abs(), .9)
        increments = torch.diff(error, dim=1)
        next_increments = torch.diff(corrected, dim=1)
        if next_first < first and (self.count == 1 or
                                   torch.nanmean(next_increments.abs()) <= torch.nanmean(increments.abs())):
            self.residual_weights = coefficients
            return corrected
        return error

    def fingerprint(self):
        digest = sha256()
        for value in self.network.parameters():
            digest.update(value.detach().cpu().numpy().tobytes())
        if self.residual_weights is not None:
            digest.update(self.residual_weights.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def checkpoint(self):
        state = dict(weights=self.network.state_dict(), optimizer=self.optimizer.state_dict(), steps=self.steps,
                     window_scale=self.window_scale, radius=self.radius, replay=self.replay.state_dict(),
                     calibration=self.calibration.state_dict())
        if self.refine:
            state["residual_weights"] = self.residual_weights
        return state

    def restore(self, state):
        self.network.load_state_dict(state["weights"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.steps = state["steps"]
        shapes = ((self.parameters_in,), (self.count,), (self.count,))
        self.replay = ReplayBuffer.from_state(state["replay"], shapes, device=self.replay.device)
        self.calibration = ReplayBuffer.from_state(state["calibration"], shapes, device=self.calibration.device)
        window_scale, radius = state["window_scale"], state["radius"]
        self.window_scale = self.radius = self.residual_weights = None
        if (window_scale is None) != (radius is None):
            raise ValueError("incomplete global window calibration")
        if radius is not None:
            for value in (window_scale, radius):
                if value.shape != (self.count,) or not (value.isfinite() & (value > 0.)).all():
                    raise ValueError("invalid global window calibration")
            self.window_scale, self.radius = window_scale.to(self.device), radius.to(self.device)
        if self.refine:
            residual = state.get("residual_weights")
            if residual is not None:
                terms = 1 + self.parameters_in + self.cross_terms.shape[1]
                if (not torch.is_tensor(residual) or residual.shape != (terms, self.count)
                        or residual.dtype != torch.float32
                        or not residual.isfinite().all() or not self.ready):
                    raise ValueError("invalid global residual weights")
                self.residual_weights = residual.to(self.device)
            elif "residual_weights" not in state and self.ready:
                self.calibrate()
