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

    def __init__(self, periods, seed, device, *, replay_device="cpu"):
        super().__init__()
        self.count, self.device = len(periods), device
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed % (1 << 64))
            self.network = nn.Sequential(nn.Linear(N_PARAMETERS, 128), nn.SiLU(),
                                         nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2 * self.count))
        self.network.to(device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=.002, foreach=True)
        self.replay = ReplayBuffer(GLOBAL_CAPACITY, seed % (1 << 64), device=replay_device)
        self.calibration = ReplayBuffer(CALIBRATION_CAPACITY, (seed + 1) % (1 << 64), device=replay_device)
        self.steps = 0
        self.window_scale = self.radius = None

    @property
    def ready(self):
        return self.radius is not None

    def forward(self, theta):
        center, width = self.network(2. * theta.to(torch.float32) - 1.).chunk(2, dim=1)
        return VELOCITY_CENTER + VELOCITY_SCALE * center, .0025 + WIDTH_SCALE * F.softplus(width)

    @torch.no_grad()
    def hints(self, theta):
        center, width = self(theta)
        width = (width * self.window_scale).clamp(.0025, .25)
        valid = center.isfinite() & (center > 0.) & width.isfinite()
        radii = self.radius.expand_as(center).contiguous()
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

    def fit(self):
        if not len(self.replay):
            return
        for _ in range(96 if self.steps == 0 else 12):
            theta, roots, valid = self.replay.sample(256, self.device)
            center, width = self(theta)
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
        theta, roots, valid = self.calibration.sample(1024, self.device)
        center, width = self(theta)
        error = torch.where(valid, roots - center, torch.nan)
        scale = torch.nanquantile(error.abs() / width, .96, dim=0)
        self.window_scale = scale.nan_to_num(nan=4.).clamp(1., 5.)
        previous_error = torch.diff(error, dim=1).abs()
        radius = torch.nanquantile(previous_error, .9, dim=0) if self.count > 1 else error.new_empty(0)
        first = torch.nanquantile(error[:, 0].abs(), .7).nan_to_num(nan=.08).clamp(.008, .18)
        self.radius = torch.cat((first.reshape(1), radius.nan_to_num(nan=.025).clamp(.004, .025))).double()

    def fingerprint(self):
        digest = sha256()
        for value in self.network.parameters():
            digest.update(value.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def checkpoint(self):
        return dict(weights=self.network.state_dict(), optimizer=self.optimizer.state_dict(), steps=self.steps,
                    window_scale=self.window_scale, radius=self.radius, replay=self.replay.state_dict(),
                    calibration=self.calibration.state_dict())

    def restore(self, state):
        self.network.load_state_dict(state["weights"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.steps = state["steps"]
        shapes = ((N_PARAMETERS,), (self.count,), (self.count,))
        self.replay = ReplayBuffer.from_state(state["replay"], shapes, device=self.replay.device)
        self.calibration = ReplayBuffer.from_state(state["calibration"], shapes, device=self.calibration.device)
        window_scale, radius = state["window_scale"], state["radius"]
        if (window_scale is None) != (radius is None):
            raise ValueError("incomplete global window calibration")
        if radius is not None:
            for value in (window_scale, radius):
                if value.shape != (self.count,) or not (value.isfinite() & (value > 0.)).all():
                    raise ValueError("invalid global window calibration")
            self.window_scale, self.radius = window_scale.to(self.device), radius.to(self.device)
