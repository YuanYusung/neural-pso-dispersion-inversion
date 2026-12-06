"""Learn root brackets from the physical forward solves."""

from hashlib import sha256
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F


LAYER_SIZES = (36, 64, 64, 2)
WEIGHT_SHAPES = tuple(shape for din, dout in zip(LAYER_SIZES, LAYER_SIZES[1:])
                      for shape in ((din, dout), (dout,)))


class LiveBracketGuide(torch.nn.Module):
    """Predict a residual center and positive half-width with an FP32 MLP."""

    def __init__(self, weights, calibration, device):
        super().__init__()
        self.weights = torch.nn.ParameterList([
            torch.nn.Parameter(torch.from_numpy(weight.copy()).to(device)) for weight in weights
        ])
        self.optimizer = torch.optim.Adam(self.weights, lr=.001, foreach=True)
        self.calibration = calibration
        self.radius = self.first_width = None
        self.steps = 0

    @classmethod
    def cold(cls, seed, device):
        rng = np.random.default_rng(seed)
        weights = []
        for din, dout in zip(LAYER_SIZES, LAYER_SIZES[1:]):
            weights.extend((rng.normal(0, np.sqrt(2 / din), (din, dout)).astype(np.float32),
                            np.zeros(dout, dtype=np.float32)))
        weights[-2].fill(0)
        return cls(weights, 1.0, device)

    @property
    def ready(self):
        return self.steps > 0 or self.radius is not None

    def forward(self, x):
        w0, b0, w1, b1, w2, b2 = self.weights
        h = x @ w0 + b0
        h = h * torch.sigmoid(h.clamp(-35, 35))
        h = h @ w1 + b1
        h = h * torch.sigmoid(h.clamp(-35, 35))
        return h @ w2 + b2

    @torch.no_grad()
    def hints(self, x, base, scale):
        prediction = self(x)
        center = base + scale * prediction[..., 0]
        width = (self.calibration * scale * (F.softplus(prediction[..., 1]) + .01)).clamp_min(.00005)
        radii = None
        if self.radius is not None:
            defaults = self.radius.clone()
            defaults[0] = 1.5 * self.first_width
            radii = defaults[None, :].expand_as(center).contiguous()
        return center.contiguous(), width.contiguous(), radii

    def fingerprint(self):
        digest = sha256()
        for weight in self.weights:
            digest.update(weight.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def fit(self, x, base, scale, roots, valid, steps):
        # Reserve the last eighth of this update for bracket calibration.
        n = len(x)
        split = max(1, n - max(1, n // 8))
        label = torch.where(valid, (roots - base) / scale, 0.).to(torch.float32)
        physical_scale = scale.to(torch.float32)
        stride = max(1, split // 192)
        for iteration in range(steps):
            row = slice(iteration % stride, split, stride)
            mask = valid[row]
            prediction = self(x[row])
            diff = prediction[..., 0] - label[row]
            width = F.softplus(prediction[..., 1]) + .01
            width_error = diff.detach().abs() - width
            loss = F.huber_loss(prediction[..., 0], label[row], reduction="none")
            pinball = torch.maximum(.9 * width_error, -.1 * width_error)
            total = ((loss + .3 * pinball) * mask).sum() / mask.sum().clamp_min(1)
            physical_diff = diff * physical_scale[row]
            increment = (physical_diff[:, 1:] - physical_diff[:, :-1]) / .025
            paired = mask[:, 1:] & mask[:, :-1]
            slope = F.smooth_l1_loss(increment, torch.zeros_like(increment), reduction="none", beta=.25)
            first = (loss[:, 0] * mask[:, 0]).sum() / mask[:, 0].sum().clamp_min(1)
            total = total + 2. * (slope * paired).sum() / paired.sum().clamp_min(1) + .5 * first
            self.optimizer.zero_grad(set_to_none=True)
            total.backward()
            self.optimizer.step()
            self.steps += 1
        self.calibrate(x[split:], base[split:], scale[split:], roots[split:], valid[split:])

    @torch.no_grad()
    def calibrate(self, x, base, scale, roots, valid):
        if len(x) < 2:
            return
        prediction = self(x)
        residual = roots - (base + scale * prediction[..., 0])
        radius = residual.new_tensor([.0125])
        if residual.shape[1] > 1:
            paired = valid[:, 1:] & valid[:, :-1]
            gap = (residual[:, 1:] - residual[:, :-1]).abs()
            q = torch.nanquantile(torch.where(paired, gap, torch.nan), .88, dim=0)
            radius = torch.cat((radius, (q.nan_to_num(nan=.0125) * 1.15 + .0015).clamp(.0025, .018)))
        first = torch.nanquantile(torch.where(valid[:, 0], residual[:, 0].abs(), torch.nan), .995)
        first = ((first.nan_to_num(nan=.06) + .006) / 1.5).clamp(.008, .042)
        self.radius = radius if self.radius is None else .5 * self.radius + .5 * radius
        self.first_width = first if self.first_width is None else .5 * self.first_width + .5 * first

    def save(self, path, periods, *, transfer=None):
        """Write a portable checkpoint using the original PSO state fields."""
        path = Path(path)
        with TemporaryDirectory(prefix=".guide-", dir=path.parent) as folder:
            temporary = Path(folder) / path.name
            state = dict(weights=self.state_dict(), optimizer=self.optimizer.state_dict(),
                         radius=self.radius, first_width=self.first_width, calibration=self.calibration,
                         optimizer_steps=self.steps, periods=torch.from_numpy(periods.copy()))
            if transfer is not None:
                state["transfer"] = transfer
            torch.save(state, temporary)
            temporary.replace(path)

    @staticmethod
    def read_checkpoint(path):
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, pickle.UnpicklingError, RuntimeError, AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"cannot load a PSO guide checkpoint from {path}: {exc}") from exc

    @classmethod
    def load(cls, path, periods, device):
        return cls.from_checkpoint(cls.read_checkpoint(path), periods, device)

    @classmethod
    def from_checkpoint(cls, state, periods, device):
        try:
            archived_periods = state["periods"].numpy()
            weights = [state["weights"][f"weights.{i}"] for i in range(len(WEIGHT_SHAPES))]
            calibration = float(state["calibration"])
            steps = int(state["optimizer_steps"])
            radius, first = state["radius"], state["first_width"]
            optimizer = state["optimizer"]
        except (RuntimeError, AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid PSO guide checkpoint: {exc}") from exc
        if not np.array_equal(archived_periods, periods):
            raise ValueError("checkpoint periods must equal the forward solver period grid")
        if any(not torch.is_tensor(weight) or weight.shape != shape or weight.dtype != torch.float32
               or not weight.isfinite().all() for weight, shape in zip(weights, WEIGHT_SHAPES)):
            raise ValueError("checkpoint contains invalid bracket-network weights")
        if not np.isfinite(calibration) or calibration <= 0 or steps < 0:
            raise ValueError("checkpoint contains invalid calibration or optimizer step count")
        if (radius is None) != (first is None):
            raise ValueError("checkpoint must contain both nested radius fields or neither")
        if radius is not None:
            for field, shape in ((radius, (len(periods),)), (first, ())):
                if not torch.is_tensor(field) or field.shape != shape or not (field.isfinite() & (field > 0)).all():
                    raise ValueError("checkpoint contains invalid nested bracket radii")
        guide = cls([weight.numpy() for weight in weights], calibration, device)
        guide.optimizer.load_state_dict(optimizer)
        guide.steps = steps
        if radius is not None:
            guide.radius, guide.first_width = radius.to(device), first.to(device)
        return guide
