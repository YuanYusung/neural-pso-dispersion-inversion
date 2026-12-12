"""Learn root brackets from the physical forward solves."""

from hashlib import sha256
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from .models import N_PARAMETERS


GUIDE_INPUT_SIZE = 2 * N_PARAMETERS + 10
# Retain tensor layouts for loading historical checkpoints only.
_CHECKPOINT_LAYOUTS = {"64x2": (64, False), "96x2": (96, False), "64x3": (64, True), "96x3": (96, True)}
DEFAULT_GUIDE_ARCHITECTURE = "64x2"


def _weight_shapes(architecture, input_size=GUIDE_INPUT_SIZE):
    width, residual = _CHECKPOINT_LAYOUTS[architecture]
    # Keep the original output head at indices 4 and 5 in all checkpoints.
    shapes = ((input_size, width), (width,), (width, width), (width,), (width, 2), (2,))
    return shapes + ((width, width), (width,)) if residual else shapes


class LiveBracketGuide(torch.nn.Module):
    """Predict a residual center and positive half-width with an FP32 MLP."""

    def __init__(self, weights, calibration, device, *, architecture=DEFAULT_GUIDE_ARCHITECTURE, motion_scaled=False):
        super().__init__()
        self.architecture = architecture
        self.input_size = weights[0].shape[0]
        self.parameter_count = (self.input_size - 10) // 2
        self.weights = torch.nn.ParameterList([
            torch.nn.Parameter(torch.from_numpy(weight.copy()).to(device)) for weight in weights
        ])
        self.optimizer = torch.optim.Adam(self.weights, lr=.001, foreach=True)
        self.calibration = calibration
        self.motion_scaled = motion_scaled
        self.radius = self.first_width = self.absolute_radius = None
        self.motion_head = None
        self.steps = 0

    @classmethod
    def cold(cls, seed, device, *, motion_scaled=False,
             input_size=GUIDE_INPUT_SIZE):
        architecture = DEFAULT_GUIDE_ARCHITECTURE
        rng = np.random.default_rng(seed)
        weights = [np.zeros(shape, dtype=np.float32) for shape in _weight_shapes(architecture, input_size)]
        for i in (0, 2):
            weight = weights[i]
            weight[:] = rng.normal(0., np.sqrt(2 / len(weight)), weight.shape)
        return cls(weights, 1., device, architecture=architecture, motion_scaled=motion_scaled)

    @property
    def ready(self):
        return self.steps > 0 or self.radius is not None

    def forward(self, x):
        return self.project(x, self.weights)

    @staticmethod
    def project(x, weights):
        w0, b0, w1, b1, out, output_bias, *residual = weights
        if residual:
            inference = not torch.is_grad_enabled()
            for weight, shift in ((w0, b0), (w1, b1)):
                x = (x @ weight).add_(shift)
                gate = x.clamp(-35, 35).sigmoid_()
                x = x.mul_(gate) if inference else x * gate
            residual_weights, residual_bias = residual
            h = (x @ residual_weights).add_(residual_bias)
            return ((x + h * h.clamp(-35, 35).sigmoid()) @ out).add_(output_bias)
        if x.device.type == "cpu" and not torch.is_grad_enabled():
            # The hidden activations have no consumers after each inference layer.
            for weight, bias in ((w0, b0), (w1, b1)):
                x = (x @ weight).add_(bias)
                x.mul_(x.clamp(-35, 35).sigmoid_())
            return (x @ out).add_(output_bias)
        h = x @ w0 + b0
        h = h * torch.sigmoid(h.clamp(-35, 35))
        h = h @ w1 + b1
        h = h * torch.sigmoid(h.clamp(-35, 35))
        return h @ out + output_bias

    def condition_on_motion(self, x):
        if not self.motion_scaled:
            return x, None
        # The first block is 5*dtheta and the third is the change at four sampled depths.
        a = self.parameter_count
        motion = x[..., :a].abs().amax(dim=-1, keepdim=True).clamp_max(1.)
        normalizer = motion.clamp_min(1e-5)
        b, c = 2 * a, 2 * a + 4
        if x.device.type == "cpu" and not torch.is_grad_enabled():
            conditioned = x.clone()
            conditioned[..., :a].div_(normalizer)
            conditioned[..., b:c].div_(normalizer)
            return conditioned.clamp_(-8, 8), motion.squeeze(-1)
        conditioned = torch.cat((x[..., :a] / normalizer, x[..., a:b],
                                 x[..., b:c] / normalizer, x[..., c:]), dim=-1).clamp(-8, 8)
        return conditioned, motion.squeeze(-1)

    @torch.no_grad()
    def hints(self, x, base, scale, *, project=None):
        inputs, motion = self.condition_on_motion(x)
        prediction = self(inputs) if project is None else project(inputs)
        residual_scale = scale if motion is None else scale * motion
        center = base + residual_scale * self.corrected(inputs, prediction)
        # The previous-root guard checks the absolute curve. The trial step is
        # calibrated for the error in its period-to-period increment.
        width = self.calibration * scale * (F.softplus(prediction[..., 1]) + .01)
        radii = None
        if self.radius is not None:
            defaults = self.radius.clone()
            defaults[0] = 1.5 * self.first_width
            radii = defaults[None, :].expand_as(center)
            if motion is not None:
                radii = 2.5 * (radii * motion).clamp_min(2e-7)
            radii = radii.contiguous()
        width = width.clamp_min(.00005 if motion is None else .0015)
        return center.contiguous(), width.contiguous(), radii

    def fingerprint(self):
        digest = sha256()
        for weight in self.weights:
            digest.update(weight.detach().cpu().numpy().tobytes())
        if self.motion_head is not None:
            digest.update(self.motion_head.cpu().numpy().tobytes())
        return digest.hexdigest()

    def corrected(self, inputs, prediction):
        center = prediction[..., 0]
        if self.motion_head is not None:
            center = center + inputs[:, 0, :self.parameter_count] @ self.motion_head
        return center

    @torch.no_grad()
    def fit_motion_head(self, inputs, label, valid, split):
        """Fit a period-specific linear skip from the shared particle displacement."""
        self.motion_head = None
        if split < self.parameter_count or len(inputs) - split < 4:
            return
        # These columns repeat across periods. One small ridge solve per period
        # fits the MLP's remaining error without backpropagating through the head.
        step = inputs[:, 0, :self.parameter_count]
        residual = label - self(inputs)[..., 0]
        train = step[:split]
        mask = valid[:split].T
        design = train[None] * mask[..., None]
        penalty = .02 * mask.sum(1).clamp_min(1)
        eye = torch.eye(self.parameter_count, dtype=step.dtype, device=step.device)
        gram = design.mT @ design + penalty[:, None, None] * eye
        target = torch.where(mask, residual[:split].T.clamp(-6., 6.), 0.)
        weights = torch.linalg.solve(gram, design.mT @ target[..., None]).squeeze(-1).T.contiguous()
        # Accept the whole curve together. Independently switching adjacent
        # periods on and off can introduce steps into a smooth prediction.
        known = valid[split:]
        before = torch.where(known, residual[split:], 0.)
        after = torch.where(known, before - step[split:] @ weights, 0.)
        pairs = known[:, 1:] & known[:, :-1]

        def score(error):
            return (error.abs().sum() + 2. * (torch.diff(error, dim=1).abs() * pairs).sum()
                    + error.shape[1] * error[:, 0].abs().sum())

        if score(after) < .98 * score(before):
            self.motion_head = weights

    @torch.no_grad()
    def temporal_step(self, width, motion, limit):
        """A first secant spacing from the predicted width and held-out errors."""
        normalized = (5. * motion).clamp_max(1.) if self.motion_scaled else torch.ones_like(motion)
        learned = width * normalized
        if self.absolute_radius is not None:
            absolute = self.absolute_radius * normalized
            learned = .5 * (learned + absolute)
        return torch.minimum(learned.nan_to_num(nan=.0005).clamp_min(2e-8), .5 * limit)

    @staticmethod
    def training_count(n):
        # Reserve the last eighth of this update for bracket calibration.
        return max(1, n - max(1, n // 8))

    def fit(self, x, base, scale, roots, valid, steps, *, slope_weight=2.):
        split = self.training_count(len(x))
        inputs, motion = self.condition_on_motion(x)
        target_scale = scale
        if motion is not None:
            valid = valid & (motion >= 1e-5)
            target_scale = scale * motion.clamp_min(1e-5)
        label = torch.where(valid, (roots - base) / target_scale, 0.).to(torch.float32)
        physical_scale = scale.to(torch.float32)
        stride = max(1, split // 192)
        for iteration in range(steps):
            row = slice(iteration % stride, split, stride)
            mask = valid[row]
            prediction = self(inputs[row])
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
            total = total + slope_weight * (slope * paired).sum() / paired.sum().clamp_min(1) + .5 * first
            self.optimizer.zero_grad(set_to_none=True)
            total.backward()
            self.optimizer.step()
            self.steps += 1
        self.fit_motion_head(inputs, label, valid, split)
        self.calibrate(x[split:], base[split:], scale[split:], roots[split:], valid[split:])

    @torch.no_grad()
    def calibrate(self, x, base, scale, roots, valid):
        if len(x) < 2:
            return
        inputs, motion = self.condition_on_motion(x)
        prediction = self.corrected(inputs, self(inputs))
        if motion is None:
            residual = roots - (base + scale * prediction)
        else:
            valid = valid & (motion >= 1e-5)
            residual = (roots - base) / motion.clamp_min(1e-5) - scale * prediction
        absolute = torch.nanquantile(torch.where(valid, residual.abs(), torch.nan), .9, dim=0)
        initial = torch.full_like(absolute, .006) if self.absolute_radius is None else self.absolute_radius
        absolute = torch.where(absolute.isfinite(), absolute.clamp(1e-6, .25), initial)
        self.absolute_radius = .5 * (initial + absolute)
        radius = residual.new_tensor([.0125])
        if residual.shape[1] > 1:
            paired = valid[:, 1:] & valid[:, :-1]
            gap = (residual[:, 1:] - residual[:, :-1]).abs()
            samples = torch.where(paired, gap, torch.nan)
            if motion is None:
                q = torch.nanquantile(samples, .88, dim=0)
                later = (q.nan_to_num(nan=.0125) * 1.15 + .0015).clamp(.0025, .018)
            else:
                q = torch.nanquantile(samples, .92, dim=0)
                later = (q.nan_to_num(nan=.0125) * 1.15 + .00008).clamp(.00015, .03)
            radius = torch.cat((radius, later))
        first = torch.nanquantile(torch.where(valid[:, 0], residual[:, 0].abs(), torch.nan), .995)
        if motion is None:
            first = ((first.nan_to_num(nan=.06) + .006) / 1.5).clamp(.008, .042)
        else:
            first = ((first.nan_to_num(nan=.06) + .001) / 1.5).clamp(.0005, .09)
        self.radius = radius if self.radius is None else .5 * self.radius + .5 * radius
        self.first_width = first if self.first_width is None else .5 * self.first_width + .5 * first

    def save(self, path, periods, *, transfer=None, model_budget=None):
        """Write a portable checkpoint using the original PSO state fields."""
        path = Path(path)
        with TemporaryDirectory(prefix=".guide-", dir=path.parent) as folder:
            temporary = Path(folder) / path.name
            state = dict(weights=self.state_dict(), optimizer=self.optimizer.state_dict(),
                         radius=self.radius, first_width=self.first_width, calibration=self.calibration,
                         optimizer_steps=self.steps, periods=torch.from_numpy(periods.copy()),
                         architecture=self.architecture, motion_scaled=self.motion_scaled,
                         absolute_radius=self.absolute_radius)
            if transfer is not None:
                state["transfer"] = transfer
            if model_budget is not None:
                state["model_budget"] = model_budget
            if self.input_size != GUIDE_INPUT_SIZE:
                state["input_size"] = self.input_size
            if self.motion_head is not None:
                state["motion_head"] = self.motion_head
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
            architecture = state.get("architecture", DEFAULT_GUIDE_ARCHITECTURE)
            input_size = state.get("input_size", GUIDE_INPUT_SIZE)
            if not isinstance(input_size, int) or input_size < 12 or input_size % 2:
                raise ValueError("invalid number of local guide inputs")
            shapes = _weight_shapes(architecture, input_size)
            if len(state["weights"]) != len(shapes):
                raise ValueError("checkpoint weight count does not match guide architecture")
            weights = [state["weights"][f"weights.{i}"] for i in range(len(shapes))]
            calibration = float(state["calibration"])
            steps = int(state["optimizer_steps"])
            radius, first = state["radius"], state["first_width"]
            optimizer = state["optimizer"]
            motion_scaled = state.get("motion_scaled", False)
            absolute = state.get("absolute_radius")
        except (RuntimeError, AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid PSO guide checkpoint: {exc}") from exc
        if not np.array_equal(archived_periods, periods):
            raise ValueError("checkpoint periods must equal the forward solver period grid")
        if any(not torch.is_tensor(weight) or weight.shape != shape or weight.dtype != torch.float32
               or not weight.isfinite().all() for weight, shape in zip(weights, shapes)):
            raise ValueError("checkpoint contains invalid bracket-network weights")
        if not np.isfinite(calibration) or calibration <= 0 or steps < 0:
            raise ValueError("checkpoint contains invalid calibration or optimizer step count")
        if not isinstance(motion_scaled, bool):
            raise ValueError("checkpoint contains an invalid motion-scaling flag")
        if absolute is not None and (
            not torch.is_tensor(absolute) or absolute.shape != (len(periods),)
            or not (absolute.isfinite() & (absolute > 0)).all()
        ):
            raise ValueError("checkpoint contains invalid temporal bracket radii")
        if (radius is None) != (first is None):
            raise ValueError("checkpoint must contain both nested radius fields or neither")
        if radius is not None:
            for field, shape in ((radius, (len(periods),)), (first, ())):
                if not torch.is_tensor(field) or field.shape != shape or not (field.isfinite() & (field > 0)).all():
                    raise ValueError("checkpoint contains invalid nested bracket radii")
        guide = cls([weight.numpy() for weight in weights], calibration, device,
                    architecture=architecture, motion_scaled=motion_scaled)
        guide.optimizer.load_state_dict(optimizer)
        guide.steps = steps
        if radius is not None:
            guide.radius, guide.first_width = radius.to(device), first.to(device)
        if absolute is not None:
            guide.absolute_radius = absolute.to(device)
        head = state.get("motion_head")
        if head is not None:
            if (not torch.is_tensor(head) or head.shape != (guide.parameter_count, len(periods))
                    or head.dtype != torch.float32 or not head.isfinite().all()):
                raise ValueError("checkpoint contains an invalid motion head")
            guide.motion_head = head.to(device)
        return guide
