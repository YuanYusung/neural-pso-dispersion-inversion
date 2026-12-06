"""Forward Rayleigh phase velocities with online, device-resident bracket guidance."""

from collections import deque
import ctypes
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .global_guide import GlobalBracketGuide
from .guide import LAYER_SIZES, LiveBracketGuide
from .models import BOUNDS, DEFAULT_PRIOR, DEPTH, full_layers
from .native import DEFAULT_NATIVE_DIR, library_name
from .replay import ReplayBuffer


UPDATE_EVERY = 4
TRAIN_STEPS = 4
FEEDBACK_PER_BATCH = 64
LAYER_COUNT = len(DEPTH)
REPLAY_MODES = ("off", "local", "both")
LOCAL_REPLAY_CAPACITY = 4096
TRANSFER_VERSION = 1


def period_grid(periods):
    """Return a positive, strictly increasing one-dimensional period grid in seconds."""
    values = np.array(periods, dtype=np.float64, copy=True, order="C")
    if (values.ndim != 1 or not len(values) or not np.all(np.isfinite(values) & (values > 0))
            or np.any(np.diff(values) <= 0)):
        raise ValueError("periods must be a nonempty, strictly increasing vector of positive seconds")
    values.setflags(write=False)
    return values


class _PackedKernel:
    def __init__(self, periods, backend, native_dir, workers, cuda_threads):
        if not isinstance(workers, int) or workers < 1:
            raise ValueError("CPU workers must be a positive integer")
        if backend not in ("cpu", "cuda"):
            raise ValueError("backend must be cpu or cuda")
        device, arch = torch.device("cpu"), None
        if backend == "cuda":
            if cuda_threads not in (8, 16, 32, 64):
                raise ValueError("CUDA threads per block must be 8, 16, 32 or 64")
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA backend requires a CUDA-enabled PyTorch installation and a visible GPU")
            device = torch.device("cuda", torch.cuda.current_device())
            major, minor = torch.cuda.get_device_capability(device)
            arch = 10 * major + minor
        self.path = Path(native_dir).resolve() / library_name(backend, arch)
        if not self.path.is_file():
            target = "cpu" if arch is None else f"cuda --arch {arch}"
            raise FileNotFoundError(f"{self.path} is missing. Run rayleigh-pso build --backend {target} "
                                    "with the same --native-dir.")
        self.digest = sha256(self.path.read_bytes()).hexdigest()
        self.cuda, self.device = backend == "cuda", device
        self.threads = cuda_threads if self.cuda else workers
        self.periods = torch.tensor(periods, dtype=torch.float64, device=device)
        self.library = ctypes.CDLL(str(self.path))
        name = "run_guided_packed" if self.cuda else "run_guided_cpu_interleaved"
        self.launch = getattr(self.library, name)
        self.launch.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 4
        if self.cuda:
            self.launch.argtypes += [ctypes.c_void_p]
        self.launch.restype = ctypes.c_int


class _PackedBatch:
    def __init__(self, kernel, size, guide=None, *, frozen=False, local_replay=None, global_guide=None):
        self.kernel, self.size, self.guide = kernel, size, guide
        self.frozen, self.local_replay, self.global_guide = frozen, local_replay, global_guide
        self.global_pending = False
        self.device = kernel.device
        self.periods = kernel.periods
        self.count = len(self.periods)
        shape = (size, self.count)
        if kernel.cuda:
            self.host_material = torch.empty((3, LAYER_COUNT, size), dtype=torch.float64, pin_memory=True)
            self.material = torch.empty_like(self.host_material, device=self.device)
            self.host_curves = torch.empty(shape, dtype=torch.float64, pin_memory=True)
            self.host_counts = torch.empty(3, dtype=torch.int64, pin_memory=True)
        self.raw = torch.empty((*shape, 3), dtype=torch.float64, device=self.device)
        self.requested = torch.ones(shape, dtype=torch.uint8, device=self.device)
        self.first = torch.empty(size, dtype=torch.uint8, device=self.device)
        self.later = torch.empty_like(self.requested)
        self.no_hints = self.raw.new_full(shape, torch.nan)
        self.generation = 0
        self.history = self.previous_theta = self.previous_vs = self.last_work = None
        self.pending = deque(maxlen=UPDATE_EVERY)
        self.updates = 0
        self.feedback_models = torch.zeros((), dtype=torch.int64, device=self.device)
        if guide is not None:
            self.fractions = self.periods.new_tensor([.06, .16, .32, .60])
            self.coefficients = self.periods.new_tensor([.15, .35, .35, .15])
            log_periods = self.periods.log()
            self.period_feature = (self.periods / 20.).log()[None, :, None]
            self.period_distance = (log_periods[:, None] - log_periods).abs()
            rows = torch.arange(min(FEEDBACK_PER_BATCH, size), device=self.device)
            self.feedback_positions = rows * size // len(rows)

    def features(self, theta, vs, known):
        history = torch.where(known, self.history, .92 * self.previous_vs[:, -1:])
        depths = history[..., None] * self.periods[None, :, None] * self.fractions
        indices = (2. * depths).to(torch.int64).clamp(0, LAYER_COUNT - 1).reshape(self.size, -1)
        new = vs.gather(1, indices).reshape(depths.shape)
        old = self.previous_vs.gather(1, indices).reshape(depths.shape)
        change = (new - old) / old.clamp_min(1e-6)
        base = history * (1. + (change * self.coefficients).sum(-1).clamp(-.25, .25))
        scale = (.015 * history).clamp_min(.005)
        delta = torch.cat((5. * (theta - self.previous_theta), 2. * theta - 1.), dim=-1)
        x = torch.cat((
            delta[:, None, :].expand(-1, self.count, -1),
            8. * change,
            old / history[..., None] - 1.,
            self.period_feature.expand(self.size, -1, -1),
            (history[..., None] - 3.5) / 1.5,
        ), dim=-1)
        return x.clamp(-8, 8).to(torch.float32), base, scale

    def fill_history(self, candidates, valid):
        if self.kernel.cuda:
            nearest = torch.where(valid[:, None, :], self.period_distance, torch.inf).argmin(dim=-1)
            return torch.where(valid.any(1, keepdim=True), candidates.gather(1, nearest), torch.nan)
        history = candidates.clone()
        missing = (~valid.all(dim=1)).nonzero().flatten()
        if missing.numel():
            mask = valid.index_select(0, missing)
            nearest = torch.where(mask[:, None, :], self.period_distance, torch.inf).argmin(dim=-1)
            filled = candidates.index_select(0, missing).gather(1, nearest)
            history.index_copy_(0, missing, torch.where(mask.any(1, keepdim=True), filled, torch.nan))
        return history

    def launch(self, material, center, width, radii, stream):
        tensors = (material, self.periods, self.requested, center, width, radii,
                   self.raw, self.first, self.later)
        args = tuple(t.data_ptr() if t is not None else None for t in tensors)
        args += (self.size, LAYER_COUNT, self.count, self.kernel.threads)
        if stream is None:
            start = perf_counter()
            status = self.kernel.launch(*args)
            timing = perf_counter() - start
        else:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            with torch.cuda.device(self.device):
                start.record(stream)
                status = self.kernel.launch(*args, stream.cuda_stream)
                end.record(stream)
            timing = start, end
        if status:
            raise RuntimeError(f"packed solver on {self.device} failed with status {status}")
        return timing

    def solve(self, models, theta=None):
        self.generation += 1
        frame = global_frame = None
        if self.kernel.cuda:
            np.copyto(self.host_material.numpy(), models.transpose(2, 1, 0)[1:], casting="no")
            self.material.copy_(self.host_material, non_blocking=True)
            material = self.material
            vs = material[1].T
        else:
            material = torch.from_numpy(models)
            vs = material[..., 2]
        position = None if theta is None else torch.from_numpy(theta).to(self.device)
        center = width = self.no_hints
        radii = None
        if self.history is not None:
            known = self.history.isfinite()
            features, base, scale = self.features(position, vs, known)
            if self.guide.ready:
                center, width, radii = self.guide.hints(features, base, scale)
                center = torch.where(known, center, torch.nan)
                width = torch.where(known, width, torch.nan)
        elif self.global_guide is not None and self.global_guide.ready:
            center, width, radii = self.global_guide.hints(position)
            if not self.frozen and self.size >= 8:
                # Reserve some independent physical labels in each new swarm.
                center[::16] = width[::16] = torch.nan

        # Preserve particle histories while grouping GPU work with similar recent counts.
        c_hint, w_hint = center, width
        original_order = None
        if self.last_work is not None:
            order = torch.argsort(self.last_work, stable=True)
            original_order = torch.argsort(order)
            material = material.index_select(2, order)
            c_hint, w_hint = center.index_select(0, order), width.index_select(0, order)
        stream = torch.cuda.current_stream(self.device) if self.kernel.cuda else None
        timing = self.launch(material, c_hint, w_hint, radii, stream)
        candidates = self.raw[..., 0]
        counts = self.raw.view(torch.int32).reshape(self.size, self.count, 6)
        work = (counts[..., 2] + counts[..., 3]).sum(1)
        hinted = c_hint.isfinite()
        fallback = ((self.later == 1) | ((candidates - c_hint).abs() > w_hint)) & hinted
        fallback[:, 0] = torch.where(self.first != 0, self.first == 1, fallback[:, 0])
        if original_order is not None:
            candidates = candidates.index_select(0, original_order)
            work = work.index_select(0, original_order)
        if self.kernel.cuda:
            self.last_work = work
        if self.guide is not None:
            valid = candidates.isfinite() & (candidates > 0.) & (candidates < vs[:, -1:])
            if not self.frozen and self.history is not None:
                row = (self.feedback_positions + (self.generation - 2)) % self.size
                frame = tuple(t.index_select(0, row) for t in (features, base, scale, candidates, valid & known))
            elif not self.frozen and self.generation == 1 and self.global_guide is not None:
                rows = ~hinted.any(1)
                global_frame = position[rows], candidates[rows], valid[rows]
            self.history = self.fill_history(candidates, valid)
            self.previous_vs = vs.clone(memory_format=torch.contiguous_format)
            self.previous_theta = position if self.kernel.cuda else position.clone()
        totals = (work.sum(), fallback.sum(), hinted.sum())
        if self.kernel.cuda:
            self.host_curves.copy_(candidates, non_blocking=True)
            self.host_counts.copy_(torch.stack(totals), non_blocking=True)
            stream.synchronize()
            curves = self.host_curves.numpy()
            evaluations, fallback_slots, window_slots = map(int, self.host_counts)
            start, end = timing
            kernel_seconds = start.elapsed_time(end) / 1000.
        else:
            curves = candidates.numpy()
            evaluations, fallback_slots, window_slots = map(int, totals)
            kernel_seconds = timing
        valid = np.isfinite(curves) & (curves > 0.) & (curves < models[:, -1:, 2])
        global_slots = window_slots if self.generation == 1 and self.global_guide is not None else 0
        return dict(c=np.where(valid, curves, np.nan), valid=valid, n_eval=evaluations,
                    fallback_slots=fallback_slots, window_slots=window_slots, global_window_slots=global_slots,
                    kernel_s=kernel_seconds), frame, global_frame

    def feedback(self, frame, global_frame):
        if global_frame is not None and len(global_frame[0]):
            self.global_guide.observe(*global_frame)
            self.global_pending = True
        if frame is None:
            return
        self.pending.append(frame)
        self.feedback_models += frame[-1].any(1).sum()
        if self.generation % UPDATE_EVERY == 0:
            self.update()

    def update(self):
        if not self.pending:
            return
        arrays = tuple(torch.cat(parts, dim=0) for parts in zip(*self.pending))
        self.pending.clear()
        if not arrays[-1].any():
            return
        if self.local_replay is not None:
            history = self.local_replay.sample(len(arrays[0]) // 2, self.device)
            stride = 1 if self.generation <= 10 else 4
            usable = arrays[-1][::stride].any(1)
            self.local_replay.append(tuple(value[::stride][usable] for value in arrays))
            if history:
                recent = len(arrays[0]) - len(history[0])
                arrays = tuple(torch.cat((past, current[-recent:])) for past, current in zip(history, arrays))
        self.guide.fit(*arrays, steps=TRAIN_STEPS)
        if self.kernel.cuda:
            torch.cuda.current_stream(self.device).synchronize()
        self.updates += 1

    def finish(self):
        self.update()
        if self.global_pending:
            self.global_guide.fit()
            if self.kernel.cuda:
                torch.cuda.current_stream(self.device).synchronize()
            self.global_pending = False
        return dict(optimizer_steps=self.updates * TRAIN_STEPS, updates=self.updates,
                    feedback_models=int(self.feedback_models), update_every_batches=UPDATE_EVERY,
                    sampled_models_per_batch=FEEDBACK_PER_BATCH)


class GuidedForward:
    """Solve consecutive batches with stable row-to-particle correspondence.

    Periods and the prior are fixed for this instance. Use reset_history()
    between independent trajectories or grid cells to share guide and replay state.
    """

    def __init__(self, periods, *, backend="cpu", native_dir=DEFAULT_NATIVE_DIR, workers=8, cuda_threads=16,
                 prior=DEFAULT_PRIOR, seed=2025, checkpoint=None, replay=None, frozen=False):
        if prior not in BOUNDS:
            raise ValueError(f"unknown model prior {prior!r}")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("guide seed must be a nonnegative integer")
        self.periods, self.prior, self.backend = period_grid(periods), prior, backend
        self._kernel = _PackedKernel(self.periods, backend, native_dir, workers, cuda_threads)
        device = self._kernel.device
        transfer = None
        if checkpoint is None:
            self.guide = LiveBracketGuide.cold(seed, device)
        else:
            archived = LiveBracketGuide.read_checkpoint(checkpoint)
            self.guide = LiveBracketGuide.from_checkpoint(archived, self.periods, device)
            transfer = archived.get("transfer")
            if transfer is not None and (transfer.get("version") != TRANSFER_VERSION
                                         or transfer.get("prior") != prior
                                         or not np.array_equal(transfer["bounds"].numpy(), BOUNDS[prior])):
                raise ValueError("checkpoint replay format or model prior does not match this solver")
        self.replay_mode = ("off" if transfer is None else transfer["mode"]) if replay is None else replay
        if self.replay_mode not in REPLAY_MODES:
            raise ValueError(f"replay must be one of {REPLAY_MODES}")
        self.frozen = frozen
        self.local_replay = self.global_guide = None
        if self.replay_mode != "off":
            if transfer is None:
                self.local_replay = ReplayBuffer(LOCAL_REPLAY_CAPACITY, seed % (1 << 64))
            else:
                count = len(self.periods)
                shapes = ((count, LAYER_SIZES[0]),) + ((count,),) * 4
                self.local_replay = ReplayBuffer.from_state(transfer["local"], shapes)
        if self.replay_mode == "both":
            self.global_guide = GlobalBracketGuide(self.periods, seed + 2, device)
            if transfer is not None and transfer["global"] is not None:
                self.global_guide.restore(transfer["global"])
        self._batch = None

    @property
    def kernel_sha256(self):
        return self._kernel.digest

    @property
    def threads(self):
        return self._kernel.threads

    def transfer_status(self):
        global_guide = self.global_guide
        return dict(replay=self.replay_mode, frozen=self.frozen,
                    local_samples=0 if self.local_replay is None else len(self.local_replay),
                    global_samples=0 if global_guide is None else len(global_guide.replay),
                    calibration_samples=0 if global_guide is None else len(global_guide.calibration),
                    global_steps=0 if global_guide is None else global_guide.steps,
                    global_ready=global_guide is not None and global_guide.ready)

    def solve(self, theta):
        """Return independent copies of phase velocities and validity for one batch."""
        theta = np.ascontiguousarray(np.atleast_2d(theta), dtype=np.float64)
        if not len(theta):
            raise ValueError("theta must contain at least one model")
        if not theta.flags.writeable:
            theta = theta.copy()
        if self._batch is not None and self._batch.size != len(theta):
            raise ValueError("batch size changed; call reset_history() before starting a new trajectory")
        begin = perf_counter()
        models = full_layers(theta, self.prior)
        layer_s = perf_counter() - begin
        if self._batch is None:
            self._batch = _PackedBatch(self._kernel, len(theta), self.guide, frozen=self.frozen,
                                       local_replay=self.local_replay, global_guide=self.global_guide)
        begin = perf_counter()
        result, frame, global_frame = self._batch.solve(models, theta)
        forward_s = perf_counter() - begin
        begin = perf_counter()
        self._batch.feedback(frame, global_frame)
        return dict(result, layer_s=layer_s, forward_s=forward_s, training_s=perf_counter() - begin)

    def finish(self):
        """Flush the remaining feedback for the current trajectory."""
        if self._batch is None:
            return dict(optimizer_steps=0, updates=0, feedback_models=0,
                        update_every_batches=UPDATE_EVERY, sampled_models_per_batch=FEEDBACK_PER_BATCH)
        return self._batch.finish()

    def reset_history(self):
        """Finish the current trajectory and clear its particle histories."""
        self.finish()
        self._batch = None

    def save_checkpoint(self, path):
        """Flush pending feedback and save the guide and its optimizer."""
        self.finish()
        transfer = None
        if self.local_replay is not None:
            transfer = {
                "version": TRANSFER_VERSION, "prior": self.prior, "bounds": torch.from_numpy(BOUNDS[self.prior]),
                "mode": self.replay_mode, "local": self.local_replay.state_dict(),
                "global": None if self.global_guide is None else self.global_guide.checkpoint(),
            }
        self.guide.save(path, self.periods, transfer=transfer)


def solve_physical(models, periods, *, backend="cpu", native_dir=DEFAULT_NATIVE_DIR, workers=8, cuda_threads=16):
    """Solve one 301-layer elastic batch with the packed solver and no guide."""
    periods = period_grid(periods)
    models = np.ascontiguousarray(models, dtype=np.float64)
    if models.ndim != 3 or models.shape[1:] != (LAYER_COUNT, 4) or not len(models):
        raise ValueError("elastic models must have shape [batch, 301, 4]")
    if (not np.isfinite(models).all()
            or not (np.all(models[:, :-1, 0] == .5) and np.all(models[:, -1, 0] == 0.))
            or not np.all(models[..., 1] > models[..., 2]) or not np.all(models[..., 2:] > 0)):
        raise ValueError("expected 0.5 km layers over a half-space with positive Vs/density and Vp > Vs")
    kernel = _PackedKernel(periods, backend, native_dir, workers, cuda_threads)
    result, _, _ = _PackedBatch(kernel, len(models)).solve(models)
    return result
