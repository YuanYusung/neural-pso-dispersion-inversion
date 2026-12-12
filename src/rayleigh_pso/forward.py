"""Forward Rayleigh dispersion with online bracket guidance."""

import ctypes
from math import isqrt
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .global_guide import GlobalBracketGuide
from .guide import DEFAULT_GUIDE_ARCHITECTURE, LiveBracketGuide
from .models import BOUNDS, DEFAULT_PRIOR, DEPTH, N_PARAMETERS, full_layers, physical_parameters, shen, spline_regions
from .native import DEFAULT_NATIVE_DIR, library_name
from .replay import ReplayBuffer
from .resident import ResidentPhysics


GLOBAL_UPDATE_MODELS = 102400
GLOBAL_HANDOFF_GENERATIONS = 8
EARLY_REPLAY_MODELS = 10240
LAYER_COUNT = len(DEPTH)
REPLAY_MODES = ("off", "local", "both")
TRAINING_POLICY = "efficient"
LOCAL_REPLAY_CAPACITY = 4096
TRANSFER_VERSION = 1
_SHEN_SPLINE = np.ascontiguousarray(shen._SPLINE)


def period_grid(periods):
    """Return a positive, strictly increasing one-dimensional period grid in seconds."""
    values = np.array(periods, dtype=np.float64, copy=True, order="C")
    if (values.ndim != 1 or not len(values) or not np.all(np.isfinite(values) & (values > 0))
            or np.any(np.diff(values) <= 0)):
        raise ValueError("periods must be a nonempty, strictly increasing vector of positive seconds")
    values.setflags(write=False)
    return values


class PackedGroupVelocity:
    """Evaluate physical group velocities at supplied Rayleigh fundamental phase roots."""

    def __init__(self, periods, *, workers=8, native_dir=DEFAULT_NATIVE_DIR, polish=True, prior=DEFAULT_PRIOR,
                 analytic=True):
        if not isinstance(workers, int) or workers < 1:
            raise ValueError("CPU workers must be a positive integer")
        self.periods, self.workers = period_grid(periods), workers
        self.layer_count = shen.LAYER_COUNT if prior == shen.PRIOR else LAYER_COUNT
        self.path = Path(native_dir).resolve() / library_name("cpu", prior=prior)
        library = ctypes.CDLL(str(self.path))
        entry = "run_packed_group" + ("_polished" if polish else "") + ("_analytic" if analytic else "")
        self._launch = getattr(library, entry, None)
        if self._launch is None:
            raise RuntimeError("rebuild the guided CPU library to enable group velocity")
        self._launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
        self._launch.restype = ctypes.c_int

    def solve(self, models, phase, *, validate=True):
        """Return group velocities and work counts for dry elastic models."""
        models = np.ascontiguousarray(models, dtype=np.float64)
        phase = np.ascontiguousarray(phase, dtype=np.float64)
        if models.ndim != 3 or models.shape[1:] != (self.layer_count, 4) or not len(models):
            raise ValueError(f"elastic models must have shape [batch, {self.layer_count}, 4]")
        if phase.shape != (len(models), len(self.periods)):
            raise ValueError("phase roots must have shape [batch, group periods]")
        if validate:
            validate_elastic_grid(models)
        u = np.empty_like(phase)
        evaluations = np.empty(phase.shape, dtype=np.int32)
        inputs = (models, self.periods, phase, u, evaluations)
        started = perf_counter()
        status = self._launch(*(a.ctypes.data for a in inputs), *phase.shape, self.workers)
        elapsed = perf_counter() - started
        if status:
            raise RuntimeError(f"CPU group velocity failed with status {status}")
        valid = np.isfinite(u)
        requested = np.isfinite(phase) & (phase > 0.) & (phase < models[:, -1:, 2])
        return dict(u=u, group_valid=valid, group_evaluations=int(evaluations.sum()), group_s=elapsed,
                    group_failed_slots=int((requested & ~valid).sum()))


class _PackedKernel:
    def __init__(self, periods, backend, native_dir, workers, cuda_threads, prior=DEFAULT_PRIOR, *, bounds=None):
        if not isinstance(workers, int) or workers < 1:
            raise ValueError("CPU workers must be a positive integer")
        if backend not in ("cpu", "cuda"):
            raise ValueError("backend must be cpu or cuda")
        self.bounds = BOUNDS[prior] if bounds is None else bounds
        self.layer_count = shen.LAYER_COUNT if prior == shen.PRIOR else LAYER_COUNT
        self.material_fields = 4 if prior == shen.PRIOR else 3
        device, arch = torch.device("cpu"), None
        if backend == "cuda":
            if cuda_threads not in (8, 16, 32, 64):
                raise ValueError("CUDA threads per block must be 8, 16, 32 or 64")
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA backend requires a CUDA-enabled PyTorch installation and a visible GPU")
            device = torch.device("cuda", torch.cuda.current_device())
            major, minor = torch.cuda.get_device_capability(device)
            arch = 10 * major + minor
        self.path = Path(native_dir).resolve() / library_name(backend, arch, prior=prior)
        if not self.path.is_file():
            target = "cpu" if arch is None else f"cuda --arch {arch}"
            if prior == shen.PRIOR:
                target += f" --prior {prior}"
            raise FileNotFoundError(f"{self.path} is missing. Run rayleigh-pso build --backend {target} "
                                    "with the same --native-dir.")
        self.digest = sha256(self.path.read_bytes()).hexdigest()
        self.cuda, self.device = backend == "cuda", device
        self.arch = arch
        self.threads = cuda_threads if self.cuda else workers
        self.periods = torch.tensor(periods, dtype=torch.float64, device=device)
        self.library = ctypes.CDLL(str(self.path))
        name = "run_guided_packed" if self.cuda else "run_guided_cpu_interleaved"
        diagnostics = None if self.cuda else getattr(self.library, name + "_diagnostics", None)
        self.has_diagnostics = diagnostics is not None
        self.launch = diagnostics if self.has_diagnostics else getattr(self.library, name)
        self.launch.argtypes = [ctypes.c_void_p] * (9 + self.has_diagnostics) + [ctypes.c_int] * 4
        if self.cuda:
            self.launch.argtypes += [ctypes.c_void_p]
        self.launch.restype = ctypes.c_int
        self.launch_local = getattr(self.library, "run_guided_local_packed", None) if self.cuda else None
        if self.launch_local is not None:
            self.launch_local.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            self.launch_local.restype = ctypes.c_int
        self.launch_neural = getattr(self.library, "run_guided_neural_packed", None) if self.cuda else None
        if self.launch_neural is not None:
            self.launch_neural.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            self.launch_neural.restype = ctypes.c_int
        self.launch_group = getattr(self.library, "run_guided_group", None) if self.cuda else None
        if self.launch_group is not None:
            self.launch_group.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            self.launch_group.restype = ctypes.c_int
        self.prepare_joint = getattr(self.library, "prepare_guided_joint", None) if self.cuda else None
        self.launch_joint_windows = getattr(self.library, "run_guided_joint_windows", None) if self.cuda else None
        joint_uses_fp64 = getattr(self.library, "guided_joint_uses_fp64", None) if self.cuda else None
        if joint_uses_fp64 is not None:
            joint_uses_fp64.argtypes = []
            joint_uses_fp64.restype = ctypes.c_int
        self.joint_fp64 = joint_uses_fp64 is not None and bool(joint_uses_fp64())
        self.seed_joint = getattr(self.library, "seed_guided_joint", None) if self.cuda else None
        if self.seed_joint is not None:
            self.seed_joint.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_void_p]
            self.seed_joint.restype = ctypes.c_int
        self.seed_hinted = getattr(self.library, "seed_guided_joint_hinted", None) if self.cuda else None
        if self.seed_hinted is not None:
            self.seed_hinted.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_void_p]
            self.seed_hinted.restype = ctypes.c_int
        self.preview_joint = getattr(self.library, "preview_guided_joint", None) if self.cuda else None
        if self.preview_joint is not None:
            self.preview_joint.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
            self.preview_joint.restype = ctypes.c_int
        if self.prepare_joint is not None and self.launch_joint_windows is not None:
            self.prepare_joint.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
            self.prepare_joint.restype = ctypes.c_int
            self.launch_joint_windows.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            self.launch_joint_windows.restype = ctypes.c_int
        self.pack_joint_shen = getattr(self.library, "pack_guided_joint_shen", None) if self.cuda else None
        if self.pack_joint_shen is not None:
            self.pack_joint_shen.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]
            self.pack_joint_shen.restype = ctypes.c_int
        self.launch_resident = getattr(self.library, "run_guided_resident", None) if self.cuda else None
        self.pack_device = getattr(self.library, "pack_elastic_profiles_device", None) if self.cuda else None
        if self.launch_resident is not None and self.pack_device is not None:
            self.launch_resident.argtypes = [ctypes.c_void_p] * 22 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            self.launch_resident.restype = ctypes.c_int
            self.pack_device.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
            self.pack_device.restype = ctypes.c_int
        self.launch_certified = getattr(self.library, name + "_certified", None) if not self.cuda else None
        if self.launch_certified is not None:
            self.launch_certified.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 4
            self.launch_certified.restype = ctypes.c_int
        self.pack_layers = getattr(self.library, "pack_elastic_profiles", None) if not self.cuda else None
        if self.pack_layers is not None:
            self.pack_layers.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
            self.pack_layers.restype = None
        self.pack_shen = getattr(self.library, "pack_shen_layers", None) if not self.cuda else None
        self.pack_shen_features = getattr(self.library, "pack_shen_features", None) if not self.cuda else None
        if self.pack_shen is not None and self.pack_shen_features is not None:
            self.pack_shen.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
            self.pack_shen.restype = None
            self.pack_shen_features.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 3
            self.pack_shen_features.restype = None

    def elastic_models(self, theta, prior, *, out=None):
        if self.pack_shen is not None:
            if theta.ndim != 2 or theta.shape[1] != len(shen.PARAMETERS):
                raise ValueError(f"theta must have shape [batch,{len(shen.PARAMETERS)}]")
            if not np.all(np.isfinite(theta) & (theta >= 0.) & (theta <= 1.)):
                raise ValueError("theta must be finite and in the unit hypercube")
            if out is None or len(out) != len(theta):
                out = np.empty((len(theta), self.layer_count, 4), dtype=np.float64)
            inputs = (theta, self.bounds, _SHEN_SPLINE, out)
            self.pack_shen(*(a.ctypes.data for a in inputs), len(theta), self.threads)
            return out
        params = np.ascontiguousarray(physical_parameters(theta, prior))
        crust, mantle = spline_regions(params, 60)
        if out is None or len(out) != len(params):
            out = np.empty((len(params), LAYER_COUNT, 4), dtype=np.float64)
        args = (params, crust, mantle, out)
        self.pack_layers(*(a.ctypes.data for a in args), len(params), self.threads)
        return out


class _CudaWindows:
    """Solve temporally continuous physical windows in parallel across periods."""

    def __init__(self, kernel, size, group_periods=None, *, analytic=False):
        self.kernel, self.size, self.count = kernel, size, len(kernel.periods)
        self.threads = max(32, kernel.threads)
        self.neural = kernel.launch_neural is not None
        self.pack_joint_shen = kernel.pack_joint_shen if group_periods is not None else None
        cells = size * kernel.layer_count
        slots = size * self.count
        material_count = kernel.material_fields * cells
        self.host_models = None
        if self.pack_joint_shen is None:
            self.host_models = torch.empty(material_count, dtype=torch.float64, pin_memory=True)
        else:
            self.host_theta = torch.empty((size, len(shen.PARAMETERS)), dtype=torch.float64, pin_memory=True)
            self.theta = torch.empty_like(self.host_theta, device=kernel.device)
            self.bounds = torch.tensor(kernel.bounds, device=kernel.device)
            self.spline = torch.tensor(_SHEN_SPLINE, device=kernel.device)
        self.host_windows = torch.empty((4 if self.neural else 2) * slots, dtype=torch.float64, pin_memory=True)
        self.host_output = torch.empty((4 if self.neural else 3) * slots, dtype=torch.float64, pin_memory=True)
        self.models = torch.empty(material_count, dtype=torch.float64, device=kernel.device)
        self.windows = torch.empty_like(self.host_windows, device=kernel.device)
        self.output = torch.empty_like(self.host_output, device=kernel.device)
        self.aux = torch.empty(4 * cells, dtype=torch.float64, device=kernel.device)
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.group_periods = None
        if group_periods is not None:
            self.analytic = analytic
            self.group_periods = torch.tensor(group_periods, device=kernel.device)
            shape = (size, len(group_periods))
            self.host_phase = torch.empty(shape, dtype=torch.float64, pin_memory=True)
            self.host_group = torch.empty(shape, dtype=torch.float64, pin_memory=True)
            self.host_group_work = torch.empty(shape, dtype=torch.int32, pin_memory=True)
            self.group_phase = torch.empty_like(self.host_phase, device=kernel.device)
            self.group = torch.empty_like(self.group_phase)
            self.group_work = torch.empty_like(self.host_group_work, device=kernel.device)
            self.prepared = None if kernel.joint_fp64 else self.models.new_empty((kernel.material_fields + 2) * cells)
            self.seed_roots = self.models.new_empty(size)
            self.seed_work = torch.empty(size, dtype=torch.int32, device=kernel.device)
            self.host_seeds = torch.empty(size, dtype=torch.float64, pin_memory=True)
            self.host_seed_work = torch.empty(size, dtype=torch.int32, pin_memory=True)
            self.certified = torch.full((size, self.count), torch.nan, dtype=torch.float64)

    def pack(self, models, theta=None):
        if self.pack_joint_shen is not None:
            self.host_theta.copy_(torch.from_numpy(theta))
            self.theta.copy_(self.host_theta, non_blocking=True)
            arrays = (self.theta, self.bounds, self.spline, self.models, self.aux)
            stream = torch.cuda.current_stream(self.kernel.device)
            with torch.cuda.device(self.kernel.device):
                status = self.pack_joint_shen(*(a.data_ptr() for a in arrays), self.size, stream.cuda_stream)
            if status:
                raise RuntimeError(f"CUDA Shen layer packing failed with status {status}")
            return
        layers, fields = self.kernel.layer_count, self.kernel.material_fields
        length = fields * layers * len(models)
        target = self.host_models[:length].view(fields, layers, len(models)).numpy()
        np.copyto(target[:3], models.transpose(2, 1, 0)[1:])
        if fields == 4:
            np.copyto(target[3], models[:, :, 0].T)
        self.models[:length].copy_(self.host_models[:length], non_blocking=True)
        if self.group_periods is not None:
            stream = torch.cuda.current_stream(self.kernel.device)
            with torch.cuda.device(self.kernel.device):
                status = self.kernel.prepare_joint(self.models.data_ptr(), self.aux.data_ptr(),
                                                   self.prepared.data_ptr() if self.prepared is not None else None,
                                                   self.size, stream.cuda_stream)
            if status:
                raise RuntimeError(f"CUDA joint profile preparation failed with status {status}")

    def submit(self, models, centers, radii, spacing=None, tangent=None):
        size = len(centers)
        slots = size * self.count
        window_size = (4 if self.neural else 2) * slots
        output_size = (4 if self.neural else 3) * slots
        host_windows = self.host_windows[:window_size].view(-1, size, self.count)
        if models is not None:
            self.pack(models)
        host_windows[0].copy_(centers)
        host_windows[1].copy_(radii)
        if self.neural:
            host_windows[2].copy_(spacing)
            host_windows[3].copy_(tangent)
        self.windows[:window_size].copy_(self.host_windows[:window_size], non_blocking=True)
        stream = torch.cuda.current_stream(self.kernel.device)
        inputs = (self.models, self.kernel.periods, self.windows, self.windows[slots:])
        outputs = (self.output, self.aux)
        launch = self.kernel.launch_local
        if self.neural:
            inputs += (self.windows[2 * slots:], self.windows[3 * slots:])
            outputs = (self.output, self.output[3 * slots:], self.aux)
            launch = self.kernel.launch_neural
        if self.group_periods is not None:
            inputs = (self.models, self.aux, self.prepared, *inputs[1:])
            outputs = outputs[:2]
            launch = self.kernel.launch_joint_windows
        self.start.record(stream)
        with torch.cuda.device(self.kernel.device):
            status = launch(*(tensor.data_ptr() if tensor is not None else None for tensor in (*inputs, *outputs)),
                            size, self.count, self.threads, stream.cuda_stream)
        if status:
            raise RuntimeError(f"CUDA local window solver failed with status {status}")
        self.end.record(stream)
        self.host_output[:output_size].copy_(self.output[:output_size], non_blocking=True)
        return stream

    def collect(self, size, stream):
        stream.synchronize()
        slots = size * self.count
        tangent = self.host_output[3 * slots:4 * slots].view(size, self.count) if self.neural else None
        return self.host_output[:3 * slots].view(size, self.count, 3), tangent, self.start.elapsed_time(self.end) / 1000.

    def submit_group(self, phase):
        np.copyto(self.host_phase.numpy(), phase)
        stream = torch.cuda.current_stream(self.kernel.device)
        self.start.record(stream)
        self.group_phase.copy_(self.host_phase, non_blocking=True)
        arrays = (self.models, self.aux, self.prepared, self.group_periods, self.group_phase, self.group, self.group_work)
        with torch.cuda.device(self.kernel.device):
            status = self.kernel.launch_group(*(a.data_ptr() if a is not None else None for a in arrays), *phase.shape,
                                              self.analytic, stream.cuda_stream)
        if status:
            raise RuntimeError(f"CUDA group velocity failed with status {status}")
        self.host_group.copy_(self.group, non_blocking=True)
        self.host_group_work.copy_(self.group_work, non_blocking=True)
        self.end.record(stream)
        return stream

    def collect_group(self, models, reference, stream):
        stream.synchronize()
        elapsed = self.start.elapsed_time(self.end) / 1000.
        phase = self.host_phase.numpy()
        u = self.host_group.numpy().copy()
        work = int(self.host_group_work.numpy().sum())
        requested = np.isfinite(phase) & (phase > 0.) & (phase < models[:, -1:, 2])
        missing = requested & ~np.isfinite(u)
        rows = missing.any(1)
        if rows.any():
            checked = reference.solve(models[rows], phase[rows], validate=False)
            u[rows] = np.where(missing[rows], checked["u"], u[rows])
            work += checked["group_evaluations"]
            elapsed += checked["group_s"]
        valid = np.isfinite(u)
        return dict(u=u, group_valid=valid, group_evaluations=work, group_s=elapsed,
                    group_failed_slots=int((requested & ~valid).sum()))

    def seed_first_period(self, center=None, width=None, preview_rows=None):
        stream = torch.cuda.current_stream(self.kernel.device)
        arrays = (self.models, self.aux, self.prepared, self.kernel.periods, self.seed_roots, self.seed_work)
        launch = self.kernel.seed_joint
        if center is not None and self.kernel.seed_hinted is not None:
            hints = self.host_windows[:2*self.size].view(2, self.size)
            hints[0].copy_(center[:, 0])
            hints[1].copy_(width[:, 0])
            self.windows[:2*self.size].copy_(hints.flatten(), non_blocking=True)
            arrays += (self.windows, self.windows[self.size:])
            launch = self.kernel.seed_hinted
        self.start.record(stream)
        with torch.cuda.device(self.kernel.device):
            status = launch(*(a.data_ptr() if a is not None else None for a in arrays), self.size, stream.cuda_stream)
        preview = None
        if not status and preview_rows is not None:
            slots = self.size * self.count
            offset = 2 * self.size
            host = self.host_windows[offset:offset+slots].view_as(center)
            host.copy_(center)
            host[~preview_rows] = torch.nan
            device = self.windows[offset:offset+slots]
            device.copy_(host.flatten(), non_blocking=True)
            inputs = (*arrays[:4], device, self.output)
            with torch.cuda.device(self.kernel.device):
                status = self.kernel.preview_joint(*(a.data_ptr() if a is not None else None for a in inputs),
                                                   self.size, self.count, stream.cuda_stream)
            preview = self.host_output[:3*slots]
            preview.copy_(self.output[:3*slots], non_blocking=True)
            preview = preview.view(self.size, self.count, 3)
        self.end.record(stream)
        if status:
            raise RuntimeError(f"CUDA first-period search failed with status {status}")
        self.host_seeds.copy_(self.seed_roots, non_blocking=True)
        self.host_seed_work.copy_(self.seed_work, non_blocking=True)
        stream.synchronize()
        self.certified[:, 0] = self.host_seeds
        if preview is not None:
            self.certified[:, 1:] = preview[:, 1:, 0]
        else:
            self.certified[:, 1:].fill_(torch.nan)
        return self.certified, int(self.host_seed_work.sum()), self.start.elapsed_time(self.end) / 1000., preview


class _CudaGuideProjection:
    """Evaluate the Local Guide on the same device as hybrid root search."""

    def __init__(self, guide, size, count, device):
        self.guide, self.device = guide, device
        self.host_input = torch.empty((size, count, guide.input_size), dtype=torch.float32, pin_memory=True)
        self.host_output = torch.empty((size, count, 2), dtype=torch.float32, pin_memory=True)
        self.inputs = torch.empty_like(self.host_input, device=device)
        self.weight_steps = -1

    @torch.no_grad()
    def __call__(self, features):
        if self.weight_steps != self.guide.steps:
            self.weights = tuple(weight.detach().to(self.device) for weight in self.guide.weights)
            self.weight_steps = self.guide.steps
        self.host_input.copy_(features)
        self.inputs.copy_(self.host_input, non_blocking=True)
        self.host_output.copy_(self.guide.project(self.inputs, self.weights), non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        return self.host_output


class _OnlineResidualHead:
    """Adapt a local linear correction from each particle's solved model pairs."""

    def __init__(self, size, count, device, parameters):
        self.sensitivity = torch.zeros((size, count, parameters), dtype=torch.float64, device=device)
        eye = torch.eye(parameters, dtype=torch.float64, device=device)
        self.covariance = (8. * eye).expand(size, -1, -1).clone()
        self.gaps = torch.zeros((size, count), dtype=torch.float64, device=device)
        self.mean_error = torch.zeros((size, 2), dtype=torch.float64, device=device)
        self.updates = torch.zeros(size, dtype=torch.int32, device=device)
        self.selected = torch.zeros((), dtype=torch.int64, device=device)

    def suggest(self, step, base, center, radii):
        motion = step.abs().amax(dim=1)
        local = base + torch.bmm(self.sensitivity, step[..., None]).squeeze(-1)
        use = (self.updates >= 4) & (motion <= .02) & (self.mean_error[:, 0] < .85 * self.mean_error[:, 1])
        self.selected += use.sum()
        chosen = torch.where(use[:, None], local, center)
        if radii is not None:
            estimated = (4. * self.gaps * motion[:, None]).clamp(5e-7, .025)
            radii = torch.where(use[:, None], estimated, radii)
        return chosen, radii, local

    def observe(self, step, roots, valid, local, center):
        motion = step.abs().amax(dim=1)
        usable = (motion >= 1e-7) & (motion <= .02)
        known = valid & usable[:, None]
        if known.device.type == "cpu" and not known.any():
            return
        error_local = torch.where(known, roots - local, 0.)
        error_center = torch.where(known, roots - center, 0.)
        gap_local = torch.cat((error_local[:, :1], torch.diff(error_local, dim=1)), dim=1).abs()
        gap_center = torch.cat((error_center[:, :1], torch.diff(error_center, dim=1)), dim=1).abs()
        pairs = torch.cat((known[:, :1], known[:, :-1] & known[:, 1:]), dim=1)
        unit = motion.clamp_min(1e-7)[:, None]
        gap_local, gap_center = gap_local / unit, gap_center / unit
        mean = torch.stack(((gap_local * pairs).sum(1), (gap_center * pairs).sum(1)), dim=1)
        mean = mean / pairs.sum(1, keepdim=True).clamp_min(1)
        self.mean_error = torch.where(pairs.any(1, keepdim=True), .75 * self.mean_error + .25 * mean,
                                      self.mean_error)
        self.gaps = torch.where(pairs, .75 * self.gaps + .25 * gap_local, self.gaps)
        # Recursive least squares retains information from multiple solved directions.
        direction = (step / unit).clamp(-1., 1.)
        projected = torch.bmm(self.covariance, direction[..., None]).squeeze(-1)
        gain = projected / (.95 + (direction * projected).sum(1, keepdim=True))
        update = known.all(1)[:, None, None]
        innovation = (error_local / unit).clamp(-4., 4.)
        self.sensitivity.add_(torch.where(update, innovation[..., None] * gain[:, None, :], 0.))
        revised = (self.covariance - gain[:, :, None] * projected[:, None, :]) / .95
        self.covariance = torch.where(update, revised, self.covariance)
        self.updates += pairs.any(1)


class _OnlineTraining:
    """Keep model-based update budgets alongside the guides, across particle resets."""

    def __init__(self, guide, local_replay, global_guide, device):
        self.guide, self.local_replay, self.global_guide, self.device = guide, local_replay, global_guide, device
        self.configure(1, None)
        self.fit_models = 0
        self.local_models = self.global_models = 0
        self.global_pending = False
        self.pending = []
        self.updates = self.reverse_feedback_models = 0
        self.feedback_models = torch.zeros((), dtype=torch.int64, device=device)

    def configure(self, size, iterations):
        # Concentrate work at bootstrap and after expensive window failures.
        horizon = 64 if iterations is None else iterations
        self.cold_interval = max(128, min(2048, 2 * size))
        self.warm_interval = max(3072, (size * horizon + 4) // 5)
        self.refresh_interval = min(self.warm_interval, max(1024, 5 * size))
        self.row_limit = min(80, max(40, 3 * isqrt(size)))
        self.steady_rows = min(48, self.row_limit)
        self.needs_refresh = self.refresh_interval < self.warm_interval
        self.global_row_limit = min(256, max(32, 4 * isqrt(size)))

    @property
    def interval(self):
        if not self.guide.ready:
            return self.cold_interval
        return self.refresh_interval if self.needs_refresh else self.warm_interval

    @property
    def sample_limit(self):
        return self.steady_rows if self.guide.ready and not self.needs_refresh else self.row_limit

    @property
    def sample_stride(self):
        limit = self.sample_limit
        return (self.interval + limit - 1) // limit

    def sample_count(self, size):
        if not self.guide.ready and self.local_models + size >= self.cold_interval:
            # The initial generation has no previous roots for local training.
            return min(size, self.row_limit)
        stride = self.sample_stride
        count = (self.local_models + size) // stride - self.local_models // stride
        return min(count, self.sample_limit)

    def observe(self, size, frame, global_frame, replay_stride, result):
        self.global_models += size if self.global_guide is not None else 0
        if global_frame is not None and len(global_frame[0]):
            self.global_guide.observe(*global_frame)
            self.global_pending = True
        if frame is not None:
            self.pending.append(frame)
            self.feedback_models += frame[0][-1].any(1).sum()
        due, self.local_models = divmod(self.local_models + size, self.interval)
        if due and self.pending:
            if self.guide.ready:
                hinted = int(result["window_slots"])
                # Apply the measured pressure to the fit now. Hysteresis prevents
                # oscillation when the fallback rate is near the decision boundary.
                threshold = 4 if self.needs_refresh else 6
                self.needs_refresh = not hinted or 100 * int(result["fallback_slots"]) > threshold * hinted
            self.fit_local(replay_stride)

    def replace_training_pairs(self, arrays, first_recent):
        # Keep forward rows in replay and reserve the existing calibration tail.
        train_end = self.guide.training_count(len(arrays[0]))
        start = 0
        for direct, reverse in self.pending:
            if reverse is not None:
                lo = max(0, first_recent - start)
                hi = min(len(reverse[0]), train_end - start)
                if lo < hi:
                    rows = reverse[-1][lo:hi].any(1).nonzero().flatten() + lo
                    for destination, source in zip(arrays, reverse):
                        destination.index_copy_(0, start + rows, source.index_select(0, rows))
                    self.reverse_feedback_models += len(rows)
            start += len(direct[0])

    def fit_local(self, replay_stride):
        arrays = tuple(torch.cat(parts, dim=0) for parts in zip(*(direct for direct, _ in self.pending)))
        if arrays[-1].any():
            first_recent = 0
            if self.local_replay is not None:
                history = self.local_replay.sample(len(arrays[0]) // (4 if self.needs_refresh else 2), self.device)
                usable = arrays[-1][::replay_stride].any(1)
                self.local_replay.append(tuple(value[::replay_stride][usable] for value in arrays))
                if history:
                    first_recent = len(history[0])
                    recent = len(arrays[0]) - first_recent
                    arrays = tuple(torch.cat((past, current[-recent:])) for past, current in zip(history, arrays))
            augmented = self.device.type == "cpu" or self.guide.motion_scaled
            if augmented:
                self.replace_training_pairs(arrays, first_recent)
            limit = self.sample_limit
            if len(arrays[0]) > limit:
                rows = torch.arange(limit, device=self.device) * len(arrays[0]) // limit
                arrays = tuple(a.index_select(0, rows) for a in arrays)
            self.fit_models += self.guide.training_count(len(arrays[0]))
            steps = 3 if not self.guide.ready else 2 if self.needs_refresh else 1
            self.guide.fit(*arrays, steps=steps, slope_weight=4. if augmented else 2.)
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            self.updates += 1
        self.pending.clear()

    def finish(self):
        if not self.global_pending:
            return
        # Bootstrap once, then fit the Global Guide at the next trajectory boundary
        # after the model budget matures.
        steps = self.global_guide.steps
        if steps and self.global_models < GLOBAL_UPDATE_MODELS:
            return
        if self.global_models < 2048 or len(self.global_guide.calibration) < 4:
            return
        count = min(32 if not steps else 4, self.global_models // 256)
        self.global_guide.fit(steps=count, batch_size=min(128, len(self.global_guide.replay)))
        if self.global_guide.steps != steps:
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            self.global_models = 0 if steps == 0 else self.global_models % GLOBAL_UPDATE_MODELS
            self.global_pending = False

    def counts(self):
        return dict(optimizer_steps=self.guide.steps, updates=self.updates, fit_models=self.fit_models,
                    feedback_models=int(self.feedback_models),
                    reverse_feedback_models=self.reverse_feedback_models,
                    global_optimizer_steps=0 if self.global_guide is None else self.global_guide.steps)

    def state_dict(self, prior):
        return dict(prior=prior, policy=TRAINING_POLICY, local_models=self.local_models, global_models=self.global_models,
                    global_pending=self.global_pending, pending=[
                        (tuple(value.detach().cpu() for value in direct),
                         None if reverse is None else tuple(value.detach().cpu() for value in reverse))
                        for direct, reverse in self.pending
                    ])

    def restore(self, state, prior):
        if state is None or state["prior"] != prior:
            return
        local, global_ = state["local_models"], state["global_models"]
        # Carry forward valid samples and counters, never a retired schedule.
        if not (state.get("policy") in (None, TRAINING_POLICY, "fixed", "adaptive") and
                isinstance(local, int) and local >= 0 and
                isinstance(global_, int) and global_ >= 0 and isinstance(state["global_pending"], bool)):
            raise ValueError("invalid checkpoint model budget")
        self.local_models = local
        self.pending = [(tuple(value.to(self.device) for value in direct),
                         None if reverse is None else tuple(value.to(self.device) for value in reverse))
                        for direct, reverse in state["pending"]]
        if self.global_guide is not None:
            self.global_models, self.global_pending = global_, state["global_pending"]


class _PackedBatch:
    def __init__(self, kernel, size, guide=None, *, frozen=False, global_guide=None, cuda_windows=None,
                 resident_prior=None, training=None, group_columns=None, cuda_guide=False):
        self.kernel, self.size, self.guide = kernel, size, guide
        self.training = training
        self.frozen, self.global_guide = frozen, global_guide
        self.cuda_windows = cuda_windows
        self.preview_enabled = (cuda_windows is not None and group_columns is not None
                                and len(kernel.periods) > 1 and cuda_windows.kernel.preview_joint is not None)
        self.group_columns = group_columns
        self.group_stream = None
        self.resident = None if resident_prior is None else ResidentPhysics(kernel, size, resident_prior)
        self.gpu_models = self.gpu_accepted_models = self.gpu_accepted_slots = 0
        self.gpu_fp32 = self.gpu_fp64 = self.gpu_rejected_evaluations = 0
        self.gpu_mixed = 0
        self.gpu_seconds = 0.
        self.gpu_seed_evaluations = 0
        self.preview_evaluations = self.preview_retained = 0
        self.gpu_seed_seconds = 0.
        self.device = kernel.device
        self.periods = kernel.periods
        self.count = len(self.periods)
        shape = (size, self.count)
        self.gpu_tangent = (torch.full(shape, torch.nan, dtype=torch.float64)
                            if self.cuda_windows is not None and self.cuda_windows.neural else None)
        if kernel.cuda and self.resident is None:
            self.host_material = torch.empty((kernel.material_fields, kernel.layer_count, size),
                                             dtype=torch.float64, pin_memory=True)
            self.material = torch.empty_like(self.host_material, device=self.device)
            self.host_curves = torch.empty(shape, dtype=torch.float64, pin_memory=True)
            self.host_counts = torch.empty(3, dtype=torch.int64, pin_memory=True)
        self.raw = torch.empty((*shape, 3), dtype=torch.float64, device=self.device)
        self.diagnostics = torch.empty((*shape, 3), dtype=torch.int32) if kernel.has_diagnostics else None
        self.requested = torch.ones(shape, dtype=torch.uint8, device=self.device)
        self.first = torch.empty(size, dtype=torch.uint8, device=self.device)
        self.later = torch.empty_like(self.requested)
        self.no_hints = self.raw.new_full(shape, torch.nan)
        self.generation = 0
        self.history = self.previous_theta = self.previous_vs = self.last_work = None
        self.previous_roots = self.previous_valid = self.previous_global = None
        self.global_share = self.periods.new_tensor(.65) if global_guide is not None and global_guide.refine else None
        self._cuda_projection = (_CudaGuideProjection(guide, size, self.count, cuda_windows.kernel.device)
                                 if cuda_guide else None)
        self._inference_pool = None
        if (guide is not None and not kernel.cuda and cuda_windows is None and size >= 512
                and kernel.threads >= 4 and torch.get_num_threads() == 1):
            self._inference_pool = ThreadPoolExecutor(max_workers=4, initializer=torch.init_num_threads)
        adapt = guide is not None and guide.motion_scaled and not frozen
        self.residual_head = (_OnlineResidualHead(size, self.count, self.device, guide.parameter_count)
                              if adapt and (not kernel.cuda or self.resident is not None) else None)
        if guide is not None:
            self.fractions = self.periods.new_tensor([.06, .16, .32, .60])
            self.coefficients = self.periods.new_tensor([.15, .35, .35, .15])
            log_periods = self.periods.log()
            self.period_feature = (self.periods / 20.).log()[None, :, None]
            self.period_distance = (log_periods[:, None] - log_periods).abs()
            capacity = min(size, training.row_limit)
            self.feedback_positions = torch.arange(capacity, device=self.device)

    def features(self, theta, vs, base_theta, base_vs, base_roots, known):
        size = len(theta)
        history = torch.where(known, base_roots, .92 * base_vs[:, -1:])
        if self.kernel.pack_shen_features is not None:
            features = torch.empty((size, self.count, self.guide.input_size), dtype=torch.float32)
            base, scale = torch.empty_like(history), torch.empty_like(history)
            inputs = (theta.data_ptr(), base_theta.data_ptr(), self.kernel.bounds.ctypes.data, _SHEN_SPLINE.ctypes.data,
                      self.periods.data_ptr(), self.period_feature.data_ptr(), history.data_ptr(),
                      features.data_ptr(), base.data_ptr(), scale.data_ptr())
            self.kernel.pack_shen_features(*inputs, size, self.count, self.kernel.threads)
            return features, base, scale
        depths = history[..., None] * self.periods[None, :, None] * self.fractions
        if self.kernel.layer_count == shen.LAYER_COUNT:
            z = depths.detach().numpy().reshape(size, -1).clip(0., shen.MAX_DEPTH)
            new, old = (torch.from_numpy(shen.profile(
                            physical_parameters(p.numpy(), shen.PRIOR, bounds=self.kernel.bounds), z))
                        .reshape(depths.shape) for p in (theta, base_theta))
        else:
            indices = (2. * depths).to(torch.int64).clamp(0, LAYER_COUNT - 1).reshape(size, -1)
            new = vs.gather(1, indices).reshape(depths.shape)
            old = base_vs.gather(1, indices).reshape(depths.shape)
        change = (new - old) / old.clamp_min(1e-6)
        base = history * (1. + (change * self.coefficients).sum(-1).clamp(-.25, .25))
        scale = (.015 * history).clamp_min(.005)
        delta = torch.cat((5. * (theta - base_theta), 2. * theta - 1.), dim=-1)
        fields = (
            delta[:, None, :].expand(-1, self.count, -1),
            8. * change,
            old / history[..., None] - 1.,
            self.period_feature.expand(size, -1, -1),
            (history[..., None] - 3.5) / 1.5,
        )
        if self.device.type == "cpu":
            # The clamp bounds are exactly representable in both precisions.
            # Assemble directly in the guide's FP32 input format.
            x = torch.empty((size, self.count, self.guide.input_size), dtype=torch.float32, device=self.device)
            return torch.cat(fields, dim=-1, out=x).clamp_(-8, 8), base, scale
        x = torch.cat(fields, dim=-1)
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

    def launch(self, material, center, width, radii, stream, certified=None, prior_curve=None):
        tensors = (material, self.periods, self.requested, center, width, radii,
                   self.raw, self.first, self.later)
        if self.diagnostics is not None:
            tensors += (self.diagnostics,)
        launch = self.kernel.launch
        if certified is not None:
            tensors += (certified, self.no_hints if prior_curve is None else prior_curve)
            launch = self.kernel.launch_certified
        args = tuple(t.data_ptr() if t is not None else None for t in tensors)
        args += (self.size, self.kernel.layer_count, self.count, self.kernel.threads)
        if stream is None:
            start = perf_counter()
            status = launch(*args)
            timing = perf_counter() - start
        else:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            with torch.cuda.device(self.device):
                start.record(stream)
                status = launch(*args, stream.cuda_stream)
                end.record(stream)
            timing = start, end
        if status:
            raise RuntimeError(f"packed solver on {self.device} failed with status {status}")
        return timing

    def launch_seeded(self, material, center, width, radii, motion=None):
        windows = self.cuda_windows
        if windows is None or windows.group_periods is None or windows.kernel.seed_joint is None:
            return self.launch(material, center, width, radii, None)
        started = perf_counter()
        predict = center is not self.no_hints
        preview_rows = None
        if self.preview_enabled and predict and motion is not None and self.count > 1:
            # Amortize the launch over enough particles with moderate moves.
            # Larger steps rarely pass the ordered solver's 8 m/s increment test.
            eligible = motion <= .14
            if int(eligible.sum()) >= max(16, self.size // 4):
                preview_rows = eligible
        certified, work, seconds, preview = (windows.seed_first_period(center, width, preview_rows)
                                             if predict else windows.seed_first_period())
        self.gpu_seed_evaluations += work
        self.gpu_seed_seconds += seconds
        seeded_s = perf_counter() - started
        elapsed = self.launch(material, center, width, radii, None, certified=certified, prior_curve=center)
        counts = self.raw.view(torch.int32).reshape(self.size, self.count, 6)
        counts[:, 0, 2] += windows.host_seed_work
        if preview is not None:
            probes = preview.view(torch.int32)[..., 3]
            counts[..., 3] += probes
            retained = self.raw[..., 0] == preview[..., 0]
            self.preview_retained += int(retained.sum())
            self.preview_evaluations += int(probes.sum())
            self.gpu_rejected_evaluations += int(probes[~retained].sum())
        return seeded_s + elapsed

    def launch_cpu_rows(self, rows, material, center, width, radii, certified=None, previous=None):
        if len(rows) == self.size and certified is None:
            return self.launch(material, center, width, radii, None)
        if not len(rows):
            return 0.
        index = torch.from_numpy(rows)
        subset = tuple(t.index_select(0, index) if t is not None else None for t in (material, center, width, radii))
        result = tuple(t.index_select(0, index) for t in (self.raw, self.first, self.later, self.diagnostics))
        models, c, w, r = subset
        output, first, later, work = result
        requested = self.requested.index_select(0, index)
        ordered = (models, self.periods, requested, c, w, r, output, first, later, work)
        dispatch = self.kernel.launch
        if certified is not None:
            dispatch = self.kernel.launch_certified
            ordered += (certified, previous)
        begin = perf_counter()
        status = dispatch(*(t.data_ptr() if t is not None else None for t in ordered),
                          len(rows), self.kernel.layer_count, self.count, self.kernel.threads)
        elapsed = perf_counter() - begin
        if status:
            raise RuntimeError(f"ordered CPU fallback failed with status {status}")
        for buffer, values in zip((self.raw, self.first, self.later, self.diagnostics), result):
            buffer.index_copy_(0, index, values)
        return elapsed

    def launch_windows(self, material, center, width, radii, base, position):
        motion = (position - self.previous_theta).abs().amax(1)
        previous = self.history
        proposal = torch.where(center.isfinite(), center, base)
        cutoff = .99 * material[:, -1, 2:3]
        supported = (self.previous_valid.all(1) & (motion <= .02) &
                     ((proposal > 1.01) & (proposal < cutoff - .002)).all(1))
        rows = np.flatnonzero(supported.numpy())
        if len(rows) < 16 or (self.preview_enabled and len(rows) < .35 * self.size):
            if self.gpu_tangent is not None:
                self.gpu_tangent.fill_(torch.nan)
            return self.launch_seeded(material, center, width, radii, motion)
        near = motion[rows, None] <= 3e-12
        limit = (.8 * motion[rows, None]).clamp(5e-8, .012)
        guesses = torch.where(near, previous[rows], proposal[rows])
        limits = torch.where(near, 1.25e-11 * guesses, limit)
        spacing = tangent = None
        if self.gpu_tangent is not None:
            spacing = self.guide.temporal_step(width[rows], motion[rows, None], limits)
            tangent = self.gpu_tangent[rows]
        windows = self.cuda_windows
        if windows.group_periods is None:
            stream = windows.submit(material.numpy()[rows], guesses, limits, spacing, tangent)
        else:
            all_guesses = torch.full_like(center, torch.nan)
            all_guesses[rows] = guesses
            all_limits = torch.zeros_like(width)
            all_limits[rows] = limits
            all_spacing = torch.zeros_like(width)
            all_spacing[rows] = spacing
            stream = windows.submit(None, all_guesses, all_limits, all_spacing, self.gpu_tangent)
        cpu = self.launch_cpu_rows(np.flatnonzero(~supported.numpy()), material, center, width, radii)
        if windows.group_periods is None:
            values, next_tangent, elapsed = windows.collect(len(rows), stream)
        else:
            values, next_tangent, elapsed = windows.collect(self.size, stream)
            values, next_tangent = values[rows], next_tangent[rows]
        roots = values[..., 0]
        # Keep only complete, temporally continuous curves on the same branch.
        change = roots - previous[rows]
        certified = roots.isfinite() & (change.abs() <= (.002 + 2. * motion[rows, None]).clamp_max(.018))
        if self.count > 1:
            adjacent = certified[:, :-1] & certified[:, 1:]
            consistent = torch.diff(change, dim=1).abs() <= (.001 + motion[rows, None]).clamp_max(.008)
            certified[:, 1:] &= ~adjacent | consistent
        complete = certified.all(1)
        good = rows[complete.numpy()]
        bad = rows[~complete.numpy()]
        self.raw[good] = values[complete]
        self.first[good] = 2
        self.later[good] = 2
        self.diagnostics[good] = 0
        candidates = torch.where(certified[~complete], roots[~complete], torch.nan)
        retry = self.launch_cpu_rows(bad, material, center, width, radii, candidates, previous[bad])
        retained = self.raw[rows, :, 0] == roots
        probes = values.view(torch.int32).reshape(len(rows), self.count, 6)[..., 2:4]
        self.gpu_fp32 += int(probes[..., 0].sum())
        if windows.group_periods is None or windows.kernel.joint_fp64:
            self.gpu_fp64 += int(probes[..., 1].sum())
        else:
            self.gpu_mixed += int(probes[..., 1].sum())
        self.gpu_rejected_evaluations += int(probes[~retained].sum())
        if next_tangent is not None:
            self.gpu_tangent.fill_(torch.nan)
            self.gpu_tangent[rows] = torch.where(retained, next_tangent, torch.nan)
        # Count speculative evaluations even when the ordered search replaces a curve.
        if len(bad):
            self.raw.view(torch.int32).reshape(self.size, self.count, 6)[bad, :, 2:4] += (
                values[~complete].view(torch.int32).reshape(len(bad), self.count, 6)[..., 2:4]
            )
        self.gpu_models += len(rows)
        self.gpu_accepted_models += len(good)
        self.gpu_accepted_slots += int(retained.sum())
        self.gpu_seconds += elapsed
        return max(cpu, elapsed) + retry

    def reverse_feedback(self, row, position, vs, candidates, valid):
        row = row[:len(row) // 4]
        previous = (self.previous_theta, self.previous_vs, self.previous_roots, self.previous_valid)
        theta, old_vs, roots, old_valid = (value.index_select(0, row) for value in previous)
        current = (position, vs, candidates, valid)
        base_theta, base_vs, base_roots, known = (value.index_select(0, row) for value in current)
        x, base, scale = self.features(theta, old_vs, base_theta, base_vs, base_roots, known)
        return x, base, scale, roots, old_valid & known

    @torch.no_grad()
    def _infer_rows(self, rows):
        return self.guide(rows)

    def _infer_parallel(self, features):
        # Split independent rows while leaving ATen and online training single-threaded.
        return torch.cat(list(self._inference_pool.map(self._infer_rows, features.chunk(4))))

    def bridge_windows(self, position, center, width, radii):
        predicted, global_width, global_radii = self.global_guide.hints(position)
        motion = (position - self.previous_theta).abs().amax(1, keepdim=True)
        anchor = torch.where(self.previous_valid & self.previous_global.isfinite(),
                             self.history - self.previous_global, 0.)
        global_center = predicted + anchor * (1. - 4. * motion).clamp_min(0.)
        self.previous_global = predicted if self.generation < GLOBAL_HANDOFF_GENERATIONS else None

        valid_local = center.isfinite()
        valid_global = global_center.isfinite()
        decay = (GLOBAL_HANDOFF_GENERATIONS + 1 - self.generation) / (GLOBAL_HANDOFF_GENERATIONS - 1)
        share = self.global_share * decay * (motion / .15).clamp_max(1.)
        share = torch.where(valid_local, share, 1.)
        share = torch.where(valid_global, share, 0.)
        bridge = (center, global_center)
        center = torch.lerp(torch.where(valid_local, center, global_center),
                            torch.where(valid_global, global_center, center), share)
        width = torch.lerp(torch.where(valid_local, width, global_width),
                           torch.where(valid_global, global_width, width), share)
        radii = global_radii if radii is None else torch.lerp(radii, global_radii, share).contiguous()
        return center, width, radii, bridge

    def observe_bridge(self, candidates, valid, bridge):
        local, absolute = bridge
        known = valid & local.isfinite() & absolute.isfinite()
        delta = torch.where(known, absolute - local, 0.)
        error = torch.where(known, candidates - local, 0.)
        pairs = known[:, 1:] & known[:, :-1]
        change = torch.diff(delta, dim=1) * pairs
        cross = (delta[:, 0] * error[:, 0]).sum() + (change * torch.diff(error, dim=1)).sum()
        energy = delta[:, 0].square().sum() + change.square().sum()
        best = torch.where(energy > 1e-12, (cross / energy.clamp_min(1e-12)).clamp(0., 1.), self.global_share)
        self.global_share.lerp_(best, .5)

    def guide_windows(self, position, vs):
        center = width = self.no_hints
        radii = inputs = correction = bridge = None
        if self.history is not None:
            known = self.history.isfinite()
            features, base, scale = self.features(position, vs, self.previous_theta, self.previous_vs,
                                                  self.history, known)
            inputs = features, base, scale, known
            if self.guide.ready:
                project = self._cuda_projection
                if self._inference_pool is not None and torch.get_num_threads() == 1:
                    project = self._infer_parallel
                if project is None:
                    center, width, radii = self.guide.hints(features, base, scale)
                else:
                    center, width, radii = self.guide.hints(features, base, scale, project=project)
                if self.residual_head is not None:
                    step = position - self.previous_theta
                    neural = center
                    center, radii, local = self.residual_head.suggest(step, base, center, radii)
                    correction = step, local, neural
                center = torch.where(known, center, torch.nan)
                width = torch.where(known, width, torch.nan)
            else:
                # Before the first fit, the depth-weighted velocity change is
                # already available as a physical prior for the residual MLP.
                center = torch.where(known, base, torch.nan)
                width = torch.full_like(base, .06)
            if self.previous_global is not None:
                center, width, radii, bridge = self.bridge_windows(position, center, width, radii)
        elif self.global_guide is not None and self.global_guide.ready:
            center, width, radii = self.global_guide.hints(position)
            if self.global_share is not None and GLOBAL_HANDOFF_GENERATIONS > 1:
                self.previous_global = center.clone()
            if not self.frozen and self.size >= 8:
                # Reserve some independent physical labels in each new swarm.
                center[::16] = width[::16] = torch.nan
        if center is not self.no_hints:
            # Retain a short first attempt. When a large parameter step misses
            # it, a wider signed search is cheaper than restarting at the floor.
            if radii is not None:
                radii[:, 0] = torch.minimum(radii[:, 0], 1.5 * width[:, 0])
            if self.previous_theta is not None:
                displacement = (position - self.previous_theta).abs().amax(1, keepdim=True)
                width = torch.maximum(width, (.65 * displacement).clamp_max(.16))
            else:
                width = width.clamp_min(.16)
        return center, width, radii, inputs, correction, bridge

    def remember(self, position, vs, candidates, valid, hinted, inputs, correction, bridge, feedback_count):
        frame = global_frame = None
        if bridge is not None and self.previous_global is not None and self.guide.ready:
            self.observe_bridge(candidates, valid, bridge)
        if correction is not None:
            step, local, neural = correction
            self.residual_head.observe(step, candidates, valid & self.previous_valid, local, neural)
        if feedback_count and inputs is not None:
            features, base, scale, known = inputs
            positions = self.feedback_positions[:feedback_count] * self.size // feedback_count
            row = (positions + (self.generation - 2)) % self.size
            if feedback_count >= 4:
                # Keep half the rotating sample representative. For the other half, compare
                # two particles in each stratum using only roots already computed this generation.
                n = feedback_count // 2
                first = row[:n]
                other = (first + self.size // (2 * feedback_count)) % self.size
                pool = torch.cat((first, other))
                usable = valid[pool] & known[pool]
                errors = ((candidates[pool] - base[pool]).abs() / scale[pool]).masked_fill(~usable, -1.)
                left, right = errors.amax(1).chunk(2)
                row[:n] = torch.where(right > left, other, first)
            label_valid = valid.index_select(0, row) & known.index_select(0, row)
            motion = (position[row] - self.previous_theta[row]).abs().amax(1)
            label_valid &= motion[:, None] >= 2e-6
            direct = tuple(t.index_select(0, row) for t in (features, base, scale, candidates)) + (label_valid,)
            reverse = (None if self.previous_roots is None or len(row) < 4 else
                       self.reverse_feedback(row, position, vs, candidates, valid))
            frame = direct, reverse
        elif not self.frozen and self.generation == 1 and self.global_guide is not None:
            rows = (~hinted.any(1)).nonzero().flatten()
            limit = self.training.global_row_limit
            if len(rows) > limit:
                rows = rows[torch.arange(limit, device=self.device) * len(rows) // limit]
            global_frame = position[rows], candidates[rows], valid[rows]
        self.history = self.fill_history(candidates, valid)
        self.previous_vs = vs.clone(memory_format=torch.contiguous_format)
        self.previous_theta = position.clone() if not self.kernel.cuda or self.resident else position
        self.previous_valid = valid
        if not self.frozen and (not self.kernel.cuda or self.resident is not None):
            self.previous_roots = candidates.clone()
        return frame, global_frame

    def solve_resident(self, position, feedback_count):
        self.generation += 1
        layer_start, layer_end, forward_end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        layer_start.record()
        vs = self.resident.pack(position)
        layer_end.record()
        center, width, radii, inputs, correction, bridge = self.guide_windows(position, vs)
        guess = limits = spacing = motion = None
        if inputs is not None:
            _, base, _, _ = inputs
            motion = (position - self.previous_theta).abs().amax(1)
            proposal = torch.where(center.isfinite(), center, base)
            supported = (self.previous_valid & (motion[:, None] <= .02) &
                         (proposal > 1.01) & (proposal < .99 * vs[:, -1:] - .002))
            near = motion[:, None] <= 3e-12
            guess = torch.where(supported, torch.where(near, self.history, proposal), torch.nan)
            limits = torch.where(near, 1.25e-11 * guess, (.8 * motion[:, None]).clamp(5e-8, .012))
            spacing = self.guide.temporal_step(width, motion[:, None], limits).contiguous()
        prior = None if self.history is None else torch.where(self.previous_valid, self.history, torch.nan)
        timing = self.resident.solve(self.requested, center, width, radii, guess, limits, spacing, prior,
                                    motion, self.raw, self.first, self.later)
        candidates = self.raw[..., 0]
        valid = candidates.isfinite() & (candidates > 0.) & (candidates < vs[:, -1:])
        hinted = center.isfinite()
        fallback = ((self.later == 1) | ((candidates - center).abs() > width)) & hinted
        fallback[:, 0] = torch.where(self.first != 0, self.first == 1, fallback[:, 0])
        frame, global_frame = self.remember(position, vs, candidates, valid, hinted, inputs, correction, bridge,
                                            feedback_count)
        counts = self.raw.view(torch.int32).reshape(self.size, self.count, 6)[..., 2:4]
        slots = hinted.sum()
        result = dict(c=torch.where(valid, candidates, torch.nan), valid=valid, n_eval=counts.sum(),
                      kernel_events=timing, layer_events=(layer_start, layer_end),
                      forward_events=(layer_end, forward_end), fallback_slots=fallback.sum(), window_slots=slots,
                      global_window_slots=slots if self.generation == 1 and self.global_guide else slots.new_zeros(()))
        forward_end.record()
        return result, frame, global_frame

    def solve(self, models, theta=None, *, feedback_count=0):
        if self.group_stream is not None:
            self.group_stream.synchronize()
            self.group_stream = None
        self.generation += 1
        frame = global_frame = None
        if self.kernel.cuda:
            target = self.host_material.numpy()
            np.copyto(target[:3], models.transpose(2, 1, 0)[1:], casting="no")
            if self.kernel.material_fields == 4:
                np.copyto(target[3], models[:, :, 0].T, casting="no")
            self.material.copy_(self.host_material, non_blocking=True)
            material = self.material
            vs = material[1].T
        else:
            material = torch.from_numpy(models)
            vs = material[..., 2]
            if self.cuda_windows is not None and self.cuda_windows.group_periods is not None:
                self.cuda_windows.pack(models, theta)
        position = None if theta is None else torch.from_numpy(theta).to(self.device)
        hint_start = perf_counter()
        center, width, radii, inputs, correction, bridge = self.guide_windows(position, vs)
        guide_s = perf_counter() - hint_start

        # Preserve particle histories while grouping GPU work with similar recent counts.
        c_hint, w_hint = center, width
        original_order = None
        if self.last_work is not None:
            order = torch.argsort(self.last_work, stable=True)
            original_order = torch.argsort(order)
            material = material.index_select(2, order)
            c_hint, w_hint = center.index_select(0, order), width.index_select(0, order)
            if radii is not None:
                radii = radii.index_select(0, order)
        stream = torch.cuda.current_stream(self.device) if self.kernel.cuda else None
        phase_start = perf_counter()
        if self.cuda_windows is not None and inputs is not None:
            timing = self.launch_windows(material, center, width, radii, inputs[1], position)
        elif self.cuda_windows is not None:
            timing = self.launch_seeded(material, center, width, radii)
        else:
            timing = self.launch(material, c_hint, w_hint, radii, stream)
        phase_wall_s = perf_counter() - phase_start
        candidates = self.raw[..., 0]
        counts = self.raw.view(torch.int32).reshape(self.size, self.count, 6)
        hinted = c_hint.isfinite()
        fallback = ((self.later == 1) | ((candidates - c_hint).abs() > w_hint)) & hinted
        fallback[:, 0] = torch.where(self.first != 0, self.first == 1, fallback[:, 0])
        if original_order is not None:
            candidates = candidates.index_select(0, original_order)
        group_wall_s = 0.
        if self.cuda_windows is not None and self.group_columns is not None:
            start = perf_counter()
            self.group_stream = self.cuda_windows.submit_group(candidates.numpy()[:, self.group_columns])
            group_wall_s = perf_counter() - start
        guide_valid = None
        feedback_start = perf_counter()
        if self.guide is not None:
            guide_valid = candidates.isfinite() & (candidates > 0.) & (candidates < vs[:, -1:])
            frame, global_frame = self.remember(position, vs, candidates, guide_valid, hinted, inputs, correction,
                                                bridge, feedback_count)
        feedback_s = perf_counter() - feedback_start
        if self.kernel.cuda:
            work = (counts[..., 2] + counts[..., 3]).sum(1)
            if self.guide is not None:
                self.last_work = work if original_order is None else work.index_select(0, original_order)
            totals = (work.sum(), fallback.sum(), hinted.sum())
            self.host_curves.copy_(candidates, non_blocking=True)
            self.host_counts.copy_(torch.stack(totals), non_blocking=True)
            stream.synchronize()
            curves = self.host_curves.numpy()
            evaluations, fallback_slots, window_slots = map(int, self.host_counts)
            start, end = timing
            kernel_seconds = start.elapsed_time(end) / 1000.
        else:
            curves = candidates.numpy()
            if self.diagnostics is None:
                evaluations = int(counts[..., 2:4].sum())
            else:
                scan, refine, window = map(int, counts[..., 2:5].sum(dim=(0, 1)))
                evaluations = scan + refine
            fallback_slots, window_slots = int(fallback.sum()), int(hinted.sum())
            kernel_seconds = timing
        valid = (guide_valid.numpy().copy() if guide_valid is not None and not self.kernel.cuda else
                 np.isfinite(curves) & (curves > 0.) & (curves < models[:, -1:, 2]))
        global_slots = window_slots if self.generation == 1 and self.global_guide is not None else 0
        result = dict(c=np.where(valid, curves, np.nan), valid=valid, n_eval=evaluations,
                      fallback_slots=fallback_slots, window_slots=window_slots, global_window_slots=global_slots,
                      kernel_s=kernel_seconds)
        if self.guide is not None and not self.kernel.cuda:
            # Host timings for CPU and hybrid solves. The hybrid phase path
            # synchronizes before returning, but group work may still be in flight.
            result.update(guide_s=guide_s, phase_wall_s=phase_wall_s, feedback_s=feedback_s,
                          group_wall_s=group_wall_s)
        if self.diagnostics is not None:
            per_model = self.diagnostics.sum(dim=1).numpy()
            result.update(scan_evaluations=scan, refine_evaluations=refine, window_evaluations=window,
                          fallback_evaluations=int(per_model[:, 0].sum()), reused_evaluations=int(per_model[:, 1].sum()),
                          model_fallback_evaluations=per_model[:, 0], model_cutoff_brackets=per_model[:, 2])
        return result, frame, global_frame

class GuidedForward:
    """Solve consecutive batches with stable row-to-particle correspondence.

    Periods and the prior are fixed for this instance. Use reset_history()
    between independent trajectories or grid cells to share guides, replay and model budgets.
    """

    def __init__(self, periods, *, backend="cpu", native_dir=DEFAULT_NATIVE_DIR, workers=8, cuda_threads=16,
                 prior=DEFAULT_PRIOR, seed=2025, checkpoint=None, replay=None, frozen=False, cuda_resident=False,
                 group_periods=None, training_policy=None, guide_architecture=None, cuda_group_analytic=None,
                 cuda_guide=None, bounds=None, cpu_group_analytic=None, cuda_preview=False):
        if prior not in BOUNDS:
            raise ValueError(f"unknown model prior {prior!r}")
        if bounds is not None and (prior != shen.PRIOR or cuda_resident):
            raise ValueError("regional bounds require the Shen prior with host-side PSO controls")
        self.bounds = BOUNDS[prior] if bounds is None else shen.regional_bounds(bounds)
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("guide seed must be a nonnegative integer")
        if training_policy not in (None, TRAINING_POLICY):
            raise ValueError(f"only training_policy={TRAINING_POLICY!r} is supported")
        if guide_architecture not in (None, DEFAULT_GUIDE_ARCHITECTURE):
            raise ValueError(f"new guides use {DEFAULT_GUIDE_ARCHITECTURE}")
        self.periods, self.prior, self.backend = period_grid(periods), prior, backend
        if cuda_group_analytic is None:
            cuda_group_analytic = backend == "cuda" and group_periods is not None
        if cpu_group_analytic is None:
            cpu_group_analytic = backend == "cpu" and group_periods is not None
        if cuda_group_analytic and (backend != "cuda" or group_periods is None):
            raise ValueError("cuda_group_analytic requires CUDA with group periods")
        self.cuda_group_analytic = cuda_group_analytic
        if cpu_group_analytic and (backend != "cpu" or group_periods is None):
            raise ValueError("cpu_group_analytic requires CPU with group periods")
        self.cpu_group_analytic = cpu_group_analytic
        self.group_periods = None
        if group_periods is not None:
            if cuda_resident:
                raise ValueError("joint phase/group runs use the hybrid CUDA path without cuda_resident")
            self.group_periods = period_grid(group_periods)
            self._group_columns = np.searchsorted(self.periods, self.group_periods)
            if (np.any(self._group_columns == len(self.periods))
                    or not np.array_equal(self.periods[self._group_columns], self.group_periods)):
                raise ValueError("group periods must be included in the phase solve grid")
        self._kernel = _PackedKernel(self.periods, backend, native_dir, workers, cuda_threads, prior, bounds=self.bounds)
        if not cuda_preview:
            self._kernel.preview_joint = None
        if self.group_periods is not None:
            self._group = PackedGroupVelocity(self.group_periods, workers=workers, native_dir=native_dir,
                                              polish=False, prior=prior, analytic=cpu_group_analytic)
        if cuda_resident and (self._kernel.launch_resident is None or self._kernel.pack_device is None):
            raise ValueError("cuda_resident requires a CUDA backend and a CUDA library with resident solving")
        self.cuda_resident = cuda_resident
        self._compute, self._cuda_windows = self._kernel, None
        companion = Path(native_dir) / library_name("cpu", prior=prior)
        if backend == "cuda" and (self.group_periods is not None or prior == shen.PRIOR):
            if self._kernel.launch_neural is None or (self.group_periods is not None and not all((
                    self._kernel.launch_group, self._kernel.prepare_joint, self._kernel.launch_joint_windows))):
                raise RuntimeError("rebuild the CUDA library to enable hybrid modeling")
            self._compute = _PackedKernel(self.periods, "cpu", native_dir, workers, cuda_threads, prior,
                                           bounds=self.bounds)
            if self._compute.launch_certified is None:
                raise RuntimeError("rebuild the CPU library to enable hybrid modeling")
            self._cuda_windows = self._kernel
        elif (not cuda_resident and prior != shen.PRIOR and self._kernel.arch == 86
              and self._kernel.launch_local is not None and companion.is_file()
                and self.periods[0] >= 6. and self.periods[-1] <= 1000.):
            ordered = _PackedKernel(self.periods, "cpu", native_dir, workers, cuda_threads, prior)
            if ordered.has_diagnostics and ordered.launch_certified is not None:
                self._compute, self._cuda_windows = ordered, self._kernel
        if cuda_guide is None:
            cuda_guide = self._cuda_windows is not None
        if cuda_guide and self._cuda_windows is None:
            raise ValueError("cuda_guide requires hybrid CUDA modeling")
        self.cuda_guide = cuda_guide
        device = self._compute.device
        archived = transfer = model_budget = None
        if checkpoint is not None:
            archived = LiveBracketGuide.read_checkpoint(checkpoint)
            transfer = archived.get("transfer")
            model_budget = archived.get("model_budget")
        if cuda_preview:
            if backend != "cuda" or self.group_periods is None:
                raise ValueError("cuda_preview requires joint CUDA modeling")
            if self._kernel.preview_joint is None or self._kernel.seed_joint is None:
                raise RuntimeError("rebuild the CUDA library to enable speculative period solves")
        parameters = len(BOUNDS[prior])
        if checkpoint is None:
            self.guide = LiveBracketGuide.cold(seed, device, motion_scaled=not self._compute.cuda or cuda_resident,
                                              input_size=2 * parameters + 10)
        else:
            self.guide = LiveBracketGuide.from_checkpoint(archived, self.periods, device)
            if self.guide.parameter_count != parameters:
                raise ValueError("checkpoint guide inputs do not match the model prior")
            if transfer is not None and (transfer.get("version") != TRANSFER_VERSION
                                         or transfer.get("prior") != prior
                                         or not np.array_equal(transfer["bounds"].numpy(), self.bounds)):
                raise ValueError("checkpoint replay format or model prior does not match this solver")
            if guide_architecture is not None and self.guide.architecture != guide_architecture:
                raise ValueError("checkpoint architecture does not match the requested guide")
        saved_mode = (model_budget or {}).get("replay", "both") if transfer is None else transfer["mode"]
        self.replay_mode = saved_mode if replay is None else replay
        if self.replay_mode not in REPLAY_MODES:
            raise ValueError(f"replay must be one of {REPLAY_MODES}")
        self.frozen = frozen
        self.local_replay = self.global_guide = None
        replay_device = device if cuda_resident else "cpu"
        if self.replay_mode != "off":
            if transfer is None:
                self.local_replay = ReplayBuffer(LOCAL_REPLAY_CAPACITY, seed % (1 << 64), device=replay_device)
            else:
                count = len(self.periods)
                shapes = ((count, self.guide.input_size),) + ((count,),) * 4
                self.local_replay = ReplayBuffer.from_state(transfer["local"], shapes, device=replay_device)
        if self.replay_mode == "both":
            self.global_guide = GlobalBracketGuide(self.periods, seed + 2, device, replay_device=replay_device,
                                                   refine=True, parameters=parameters)
            if transfer is not None and transfer["global"] is not None:
                self.global_guide.restore(transfer["global"])
        self._training = _OnlineTraining(self.guide, self.local_replay, self.global_guide, device)
        self._planned_iterations = None
        self._training.restore(model_budget, prior)
        self._training_start = self._training.counts()
        self._batch = None
        self._cuda_buffers = None
        self._packed_layers = None

    @classmethod
    def from_observation(cls, observation, **options):
        """Use the effective period grid of a phase or joint observation."""
        return cls(observation.periods, group_periods=getattr(observation, "group_periods", None), **options)

    @property
    def kernel_sha256(self):
        return self._kernel.digest

    @property
    def threads(self):
        return max(32, self._kernel.threads) if self._cuda_windows or self.cuda_resident else self._kernel.threads

    @property
    def device(self):
        return self._compute.device

    def transfer_status(self):
        global_guide = self.global_guide
        status = dict(replay=self.replay_mode, frozen=self.frozen,
                    guide_architecture=self.guide.architecture,
                    motion_head_ready=self.guide.motion_head is not None,
                    local_samples=0 if self.local_replay is None else len(self.local_replay),
                    global_samples=0 if global_guide is None else len(global_guide.replay),
                    calibration_samples=0 if global_guide is None else len(global_guide.calibration),
                    global_steps=0 if global_guide is None else global_guide.steps,
                    global_ready=global_guide is not None and global_guide.ready,
                    global_residual_ready=global_guide is not None and global_guide.residual_weights is not None)
        if self.backend == "cpu" and self.group_periods is not None:
            status["cpu_group_method"] = "analytic_fp64" if self.cpu_group_analytic else "stencil"
        if self.backend == "cuda" and self.group_periods is not None:
            status["cuda_preview"] = self._kernel.preview_joint is not None and len(self.periods) > 1
            status["cuda_first_period_hints"] = self._kernel.seed_hinted is not None
            status["cuda_group_method"] = "analytic" if self.cuda_group_analytic else "stencil"
            status["cuda_joint_phase_precision"] = "fp64" if self._kernel.joint_fp64 else "compensated"
            status["cuda_joint_layer_packing"] = "device" if self._kernel.pack_joint_shen is not None else "host"
        if self._cuda_windows is not None:
            status["local_inference_device"] = "cuda" if self.cuda_guide else "cpu"
        return status

    def solve(self, theta):
        """Return phase and, when requested, group velocities with validity masks."""
        theta = np.ascontiguousarray(np.atleast_2d(theta), dtype=np.float64)
        if not len(theta):
            raise ValueError("theta must contain at least one model")
        if not theta.flags.writeable:
            theta = theta.copy()
        if self._batch is not None and self._batch.size != len(theta):
            raise ValueError("batch size changed; call reset_history() before starting a new trajectory")
        if self.cuda_resident:
            result = self.solve_device(torch.from_numpy(theta).to(self.device))
            timings = {key + "_s": result.pop(key + "_events")
                       for key in ("layer", "forward", "kernel", "training")}
            torch.cuda.current_stream(self.device).synchronize()
            result = {key: (value.cpu().numpy() if value.ndim else int(value)) if torch.is_tensor(value) else value
                      for key, value in result.items()}
            result.update({key: start.elapsed_time(end) / 1000. for key, (start, end) in timings.items()})
            return result
        begin = perf_counter()
        if self._compute.pack_layers is None and self._compute.pack_shen is None:
            models = full_layers(theta, self.prior, bounds=self.bounds)
        else:
            models = self._compute.elastic_models(theta, self.prior, out=self._packed_layers)
            self._packed_layers = models
        layer_s = perf_counter() - begin
        if self._batch is None:
            self._training.configure(len(theta), self._planned_iterations)
            windows = self._cuda_buffers
            if self._cuda_windows is not None and (windows is None or windows.size != len(theta)):
                windows = _CudaWindows(self._cuda_windows, len(theta), self.group_periods,
                                       analytic=self.cuda_group_analytic)
                # Each batch gets fresh histories. Scratch space is overwritten
                # by pack/submit before use on all hybrid devices.
                self._cuda_buffers = windows
            self._batch = _PackedBatch(self._compute, len(theta), self.guide, frozen=self.frozen,
                                       global_guide=self.global_guide, cuda_windows=windows, training=self._training,
                                       group_columns=getattr(self, "_group_columns", None),
                                       cuda_guide=self.cuda_guide)
        count = 0 if self.frozen else self._training.sample_count(len(theta))
        begin = perf_counter()
        result, frame, global_frame = self._batch.solve(models, theta, feedback_count=count)
        pending_group = self._batch.group_stream is not None
        if self.group_periods is not None and not pending_group:
            self._add_group(models, result)
        forward_s = perf_counter() - begin
        begin = perf_counter()
        if not self.frozen:
            stride = 1 if self._batch.generation * len(theta) <= EARLY_REPLAY_MODELS else 4
            self._training.observe(len(theta), frame, global_frame, stride, result)
        trained = perf_counter()
        if pending_group:
            self._add_group(models, result)
            forward_s += perf_counter() - trained
        return dict(result, layer_s=layer_s, forward_s=forward_s, training_s=trained - begin)

    def _add_group(self, models, result):
        start = perf_counter()
        stream = self._batch.group_stream
        if stream is None:
            phase = result["c"][:, self._group_columns]
            group = self._group.solve(models, phase, validate=False)
        else:
            group = self._batch.cuda_windows.collect_group(models, self._group, stream)
            self._batch.group_stream = None
        result.update(group)
        result["n_eval"] += result["group_evaluations"]
        result["kernel_s"] += result["group_s"]
        result["group_wall_s"] += perf_counter() - start

    def solve_device(self, theta, *, validate=True):
        """Return physical curves and counters on CUDA, without reading them back."""
        if not self.cuda_resident:
            raise ValueError("device solves require cuda_resident=True")
        if (not torch.is_tensor(theta) or theta.device != self.device or theta.dtype != torch.float64
                or theta.ndim != 2 or theta.shape[1] != N_PARAMETERS or not len(theta)):
            raise ValueError("theta must be a nonempty float64 [batch,13] tensor on the solver device")
        if validate and not (torch.isfinite(theta) & (theta >= 0.) & (theta <= 1.)).all():
            raise ValueError("theta must be finite and in the unit hypercube")
        if self._batch is not None and self._batch.size != len(theta):
            raise ValueError("batch size changed; call reset_history() before starting a new trajectory")
        if self._batch is None:
            self._training.configure(len(theta), self._planned_iterations)
            self._batch = _PackedBatch(self._compute, len(theta), self.guide, frozen=self.frozen,
                                       global_guide=self.global_guide, resident_prior=self.prior, training=self._training)
        count = 0 if self.frozen else self._training.sample_count(len(theta))
        result, frame, global_frame = self._batch.solve_resident(theta.detach().contiguous(), count)
        train_start, train_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        train_start.record()
        if not self.frozen:
            stride = 1 if self._batch.generation * len(theta) <= EARLY_REPLAY_MODELS else 4
            self._training.observe(len(theta), frame, global_frame, stride, result)
        train_end.record()
        return dict(result, training_events=(train_start, train_end))

    def finish(self):
        """Finish eligible updates and carry partial model budgets forward."""
        if not self.frozen:
            self._training.finish()
        counts = {key: value - self._training_start[key] for key, value in self._training.counts().items()}
        head = None if self._batch is None else self._batch.residual_head
        if self._batch is not None and self._batch.cuda_windows is not None:
            counts.update(gpu_models=self._batch.gpu_models, gpu_accepted_models=self._batch.gpu_accepted_models,
                          gpu_accepted_slots=self._batch.gpu_accepted_slots, gpu_kernel_s=self._batch.gpu_seconds,
                          gpu_fp32_evaluations=self._batch.gpu_fp32, gpu_fp64_evaluations=self._batch.gpu_fp64,
                          gpu_mixed_evaluations=self._batch.gpu_mixed,
                          gpu_rejected_evaluations=self._batch.gpu_rejected_evaluations,
                          gpu_seed_evaluations=self._batch.gpu_seed_evaluations,
                          preview_evaluations=self._batch.preview_evaluations,
                          preview_retained_slots=self._batch.preview_retained,
                          gpu_seed_s=self._batch.gpu_seed_seconds)
        return dict(counts, adapted_models=0 if head is None else int(head.selected),
                    policy=TRAINING_POLICY, update_every_models=self._training.interval,
                    models_per_feedback=self._training.sample_stride, local_row_limit=self._training.row_limit,
                    current_row_limit=self._training.sample_limit,
                    global_update_every_models=GLOBAL_UPDATE_MODELS, pending_models=self._training.local_models)

    def reset_history(self, *, iterations=None):
        """Finish the current trajectory and clear its particle histories."""
        if iterations is not None and (not isinstance(iterations, int) or iterations < 1):
            raise ValueError("iterations must be a positive integer")
        self.finish()
        if self._batch is not None and self._batch.group_stream is not None:
            self._batch.group_stream.synchronize()
        self._planned_iterations = iterations
        self._batch = None
        self._training_start = self._training.counts()

    def save_checkpoint(self, path):
        """Save the guides, optimizers and the unfinished model budget."""
        self.finish()
        transfer = None
        if self.local_replay is not None:
            transfer = {
                "version": TRANSFER_VERSION, "prior": self.prior, "bounds": torch.from_numpy(self.bounds),
                "mode": self.replay_mode, "local": self.local_replay.state_dict(),
                "global": None if self.global_guide is None else self.global_guide.checkpoint(),
            }
        budget = self._training.state_dict(self.prior)
        budget["replay"] = self.replay_mode
        self.guide.save(path, self.periods, transfer=transfer, model_budget=budget)


def validate_elastic_grid(models):
    h = models[:, :-1, 0]
    if models.shape[1] == shen.LAYER_COUNT:
        grid_ok = np.all(h >= 0.) and np.allclose(h.sum(axis=1), shen.MAX_DEPTH, rtol=0., atol=1e-10)
    else:
        grid_ok = np.all(h == .5)
    if (not grid_ok or not np.all(models[:, -1, 0] == 0.) or not np.isfinite(models).all()
            or not np.all(models[..., 1] > models[..., 2]) or not np.all(models[..., 2:] > 0)):
        raise ValueError("expected a supported elastic grid over a half-space with positive Vs/density and Vp > Vs")


class PhysicalForward:
    """Reuse the packed solver for independent batches on a fixed period grid."""

    def __init__(self, periods, *, backend="cpu", native_dir=DEFAULT_NATIVE_DIR, workers=8, cuda_threads=16,
                 prior=DEFAULT_PRIOR):
        self.periods = period_grid(periods)
        self._kernel_options = (backend, native_dir, workers, cuda_threads, prior)
        self.layer_count = shen.LAYER_COUNT if prior == shen.PRIOR else LAYER_COUNT
        self._batch = None

    def solve(self, models):
        """Solve a batch of elastic models without neural hints."""
        models = np.ascontiguousarray(models, dtype=np.float64)
        if models.ndim != 3 or models.shape[1:] != (self.layer_count, 4) or not len(models):
            raise ValueError(f"elastic models must have shape [batch, {self.layer_count}, 4]")
        validate_elastic_grid(models)
        batch = self._batch
        if batch is None or batch.size != len(models):
            kernel = _PackedKernel(self.periods, *self._kernel_options) if batch is None else batch.kernel
            self._batch = _PackedBatch(kernel, len(models))
        result, _, _ = self._batch.solve(models)
        return result


def solve_physical(models, periods, *, backend="cpu", native_dir=DEFAULT_NATIVE_DIR, workers=8, cuda_threads=16,
                   prior=DEFAULT_PRIOR):
    """Solve one elastic batch with the packed solver and no guide."""
    solver = PhysicalForward(periods, backend=backend, native_dir=native_dir, workers=workers,
                             cuda_threads=cuda_threads, prior=prior)
    return solver.solve(models)
