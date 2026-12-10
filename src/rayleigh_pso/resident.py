"""Persistent material, windows and ordered-search work buffers on CUDA."""

import torch

from .models import BOUNDS, DEPTH, _basis


class ResidentPhysics:
    def __init__(self, kernel, size, prior):
        self.kernel, self.size, self.count = kernel, size, len(kernel.periods)
        device = kernel.device
        self.threads = max(32, kernel.threads)
        bounds = torch.tensor(BOUNDS[prior], dtype=torch.float64, device=device)
        self.lower, self.span = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
        self.crust = torch.tensor(_basis(4).T.copy(), device=device)
        self.mantle = torch.tensor(_basis(5).T.copy(), device=device)
        self.material = torch.empty((3, len(DEPTH), size), dtype=torch.float64, device=device)
        self.constants = self.material.new_empty((4, len(DEPTH), size))
        shape = (size, self.count)
        self.trials = self.material.new_empty((*shape, 3))
        self.certified = self.material.new_empty(shape)
        self.tangent = self.material.new_full(shape, torch.nan)
        self.next_tangent = self.material.new_empty(shape)
        self.floor = self.material.new_empty(size)
        self.queue = torch.empty(size, dtype=torch.int32, device=device)
        self.queue_size = torch.empty(1, dtype=torch.int32, device=device)

    def pack(self, theta):
        parameters = self.lower + theta * self.span
        crust = parameters[:, 4:8] @ self.crust
        mantle = parameters[:, 8:] @ self.mantle
        crust[:, 0] = parameters[:, 2]
        mantle[:, 0] = crust[:, -1]
        stream = torch.cuda.current_stream(self.kernel.device)
        tensors = (parameters, crust, mantle, self.material)
        status = self.kernel.pack_device(*(a.data_ptr() for a in tensors), self.size, stream.cuda_stream)
        if status:
            raise RuntimeError(f"CUDA profile packing failed with status {status}")
        return self.material[1].T

    def solve(self, requested, center, width, radii, guess, limits, spacing, history, motion, raw, first, later):
        stream = torch.cuda.current_stream(self.kernel.device)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        inputs = (self.material, self.kernel.periods, requested, center, width, radii,
                  guess, limits, spacing, history, motion, self.tangent)
        outputs = (raw, self.trials, self.next_tangent, self.constants, self.certified,
                   self.floor, self.queue, self.queue_size, first, later)
        start.record(stream)
        status = self.kernel.launch_resident(
            *(value.data_ptr() if value is not None else None for value in (*inputs, *outputs)),
            self.size, self.count, self.threads, stream.cuda_stream,
        )
        end.record(stream)
        if status:
            raise RuntimeError(f"CUDA resident solve failed with status {status}")
        self.tangent, self.next_tangent = self.next_tangent, self.tangent
        return start, end
