"""Bounded replay of complete model rows, with a portable sampling state."""

import torch


class ReplayBuffer:
    """Keep a uniform reservoir of rows without retaining their original batches."""

    def __init__(self, capacity, seed, *, device="cpu"):
        self.capacity = capacity
        self.device = torch.device(device)
        self.generator = torch.Generator().manual_seed(seed)
        self.values = ()
        self.keys = torch.empty(capacity, dtype=torch.float64)
        self.size = 0

    def __len__(self):
        return self.size

    def append(self, arrays):
        count = len(arrays[0])
        if not count:
            return
        arrays = tuple(value.detach().to(self.device) for value in arrays)
        keys = torch.rand(count, dtype=self.keys.dtype, generator=self.generator)
        if not self.values:
            self.values = tuple(value.new_empty((self.capacity, *value.shape[1:])) for value in arrays)

        # Fill unused slots, then replace only the rows with the lowest random keys.
        free = min(count, self.capacity - self.size)
        end = self.size + free
        for destination, value in zip(self.values, arrays):
            destination[self.size:end].copy_(value[:free])
        self.keys[self.size:end].copy_(keys[:free])
        self.size = end
        if free == count:
            return

        retained = torch.cat((self.keys, keys[free:])).topk(self.capacity, sorted=False).indices
        kept = retained < self.capacity
        replaced = torch.ones(self.capacity, dtype=torch.bool)
        replaced[retained[kept]] = False
        dropped = replaced.nonzero(as_tuple=True)[0]
        source = retained[~kept] - self.capacity + free
        destination_rows, source_rows = dropped.to(self.device), source.to(self.device)
        for destination, value in zip(self.values, arrays):
            destination.index_copy_(0, destination_rows, value.index_select(0, source_rows))
        self.keys.index_copy_(0, dropped, keys[source])

    def sample(self, count, device):
        """Draw at most count distinct model rows."""
        if not self.size or count <= 0:
            return ()
        rows = torch.randperm(self.size, generator=self.generator)[:count].to(self.device)
        return tuple(value.index_select(0, rows).to(device) for value in self.values)

    def evenly_spaced(self, count, device):
        """Read a bounded snapshot without advancing the replay generator."""
        count = min(count, self.size)
        if count <= 0:
            return ()
        rows = torch.arange(count, device=self.device) * self.size // count
        return tuple(value.index_select(0, rows).to(device) for value in self.values)

    def state_dict(self):
        return dict(capacity=self.capacity, keys=self.keys[:self.size].clone(),
                    values=tuple(value[:self.size].cpu().clone() for value in self.values),
                    rng=self.generator.get_state())

    @classmethod
    def from_state(cls, state, row_shapes, *, device="cpu"):
        capacity, keys, values = state["capacity"], state["keys"], state["values"]
        if (not isinstance(capacity, int) or capacity < 1 or keys.ndim != 1 or len(keys) > capacity
                or keys.dtype != torch.float64 or not ((keys >= 0) & (keys < 1)).all()):
            raise ValueError("invalid replay reservoir")
        if values or len(keys):
            if tuple(value.shape for value in values) != tuple((len(keys), *shape) for shape in row_shapes):
                raise ValueError("invalid replay sample shapes")
        buffer = cls(capacity, 0, device=device)
        buffer.size = len(keys)
        buffer.keys[:buffer.size].copy_(keys)
        buffer.values = tuple(value.new_empty((capacity, *value.shape[1:]), device=device) for value in values)
        for destination, value in zip(buffer.values, values):
            destination[:buffer.size].copy_(value)
        buffer.generator.set_state(state["rng"])
        return buffer
