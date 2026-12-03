"""Resident PyTorch comparator with signed gathers and segmented output accumulation."""

from contextlib import nullcontext

import numpy as np

from .base import CapabilityError, ResidentOperator, gather_edges
from .plan import device_index


class TorchOperator(ResidentOperator):
    def __init__(self, execution):
        super().__init__(execution)
        import torch
        self.xp = torch
        self.gpu = execution.device.startswith("cuda")
        self.device = torch.device("cuda", device_index(execution.device)) if self.gpu else torch.device("cpu")
        if self.gpu and (not torch.cuda.is_available() or self.device.index >= torch.cuda.device_count()):
            raise CapabilityError(f"PyTorch device {self.device} unavailable")

    def scope(self):
        return self.xp.cuda.device(self.device) if self.gpu else nullcontext()

    def empty(self, shape, dtype):
        return self.xp.empty(shape, dtype=getattr(self.xp, dtype), device=self.device)

    def cast(self, x, dtype):
        return x.to(dtype=getattr(self.xp, dtype))

    def array(self, host, dtype=None):
        if isinstance(host, self.xp.Tensor):
            if host.device != self.device:
                raise ValueError("Tensor is on another device")
            return self.cast(host, dtype) if dtype else host
        host = np.asarray(host, dtype=dtype)
        if host.dtype == np.uint64:
            host = host.view(np.int64)
        if not host.flags.writeable or any(s < 0 for s in host.strides):
            host = host.copy()
        cpu = self.xp.from_numpy(host)
        if not self.gpu:
            return cpu
        with self.scope(), self.timed("h2d_s"):
            value = cpu.to(self.device)
        self.profile.h2d_bytes += host.nbytes
        return value

    def host(self, x):
        x = x.detach().resolve_conj()
        if self.gpu:
            with self.scope(), self.timed("d2h_s"):
                x = x.cpu()
            self.profile.d2h_bytes += x.numel()*x.element_size()
            if len(self._events) >= 256:
                self.synchronize_profile()
        return x.numpy()

    def events(self):
        return self.xp.cuda.Event(enable_timing=True), self.xp.cuda.Event(enable_timing=True)

    def elapsed(self, start, end):
        return start.elapsed_time(end)*.001

    def synchronize(self):
        if self.gpu:
            self.xp.cuda.current_stream(self.device).synchronize()

    def sample_memory(self):
        if self.gpu:
            cuda, d = self.xp.cuda, self.device
            self.profile.device_used_bytes = {str(d): cuda.memory_allocated(d)}
            self.profile.device_reserved_bytes = {str(d): cuda.memory_reserved(d)}
            self.profile.peak_vram_bytes = {str(d): cuda.max_memory_reserved(d)}

    def prepare_indices(self, name, rules, src, dst):
        key = ("gather", name)
        if key not in self.topology.edges:
            self.topology.edges[key] = gather_edges(rules, src, dst)
        row, col, term, sign = self.topology.edges[key]
        indices = dict(row=row, col=col, term=term, sign=sign, axis=rules.axes[term].astype(np.int64))
        return {k: self.array(v) for k, v in indices.items()}

    def refresh_values(self, name, table, rules):
        weights = table["sign"] * table["values"][table["term"]]
        if "weight" in table:
            table["weight"].copy_(weights)
        else:
            table["weight"] = weights

    def apply(self, name, x, out, pol):
        if x.device != self.device or out.device != self.device:
            raise ValueError("Torch actions require buffers on the prepared device")
        t = self.tables[name]
        weights = t["weight"].to(x.dtype)[:, None]
        if pol is not None:
            p = pol.conj() if name == "emission" else pol
            weights = weights * p[:, t["axis"]].T.to(x.dtype)
            out.zero_()
        else:
            out.copy_(t["diagonal"].to(x.dtype)[:, None] * x)
        out.index_add_(0, t["row"], weights * x[t["col"]])
