"""Optional XLA segmented comparator, using mutable NumPy/CuPy workspace buffers."""

from contextlib import contextmanager
from functools import partial
from time import perf_counter

import numpy as np

from .base import CapabilityError, ResidentOperator, gather_edges
from .cupy import CuPyOperator
from .plan import device_index


class JAXOperator(ResidentOperator):
    def __init__(self, execution):
        super().__init__(execution)
        import jax
        import jax.numpy as jnp
        self.jax, self.jnp = jax, jnp
        self.gpu = execution.device.startswith("cuda")
        self.x64_scope = getattr(jax, "enable_x64", None)
        if self.x64_scope is None:
            from jax.experimental import enable_x64
            self.x64_scope = enable_x64
        platform = "gpu" if self.gpu else "cpu"
        try:
            devices = jax.devices(platform)
        except RuntimeError as exc:
            raise CapabilityError(f"JAX platform {platform} unavailable") from exc
        index = device_index(execution.device) if self.gpu else 0
        if index >= len(devices):
            raise CapabilityError(f"JAX device {execution.device} unavailable")
        self.jax_device = devices[index]
        if self.gpu:
            import cupy as cp
            self.xp, self.device = cp, cp.cuda.Device(index)

        @partial(jax.jit, static_argnames=("rows", "dipole", "adjoint"))
        def action(x, row, col, weights, axis, diagonal, pol, *, rows, dipole, adjoint):
            w = weights.astype(x.dtype)[:, None]
            if dipole:
                p = pol.conj() if adjoint else pol
                w = w * p[:, axis].T.astype(x.dtype)
                y = jnp.zeros((rows, x.shape[1]), x.dtype)
            else:
                y = diagonal.astype(x.dtype)[:, None] * x
            return y.at[row].add(w * x[col])
        self._action_xla = action
        self._compiled = set()

    @contextmanager
    def scope(self):
        with self.x64_scope(True), (self.device if self.gpu else super().scope()):
            yield

    def array(self, host, dtype=None):
        if self.gpu:
            return CuPyOperator.array(self, host, dtype)
        return super().array(host, dtype)

    def host(self, x):
        return CuPyOperator.host(self, x) if self.gpu else np.asarray(x)

    events = CuPyOperator.events
    elapsed = CuPyOperator.elapsed

    def sample_memory(self):
        if self.gpu:
            CuPyOperator.sample_memory(self)

    def synchronize(self):
        if self.gpu:
            CuPyOperator.synchronize(self)

    def _jax_array(self, x):
        if self.gpu:
            return self.jnp.from_dlpack(self.xp.ascontiguousarray(x))
        return self.jax.device_put(np.asarray(x), self.jax_device)

    def prepare_indices(self, name, rules, src, dst):
        key = ("gather", name)
        if key not in self.topology.edges:
            self.topology.edges[key] = gather_edges(rules, src, dst)
        row, col, term, sign = self.topology.edges[key]
        indices = dict(row=row, col=col, axis=rules.axes[term], term=term, sign=sign, unit=np.ones((1,3), complex))
        table = {k: self.array(a) for k, a in indices.items()}
        for k in ("axis", "row", "col", "unit"):
            table["jax_" + k] = self._jax_array(table[k])
        return table

    def refresh_values(self, name, table, rules):
        table["weight"] = table["values"][table["term"]]*table["sign"]
        for k in ("weight", "diagonal"):
            if k in table:
                table["jax_" + k] = self._jax_array(table[k])

    def apply(self, name, x, out, pol):
        t = self.tables[name]
        sig = (name, x.shape, x.dtype, None if pol is None else pol.shape)
        start = perf_counter()
        y = self._action_xla(self._jax_array(x), t["jax_row"], t["jax_col"], t["jax_weight"],
                             t["jax_axis"], t.get("jax_diagonal", t["jax_weight"]),
                             t["jax_unit"] if pol is None else self._jax_array(pol),
                             rows=out.shape[0], dipole=pol is not None, adjoint=name == "emission")
        out[...] = self.xp.from_dlpack(y) if self.gpu else np.asarray(y)
        if sig not in self._compiled:
            y.block_until_ready()
            self._compiled.add(sig)
            self.profile.jit_s = (self.profile.jit_s or 0.) + perf_counter()-start
