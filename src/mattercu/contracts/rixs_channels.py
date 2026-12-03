"""Scan coordinates and coherent, integrated spectral measures shared across layers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .geometry import RIXSGeometry


class MissingMicroscopicParameterError(ValueError):
    """A named microscopic channel is missing a required independent input."""


def bin_edges_from_centers(centers):
    """Voronoi bins with the two end bins extended by half their neighbour spacing."""
    x = np.asarray(centers, float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError("Expected at least two finite, strictly increasing energy centers")
    return np.r_[x[0] - (x[1]-x[0])/2, (x[:-1]+x[1:])/2, x[-1] + (x[-1]-x[-2])/2]


def loss_profiles(axis, poles, fwhm, *, bin_integrals=False):
    """Final-state Lorentzian densities or exact bin masses, including infinite tail bins."""
    eta = float(fwhm) / 2
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("Intrinsic final FWHM must be finite and nonnegative")
    offsets = np.asarray(axis, float)[:, None] - np.asarray(poles, float)
    if bin_integrals:
        if len(axis) < 2 or not np.all(np.diff(axis) > 0):
            raise ValueError("Loss edges must be strictly increasing")
        if eta == 0:
            return ((offsets[:-1] <= 0) & (offsets[1:] > 0)).astype(float)
        return np.diff(np.arctan(offsets / eta), axis=0) / np.pi
    eta = max(eta, 1e-4)  # legacy sampled-density numerical width
    return (eta / np.pi) / (offsets**2 + eta**2)


@dataclass(frozen=True)
class ScanCondition:
    """q is in the supplied cell's RLU. Orientation maps crystal to lab axes."""

    ein_ev: float
    q_rlu: np.ndarray
    geometry: RIXSGeometry | None = None
    orientation: np.ndarray = field(default_factory=lambda: np.eye(3))
    pol_in: str | np.ndarray = "pi"
    pol_out: str | np.ndarray = "sigma"
    temperature_k: float = 0.0

    def __post_init__(self):
        q = np.asarray(self.q_rlu, float)
        rot = np.asarray(self.orientation, float)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("q_rlu must be a finite RLU triple")
        if (rot.shape != (3, 3) or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-9)
                or np.linalg.det(rot) < 0):
            raise ValueError("orientation must be a proper crystal-to-lab rotation")
        if not np.isfinite([self.ein_ev, self.temperature_k]).all() or self.temperature_k < 0:
            raise ValueError("invalid photon energy or temperature")
        object.__setattr__(self, "orientation", rot)
        object.__setattr__(self, "q_rlu", q)

    def polarizations(self):
        """Return the two analysed Jones vectors in crystal Cartesian coordinates."""
        vectors = []
        for pol, direction in ((self.pol_in, "in"), (self.pol_out, "out")):
            if isinstance(pol, str):
                if self.geometry is None:
                    raise MissingMicroscopicParameterError("Named polarizations require scattering geometry")
                pol = getattr(self.geometry, f"polarization_{direction}")(pol)
            vec = np.asarray(pol, complex)
            if vec.shape != (3,) or not np.isfinite(vec).all():
                raise ValueError("Each analysed polarization must be a Cartesian Jones vector")
            vectors.append(self.orientation.T @ vec)
        return tuple(vectors)

    def to_dict(self):
        def polarization(value):
            if isinstance(value, str):
                return value
            v = np.asarray(value, complex)
            return {"real": v.real.tolist(), "imag": v.imag.tolist()}
        return dict(ein_ev=float(self.ein_ev), q_rlu=self.q_rlu.tolist(),
                    geometry=asdict(self.geometry) if self.geometry else None,
                    orientation=self.orientation.tolist(), temperature_k=float(self.temperature_k),
                    pol_in=polarization(self.pol_in), pol_out=polarization(self.pol_out))

    @classmethod
    def from_dict(cls, data):
        fields = dict(data)
        for key in ("pol_in", "pol_out"):
            v = fields.get(key)
            if isinstance(v, dict):
                fields[key] = np.asarray(v["real"]) + 1j*np.asarray(v["imag"])
        if isinstance(fields.get("geometry"), dict):
            fields["geometry"] = RIXSGeometry(**fields["geometry"])
        return cls(**fields)


@dataclass(frozen=True)
class SpectralBlock:
    """Per-line or per-bin integrated S_ab = sum p_i conj(A_a) A_b.

    All energies are in eV. An empty stick spectrum is a valid dark channel.
    Operators in one block share a final sector, analyser and normalization.
    """

    operator_ids: tuple[str, ...]
    sector_id: str
    poles_ev: np.ndarray | None
    bin_edges_ev: np.ndarray | None
    gram: np.ndarray
    normalization_id: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        ids = tuple(self.operator_ids)
        if not self.sector_id or not self.normalization_id:
            raise ValueError("Spectral sectors and normalizations need explicit identities")
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("operator_ids must be nonempty and unique")
        if (self.poles_ev is None) == (self.bin_edges_ev is None):
            raise ValueError("Specify exactly one of poles_ev and bin_edges_ev")
        binned = self.bin_edges_ev is not None
        axis = np.asarray(self.bin_edges_ev if binned else self.poles_ev, float)
        if axis.ndim != 1 or not np.isfinite(axis).all():
            raise ValueError("Invalid spectral energy axis")
        if binned and (len(axis) < 2 or np.any(np.diff(axis) <= 0)):
            raise ValueError("Bin edges must increase strictly")
        g = np.asarray(self.gram, complex)
        if g.shape != (len(axis) - int(binned), len(ids), len(ids)) or not np.isfinite(g).all():
            raise ValueError("Invalid spectral Gram shape or nonfinite weight")
        adj = g.swapaxes(1, 2).conj()
        scale = np.maximum(np.max(abs(g), axis=(1, 2)), 1e-30)
        if np.any(np.max(abs(g - adj), axis=(1, 2)) > 1e-10 * scale):
            raise ValueError("Spectral Gram must be Hermitian")
        g = (g + adj) * 0.5
        if np.any(np.linalg.eigvalsh(g)[:, 0] < -1e-10 * scale):
            raise ValueError("Spectral Gram must be positive semidefinite")
        object.__setattr__(self, "operator_ids", ids)
        object.__setattr__(self, "bin_edges_ev" if binned else "poles_ev", axis)
        object.__setattr__(self, "gram", g)

    def contract(self, coefficients):
        c = np.asarray(coefficients, complex)
        if c.shape != (len(self.operator_ids),):
            raise ValueError("Expected one coefficient per operator")
        return np.einsum("a,wab,b->w", c.conj(), self.gram, c).real

    def moment(self, order: int):
        """Matrix-valued moment. Binned measures use their bin centers."""
        energy = self.poles_ev
        if energy is None:
            energy = (self.bin_edges_ev[1:] + self.bin_edges_ev[:-1]) / 2
        return np.einsum("w,wab->ab", energy**order, self.gram)

    @classmethod
    def from_sticks(cls, operator_ids, sector_id, energies, weights, normalization_id, metadata):
        """Combine numerically degenerate transitions incoherently after forming each Gram."""
        energies = np.asarray(energies, float).ravel()
        n = len(operator_ids)
        weights = np.asarray(weights, complex).reshape(len(energies), n, n)
        if energies.size:
            order = np.argsort(energies)
            energies = energies[order]
            tol = 128 * np.finfo(float).eps * max(1., np.max(abs(energies)))
            starts = np.r_[0, np.flatnonzero(np.diff(energies) > tol) + 1]
            energies = energies[starts]
            weights = np.add.reduceat(weights[order], starts, axis=0)
        return cls(tuple(operator_ids), sector_id, energies, None, weights, normalization_id, metadata)


@dataclass(frozen=True)
class PhononCouplingData:
    """Signed mode energies [q, branch] and creation couplings [absorber, q, branch] in eV."""

    q_rlu: np.ndarray
    energies_ev: np.ndarray
    g_ev: np.ndarray
    mode_basis_id: str
    provenance: dict[str, Any]

    def __post_init__(self):
        if self.g_ev is None:
            raise MissingMicroscopicParameterError("Vibronic RIXS needs explicit core-excitation g_ev")
        q = np.atleast_2d(np.asarray(self.q_rlu, float))
        en = np.asarray(self.energies_ev, float)
        if en.ndim <= 1:
            if len(q) == 1:
                en = en.reshape(1, -1)
            elif en.shape == (len(q),):
                en = en[:, None]
            else:
                raise ValueError("Expected one energy row per q point")
        g = np.asarray(self.g_ev, complex)
        if g.shape == en.shape or (g.ndim <= 1 and g.size == en.size):
            g = g.reshape(1, *en.shape)
        elif g.ndim == 2 and g.shape[1] == en.size:
            g = g.reshape(g.shape[0], *en.shape)
        elif g.ndim == 1 and en.size == 1:
            g = g[:, None, None]
        if (q.shape != (len(q), 3) or en.ndim != 2 or en.shape[0] != len(q)
                or g.ndim != 3 or g.shape[1:] != en.shape or not g.size):
            raise ValueError("Expected q triples, energies[q, branch], and g[absorber, q, branch]")
        if not all(np.isfinite(v).all() for v in (q, en, g)):
            raise ValueError("Phonon modes and couplings must be finite")
        object.__setattr__(self, "q_rlu", q)
        object.__setattr__(self, "energies_ev", en)
        object.__setattr__(self, "g_ev", g)


@dataclass(frozen=True)
class ChannelSource:
    status: str
    model: str
    solver: str
    input_hashes: dict[str, str]
    projector_id: str
    intensity_scope: str
    reason: str = ""

