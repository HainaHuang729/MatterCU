"""Versioned schemas and provenance containers for the NickelSim RIXS forward pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from mattercu.contracts._hdf5 import require_h5py
import numpy as np
from scipy.integrate import trapezoid

from mattercu.constants import validate_data_category

SCHEMA_VERSION = "0.2.0"

ParameterSource = Literal["analytical_benchmark", "fitted_model", "ab_initio", "synthetic"]
VALID_PARAMETER_SOURCES: tuple[str, ...] = (
    "analytical_benchmark",
    "fitted_model",
    "ab_initio",
    "synthetic",
)


class UnsupportedOperatorChannelError(ValueError):
    """Raised when a requested RIXS operator channel lacks a matching collective correlator."""


def validate_parameter_source(source: str) -> str:
    if source not in VALID_PARAMETER_SOURCES:
        raise ValueError(
            f"Invalid parameter_source '{source}'. Must be one of {VALID_PARAMETER_SOURCES}."
        )
    return source


def _ensure_provenance_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    out = dict(meta)
    out.setdefault("schema_version", SCHEMA_VERSION)
    cat = out.get("data_category", "synthetic")
    validate_data_category(cat)
    out["data_category"] = cat
    psrc = out.get("parameter_source", "synthetic")
    validate_parameter_source(psrc)
    out["parameter_source"] = psrc
    out.setdefault("reference", "")
    out.setdefault("approximations", [])
    out.setdefault("missing_channels", [])
    return out


@dataclass
class LocalBasisSpec:
    """Versioned specification of a local orbital and spin basis on a magnetic site."""

    configuration: str                   # e.g. "3d9" or "3d8"
    d_orbitals: tuple[str, ...]          # ("dz2", "dxz", "dyz", "dx2-y2", "dxy")
    p_orbitals: tuple[str, ...]          # ("px", "py", "pz")
    effective_spin: float
    local_to_global: np.ndarray          # (3, 3) proper rotation matrix in SO(3)
    units: str = "eV"
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        R = np.asarray(self.local_to_global, dtype=np.float64)
        if R.shape != (3, 3):
            raise ValueError(f"local_to_global must be (3, 3), got {R.shape}")
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0.99:
            raise ValueError("local_to_global must be a proper orthogonal matrix in SO(3).")
        self.local_to_global = R


@dataclass
class ScatteringAmplitudeTensor:
    """Projected local Kramers-Heisenberg scattering amplitudes for each magnetic sublattice."""

    c_scalar: np.ndarray                    # (N_sub,) complex rank-0 elastic amplitude
    c_dipole: np.ndarray                    # (N_sub, 3) complex rank-1 dipole vector in global Cartesian frame
    projection_residual: np.ndarray         # (N_sub,) relative Frobenius error of rank-(0,1) truncation
    dd_weight_outside_manifold: np.ndarray  # (N_sub,) relative norm of inelastic dd transitions outside GS
    operator_channels: tuple[str, ...]      # e.g. ("scalar", "dipole")
    omega_in_ev: float
    eps_in: np.ndarray                      # (3,) complex unit polarization vector
    eps_out: np.ndarray                     # (3,) complex unit polarization vector
    metadata: dict[str, Any] = field(default_factory=dict)
    bond_ids: tuple[str, ...] = ()
    c_bond: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.c_scalar = np.asarray(self.c_scalar, dtype=np.complex128)
        self.c_dipole = np.asarray(self.c_dipole, dtype=np.complex128)
        self.projection_residual = np.asarray(self.projection_residual, dtype=np.float64)
        self.dd_weight_outside_manifold = np.asarray(self.dd_weight_outside_manifold, dtype=np.float64)
        self.eps_in = np.asarray(self.eps_in, dtype=np.complex128)
        self.eps_out = np.asarray(self.eps_out, dtype=np.complex128)
        n_sub = self.c_scalar.shape[0]
        if bool(self.bond_ids) != (self.c_bond is not None) or ("bond" in self.operator_channels and not self.bond_ids):
            raise ValueError("Bond operators require identities and amplitudes")
        if self.c_bond is not None:
            self.c_bond = np.asarray(self.c_bond, complex)
            if (self.c_bond.shape != (len(self.bond_ids),) or len(set(self.bond_ids)) != len(self.bond_ids)
                    or not np.isfinite(self.c_bond).all()):
                raise ValueError("Expected one amplitude per distinct bond operator")
        if self.c_dipole.shape != (n_sub, 3):
            raise ValueError(f"c_dipole must have shape ({n_sub}, 3), got {self.c_dipole.shape}")
        self.metadata = _ensure_provenance_metadata(self.metadata)


@dataclass
class CollectiveResponseTensor:
    """Sublattice- and spin-resolved dynamical correlation tensor S_{mn}^{ab}(q, k)."""

    q_rlu: np.ndarray                         # (Nq, 3)
    energies_mev: np.ndarray                  # (Nq, N_modes) if mode_resolved, or (Nw,) if grid_resolved
    s_sublattice: np.ndarray                  # (Nq, N_extra, N_sub, N_sub, 3, 3) complex Hermitian PSD
    representation: Literal["mode_resolved", "grid_resolved"]
    supported_channels: tuple[str, ...]       # e.g. ("dipole",)
    sublattice_frac_coords: np.ndarray        # (N_sub, 3)
    reciprocal_lattice: np.ndarray            # (3, 3) A^-1
    delta_e_mev: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    bond_ids: tuple[str, ...] = ()
    s_bond: np.ndarray | None = None        # [q, mode/bin, bond, bond]
    s_site_bond: np.ndarray | None = None   # [q, mode/bin, site, xyz, bond]

    def __post_init__(self) -> None:
        self.q_rlu = np.asarray(self.q_rlu, dtype=np.float64)
        self.energies_mev = np.asarray(self.energies_mev, dtype=np.float64)
        self.s_sublattice = np.asarray(self.s_sublattice, dtype=np.complex128)
        self.sublattice_frac_coords = np.asarray(self.sublattice_frac_coords, dtype=np.float64)
        self.reciprocal_lattice = np.asarray(self.reciprocal_lattice, dtype=np.float64)
        if self.s_sublattice.ndim != 6 or self.s_sublattice.shape[-2:] != (3, 3):
            raise ValueError(
                f"s_sublattice must have shape (Nq, N_extra, N_sub, N_sub, 3, 3), got {self.s_sublattice.shape}"
            )
        if self.representation not in ("mode_resolved", "grid_resolved"):
            raise ValueError(f"Invalid representation '{self.representation}'")
        if not self.bond_ids and ("bond" in self.supported_channels or self.s_bond is not None or self.s_site_bond is not None):
            raise ValueError("Bond correlations require bond operator identities")
        if self.bond_ids:
            nb = len(self.bond_ids)
            shape = self.s_sublattice.shape[:2]
            self.s_bond = np.asarray(self.s_bond, complex)
            if self.s_bond.shape != (*shape, nb, nb) or len(set(self.bond_ids)) != nb:
                raise ValueError("Invalid indexed bond Gram tensor")
            if self.s_site_bond is not None:
                self.s_site_bond = np.asarray(self.s_site_bond, complex)
                if self.s_site_bond.shape != (*shape, self.s_sublattice.shape[2], 3, nb):
                    raise ValueError("Invalid site–bond Gram tensor")
            # Check the joint Gram with site/cartesian grouped as one operator index.
            nspin = 3*self.s_sublattice.shape[2]
            for iq, bonds in enumerate(self.s_bond):
                gram = bonds
                if self.s_site_bond is not None:
                    sites = self.s_sublattice[iq].transpose(0, 1, 3, 2, 4).reshape(-1, nspin, nspin)
                    cross = self.s_site_bond[iq].reshape(-1, nspin, nb)
                    gram = np.concatenate((np.concatenate((sites, cross), axis=2),
                                           np.concatenate((cross.conj().swapaxes(1, 2), bonds), axis=2)), axis=1)
                scale = np.maximum(abs(gram).max(axis=(1, 2)), 1e-30)
                if (not np.isfinite(gram).all() or
                        np.any(abs(gram - gram.conj().swapaxes(1, 2)).max(axis=(1, 2)) > 1e-10*scale)
                        or np.any(np.linalg.eigvalsh(gram)[:, 0] < -1e-10*scale)):
                    raise ValueError("The site and bond Gram must be Hermitian and positive semidefinite")
        self.metadata = _ensure_provenance_metadata(self.metadata)


@dataclass
class RIXSSpectrum:
    """Momentum-, energy-, and polarization-resolved forward RIXS spectrum."""

    q_rlu: np.ndarray                    # (Nq, 3)
    q_cart: np.ndarray                   # (Nq, 3) A^-1
    omega_loss_mev: np.ndarray           # (Nw,) meV
    intensity: np.ndarray                # (Nq, Nw) >= 0
    omega_in_ev: float
    pol_in: str
    pol_out: str
    resolution_fwhm_mev: float
    geometry_info: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.q_rlu = np.asarray(self.q_rlu, dtype=np.float64)
        self.q_cart = np.asarray(self.q_cart, dtype=np.float64)
        self.omega_loss_mev = np.asarray(self.omega_loss_mev, dtype=np.float64)
        self.intensity = np.asarray(self.intensity, dtype=np.float64)
        if self.intensity.shape != (self.q_rlu.shape[0], self.omega_loss_mev.shape[0]):
            raise ValueError(
                f"intensity shape {self.intensity.shape} incompatible with "
                f"Nq={self.q_rlu.shape[0]}, Nw={self.omega_loss_mev.shape[0]}"
            )
        self.metadata = _ensure_provenance_metadata(self.metadata)

    def integrated_intensity(self) -> np.ndarray:
        """Integrate I(q, omega) over energy loss [meV * intensity_units] per q."""
        return trapezoid(self.intensity, self.omega_loss_mev, axis=1)

    def to_hdf5(self, path: str | Path) -> None:
        """Write versioned RIXSSpectrum and full provenance metadata to HDF5."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        h5py = require_h5py()
        with h5py.File(p, "w") as f:
            f.create_dataset("q_rlu", data=self.q_rlu)
            f.create_dataset("q_cart", data=self.q_cart)
            f.create_dataset("omega_loss_mev", data=self.omega_loss_mev)
            f.create_dataset("intensity", data=self.intensity)
            f.attrs["schema_version"] = self.metadata.get("schema_version", SCHEMA_VERSION)
            f.attrs["omega_in_ev"] = float(self.omega_in_ev)
            f.attrs["pol_in"] = str(self.pol_in)
            f.attrs["pol_out"] = str(self.pol_out)
            f.attrs["resolution_fwhm_mev"] = float(self.resolution_fwhm_mev)
            f.attrs["geometry_info_json"] = json.dumps(self.geometry_info)
            f.attrs["metadata_json"] = json.dumps(self.metadata)

    @classmethod
    def from_hdf5(cls, path: str | Path) -> RIXSSpectrum:
        """Load RIXSSpectrum from a versioned HDF5 file."""
        h5py = require_h5py()
        with h5py.File(path, "r") as f:
            return cls(
                q_rlu=np.array(f["q_rlu"], dtype=np.float64),
                q_cart=np.array(f["q_cart"], dtype=np.float64),
                omega_loss_mev=np.array(f["omega_loss_mev"], dtype=np.float64),
                intensity=np.array(f["intensity"], dtype=np.float64),
                omega_in_ev=float(f.attrs["omega_in_ev"]),
                pol_in=str(f.attrs["pol_in"]),
                pol_out=str(f.attrs["pol_out"]),
                resolution_fwhm_mev=float(f.attrs["resolution_fwhm_mev"]),
                geometry_info=json.loads(str(f.attrs["geometry_info_json"])),
                metadata=json.loads(str(f.attrs["metadata_json"])),
            )
