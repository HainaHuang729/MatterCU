"""File interfaces for external correlated solvers. No solver bindings are loaded here.

CT-HYB schema mattercu.cthyb.v1 has a metadata object (role, solver, basis,
beta_ev_inv, provenance) and named arrays. JSON stores complex arrays as
{real, imag}. HDF5 uses native datasets and a JSON metadata attribute. A worker
receives the input and output filenames as its last two command-line arguments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from mattercu.contracts.correlated import (
    DMFTConfig,
    FrequencyGrid,
    GWBSEBoundarySpec,
    GreensFunctionContract,
    OrbitalBasisConvention,
)
from mattercu.contracts.records import ProvenanceRecord
from .ed_impurity import AndersonImpurityModel


def _hdf5(path):
    if path.suffix.lower() in {".h5", ".hdf5"}:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "HDF5 bundles require h5py. Use a .json bundle or install mattercu[hdf5]"
            ) from exc
        return h5py
    if path.suffix.lower() != ".json":
        raise ValueError("Choose a .json, .h5 or .hdf5 bundle")
    return None


def _write_bundle(path, metadata, arrays):
    path = Path(path)
    h5py = _hdf5(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        if h5py is None:
            data = {
                key: (
                    {"real": a.real.tolist(), "imag": a.imag.tolist()} if np.iscomplexobj(a) else a.tolist()
                )
                for key, a in arrays.items()
            }
            staged.write_text(
                json.dumps({"metadata": metadata, "arrays": data}, allow_nan=False), encoding="utf-8"
            )
        else:
            with h5py.File(staged, "w") as f:
                f.attrs["metadata"] = json.dumps(metadata, allow_nan=False)
                for key, value in arrays.items():
                    f.create_dataset(key, data=value)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def _read_bundle(path, role):
    path = Path(path)
    h5py = _hdf5(path)
    if h5py is None:
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data["metadata"]
        arrays = {}
        for key, value in data["arrays"].items():
            if isinstance(value, dict):
                re, im = np.asarray(value["real"]), np.asarray(value["imag"])
                if re.shape != im.shape:
                    raise ValueError(f"Mismatched real and imaginary shapes in {key}")
                arrays[key] = re + 1j * im
            else:
                arrays[key] = np.asarray(value)
    else:
        with h5py.File(path, "r") as f:
            meta = json.loads(f.attrs["metadata"])
            arrays = {key: f[key][...] for key in f}
    if (meta.get("schema"), meta.get("solver"), meta.get("role")) != (
        "mattercu.cthyb.v1",
        "triqs_cthyb",
        role,
    ):
        raise ValueError(f"Expected a version-1 TRIQS CT-HYB {role} bundle")
    return meta, arrays


def _provenance(record):
    if (
        not isinstance(record, ProvenanceRecord)
        or not isinstance(record.parameter_source, str)
        or not record.parameter_source.strip()
    ):
        raise ValueError("Supply provenance with a documented parameter source")
    return record


def _metadata(role, basis, beta, provenance):
    return dict(
        schema="mattercu.cthyb.v1",
        solver="triqs_cthyb",
        role=role,
        basis=asdict(basis),
        beta_ev_inv=float(beta),
        provenance=_provenance(provenance).to_dict(),
    )


def _grid_basis(meta, arrays):
    grid = FrequencyGrid("matsubara_fermionic", arrays["omega_n_ev"], meta["beta_ev_inv"])
    basis = OrbitalBasisConvention(**meta["basis"])
    if basis.spin_convention != "spin_degenerate":
        raise ValueError("The CT-HYB bundle uses spin-degenerate spatial orbitals")
    return grid, basis


@dataclass(frozen=True)
class CTHYBOutputBundle:
    greens_function: GreensFunctionContract
    provenance: ProvenanceRecord


class TRIQSCTHYBAdapter:
    """Out-of-process, spin-degenerate CT-HYB worker protocol."""

    license_spdx = "GPL-3.0-or-later"

    @staticmethod
    def is_available():
        return all(importlib.util.find_spec(name) is not None for name in ("triqs", "triqs_cthyb"))

    @staticmethod
    def export_input_bundle(path, aim_or_gf, dmft_config: DMFTConfig, *, mc_settings=None):
        config = dmft_config
        if isinstance(aim_or_gf, AndersonImpurityModel):
            model = aim_or_gf
            grid = FrequencyGrid.matsubara_fermionic(config.beta_ev_inv, config.n_matsubara)
            if (model.u_ev, model.j_ev) != (config.u_ev, config.j_ev):
                raise ValueError("AIM and DMFTConfig disagree on U or J")
            g0 = np.linalg.inv(model.weiss_inverse(grid))
            delta = model.hybridization(grid)
            basis = model.basis
        elif isinstance(aim_or_gf, GreensFunctionContract):
            gf = aim_or_gf
            grid, basis, g0, delta = gf.grid, gf.basis, gf.bath_G0, gf.hybridization_Delta
            if grid.kind != "matsubara_fermionic" or not np.isclose(
                grid.beta_ev_inv, config.beta_ev_inv, rtol=1e-12, atol=0
            ):
                raise ValueError("CT-HYB requires fermionic Matsubara data at the configured temperature")
            if g0 is None or delta is None:
                raise ValueError("The input contract must contain both bath_G0 and hybridization_Delta")
        else:
            raise TypeError("Supply an AndersonImpurityModel or a Matsubara GreensFunctionContract")
        if basis.spin_convention != "spin_degenerate":
            raise ValueError("CT-HYB bundle requires spin-degenerate spatial orbitals")
        mc = dict(n_cycles=10000, n_warmup_cycles=1000, length_cycle=50, random_seed=0)
        if mc_settings:
            if mc_settings.keys() - mc.keys():
                raise ValueError(f"Unknown Monte Carlo settings: {mc_settings.keys() - mc.keys()}")
            mc.update(mc_settings)
        for key, val in mc.items():
            minimum = 1 if key in ("n_cycles", "length_cycle") else 0
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or val < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
            mc[key] = int(val)
        meta = _metadata("input", basis, grid.beta_ev_inv, config.provenance)
        u, j = config.u_ev, config.j_ev
        meta.update(
            mc_settings=mc,
            interaction=dict(
                kind="site_local_rotationally_invariant_kanamori",
                u_ev=u,
                j_ev=j,
                u_prime_ev=u - 2 * j,
                same_spin_interorbital_ev=u - 3 * j,
                # Coefficients multiply S_a^+ S_b^- + h.c. and P_a^dag P_b + h.c.,
                # respectively, with P_a = c_{a,down} c_{a,up} on the same site.
                spin_flip_ev=-j,
                pair_hopping_ev=j,
                operator_convention="S+ = c_up† c_down, P = c_down c_up; include Hermitian conjugates",
                site_indices=list(basis.site_indices or (0,) * len(basis.orbital_labels)),
            ),
        )
        return _write_bundle(
            path, meta, dict(omega_n_ev=grid.values_ev, bath_G0=g0, hybridization_Delta=delta)
        )

    @staticmethod
    def read_input_bundle(path):
        """Decode a worker input as (metadata, arrays), preserving complex matrix elements."""
        meta, arrays = _read_bundle(path, "input")
        grid, basis = _grid_basis(meta, arrays)
        _provenance(ProvenanceRecord.from_dict(meta["provenance"]))
        shape = (len(grid.values_ev), len(basis.orbital_labels), len(basis.orbital_labels))
        for key in ("bath_G0", "hybridization_Delta"):
            if arrays[key].shape != shape or not np.all(np.isfinite(arrays[key])):
                raise ValueError(f"Invalid {key} in the CT-HYB input")
        return meta, arrays

    @staticmethod
    def write_output_bundle(path, gf: GreensFunctionContract, provenance):
        """Serialize a worker's measured result using the portable output schema."""
        if gf.grid.kind != "matsubara_fermionic" or gf.self_energy_Sigma is None:
            raise ValueError("A CT-HYB result must provide fermionic G and Sigma")
        meta = _metadata("output", gf.basis, gf.grid.beta_ev_inv, provenance)
        arrays = dict(
            omega_n_ev=gf.grid.values_ev, local_G=gf.local_G, self_energy_Sigma=gf.self_energy_Sigma
        )
        for key in ("bath_G0", "hybridization_Delta", "sigma_inf_ev"):
            if (value := getattr(gf, key)) is not None:
                arrays[key] = value
        return _write_bundle(path, meta, arrays)

    @staticmethod
    def import_output_bundle(path):
        meta, arrays = _read_bundle(path, "output")
        grid, basis = _grid_basis(meta, arrays)
        if "self_energy_Sigma" not in arrays or "local_G" not in arrays:
            raise ValueError("CT-HYB output requires measured local_G and self_energy_Sigma")
        gf = GreensFunctionContract(
            grid,
            basis,
            arrays["local_G"],
            arrays.get("bath_G0"),
            arrays.get("hybridization_Delta"),
            arrays["self_energy_Sigma"],
            arrays.get("sigma_inf_ev"),
        )
        return CTHYBOutputBundle(gf, _provenance(ProvenanceRecord.from_dict(meta["provenance"])))

    def solve(self, aim_or_gf, dmft_config, *, worker=None, mc_settings=None, bundle_format="json"):
        if not self.is_available():
            raise RuntimeError(
                "TRIQS CT-HYB unavailable: install triqs and triqs_cthyb in the worker environment, "
                "or use export_input_bundle and import_output_bundle across environments"
            )
        if not worker or isinstance(worker, (str, bytes)):
            raise ValueError("Supply the worker command as an argument sequence, e.g. [python, script]")
        if bundle_format not in ("json", "h5", "hdf5"):
            raise ValueError("Use json, h5 or hdf5 for the worker bundle format")
        with TemporaryDirectory() as tmp:
            src = self.export_input_bundle(
                Path(tmp) / f"input.{bundle_format}", aim_or_gf, dmft_config, mc_settings=mc_settings
            )
            meta, arrays = self.read_input_bundle(src)
            grid, basis = _grid_basis(meta, arrays)
            out = Path(tmp) / f"output.{bundle_format}"
            subprocess.run([*worker, str(src), str(out)], check=True)
            result = self.import_output_bundle(out)
            gf = result.greens_function
            if (
                gf.basis != basis
                or gf.grid.beta_ev_inv != grid.beta_ev_inv
                or not np.array_equal(gf.grid.values_ev, grid.values_ev)
            ):
                raise ValueError("Worker output basis or Matsubara grid disagrees with its input")
            return result


_GW_STATUS = {
    "G0W0": "gw_quasiparticles",
    "GW": "gw_quasiparticles",
    "bare_bubble": "bare_bubble",
    "BSE": "bse_response",
}


@dataclass(frozen=True)
class GWBSEExternalSpec:
    method: str
    boundary: GWBSEBoundarySpec
    disclaimer: str = field(
        default="Single-particle GW energies and BSE spectra do not predict superconducting Tc.", init=False
    )

    def __post_init__(self):
        _provenance(self.boundary.provenance)
        if _GW_STATUS.get(self.method) != self.boundary.epistemic_status:
            raise ValueError("GW/BSE method disagrees with the requested response")
        if self.boundary.kernel_source and self.method != "BSE":
            raise ValueError("An electron-hole kernel belongs to a BSE response")
        if self.method == "BSE" and not all(
            isinstance(s, str) and s.strip()
            for s in (self.boundary.kernel_source, self.boundary.screening_source)
        ):
            raise ValueError("A BSE response requires a documented electron-hole kernel and screening source")

    @property
    def epistemic_status(self):
        return self.boundary.epistemic_status


def build_gw_bse_spec(method="G0W0", *, provenance, kernel_source=None, screening_source=None):
    """Bind a GW shift, independent-particle bubble or BSE response to its physical inputs."""
    if method not in _GW_STATUS:
        raise ValueError(f"Unknown external GW/BSE method {method!r}")
    return GWBSEExternalSpec(
        method, GWBSEBoundarySpec(provenance, _GW_STATUS[method], kernel_source, screening_source)
    )


@dataclass(frozen=True)
class GWQuasiparticles:
    spec: GWBSEExternalSpec
    k_points_rlu: np.ndarray
    reference_energies_ev: np.ndarray
    quasiparticle_energies_ev: np.ndarray

    @property
    def shifts_ev(self):
        return self.quasiparticle_energies_ev - self.reference_energies_ev


def import_gw_quasiparticles(path, spec: GWBSEExternalSpec):
    """Read JSON k_points_rlu and (Nk,Nband) reference and quasiparticle energies or shifts in eV."""
    if spec.epistemic_status != "gw_quasiparticles":
        raise ValueError("Quasiparticle shifts require a GW quasiparticle specification")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        ProvenanceRecord.from_dict(data["provenance"]) != spec.boundary.provenance
        or data.get("method", spec.method) != spec.method
    ):
        raise ValueError("GW file provenance or method disagrees with its specification")
    k = np.asarray(data["k_points_rlu"], dtype=float)
    ref = np.asarray(data["reference_energies_ev"], dtype=float)
    if (
        k.ndim != 2
        or k.shape[1] != 3
        or ref.ndim != 2
        or ref.shape[0] != len(k)
        or not ref.size
        or not np.all(np.isfinite(k))
        or not np.all(np.isfinite(ref))
    ):
        raise ValueError("Supply finite k points and (Nk, Nband) reference energies")
    qp = None
    if "shifts_ev" in data:
        shifts = np.asarray(data["shifts_ev"], dtype=float)
        if shifts.shape != ref.shape:
            raise ValueError("GW shifts must use the reference band shape")
        qp = ref + shifts
    if "quasiparticle_energies_ev" in data:
        energies = np.asarray(data["quasiparticle_energies_ev"], dtype=float)
        if energies.shape != ref.shape or (
            qp is not None and not np.allclose(qp, energies, atol=1e-10, rtol=0)
        ):
            raise ValueError("Inconsistent GW quasiparticle energies")
        qp = energies
    if qp is None or not np.all(np.isfinite(qp)):
        raise ValueError("Supply finite quasiparticle energies or shifts")
    return GWQuasiparticles(spec, k, ref, qp)
