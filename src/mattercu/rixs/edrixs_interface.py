"""External EDRIXS interface for full multi-orbital / ligand-field Kramers-Heisenberg RIXS."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from mattercu.contracts._hdf5 import require_h5py
import numpy as np

from mattercu.constants import validate_data_category
from mattercu.quantum.atomic import (
    D_ORBITALS,
    AtomicRIXSModel,
    _spin_orbit_matrix,
    angular_momentum_d,
)
from mattercu.contracts.schemas import RIXSSpectrum, validate_parameter_source
from mattercu.rixs.spectrometer import RIXSGeometry

if TYPE_CHECKING:
    from mattercu.electronic.wannier90 import Wannier90Hamiltonian
    from mattercu.electronic.workflow import SlurmConfig

HAS_EDRIXS: bool = importlib.util.find_spec("edrixs") is not None

_REQUIRED_SLATER_KEYS: tuple[str, ...] = (
    "F0_dd",
    "F2_dd",
    "F4_dd",
    "F0_dp",
    "F2_dp",
    "G1_dp",
    "G3_dp",
)


@dataclass
class EDRIXSConfig:
    """Complete explicit configuration for an external EDRIXS 2p <-> 3d RIXS calculation.

    `crystal_field_ev` is a 5x5 **electron** Hermitian matrix ordered as
    `("dz2", "dxz", "dyz", "dx2-y2", "dxy")`. All Slater-Condon integrals and SOC
    constants must be supplied explicitly; NickelSim refuses silent defaults.
    """

    n_electrons: int
    F0_dd: float
    F2_dd: float
    F4_dd: float
    F0_dp: float
    F2_dp: float
    G1_dp: float
    G3_dp: float
    zeta_3d_ev: float
    zeta_2p_ev: float
    edge_energy_ev: float
    gamma_ev: float
    crystal_field_ev: np.ndarray
    ominc_ev: np.ndarray
    eloss_ev: np.ndarray
    n_sites: int = 1
    delta_ct_ev: float | None = None
    t_pd_ev: np.ndarray | float | None = None
    pol_in: str = "pi"
    pol_out: str = "all"
    resolution_fwhm_mev: float = 40.0
    data_category: str = "dft_computed"
    parameter_source: str = "ab_initio"
    reference: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        validate_parameter_source(self.parameter_source)
        cf = np.asarray(self.crystal_field_ev, dtype=np.complex128)
        if cf.shape == (5,):
            cf = np.diag(cf)
        elif cf.shape != (5, 5):
            raise ValueError(f"crystal_field_ev must have shape (5,) or (5, 5), got {cf.shape}")
        self.crystal_field_ev = 0.5 * (cf + cf.conj().T)
        self.ominc_ev = np.atleast_1d(np.asarray(self.ominc_ev, dtype=np.float64))
        self.eloss_ev = np.atleast_1d(np.asarray(self.eloss_ev, dtype=np.float64))
        if int(self.n_electrons) < 0 or int(self.n_electrons) > 10:
            raise ValueError(f"n_electrons for 3d shell must be in [0, 10], got {self.n_electrons}")
        if int(self.n_sites) < 1:
            raise ValueError(f"n_sites must be >= 1, got {self.n_sites}")


@dataclass
class EDRIXSResult:
    """Result returned by an executed EDRIXS RIXS calculation."""

    spectrum: RIXSSpectrum
    eigenvalues_initial_ev: np.ndarray
    workdir: Path | None = None
    backend: str = "edrixs"
    metadata: dict[str, Any] = field(default_factory=dict)


def build_edrixs_hopping_matrix(config: EDRIXSConfig) -> np.ndarray:
    """Construct Hermitian 10x10 (3d) or 20x20 (3d + ligand) spin-interleaved Hamiltonian."""
    h_cf = np.kron(config.crystal_field_ev, np.eye(2, dtype=np.complex128))
    l_d = angular_momentum_d()
    h_soc = float(config.zeta_3d_ev) * _spin_orbit_matrix(l_d)
    h_d = 0.5 * ((h_cf + h_soc) + (h_cf + h_soc).conj().T)

    if config.t_pd_ev is None:
        return h_d

    # Optional 3d + 5-orbital ligand L charge-transfer extension (20x20 spin-orbital basis)
    delta = float(config.delta_ct_ev) if config.delta_ct_ev is not None else 0.0
    t_arr = np.asarray(config.t_pd_ev, dtype=np.complex128)
    if t_arr.ndim == 0:
        t_5 = float(np.real(t_arr)) * np.eye(5, dtype=np.complex128)
    elif t_arr.shape == (5,):
        t_5 = np.diag(t_arr)
    elif t_arr.shape == (5, 5):
        t_5 = t_arr
    else:
        raise ValueError(f"t_pd_ev must be scalar, (5,), or (5, 5), got {t_arr.shape}")

    t_10 = np.kron(t_5, np.eye(2, dtype=np.complex128))
    h_l = (np.mean(np.real(np.diag(config.crystal_field_ev))) - delta) * np.eye(10, dtype=np.complex128)
    h_20 = np.zeros((20, 20), dtype=np.complex128)
    h_20[:10, :10] = h_d
    h_20[:10, 10:] = t_10
    h_20[10:, :10] = t_10.conj().T
    h_20[10:, 10:] = h_l
    return 0.5 * (h_20 + h_20.conj().T)


def _validate_slater_params(slater_params: dict[str, float] | None) -> dict[str, float]:
    from mattercu.electronic.downfolding import MissingMicroscopicParameterError

    if slater_params is None:
        raise MissingMicroscopicParameterError(
            f"Missing explicit Slater-Condon parameters {_REQUIRED_SLATER_KEYS}; "
            "NickelSim refuses silent defaults for multi-orbital RIXS Coulomb integrals."
        )
    missing = [k for k in _REQUIRED_SLATER_KEYS if k not in slater_params or slater_params[k] is None]
    if missing:
        raise MissingMicroscopicParameterError(
            f"Missing required Slater-Condon parameters: {missing}."
        )
    return {k: float(slater_params[k]) for k in _REQUIRED_SLATER_KEYS}


def edrixs_config_from_atomic_model(
    model: AtomicRIXSModel,
    ominc_ev: np.ndarray | Sequence[float],
    eloss_ev: np.ndarray | Sequence[float],
    slater_params: dict[str, float] | None = None,
    n_sites: int = 1,
    delta_ct_ev: float | None = None,
    t_pd_ev: np.ndarray | float | None = None,
    pol_in: str = "pi",
    pol_out: str = "all",
    resolution_fwhm_mev: float = 40.0,
) -> EDRIXSConfig:
    """Create an `EDRIXSConfig` from an `AtomicRIXSModel` and explicit Slater-Condon parameters."""
    slater = _validate_slater_params(slater_params)
    n_el = 9 if model.configuration == "3d9" else 8
    # Convert hole-picture CF to electron-picture CF
    cf_el = -model.crystal_field_ev
    return EDRIXSConfig(
        n_electrons=n_el,
        F0_dd=slater["F0_dd"],
        F2_dd=slater["F2_dd"],
        F4_dd=slater["F4_dd"],
        F0_dp=slater["F0_dp"],
        F2_dp=slater["F2_dp"],
        G1_dp=slater["G1_dp"],
        G3_dp=slater["G3_dp"],
        zeta_3d_ev=model.zeta_3d_ev,
        zeta_2p_ev=model.zeta_2p_ev,
        edge_energy_ev=model.edge_energy_ev,
        gamma_ev=model.gamma_ev,
        crystal_field_ev=cf_el,
        ominc_ev=np.asarray(ominc_ev, dtype=np.float64),
        eloss_ev=np.asarray(eloss_ev, dtype=np.float64),
        n_sites=n_sites,
        delta_ct_ev=delta_ct_ev,
        t_pd_ev=t_pd_ev,
        pol_in=pol_in,
        pol_out=pol_out,
        resolution_fwhm_mev=resolution_fwhm_mev,
        data_category=model.data_category,
        parameter_source=model.parameter_source,
        reference=model.reference or f"Converted from AtomicRIXSModel ({model.configuration})",
    )


def edrixs_config_from_wannier(
    hr: Wannier90Hamiltonian,
    n_electrons: int | None,
    slater_params: dict[str, float] | None,
    zeta_3d_ev: float | None,
    zeta_2p_ev: float | None,
    edge_energy_ev: float | None,
    gamma_ev: float | None,
    ominc_ev: np.ndarray | Sequence[float],
    eloss_ev: np.ndarray | Sequence[float],
    orbital_order: Sequence[str] = D_ORBITALS,
    pol_in: str = "pi",
    pol_out: str = "all",
    resolution_fwhm_mev: float = 40.0,
    reference: str = "Wannier90 + explicit atomic parameters for EDRIXS",
) -> EDRIXSConfig:
    """Create `EDRIXSConfig` directly from a Wannier90 `*_hr.dat` and explicit atomic parameters."""
    from mattercu.electronic.downfolding import MissingMicroscopicParameterError, ModelDownfolding

    missing = [
        name
        for name, val in [
            ("n_electrons", n_electrons),
            ("zeta_3d_ev", zeta_3d_ev),
            ("zeta_2p_ev", zeta_2p_ev),
            ("edge_energy_ev", edge_energy_ev),
            ("gamma_ev", gamma_ev),
        ]
        if val is None
    ]
    if missing:
        raise MissingMicroscopicParameterError(
            f"Missing required microscopic parameters for EDRIXS Wannier downfolding: {missing}."
        )
    slater = _validate_slater_params(slater_params)
    # hole_picture=False keeps direct electron on-site energy ordering
    cf_el = ModelDownfolding.extract_crystal_field_from_wannier(
        hr, orbital_order=orbital_order, hole_picture=False
    )
    return EDRIXSConfig(
        n_electrons=int(n_electrons),  # type: ignore[arg-type]
        F0_dd=slater["F0_dd"],
        F2_dd=slater["F2_dd"],
        F4_dd=slater["F4_dd"],
        F0_dp=slater["F0_dp"],
        F2_dp=slater["F2_dp"],
        G1_dp=slater["G1_dp"],
        G3_dp=slater["G3_dp"],
        zeta_3d_ev=float(zeta_3d_ev),      # type: ignore[arg-type]
        zeta_2p_ev=float(zeta_2p_ev),      # type: ignore[arg-type]
        edge_energy_ev=float(edge_energy_ev),  # type: ignore[arg-type]
        gamma_ev=float(gamma_ev),          # type: ignore[arg-type]
        crystal_field_ev=cf_el,
        ominc_ev=np.asarray(ominc_ev, dtype=np.float64),
        eloss_ev=np.asarray(eloss_ev, dtype=np.float64),
        pol_in=pol_in,
        pol_out=pol_out,
        resolution_fwhm_mev=resolution_fwhm_mev,
        data_category="dft_computed",
        parameter_source="ab_initio",
        reference=reference,
    )


def export_edrixs_inputs(
    config: EDRIXSConfig,
    workdir: str | Path,
    geometry: RIXSGeometry | None = None,
    slurm: SlurmConfig | None = None,
) -> dict[str, Path]:
    """Export `edrixs_config.json`, `hopping_i.dat`, `edrixs_driver.py`, and optional Slurm script."""
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)

    geom = geometry or RIXSGeometry(
        omega_in_ev=float(config.edge_energy_ev),
        two_theta_deg=90.0,
        theta_deg=45.0,
    )
    hopping = build_edrixs_hopping_matrix(config)

    hop_path = root / "hopping_i.dat"
    lines = [f"# {hopping.shape[0]}x{hopping.shape[1]} spin-interleaved real-harmonic hopping matrix [eV]"]
    for i in range(hopping.shape[0]):
        for j in range(hopping.shape[1]):
            val = hopping[i, j]
            if abs(val) > 1e-14:
                lines.append(f"{i + 1:4d} {j + 1:4d} {float(np.real(val)):18.10e} {float(np.imag(val)):18.10e}")
    hop_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg_dict = asdict(config)
    cfg_dict["crystal_field_ev"] = np.real(config.crystal_field_ev).tolist()
    cfg_dict["crystal_field_imag_ev"] = np.imag(config.crystal_field_ev).tolist()
    cfg_dict["ominc_ev"] = config.ominc_ev.tolist()
    cfg_dict["eloss_ev"] = config.eloss_ev.tolist()
    if config.t_pd_ev is not None:
        cfg_dict["t_pd_ev"] = np.real(np.asarray(config.t_pd_ev)).tolist()
    cfg_dict["geometry"] = {
        "omega_in_ev": float(geom.omega_in_ev),
        "two_theta_deg": float(geom.two_theta_deg),
        "theta_deg": float(geom.theta_deg),
        "phi_deg": float(geom.phi_deg),
    }

    cfg_path = root / "edrixs_config.json"
    cfg_path.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    driver_code = '''"""Auto-generated NickelSim EDRIXS driver script."""
import json
from pathlib import Path
import numpy as np
import edrixs

cfg = json.loads(Path("edrixs_config.json").read_text(encoding="utf-8"))
cf = np.array(cfg["crystal_field_ev"], dtype=np.complex128) + 1j * np.array(
    cfg["crystal_field_imag_ev"], dtype=np.complex128
)
ncf_i = edrixs.cb_op(np.kron(cf, np.eye(2)), edrixs.tmat_r2c("d", ispin=True))
F0_d, F2_d, F4_d = cfg["F0_dd"], cfg["F2_dd"], cfg["F4_dd"]
F0_dp, F2_dp, G1_dp, G3_dp = cfg["F0_dp"], cfg["F2_dp"], cfg["G1_dp"], cfg["G3_dp"]
slater_i = [F0_d, F2_d, F4_d]
slater_n = [F0_d, F2_d, F4_d, F0_dp, F2_dp, G1_dp, G3_dp]
thin = float(np.deg2rad(cfg["geometry"]["theta_deg"]))
thout = float(np.deg2rad(cfg["geometry"]["two_theta_deg"] - cfg["geometry"]["theta_deg"]))
phi = float(np.deg2rad(cfg["geometry"]["phi_deg"]))
ominc = np.array(cfg["ominc_ev"], dtype=float)
eloss = np.array(cfg["eloss_ev"], dtype=float)

pol_in_map = {
    "pi": ("linear", 0.0),
    "sigma": ("linear", 0.5 * np.pi),
    "cl": ("left", 0.0),
    "cr": ("right", 0.0),
}
p_in = pol_in_map.get(str(cfg.get("pol_in", "pi")).strip().lower(), ("linear", 0.0))
p_out_raw = str(cfg.get("pol_out", "all")).strip().lower()
if p_out_raw in ("all", "unpolarized"):
    pol_types = [
        (p_in[0], p_in[1], "linear", 0.0),
        (p_in[0], p_in[1], "linear", 0.5 * np.pi),
    ]
elif p_out_raw == "sigma":
    pol_types = [(p_in[0], p_in[1], "linear", 0.5 * np.pi)]
else:
    pol_types = [(p_in[0], p_in[1], "linear", 0.0)]

eval_i, eval_n_raw, trans_op = edrixs.ed_1v1c_py(
    ("d", "p32"),
    shell_level=(0.0, 0.0),
    v_soc=(cfg["zeta_3d_ev"], cfg["zeta_3d_ev"]),
    v_noccu=int(cfg["n_electrons"]),
    slater=(slater_i, slater_n),
    v_cfmat=ncf_i,
)
# Align intermediate-state L3 absorption threshold to requested edge_energy_ev
raw_edge_shift = float(eval_n_raw[0] - eval_i[0])
eval_n = eval_n_raw + (float(cfg["edge_energy_ev"]) - raw_edge_shift)
gs_list = np.where((eval_i - eval_i[0]) < 1e-4)[0].tolist() or [0]

rixs_map = edrixs.rixs_1v1c_py(
    eval_i,
    eval_n,
    trans_op,
    ominc,
    eloss,
    gamma_c=float(cfg["gamma_ev"]),
    gamma_f=max(0.5 * float(cfg["resolution_fwhm_mev"]) / 1000.0, 1e-4),
    thin=thin,
    thout=thout,
    phi=phi,
    pol_type=pol_types,
    gs_list=gs_list,
    temperature=10.0,
)
intensity = np.sum(np.asarray(rixs_map, dtype=float), axis=-1)
np.savez(
    "edrixs_output.npz",
    ominc_ev=ominc,
    eloss_ev=eloss,
    intensity=intensity,
    eigenvalues_initial_ev=np.asarray(eval_i - eval_i[0], dtype=float),
    raw_edge_shift_ev=np.array([raw_edge_shift], dtype=float),
    eigenvalues_intermediate_ev=np.asarray(eval_n - eval_i[0], dtype=float),
    absorption_dipoles=trans_op,
)
'''
    driver_path = root / "edrixs_driver.py"
    driver_path.write_text(driver_code, encoding="utf-8")

    created: dict[str, Path] = {
        "config": cfg_path,
        "hopping": hop_path,
        "driver": driver_path,
    }
    if slurm is not None:
        slurm_path = root / "submit_edrixs.sh"
        slurm_path.write_text(slurm.render_header() + "python edrixs_driver.py\n", encoding="utf-8")
        created["slurm"] = slurm_path
    return created


def parse_edrixs_output(
    path: str | Path,
    geometry: RIXSGeometry,
    config: EDRIXSConfig | None = None,
    q_rlu: np.ndarray | None = None,
) -> RIXSSpectrum:
    """Parse EDRIXS `.npz`, `.h5`, or text output into a versioned `RIXSSpectrum`."""
    p = Path(path)
    meta = {
        "data_category": config.data_category if config is not None else "dft_computed",
        "parameter_source": config.parameter_source if config is not None else "ab_initio",
        "reference": (
            config.reference if (config is not None and config.reference) else f"EDRIXS output ({p.name})"
        ),
        "approximations": ["full_kramers_heisenberg_edrixs"],
        "missing_channels": [],
    }

    if p.suffix in (".h5", ".hdf5"):
        h5py = require_h5py()
        with h5py.File(p, "r") as f:
            if "omega_loss_mev" in f and "intensity" in f and "omega_in_ev" in f.attrs:
                spec = RIXSSpectrum.from_hdf5(p)
                spec.metadata["approximations"] = ["full_kramers_heisenberg_edrixs"]
                spec.metadata["missing_channels"] = []
                return spec
            eloss_ev = np.asarray(f["eloss_ev"], dtype=np.float64)
            inten = np.asarray(f["intensity"], dtype=np.float64)
            omega_in = float(f.attrs.get("omega_in_ev", geometry.omega_in_ev))
    elif p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as data:
            eloss_ev = np.asarray(data["eloss_ev"], dtype=np.float64)
            inten = np.asarray(data["intensity"], dtype=np.float64)
            if inten.ndim == 3:
                inten = inten[:, :, 0]
            omega_in = float(data["ominc_ev"][0]) if "ominc_ev" in data else float(geometry.omega_in_ev)
    else:
        arr = np.loadtxt(p, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] == 2:
            eloss_ev = arr[:, 0]
            inten = arr[:, 1][None, :]
        elif arr.shape[1] >= 3:
            eloss_ev = arr[:, 1]
            inten = arr[:, 2][None, :]
        else:
            raise ValueError(f"Unexpected column count {arr.shape[1]} in EDRIXS text output {p}")
        omega_in = float(geometry.omega_in_ev)

    if inten.ndim == 1:
        inten = inten[None, :]
    nq = inten.shape[0]
    q_rlu_arr = np.zeros((nq, 3), dtype=np.float64) if q_rlu is None else np.asarray(q_rlu, dtype=np.float64)
    q_cart_arr = np.repeat(geometry.q_cart[None, :], nq, axis=0)

    return RIXSSpectrum(
        q_rlu=q_rlu_arr,
        q_cart=q_cart_arr,
        omega_loss_mev=eloss_ev * 1000.0,
        intensity=np.maximum(inten, 0.0),
        omega_in_ev=omega_in,
        pol_in=config.pol_in if config is not None else "pi",
        pol_out=config.pol_out if config is not None else "all",
        resolution_fwhm_mev=config.resolution_fwhm_mev if config is not None else 40.0,
        geometry_info={
            "two_theta_deg": float(geometry.two_theta_deg),
            "theta_deg": float(geometry.theta_deg),
            "phi_deg": float(geometry.phi_deg),
        },
        metadata=meta,
    )


def run_edrixs_spectrum(
    config: EDRIXSConfig | None = None,
    geometry: RIXSGeometry | None = None,
    workdir: str | Path = "edrixs_work",
) -> EDRIXSResult:
    """Run external EDRIXS solver if installed; raise `ImportError` with export instructions otherwise."""
    if not HAS_EDRIXS:
        raise ImportError(
            "Optional package `edrixs` is not installed in this environment. "
            "Install `pip install mattercu[abinitio]` (or `edrixs`), or generate cluster-ready "
            "input files with `export_edrixs_inputs(config, workdir, geometry)`."
        )
    if config is None:
        raise ValueError("Must provide `EDRIXSConfig` to execute `run_edrixs_spectrum`.")
    geom = geometry or RIXSGeometry(
        omega_in_ev=float(config.edge_energy_ev),
        two_theta_deg=90.0,
        theta_deg=45.0,
    )
    wdir = Path(workdir)
    files = export_edrixs_inputs(config, wdir, geometry=geom)
    subprocess.run([sys.executable, str(files["driver"].name)], cwd=wdir, check=True)
    out_npz = wdir / "edrixs_output.npz"
    spec = parse_edrixs_output(out_npz, geometry=geom, config=config)
    eval_i = np.asarray(np.load(out_npz)["eigenvalues_initial_ev"], dtype=np.float64)
    return EDRIXSResult(
        spectrum=spec,
        eigenvalues_initial_ev=eval_i,
        workdir=wdir,
        backend="edrixs",
        metadata={"data_category": config.data_category, "reference": config.reference},
    )
