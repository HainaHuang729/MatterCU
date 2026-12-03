"""CollectiveResponse builders (LSWT, LLG FFT, exact dimer ED, Sunny/SpinW adapters) and coherent RIXS contraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from mattercu.contracts._hdf5 import require_h5py
import numpy as np

from mattercu.constants import HBAR_MEV_PS
from mattercu.contracts.schemas import (
    CollectiveResponseTensor,
    ScatteringAmplitudeTensor,
    UnsupportedOperatorChannelError,
)
from mattercu.spectroscopy.fft_sqw import _window_weights
from mattercu.spectroscopy.lswt import LSWTResult
from mattercu.structure.crystal import Material


class CollectiveResponse:
    """Factory namespace producing validated `CollectiveResponseTensor` instances."""

    @staticmethod
    def from_lswt(lswt_result: LSWTResult, material: Material) -> CollectiveResponseTensor:
        """Build sublattice-resolved mode correlator S_{mn}^{ab}(q, nu) from Colpa LSWT."""
        if lswt_result.v_sublattice is None:
            raise ValueError("LSWTResult must have `v_sublattice` populated (run LSWTSolver.solve).")
        v_sub = lswt_result.v_sublattice  # (Nq, N_modes, N_sub, 3)
        bose = (
            lswt_result.bose_factors
            if lswt_result.bose_factors is not None
            else np.ones_like(lswt_result.energies_mev)
        )
        # S_{mn}^{ab}(q, nu) = bose[q, nu] * V_{q, nu, m, a} * conj(V_{q, nu, n, b})
        s_sub = bose[:, :, None, None, None, None] * np.einsum("qkma,qknb->qkmnab", v_sub, v_sub.conj())

        meta = dict(lswt_result.metadata)
        if "parameter_source" not in meta:
            cat = meta.get("data_category")
            if cat == "dft_computed":
                meta["parameter_source"] = "ab_initio"
            elif cat == "published_experiment":
                meta["parameter_source"] = "fitted_model"
            else:
                meta["parameter_source"] = "analytical_benchmark"
        return CollectiveResponseTensor(
            q_rlu=lswt_result.q_rlu,
            energies_mev=lswt_result.energies_mev,
            s_sublattice=s_sub,
            representation="mode_resolved",
            supported_channels=("dipole",),
            sublattice_frac_coords=material.magnetic_frac_coords(),
            reciprocal_lattice=material.reciprocal_lattice,
            metadata=meta,
        )

    @staticmethod
    def from_llg_trajectory(
        trajectory: np.ndarray,
        dt_samp_ps: float,
        material: Material,
        q_rlu: np.ndarray,
        window: str = "hann",
        positive_only: bool = True,
        subtract_static_mean: bool = True,
    ) -> CollectiveResponseTensor:
        """Compute sublattice-resolved FFT spin correlator S_{mn}^{ab}(q, omega) from LLG trajectory."""
        traj = np.asarray(trajectory, dtype=np.float64)
        if traj.ndim != 6:
            raise ValueError(f"trajectory must have shape (Nt, Lx, Ly, Lz, N_sub, 3), got {traj.shape}")
        nt, lx, ly, lz, n_sub, _ = traj.shape
        q_arr = np.asarray(q_rlu, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        nq = q_arr.shape[0]
        frac_mag = material.magnetic_frac_coords()

        # Spatial Fourier transform keeping sublattice index `m` intact: S_{q, m}(t)
        q_scaled = q_arr * np.array([lx, ly, lz], dtype=np.float64)[None, :]
        q_int = np.round(q_scaled).astype(int)
        on_grid = bool(np.allclose(q_scaled, q_int, atol=1e-8))
        norm_factor = 1.0 / np.sqrt(lx * ly * lz * n_sub)

        if on_grid:
            s_cell_fft = np.fft.fftn(traj, axes=(1, 2, 3))
            ix = np.mod(q_int[:, 0], lx)
            iy = np.mod(q_int[:, 1], ly)
            iz = np.mod(q_int[:, 2], lz)
            s_q_sub = s_cell_fft[:, ix, iy, iz, :, :]
            phases = np.exp(-1j * 2.0 * np.pi * (q_arr @ frac_mag.T))
            sq_sub_t = norm_factor * phases[None, :, :, None] * s_q_sub
        else:
            rx = np.arange(lx, dtype=np.float64)[:, None, None]
            ry = np.arange(ly, dtype=np.float64)[None, :, None]
            rz = np.arange(lz, dtype=np.float64)[None, None, :]
            sq_sub_t = np.zeros((nt, nq, n_sub, 3), dtype=np.complex128)
            for iq, q in enumerate(q_arr):
                cell_ph = np.exp(-1j * 2.0 * np.pi * (q[0] * rx + q[1] * ry + q[2] * rz))
                sub_ph = np.exp(-1j * 2.0 * np.pi * (frac_mag @ q))
                full_ph = cell_ph[..., None] * sub_ph[None, None, None, :]
                sq_sub_t[:, iq, :, :] = norm_factor * np.einsum("xyzm,txyzma->tma", full_ph, traj)

        if subtract_static_mean:
            sq_sub_t = sq_sub_t - np.mean(sq_sub_t, axis=0, keepdims=True)

        w = _window_weights(nt, window)
        sq_omega = nt * np.fft.ifft(w[:, None, None, None] * sq_sub_t, axis=0)  # (Nt, Nq, N_sub, 3)

        d_omega = 2.0 * np.pi / (nt * dt_samp_ps)
        d_e = HBAR_MEV_PS * d_omega
        energies_full = np.arange(nt, dtype=np.float64) * d_e
        pref = dt_samp_ps / (2.0 * np.pi * HBAR_MEV_PS * nt)
        s_sub_full = pref * np.einsum("kqma,kqnb->qkmnab", sq_omega, sq_omega.conj())

        if positive_only:
            n_pos = nt // 2 + 1
            energies = energies_full[:n_pos]
            s_sub = s_sub_full[:, :n_pos]
        else:
            energies = np.fft.fftshift(np.fft.fftfreq(nt, d=dt_samp_ps) * 2.0 * np.pi * HBAR_MEV_PS)
            s_sub = np.fft.fftshift(s_sub_full, axes=1)

        meta = dict(material.metadata)
        meta.update({"solver": "llg_fft_sublattice", "window": window, "dt_samp_ps": float(dt_samp_ps)})
        return CollectiveResponseTensor(
            q_rlu=q_arr,
            energies_mev=energies,
            s_sublattice=s_sub,
            representation="grid_resolved",
            supported_channels=("dipole",),
            sublattice_frac_coords=frac_mag,
            reciprocal_lattice=material.reciprocal_lattice,
            delta_e_mev=float(d_e),
            metadata=meta,
        )

    @staticmethod
    def from_exact_dimer_ed(
        j_exch_mev: float,
        site_positions_cart: np.ndarray,
        lattice: np.ndarray,
        q_rlu: np.ndarray,
        spin_ops_by_site: Sequence[np.ndarray] | None = None,
        normalize_by_nsub: bool = False,
    ) -> CollectiveResponseTensor:
        """Exact 2-site spin-1/2 Heisenberg AFM dimer correlator S_{mn}^{ab}(Q, omega=J)."""
        pos = np.asarray(site_positions_cart, dtype=np.float64)
        lat = np.asarray(lattice, dtype=np.float64)
        recip = 2.0 * np.pi * np.linalg.inv(lat).T
        frac = pos @ np.linalg.inv(lat)

        q_arr = np.asarray(q_rlu, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        q_cart = q_arr @ recip
        nq = q_arr.shape[0]

        if spin_ops_by_site is None:
            pauli = 0.5 * np.array(
                [
                    [[0.0, 1.0], [1.0, 0.0]],
                    [[0.0, -1j], [1j, 0.0]],
                    [[1.0, 0.0], [0.0, -1.0]],
                ],
                dtype=np.complex128,
            )
            s_ops = [pauli, pauli]
        else:
            s_ops = [np.asarray(x, dtype=np.complex128) for x in spin_ops_by_site]

        H_dimer = sum(float(j_exch_mev) * np.kron(s_ops[0][a], s_ops[1][a]) for a in range(3))
        evals, evecs = np.linalg.eigh(0.5 * (H_dimer + H_dimer.conj().T))
        psi_0 = evecs[:, 0]
        psi_f = evecs[:, 1:4]
        delta_e = float(np.mean(evals[1:4]) - evals[0])

        I2 = np.eye(2, dtype=np.complex128)
        S_embed = [
            np.array([np.kron(s_ops[0][a], I2) for a in range(3)]),
            np.array([np.kron(I2, s_ops[1][a]) for a in range(3)]),
        ]

        # Matrix elements <f_l | S_m^a | 0> of shape (3_triplets, 2_sites, 3_alpha)
        mat_el = np.zeros((3, 2, 3), dtype=np.complex128)
        for m in range(2):
            for a in range(3):
                mat_el[:, m, a] = psi_f.conj().T @ (S_embed[m][a] @ psi_0)

        # S_{mn}^{ab}(Q) = sum_f <0 | e^{-i Q.r_m} S_m^a | f> <f | e^{+i Q.r_n} S_n^b | 0>
        s_sub = np.zeros((nq, 1, 2, 2, 3, 3), dtype=np.complex128)
        scale = 0.5 if normalize_by_nsub else 1.0
        for iq, qc in enumerate(q_cart):
            ph = np.exp(-1j * (pos @ qc))  # e^{-i Q . r_m}
            m_q = ph[None, :, None] * np.conj(mat_el)      # <0 | e^{-i Q.r_m} S_m^a | f>
            n_q = np.conj(ph)[None, :, None] * mat_el      # <f | e^{+i Q.r_n} S_n^b | 0>
            s_sub[iq, 0] = scale * np.einsum("fma,fnb->mnab", m_q, n_q)

        return CollectiveResponseTensor(
            q_rlu=q_arr,
            energies_mev=np.full((nq, 1), delta_e, dtype=np.float64),
            s_sublattice=s_sub,
            representation="mode_resolved",
            supported_channels=("dipole",),
            sublattice_frac_coords=frac,
            reciprocal_lattice=recip,
            metadata={
                "data_category": "analytical_benchmark",
                "parameter_source": "analytical_benchmark",
                "reference": "Exact 2-site S=1/2 Heisenberg AFM dimer ED",
            },
        )

    @staticmethod
    def _from_external_dict(data: dict[str, Any], source_name: str) -> CollectiveResponseTensor:
        q_rlu = np.asarray(data["q_rlu"], dtype=np.float64)
        energies = np.asarray(data["energies_mev"], dtype=np.float64)
        if "s_sublattice_real" in data:
            s_sub = np.asarray(data["s_sublattice_real"], dtype=np.float64) + 1j * np.asarray(
                data.get("s_sublattice_imag", 0.0), dtype=np.float64
            )
        else:
            s_sub = np.asarray(data["s_sublattice"], dtype=np.complex128)

        # Promote single-sublattice (Nq, N_extra, 3, 3) from SpinW/Sunny total Sab if needed
        if s_sub.ndim == 4 and s_sub.shape[-2:] == (3, 3):
            s_sub = s_sub[:, :, None, None, :, :]

        rep = data.get("representation", "mode_resolved" if energies.ndim == 2 else "grid_resolved")
        channels = tuple(data.get("supported_channels", ("dipole",)))
        n_sub = s_sub.shape[2]
        frac = np.asarray(data.get("sublattice_frac_coords", np.zeros((n_sub, 3))), dtype=np.float64)
        recip = np.asarray(data.get("reciprocal_lattice", 2.0 * np.pi * np.eye(3)), dtype=np.float64)

        meta = dict(data.get("metadata", {}))
        meta["external_adapter"] = source_name
        def gram(name):
            if name+"_real" in data:
                return np.asarray(data[name+"_real"]) + 1j*np.asarray(data.get(name+"_imag", 0.))
            return data.get(name)
        return CollectiveResponseTensor(
            q_rlu=q_rlu,
            energies_mev=energies,
            s_sublattice=s_sub,
            representation=rep,
            supported_channels=channels,
            sublattice_frac_coords=frac,
            reciprocal_lattice=recip,
            delta_e_mev=data.get("delta_e_mev"),
            metadata=meta,
            bond_ids=tuple(data.get("bond_ids", ())),
            s_bond=gram("s_bond"),
            s_site_bond=gram("s_site_bond"),
        )

    @classmethod
    def from_sunny_export(cls, source: str | Path | dict[str, Any]) -> CollectiveResponseTensor:
        """Load sublattice- or mode-resolved dynamical correlations exported from Sunny.jl (dict/JSON/HDF5)."""
        data = _load_external_source(source)
        return cls._from_external_dict(data, "sunny_jl")

    @classmethod
    def from_spinw_export(cls, source: str | Path | dict[str, Any]) -> CollectiveResponseTensor:
        """Load Sab dynamical correlation tensor exported from SpinW (dict/JSON/HDF5)."""
        data = _load_external_source(source)
        return cls._from_external_dict(data, "spinw")

    @staticmethod
    def from_phonopy_bands(
        phonon_bands: Any,
        material: Material,
        elph_coupling_mev: float | np.ndarray | None = None,
        temperature_k: float = 300.0,
    ) -> CollectiveResponseTensor:
        """Build a collective phonon RIXS response tensor from Phonopy frequencies.

        Requires explicit electron-phonon coupling `elph_coupling_mev` (Ament et al. 2011
        Franck-Condon/lattice coupling scale); refuses to fabricate zero-knowledge coupling.
        """
        from mattercu.constants import KB_MEV_PER_K
        from mattercu.electronic.downfolding import MissingMicroscopicParameterError
        from mattercu.electronic.phonopy_io import THZ_TO_MEV

        if elph_coupling_mev is None:
            raise MissingMicroscopicParameterError(
                "Collective phonon RIXS requires explicit `elph_coupling_mev` (cannot fabricate e-ph coupling)."
            )
        freqs_thz = np.asarray(phonon_bands.frequencies_thz, dtype=np.float64)
        q_rlu = np.asarray(phonon_bands.q_points_rlu, dtype=np.float64)
        energies_mev = np.maximum(freqs_thz * THZ_TO_MEV, 0.0)
        nq, n_modes = energies_mev.shape
        n_sub = max(material.n_magnetic, 1)

        g_arr = np.asarray(elph_coupling_mev, dtype=np.float64)
        if g_arr.ndim == 0:
            g_sq = np.full((nq, n_modes), float(g_arr) ** 2, dtype=np.float64)
        else:
            g_sq = g_arr ** 2

        t_k = max(float(temperature_k), 1e-6)
        x = np.clip(energies_mev / (KB_MEV_PER_K * t_k), 1e-4, 200.0)
        n_bose = 1.0 / np.expm1(x)
        # Dimensionless Franck-Condon phonon cross-section weight g^2 * (n_B + 1) / w^2 capped at low w
        w_eff = np.maximum(energies_mev, 2.0)
        weight = g_sq * (1.0 + n_bose) / (w_eff ** 2)

        s_sub = np.zeros((nq, n_modes, n_sub, n_sub, 3, 3), dtype=np.complex128)
        eye3 = np.eye(3, dtype=np.complex128) / 3.0
        for iq in range(nq):
            for nu in range(n_modes):
                if energies_mev[iq, nu] < 0.2:
                    continue
                for m in range(n_sub):
                    s_sub[iq, nu, m, m] = weight[iq, nu] * eye3

        return CollectiveResponseTensor(
            q_rlu=q_rlu,
            energies_mev=energies_mev,
            s_sublattice=s_sub,
            representation="mode_resolved",
            supported_channels=("phonon",),
            sublattice_frac_coords=material.magnetic_frac_coords() if material.n_magnetic > 0 else np.zeros((1, 3)),
            reciprocal_lattice=material.reciprocal_lattice,
            metadata={
                "data_category": "dft_computed",
                "parameter_source": "ab_initio",
                "reference": "Phonopy harmonic dispersion + Ament e-ph coupling model",
                "approximations": ["isotropic_scalar_elph_vertex"],
            },
        )


def _load_external_source(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    p = Path(source)
    if p.suffix in (".h5", ".hdf5"):
        out: dict[str, Any] = {}
        h5py = require_h5py()
        with h5py.File(p, "r") as f:
            for k in f.keys():
                out[k] = np.array(f[k])
            for k, v in f.attrs.items():
                if k == "metadata_json":
                    out["metadata"] = json.loads(str(v))
                elif k == "supported_channels":
                    out["supported_channels"] = tuple(json.loads(str(v)))
                else:
                    out[k] = v
        return out
    return dict(json.loads(p.read_text(encoding="utf-8")))


def sunny_export_julia_template() -> str:
    """Return a minimal Julia snippet exporting Sunny.jl dynamical correlations for NickelSim."""
    return (
        "# Sunny.jl -> NickelSim JSON export template\n"
        "using Sunny, JSON\n"
        "# Given SpinWaveTheory `swt`, `path`, and `res = intensities_bands(swt, path)`:\n"
        "# Export q_rlu (Nq x 3), energies_mev (Nq x Nmodes), s_sublattice_real/imag (Nq x Nmodes x Nsub x Nsub x 3 x 3)\n"
    )


def contract_rixs_response(
    amplitudes: ScatteringAmplitudeTensor,
    response: CollectiveResponseTensor,
    channels: Sequence[str] = ("dipole",),
    q_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Coherently contract ScatteringAmplitudeTensor with sublattice-resolved CollectiveResponseTensor.

    Computes:
        I(q, k) = Re sum_{m, n, alpha, beta} conj(c_m^alpha) * S_{mn}^{alpha beta}(q, k) * c_n^beta

    Raises `UnsupportedOperatorChannelError` if any requested channel lacks support in
    `response.supported_channels` or `amplitudes.operator_channels`.
    Returns `(energies_mev, intensities)` where `intensities` has shape `(Nq, N_extra)`.
    """
    req = tuple(channels)
    for ch in req:
        if ch not in response.supported_channels:
            raise UnsupportedOperatorChannelError(
                f"Channel '{ch}' is not supported by CollectiveResponseTensor (supported={response.supported_channels})."
            )
        amp_key = "scalar" if ch == "phonon" else ch
        if amp_key not in amplitudes.operator_channels:
            raise UnsupportedOperatorChannelError(
                f"Channel '{ch}' requires operator '{amp_key}', missing from ScatteringAmplitudeTensor (present={amplitudes.operator_channels})."
            )

    s_sub = response.s_sublattice if q_indices is None else response.s_sublattice[list(q_indices)]
    energies = response.energies_mev if (q_indices is None or response.representation == "grid_resolved") else response.energies_mev[list(q_indices)]

    n_sub_amp = amplitudes.c_dipole.shape[0]
    n_sub_resp = s_sub.shape[2]
    if n_sub_amp != n_sub_resp:
        raise ValueError(
            f"Sublattice count mismatch: ScatteringAmplitudeTensor has {n_sub_amp}, "
            f"CollectiveResponseTensor has {n_sub_resp}."
        )

    intensities = np.zeros(s_sub.shape[:2], dtype=np.float64)
    if "dipole" in req:
        c_d = amplitudes.c_dipole  # (N_sub, 3)
        # Re sum_{m,n,a,b} conj(c_{m,a}) * S_{q,k,m,n,a,b} * c_{n,b}
        val = np.einsum("ma,qkmnab,nb->qk", c_d.conj(), s_sub, c_d)
        intensities += np.real(val)
    if "phonon" in req:
        c_s = amplitudes.c_scalar
        s_tr = np.einsum("qkmnab,ab->qkmn", s_sub, np.eye(3, dtype=np.complex128))
        intensities += np.real(np.einsum("m,qkmn,n->qk", c_s.conj(), s_tr, c_s))
    if "bond" in req:
        if amplitudes.c_bond is None or set(amplitudes.bond_ids) != set(response.bond_ids):
            raise ValueError("Bond amplitudes must match the response operator identities")
        order = [amplitudes.bond_ids.index(key) for key in response.bond_ids]
        c = amplitudes.c_bond[order]
        rows = slice(None) if q_indices is None else list(q_indices)
        intensities += np.einsum("a,qkab,b->qk", c.conj(), response.s_bond[rows], c).real
        if "dipole" in req:
            if response.s_site_bond is None:
                raise UnsupportedOperatorChannelError("Joint contraction requires the site–bond Gram block")
            cross = np.einsum("ma,qkmab,b->qk", amplitudes.c_dipole.conj(), response.s_site_bond[rows], c)
            intensities += 2 * cross.real

    # Check physical non-negativity (PSD correlator contraction must be >= 0)
    max_val = max(float(np.max(intensities)), 1.0)
    min_val = float(np.min(intensities))
    if min_val < -1e-7 * max_val:
        raise ValueError(
            f"Contracted RIXS intensity is significantly negative ({min_val:.3e}); "
            "CollectiveResponseTensor is not positive semi-definite."
        )
    intensities = np.maximum(intensities, 0.0)
    return energies, intensities
