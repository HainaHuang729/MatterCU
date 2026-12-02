"""ModelDownfolding and HamiltonianBuilder from DFT/Wannier90/TB2J inputs.

Strictly enforces parameter provenance (`data_category="dft_computed"`,
`parameter_source="ab_initio"`) and raises `MissingMicroscopicParameterError`
whenever required microscopic parameters are absent rather than silently inferring them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from nickelsim.electronic.tb2j import TB2JData, parse_tb2j_exchange, tb2j_to_nickelsim_matrix
from nickelsim.electronic.wannier90 import Wannier90Hamiltonian
from nickelsim.hamiltonian.spin import ExchangeBond, SpinHamiltonian
from nickelsim.rixs.atomic import AtomicRIXSModel, D_ORBITALS
from nickelsim.structure.crystal import Material


class MissingMicroscopicParameterError(ValueError):
    """Raised when required independent microscopic parameters (U, JH, SOC, edge, etc.) are missing."""


class ModelDownfolding:
    """Downfolding utilities connecting Wannier90 tight-binding Hamiltonians to RIXS and spin models."""

    @staticmethod
    def extract_crystal_field_from_wannier(
        hr: Wannier90Hamiltonian,
        orbital_order: Sequence[str] = D_ORBITALS,
        hole_picture: bool = True,
    ) -> np.ndarray:
        """Extract the 5x5 3d crystal-field matrix (eV) from Wannier90 R=(0,0,0) on-site block.

        In `hole_picture=True`, maps electron energies H_el(0) -> -H_el(0) shifted so the
        lowest hole level sits at 0.0 eV.
        """
        if hr.orbital_labels is None:
            raise MissingMicroscopicParameterError(
                "Wannier90Hamiltonian has no `orbital_labels`; cannot map orbitals to crystal field without guessing."
            )
        label_to_idx = {lbl: idx for idx, lbl in enumerate(hr.orbital_labels)}
        indices: list[int] = []
        for orb in orbital_order:
            if orb not in label_to_idx:
                raise MissingMicroscopicParameterError(
                    f"Required 3d orbital '{orb}' missing from Wannier90 orbital_labels={hr.orbital_labels}."
                )
            indices.append(label_to_idx[orb])

        h0 = hr.onsite_matrix()[np.ix_(indices, indices)]
        cf = -h0 if hole_picture else h0.copy()
        cf = 0.5 * (cf + cf.conj().T)
        e_min = float(np.min(np.linalg.eigvalsh(cf)))
        cf -= e_min * np.eye(len(orbital_order), dtype=np.complex128)
        return cf

    @staticmethod
    def build_atomic_rixs_model(
        hr: Wannier90Hamiltonian,
        configuration: str = "3d9",
        edge_energy_ev: float | None = None,
        zeta_2p_ev: float | None = None,
        zeta_3d_ev: float | None = None,
        gamma_ev: float | None = None,
        U_dd_ev: float | None = None,
        JH_dd_ev: float | None = None,
        orbital_order: Sequence[str] = D_ORBITALS,
        reference: str = "Ab-initio Wannier90 crystal field + independent atomic parameters",
    ) -> AtomicRIXSModel:
        """Build an `AtomicRIXSModel` from Wannier90 crystal fields and explicit atomic parameters.

        Refuses silent defaults for `edge_energy_ev`, `zeta_2p_ev`, `zeta_3d_ev`, `gamma_ev`,
        and (for `3d8`) `U_dd_ev` and `JH_dd_ev`.
        """
        missing = [
            name
            for name, val in [
                ("edge_energy_ev", edge_energy_ev),
                ("zeta_2p_ev", zeta_2p_ev),
                ("zeta_3d_ev", zeta_3d_ev),
                ("gamma_ev", gamma_ev),
            ]
            if val is None
        ]
        if configuration == "3d8":
            if U_dd_ev is None:
                missing.append("U_dd_ev")
            if JH_dd_ev is None:
                missing.append("JH_dd_ev")
        if missing:
            raise MissingMicroscopicParameterError(
                f"Cannot construct ab-initio AtomicRIXSModel without explicit parameters: {missing}."
            )

        cf = ModelDownfolding.extract_crystal_field_from_wannier(hr, orbital_order=orbital_order, hole_picture=True)
        return AtomicRIXSModel(
            configuration=configuration,
            crystal_field_ev=cf,
            zeta_3d_ev=float(zeta_3d_ev),
            zeta_2p_ev=float(zeta_2p_ev),
            edge_energy_ev=float(edge_energy_ev),
            gamma_ev=float(gamma_ev),
            U_dd_ev=float(U_dd_ev) if U_dd_ev is not None else 0.0,
            JH_dd_ev=float(JH_dd_ev) if JH_dd_ev is not None else 0.0,
            data_category="dft_computed",
            parameter_source="ab_initio",
            reference=reference,
        )

    @staticmethod
    def superexchange_from_wannier(
        hr: Wannier90Hamiltonian,
        U_eff_ev: float | None,
        orbital_index: int | str = "dx2-y2",
        t_cutoff_ev: float = 1e-3,
        max_shell_range: int = 2,
    ) -> dict[str, Any]:
        """Compute strong-coupling superexchange J(dR) = 4 |t(dR)|^2 / U_eff [meV] with validity diagnostics."""
        if U_eff_ev is None or float(U_eff_ev) <= 0.0:
            raise MissingMicroscopicParameterError(
                "Must supply positive screened interaction `U_eff_ev` for Hubbard-to-Heisenberg downfolding."
            )
        u_ev = float(U_eff_ev)

        if isinstance(orbital_index, str):
            if hr.orbital_labels is None or orbital_index not in hr.orbital_labels:
                raise MissingMicroscopicParameterError(
                    f"Orbital '{orbital_index}' not found in Wannier90 orbital_labels={hr.orbital_labels}."
                )
            orb_idx = hr.orbital_labels.index(orbital_index)
        else:
            orb_idx = int(orbital_index)

        couplings: list[dict[str, Any]] = []
        seen_undir: set[tuple[int, int, int]] = set()
        max_abs_t = 0.0

        for r_idx, r_vec in enumerate(hr.r_vectors):
            dR = (int(r_vec[0]), int(r_vec[1]), int(r_vec[2]))
            if dR == (0, 0, 0):
                continue
            if any(abs(x) > max_shell_range for x in dR):
                continue
            neg_dR = (-dR[0], -dR[1], -dR[2])
            canon = min(dR, neg_dR)
            if canon in seen_undir:
                continue
            seen_undir.add(canon)

            t_ev = complex(hr.h_r[r_idx, orb_idx, orb_idx] / float(hr.degeneracies[r_idx]))
            abs_t = abs(t_ev)
            if abs_t < t_cutoff_ev:
                continue
            max_abs_t = max(max_abs_t, abs_t)
            j_mev = 1000.0 * (4.0 * (abs_t ** 2) / u_ev)
            couplings.append(
                {
                    "dR": dR,
                    "t_ev": abs_t,
                    "j_mev": float(j_mev),
                }
            )

        max_t_over_u = max_abs_t / u_ev
        localized_valid = bool(max_t_over_u < 0.25)
        warnings_list: list[str] = []
        if not localized_valid:
            warnings_list.append(
                f"|t|/U_eff = {max_t_over_u:.3f} >= 0.25: strong charge fluctuations invalidate pure 2nd-order localized Heisenberg downfolding."
            )

        return {
            "couplings": couplings,
            "U_eff_ev": u_ev,
            "max_abs_t_ev": max_abs_t,
            "max_t_over_U": max_t_over_u,
            "localized_spin_valid": localized_valid,
            "validity_warnings": warnings_list,
        }


class HamiltonianBuilder:
    """Build provenance-tracked `SpinHamiltonian` from TB2J or Wannier90+Hubbard downfolding."""

    @staticmethod
    def from_tb2j(
        material: Material,
        tb2j_source: TB2JData | str | Path,
        site_label_to_sublattice: dict[str, int] | None = None,
        r_cutoff_ang: float | None = None,
        j_cutoff_mev: float = 1e-4,
        anisotropy: np.ndarray | None = None,
        magnetic_field: Sequence[float] = (0.0, 0.0, 0.0),
        reference: str = "",
    ) -> SpinHamiltonian:
        """Construct `SpinHamiltonian` from TB2J exchange tensors with exact convention conversion."""
        tb2j = (
            tb2j_source
            if isinstance(tb2j_source, TB2JData)
            else parse_tb2j_exchange(tb2j_source, site_label_to_sublattice=site_label_to_sublattice)
        )
        mag_sites = material.magnetic_sites
        n_sub = len(mag_sites)
        if n_sub == 0:
            raise ValueError("Material has no magnetic sites.")

        # Group directed TB2J entries by unordered canonical bond key so pairs aren't double-counted
        grouped: dict[tuple[int, int, int, int, int], list[tuple[TB2JBond, bool]]] = {}
        for b in tb2j.bonds:
            if not (0 <= b.sub_a < n_sub and 0 <= b.sub_b < n_sub):
                raise IndexError(
                    f"TB2J sublattice indices ({b.sub_a}, {b.sub_b}) out of range for {n_sub} magnetic sites."
                )
            if r_cutoff_ang is not None and b.distance_ang > r_cutoff_ang:
                continue
            fwd = (b.sub_a, b.sub_b, b.dR[0], b.dR[1], b.dR[2])
            rev = (b.sub_b, b.sub_a, -b.dR[0], -b.dR[1], -b.dR[2])
            if fwd <= rev:
                grouped.setdefault(fwd, []).append((b, True))
            else:
                grouped.setdefault(rev, []).append((b, False))

        bonds: list[ExchangeBond] = []
        for canon, items in sorted(grouped.items()):
            sub_a, sub_b, dx, dy, dz = canon
            s_a, s_b = mag_sites[sub_a].spin, mag_sites[sub_b].spin
            mats = []
            for b, is_fwd in items:
                m_ns = tb2j_to_nickelsim_matrix(
                    b,
                    spin_a=mag_sites[b.sub_a].spin,
                    spin_b=mag_sites[b.sub_b].spin,
                    spin_convention=tb2j.spin_convention,
                    summation_convention=tb2j.summation_convention,
                )
                mats.append(m_ns if is_fwd else m_ns.T)
            mat_avg = np.mean(mats, axis=0)
            if np.max(np.abs(mat_avg)) < j_cutoff_mev:
                continue
            bonds.append(
                ExchangeBond(
                    sub_a=sub_a,
                    sub_b=sub_b,
                    dR=(dx, dy, dz),
                    matrix=mat_avg,
                    label="tb2j",
                )
            )

        if not bonds:
            raise ValueError("No non-zero exchange bonds retained from TB2J input.")

        ref_str = reference or tb2j.metadata.get("reference", "TB2J DFT+Wannier exchange parameters")
        ham = SpinHamiltonian(
            material=material,
            bonds=bonds,
            anisotropy=anisotropy,
            magnetic_field=magnetic_field,
            data_category="dft_computed",
            reference=ref_str,
            model_notes=(
                f"Converted from TB2J ({tb2j.spin_convention}, {tb2j.summation_convention}); "
                "higher-order biquadratic/ring exchange excluded."
            ),
        )
        ham.metadata["parameter_source"] = "ab_initio"
        return ham

    @staticmethod
    def from_wannier_superexchange(
        material: Material,
        hr: Wannier90Hamiltonian,
        U_eff_ev: float | None,
        orbital_index: int | str = "dx2-y2",
        t_cutoff_ev: float = 1e-3,
        max_shell_range: int = 2,
        reference: str = "",
    ) -> SpinHamiltonian:
        """Construct single-orbital strong-coupling `SpinHamiltonian` from Wannier90 + U_eff."""
        if material.n_magnetic != 1:
            raise ValueError(
                "from_wannier_superexchange expects a primitive cell with 1 magnetic sublattice "
                "(expand afterwards via `to_magnetic_supercell`)."
            )
        dx = ModelDownfolding.superexchange_from_wannier(
            hr,
            U_eff_ev=U_eff_ev,
            orbital_index=orbital_index,
            t_cutoff_ev=t_cutoff_ev,
            max_shell_range=max_shell_range,
        )
        bonds = [
            ExchangeBond(
                sub_a=0,
                sub_b=0,
                dR=entry["dR"],
                matrix=entry["j_mev"] * np.eye(3, dtype=np.float64),
                label=f"4t^2/U(t={entry['t_ev']:.3f}eV)",
            )
            for entry in dx["couplings"]
        ]
        ham = SpinHamiltonian(
            material=material,
            bonds=bonds,
            data_category="dft_computed",
            reference=reference or f"Wannier90 4t^2/U_eff downfolding (U_eff={U_eff_ev} eV)",
            model_notes="2nd-order localized superexchange; omits ring exchange & itinerant screening.",
        )
        ham.metadata["parameter_source"] = "ab_initio"
        ham.metadata["downfolding_diagnostics"] = {
            "max_t_over_U": dx["max_t_over_U"],
            "localized_spin_valid": dx["localized_spin_valid"],
            "validity_warnings": dx["validity_warnings"],
        }
        return ham
