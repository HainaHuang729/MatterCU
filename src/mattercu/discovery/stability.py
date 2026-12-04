"""DFT defect, pressure and phonon audits with explicit units and evidence scope."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from mattercu.constants import VALID_DATA_CATEGORIES
from mattercu.contracts.discovery import (
    ChemicalPotentialBounds,
    PressurePhasePolicy,
    StabilityAssessment,
    _finite,
    _integer,
    _label,
)
from mattercu.electronic.qe import RY_TO_EV

# One eV = 1.602176634e-19 J, one GPa Å³ = 1e-21 J.
_GPA_ANG3_TO_EV = 1 / 160.2176634


def evaluate_defect_formation_energy(
    e_defect_ry,
    e_bulk_ry,
    n_removed_per_species,
    mu_bounds: ChemicalPotentialBounds,
    *,
    q=0,
    e_vbm_ev=0.0,
    ef_ev=0.0,
    image_distances_ang=None,
    finite_size_energies_ev=None,
):
    """Use matched bulk/defect cells, positive counts for removals and negative for additions.

    The poor/rich endpoints use each named reservoir's lower/upper potential,
    respectively. EF is relative to the VBM. Optional finite-size energies must
    already be formation energies at the same reservoir and Fermi-level reference.
    The error is the distance of the largest cell's mean energy from the 1/L intercept.
    """
    if not isinstance(mu_bounds, ChemicalPotentialBounds):
        raise TypeError("mu_bounds must be ChemicalPotentialBounds")
    base = (_finite(e_defect_ry, "e_defect_ry") - _finite(e_bulk_ry, "e_bulk_ry")) * RY_TO_EV
    base += _integer(q, "q") * (_finite(e_vbm_ev, "e_vbm_ev") + _finite(ef_ev, "ef_ev"))
    poor = rich = base
    for species, count in n_removed_per_species.items():
        n = _integer(count, f"{species} atom balance")
        if not n:
            continue
        if species not in mu_bounds.reservoirs:
            raise ValueError(f"Missing chemical potential bounds for {species}")
        lo, hi = mu_bounds.reservoirs[species]
        poor += n * lo
        rich += n * hi
    result = {
        "formation_energy_poor_ev": poor,
        "formation_energy_rich_ev": rich,
        "extrapolated_formation_energy_ev": None,
        "slope_ev_ang": None,
        "finite_size_error_ev": None,
    }
    if (image_distances_ang is None) != (finite_size_energies_ev is None):
        raise ValueError("Supply both image distances and finite-size energies")
    if image_distances_ang is not None:
        lengths = np.asarray(image_distances_ang, dtype=float)
        energies = np.asarray(finite_size_energies_ev, dtype=float)
        if (
            lengths.ndim != 1
            or not lengths.size
            or energies.shape != lengths.shape
            or not np.isfinite(lengths).all()
            or not np.isfinite(energies).all()
            or np.any(lengths <= 0)
        ):
            raise ValueError("Finite-size fit requires matched finite vectors and positive lengths")
        if lengths.size > 1:
            unique = np.unique(lengths)
            if unique.size < 2:
                raise ValueError("A 1/L extrapolation needs two distinct periodic image distances")
            means = np.array([energies[lengths == length].mean() for length in unique])
            design = np.column_stack((1 / unique, np.ones_like(unique)))
            (slope, intercept), _, rank, _ = np.linalg.lstsq(design, means, rcond=None)
            if rank != 2:
                raise ValueError("Image distances do not resolve the 1/L extrapolation")
            result.update(
                extrapolated_formation_energy_ev=float(intercept),
                slope_ev_ang=float(slope),
                finite_size_error_ev=float(abs(means[-1] - intercept)),
            )
    return result


def _state_energy(state, *stems):
    for stem in stems:
        for unit, factor in (("ev", 1.0), ("ry", RY_TO_EV)):
            key = f"{stem}_{unit}"
            if state.get(key) is not None:
                return _finite(state[key], key) * factor
    return None


def _enthalpy_row(pressure, state):
    if (
        state.get("converged", True) is not True
        or state.get("ionic_converged", True) is not True
        or state.get("data_category", "dft_computed") != "dft_computed"
    ):
        raise ValueError("Enthalpy comparisons require converged DFT states")
    order = _label(state["magnetic_order"], "magnetic_order")
    phase = _label(state["polymorph"], "polymorph")
    z = _integer(state.get("n_formula_units", 1), "n_formula_units", 1)
    energy = _state_energy(state, "total_energy", "energy")
    if energy is None:
        raise ValueError("Supply a total cell energy in eV or Ry")
    volume = state.get("volume_ang3")
    if volume is None and state.get("relaxed_material") is not None:
        volume = state["relaxed_material"].volume
    if _finite(volume, "relaxed volume_ang3") <= 0:
        raise ValueError("Relaxed volume must be positive")
    pv_factor = pressure * _GPA_ANG3_TO_EV
    enthalpy = (energy + pv_factor * volume) / z
    row = {
        "magnetic_order": order,
        "polymorph": phase,
        "n_formula_units": z,
        "volume_ang3": volume,
        "enthalpy_ev_per_fu": enthalpy,
        "bm_volume_ang3": None,
        "bm_volume_error_ang3": None,
        "bm_relative_volume_error": None,
        "bm_pv_error_mev_per_fu": None,
        "bm_enthalpy_error_mev_per_fu": None,
    }
    bm_volume = state.get("bm_volume_ang3")
    bm_energy = _state_energy(state, "bm_energy")
    policy = state.get("pressure_policy")
    if policy is not None:
        if not isinstance(policy, PressurePhasePolicy):
            raise ValueError("pressure_policy must be a PressurePhasePolicy")
        admissible, reason, _ = policy.audit_pressure_regime(pressure, volume)
        row.update(bm_admissible=admissible, bm_pressure_reason=reason)
        if bm_volume is None:
            try:
                bm_volume = policy.volume_guess_ang3(pressure)
            except ValueError:
                # A failed EOS trial leaves the relaxed E + PV comparison well-defined.
                return row
        e0 = _state_energy(state, "e0")
        if bm_energy is None and e0 is not None:
            if _finite(bm_volume, "bm_volume_ang3") <= 0:
                raise ValueError("BM volume must be positive")
            strain = (policy.v0_ang3 / bm_volume) ** (2 / 3) - 1
            elastic = (
                (9 / 16) * policy.v0_ang3 * policy.b0_gpa * strain**2 * (2 + (policy.b0_prime - 4) * strain)
            )
            bm_energy = e0 + elastic * _GPA_ANG3_TO_EV
    if bm_volume is not None:
        if _finite(bm_volume, "bm_volume_ang3") <= 0:
            raise ValueError("BM volume must be positive")
        dv = bm_volume - volume
        pv_error = 1000 * pv_factor * dv / z
        row.update(
            bm_volume_ang3=bm_volume,
            bm_volume_error_ang3=dv,
            bm_relative_volume_error=dv / volume,
            bm_pv_error_mev_per_fu=pv_error,
        )
        if bm_energy is not None:
            row["bm_enthalpy_error_mev_per_fu"] = 1000 * (bm_energy - energy) / z + pv_error
    elif bm_energy is not None:
        raise ValueError("A BM enthalpy comparison needs the trial volume")
    return row


def evaluate_pressure_enthalpy_and_magnetic_order(states_by_pressure):
    """Rank relaxed magnetic/polymorph states of a single composition at each pressure.

    Map pressure in GPa to rows with polymorph, magnetic_order, energy_ev or energy_ry
    (also accepts QE total_energy_*), volume_ang3 or relaxed_material, and n_formula_units
    (default one). Cell totals are converted to enthalpies per formula unit before ranking.
    Supply bm_volume_ang3 with bm_energy_ev/ry, or pressure_policy and e0_ev/ry, for a
    signed BM-minus-relaxed enthalpy error. A volume alone determines only the PV error.
    Switch intervals bracket strict minima of states compared at both endpoints.
    """
    if not states_by_pressure:
        raise ValueError("Supply at least one pressure with relaxed states")
    by_pressure = {}
    transitions = []
    previous = None
    for p, states in sorted((_finite(p, "pressure"), states) for p, states in states_by_pressure.items()):
        rows = [_enthalpy_row(p, state) for state in states]
        keys = {(r["polymorph"], r["magnetic_order"]) for r in rows}
        if not rows or len(keys) != len(rows):
            raise ValueError("Each pressure needs distinct polymorph and magnetic order pairs")
        minimum = min(row["enthalpy_ev_per_fu"] for row in rows)
        ground = []
        for row in rows:
            row["delta_enthalpy_mev_per_fu"] = 1000 * (row["enthalpy_ev_per_fu"] - minimum)
            if row["delta_enthalpy_mev_per_fu"] <= 1e-6:
                ground.append((row["polymorph"], row["magnetic_order"]))
        by_pressure[p] = {
            "states": rows,
            "ground_states": tuple(sorted(ground)),
            "minimum_enthalpy_ev_per_fu": minimum,
        }
        if len(ground) == 1:
            winner = ground[0]
            if previous is not None:
                old_p, old, old_keys = previous
                if old != winner and old in keys and winner in old_keys:
                    transitions.append(
                        {
                            "from_pressure_gpa": old_p,
                            "to_pressure_gpa": p,
                            "from_state": old,
                            "to_state": winner,
                            "structural_switch": old[0] != winner[0],
                            "magnetic_switch": old[1] != winner[1],
                        }
                    )
            previous = p, winner, keys
    return {"by_pressure": by_pressure, "transitions": transitions}


def _phonon_arrays(modes, acoustic_mask):
    if isinstance(modes, Mapping):
        modes = modes["modes"] if "modes" in modes else modes["frequencies_cm1"]
    if len(modes) and isinstance(modes[0], Mapping):
        if any("is_acoustic" in m for m in modes):
            if acoustic_mask is not None or not all("is_acoustic" in m for m in modes):
                raise ValueError("Supply one complete acoustic mask")
            acoustic_mask = [m["is_acoustic"] for m in modes]
        modes = [m["freq_cm1"] for m in modes]
    freqs = np.asarray(modes)
    if (
        freqs.dtype.kind not in "iuf"
        or freqs.ndim not in (1, 2)
        or not freqs.size
        or not np.isfinite(freqs).all()
    ):
        raise ValueError("Supply finite signed frequencies in cm^-1 as (mode,) or (q, mode)")
    if acoustic_mask is not None:
        mask = np.asarray(acoustic_mask)
        if mask.dtype.kind != "b" or mask.shape != freqs.shape:
            raise ValueError("The boolean acoustic_mask must match the frequency array")
        acoustic_mask = np.atleast_2d(mask)
    return np.atleast_2d(freqs), acoustic_mask


def assess_phonon_stability(
    modes_or_dynmat_freqs_cm1,
    *,
    member_id="phonons",
    imag_tol_cm1=-5.0,
    n_acoustic=3,
    acoustic_mask=None,
    gamma_index=0,
    scope=None,
    data_category=None,
    hull_distance_ev_per_atom=None,
    hull_tolerance_ev_per_atom=0.0,
    hull_data_category="dft_computed",
) -> StabilityAssessment:
    """Audit signed QE/phonopy frequencies in cm^-1 over the supplied modes.

    Bare arrays represent DFT phonons by convention. Set data_category for a model spectrum.
    At Γ infer at most n_acoustic translations near zero, or supply branch labels.
    At finite q, frequency order alone cannot establish acoustic character. A
    boolean acoustic_mask of shape (nq, nmodes) gives branch-resolved diagnostics.
    With unlabelled bands, optical statistics cover only the identified Γ point.
    Set gamma_index=None for a mesh without Γ, or n_acoustic=0 for optical-only data.
    Finite-q imaginary acoustic modes count against dynamical stability as well.
    Hull distances must be measured for the same member, composition and pressure.
    """
    if isinstance(modes_or_dynmat_freqs_cm1, Mapping):
        source = modes_or_dynmat_freqs_cm1.get("data_category")
        if source is not None and data_category is not None and source != data_category:
            raise ValueError("Conflicting phonon provenance")
        data_category = source if source is not None else data_category
        if modes_or_dynmat_freqs_cm1.get("converged", True) is not True:
            raise ValueError("Unconverged phonons cannot verify stability")
    category = "dft_computed" if data_category is None else data_category
    if category not in VALID_DATA_CATEGORIES or hull_data_category not in VALID_DATA_CATEGORIES:
        raise ValueError("Unknown phonon or hull provenance")
    tol = _finite(imag_tol_cm1, "imag_tol_cm1")
    if tol > 0 or _finite(hull_tolerance_ev_per_atom, "hull tolerance") < 0:
        raise ValueError("Use a nonpositive imaginary threshold and a nonnegative hull tolerance")
    if hull_distance_ev_per_atom is not None and _finite(hull_distance_ev_per_atom, "hull distance") < 0:
        raise ValueError("Hull distance must be nonnegative")
    n_acoustic = _integer(n_acoustic, "n_acoustic", 0)
    freqs, mask = _phonon_arrays(modes_or_dynmat_freqs_cm1, acoustic_mask)
    if gamma_index is not None and _integer(gamma_index, "gamma_index", 0) >= len(freqs):
        raise ValueError("gamma_index outside supplied q points")
    unlabelled_bands = mask is None and n_acoustic and (len(freqs) > 1 or gamma_index is None)
    if mask is None:
        mask = np.zeros_like(freqs, dtype=bool)
        if gamma_index is not None:
            amplitudes = np.abs(freqs[gamma_index])
            nearest = np.argsort(amplitudes, kind="stable")[:n_acoustic]
            mask[gamma_index, nearest[amplitudes[nearest] <= abs(tol)]] = True
    optical = freqs[~mask]
    if unlabelled_bands:
        optical = freqs[gamma_index, ~mask[gamma_index]] if gamma_index is not None else np.empty(0)
    checked = np.ones_like(mask)
    if gamma_index is not None:
        checked[gamma_index] = ~mask[gamma_index]
    scope = scope or ("Γ" if len(freqs) == 1 and gamma_index == 0 else f"{len(freqs)} sampled q points")
    notes = f"{scope}. Classified {optical.size} optical modes at an imaginary threshold of {tol:g} cm^-1."
    if unlabelled_bands:
        if gamma_index is not None:
            notes += " Branch-resolved statistics cover Γ only."
        notes += " All finite-q branches enter the dynamical check."
    result = {
        "member_id": member_id,
        "thermodynamic_stable": None,
        "dynamical_stable": None,
        "min_optical_phonon_cm1": float(optical.min()) if optical.size else None,
        "n_imaginary_optical": None
        if unlabelled_bands and gamma_index is None
        else int(np.count_nonzero(optical < tol)),
        "notes": notes,
    }
    if not checked.any():
        return StabilityAssessment(evidence_level="not_evaluated", **result)
    if category != "dft_computed":
        return StabilityAssessment(evidence_level="model_proxy_only", **result)
    result["dynamical_stable"] = not bool(np.any(freqs[checked] < tol))
    if hull_distance_ev_per_atom is None or hull_data_category != "dft_computed":
        return StabilityAssessment(evidence_level="phonon_verified_dynamic_only", **result)
    result.update(
        hull_distance_ev_per_atom=hull_distance_ev_per_atom,
        thermodynamic_stable=bool(hull_distance_ev_per_atom <= hull_tolerance_ev_per_atom),
    )
    return StabilityAssessment(evidence_level="dft_verified_stability", **result)


def assess_archived_s2_phonons(s2_archive_path: str | Path) -> dict[str, StabilityAssessment]:
    """Recompute S2 Γ evidence from signed mode frequencies and the projected dimensionality."""
    archive = json.loads(Path(s2_archive_path).read_text(encoding="utf-8"))
    result = {}
    for key, section, translations, scope in (
        ("srcuo2", "gamma_dfpt_phonons", 3, "SrCuO2 Γ DFPT"),
        ("la3ni2o7", "gamma_c_axis_fd_phonons", 1, "La3Ni2O7 Γ c-axis finite differences"),
    ):
        block = archive[key][section]
        result[key] = assess_phonon_stability(
            block, member_id=key, scope=scope, n_acoustic=translations, data_category=archive["data_category"]
        )
    return result
