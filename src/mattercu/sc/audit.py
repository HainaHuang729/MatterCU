"""Publication-scoped FP0 audit and literature predictors, available offline."""

from __future__ import annotations

import math
from typing import Any

from mattercu.contracts.sc import DatabaseAuditEntry, DataTier


def _tiers(**observed: DataTier) -> dict[str, DataTier]:
    # An absent cell refers only to the cited release or example collection.
    axes = (
        "experimental_tc",
        "structure",
        "composition_descriptors",
        "band_gap",
        "bands_dos",
        "fermi_surface",
        "magnetic_structure",
        "electron_phonon_spectrum",
        "epc_parameters",
        "calculated_tc",
        "rixs_xas",
        "dmft",
        "benchmark_artifacts",
    )
    return {axis: observed.get(axis, "absent") for axis in axes}


def external_database_audit_matrix() -> tuple[DatabaseAuditEntry, ...]:
    """Eight release-specific comparisons. Counts retain the source's unit of observation."""
    return (
        DatabaseAuditEntry(
            "supercon_stanev2018",
            "SuperCon / Stanev 2018",
            "V. Stanev et al., Machine learning modeling of superconducting critical temperature, "
            "npj Computational Materials 4, 29 (2018).",
            "10.1038/s41524-018-0085-8",
            "Stanev 2018 paper release",
            "https://github.com/vstanev1/Supercon",
            "NOASSERTION",
            {"compositions": "Approximately 16,400 composition/Tc records in the curated study."},
            ("Literature Tc compilation from NIMS SuperCon.", "Composition statistics and random forests."),
            (
                "Classification above/below 10 K and held-out regression scores measure prediction error. "
                "They do not supply experimental uncertainties for individual specimens.",
            ),
            _tiers(experimental_tc="experimental_label", composition_descriptors="derived_descriptor"),
            (
                "Repeated formulas can represent different samples. Pressure, doping optimum, transition "
                "criterion and measurement floor need the primary paper.",
                "Redistribution terms for the upstream experimental compilation need separate review.",
            ),
        ),
        DatabaseAuditEntry(
            "3dsc",
            "3DSC",
            "T. Sommer, R. Willa, J. Schmalian and P. Friederich, 3DSC – a dataset of superconductors "
            "including crystal structures, Scientific Data 10, 816 (2023).",
            "10.1038/s41597-023-02721-y",
            "Figshare collection v1 (2023)",
            "https://figshare.com/collections/3DSC/6914407/1",
            "CC-BY-4.0",
            {
                "mp": "5,759 SuperCon entries matched to 5,773 MP structures.",
                "icsd": "9,150 SuperCon entries matched to 86,490 ICSD structures.",
            },
            (
                "Formula matching, structure selection and synthetic fractional doping.",
                "Reuse of MP electronic metadata and experimental SuperCon labels.",
            ),
            (
                "The composition mismatch and structure-selection criteria describe matching quality. "
                "Regression error in grouped chemical-system validation measures a different quantity.",
            ),
            _tiers(
                experimental_tc="experimental_label",
                structure="derived_descriptor",
                composition_descriptors="derived_descriptor",
                band_gap="derived_descriptor",
            ),
            (
                "MP contains calculated parent structure/electronic metadata. Synthetic doping does not "
                "recompute the electronic structure of the measured sample.",
                "The public ICSD table distributes identifiers. Reconstructing its CIFs requires ICSD access.",
            ),
        ),
        DatabaseAuditEntry(
            "superband",
            "SuperBand",
            "T. Zhang et al., SuperBand: an Electronic-band and Fermi surface structure database of "
            "superconductors, Scientific Data 12, 744 (2025).",
            "",
            "Scientific Data 2025 publication release",
            "https://www.superband.work/",
            "NOASSERTION",
            {
                "materials": "1,362 superconductors and 1,112 non-superconducting entries in the published set."
            },
            ("High-throughput DFT/GGA+U band dispersions, density of states and Fermi surfaces.",),
            (
                "Band energies depend on the functional, U and k mesh. The release supplies no common "
                "experimental band-error interval for every material.",
            ),
            _tiers(
                experimental_tc="experimental_label",
                structure="raw_computed",
                bands_dos="raw_computed",
                fermi_surface="derived_descriptor",
            ),
            (
                "Band calculations use structural matches. Censoring conditions require specimen-level review.",
                "Consult Science Data Bank record terms for the selected artifacts.",
            ),
        ),
        DatabaseAuditEntry(
            "materials_project",
            "Materials Project",
            "A. Jain et al., Commentary: The Materials Project: A materials genome approach to "
            "accelerating materials innovation, APL Materials 1, 011002 (2013).",
            "",
            "Materials Project v2022.10.28, core GGA/GGA+U collection",
            "https://registry.opendata.aws/materials-project/",
            "CC-BY-4.0",
            {
                "scope": "Periodic-crystal materials and calculation tasks. Counts depend on release, "
                "property endpoint and task filters."
            },
            (
                "High-throughput DFT relaxation, energies, spin-polarized electronic structure and band paths.",
            ),
            (
                "Formation-energy discrepancies depend on reference states and correction scheme. "
                "Kohn-Sham band gaps and experimental excitation gaps have different definitions.",
            ),
            _tiers(
                structure="raw_computed",
                bands_dos="raw_computed",
                band_gap="derived_descriptor",
                magnetic_structure="raw_computed",
            ),
            (
                "Computed magnetic order and relaxed structure require matching to the experimental phase.",
                "An MP material ID alone does not identify a pressure, film strain or measured Tc.",
                "This snapshot predates GNoME. Later releases include contributions with separate terms.",
            ),
        ),
        DatabaseAuditEntry(
            "jarvis_dft_epc",
            "JARVIS-DFT / EPC",
            "K. Choudhary and K. F. Garrity, Designing high-TC superconductors with BCS-inspired "
            "screening, density functional theory, and deep-learning, npj Computational Materials 8, 244 (2022).",
            "10.1038/s41524-022-00933-1",
            "JARVIS-SuperconDB, 3D subset of the January 2023 Figshare deposit",
            "https://figshare.com/articles/dataset/JARVIS-SuperconDB/21370572",
            "CC-BY-4.0",
            {
                "screened": "1,736 materials after BCS-inspired prescreening.",
                "epc": "1,058 electron-phonon calculations.",
            },
            ("DFPT electron-phonon calculations, Eliashberg functions and McMillan–Allen–Dynes estimates.",),
            (
                "Held-out model MAE compares predictions with calculated targets. Physical Tc discrepancies "
                "also depend on the Coulomb pseudopotential and phonon/k-point convergence.",
            ),
            _tiers(
                structure="raw_computed",
                composition_descriptors="derived_descriptor",
                electron_phonon_spectrum="raw_computed",
                epc_parameters="derived_descriptor",
                calculated_tc="derived_descriptor",
            ),
            (
                "Conventional phonon-mediated screening selects a subset of the JARVIS materials.",
                "Dataset terms apply independently of the JARVIS tools source license.",
            ),
        ),
        DatabaseAuditEntry(
            "materials_cloud_epc",
            "Materials Cloud Conventional Superconductivity / EPW",
            "M. Bercx et al., Charting the landscape of Bardeen-Cooper-Schrieffer superconductors "
            "in experimentally known compounds, Materials Cloud Archive 2025.39 (2025).",
            "",
            "materialscloud:2025.39 v1",
            "https://archive.materialscloud.org/records/0wv1s-yqg46",
            "CC-BY-4.0",
            {
                "screened": "4,533 nonmagnetic metals with Allen-Dynes screening.",
                "isotropic": "240 dynamically stable structures with isotropic Migdal–Eliashberg results.",
                "anisotropic": "110 of the 240 with anisotropic results.",
            },
            (
                "DFPT, Wannier interpolation of electron-phonon couplings with EPW, "
                "isotropic and anisotropic Migdal–Eliashberg equations.",
            ),
            ("Sensitivity to reciprocal-space sampling and model parameters is evaluated per calculation.",),
            _tiers(
                structure="raw_computed",
                electron_phonon_spectrum="raw_computed",
                epc_parameters="derived_descriptor",
                calculated_tc="derived_descriptor",
            ),
            (
                "Counts refer to successive nested selections. Calculated gaps and transition temperatures "
                "are model outputs. Pair-breaking and unconventional mechanisms require separate assessment.",
            ),
        ),
        DatabaseAuditEntry(
            "magndata_bilbao",
            "MAGNDATA / Bilbao Crystallographic Server",
            "S. V. Gallego et al., MAGNDATA: towards a database of magnetic structures, "
            "parts I and II, Journal of Applied Crystallography 49, 1750–1776 and 1941–1956 (2016).",
            "",
            "2016 commensurate and incommensurate collections",
            "https://cryst.ehu.es/magndata/magndata_download.html",
            "NOASSERTION",
            {"structures": "Approximately 400 published magnetic structures in the 2016 collection."},
            ("Experimental magnetic refinements with standardized magnetic space/superspace groups.",),
            ("Magnetic moments, refinement residuals and uncertainties follow each diffraction study.",),
            _tiers(structure="experimental_label", magnetic_structure="experimental_label"),
            (
                "Magnetic order is a specialist experimental resource. Dynamical exchange, S(q,omega), "
                "RIXS and superconducting sample labels need separate sources.",
            ),
        ),
        DatabaseAuditEntry(
            "many_body_spectroscopy_ecosystems",
            "Quanty / EDRIXS / TRIQS",
            "M. W. Haverkort, J. Phys.: Conf. Ser. 712, 012001 (2016). Y. L. Wang et al., "
            "Comput. Phys. Commun. 243, 151–165 (2019). O. Parcollet et al., "
            "Comput. Phys. Commun. 196, 398–415 (2015).",
            "",
            "Quanty (2016), EDRIXS (2019) and TRIQS (2015) methods and worked examples",
            "https://edrixs.github.io/edrixs/user/examples.html",
            "NOASSERTION",
            {
                "scope": "Per-model examples and reference spectra. No common enumerated multi-material cohort "
                "across the three toolkits."
            },
            ("Quanty and EDRIXS multiplet and core-hole spectroscopy.", "TRIQS impurity and lattice DMFT."),
            (
                "Compare matched Hamiltonians, bases, grids, broadenings and solver residuals in individual "
                "examples. There is no pooled experimental error for the toolkits.",
            ),
            _tiers(
                rixs_xas="software_capable_not_generated",
                dmft="software_capable_not_generated",
                benchmark_artifacts="raw_computed",
            ),
            (
                "Raw artifacts are example-specific. Capability cells refer to a prospective matched cohort.",
                "Quanty (https://quanty.org/) and TRIQS (https://triqs.github.io/triqs/) have independent "
                "software and example-data terms.",
            ),
        ),
    )


def literature_baseline_catalog() -> tuple[dict[str, Any], ...]:
    """Machine-readable comparator definitions. Evaluator names resolve in this module."""
    entries = (
        dict(
            baseline_id="pavarini_prl_2001",
            citation="E. Pavarini et al., Phys. Rev. Lett. 87, 047003 (2001).",
            doi="",
            url="https://arxiv.org/abs/cond-mat/0012051",
            evaluator="evaluate_pavarini_baseline",
            inputs=["t1_ev", "t2_ev", "d_apical_ang"],
            definition="Report |t2|/(|t1|+2|t2|), |t2/t1| and the available apical O distance.",
            scope="Hopping-range proxies for the published axial-orbital trend across hole-doped "
            "cuprates. The two ratios contain the same hopping information.",
        ),
        dict(
            baseline_id="kowalski_pnas_2021",
            citation="N. Kowalski et al., Oxygen hole content, charge-transfer gap, covalency, "
            "and cuprate superconductivity, PNAS 118, e2106476118 (2021).",
            doi="",
            url="https://pmc.ncbi.nlm.nih.gov/articles/PMC8501840/",
            evaluator="evaluate_kowalski_baseline",
            inputs=["delta_ct_ev", "oxygen_hole_np"],
            definition="Report the charge-transfer gap (eV) and hole occupancy per planar oxygen orbital.",
            scope="Three-band cuprate comparison. A bare p–d level offset or the total ligand-hole "
            "count of a cluster requires a separate mapping to these observables.",
        ),
        dict(
            baseline_id="imada_prx_2023",
            citation="M. T. Schmid, J.-B. Morée, R. Kaneko, Y. Yamaji and M. Imada, "
            "Phys. Rev. X 13, 041036 (2023).",
            doi="10.1103/PhysRevX.13.041036",
            url="https://doi.org/10.1103/PhysRevX.13.041036",
            evaluator="evaluate_imada_baseline",
            inputs=["u_ev", "t1_ev"],
            definition="Report U/|t1| in the same screened single-band Hamiltonian.",
            scope="Comparison among hole-doped cuprates in a Cu–O antibonding basis. Screening "
            "convention and bandwidth must accompany cross-material comparisons.",
        ),
    )
    return tuple(dict(classification="non_original_literature_baseline", **entry) for entry in entries)


def _finite(value: float, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _hopping_scale(t1_ev: float) -> float:
    scale = abs(_finite(t1_ev, "t1_ev"))
    if scale == 0:
        raise ValueError("A hopping baseline requires nonzero |t1|")
    return scale


def evaluate_pavarini_baseline(t1_ev: float, t2_ev: float, d_apical_ang: float | None = None) -> dict:
    """Two hopping-only summaries and an optional measured or structural apical distance."""
    t1, t2 = _hopping_scale(t1_ev), abs(_finite(t2_ev, "t2_ev"))
    if d_apical_ang is not None and _finite(d_apical_ang, "d_apical_ang") <= 0:
        raise ValueError("An apical bond length must be positive")
    return {"r": t2 / (t1 + 2 * t2), "abs_t2_over_t1": t2 / t1, "d_apical_ang": d_apical_ang}


def evaluate_kowalski_baseline(delta_ct_ev: float, oxygen_hole_np: float) -> dict:
    gap, holes = _finite(delta_ct_ev, "delta_ct_ev"), _finite(oxygen_hole_np, "oxygen_hole_np")
    if gap < 0 or not 0 <= holes <= 2:
        raise ValueError("Expected a nonnegative charge-transfer gap and 0–2 holes per oxygen orbital")
    return {"delta_ct_ev": gap, "oxygen_hole_np": holes}


def evaluate_imada_baseline(u_ev: float, t1_ev: float) -> dict:
    u = _finite(u_ev, "u_ev")
    if u < 0:
        raise ValueError("The screened repulsive interaction must be nonnegative")
    return {"u_over_abs_t1": u / _hopping_scale(t1_ev)}
