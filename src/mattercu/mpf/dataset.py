"""Specimen-resolved plotting tables and group-preserving provenance for the MPF study."""

from __future__ import annotations

import csv
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import sysconfig

from mattercu.contracts.hashing import file_hash
from mattercu.contracts.mpf import (
    BLIND_FORBIDDEN,
    ROLES,
    TIERS,
    InputTierSpec,
    ObservationLineageRecord,
    SpecimenConditionSpec,
)
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.records import SplitLeakageError

DOI = "10.1038/s41467-026-73083-3"
CHOW = "10.1038/s41586-025-08893-4"
LU = "10.1126/science.abd7726"
MANIFEST = "yan2026_secno_moesm3_manifest.json"
OP_ARCHIVE = "abinitio_secno_op_exp_summary.json"
PARENT_ARCHIVE = "abinitio_smnio2_phy_summary.json"
FILMS = ("OP_SECNO", "OD_SECNO", "PSNO_OP")


def data_location(root=None):
    """Resolve the same share tree in a checkout, normal wheel, or pip --target install."""
    if root is not None:
        return Path(root)
    for path in (
        Path(__file__).resolve().parents[3],
        Path(sysconfig.get_path("data")) / "share/mattercu",
        Path(__file__).resolve().parents[2] / "share/mattercu",
    ):
        if (path / "data/benchmarks" / MANIFEST).is_file():
            return path
    dist = distribution("mattercu")
    for entry in dist.files or ():
        if entry.as_posix().endswith(f"share/mattercu/data/benchmarks/{MANIFEST}"):
            return dist.locate_file(entry).resolve().parents[2]
    raise FileNotFoundError(MANIFEST)


def _inventory(root=None):
    return json.loads((data_location(root) / "data/benchmarks" / MANIFEST).read_text(encoding="utf-8"))


def audit_source_data_directory(data_root: Path | None = None, *, root=None):
    inventory = _inventory(root)
    bundled = data_location(root) / "data/benchmarks"
    workbooks = {Path(r["path"]).name: r["sha256"] for r in inventory["workbooks"]}
    if len(workbooks) != 25 or inventory["full_detector_raw_data_public"] is not False:
        raise ValueError("Invalid MOESM3 plotting table inventory")
    for name, meta in inventory["bundled_csvs"].items():
        path = bundled / name
        if (
            not path.is_file()
            or path.stat().st_size != meta["size_bytes"]
            or file_hash(path) != meta["sha256"]
        ):
            raise ValueError(f"Bundled CSV checksum mismatch: {name}")
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines[1].startswith("# CC BY 4.0 ") or DOI not in lines[0]:
            raise ValueError(f"Missing CSV attribution: {name}")
        comments = [line.split() for line in lines if line.startswith("# MOESM3 ")]
        if not comments or any(workbooks.get(row[2]) != row[4] for row in comments):
            raise ValueError(f"CSV source workbook mismatch: {name}")
        if sum(not line.startswith("#") for line in lines) - 1 != meta["row_count"]:
            raise ValueError(f"CSV row count mismatch: {name}")
    mount = data_root if data_root is not None else os.environ.get("MATTERCU_SECNO_SOURCE_DATA")
    mounted = mount is not None and Path(mount).is_dir()
    if mounted:
        base = Path(mount)
        expected = {r["path"] for r in inventory["workbooks"]}
        actual = {
            p.relative_to(base).as_posix()
            for p in base.rglob("*.xlsx")
            if not p.name.startswith(("~$", "._"))
        }
        if actual != expected:
            raise ValueError(f"Workbook inventory mismatch: {sorted(expected ^ actual)}")
        for row in inventory["workbooks"]:
            path = base / row["path"]
            if path.stat().st_size != row["size_bytes"] or file_hash(path) != row["sha256"]:
                raise ValueError(f"Mounted workbook checksum mismatch: {row['path']}")
    return {
        **inventory,
        "status": "verified_mounted" if mounted else "external_source_data_not_mounted",
        "workbook_count": len(inventory["workbooks"]),
        "bundled_csvs_verified": True,
    }


def _csv_rows(name, root=None):
    """Keep textual identifiers verbatim and decode only numeric CSV columns."""
    with (data_location(root) / "data/benchmarks" / name).open(encoding="utf-8", newline="") as stream:
        return tuple(
            {
                k: v if k in {"panel", "specimen_id", "sheet", "direction"} else float(v)
                for k, v in row.items()
            }
            for row in csv.DictReader(line for line in stream if not line.startswith("#"))
        )


def load_secno_ccby_xas(root=None):
    return _csv_rows("secno_ccby_xas_fig1cd.csv", root)


def load_secno_ccby_rixs_fig1f(root=None):
    return _csv_rows("secno_ccby_rixs_fig1f.csv", root)


def load_secno_ccby_dispersions(root=None):
    return _csv_rows("secno_ccby_dispersions_fig3e.csv", root)


def secno_specimen_catalog():
    common = dict(
        material_family="infinite-layer nickelate",
        independent_carrier_density=None,
        incident_polarization="pi",
        momentum_resolution_inv_ang=0.01,
    )
    secno = dict(
        lattice_a_ang=3.86,
        lattice_c_ang=3.27,
        lattice_reference_doi=CHOW,
        thickness_nm=6.0,
        substrate="NdGaO3(110)",
        capping_layer="1 nm SrTiO3",
        temperature_k=30,
        scattering_angle_deg=150,
        instrument_fwhm_mev=67,
        instrument_resolution_source="TPS 41A1, amorphous carbon elastic FWHM",
    )

    def specimen(sid, **kwargs):
        return SpecimenConditionSpec(specimen_id=sid, **common, **kwargs)

    return {
        "OP_SECNO": specimen(
            "OP_SECNO",
            **secno,
            formula="Sm0.73Eu0.20Ca0.07NiO2",
            nominal_doping_p=0.19,
            dft_background_charge=0.36,
            transport_tc_onset_k=35,
            prior_source_applicability_note="Thickness is for the precursor. Charged SmNiO2 supercell is a computational surrogate. Fig. 1a onset is a separate transport task.",
        ),
        "OD_SECNO": specimen(
            "OD_SECNO",
            **secno,
            formula="Sm0.53Eu0.40Ca0.07NiO2",
            nominal_doping_p=0.31,
            dft_background_charge=None,
            transport_tc_onset_k=None,
            prior_source_applicability_note="Overdoped SECNO, no observed superconducting transition. OP Wannier parameters are a transferred prior.",
        ),
        "PSNO_OP": specimen(
            "PSNO_OP",
            formula="Pr0.8Sr0.2NiO2",
            nominal_doping_p=0.20,
            dft_background_charge=None,
            lattice_a_ang=3.905,
            lattice_c_ang=3.37,
            lattice_reference_doi="10.1103/PhysRevMaterials.4.121801",
            thickness_nm=8,
            substrate="SrTiO3(001)",
            capping_layer="14 nm SrTiO3",
            temperature_k=16,
            scattering_angle_deg=154,
            instrument_fwhm_mev=46,
            instrument_resolution_source="Diamond I21, amorphous carbon elastic FWHM",
            transport_tc_onset_k=9,
            prior_source_applicability_note="Thickness is for the precursor. Pr/Sr film with a different substrate, cap and RIXS instrument. Transport onset from Ren et al.",
        ),
        "Lu2021_NdNiO2": specimen(
            "Lu2021_NdNiO2",
            formula="NdNiO2",
            nominal_doping_p=0,
            dft_background_charge=None,
            lattice_a_ang=3.905,
            lattice_c_ang=3.31,
            lattice_reference_doi=LU,
            thickness_nm=10,
            substrate="SrTiO3(001)",
            capping_layer="SrTiO3, a few unit cells",
            temperature_k=20,
            scattering_angle_deg=154,
            instrument_fwhm_mev=37,
            instrument_resolution_source="Lu et al., I21 carbon tape elastic FWHM",
            transport_tc_onset_k=None,
            prior_source_applicability_note="Undoped Nd film, external bandwidth prior only. The common 0.01 inverse angstrom evaluation bin is a design assumption for this entry.",
        ),
    }


def secno_lineage_manifest(root=None):
    """Index observation IDs. A group spans all products of a specimen's momentum series."""
    inventory = _inventory(root)
    base = data_location(root)
    books = {Path(r["path"]).stem: (r["path"], r["sha256"]) for r in inventory["workbooks"]}
    summary = (MANIFEST, file_hash(base / "data/benchmarks" / MANIFEST))
    credit = {
        "OP_SECNO": "NUS SECNO growth/characterization; TPS 41A1 RIXS",
        "OD_SECNO": "NUS SECNO growth/characterization; TPS 41A1 RIXS",
        "PSNO_OP": "PSNO growth collaborators; Diamond I21 RIXS",
        "Lu2021_NdNiO2": "Lu et al., Science 2021",
    }
    rows = {}

    def add(
        obs,
        film,
        panel,
        source,
        group,
        role,
        detail,
        unit,
        uncertainty,
        minimum=0,
        doi=DOI,
        license_spdx="CC-BY-4.0",
        team=None,
    ):
        path, digest = source
        rows[obs] = ObservationLineageRecord(
            obs,
            doi,
            film,
            film,
            panel,
            path,
            digest,
            group,
            role,
            detail,
            team or credit[film],
            unit,
            uncertainty,
            license_spdx,
            TIERS[minimum],
        )

    op, od, ps = FILMS
    for film in FILMS:
        add(
            f"conditions_{film}",
            film,
            "Methods",
            summary,
            "",
            "known_condition_input",
            "Composition, nominal doping, lattice and instrument settings",
            "mixed",
            "Resolution from carbon; carrier density unmeasured in target table.",
        )
    for obs, filename in (("op_dft", OP_ARCHIVE), ("parent_dft", PARENT_ARCHIVE)):
        path = Path("benchmarks/results") / filename
        add(
            obs,
            op,
            "archived DFT",
            (path.as_posix(), file_hash(base / path)),
            "",
            "known_condition_input",
            "Charged OP surrogate" if obs == "op_dft" else "Parent next-neighbour hopping",
            "eV, meV",
            "Transfer of calculated parameters is a model assumption.",
            license_spdx="BSD-3-Clause",
            team="MatterCU electronic-structure archive",
        )
    add(
        "fig1a_transport",
        op,
        "Fig. 1a",
        books["Figure1a"],
        "OP_transport",
        "measured_observable",
        "Resistivity versus temperature, onset about 35 K; separate transport task",
        "resistivity, K",
        "Approximate transport onset, no RIXS-to-Tc calibration.",
        3,
    )
    for letter, desc in (("c", "TEY L3 and L2 spectrum"), ("d", "Normal-incidence L3 spectrum")):
        add(
            f"fig1{letter}_xas",
            op,
            f"Fig. 1{letter}",
            books[f"Figure1{letter}"],
            "OP_XAS",
            "measured_observable",
            desc,
            "eV, a.u.",
            "No pointwise TEY errors supplied.",
            2,
        )
    for letter, role, desc in (
        ("e", "target_spectrum", "Incident-energy scan"),
        ("f", "target_spectrum", "Resonant loss spectrum after elastic subtraction"),
        ("g", "processed_product", "Integrated magnetic resonant profile"),
        ("h", "processed_product", "Enlarged low-energy view of Fig. 1e"),
    ):
        add(
            f"fig1{letter}_rixs",
            op,
            f"Fig. 1{letter}",
            books[f"Figure1{'e' if letter=='h' else letter}"],
            "OP_resonance_scan",
            role,
            desc,
            "eV, a.u.",
            "Shared incident-energy series; no pointwise errors.",
            3,
        )
    for letter, film, role, detail in (
        ("a", op, "target_spectrum", "Representative spectrum at 90 degrees"),
        ("b", ps, "target_spectrum", "Representative spectrum"),
        ("c", op, "processed_product", "Elastic/background-subtracted waterfalls"),
        ("d", op, "processed_product", "Momentum intensity map"),
        ("e", ps, "processed_product", "Momentum intensity map"),
    ):
        add(
            f"fig2{letter}",
            film,
            f"Fig. 2{letter}",
            books[f"Figure2{letter}"],
            f"{film}_momentum",
            role,
            detail,
            "meV, a.u.",
            "Related fitted maxima and maps share one scan group.",
            3,
        )
    for letter, film in (("a", ps), ("b", op), ("c", ps), ("d", op)):
        add(
            f"fig3{letter}",
            film,
            f"Fig. 3{letter}",
            books[f"Figure3{letter}"],
            f"{film}_momentum",
            "processed_product",
            "Extracted paramagnon component near the zone boundary",
            "meV, a.u.",
            "Peak-normalized fitted component.",
            3,
        )
    for film in FILMS:
        group = f"{film}_momentum"
        add(
            f"fig3e_{film}",
            film,
            "Fig. 3e",
            books["Figure3e"],
            group,
            "derived_fit_parameter",
            "Undamped DHO poles on both momentum paths",
            "meV",
            "Sheet-specific one-sigma fit errors in third column.",
            3,
        )
        add(
            f"damping_{film}",
            film,
            "Supplementary Fig. 6",
            books["Sfig6"],
            group,
            "derived_fit_parameter",
            "Fitted magnetic linewidth 2gamma",
            "meV",
            "Shares momentum spectra with pole estimates.",
            3,
        )
    for film, key in ((op, "op_exchange"), (ps, "psno_exchange")):
        for j in ("j1", "j2"):
            data = inventory["paper_summaries"][key]
            add(
                f"{j}_{film}",
                film,
                "Fig. 3e / Discussion",
                summary,
                f"{film}_momentum",
                "derived_fit_parameter",
                f"{j.upper()} = {data[j+'_mev']} +/- {data[j+'_error_mev']} meV",
                "meV",
                "LSWT fit uncertainty.",
                3,
            )
    for obs, detail in (
        ("paper_spin", "S=1/2 in the published exchange fit"),
        ("paper_zc", "Zc=1.18 in the published exchange fit"),
        ("rare_earth_interpretation", "Assignment of the roughly 0.7 eV excitation to Ni-R hybridization"),
    ):
        group = "OP_resonance_scan" if obs == "rare_earth_interpretation" else f"{op}_momentum"
        add(
            obs,
            op,
            "Fig. 1f / Discussion" if obs == "rare_earth_interpretation" else "Fig. 3e / Discussion",
            summary,
            group,
            "model_assumption",
            detail,
            "eV" if obs == "rare_earth_interpretation" else "1",
            "Published interpretation or fitting convention.",
            3,
        )
    add(
        "empirical_scale",
        op,
        "Issue 22 dd comparator",
        summary,
        "OP_resonance_scan",
        "derived_fit_parameter",
        "Legacy target-calibrated 0.71 dd scale",
        "1",
        "Comparator only.",
        3,
        license_spdx="BSD-3-Clause",
        team="MatterCU",
    )
    add(
        "lu_bandwidth",
        "Lu2021_NdNiO2",
        "Lu et al., Fig. 2 / abstract",
        summary,
        "Lu_Nd_momentum",
        "reused_literature_point",
        "Approximately 200 meV parent NdNiO2 magnetic bandwidth",
        "meV",
        "Summary only; separate cross-material discrepancy required.",
        1,
        doi=LU,
        license_spdx="LicenseRef-literature-summary",
    )
    return rows


def default_input_tiers():
    allowed = ("known_condition_input", "model_assumption")
    stages = (
        allowed,
        (*allowed, "reused_literature_point"),
        (*allowed, "reused_literature_point", "measured_observable"),
        ROLES,
    )
    descriptions = (
        "Archived electronic structure and known conditions",
        "Add independent NdNiO2 bandwidth prior",
        "Add independent specimen XAS",
        "Target-calibrated reconstruction",
    )
    return tuple(
        InputTierSpec(t, i < 3, roles, tuple(r for r in ROLES if r not in roles), desc)
        for i, (t, roles, desc) in enumerate(zip(TIERS, stages, descriptions))
    )


def enforce_tier_anti_leakage(tier_spec, input_obs_ids, target_obs_ids, manifest):
    """Check actual inputs against both role and lineage before extracting fit values."""

    def select(ids):
        try:
            return [manifest[k] for k in ids]
        except KeyError as exc:
            raise ProvenanceViolationError(f"Unregistered observation {exc}") from exc

    inputs, targets = select(input_obs_ids), select(target_obs_ids)
    input_groups = {r.correlated_scan_group for r in inputs} - {""}
    overlap = input_groups.intersection(r.correlated_scan_group for r in targets)
    if overlap or {r.obs_id for r in inputs}.intersection(r.obs_id for r in targets):
        raise SplitLeakageError(f"Fit and held-out observations overlap: {sorted(overlap)}")
    for row in inputs:
        if (
            row.data_role not in tier_spec.allowed_roles
            or row.data_role in tier_spec.forbidden_roles
            or tier_spec.is_blind_prediction
            and row.data_role in BLIND_FORBIDDEN
            or TIERS.index(tier_spec.tier_id) < TIERS.index(row.minimum_input_tier)
        ):
            raise ProvenanceViolationError(
                f"{row.obs_id} ({row.data_role}) is inadmissible in {tier_spec.tier_id}"
            )
