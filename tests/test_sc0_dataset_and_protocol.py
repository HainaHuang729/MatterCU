"""SC-A scientific contracts, pilot evidence, preregistration and FP0/FP1 catalog."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from importlib.util import resolve_name
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import mattercu as mc
from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.records import SplitLeakageError

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/mattercu"
MEASURED = {
    "lsco_opt_x015_0gpa": (38, 1, "midpoint"),
    "slco_x010_0gpa": (43, 1.5, "onset"),
    "nd08sr02nio2_film_0gpa": (11, 3, "midpoint"),
    "pr08sr02nio2_film_0gpa": (10, 2.5, "midpoint"),
    "la3ni2o7_fmmm_i4mmm_20gpa": (80, 3, "onset"),
    "la4ni3o10_hp_69gpa": (30, 2, "onset"),
}
CENSORED = {
    "la2cuo4_parent_0gpa": 4.2,
    "srcuo2_parent_0gpa": 4.2,
    "ndnio2_parent_0gpa": 2,
    "prnio2_parent_0gpa": 2,
    "smnio2_parent_0gpa": 2,
    "la3ni2o7_amam_0gpa": 1.8,
    "la4ni3o10_ambient_0gpa": 2,
    "alpha_fe2o3_control_0gpa": 4.2,
    "eual4_cdw_control_0gpa": 1.8,
}
VIRTUAL = "srcuo2_virtual_strain_m1pct"
DISCOVERY_PARENTS = {"La2CuO4", "NdNiO2", "SmNiO2", "La3Ni2O7", "alpha-Fe2O3"}
HOLDOUT_PARENTS = {"SrCuO2", "PrNiO2", "La4Ni3O10", "EuAl4"}
CAPACITY = {
    "composition": 145,
    "crystal_structure": 40,
    "electronic_structure": 60,
    "magnetism_spin": 40,
    "correlated_many_body": 40,
    "rixs_spectroscopy": 80,
    "other_spectroscopy": 60,
    "lattice_epc": 40,
    "finite_temp_pairing": 40,
    "dimensionless": 50,
}
FEATURES = {
    "composition": "comp_en_mean comp_en_std comp_valence_e_mean comp_covalent_r_mean comp_tm_o_ratio comp_tm_formal_valence",
    "crystal_structure": "struct_d_tm_o_ab_ang struct_a_plane_ang struct_d_interlayer_ang struct_d_apical_o_ang "
    "struct_tm_o_tm_angle_deg struct_b_over_a struct_c_over_a struct_tm_coord_num",
    "electronic_structure": "elec_t1_ev elec_t2_ev elec_t3_ev elec_t2_over_t1_pavarini elec_t_perp_ev "
    "elec_delta_eg_ev elec_u_lr_hp_ev elec_d_bandwidth_ev",
    "magnetism_spin": "mag_j1_mev mag_j2_mev mag_j_perp_mev mag_j2_over_j1 mag_zb_magnon_mev mag_bandwidth_mev mag_lswt_norm_sqw_weight",
    "correlated_many_body": "corr_u_dd_ev corr_jh_ev corr_delta_ct_ev corr_ligand_hole_nl corr_metal_dhole_nd corr_covalency_ratio",
    "rixs_spectroscopy": "rixs_dd_peak_ev rixs_dd_weight_frac rixs_ct_onset_ev rixs_ct_weight_frac "
    "rixs_dd_to_ct_weight_ratio rixs_pol_dichroism_ratio rixs_dd_first_moment_ev",
    "other_spectroscopy": "spec_xas_l3_centroid_ev spec_xas_satellite_frac spec_ins_zb_kinematic_ratio",
    "lattice_epc": "lat_gamma_min_optical_cm1 epc_lambda_ep epc_omega_log_k",
    "finite_temp_pairing": "pair_chi_dwave_300k pair_lambda_leading_300k",
    "dimensionless": "dim_u_over_w dim_delta_ct_over_u dim_abs_t2_over_t1 dim_j1_over_abs_t1",
}


def _imports(path):
    package = ".".join(path.parent.relative_to(ROOT / "src").parts)
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            if module == "mattercu" or node.module is None:
                yield from (f"{module}.{alias.name}" for alias in node.names)
            else:
                yield module


def test_layer_boundaries_and_lazy_public_api():
    allowed_contracts = {
        "mattercu.constants",
        "mattercu.contracts.hashing",
        "mattercu.contracts.records",
        "mattercu.contracts.prediction_config",
    }
    for module in _imports(PACKAGE / "contracts/sc.py"):
        assert module.split(".")[0] in sys.stdlib_module_names or module in allowed_contracts
    lower = {
        "sc",
        "constants",
        "contracts",
        "structure",
        "electronic",
        "hamiltonian",
        "quantum",
        "correlated",
        "spectroscopy",
        "rixs",
        "discovery",
        "workflows",
    }
    for path in (PACKAGE / "sc").rglob("*.py"):
        for module in _imports(path):
            if module.startswith("mattercu."):
                assert module.split(".")[1] in lower, (path, module)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import mattercu
assert "sc" in dir(mattercu) and "TcMeasurement" in mattercu.__all__
heavy = {"sc", "quantum", "correlated", "spectroscopy", "workflows", "cli"}
assert all("mattercu." + package not in sys.modules for package in heavy)
assert "numpy" not in sys.modules
sc = mattercu.sc
assert not any(name.startswith("mattercu.sc.") for name in sys.modules)
assert "mattercu.contracts.sc" not in sys.modules
from mattercu import contracts
assert "sc" in dir(contracts)
for name in sc.__all__:
    assert getattr(sc, name) is getattr(mattercu, name)
    if isinstance(getattr(sc, name), type) and name not in {"FingerprintRegistry", "FingerprintFactory"}:
        assert getattr(contracts, name) is getattr(contracts.sc, name) is getattr(sc, name)
assert all("mattercu." + package not in sys.modules for package in heavy - {"sc"})
""",
        ],
        check=True,
    )


@pytest.fixture(scope="module")
def rows():
    return mc.pilot_condition_dataset()


@pytest.fixture(scope="module")
def registry():
    return mc.default_fingerprint_registry()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tc_status="unknown", tc_value_k=0),
        dict(tc_status="unknown", tc_definition="onset"),
        dict(tc_status="no_sc_observed", tc_value_k=0, measurement_floor_k=4.2),
        dict(tc_status="no_sc_observed"),
        dict(tc_status="no_sc_observed", measurement_floor_k=0),
        dict(tc_status="no_sc_observed", measurement_floor_k=-2),
        dict(tc_status="no_sc_observed", measurement_floor_k=float("inf")),
        dict(tc_status="no_sc_observed", measurement_floor_k=2, tc_definition="midpoint"),
        dict(tc_status="measured_sc", tc_definition="onset"),
        dict(tc_status="measured_sc", tc_value_k=0, tc_definition="onset"),
        dict(tc_status="measured_sc", tc_value_k=float("nan"), tc_definition="onset"),
        dict(tc_status="measured_sc", tc_value_k=10),
        dict(tc_status="measured_sc", tc_value_k=10, tc_definition="upper_bound_censored"),
        dict(tc_status="measured_sc", tc_value_k=10, tc_definition="onset", tc_uncertainty_k=-1),
        dict(tc_status="unknown", pairing_scale_k=-1),
        dict(tc_status="unknown", pairing_scale_k=float("nan")),
        dict(tc_status="unknown", is_optimal_doping_tc_max=True),
        dict(tc_status="negative"),
    ],
)
def test_tc_invariants(kwargs):
    with pytest.raises(ValueError):
        mc.TcMeasurement(**kwargs)


def test_pilot_conditions_and_specimen_provenance(rows):
    by_id = {r.condition_id: r for r in rows}
    assert len(rows) == len(by_id) == 16
    assert {
        uid for uid, r in by_id.items() if r.is_experimental_condition
    } == MEASURED.keys() | CENSORED.keys()
    assert {
        r.parent_compound for r in rows if r.is_experimental_condition
    } == DISCOVERY_PARENTS | HOLDOUT_PARENTS
    assert len({r.parent_compound for r in rows}) == 9
    assert Counter(r.tc.tc_status for r in rows) == {"measured_sc": 6, "no_sc_observed": 9, "unknown": 1}
    manifests = {m.source_id: m for m in mc.default_source_manifests()}
    for uid, row in by_id.items():
        assert set(row.source_ids) <= manifests.keys()
        assert row.structure_ref in {manifests[s].local_path for s in row.source_ids}
        assert row.to_dict()["tc"] == row.tc.to_dict()
        assert json.loads(json.dumps(row.to_dict(), allow_nan=False)) == row.to_dict()
        if uid in MEASURED:
            assert (row.tc.tc_value_k, row.tc.tc_uncertainty_k, row.tc.tc_definition) == MEASURED[uid]
            assert row.tc.tc_status == "measured_sc"
            assert any(
                manifests[s].url.startswith("https://") and manifests[s].access_mode == "public_metadata_only"
                for s in row.source_ids
            )
        elif uid in CENSORED:
            assert (row.tc.tc_status, row.tc.tc_value_k, row.tc.measurement_floor_k) == (
                "no_sc_observed",
                None,
                CENSORED[uid],
            )
    assert [r.condition_id for r in rows if r.tc.is_optimal_doping_tc_max] == ["lsco_opt_x015_0gpa"]
    slco = by_id["slco_x010_0gpa"]
    assert slco.formula == "Sr0.9La0.1CuO2" and slco.doping_level == 0.10
    assert all(token in slco.stoichiometry_note for token in ("x=0.10", "x=0.25", "Sr3LaCu4O8"))
    assert "parent" in by_id["lsco_opt_x015_0gpa"].proxy_structure_note
    for uid in ("nd08sr02nio2_film_0gpa", "pr08sr02nio2_film_0gpa"):
        assert by_id[uid].sample_form == "thin_film" and "STO" in by_id[uid].proxy_structure_note
    for prefix, pressures, layers in (("la3ni2o7", {0, 20}, 2), ("la4ni3o10", {0, 69}, 3)):
        pair = [r for r in rows if r.condition_id.startswith(prefix)]
        assert {r.pressure_gpa for r in pair} == pressures and {r.n_layers for r in pair} == {layers}
        assert len({r.formula for r in pair}) == 1 and len({r.actual_phase for r in pair}) == 2
        assert all(r.proxy_structure_note for r in pair)
    virtual = by_id[VIRTUAL]
    assert (virtual.is_experimental_condition, virtual.sample_form, virtual.epitaxial_strain_pct) == (
        False,
        "computational_cell",
        -1,
    )
    assert virtual.tc.tc_value_k is None and "virtual" in virtual.tc.notes.lower()
    with pytest.raises(ValueError, match="virtual"):
        replace(virtual, tc=by_id["lsco_opt_x015_0gpa"].tc)
    assert mc.TcMeasurement("unknown", pairing_scale_k=12).tc_value_k is None
    for edit in (
        dict(pressure_gpa=-5.1),
        dict(pressure_gpa=float("nan")),
        dict(source_ids=()),
        dict(n_layers=0),
        dict(n_layers=True),
        dict(sample_form="unknown"),
    ):
        with pytest.raises(ValueError):
            replace(virtual, **edit)


def test_manifests_pin_all_bundled_inputs_and_detect_corrupt_or_missing_bytes(tmp_path):
    manifests = mc.default_source_manifests(ROOT)
    bundled = {m.local_path: m for m in manifests if m.access_mode.startswith("bundled_")}
    expected = {str(f.relative_to(ROOT)) for f in (ROOT / "data/structures").glob("*.cif")} | {
        "data/electronic/ndnio2_wannier90_hr.dat",
        "data/electronic/ndnio2_tb2j_exchange.out",
        *(
            f"benchmarks/results/{name}_summary.json"
            for name in (
                "abinitio_s2_closure",
                "abinitio_ndnio2_chpc",
                "abinitio_la3ni2o7_phy",
                "abinitio_srcuo2_phy",
                "s8_materials_discovery",
            )
        ),
    }
    assert len(bundled) == 18 and bundled.keys() == expected
    report = mc.verify_source_manifests(manifests, ROOT)
    assert report["all_verified"] and report["errors"] == {}
    assert report["verified_files"] == {
        m.source_id: sha256((ROOT / path).read_bytes()).hexdigest() for path, m in bundled.items()
    }
    assert all(
        report["verified_files"][m.source_id] == m.sha256 and m.redistribution_allowed
        for m in bundled.values()
    )
    assert {
        "supercon_stanev2018",
        "3dsc_mp",
        "materials_project",
        "jarvis_dft_epc",
        "materials_cloud_epc",
    } <= set(report["metadata_only"])
    cif = bundled["data/structures/SLCO.cif"]
    copied = tmp_path / cif.local_path
    copied.parent.mkdir(parents=True)
    copied.write_bytes((ROOT / cif.local_path).read_bytes() + b"\n")
    report = mc.verify_source_manifests([cif, bundled["data/structures/PrNiO2.cif"]], tmp_path)
    assert not report["all_verified"] and len(report["errors"]) == 2
    assert "mismatch" in report["errors"][cif.source_id]
    assert not mc.verify_source_manifests([cif, cif])["all_verified"]


def test_installed_data_layout_and_explicit_root(tmp_path, monkeypatch):
    from mattercu.sc import dataset

    checkout = mc.default_source_manifests()
    for source in checkout:
        if source.access_mode.startswith("bundled_"):
            section = "structures" if source.access_mode == "bundled_cif" else "spectral"
            directory = tmp_path / "share/mattercu" / section
            directory.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / source.local_path, directory / Path(source.local_path).name)
    monkeypatch.setattr(dataset, "_ROOT", tmp_path / "installed/python")
    monkeypatch.setattr(dataset.sysconfig, "get_path", lambda name: str(tmp_path))
    assert mc.default_source_manifests() == checkout
    assert len(mc.verify_source_manifests(checkout)["verified_files"]) == 18
    empty = tmp_path / "empty"
    report = mc.verify_source_manifests(mc.default_source_manifests(empty), empty)
    assert not report["all_verified"] and len(report["errors"]) == 18


def test_external_manifest_checks_permissions_and_bytes_without_copying(tmp_path):
    raw = tmp_path / "licensed.dat"
    raw.write_bytes(b"licensed specimen data")
    path = tmp_path / "manifest.json"
    local = mc.DatasetSourceManifest(
        "local",
        "licensed sample",
        "Depositor",
        "",
        "",
        "1",
        "LicenseRef-Private",
        False,
        "local_path_only",
        raw.name,
        sha256(raw.read_bytes()).hexdigest(),
    )
    path.write_text(json.dumps(local.to_dict()))
    assert mc.import_external_manifest(path) == local
    assert set(tmp_path.iterdir()) == {path, raw}
    for edits in (
        dict(access_mode="bundled_summary"),
        dict(license_spdx=" "),
        dict(sha256="g" * 64),
        dict(sha256="0" * 64),
        dict(sha256=None),
        dict(redistribution_allowed="true"),
    ):
        path.write_text(json.dumps(dict(local.to_dict(), **edits)))
        with pytest.raises(ValueError):
            mc.import_external_manifest(path)
    with pytest.raises(ValueError):
        replace(local, access_mode="bundled_cif", redistribution_allowed=True, local_path="../escape.cif")
    public = replace(local, access_mode="public_metadata_only", local_path=None, sha256=None)
    path.write_text(json.dumps(public.to_dict()))
    assert mc.import_external_manifest(path) == public


def test_frozen_split_and_independent_parent_folds(rows):
    protocol = mc.build_frozen_split_protocol(rows)
    mc.validate_split_protocol(rows, protocol)
    assert protocol == mc.build_frozen_split_protocol(reversed(rows))
    fields = protocol.to_dict()
    assert fields.pop("protocol_sha256") == canonical_hash(fields)
    assert protocol.split_group_keys == ("parent_compound",)
    assert protocol.excluded_virtual_condition_ids == (VIRTUAL,)
    assert len(protocol.discovery_condition_ids) == 8 and len(protocol.holdout_condition_ids) == 7
    by_id = {r.condition_id: r for r in rows}
    for ids, expected in (
        (protocol.discovery_condition_ids, DISCOVERY_PARENTS),
        (protocol.holdout_condition_ids, HOLDOUT_PARENTS),
    ):
        assert {by_id[uid].parent_compound for uid in ids} == expected
        assert VIRTUAL not in ids
        for family in ("cuprate", "nickelate"):
            assert {by_id[uid].tc.tc_status for uid in ids if by_id[uid].material_family == family} == {
                "measured_sc",
                "no_sc_observed",
            }
    assert set(protocol.within_family_folds) == {"nickelate"}
    folds = protocol.within_family_folds["nickelate"]
    assert len(folds) == 3
    for fold in folds:
        (parent,) = {by_id[uid].parent_compound for uid in fold}
        assert set(fold) == {
            r.condition_id for r in rows if r.parent_compound == parent and r.is_experimental_condition
        }
    assert {uid for fold in folds for uid in fold} <= set(protocol.discovery_condition_ids)
    assert {uid for ids in protocol.cross_family_holdouts.values() for uid in ids} == set(
        protocol.holdout_condition_ids
    )
    for family, ids in protocol.cross_family_holdouts.items():
        assert all(by_id[uid].material_family == family for uid in ids)
    with pytest.raises(TypeError):
        protocol.cross_family_holdouts["cuprate"] = (VIRTUAL,)


def test_split_rejects_leaks_missing_duplicates_and_corrupt_hash(rows):
    protocol = mc.build_frozen_split_protocol(rows)
    discovery, holdout = protocol.discovery_condition_ids, protocol.holdout_condition_ids
    parent_member = "lsco_opt_x015_0gpa"
    for edits in (
        dict(
            discovery_condition_ids=(),
        ),
        dict(discovery_condition_ids=discovery + holdout[:1]),
        dict(discovery_condition_ids=discovery + discovery[:1]),
        dict(discovery_condition_ids=discovery + (VIRTUAL,)),
        dict(
            discovery_condition_ids=tuple(uid for uid in discovery if uid != parent_member),
            holdout_condition_ids=holdout + (parent_member,),
        ),
        dict(excluded_virtual_condition_ids=(), holdout_condition_ids=holdout + (VIRTUAL,)),
        dict(holdout_condition_ids=holdout[:-1]),
        dict(holdout_condition_ids=holdout + ("invented",)),
        dict(within_family_folds={"nickelate": (holdout,)}),
        dict(cross_family_holdouts={"cuprate": (VIRTUAL,)}),
        dict(protocol_sha256="0" * 64),
        dict(split_group_keys=("formula",)),
        dict(preregistered_rules=("Changed",)),
    ):
        with pytest.raises(SplitLeakageError):
            mc.validate_split_protocol(rows, replace(protocol, **edits))
    for wrong_rows in ((*rows, rows[0]), rows[:-1]):
        with pytest.raises(SplitLeakageError):
            mc.validate_split_protocol(wrong_rows, protocol)
        with pytest.raises(SplitLeakageError):
            mc.build_frozen_split_protocol(wrong_rows)
    changed_labels = [replace(row, tc=mc.TcMeasurement("unknown")) for row in rows]
    assert mc.build_frozen_split_protocol(changed_labels) == protocol


def test_external_audit_distinguishes_property_coverage_and_software():
    entries = {e.database_id: e for e in mc.external_database_audit_matrix()}
    assert entries.keys() == {
        "supercon_stanev2018",
        "3dsc",
        "superband",
        "materials_project",
        "jarvis_dft_epc",
        "materials_cloud_epc",
        "magndata_bilbao",
        "many_body_spectroscopy_ecosystems",
    }
    assert {e.doi for e in entries.values() if e.doi} == {
        "10.1038/s41524-018-0085-8",
        "10.1038/s41597-023-02721-y",
        "10.1038/s41524-022-00933-1",
    }
    for e in entries.values():
        assert e.version and e.license_spdx and e.download_url.startswith("https://")
        assert e.sample_counts and e.error_definitions and e.known_gaps_and_caveats
        assert e.data_tiers_present.keys() == entries["3dsc"].data_tiers_present.keys()
        assert e.to_dict() == json.loads(json.dumps(e.to_dict(), allow_nan=False))
    assert entries["supercon_stanev2018"].data_tiers_present["experimental_tc"] == "experimental_label"
    assert entries["3dsc"].data_tiers_present["structure"] == "derived_descriptor"
    assert entries["3dsc"].data_tiers_present["band_gap"] == "derived_descriptor"
    assert entries["3dsc"].data_tiers_present["bands_dos"] == "absent"
    for uid in ("3dsc", "jarvis_dft_epc", "materials_cloud_epc"):
        assert entries[uid].license_spdx == "CC-BY-4.0"
    assert entries["superband"].data_tiers_present["bands_dos"] == "raw_computed"
    assert entries["magndata_bilbao"].data_tiers_present["magnetic_structure"] == "experimental_label"
    for uid in ("jarvis_dft_epc", "materials_cloud_epc"):
        assert entries[uid].data_tiers_present["experimental_tc"] == "absent"
        assert entries[uid].data_tiers_present["electron_phonon_spectrum"] == "raw_computed"
    specialist = entries["many_body_spectroscopy_ecosystems"].data_tiers_present
    assert specialist["dmft"] == specialist["rixs_xas"] == "software_capable_not_generated"
    assert specialist["benchmark_artifacts"] == "raw_computed"


def test_literature_baselines_reproduce_predictors_and_reject_invalid_inputs():
    catalog = {entry["baseline_id"]: entry for entry in mc.literature_baseline_catalog()}
    assert catalog.keys() == {"pavarini_prl_2001", "kowalski_pnas_2021", "imada_prx_2023"}
    for entry in catalog.values():
        assert entry["classification"] == "non_original_literature_baseline"
        assert callable(getattr(mc.sc, entry["evaluator"]))
    assert catalog["imada_prx_2023"]["doi"] == "10.1103/PhysRevX.13.041036"
    assert mc.evaluate_pavarini_baseline(-0.4, 0.1, 2.4) == pytest.approx(
        {"r": 1 / 6, "abs_t2_over_t1": 0.25, "d_apical_ang": 2.4}
    )
    assert mc.evaluate_pavarini_baseline(-0.4, 0)["d_apical_ang"] is None
    assert mc.evaluate_kowalski_baseline(2.8, 0.22) == {"delta_ct_ev": 2.8, "oxygen_hole_np": 0.22}
    assert mc.evaluate_imada_baseline(3.2, -0.4) == {"u_over_abs_t1": 8}
    for fn, args in (
        (mc.evaluate_pavarini_baseline, (0, 0.4)),
        (mc.evaluate_imada_baseline, (4, 0)),
        (mc.evaluate_pavarini_baseline, (1, 0.2, -1)),
        (mc.evaluate_kowalski_baseline, (3, float("nan"))),
    ):
        with pytest.raises(ValueError):
            fn(*args)


def test_versioned_descriptor_inventory_and_cost_order(registry):
    assert registry.CATALOG_VERSION == mc.CATALOG_VERSION == "mattercu.sc.catalog.v1"
    assert mc.DESIGN_CAPACITY_BLUEPRINT == dict(
        category_counts=CAPACITY, total=sum(CAPACITY.values()), is_forced_training_dim=False
    )
    assert sum(CAPACITY.values()) == 595 and len(registry) == 54
    for category, expected in FEATURES.items():
        assert {s.feature_id for s in registry.values() if s.category == category} == set(expected.split())
    for tier in ("L0", "L1", "L2", "L3"):
        ordered = registry.resolve_execution_order(max_cost_level=tier)
        seen = set()
        assert [s.cost_level for s in ordered] == sorted(s.cost_level for s in ordered)
        for spec in ordered:
            assert spec.cost_level <= tier and spec.feature_id not in seen
            assert set(spec.dependencies) <= seen and spec.leakage_checked
            assert (
                (spec.required_inputs or spec.dependencies)
                and spec.physical_meaning
                and spec.applicability_domain
            )
            assert spec.convergence_threshold
            seen.add(spec.feature_id)
        assert seen == {s.feature_id for s in registry.values() if s.cost_level <= tier}
    planned = {uid for uid in registry if uid.startswith(("epc_", "pair_"))}
    assert len(planned) == 4 and planned == {s.feature_id for s in registry.values() if s.status == "planned"}
    assert all(
        registry[uid].data_origin_kind == "planned_external" and registry[uid].cost_level == "L3"
        for uid in planned
    )
    assert all(registry[uid].temperature_k == 300.0 for uid in planned if uid.startswith("pair_"))
    assert registry["lat_gamma_min_optical_cm1"].status == "verified"
    ids = [s.feature_id for s in registry.resolve_execution_order(["epc_omega_log_k"])]
    assert ids == ["epc_lambda_ep", "epc_omega_log_k"]
    assert registry.resolve_execution_order(["epc_omega_log_k"], "L2") == ()


@pytest.mark.parametrize(
    "marker",
    [
        "T/Tc",
        "t_over_tc",
        "tc_normalized",
        "target_fitted",
        "FITTED_TO_TC",
        "superconducting_gap_target",
        "use_experimental_tc",
        "T / T_c",
    ],
)
def test_descriptor_target_leakage_is_rejected_in_all_predictor_fields(registry, marker):
    spec = registry["comp_en_mean"]
    for field in ("feature_id", "definition", "normalization", "required_inputs", "dependencies"):
        value = (marker,) if field in ("required_inputs", "dependencies") else marker
        with pytest.raises(ProvenanceViolationError):
            replace(spec, **{field: value})


def test_dependency_graph_failure_modes(registry):
    root = registry["comp_en_mean"]
    with pytest.raises(ProvenanceViolationError):
        replace(root, leakage_checked=False)
    with pytest.raises(ProvenanceViolationError):
        replace(root, required_inputs=("tc_value_k",))
    for invalid in (None, 0, -2, float("inf")):
        with pytest.raises(ValueError):
            replace(registry["pair_chi_dwave_300k"], temperature_k=invalid)
    with pytest.raises(ValueError, match="Duplicate"):
        mc.FingerprintRegistry([root, root])
    with pytest.raises(KeyError):
        registry.resolve_execution_order(["new_feature"])
    with pytest.raises(ValueError, match="cost level"):
        registry.resolve_execution_order(max_cost_level="L7")
    child = replace(root, feature_id="child", dependencies=(root.feature_id,))
    for inputs, message in (
        ([child], "Unknown dependency"),
        ([child, replace(root, dependencies=("child",))], "cycle"),
        ([child, replace(root, cost_level="L2")], "cost level"),
    ):
        with pytest.raises(ValueError, match=message):
            mc.FingerprintRegistry(inputs).resolve_execution_order()
    grandchild = replace(child, feature_id="grandchild", dependencies=("child",), cost_level="L1")
    ordered = mc.FingerprintRegistry([grandchild, child, root]).resolve_execution_order(["grandchild"])
    assert ordered == (root, child, grandchild)


def _feature(**edits):
    values = dict(
        condition_id="srcuo2_parent_0gpa",
        feature_id="example",
        value=None,
        unit="eV",
        definition="Benchmark input",
        method="archived",
        model_class="cluster",
        provenance="fixture",
        uncertainty=None,
        error_budget=dict(
            numerical_discretization=None,
            parameter=None,
            physical_model="finite basis",
            experimental_sample=None,
        ),
        applicability_status="missing_upstream",
        condition_summary="infinite layer, ambient",
        missing_reason="missing input archive",
    )
    return mc.FeatureRecord(**(values | edits))


def test_feature_hashes_missing_and_finite_value_guards():
    missing = _feature()
    payload = missing.to_dict()
    assert payload["value"] is None and len(payload.pop("record_sha256")) == 64
    assert missing.record_sha256 == canonical_hash(payload)
    for edit in (
        dict(applicability_status="applicable"),
        dict(missing_reason=" "),
        dict(missing_reason=None),
        dict(value=0.0),
        dict(value=[1, 2]),
        dict(error_budget={}),
        dict(raw_artifact_sha256="invalid"),
    ):
        with pytest.raises(ValueError):
            _feature(**edit)
    for value in (float("nan"), float("inf"), [0.1, -float("inf")], [float("nan")], []):
        with pytest.raises(ValueError):
            _feature(value=value, applicability_status="applicable", missing_reason=None)
    values = [0.0, 1.25]
    observed = _feature(value=values, applicability_status="applicable", missing_reason=None)
    assert observed.record_sha256 == _feature(**observed.to_dict()).record_sha256
    assert (
        replace(observed, provenance="independent", record_sha256="").record_sha256 != observed.record_sha256
    )
    with pytest.raises(ValueError, match="record_sha256"):
        replace(observed, value=0)
    values[0] = 9
    assert observed.value == [0.0, 1.25]
    with pytest.raises(TypeError):
        observed.value.append(9)
    with pytest.raises(TypeError):
        observed.error_budget["parameter"] = 0
    with pytest.raises(FrozenInstanceError):
        observed.method = "changed"
    assert missing.record_sha256 != observed.record_sha256


def test_batch_and_benchmark_contracts_are_json_clean_and_hash_bound():
    record = _feature(applicability_status="unconverged", missing_reason="failed residual tolerance")
    batch = mc.FingerprintBatchResult(
        "run",
        mc.CATALOG_VERSION,
        (record.condition_id,),
        (record,),
        {"computed": 0},
        {"causes": ["residual"]},
        {"core_hours": 0.1},
    )
    payload = batch.to_dict()
    assert payload.pop("batch_sha256") == canonical_hash(payload)
    assert payload["records"] == [record.to_dict()]
    payload["missing_diagnostics"]["causes"].append("external edit")
    assert batch.missing_diagnostics["causes"] == ["residual"]
    for edit in (
        dict(records=(record, record)),
        dict(condition_ids=("wrong",)),
        dict(batch_sha256="0" * 64),
        dict(resource_accounting={"wall": float("nan")}),
    ):
        with pytest.raises(ValueError):
            replace(batch, **edit)
    benchmark = mc.BenchmarkComparisonRecord(
        "example",
        "electronic",
        "pilot",
        "Wannier",
        "DFT",
        "fixture",
        {"t1": 0.4},
        {"t1": 0.41},
        "absolute difference in eV",
        0.01,
        0.02,
        "passed",
        {"parameter": "gauge matched"},
        (),
    )
    assert benchmark.to_dict()["mattercu_value"] == {"t1": 0.4}
    with pytest.raises(ValueError):
        replace(benchmark, reference_value=None)
    with pytest.raises(ValueError):
        replace(benchmark, mattercu_value={"t1": float("inf")})
    assert (
        replace(
            benchmark,
            domain="epc_pairing",
            status="not_implemented_deferred",
            mattercu_value=None,
            reference_value=None,
            error_value=None,
            tolerance=None,
        ).to_dict()["error_value"]
        is None
    )
