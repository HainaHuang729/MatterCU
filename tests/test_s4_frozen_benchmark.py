"""Frozen public synthetic scans with an off-resonance row and singular uncertainties."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from mattercu.contracts.geometry import RIXSGeometry
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.rixs_channels import ScanCondition
from mattercu.rixs.evaluation import (
    FrozenExperimentalBenchmark, evaluate_prediction_blind, score_energy_windows, score_frozen_scan, score_frozen_scans,
)
from mattercu.rixs.rxis_benchmark import (
    CuL3VirtualSpectrometerInverter, create_synthetic_rxis_qscan_fixture, load_rxis_qscan_dataset,
)


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def fixture():
    x = np.linspace(-.25, 2.5, 111)
    low = np.exp(-.5*((x-.20)/.06)**2)
    dd = np.exp(-.5*((x-1.5)/.09)**2)
    sigma = ScanCondition(930., [.2, .15, .7], RIXSGeometry(930., 135., 31., 9.),
                          pol_in="sigma", pol_out="unpolarized", temperature_k=32.)
    pi = replace(sigma, pol_in="pi")
    resonance = replace(sigma, ein_ev=931., geometry=replace(sigma.geometry, omega_in_ev=931.))
    scans = (sigma, pi, resonance)
    model_hash = digest(["fixed microscopic inputs"])
    data = np.stack([low+dd, 2*(low+dd), 3*low])
    result = SimpleNamespace(
        mode="ab_initio", evaluation_class="blind_prediction", material="SrCuO2", edge="Cu_L3",
        scan_conditions=scans, instrument_spectrum=data, eloss_ev=x, xas_instrument=[.01, 1.], ominc_ev=[930.,931.],
        metadata=dict(scan_sha256=digest([s.to_dict() for s in scans]), config_sha256=model_hash,
                      input_hashes={"structure": "b"*64}, resolution_fwhm_mev=50., sample_id="synthetic-1",
                      composition="SrCuO2"),
        missing_channels=["retarded_screening"], provenance_report={"eligible_for_blind_validation": True})
    b = FrozenExperimentalBenchmark(
        "public-fixture", result.material, result.edge, "", 50., [.2, .8, 1.5], scan_condition=sigma,
        eloss_ev=x, intensity=3*low, expected_config_sha256=model_hash, expected_input_hashes={"structure": "b"*64},
        sample_id="synthetic-1", composition="SrCuO2")
    return result, freeze(b)


def freeze(b):
    b.data_sha256 = b.compute_data_sha256()
    return b


@pytest.mark.parametrize("mismatch", ["data", "config", "input", "fitted_id", "target_shift", "target_exchange",
                                      "composition", "sample", "geometry", "orientation", "q", "ei", "scan_hash"])
def test_rejects_changed_artifact_or_condition(mismatch):
    res, b = fixture()
    if mismatch == "data":
        b.intensity[0] += 1e-11
    elif mismatch in ("config", "scan_hash"):
        res.metadata["config_sha256" if mismatch == "config" else "scan_sha256"] = "f"*64
    elif mismatch == "input":
        res.metadata["input_hashes"]["structure"] = "a"*64
    elif mismatch == "fitted_id":
        res.provenance_report["fitted_benchmark_ids"] = [b.dataset_id]
    elif mismatch == "target_shift":
        b.metadata["energy_shift_ev"] = .012
        freeze(b)
    elif mismatch == "target_exchange":
        res.provenance_report["target_exchange_fit"] = True
    elif mismatch in ("composition", "sample"):
        res.metadata["composition" if mismatch == "composition" else "sample_id"] = "Sr0.9La0.1CuO2"
    else:
        scan = b.scan_condition
        variations = dict(geometry=dict(geometry=replace(scan.geometry, theta_deg=31.1)),
                          orientation=dict(orientation=np.diag([-1.,-1.,1.])), q=dict(q_rlu=[.201,.15,.7]),
                          ei=dict(ein_ev=930.05, geometry=replace(scan.geometry, omega_in_ev=930.05)))
        b.scan_condition = replace(scan, **variations[mismatch])
        freeze(b)
    with pytest.raises(ProvenanceViolationError):
        score_frozen_scan(res, b)
    assert not evaluate_prediction_blind(res, b).is_valid_blind_evaluation


def test_measured_ein_not_predicted_resonance_windows_and_missing_errors():
    res, b = fixture()
    out = score_frozen_scan(res, b)["windows"]
    assert out["full"]["rmse"] == pytest.approx(np.mean((res.instrument_spectrum[0]-b.intensity)**2)**.5)
    assert out["full"]["rmse"] > .1
    assert out["dd_ct"]["coverage_fraction"] == pytest.approx((2.5-.8)/(3.1-.8))
    assert out["continuum"]["window_ev"] == [.35, .75]
    assert out["full"]["window_ev"][0] == -.25
    assert out["full"]["chi2"] is out["full"]["covariance_rank"] is out["full"]["dof"] is None
    assert out["full"]["missing_peaks_ev"] == [.8]
    assert out["magnon"]["peak_error_mean_mev"] == pytest.approx(0.)
    assert out["dd_ct"]["signed_area_residual"] > 0
    # A complete model-predicted resonance could fit the observation perfectly.
    assert np.array_equal(res.instrument_spectrum[-1], b.intensity)
    assert evaluate_prediction_blind(res, b).windows == out


def test_covariance_pseudoinverse_rank_dof_frozen_scale_and_mask():
    x = np.array([-.2, -.1, .1, .2, .5])
    pred = np.array([2., .1, 3., 4., 0.])
    obs = np.array([1., 2., 1., 1., .4])
    u = np.array([[.4, 1], [1, .5], [2, .3], [-.15, 1], [1, .7]])
    cov = u @ u.T
    valid = np.array([True, False, True, True, True])
    full = score_energy_windows(x, pred, obs, covariance=cov, mask=valid)["full"]
    r = (pred-obs)[valid]
    expected = r @ np.linalg.pinv(cov[np.ix_(valid, valid)]) @ r
    assert full["chi2"] == pytest.approx(expected)
    assert full["covariance_rank"] == full["dof"] == 2
    assert full["chi2_red"] == pytest.approx(expected/2)
    assert full["coverage_fraction"] == pytest.approx(.4/.7)
    assert score_energy_windows(x, pred, obs, errors=np.ones(len(x)))["full"]["chi2"] == pytest.approx(np.sum((pred-obs)**2))


def test_same_sample_exact_polarization_pairs_only():
    res, b = fixture()
    other = freeze(replace(b, dataset_id="pi-record", scan_condition=res.scan_conditions[1], intensity=2*b.intensity))
    assert score_frozen_scans(res, [b])["polarization_pairs"] == []
    pairs = score_frozen_scans(res, [b,other])["polarization_pairs"]
    assert len(pairs) == 1 and pairs[0]["predicted"] == pytest.approx(2)
    assert pairs[0]["observed"] == pytest.approx(2)
    with pytest.raises(ProvenanceViolationError, match="scale"):
        score_frozen_scans(res, [b, freeze(replace(other, intensity_scale=2.))])
    other.sample_id = "synthetic-2"
    with pytest.raises(ProvenanceViolationError, match="sample"):
        score_frozen_scans(res, [b, freeze(other)])


def test_absent_measured_curve_is_unevaluated():
    res, b = fixture()
    b = freeze(replace(b, intensity=None))
    assert score_frozen_scan(res, b)["status"] == "not_evaluated"
    evaluated = evaluate_prediction_blind(res, b)
    assert not evaluated.is_valid_blind_evaluation and evaluated.notes == "Missing measured spectrum"


def test_private_scores_and_dho_split_without_target_refitting(tmp_path):
    res, b = fixture()
    b.private = True
    b.peak_positions_ev = [.2, .8379421]
    score = score_frozen_scan(res, freeze(b))
    serialized = json.dumps(score)
    assert ".8379421" not in serialized and "missing_peaks_ev" not in serialized
    assert score["windows"]["full"]["missing_peak_count"] == 1
    inverter = CuL3VirtualSpectrometerInverter(resolution_fwhm_mev=50., temperature_k=32.)
    p = [.25, 0., .08, .067, .04, .20, .10, .03, .48, .3, .02]
    for ids, label in ((["calibration-run"], "held_out"), ([b.dataset_id], "in_sample")):
        b.expected_config_sha256 = digest(dict(parameters=p, condition=b.scan_condition.to_dict(), calibration_ids=ids,
                                               resolution_fwhm_mev=50., sample_id=b.sample_id, composition=b.composition))
        out = inverter.score_frozen(freeze(b), p, condition=b.scan_condition, calibration_ids=ids,
                                    sample_id=b.sample_id, composition=b.composition)
        assert out["model"] == "phenomenological_continuum_approximation"
        assert out["evaluation_class"] == "reproduction_or_calibration" and out["split"] == label
    # Exercise the private export policy with a wholly synthetic workbook.
    config, workbook = create_synthetic_rxis_qscan_fixture(tmp_path)
    dataset = load_rxis_qscan_dataset(config, workbook_path=workbook)
    for scan in dataset.benchmarks:
        scan.private = True
    summary = CuL3VirtualSpectrometerInverter().fit_dataset(dataset)
    assert summary.per_q_details == []
    public = summary.to_dict()
    assert "fitted_magnon_w0_mev" not in public and "observed_norm" not in json.dumps(public)
    assert public["split"] == "in_sample"


def test_private_cli_exports_only_aggregate_target_results(tmp_path, monkeypatch):
    # Exercise the actual exporter with generated fixtures marked private.
    argv = ["benchmark"]
    for flag, name in (("--sco-dir", "SCO_LV_HH_qscan"), ("--slco-dir", "SLCO_LH_HH_qscan")):
        root = tmp_path/name
        cfg, _ = create_synthetic_rxis_qscan_fixture(root, dataset_name=name)
        payload = json.loads(cfg.read_text())
        payload["data_category"] = "private_experiment"
        cfg.write_text(json.dumps(payload))
        argv.extend((flag, str(root)))
    report = tmp_path/"scores.json"
    argv.extend(("--output-json", str(report), "--output-fig", str(tmp_path/"scores.png")))
    monkeypatch.setattr(sys, "argv", argv)
    script = Path(__file__).resolve().parents[1]/"benchmarks/run_issue8_cu_l3_qscan_benchmark.py"
    runpy.run_path(str(script), run_name="__main__")
    payload = report.read_text()
    for sensitive in ("h_values", "observed_norm", "fitted_magnon_w0_mev", "per_q_details"):
        assert sensitive not in payload
    assert json.loads(payload)["sco_inversion_summary"]["split"] == "in_sample"


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "benchmarks/run_s4_microscopic_benchmark.py"
ARCHIVE = ROOT / "benchmarks/results/s4_microscopic_rixs_benchmark.json"
ARMS = {"A", "B", "C", "B_exchange_only", "B_phonon_only"}


def s4_cli(*args):
    proc = subprocess.run([sys.executable, str(RUNNER), *map(str, args)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


@pytest.fixture(scope="module")
def frozen_ed_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("s4-cli")
    conditions, run = root/"conditions.json", root/"run"
    s4_cli("conditions", "--fixture", "ed", "--out", conditions)
    signature = s4_cli("predict", "--conditions", conditions, "--seed", 13, "--out", run)
    return run, signature


def test_s4_cli_public_ed_and_archive_provenance(frozen_ed_run):
    run, signature = frozen_ed_run
    m = json.loads((run/"manifest.json").read_text())
    result = json.loads(s4_cli("score", "--run", run, "--fixture", "ed"))
    archive = json.loads(ARCHIVE.read_text())
    assert set(run.iterdir()) == {run/"manifest.json", run/"predictions.npz"}
    assert m["freeze_sha256"] == result["freeze_sha256"] == signature
    assert archive["schema"] == m["frozen"]["schema"] == "s4-microscopic-rixs-v1"
    assert archive["authorized_external"]["status"] == "not_evaluated"
    evidence = archive["evidence_status"]
    assert "recovery of an injected synthetic DHO by a target-fitted DHO" in evidence["issue8_sco"]
    assert "86.71 meV private cross-material transfer MAE remains independently unverified" in evidence["private_transfer"]
    assert evidence["issue8_split"] == "in_sample"
    hash_json = runpy.run_path(str(RUNNER))["digest"]
    for fixture_name, public in archive["fixtures"].items():
        f = public["frozen"]
        assert public["freeze_sha256"] == hash_json(f)
        assert f["conditions_sha256"] == hash_json(f["conditions"])
        assert f["model_parameters_sha256"] == hash_json(f["model_parameters"])
        assert f["calibration_sha256"] == hash_json(f["dho_calibration"])
        assert f["model_parameters"]["j1_mev"] == pytest.approx(174.2720578458688)
        assert f["elastic_zero_ev"] == pytest.approx(.002)
        assert len(f["provenance"]["git_revision"]) == 40 and len(f["provenance"]["source_tree_sha256"]) == 64
        for filename, expected in f["provenance"]["input_artifact_sha256"].items():
            assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest() == expected
        assert len(public["target_sha256"]) == public["n_scans"] == len(f["conditions"]["scans"])
        assert set(public["arms"]) == ARMS
        for arm in public["arms"].values():
            assert arm["split"] == "held_out"
            assert len(arm["scans"]) == public["n_scans"]
            assert set(arm["scans"][0]["windows"]) == {"full", "magnon", "continuum", "dd_ct"}
        assert public["arms"]["C"]["model"] == "phenomenological_continuum_approximation"
        assert public["arms"]["C"]["evaluation_class"] == "reproduction_or_calibration"
        assert {"extended_nonlocal_ct", "interacting_electron_hole", "retarded_screening"} <= set(f["missing_channels"])
        if fixture_name == "ed":
            assert all(w > 0 for w in f["vibronic_weight"])
            for row in result["synthetic_magnon_dispersion"]["rows"]:
                assert row["predicted_ev"] == pytest.approx(f["lswt_magnon_ev"][row["scan_index"]])
            for arm, data in result["arms"].items():
                # Allow <1e-6 cross-OS Accelerate vs OpenBLAS rounding across bin boundaries.
                assert data["summary"]["full_rmse"] == pytest.approx(public["arms"][arm]["summary"]["full_rmse"], rel=1e-5)
                assert data["summary"]["dof"] == data["summary"]["covariance_rank"] == 3*340
                assert len(data["polarization_pairs"]) == 1
        else:
            assert f["vibronic_weight"] is None and "vibronic" in f["missing_channels"]
            assert public["arms"]["A"]["summary"] == public["arms"]["B_phonon_only"]["summary"]
            assert public["arms"]["B"]["summary"] == public["arms"]["B_exchange_only"]["summary"]
            assert public["arms"]["C"]["summary"]["dof"] is None
            assert public["arms"]["B"]["summary"]["dd_ct_coverage"] == pytest.approx((2.198-.80)/2.30)
            assert public["arms"]["B"]["polarization_pairs"] == []
    assert archive["exact_spin_oracles"]["six_site_ring_J1"]["1/3"]["M0"] == pytest.approx(.2198895874)
    assert archive["material_controls"]["SLCO"]["composition"] == "Sr3LaCu4O8"
    assert archive["material_controls"]["La3Ni2O7"]["parameters"]["cluster"]["F0_dd_ev"] == pytest.approx(9.4721)


def test_s4_cli_issue8_scores_frozen_dispersion_and_worsening_residual(tmp_path):
    conditions, run = tmp_path/"conditions.json", tmp_path/"run"
    s4_cli("conditions", "--fixture", "issue8-dho", "--out", conditions)
    s4_cli("predict", "--conditions", conditions, "--seed", 13, "--out", run)
    result = json.loads(s4_cli("score", "--run", run, "--fixture", "issue8-dho"))
    archived = json.loads(ARCHIVE.read_text())["fixtures"]["issue8-dho"]
    for arm in ARMS:
        # Allow <1e-6 cross-OS Accelerate vs OpenBLAS rounding across bin boundaries.
        assert result["arms"][arm]["summary"]["continuum_rmse"] == pytest.approx(
            archived["arms"][arm]["summary"]["continuum_rmse"], rel=1e-5)
    assert result["arms"]["B"]["summary"]["continuum_rmse"] > result["arms"]["A"]["summary"]["continuum_rmse"]
    rows = result["synthetic_magnon_dispersion"]["rows"]
    assert result["synthetic_magnon_dispersion"]["n_in_window"] == len(rows) == 6
    for row, scan in zip(rows, json.loads(conditions.read_text())["scans"], strict=True):
        # Square nearest-neighbour AF along structural (h,h), J1 in meV.
        h = scan["q_rlu"][0]
        assert row["predicted_ev"] == pytest.approx(2*.1742720578458688*abs(np.sin(2*np.pi*h)))
        assert row["signed_error_mev"] == pytest.approx(1000*(row["predicted_ev"]-row["reference_ev"]))
    assert result["arms"]["B"]["summary"]["magnon"]["mae_mev"] is None


def test_s4_cli_target_isolation_and_integrity(tmp_path, frozen_ed_run, monkeypatch):
    runner = runpy.run_path(str(RUNNER))
    run, _ = frozen_ed_run
    m = json.loads((run/"manifest.json").read_text())
    c = m["frozen"]["conditions"]
    inp = tmp_path/"conditions.json"
    inp.write_text(json.dumps(c))
    def fail(*args, **kwargs):
        pytest.fail("Prediction accessed target data")
    globals_ = runner["predict"].__globals__
    for name in ("ed_observations", "issue8_observations", "authorized_observations", "score"):
        monkeypatch.setitem(globals_, name, fail)
    # Any new input read in predict must also be an explicitly permitted independent artifact.
    read = runner["read_json"]
    permitted = {inp, runner["S2"], runner["SCO"], runner["LNO"]}
    def independent_json(path):
        assert Path(path) in permitted
        return read(path)
    with monkeypatch.context() as mp:
        mp.setitem(globals_, "read_json", independent_json)
        assert runner["predict"](inp, 13, tmp_path/"repeat") == m["freeze_sha256"]
        inp.write_text(json.dumps(dict(c, energy_shift_ev=.012)))
        with pytest.raises(ProvenanceViolationError):
            runner["predict"](inp, 13, tmp_path/"leaked")
    with pytest.raises(ProvenanceViolationError, match="acquisition conditions"):
        runner["score"](run, "issue8-dho")
    copy = tmp_path/"repeat"
    (copy/"predictions.npz").write_bytes((copy/"predictions.npz").read_bytes() + b"changed")
    with pytest.raises(ProvenanceViolationError, match="predictions hash"):
        runner["load_run"](copy)
    m["frozen"]["model_parameters"]["j1_mev"] += 1
    runner["write_json"](copy/"manifest.json", m)
    with pytest.raises(ProvenanceViolationError, match="manifest hash"):
        runner["load_run"](copy)
    m["freeze_sha256"] = runner["digest"](m["frozen"])
    runner["write_json"](copy/"manifest.json", m)
    with pytest.raises(ProvenanceViolationError, match="model_parameters_sha256"):
        runner["load_run"](copy)


def test_s4_cli_external_scores_check_manifest_bins_hash_and_split(tmp_path, frozen_ed_run):
    run, signature = frozen_ed_run
    external = tmp_path/"external.json"
    absent = json.loads(s4_cli("score", "--run", run, "--authorized-manifest", external))
    assert absent["status"] == "not_evaluated"
    runner = runpy.run_path(str(RUNNER))
    frozen = runner["read_json"](run/"manifest.json")["frozen"]
    c = frozen["conditions"]
    _, axis, _, zero = runner["coordinates"](c)
    data = tmp_path/"observation.npz"
    with np.load(run/"predictions.npz") as predicted:
        target = predicted["A"][1]
    np.savez(data, raw_loss_ev=axis+zero, intensity=target, errors=np.ones(len(axis)))
    record = dict(dataset_id=frozen["dho_calibration"]["dataset_id"], scan=c["scans"][1],
                  file=data.name, sha256=runner["file_sha"](data))
    metadata = dict(freeze_sha256=signature, conditions=c, records=[record])
    def publish():
        runner["write_json"](external, metadata)
    publish()
    output = s4_cli("score", "--run", run, "--authorized-manifest", external)
    scored = json.loads(output)["arms"]
    assert scored["A"]["summary"]["full_rmse"] == 0.
    assert scored["C"]["split"] == "in_sample" and scored["C"]["summary"]["dof"] is None
    assert scored["A"]["polarization_pairs"] == []
    for sensitive in (data.name, record["dataset_id"], '"scans"', '"raw_loss_ev"', '"observed_area"', '"intensity"'):
        assert sensitive not in output
    record["scan"] = {**c["scans"][1], "ein_ev": 930.7}
    publish()
    with pytest.raises(ProvenanceViolationError, match="settings"):
        runner["score"](run, authorized_manifest=external)
    record["scan"] = c["scans"][1]
    np.savez(data, raw_loss_ev=axis+zero+.001, intensity=target)
    publish()
    with pytest.raises(ProvenanceViolationError, match="spectrum hash"):
        runner["score"](run, authorized_manifest=external)
    record["sha256"] = runner["file_sha"](data)
    publish()
    with pytest.raises(ProvenanceViolationError, match="energy bins"):
        runner["score"](run, authorized_manifest=external)
