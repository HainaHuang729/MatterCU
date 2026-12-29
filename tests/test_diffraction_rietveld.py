"""Structural gates, failure preservation, and optional real GSAS-II replay."""

import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from mattercu.cli import main
from mattercu.diffraction import CellEstimate, refine_rietveld
from mattercu.diffraction import rietveld as engine


@pytest.mark.parametrize(
    "field,value",
    [
        ("occupancy", 1.01),
        ("occupancy", -0.01),
        ("u_iso", -0.001),
        ("multiplicity", 8),
        ("symmetry", "1"),
        ("xyz", [0, 0.5, 0.1]),
    ],
)
def test_site_changes_are_rejected_even_if_fit_improves(field, value):
    start = {
        "space_group": "P n m a",
        "cell": {
            "a": 8,
            "b": 5,
            "c": 7,
            "alpha": 90,
            "beta": 90,
            "gamma": 90,
            "volume": 280,
        },
        "max_site_occupancy": 1.0,
        "sites": [
            {
                "element": "S",
                "label": "S",
                "multiplicity": 4,
                "symmetry": "m(y)",
                "xyz": [0, 0.25, 0.1],
                "occupancy": 1.0,
                "u_iso": 0.01,
            }
        ],
    }
    model = deepcopy(start)
    model["sites"][0]["xyz"][0] = 1.002
    engine._check_structure(model, start)
    model["sites"][0][field] = value
    with pytest.raises(ValueError):
        engine._check_structure(model, start)


@pytest.mark.parametrize(
    "invalid",
    [
        {"converged": False},
        {"singular": 1},
        {"scale": 0},
        {"rwp_percent": 11.0},
        {"rwp_percent": float("nan")},
    ],
)
def test_numerical_guards(invalid):
    stage = {"converged": True, "singular": 0, "scale": 1.0, "rwp_percent": 9.0}
    engine._check_fit(stage, 10.0)
    with pytest.raises(ValueError):
        engine._check_fit({**stage, **invalid}, 10.0)


def test_stale_output_and_strong_correlations(tmp_path):
    cov = {
        "title": str(tmp_path / "cell.gpx"),
        "freshCOV": True,
        "Rvals": {},
        "covMatrix": [[1.0, -1.98], [-1.98, 4.0]],
        "varyList": ["occ", "scale"],
    }
    engine._check_result(cov, tmp_path / "cell.gpx")
    assert engine._strong_correlations(cov) == [["occ", "scale", -0.99]]
    with pytest.raises(ValueError, match="current-stage"):
        engine._check_result(cov, tmp_path / "positions.gpx")


def test_incomplete_and_failed_runs_preserve_artifacts(tmp_path, monkeypatch):
    def reject(inputs, out, report):
        assert inputs["cif"].read_text() == "fixture"
        report["last_accepted"] = "00_initial.gpx"
        report["stages"].append(
            {"name": "profile", "accepted": False, "rwp_percent": float("nan")}
        )
        raise RuntimeError("optimizer failed")

    src = tmp_path / "test.cif"
    src.write_text("fixture")
    out = tmp_path / "audit"
    monkeypatch.setattr(engine, "_run", reject)
    result = refine_rietveld(src, src, src, out_dir=out)
    assert result == json.loads((out / "summary.json").read_text())
    assert result["status"] == "incomplete" and not result["cell_estimates"]
    assert result["stages"][-1]["rwp_percent"] is None
    assert "optimizer failed" in (out / "engine.log").read_text()
    with pytest.raises(FileExistsError):
        refine_rietveld(src, src, src, out_dir=out)

    missing = tmp_path / "missing"
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "xrd",
                "rietveld",
                str(src),
                "absent.xy",
                "--instrument",
                str(src),
                "--out-dir",
                str(missing),
            ]
        )
    assert json.loads((missing / "summary.json").read_text())["status"] == "failed"


def test_review_before_cell_propagation():
    report = {
        "status": "completed",
        "cell_estimates": {
            "cubic": {
                "names": ["a"],
                "values": [4.0],
                "covariance": [[1e-6]],
                "source_id": "xrd",
                "data_category": "unverified_prediction",
            }
        },
        "warnings": ["correlated_residuals"],
    }
    with pytest.raises(ValueError, match="Review"):
        CellEstimate.from_rietveld(report, "cubic")
    assert CellEstimate.from_rietveld(report, "cubic", reviewed=True).values[0] == 4.0
    report["status"] = "incomplete"
    with pytest.raises(ValueError, match="completed"):
        CellEstimate.from_rietveld(report, "cubic", reviewed=True)


@pytest.mark.skipif(
    "MATTERCU_GSASII_TESTDATA" not in os.environ, reason="needs GSAS-II tests/testinp"
)
def test_external_rietveld(tmp_path):
    """Exercise GSAS-II against the original IUCr scan and a rejected occupancy."""
    root = Path(os.environ["MATTERCU_GSASII_TESTDATA"])
    files = [root / name for name in ("PbSO4-Wyckoff.cif", "PBSO4.XRA", "INST_XRY.PRM")]
    options = {
        "data_category": "published_experiment",
        "two_theta_range": (16, 110),
        "refine_shift": True,
    }
    report = refine_rietveld(*files, out_dir=tmp_path / "fit", **options)
    assert report["status"] == "completed", report.get("error")
    assert len(report["stages"]) == 6 and report["points"] == 3761
    assert "correlated_residuals" in report["warnings"]
    cell = CellEstimate.from_rietveld(report, "PbSO4-Wyckoff", reviewed=True)
    np.testing.assert_allclose(
        cell.values[:3], [8.48140, 5.39952, 6.96126], atol=0.0001
    )
    assert np.linalg.matrix_rank(cell.covariance) == 3 and cell.covariance[0, 1] != 0
    _, obs, calc, residual, _, weight = np.loadtxt(tmp_path / "fit" / "fit.tsv").T
    np.testing.assert_allclose(obs - calc, residual)
    assert 100 * np.sqrt((weight @ residual**2) / (weight @ obs**2)) == pytest.approx(
        report["rwp_percent"]
    )
    rejected = refine_rietveld(
        *files, out_dir=tmp_path / "reject", occupancy_site="O1", **options
    )
    assert rejected["status"] == "incomplete" and not rejected["cell_estimates"]
    stage = rejected["stages"][-1]
    assert not stage["accepted"] and stage["rwp_percent"] < rejected["rwp_percent"]
    assert "occupancy" in stage["reason"]
    assert (tmp_path / "reject" / stage["project"]).is_file()
