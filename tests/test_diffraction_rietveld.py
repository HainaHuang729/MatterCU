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


@pytest.mark.skipif(
    "MATTERCU_GSASII_TESTDATA" not in os.environ, reason="needs GSAS-II tests/testinp"
)
def test_prescale_cell_recovers_perturbed_cif_for_gsasii(tmp_path):
    """Wide-dilation Bragg-Brentano prescaling brings a 1.8%-shifted CIF into GSAS-II's basin."""
    import gemmi

    root = Path(os.environ["MATTERCU_GSASII_TESTDATA"])
    src_cif = root / "PbSO4-Wyckoff.cif"
    doc = gemmi.cif.read_string(src_cif.read_text(encoding="utf-8-sig"))
    block = doc.sole_block()
    for tag in ("_cell_length_a", "_cell_length_b", "_cell_length_c"):
        val = block.find_value(tag)
        if val is not None:
            block.set_pair(tag, f"{gemmi.cif.as_number(val) * 1.018:.6f}")
    vtag = block.find_value("_cell_volume")
    if vtag is not None:
        block.set_pair("_cell_volume", f"{gemmi.cif.as_number(vtag) * (1.018**3):.6f}")
    perturbed = tmp_path / "PbSO4_shifted.cif"
    perturbed.write_text(doc.as_string(), encoding="utf-8")

    report = refine_rietveld(
        perturbed,
        root / "PBSO4.XRA",
        root / "INST_XRY.PRM",
        out_dir=tmp_path / "prescaled_fit",
        data_category="published_experiment",
        two_theta_range=(16, 110),
        refine_shift=True,
        prescale_cell=True,
    )
    assert report["prescale"]["applied"] is True
    assert report["prescale"]["scale_factor"] == pytest.approx(1.0 / 1.018, abs=0.005)
    assert report["status"] == "completed", report.get("error")
    cell = CellEstimate.from_rietveld(report, "PbSO4_shifted", reviewed=True)
    np.testing.assert_allclose(
        cell.values[:3], [8.48140, 5.39952, 6.96126], atol=0.001
    )


def test_unphysical_short_interatomic_distances_are_rejected():
    """Symmetry-expanded periodic distance checks reject collapsed covalent/H bonds."""
    pytest.importorskip("gemmi")
    base = {
        "space_group": "P 1",
        "cell": {
            "a": 10.0,
            "b": 10.0,
            "c": 10.0,
            "alpha": 90.0,
            "beta": 90.0,
            "gamma": 90.0,
            "volume": 1000.0,
        },
        "max_site_occupancy": 1.0,
        "sites": [
            {
                "element": "C",
                "label": "C1",
                "multiplicity": 1,
                "symmetry": "1",
                "xyz": [0.10, 0.10, 0.10],
                "occupancy": 1.0,
                "u_iso": 0.02,
            },
            {
                "element": "C",
                "label": "C2",
                "multiplicity": 1,
                "symmetry": "1",
                "xyz": [0.25, 0.10, 0.10],  # 1.50 A from C1
                "occupancy": 1.0,
                "u_iso": 0.02,
            },
            {
                "element": "H",
                "label": "H1",
                "multiplicity": 1,
                "symmetry": "1",
                "xyz": [0.10, 0.20, 0.10],  # 1.00 A from C1
                "occupancy": 1.0,
                "u_iso": 0.03,
            },
        ],
    }
    # Valid starting geometry passes.
    engine._check_structure(deepcopy(base), base)

    # Collapsed non-H bond (1.02 A C-C) must be rejected even with small fractional delta.
    bad_cc = deepcopy(base)
    bad_cc["sites"][1]["xyz"] = [0.202, 0.10, 0.10]  # 1.02 A from C1
    with pytest.raises(ValueError, match="interatomic distance"):
        engine._check_structure(bad_cc, base)

    # Collapsed H-X bond (0.65 A C-H) must also be rejected.
    bad_ch = deepcopy(base)
    bad_ch["sites"][2]["xyz"] = [0.10, 0.165, 0.10]  # 0.65 A from C1
    with pytest.raises(ValueError, match="interatomic distance"):
        engine._check_structure(bad_ch, base)

    # Symmetry-generated collision across a glide/inversion image must be caught too.
    sym_base = {
        "space_group": "P -1",
        "cell": {
            "a": 8.0,
            "b": 8.0,
            "c": 8.0,
            "alpha": 90.0,
            "beta": 90.0,
            "gamma": 90.0,
            "volume": 512.0,
        },
        "max_site_occupancy": 1.0,
        "sites": [
            {
                "element": "O",
                "label": "O1",
                "multiplicity": 2,
                "symmetry": "1",
                "xyz": [0.15, 0.0, 0.0],  # 2.40 A from inversion image (-0.15, 0, 0)
                "occupancy": 1.0,
                "u_iso": 0.01,
            }
        ],
    }
    engine._check_structure(deepcopy(sym_base), sym_base)
    sym_bad = deepcopy(sym_base)
    sym_bad["sites"][0]["xyz"] = [0.06, 0.0, 0.0]  # 0.96 A from (-0.06, 0, 0)
    with pytest.raises(ValueError, match="interatomic distance"):
        engine._check_structure(sym_bad, sym_base)

    # Oblique triclinic cell with shortest periodic self-image (-2a + b) = 0.837 A
    # (outside naive [-1, 0, 1]^3 shifts!) must be caught via LLL-reduced search.
    oblique = {
        "space_group": "P 1",
        "cell": {
            "a": 3.0,
            "b": 6.0,
            "c": 8.0,
            "alpha": 90.0,
            "beta": 90.0,
            "gamma": 8.0,
            "volume": 3.0 * 6.0 * 8.0 * np.sin(np.deg2rad(8.0)),
        },
        "max_site_occupancy": 1.0,
        "sites": [
            {
                "element": "Cu",
                "label": "Cu1",
                "multiplicity": 1,
                "symmetry": "1",
                "xyz": [0.0, 0.0, 0.0],
                "occupancy": 1.0,
                "u_iso": 0.01,
            }
        ],
    }
    with pytest.raises(ValueError, match="interatomic distance"):
        engine._check_structure(oblique, oblique)

    # Degenerate non-positive-definite cell metric (150 + 150 + 70 = 370 > 360 deg).
    degen = deepcopy(base)
    degen["cell"].update({"alpha": 150.0, "beta": 150.0, "gamma": 70.0})
    with pytest.raises(ValueError, match="Degenerate unit cell metric"):
        engine._check_structure(degen, degen)

    # Two full-occupancy atoms 1e-5 A apart must be rejected; half-occupied split site allowed.
    coinc = deepcopy(base)
    coinc["sites"] = coinc["sites"][:2]
    coinc["sites"][1]["xyz"] = [0.100001, 0.10, 0.10]  # 1e-5 A away, occ 1.0 + 1.0 = 2.0
    with pytest.raises(ValueError, match="interatomic distance"):
        engine._check_structure(coinc, coinc)
    subst = deepcopy(coinc)
    subst["sites"][0]["occupancy"] = 0.5
    subst["sites"][1]["occupancy"] = 0.5
    engine._check_structure(subst, subst)

    # Origin choice 2 (Fd-3m:2) with 8-fold site at (1/8, 1/8, 1/8) and a=3.0 A has d=1.299 A
    # (must NOT be mis-expanded as 16-fold origin choice 1 with d=1.061 A!).
    fd3m2 = {
        "space_group": "F d -3 m",
        "cell": {
            "a": 3.0,
            "b": 3.0,
            "c": 3.0,
            "alpha": 90.0,
            "beta": 90.0,
            "gamma": 90.0,
            "volume": 27.0,
        },
        "max_site_occupancy": 1.0,
        "sites": [
            {
                "element": "Si",
                "label": "Si1",
                "multiplicity": 8,
                "symmetry": "-43m",
                "xyz": [0.125, 0.125, 0.125],
                "occupancy": 1.0,
                "u_iso": 0.01,
            }
        ],
    }
    engine._check_structure(deepcopy(fd3m2), fd3m2)

    # Oxidation state normalization matches across Gemmi & GSAS-II labels.
    assert engine._element_symbol("Fe3+") == "Fe"
    assert engine._element_symbol("Fe+3") == "Fe"
    assert engine._element_symbol("O2-") == "O"


def test_prescale_skips_gracefully_outside_bragg_brentano_domain(tmp_path):
    """Synchrotron short wavelengths (<0.5 A) and scans >165 deg skip prescaling cleanly."""
    from mattercu.diffraction import PowderStructure

    class _StubHist:
        def __init__(self, x, y):
            self._x = np.asarray(x, dtype=float)
            self._y = np.asarray(y, dtype=float)
            self._w = 1.0 / np.maximum(self._y, 1.0)
            self._limits = (float(self._x[0]), float(self._x[-1]))

        def __getitem__(self, key):
            if key == "Limits":
                return (None, self._limits)
            raise KeyError(key)

        def getdata(self, key):
            return {"x": self._x, "yobs": self._y, "yweight": self._w}[key]

    cif = tmp_path / "dummy.cif"
    cif.write_text(
        "data_dummy\n"
        "_cell_length_a 3.615\n"
        "_cell_length_b 3.615\n"
        "_cell_length_c 3.615\n"
        "_cell_angle_alpha 90\n"
        "_cell_angle_beta 90\n"
        "_cell_angle_gamma 90\n"
        "_symmetry_space_group_name_H-M 'F m -3 m'\n"
        "_symmetry_Int_Tables_number 225\n"
        "loop_\n"
        "_atom_site_label\n"
        "_atom_site_type_symbol\n"
        "_atom_site_fract_x\n"
        "_atom_site_fract_y\n"
        "_atom_site_fract_z\n"
        "_atom_site_occupancy\n"
        "_atom_site_U_iso_or_equiv\n"
        "Cu1 Cu 0.0 0.0 0.0 1.0 0.01\n",
        encoding="utf-8",
    )
    struct = PowderStructure.from_cif(cif)
    x_syn = np.linspace(3.0, 40.0, 1000)
    y_syn = 100.0 + 50.0 * np.exp(-0.5 * ((x_syn - 12.0) / 0.1) ** 2)

    # Hard-X-ray synchrotron (<0.5 A) must skip cleanly instead of raising ValueError.
    out_cif, info = engine._prescale_cif_if_needed(
        cif, struct, _StubHist(x_syn, y_syn), {"Lam": 0.441657}, 0.03, tmp_path, "published_experiment"
    )
    assert out_cif == cif
    assert info["applied"] is False
    assert info["scale_factor"] == 1.0
    assert "wavelength" in info["reason"]

    # Ultra-long wavelength (>3.0 A) must also skip cleanly.
    out_cif2, info2 = engine._prescale_cif_if_needed(
        cif, struct, _StubHist(x_syn, y_syn), {"Lam": 3.5}, 0.03, tmp_path, "published_experiment"
    )
    assert out_cif2 == cif
    assert info2["applied"] is False
    assert "wavelength" in info2["reason"]

    # Scan exceeding Bragg-Brentano 165 deg ceiling must skip cleanly.
    x_hi = np.linspace(20.0, 170.0, 1000)
    y_hi = 100.0 + 50.0 * np.exp(-0.5 * ((x_hi - 43.3) / 0.1) ** 2)
    out_cif3, info3 = engine._prescale_cif_if_needed(
        cif, struct, _StubHist(x_hi, y_hi), {"Lam": 1.5406}, 0.03, tmp_path, "published_experiment"
    )
    assert out_cif3 == cif
    assert info3["applied"] is False
    assert "scan_range" in info3["reason"]

    # Lab wavelength where Bragg-Brentano finds no reflections inside the scan (Cu 111 is at 43.3 deg)
    # must fall back cleanly instead of aborting GSAS-II refinement.
    x_empty = np.linspace(5.0, 35.0, 800)
    y_empty = 100.0 + 10.0 * np.sin(x_empty)
    out_cif4, info4 = engine._prescale_cif_if_needed(
        cif, struct, _StubHist(x_empty, y_empty), {"Lam": 1.5406}, 0.03, tmp_path, "published_experiment"
    )
    assert out_cif4 == cif
    assert info4["applied"] is False
    assert info4["reason"].startswith(("prescale_failed:", "prescale_untrusted:"))

    # Missing or non-positive primary wavelength must still fail loudly.
    with pytest.raises(ValueError, match="primary wavelength"):
        engine._prescale_cif_if_needed(
            cif, struct, _StubHist(x_syn, y_syn), {}, 0.03, tmp_path, "published_experiment"
        )
    with pytest.raises(ValueError, match="primary wavelength"):
        engine._prescale_cif_if_needed(
            cif, struct, _StubHist(x_syn, y_syn), {"Lam": 0.0}, 0.03, tmp_path, "published_experiment"
        )


def test_guards_module_exports(tmp_path):
    """Verify shared periodic physical guards are exported cleanly from _guards."""
    pytest.importorskip("gemmi")
    from mattercu.diffraction._guards import (
        _cell_orth_matrix,
        _check_structure,
        _diagnostics,
        _element_symbol,
        _lll_reduce_3d,
        _min_distances_from_expanded,
        _model_geometry_fingerprint,
        _strong_correlations,
        _write_summary,
    )

    assert _element_symbol("Fe3+") == "Fe"
    orth = _cell_orth_matrix(
        {"a": 10.0, "b": 10.0, "c": 10.0, "alpha": 90.0, "beta": 90.0, "gamma": 90.0}
    )
    b_red, _ = _lll_reduce_3d(orth)
    assert b_red.shape == (3, 3)

    base = {
        "space_group": "P 1",
        "cell": {
            "a": 10.0,
            "b": 10.0,
            "c": 10.0,
            "alpha": 90.0,
            "beta": 90.0,
            "gamma": 90.0,
            "volume": 1000.0,
        },
        "max_site_occupancy": 1.0,
        "sites": [
            {
                "element": "Fe",
                "label": "Fe1",
                "multiplicity": 1,
                "symmetry": "1",
                "xyz": [0.10, 0.10, 0.10],
                "occupancy": 0.5,
                "u_iso": 0.01,
            },
            {
                "element": "Ni",
                "label": "Ni1",
                "multiplicity": 1,
                "symmetry": "1",
                "xyz": [0.10, 0.10, 0.10],
                "occupancy": 0.5,
                "u_iso": 0.01,
            },
        ],
    }

    # Shared substitutional disorder (occ1 + occ2 <= 1.0 at distance 0) must pass.
    _check_structure(deepcopy(base), base)
    assert len(_model_geometry_fingerprint(base)) == 64
    d_non_h, _, _, _ = _min_distances_from_expanded(
        [
            ("Fe", "Fe1", np.array([0.10, 0.10, 0.10]), 0.5),
            ("Ni", "Ni1", np.array([0.10, 0.10, 0.10]), 0.5),
        ],
        base["cell"],
    )
    assert d_non_h == pytest.approx(10.0)

    # Coincident sites with occ1 + occ2 > 1.05 must be rejected.
    over_occ = deepcopy(base)
    over_occ["sites"][0]["occupancy"] = 0.6
    over_occ["sites"][1]["occupancy"] = 0.5
    with pytest.raises(ValueError, match="interatomic distance"):
        _check_structure(over_occ, base)

    # Collapsed bond < 1.10 A must be rejected even for small fractional coordinate shifts.
    bonded = deepcopy(base)
    bonded["sites"][1]["xyz"] = [0.220, 0.10, 0.10]  # 1.20 A from Fe1
    _check_structure(bonded, bonded)
    collapsed = deepcopy(bonded)
    collapsed["sites"][1]["xyz"] = [0.205, 0.10, 0.10]  # 1.05 A from Fe1
    with pytest.raises(ValueError, match="interatomic distance"):
        _check_structure(collapsed, bonded)

    # Diagnostics, correlation check, and summary writer work directly from _guards.
    table = np.column_stack(
        [np.linspace(10.0, 20.0, 10), np.ones(10), np.ones(10), np.zeros(10), np.zeros(10), np.ones(10)]
    )
    assert _diagnostics(table)["warnings"] == []
    cov = {"covMatrix": [[1.0, -1.98], [-1.98, 4.0]], "varyList": ["a", "b"]}
    assert _strong_correlations(cov) == [["a", "b", -0.99]]
    _write_summary(tmp_path, {"status": "ok"})
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == {"status": "ok"}

    # Re-exports on rietveld module remain identical.
    assert engine._check_structure is _check_structure
    assert engine._min_distances_from_expanded is _min_distances_from_expanded
    assert engine._element_symbol is _element_symbol

