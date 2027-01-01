"""Synthetic and analytical peak detection, assignment and indexing controls."""

import itertools
import json
from dataclasses import replace
from math import radians, sin, sqrt
from pathlib import Path

import numpy as np
import pytest

from mattercu.cli import main
from mattercu.diffraction.forward import Reflection
from mattercu.diffraction.indexing import (
    compare_cells,
    detect_peaks,
    index_peaks,
    match_peaks,
)
from mattercu.diffraction.profile import PowderPattern, simulate_pattern
from mattercu.diffraction.structure import PowderStructure


def line(angle):
    return Reflection(
        two_theta=angle,
        d_spacing=1.5406 / (2 * sin(radians(angle / 2))),
        hkls=((1, 0, 0), (-1, 0, 0)),
        intensity=1.0,
    )


def test_maximize_cardinality_before_minimizing_error():
    # Taking the closest pair (20.02, 20.00) would strand 19.91.
    refs = [line(20.00), line(20.10)]
    result = match_peaks([20.02, 19.91], refs)
    first, second = result.matches
    assert (first.reflection_index, second.reflection_index) == (1, 0)
    assert first.alternative_reflection_indices == (0,)
    assert second.competing_observed_indices == (0,)
    assert first.ambiguous and second.ambiguous
    assert not result.unmatched_reflections and not result.unmatched_observed


def test_minimum_error_and_unmatched_inputs_in_original_order():
    refs = [line(20.06), line(70), line(20.00), line(50)]
    result = match_peaks(iter([80, 20.01, 60, 20.04]), iter(refs))
    assert [m.observed_index for m in result.matches] == [1, 3]
    assert [m.reflection_index for m in result.matches] == [2, 0]
    assert [m.residual_deg for m in result.matches] == pytest.approx([0.01, -0.02])
    assert result.rms_error_deg == pytest.approx(sqrt(0.00025))
    assert result.unmatched_observed == (80, 60)
    assert result.unmatched_reflections == (refs[1], refs[3])


def test_grouped_line_used_only_once_and_closest_observation_wins():
    ref = line(25)
    result = match_peaks([25.04, 25.01], [ref])
    (match,) = result.matches
    assert match.observed_two_theta == 25.01
    assert match.reflection is ref
    assert match.competing_observed_indices == (0,)
    assert result.unmatched_observed == (25.04,)


def test_inclusive_tolerance_and_empty_inputs():
    ref = line(20)
    (match,) = match_peaks([20.1], [ref]).matches
    assert not match.ambiguous
    assert match_peaks([20], [ref], tolerance_deg=0).rms_error_deg == 0
    for obs, refs in [([20.1001], [ref]), ([], [ref]), ([20], []), ([], [])]:
        result = match_peaks(obs, refs)
        assert not result.matches and result.rms_error_deg is None
        assert result.unmatched_observed == tuple(obs)
        assert result.unmatched_reflections == tuple(refs)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1])
def test_invalid_tolerance(bad):
    with pytest.raises(ValueError, match="tolerance_deg"):
        match_peaks([], [], tolerance_deg=bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0, -2, 181])
def test_invalid_angles(bad):
    with pytest.raises(ValueError):
        match_peaks([bad], [])
    with pytest.raises(ValueError):
        match_peaks([], [replace(line(20), two_theta=bad)])


def test_oversize_assignment_rejected_before_dense_allocation():
    with pytest.raises(ValueError, match="Too many peak pairs"):
        match_peaks([20] * 2001, [line(20)] * 2000)


@pytest.mark.parametrize("known_sigma", [False, True])
def test_detect_noisy_nonuniform_scan(known_sigma):
    x = np.linspace(10, 30, 1001)
    x += np.random.default_rng(22).uniform(-0.002, 0.002, len(x))
    y = 10 + 0.2 * x + np.random.default_rng(352).normal(0, 0.05, len(x))
    for height, center, width in [(100, 14.511, 0.155), (18, 20.078, 0.225)]:
        y += height * np.exp(-4 * np.log(2) * ((x - center) / width) ** 2)
    sigma = np.full_like(x, 0.05) if known_sigma else None
    peaks = detect_peaks(PowderPattern(x, y, sigma))
    assert [p.two_theta for p in peaks] == pytest.approx([14.511, 20.078], abs=0.002)
    assert [p.fwhm_deg for p in peaks] == pytest.approx([0.155, 0.225], abs=0.004)
    assert [p.prominence for p in peaks] == pytest.approx([100, 18], rel=0.02)
    assert not any(p.unresolved for p in peaks)
    assert detect_peaks(PowderPattern(x, np.ones_like(x))) == ()


def test_separation_in_degrees_flags_blends_and_plateaus():
    x = np.linspace(12, 13, 101)
    y = np.zeros(len(x))
    y[[10, 18, 50, 51, 52]] = [10, 25, 5, 5, 5]
    scan = PowderPattern(x, y)
    peaks = detect_peaks(scan)
    assert [p.two_theta for p in peaks] == pytest.approx([12.18, 12.51])
    assert all(p.unresolved for p in peaks)
    assert len(detect_peaks(scan, min_prominence=8, min_separation_deg=0.05)) == 2
    with pytest.raises(ValueError, match="min_prominence"):
        detect_peaks(scan, min_prominence=-1)
    with pytest.raises(ValueError, match="min_separation"):
        detect_peaks(scan, min_separation_deg=np.nan)


def _bragg_angles(inv_d2):
    return np.degrees(2 * np.arcsin(1.5406 * np.sqrt(inv_d2) / 2))


def test_compare_cells_keeps_raw_angles_and_unindexed_peak():
    pytest.importorskip("gemmi")
    a = 2.8665
    iron = PowderStructure(a * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]], ("Fe", "Fe"), [1, 1], [0, 0])
    lines = _bragg_angles(np.array([2, 4, 6]) / a**2)
    raw = np.r_[31.55, lines + [0.16, 0.18, 0.17]]
    candidates = {"expanded": replace(iron, lattice=1.04 * iron.lattice), "Fe": iron}
    best, worse = compare_cells(raw, candidates, zero_deg=0.17, tolerance_deg=0.05)
    assert best.name == "Fe" and best.score > worse.score == 0
    assert best.coverage == 0.75 and best.completeness == 1
    assert best.rms_error_deg == pytest.approx(sqrt(2 / 3) * 0.01)
    assert best.assignments.unmatched_observed == (31.55,)
    assert "unindexed_peaks" in best.warnings
    assert worse.assignments.unmatched_observed == tuple(raw)
    assert best.assignments.matches[0].observed_two_theta == raw[1]
    assert best.assignments.matches[0].reflection.two_theta == pytest.approx(lines[0])
    assert best.assignments.matches[0].residual_deg == pytest.approx(-0.01)
    assert not compare_cells(raw, candidates, tolerance_deg=0.05)[0].assignments.matches
    tied = compare_cells(raw, {"A": iron, "B": iron}, zero_deg=0.17)
    assert "competing_cells" in tied[0].warnings


@pytest.mark.parametrize(
    ("system", "a", "shells"),
    [
        ("diamond", 5.431, [3, 8, 11, 16, 19, 24, 27, 32, 35, 40, 43]),
        ("bcc", 3.20, [2, 4, 6, 8, 10, 12, 14, 16]),
        ("fcc", 4.049, [3, 4, 8, 11, 12, 16, 19, 20, 24]),
        ("cubic", 3.81, [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]),
    ],
)
def test_cubic_indexing_with_missing_and_extra_peaks(system, a, shells):
    # Independent allowed shells. No structure or even first-peak hkl is supplied.
    ideal = _bragg_angles(np.array(shells) / a**2)
    noise = np.random.default_rng(77).normal(0, 0.013, len(ideal) - 1)
    observed = np.r_[16.6, np.delete(ideal, 2) + noise][::-1] + 0.13
    candidates = index_peaks(
        observed,
        two_theta_range=(10, ideal[-1] + 1),
        tolerance_deg=0.08,
        zero_deg=0.13,
        systems=("cubic", "bcc", "fcc", "diamond"),
    )
    best = candidates[0]
    assert best.name == system
    assert best.a == pytest.approx(a, abs=0.001)
    assert best.a == best.b == best.c
    assert best.assignments.unmatched_observed == pytest.approx((16.73,))
    (missing,) = best.assignments.unmatched_reflections
    assert missing.two_theta == pytest.approx(ideal[2], abs=0.02)
    assert missing.intensity is None
    for match, shell in zip(best.assignments.matches, np.delete(shells, 2)[::-1]):
        assert {sum(i**2 for i in hkl) for hkl in match.reflection.hkls} == {shell}
    assert all(left.score >= right.score for left, right in itertools.pairwise(candidates))


def test_blind_tetragonal_missing_axis_reflection():
    # First 13 primitive tetragonal shells, with (001) removed.
    terms = np.array(
        [
            (1, 0),
            (0, 1),
            (2, 0),
            (1, 1),
            (2, 1),
            (4, 0),
            (5, 0),
            (4, 1),
            (0, 4),
            (5, 1),
            (1, 4),
            (2, 4),
            (8, 0),
        ]
    )
    x = _bragg_angles(terms @ (np.array([3.92, 3.281]) ** -2))
    measured = np.r_[17.5, np.delete(x, 1) + np.random.default_rng(99).normal(0, 0.012, len(x) - 1)]
    candidates = index_peaks(measured, two_theta_range=(10, max(x) + 1), tolerance_deg=0.08)
    best = candidates[0]
    assert best.name == "tetragonal"
    assert (best.a, best.b, best.c) == pytest.approx((3.92, 3.92, 3.281), abs=0.001)
    assert best.assignments.unmatched_observed == (17.5,)
    assert best.assignments.unmatched_reflections[0].hkls == ((0, 0, -1), (0, 0, 1))
    assert best.rms_error_deg < 0.02


def test_body_centered_tetragonal_and_index_ambiguity():
    # Enumerate the I condition independently on a long-axis cell.
    h, k, ell = np.indices((5, 5, 21)).reshape(3, -1)
    allowed = (h + k + ell) % 2 == 0
    q = np.unique(((h**2 + k**2) / 3.833**2 + ell**2 / 20.51**2)[allowed])
    obs = _bragg_angles(q[(q > 0.02) & (q < 0.7)])
    limits = (obs[0] - 0.01, obs[-1] + 0.01)
    result = index_peaks(obs, two_theta_range=limits, c_range=(2, 25), systems=("bct",))
    assert (result[0].a, result[0].c) == pytest.approx((3.833, 20.51))
    assert result[0].score == pytest.approx(1.0)
    # At low angles, the first six BCC lines also fit a smaller primitive cell.
    obs = _bragg_angles(np.arange(2, 13, 2) / 2.8665**2)
    first, second = index_peaks(
        obs, systems=("cubic", "bcc"), two_theta_range=(10, obs[-1] + 1), max_results=2
    )
    assert first.score == pytest.approx(second.score)
    assert {first.name, second.name} == {"bcc", "cubic"}
    assert "competing_cells" in first.warnings


@pytest.mark.parametrize(
    "overrides",
    [
        {"a_range": (4, 2)},
        {"c_range": (0, 10)},
        {"systems": ("unknown",)},
        {"wavelength": 0},
        {"max_results": -1},
        {"two_theta_range": (20, 25)},
        {"tolerance_deg": 0},
        {"zero_deg": 21},
        {"a_range": (1, 200)},
    ],
)
def test_index_bounds_and_validation(overrides):
    with pytest.raises(ValueError):
        index_peaks([20, 25, 30, 35], **overrides)


def test_insufficient_information_or_no_supported_candidate():
    with pytest.raises(ValueError, match="distinct"):
        index_peaks([21, 21, 25])
    assert not index_peaks([12, 13, 14], a_range=(2, 2.1), systems=("cubic",))
    assert not index_peaks([20, 25, 30], systems=("tetragonal",))


def test_index_cli_without_candidate_retains_alternatives(tmp_path, capsys):
    # This path also runs in installations without the Gemmi extra.
    ideal = _bragg_angles(np.array([3, 8, 11, 16, 19, 24, 27]) / 5.431**2)
    x = np.linspace(10, 99, 4451)
    centers = np.r_[18.5, ideal + 0.14]
    y = np.exp(-0.5 * ((x[:, None] - centers) / 0.065) ** 2).sum(axis=1)
    path, out = tmp_path / "diamond.xy", tmp_path / "blind"
    PowderPattern(x, y).write(path)
    args = [
        "xrd",
        "index",
        str(path),
        "--zero",
        "0.14",
        "--systems",
        "diamond",
        "fcc",
        "--a-range",
        "3",
        "8",
        "--out-dir",
        str(out),
    ]
    assert main(args) == 0
    capsys.readouterr()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["observation"]["data_category"] == "synthetic"
    assert not summary["structures"] and summary["gemmi_version"] is None
    assert len(summary["peaks"]) == len(centers)
    assert len(summary["candidates"]) > 1
    best = summary["candidates"][0]
    assert best["name"] == "diamond" and best["a"] == pytest.approx(5.431, abs=0.001)
    assert best["assignments"]["unmatched_observed"] == pytest.approx([18.5])
    assert best["assignments"]["matches"][0]["reflection"]["intensity"] is None


def test_index_cli_supplied_cell_and_incompatible_options(tmp_path, capsys):
    pytest.importorskip("gemmi")
    cif = Path(__file__).resolve().parents[1] / "data" / "structures" / "NdNiO2.cif"
    path, out = tmp_path / "nickelate.xy", tmp_path / "known"
    crystal = PowderStructure.from_cif(cif)
    simulate_pattern(crystal, np.linspace(10, 90, 4001), zero_deg=-0.12).write(path)
    args = ["xrd", "index", str(path), "--cif", str(cif), "--zero", "-0.12", "--out-dir", str(out)]
    with pytest.raises(SystemExit, match="2"):
        main(args + ["--systems", "tetragonal"])
    assert not out.exists()
    assert main(args) == 0
    capsys.readouterr()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["structures"]["NdNiO2"]["file"] == "NdNiO2.cif"
    (cell,) = summary["candidates"]
    assert cell["name"] == "NdNiO2"
    assert cell["rms_error_deg"] < 0.001
    match = cell["assignments"]["matches"][0]
    assert not match["ambiguous"] and match["reflection"]["intensity"] > 0


def test_blind_hexagonal_and_hcp_indexing_with_valid_hkl_orbits():
    # Synthetic HCP lattice: systematic absences when (h+2k)%3==0 and l%2==1.
    a_true, c_true = 2.95, 4.68
    h, k, ell = np.indices((5, 5, 7)).reshape(3, -1)
    valid = (h + k + ell > 0) & ~(((h + 2 * k) % 3 == 0) & (ell % 2 == 1))
    q_hcp = np.unique(
        ((4.0 / 3.0) * (h**2 + h * k + k**2) / a_true**2 + ell**2 / c_true**2)[valid]
    )
    ideal = _bragg_angles(q_hcp[q_hcp < (2 * sin(radians(45)) / 1.5406) ** 2])
    noise = np.random.default_rng(123).normal(0, 0.01, len(ideal))
    obs = ideal + noise
    cands = index_peaks(
        obs,
        two_theta_range=(20, 92),
        tolerance_deg=0.08,
        systems=("cubic", "tetragonal", "hexagonal", "hcp"),
    )
    best = cands[0]
    assert best.name == "hcp"
    assert (best.a, best.b, best.c) == pytest.approx((a_true, a_true, c_true), abs=0.003)
    assert best.angles_deg == pytest.approx((90.0, 90.0, 120.0))
    assert best.coverage == 1.0
    # Verify EVERY signed HKL in every matched line has the exact same hexagonal d-spacing!
    for m in best.assignments.matches:
        d_ref = m.reflection.d_spacing
        for hh, kk, ll in m.reflection.hkls:
            inv_d2 = (4.0 / 3.0) * (hh * hh + hh * kk + kk * kk) / best.a**2 + ll * ll / best.c**2
            assert 1.0 / sqrt(inv_d2) == pytest.approx(d_ref, rel=1e-6)
            assert not ((hh + 2 * kk) % 3 == 0 and ll % 2 == 1)

    # Primitive hexagonal lattice (including 001 / 003 lines forbidden in HCP).
    a_hex, c_hex = 4.10, 5.60
    h2, k2, l2 = np.indices((4, 4, 6)).reshape(3, -1)
    q_hex = np.unique(
        ((4.0 / 3.0) * (h2**2 + h2 * k2 + k2**2) / a_hex**2 + l2**2 / c_hex**2)[h2 + k2 + l2 > 0]
    )
    obs_hex = _bragg_angles(q_hex[q_hex < 0.45])
    hex_cands = index_peaks(
        obs_hex, two_theta_range=(10, obs_hex[-1] + 2), tolerance_deg=0.08, systems=("hexagonal", "hcp")
    )
    assert hex_cands[0].name == "hexagonal"
    assert (hex_cands[0].a, hex_cands[0].c) == pytest.approx((a_hex, c_hex), abs=0.003)
    assert hex_cands[0].angles_deg == pytest.approx((90.0, 90.0, 120.0))
