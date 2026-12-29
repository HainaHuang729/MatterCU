"""Synthetic line-position checks for candidate indexing."""

from dataclasses import replace
from math import radians, sin, sqrt

import pytest

from mattercu.diffraction.forward import Reflection
from mattercu.diffraction.indexing import match_peaks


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
