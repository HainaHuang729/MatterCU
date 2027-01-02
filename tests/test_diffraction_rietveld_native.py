"""Unit tests for native X-ray instrument I/O, TCH/March-Dollase kernel, and Le Bail."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from mattercu.diffraction.crystal_model import AsymmetricCrystal
from mattercu.diffraction.forward import _friedel_pairs, _it92_coefficients, _structure_factors_squared
from mattercu.diffraction.profile import PowderPattern
from mattercu.diffraction.rietveld_native import (
    InstrumentParams,
    LeBailResult,
    read_instrument_params,
    read_powder_data,
    run_le_bail,
    simulate_rietveld_pattern,
)

_GSAS_VAR_TO_FWHM2 = 8.0 * math.log(2.0) * 1e-4
_TRAPZ = getattr(np, "trapezoid", np.trapz)


def _write_cif(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content.strip() + "\n", encoding="utf-8")
    return path


def _cubic_cif(tmp_path: Path, a: float = 5.431, name: str = "si.cif") -> Path:
    return _write_cif(
        tmp_path,
        name,
        f"""
# data_category: synthetic
data_Si
_cell_length_a {a:.6f}
_cell_length_b {a:.6f}
_cell_length_c {a:.6f}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'F d -3 m:2'
_space_group_IT_number 227
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Si1 Si 0.125 0.125 0.125 1.0 0.006
""",
    )


def _tetragonal_cif(
    tmp_path: Path, a: float = 4.00, c: float = 6.00, name: str = "tetra.cif"
) -> Path:
    return _write_cif(
        tmp_path,
        name,
        f"""
# data_category: synthetic
data_TetraPO
_cell_length_a {a:.6f}
_cell_length_b {a:.6f}
_cell_length_c {c:.6f}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 4/m m m'
_space_group_IT_number 123
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ti1 Ti 0.0 0.0 0.0 1.0 0.005
O1 O 0.5 0.5 0.5 1.0 0.008
""",
    )


def _orthorhombic_cif(
    tmp_path: Path,
    a: float = 8.48,
    b: float = 5.40,
    c: float = 6.96,
    name: str = "ortho.cif",
) -> Path:
    return _write_cif(
        tmp_path,
        name,
        f"""
# data_category: synthetic
data_OrthoTest
_cell_length_a {a:.6f}
_cell_length_b {b:.6f}
_cell_length_c {c:.6f}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P n m a'
_space_group_IT_number 62
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ba1 Ba 0.184 0.25 0.158 1.0 0.007
S1 S 0.438 0.25 0.692 1.0 0.006
O1 O 0.312 0.25 0.543 1.0 0.010
""",
    )


def test_read_instrument_params_gsas1_prm_doublet_and_synchrotron(tmp_path: Path) -> None:
    prm_cu = tmp_path / "cu_lab.prm"
    prm_cu.write_text(
        "\n".join(
            [
                "            123456789012345678901234567890",
                "INS   BANK      1",
                "INS   HTYPE   PXCR",
                "INS  1 ICONS  1.540590  1.544390     -1.25      0.00      0.70         0      0.50",
                "INS  1PRCF 1  3  15  0.001",
                "INS  1PRCF11  2.000D+01 -1.500D+00  3.000D+01  2.500E+00",
                "INS  1PRCF12  1.250E+00  0.000E+00  1.500E-02  1.000E-02",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inst = read_instrument_params(prm_cu)
    assert inst.wavelength == pytest.approx(1.540590)
    assert inst.secondary_wavelength == pytest.approx(1.544390)
    assert inst.secondary_ratio == pytest.approx(0.50)
    assert inst.polarization == pytest.approx(1.0 / (1.0 + 0.70))
    assert inst.azimuth_deg == pytest.approx(0.0)
    assert inst.zero_deg == pytest.approx(-0.0125)
    assert inst.u_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 20.0)
    assert inst.v_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * -1.5)
    assert inst.w_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 30.0)
    assert inst.x_deg == pytest.approx(0.025)
    assert inst.y_deg == pytest.approx(0.0125)
    assert inst.asym == pytest.approx(0.025)

    prm_sync = tmp_path / "sync.prm"
    prm_sync.write_text(
        "\n".join(
            [
                "INS   BANK      1",
                "INS  1 ICONS  0.408000  0.000000      0.50      0.00      0.99         1      0.00",
                "INS  1PRCF11  1.500E+00 -2.000E-01  8.000E-01  6.000E-01",
                "INS  1PRCF12  3.000E-01",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inst_sync = read_instrument_params(prm_sync)
    assert inst_sync.wavelength == pytest.approx(0.408)
    assert inst_sync.secondary_wavelength is None
    assert inst_sync.secondary_ratio == pytest.approx(0.0)
    assert inst_sync.polarization == pytest.approx(0.99)
    assert inst_sync.azimuth_deg == pytest.approx(0.0)
    assert inst_sync.zero_deg == pytest.approx(0.005)
    assert inst_sync.u_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 1.5)
    assert inst_sync.v_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * -0.2)
    assert inst_sync.w_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 0.8)
    assert inst_sync.x_deg == pytest.approx(0.006)
    assert inst_sync.y_deg == pytest.approx(0.003)
    assert inst_sync.asym == pytest.approx(0.0)


def test_read_instrument_params_gsas2_instprm(tmp_path: Path) -> None:
    instprm_sync = tmp_path / "aps11bm.instprm"
    instprm_sync.write_text(
        "\n".join(
            [
                "#GSAS-II instrument parameter file",
                "Type:PXC",
                "Lam:0.41285",
                "Zero:0.0021",
                "Polariz.:0.95",
                "Azimuth:45.0",
                "U:1.163",
                "V:-0.126",
                "W:0.063",
                "X:0.55",
                "Y:0.25",
                "SH/L:0.002",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inst = read_instrument_params(instprm_sync)
    assert inst.wavelength == pytest.approx(0.41285)
    assert inst.secondary_wavelength is None
    assert inst.secondary_ratio == pytest.approx(0.0)
    assert inst.polarization == pytest.approx(0.95)
    assert inst.azimuth_deg == pytest.approx(45.0)
    assert inst.zero_deg == pytest.approx(0.0021)
    assert inst.u_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 1.163)
    assert inst.v_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * -0.126)
    assert inst.w_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 0.063)
    assert inst.x_deg == pytest.approx(0.0055)
    assert inst.y_deg == pytest.approx(0.0025)
    assert inst.asym == pytest.approx(0.002)

    instprm_cu = tmp_path / "cu.instprm"
    instprm_cu.write_text(
        "\n".join(
            [
                "Type:PXC",
                "Lam1:1.5405",
                "Lam2:1.5443",
                "I(L2)/I(L1):0.5",
                "Zero:0.0",
                "Polariz.:0.5",
                "U:10.0",
                "V:-2.0",
                "W:5.0",
                "X:1.2",
                "Y:0.4",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cu = read_instrument_params(instprm_cu)
    assert cu.wavelength == pytest.approx(1.5405)
    assert cu.secondary_wavelength == pytest.approx(1.5443)
    assert cu.secondary_ratio == pytest.approx(0.5)
    assert cu.u_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 10.0)
    assert cu.x_deg == pytest.approx(0.012)


def test_read_instrument_params_validation(tmp_path: Path) -> None:
    bad = tmp_path / "empty.prm"
    bad.write_text("INS   BANK      1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="wavelength"):
        read_instrument_params(bad)

    with pytest.raises(ValueError, match="polarization"):
        InstrumentParams(wavelength=1.5406, polarization=1.5)

    bad_pola = tmp_path / "bad_pola.prm"
    bad_pola.write_text(
        "INS  1 ICONS  1.540590  0.000000  0.00  0.00  -0.20  0  0.00\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="POLA"):
        read_instrument_params(bad_pola)

    with pytest.raises(ValueError, match="azimuth_deg"):
        InstrumentParams(wavelength=1.5406, azimuth_deg=float("nan"))


def test_read_powder_data_formats(tmp_path: Path) -> None:
    # 1. XY / XYE
    xye = tmp_path / "scan.xye"
    xye.write_text(
        "# data_category: published_experiment\n"
        "10.0 100.0 10.0\n"
        "10.1 121.0 11.0\n"
        "10.2 144.0 12.0\n",
        encoding="utf-8",
    )
    pat_xye = read_powder_data(xye)
    assert pat_xye.data_category == "published_experiment"
    np.testing.assert_allclose(pat_xye.two_theta, [10.0, 10.1, 10.2])
    np.testing.assert_allclose(pat_xye.intensity, [100.0, 121.0, 144.0])
    assert pat_xye.sigma is not None
    np.testing.assert_allclose(pat_xye.sigma, [10.0, 11.0, 12.0])

    with pytest.raises(ValueError, match="conflicts"):
        read_powder_data(xye, data_category="synthetic")

    xy = tmp_path / "scan.xy"
    xy.write_text("10.0 100.0\n10.1 121.0\n", encoding="utf-8")
    pat_xy = read_powder_data(xy)
    assert pat_xy.data_category == "unverified_prediction"
    assert pat_xy.sigma is None

    # 2. GSAS-I BANK ... CONST ... STD (fixed 8-char fields, 10 per line)
    std_vals = [100, 0, 225, 16, 49, 64, 81, 144, 169, 196, 256, 256, 289]
    line1 = "".join(f"{v:8d}" for v in std_vals[:10])
    # Genuine GSAS (I2, F6.0) repeat-prefixed field (" 2   256") and standard F8.0
    line2 = " 2   256     289"
    gsa_std = tmp_path / "sample.xra"
    gsa_std.write_text(
        "\n".join(
            [
                "Test GSAS STD powder pattern",
                "BANK 1 13 2 CONST 1000.0 5.0 0 0 STD",
                line1,
                line2,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pat_std = read_powder_data(gsa_std, data_category="published_experiment")
    assert pat_std.data_category == "published_experiment"
    expected_x = (1000.0 + np.arange(13) * 5.0) * 0.01
    np.testing.assert_allclose(pat_std.two_theta, expected_x)
    np.testing.assert_allclose(pat_std.intensity, std_vals)
    assert pat_std.sigma is not None
    np.testing.assert_allclose(pat_std.sigma, np.sqrt(np.maximum(std_vals, 1.0)))

    # 2b. Free-format whitespace-delimited STD line must NOT trigger repeat expansion
    ws_std = tmp_path / "ws_std.gsa"
    ws_std.write_text(
        "\n".join(
            [
                "Whitespace STD regression",
                "BANK 1 3 1 CONST 1000.0 5.0 0 0 STD",
                "12 34.5 67.8",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pat_ws = read_powder_data(ws_std)
    np.testing.assert_allclose(pat_ws.two_theta, [10.0, 10.05, 10.10])
    np.testing.assert_allclose(pat_ws.intensity, [12.0, 34.5, 67.8])
    assert pat_ws.sigma is not None
    np.testing.assert_allclose(pat_ws.sigma, np.sqrt([12.0, 34.5, 67.8]))

    # 3. GSAS-I BANK ... CONST ... ESD (5 pairs per 80-char line)
    esd_pairs = [(100.0, 10.0), (144.0, 12.0), (196.0, 14.0), (256.0, 16.0), (324.0, 18.0), (400.0, 20.0)]
    esd_line1 = "".join(f"{y:8.1f}{s:8.1f}" for y, s in esd_pairs[:5])
    esd_line2 = f"{esd_pairs[5][0]:8.1f}{esd_pairs[5][1]:8.1f}"
    gsa_esd = tmp_path / "sample_esd.gsa"
    gsa_esd.write_text(
        "\n".join(
            [
                "Test GSAS ESD",
                "BANK 1 6 2 CONST 2000.0 2.0 0 0 ESD",
                esd_line1,
                esd_line2,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pat_esd = read_powder_data(gsa_esd)
    assert pat_esd.data_category == "unverified_prediction"
    np.testing.assert_allclose(pat_esd.two_theta, (2000.0 + np.arange(6) * 2.0) * 0.01)
    np.testing.assert_allclose(pat_esd.intensity, [p[0] for p in esd_pairs])
    assert pat_esd.sigma is not None
    np.testing.assert_allclose(pat_esd.sigma, [p[1] for p in esd_pairs])

    # 4. APS 11-BM .fxye (centidegrees -> degrees)
    fxye = tmp_path / "aps11bm.fxye"
    fxye.write_text(
        "\n".join(
            [
                "# data_category: published_experiment",
                "11-BM test",
                "BANK 1 4 4 CONST 350.0 10.0 0 0 FXYE",
                "  350.0   12.5   3.5",
                "  360.0   25.0   5.0",
                "  370.0   50.0   7.0",
                "  380.0   20.0   4.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pat_fxye = read_powder_data(fxye)
    assert pat_fxye.data_category == "published_experiment"
    np.testing.assert_allclose(pat_fxye.two_theta, [3.5, 3.6, 3.7, 3.8])
    np.testing.assert_allclose(pat_fxye.intensity, [12.5, 25.0, 50.0, 20.0])
    assert pat_fxye.sigma is not None
    np.testing.assert_allclose(pat_fxye.sigma, [3.5, 5.0, 7.0, 4.5])

    # Error cases
    bad_fxye = tmp_path / "nobank.fxye"
    bad_fxye.write_text("350.0 10.0 3.0\n360.0 20.0 4.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="BANK"):
        read_powder_data(bad_fxye)

    bad_esd = tmp_path / "badesd.gsa"
    bad_esd.write_text(
        "BANK 1 2 1 CONST 1000.0 5.0 0 0 ESD\n"
        "   100.0     0.0   120.0    10.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sigma|positive"):
        read_powder_data(bad_esd)


def test_simulate_tch_profile_polarization_and_doublet(tmp_path: Path) -> None:
    crys = AsymmetricCrystal.from_cif(_cubic_cif(tmp_path, a=5.431))
    # Isolate Si (111) peak around 28.44 deg (Cu Ka1)
    x = np.linspace(26.0, 31.0, 2501)
    inst = InstrumentParams(
        wavelength=1.54059,
        secondary_wavelength=None,
        polarization=0.5,
        zero_deg=0.05,
        u_deg2=0.02,
        v_deg2=-0.005,
        w_deg2=0.015,
        x_deg=0.04,
        y_deg=0.03,
        asym=0.0,
    )
    bg_coeffs = [100.0, 20.0, -5.0]
    scale = 2.5
    pat = simulate_rietveld_pattern(
        crys, x, inst, scale=scale, background_coeffs=bg_coeffs
    )
    assert pat.data_category == "synthetic"

    # Compute analytic single-line reference (Hill-Howard: NO 1/V^2 factor)
    ps = crys.expand_to_powder_structure()
    coeffs, idx = _it92_coefficients(ps.species)
    hkls, lengths = _friedel_pairs(ps.lattice, 0.30, 0.34)
    f2 = _structure_factors_squared(ps, hkls, lengths, coeffs, idx)
    keep = f2 > 0
    g = float(lengths[keep][0])
    sin_t = g * inst.wavelength / 2.0
    tth = math.degrees(2.0 * math.asin(sin_t))
    theta = math.radians(tth / 2.0)
    cos_2t = 1.0 - 2.0 * sin_t**2
    lp = ((1.0 - inst.polarization) + inst.polarization * cos_2t**2) / (
        sin_t**2 * math.sqrt(1.0 - sin_t**2)
    )
    total_area = scale * float(np.sum(2.0 * f2[keep] * lp))

    hg = math.sqrt(inst.u_deg2 * math.tan(theta) ** 2 + inst.v_deg2 * math.tan(theta) + inst.w_deg2)
    hl = inst.x_deg / math.cos(theta) + inst.y_deg * math.tan(theta)
    h = (
        hg**5
        + 2.69269 * hg**4 * hl
        + 2.42843 * hg**3 * hl**2
        + 4.47163 * hg**2 * hl**3
        + 0.07842 * hg * hl**4
        + hl**5
    ) ** 0.2
    q = hl / h
    eta = 1.36603 * q - 0.47719 * q**2 + 0.11116 * q**3
    dx = x - (tth + inst.zero_deg)
    sig = h / math.sqrt(8.0 * math.log(2.0))
    gam = h / 2.0
    prof = (1.0 - eta) * np.exp(-0.5 * (dx / sig) ** 2) / (math.sqrt(2.0 * math.pi) * sig) + eta * (
        gam / (math.pi * (dx**2 + gam**2))
    )
    u = 2.0 * (x - x[0]) / (x[-1] - x[0]) - 1.0
    bg = np.polynomial.chebyshev.chebval(u, bg_coeffs)
    inside = np.abs(dx) <= 12.0 * h - 1e-6
    outside = np.abs(dx) > 12.0 * h + 1e-6
    np.testing.assert_allclose(
        pat.intensity[inside], bg[inside] + total_area * prof[inside], rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(pat.intensity[outside], bg[outside], rtol=1e-12, atol=1e-12)

    # Polarization factor comparison on Si (422) around 88.0 deg (cos^2(2theta) ~ 0)
    x_hi = np.linspace(85.0, 91.0, 1201)
    inst_lab = InstrumentParams(wavelength=1.54059, polarization=0.5, azimuth_deg=0.0, w_deg2=0.01)
    inst_syn_vert = InstrumentParams(
        wavelength=1.54059, polarization=0.95, azimuth_deg=0.0, w_deg2=0.01
    )
    inst_syn_horiz = InstrumentParams(
        wavelength=1.54059, polarization=0.95, azimuth_deg=90.0, w_deg2=0.01
    )
    y_lab = simulate_rietveld_pattern(crys, x_hi, inst_lab).intensity
    y_syn_vert = simulate_rietveld_pattern(crys, x_hi, inst_syn_vert).intensity
    y_syn_horiz = simulate_rietveld_pattern(crys, x_hi, inst_syn_horiz).intensity
    area_lab = float(_TRAPZ(y_lab, x_hi))
    area_syn_vert = float(_TRAPZ(y_syn_vert, x_hi))
    area_syn_horiz = float(_TRAPZ(y_syn_horiz, x_hi))
    peak_2t = float(x_hi[int(np.argmax(y_lab))])
    c2 = math.cos(math.radians(peak_2t)) ** 2
    expected_vert = (0.95 + (1.0 - 0.95) * c2) / (0.5 * (1.0 + c2))
    expected_horiz = ((1.0 - 0.95) + 0.95 * c2) / (0.5 * (1.0 + c2))
    assert area_syn_vert / area_lab == pytest.approx(expected_vert, rel=1e-3)
    assert area_syn_horiz / area_lab == pytest.approx(expected_horiz, rel=1e-3)

    # Cu Ka1/Ka2 doublet splitting on Si (400) near 69.13 deg
    x_dbl = np.linspace(68.5, 69.8, 1301)
    inst_dbl = InstrumentParams(
        wavelength=1.54059,
        secondary_wavelength=1.54439,
        secondary_ratio=0.5,
        polarization=0.5,
        w_deg2=0.002,
    )
    y_dbl = simulate_rietveld_pattern(crys, x_dbl, inst_dbl).intensity
    d_400 = 5.431 / 4.0
    tth1 = math.degrees(2.0 * math.asin(1.54059 / (2.0 * d_400)))
    tth2 = math.degrees(2.0 * math.asin(1.54439 / (2.0 * d_400)))
    m1 = np.abs(x_dbl - tth1) < 0.08
    m2 = np.abs(x_dbl - tth2) < 0.08
    a1 = float(_TRAPZ(y_dbl[m1], x_dbl[m1]))
    a2 = float(_TRAPZ(y_dbl[m2], x_dbl[m2]))
    assert a2 / a1 == pytest.approx(0.5, rel=0.03)
    assert x_dbl[m1][int(np.argmax(y_dbl[m1]))] == pytest.approx(tth1, abs=0.005)
    assert x_dbl[m2][int(np.argmax(y_dbl[m2]))] == pytest.approx(tth2, abs=0.005)


def test_simulate_asymmetry_preserves_area_and_skews_low_angle(tmp_path: Path) -> None:
    crys = AsymmetricCrystal.from_cif(_tetragonal_cif(tmp_path))
    x_lo = np.linspace(12.0, 17.5, 2201)  # (001) at ~14.75 deg
    x_hi = np.linspace(95.0, 102.0, 1401)  # peaks > 90 deg unaffected
    inst_sym = InstrumentParams(wavelength=1.54059, w_deg2=0.01, asym=0.0)
    inst_asy = InstrumentParams(wavelength=1.54059, w_deg2=0.01, asym=0.06)

    y_sym = simulate_rietveld_pattern(crys, x_lo, inst_sym).intensity
    y_asy = simulate_rietveld_pattern(crys, x_lo, inst_asy).intensity
    area_sym = float(_TRAPZ(y_sym, x_lo))
    area_asy = float(_TRAPZ(y_asy, x_lo))
    assert area_asy == pytest.approx(area_sym, rel=1e-3)

    mean_sym = float(_TRAPZ(x_lo * y_sym, x_lo) / area_sym)
    mean_asy = float(_TRAPZ(x_lo * y_asy, x_lo) / area_asy)
    assert mean_asy < mean_sym - 0.01
    # Negative skewness (low-angle tail)
    var_asy = float(_TRAPZ((x_lo - mean_asy) ** 2 * y_asy, x_lo) / area_asy)
    skew_asy = float(_TRAPZ((x_lo - mean_asy) ** 3 * y_asy, x_lo) / area_asy) / var_asy**1.5
    assert skew_asy < -0.2

    # High-angle > 90 deg remains identical to pure symmetric TCH
    y_hi_sym = simulate_rietveld_pattern(crys, x_hi, inst_sym).intensity
    y_hi_asy = simulate_rietveld_pattern(crys, x_hi, inst_asy).intensity
    np.testing.assert_allclose(y_hi_asy, y_hi_sym, rtol=1e-12, atol=1e-12)


def test_simulate_march_dollase_and_multiphase_additivity(tmp_path: Path) -> None:
    tetra = AsymmetricCrystal.from_cif(_tetragonal_cif(tmp_path, a=4.0, c=6.0))
    inst = InstrumentParams(wavelength=1.54059, w_deg2=0.004)
    # Isolated (001) at ~14.75 deg and (100) at ~22.21 deg
    x_001 = np.linspace(14.0, 15.5, 601)
    x_100 = np.linspace(21.5, 23.0, 601)

    y001_none = simulate_rietveld_pattern(tetra, x_001, inst).intensity
    y001_r1 = simulate_rietveld_pattern(
        tetra, x_001, inst, preferred_orientation=(0, 0, 1), march_r=1.0
    ).intensity
    np.testing.assert_allclose(y001_r1, y001_none, rtol=1e-12, atol=1e-12)

    ratios = []
    r_values = [0.6, 0.8, 1.0, 1.25, 1.6]
    for r_val in r_values:
        y_001 = simulate_rietveld_pattern(
            tetra, x_001, inst, preferred_orientation=(0, 0, 1), march_r=r_val
        ).intensity
        y_100 = simulate_rietveld_pattern(
            tetra, x_100, inst, preferred_orientation=(0, 0, 1), march_r=r_val
        ).intensity
        ratios.append(float(_TRAPZ(y_001, x_001)) / float(_TRAPZ(y_100, x_100)))

    # (00l)/(hk0) scales as r^(-4.5) => strictly decreasing with r
    assert all(ratios[i] > ratios[i + 1] for i in range(len(ratios) - 1))
    for r_val, ratio in zip(r_values, ratios):
        assert ratio / ratios[2] == pytest.approx(r_val**-4.5, rel=1e-3)

    # Multi-phase additivity
    si = AsymmetricCrystal.from_cif(_cubic_cif(tmp_path, a=5.431))
    x = np.linspace(15.0, 60.0, 901)
    bg = [50.0, -5.0, 2.0]
    y_a = simulate_rietveld_pattern(tetra, x, inst, scale=1.0).intensity
    y_b = simulate_rietveld_pattern(si, x, inst, scale=1.0).intensity
    u = 2.0 * (x - x[0]) / (x[-1] - x[0]) - 1.0
    y_bg = np.polynomial.chebyshev.chebval(u, bg)
    y_mix = simulate_rietveld_pattern(
        {"tetra": tetra, "si": si},
        x,
        inst,
        scale={"tetra": 1.3, "si": 0.7},
        background_coeffs=bg,
        preferred_orientation={"tetra": (0, 0, 1)},
        march_r={"tetra": 1.0, "si": 1.0},
    ).intensity
    np.testing.assert_allclose(y_mix, y_bg + 1.3 * y_a + 0.7 * y_b, rtol=1e-10, atol=1e-10)

    with pytest.raises(ValueError, match="march_r"):
        simulate_rietveld_pattern(
            tetra, x_001, inst, preferred_orientation=(0, 0, 1), march_r=0.0
        )
    with pytest.raises(ValueError, match="scale"):
        simulate_rietveld_pattern(tetra, x_001, inst, scale=-1.0)


def test_run_le_bail_orthorhombic_cu_ka_from_perturbed_cell(tmp_path: Path) -> None:
    true_a, true_b, true_c = 8.480, 5.400, 6.960
    true_crys = AsymmetricCrystal.from_cif(
        _orthorhombic_cif(tmp_path, a=true_a, b=true_b, c=true_c, name="true_ortho.cif")
    )
    init_crys = true_crys.with_cell_params([true_a * 1.020, true_b * 1.020, true_c * 1.020])
    true_inst = InstrumentParams(
        wavelength=1.54059,
        secondary_wavelength=1.54439,
        secondary_ratio=0.5,
        polarization=0.5,
        zero_deg=0.04,
        u_deg2=0.015,
        v_deg2=-0.005,
        w_deg2=0.010,
        x_deg=0.02,
        y_deg=0.01,
    )
    x = np.linspace(15.0, 65.0, 2501)
    clean = simulate_rietveld_pattern(
        true_crys, x, true_inst, scale=2.0e-3, background_coeffs=[120.0, -15.0, 8.0]
    )
    rng = np.random.default_rng(42)
    sigma = np.sqrt(np.maximum(clean.intensity, 1.0))
    noisy = clean.intensity + rng.normal(0.0, 0.2 * sigma)
    obs = PowderPattern(x, noisy, sigma=sigma, data_category="synthetic")

    guess_inst = InstrumentParams(
        wavelength=1.54059,
        secondary_wavelength=1.54439,
        secondary_ratio=0.5,
        polarization=0.5,
        zero_deg=0.0,
        u_deg2=0.01,
        v_deg2=0.0,
        w_deg2=0.012,
        x_deg=0.01,
        y_deg=0.0,
    )
    res = run_le_bail(init_crys, obs, guess_inst, prescale_cell=True, background_terms=4)
    assert isinstance(res, LeBailResult)
    assert res.data_category == "unverified_prediction"
    assert res.calculated.shape == x.shape
    assert res.background.shape == x.shape
    assert res.residual.shape == x.shape
    assert res.rwp_percent < 2.0
    assert math.isfinite(res.rp_percent) and math.isfinite(res.gof)

    for got, exp in zip(res.crystal.free_cell_values(), (true_a, true_b, true_c)):
        assert abs(got - exp) / exp < 5e-4  # < 0.05%


def test_run_le_bail_synchrotron_short_wavelength_from_perturbed_cell(tmp_path: Path) -> None:
    true_a = 5.431
    true_crys = AsymmetricCrystal.from_cif(
        _cubic_cif(tmp_path, a=true_a, name="true_si.cif")
    )
    init_crys = true_crys.with_cell_params([true_a * 1.018])
    true_inst = InstrumentParams(
        wavelength=0.408,
        secondary_wavelength=None,
        polarization=0.95,
        zero_deg=0.015,
        u_deg2=0.008,
        v_deg2=-0.001,
        w_deg2=0.0012,
        x_deg=0.006,
        y_deg=0.004,
    )
    x = np.linspace(3.5, 24.5, 4201)
    clean = simulate_rietveld_pattern(
        true_crys, x, true_inst, scale=1.5e-2, background_coeffs=[80.0, -10.0, 4.0]
    )
    rng = np.random.default_rng(7)
    sigma = np.sqrt(np.maximum(clean.intensity, 1.0))
    noisy = clean.intensity + rng.normal(0.0, 0.2 * sigma)
    obs = PowderPattern(x, noisy, sigma=sigma, data_category="synthetic")

    guess_inst = InstrumentParams(
        wavelength=0.408,
        secondary_wavelength=None,
        polarization=0.95,
        zero_deg=0.0,
        u_deg2=0.005,
        v_deg2=0.0,
        w_deg2=0.002,
        x_deg=0.005,
        y_deg=0.0,
    )
    res = run_le_bail(init_crys, obs, guess_inst, prescale_cell=True, background_terms=4)
    assert res.rwp_percent < 2.0
    got_a = float(res.crystal.free_cell_values()[0])
    assert abs(got_a - true_a) / true_a < 5e-4  # < 0.05%

    sliced = run_le_bail(
        init_crys,
        obs,
        guess_inst,
        two_theta_range=(4.0, 22.0),
        prescale_cell=True,
        background_terms=4,
    )
    assert sliced.calculated.shape[0] < x.shape[0]
    assert sliced.rwp_percent < 2.0
    assert abs(float(sliced.crystal.free_cell_values()[0]) - true_a) / true_a < 5e-4


def test_le_bail_result_rejects_nonfinite_metrics_and_arrays(tmp_path: Path) -> None:
    crys = AsymmetricCrystal.from_cif(_cubic_cif(tmp_path, a=5.431))
    inst = InstrumentParams(wavelength=1.54059)
    zeros = np.zeros(3, dtype=float)
    with pytest.raises(ValueError, match="rwp_percent"):
        LeBailResult(crys, inst, float("nan"), 1.0, 1.0, zeros, zeros, zeros, zeros)
    with pytest.raises(ValueError, match="rp_percent"):
        LeBailResult(crys, inst, 1.0, float("inf"), 1.0, zeros, zeros, zeros, zeros)
    with pytest.raises(ValueError, match="gof"):
        LeBailResult(crys, inst, 1.0, 1.0, -0.1, zeros, zeros, zeros, zeros)
    bad = np.array([0.0, float("nan"), 1.0], dtype=float)
    for kw in ("calculated", "background", "residual", "reflection_intensities"):
        kwargs = {
            "calculated": zeros,
            "background": zeros,
            "residual": zeros,
            "reflection_intensities": zeros,
        }
        kwargs[kw] = bad
        with pytest.raises(ValueError, match=kw):
            LeBailResult(crys, inst, 1.0, 1.0, 1.0, **kwargs)
