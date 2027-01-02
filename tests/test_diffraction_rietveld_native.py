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
    refine_rietveld_native,
    run_le_bail,
    simulate_rietveld_pattern,
)
from mattercu.diffraction.uncertainty import CellEstimate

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
    # GSAS-I Type 3 CW pseudo-Voigt + FCJ (PRCF11: GU,GV,GW,GP; PRCF12: LX,LY,S/L,H/L)
    # and true IPOLA convention: IPOLA=0 -> linear fraction p, IPOLA=1 -> K=cos^2(2theta_m) -> 1/(1+K)
    prm_cu = tmp_path / "cu_lab.prm"
    prm_cu.write_text(
        "\n".join(
            [
                "            123456789012345678901234567890",
                "INS   BANK      1",
                "INS   HTYPE   PXCR",
                "INS  1 IRAD   1",
                "INS  1 ICONS  1.540590  1.544390     -1.25      0.00      0.70    0      0.50",
                "INS  1PRCF1   3  15  0.001",
                "INS  1PRCF11  2.000D+00 -2.000D+00  5.000D+00  1.000E-01",
                "INS  1PRCF12  0.000E+00  0.000E+00  1.500E-02  1.500E-02",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inst = read_instrument_params(prm_cu)
    assert inst.wavelength == pytest.approx(1.540590)
    assert inst.secondary_wavelength == pytest.approx(1.544390)
    assert inst.secondary_ratio == pytest.approx(0.50)
    assert inst.polarization == pytest.approx(0.70)
    assert inst.azimuth_deg == pytest.approx(0.0)
    assert inst.zero_deg == pytest.approx(-0.0125)
    assert inst.u_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 2.0)
    assert inst.v_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * -2.0)
    assert inst.w_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 5.0)
    assert inst.p_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 0.1)
    assert inst.x_deg == pytest.approx(0.0)
    assert inst.y_deg == pytest.approx(0.0)
    assert inst.asym == pytest.approx(0.03)

    # Type 3 with nonzero LX, LY
    prm_t3 = tmp_path / "type3_lxly.prm"
    prm_t3.write_text(
        "\n".join(
            [
                "INS   HTYPE   PXCR",
                "INS  1 ICONS  1.540590  0.000000      0.00      0.00      0.50    0      0.00",
                "INS  1PRCF1   3  15  0.001",
                "INS  1PRCF11  10.0  0.0  10.0  0.0",
                "INS  1PRCF12  2.5  1.25  0.0  0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inst_t3 = read_instrument_params(prm_t3)
    assert inst_t3.polarization == pytest.approx(0.50)
    assert inst_t3.x_deg == pytest.approx(0.025)
    assert inst_t3.y_deg == pytest.approx(0.0125)
    assert inst_t3.p_deg2 == pytest.approx(0.0)
    assert inst_t3.asym == pytest.approx(0.0)

    # IPOLA=1 monochromator coefficient K=0.7 -> 1 / (1 + 0.7)
    prm_mono = tmp_path / "mono.prm"
    prm_mono.write_text(
        "\n".join(
            [
                "INS   BANK      1",
                "INS   HTYPE   PXCR",
                "INS  1 ICONS  1.540590  0.000000      0.50      0.00      0.70    1      0.00",
                "INS  1PRCF1   2  15  0.001",
                "INS  1PRCF11  1.500E+00 -2.000E-01  8.000E-01  6.000E-01",
                "INS  1PRCF12  3.000E-01",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inst_mono = read_instrument_params(prm_mono)
    assert inst_mono.wavelength == pytest.approx(1.540590)
    assert inst_mono.secondary_wavelength is None
    assert inst_mono.secondary_ratio == pytest.approx(0.0)
    assert inst_mono.polarization == pytest.approx(1.0 / 1.7)
    assert inst_mono.azimuth_deg == pytest.approx(0.0)
    assert inst_mono.zero_deg == pytest.approx(0.005)
    assert inst_mono.u_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 1.5)
    assert inst_mono.v_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * -0.2)
    assert inst_mono.w_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 0.8)
    assert inst_mono.p_deg2 == pytest.approx(0.0)
    assert inst_mono.x_deg == pytest.approx(0.006)
    assert inst_mono.y_deg == pytest.approx(0.003)
    assert inst_mono.asym == pytest.approx(0.0)

    # Synchrotron IPOLA=0 with POLA=0.99 and DETAZM=90.0
    prm_sync = tmp_path / "sync.prm"
    prm_sync.write_text(
        "\n".join(
            [
                "INS   BANK      1",
                "INS   HTYPE   PXCR",
                "INS  1 ICONS  0.408000  0.000000      0.50      0.00      0.99    0      0.00",
                "INS  1 DETAZM   90.0",
                "INS  1PRCF1   2  15  0.001",
                "INS  1PRCF11  1.500E+00 -2.000E-01  8.000E-01  6.000E-01",
                "INS  1PRCF12  3.000E-01",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inst_sync = read_instrument_params(prm_sync)
    assert inst_sync.wavelength == pytest.approx(0.408)
    assert inst_sync.polarization == pytest.approx(0.99)
    assert inst_sync.azimuth_deg == pytest.approx(90.0)
    assert inst_sync.x_deg == pytest.approx(0.006)
    assert inst_sync.y_deg == pytest.approx(0.003)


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

    with pytest.raises(ValueError, match="p_deg2"):
        InstrumentParams(wavelength=1.5406, p_deg2=-0.01)

    bad_mono = tmp_path / "bad_mono.prm"
    bad_mono.write_text(
        "INS  1 ICONS  1.540590  0.000000      0.00      0.00     -0.20    1      0.00\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="POLA"):
        read_instrument_params(bad_mono)

    bad_ptype = tmp_path / "bad_ptype.prm"
    bad_ptype.write_text(
        "INS  1 ICONS  1.540590  0.000000      0.00      0.00      0.50    0      0.00\n"
        "INS  1PRCF1   4  15  0.001\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="profile"):
        read_instrument_params(bad_ptype)

    bad_fcj = tmp_path / "bad_fcj.prm"
    bad_fcj.write_text(
        "INS  1 ICONS  1.540590  0.000000      0.00      0.00      0.50    0      0.00\n"
        "INS  1PRCF1   3  15  0.001\n"
        "INS  1PRCF11  2.0 -2.0 5.0 0.0\n"
        "INS  1PRCF12  0.0  0.0 -0.01 0.01\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nonnegative"):
        read_instrument_params(bad_fcj)


def test_read_instrument_params_hardening_and_radiation_guards(tmp_path: Path) -> None:
    # Fixed-column ICONS with blank slots 3 and 5 must NOT shift POLA or RATIO;
    # Bank 2 must be ignored when Bank 1 is present.
    blank_slots = tmp_path / "blank_slots.prm"
    blank_slots.write_text(
        "\n".join(
            [
                "INS   BANK      2",
                "INS   HTYPE   PXCR",
                "INS  1 ICONS  1.540590  1.544390      0.00                0.75           0.50",
                "INS  1PRCF1   3  15  0.001",
                "INS  1PRCF11  2.0 -2.0 5.0 0.2",
                "INS  1PRCF12  1.0  0.5  0.01  0.02",
                "INS  2 ICONS  0.710730  0.000000      5.00      0.00      0.10    0      0.00",
                "INS  2PRCF11  99.0  0.0  99.0  0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inst = read_instrument_params(blank_slots)
    assert inst.wavelength == pytest.approx(1.540590)
    assert inst.secondary_wavelength == pytest.approx(1.544390)
    assert inst.polarization == pytest.approx(0.75)
    assert inst.secondary_ratio == pytest.approx(0.50)
    assert inst.u_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 2.0)
    assert inst.p_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 0.2)
    assert inst.x_deg == pytest.approx(0.01)
    assert inst.y_deg == pytest.approx(0.005)
    assert inst.asym == pytest.approx(0.03)

    # Neutron / TOF guards in .prm
    for label, text in (
        ("pncr", "INS   HTYPE   PNCR\nINS  1 ICONS  1.540590\n"),
        ("pxt", "INS   HTYPE   PXT \nINS  1 ICONS  1.540590\n"),
        ("irad0_no_htype", "INS  1 IRAD   0\nINS  1 ICONS  1.540590\n"),
    ):
        p = tmp_path / f"bad_{label}.prm"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="PXC|neutron"):
            read_instrument_params(p)

    # Semicolon-delimited .instprm + bank isolation + P term
    semi = tmp_path / "semi.instprm"
    semi.write_text(
        "\n".join(
            [
                "#GSAS-II instrument parameter file",
                "Type:PXC; Lam:0.41285; Zero:0.001; Polariz.:0.95",
                "U:1.0; V:-0.1; W:0.2; P:0.5; X:0.3; Y:0.4; SH/L:0.002",
                "#GSAS-II instrument parameter file",
                "Type:PXC; Lam:1.54059; Zero:0.5; U:99.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inst_semi = read_instrument_params(semi)
    assert inst_semi.wavelength == pytest.approx(0.41285)
    assert inst_semi.zero_deg == pytest.approx(0.001)
    assert inst_semi.polarization == pytest.approx(0.95)
    assert inst_semi.p_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 0.5)
    assert inst_semi.u_deg2 == pytest.approx(_GSAS_VAR_TO_FWHM2 * 1.0)
    assert inst_semi.asym == pytest.approx(0.002)

    # Non-PXC .instprm and nonzero Z rejected
    for label, text, pat in (
        ("pnc", "Type:PNC\nLam:1.54\n", "PXC"),
        ("pnt", "Type:PNT\nLam:1.54\n", "PXC"),
        ("pxt", "Type:PXT\nLam:1.54\n", "PXC"),
        ("missing_type", "Lam:1.54\n", "PXC"),
        ("nonzero_z", "Type:PXC\nLam:1.54\nZ:0.25\n", "Z"),
    ):
        p = tmp_path / f"bad_{label}.instprm"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=pat):
            read_instrument_params(p)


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

    # 2. GSAS-I BANK ... CONST ... STD (fixed 8-char (I2, F6.0) detector-counter fields)
    std_vals = [100, 0, 225, 16, 49, 64, 81, 144, 169, 196, 256, 289]
    line1 = "".join(f"{v:8d}" for v in std_vals[:10])
    # Genuine GSAS-I (I2, F6.0): N_ctr=2 for intensity 256, N_ctr=1 (blank) for intensity 289
    line2 = " 2   256     289"
    expected_ncounters = np.array([1] * 10 + [2, 1], dtype=float)
    gsa_std = tmp_path / "sample.xra"
    gsa_std.write_text(
        "\n".join(
            [
                "Test GSAS STD powder pattern",
                "BANK 1 12 2 CONST 1000.0 5.0 0 0 STD",
                line1,
                line2,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pat_std = read_powder_data(gsa_std, data_category="published_experiment")
    assert pat_std.data_category == "published_experiment"
    expected_x = (1000.0 + np.arange(12) * 5.0) * 0.01
    np.testing.assert_allclose(pat_std.two_theta, expected_x)
    np.testing.assert_allclose(pat_std.intensity, std_vals)
    assert pat_std.sigma is not None
    np.testing.assert_allclose(
        pat_std.sigma, np.sqrt(np.maximum(std_vals, 1.0) / expected_ncounters)
    )

    # 2a. Full-width (I2, F6.0) without separating space: " 2123456" -> N_ctr=2, I=123456
    full_std = tmp_path / "full_std.gsa"
    full_std.write_text(
        "Full-width STD\nBANK 1 2 1 CONST 1000.0 5.0 0 0 STD\n 2123456     289\n",
        encoding="utf-8",
    )
    pat_full = read_powder_data(full_std)
    np.testing.assert_allclose(pat_full.intensity, [123456.0, 289.0])
    assert pat_full.sigma is not None
    np.testing.assert_allclose(pat_full.sigma, [math.sqrt(123456.0 / 2.0), math.sqrt(289.0)])

    # 2b. Free-format whitespace-delimited STD line must NOT trigger (I2, F6.0) misparsing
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

    # High-angle > 90 deg reverses asymmetry toward HIGHER 2theta while conserving area
    y_hi_sym = simulate_rietveld_pattern(crys, x_hi, inst_sym).intensity
    y_hi_asy = simulate_rietveld_pattern(crys, x_hi, inst_asy).intensity
    area_hi_sym = float(_TRAPZ(y_hi_sym, x_hi))
    area_hi_asy = float(_TRAPZ(y_hi_asy, x_hi))
    assert area_hi_asy == pytest.approx(area_hi_sym, rel=1e-3)
    mean_hi_sym = float(_TRAPZ(x_hi * y_hi_sym, x_hi) / area_hi_sym)
    mean_hi_asy = float(_TRAPZ(x_hi * y_hi_asy, x_hi) / area_hi_asy)
    assert mean_hi_asy > mean_hi_sym + 1e-4


def test_fcj_adaptive_narrow_peak_and_high_angle_reversal() -> None:
    from mattercu.diffraction.rietveld_native import (
        _accumulate_profile_chunks,
        _eval_pv_component,
        _fcj_shifts_and_weights,
        _tch_fwhm_eta,
    )

    # 1. Narrow low-angle peak (2theta=5 deg, FWHM=0.04 deg, asym=0.03):
    # single local maximum (no ripples) and < 0.5% relative L2 error vs 256-pt reference.
    tth0 = 5.0
    inst = InstrumentParams(wavelength=0.408, u_deg2=0.0, v_deg2=0.0, w_deg2=0.04**2, asym=0.03)
    x = np.linspace(4.55, 5.15, 2401)
    y_got = _accumulate_profile_chunks(x, np.array([tth0]), np.array([1.0]), inst)
    assert float(_TRAPZ(y_got, x)) == pytest.approx(1.0, rel=1e-2)
    # Count strict local maxima above tiny noise floor
    thresh = 1e-3 * float(np.max(y_got))
    dy = np.diff(y_got)
    peaks = np.flatnonzero((dy[:-1] > 0.0) & (dy[1:] <= 0.0) & (y_got[1:-1] > thresh))
    assert len(peaks) == 1, f"Expected 1 local maximum, found {len(peaks)} at {x[peaks + 1]}"

    # 256-point Gauss-Legendre exact reference
    h_arr, eta_arr, _ = _tch_fwhm_eta(np.array([tth0]), inst)
    s_ref, w_ref = _fcj_shifts_and_weights(np.array([tth0]), inst.asym, 256)
    y_ref = np.zeros_like(x)
    for m in range(256):
        y_ref += w_ref[0, m] * _eval_pv_component(x - tth0 - s_ref[0, m], h_arr[0], eta_arr[0])
    rel_l2 = float(np.linalg.norm(y_got - y_ref) / np.linalg.norm(y_ref))
    assert rel_l2 < 5e-3

    # 2. 2theta == 90 deg is identically symmetric; 2theta == 140 deg reverses toward higher 2theta
    x90 = np.linspace(89.5, 90.5, 1001)
    inst90_sym = InstrumentParams(wavelength=1.54059, u_deg2=0.0, v_deg2=0.0, w_deg2=0.01, asym=0.0)
    inst90_asy = InstrumentParams(wavelength=1.54059, u_deg2=0.0, v_deg2=0.0, w_deg2=0.01, asym=0.05)
    np.testing.assert_allclose(
        _accumulate_profile_chunks(x90, np.array([90.0]), np.array([1.0]), inst90_asy),
        _accumulate_profile_chunks(x90, np.array([90.0]), np.array([1.0]), inst90_sym),
        rtol=1e-12,
        atol=1e-12,
    )

    x140 = np.linspace(139.0, 141.5, 2501)
    y140_sym = _accumulate_profile_chunks(x140, np.array([140.0]), np.array([1.0]), inst90_sym)
    y140_asy = _accumulate_profile_chunks(x140, np.array([140.0]), np.array([1.0]), inst90_asy)
    a140_sym = float(_TRAPZ(y140_sym, x140))
    a140_asy = float(_TRAPZ(y140_asy, x140))
    m140_sym = float(_TRAPZ(x140 * y140_sym, x140) / a140_sym)
    m140_asy = float(_TRAPZ(x140 * y140_asy, x140) / a140_asy)
    assert a140_asy == pytest.approx(a140_sym, rel=1e-3)
    assert m140_asy > m140_sym + 0.01
    v140 = float(_TRAPZ((x140 - m140_asy) ** 2 * y140_asy, x140) / a140_asy)
    skew140 = float(_TRAPZ((x140 - m140_asy) ** 3 * y140_asy, x140) / a140_asy) / v140**1.5
    assert skew140 > 0.05
    # Verify exact odd anti-symmetry of FCJ skewness across 90 deg (40 deg vs 140 deg)
    x40 = np.linspace(38.5, 41.0, 2501)
    y40_asy = _accumulate_profile_chunks(x40, np.array([40.0]), np.array([1.0]), inst90_asy)
    a40 = float(_TRAPZ(y40_asy, x40))
    m40 = float(_TRAPZ(x40 * y40_asy, x40) / a40)
    v40 = float(_TRAPZ((x40 - m40) ** 2 * y40_asy, x40) / a40)
    skew40 = float(_TRAPZ((x40 - m40) ** 3 * y40_asy, x40) / a40) / v40**1.5
    assert skew140 == pytest.approx(-skew40, rel=1e-3)

    # 3. Ultra-low-angle cone cutoff (2theta=0.5 deg, asym=0.03): zero pile-up spike near 0
    x_low = np.linspace(0.001, 0.9, 1800)
    inst_cut = InstrumentParams(wavelength=0.408, u_deg2=0.0, v_deg2=0.0, w_deg2=0.04**2, asym=0.03)
    y_cut = _accumulate_profile_chunks(x_low, np.array([0.5]), np.array([1.0]), inst_cut)
    assert np.all(np.isfinite(y_cut))
    assert float(_TRAPZ(y_cut, x_low)) == pytest.approx(1.0, rel=2e-2)
    assert float(np.max(y_cut)) > float(y_cut[0]) * 5.0
    dy_cut = np.diff(y_cut)
    peaks_cut = np.flatnonzero(
        (dy_cut[:-1] > 0.0) & (dy_cut[1:] <= 0.0) & (y_cut[1:-1] > 1e-3 * float(np.max(y_cut)))
    )
    assert len(peaks_cut) == 1


def test_profile_positivity_and_bernstein_roundtrip() -> None:
    from mattercu.diffraction.rietveld_native import (
        _bernstein_to_uvw,
        _uvw_to_bernstein,
        _validate_profile_positivity,
    )

    # Endpoint-positive (t0=tan(10)=0.176, t1=tan(30)=0.577) but interior-negative at t*=0.4!
    with pytest.raises(ValueError, match="Gaussian"):
        _validate_profile_positivity(1.0, -0.8, 0.16, 0.0, 0.0, 20.0, 60.0)

    # Valid with P > 0 rescuing marginal W=0
    _validate_profile_positivity(0.01, -0.002, 0.0, 0.0, 0.0, 10.0, 80.0, p_deg2=0.005)

    # Negative Lorentzian width on fitted window rejected
    with pytest.raises(ValueError, match="Lorentzian"):
        _validate_profile_positivity(0.01, 0.0, 0.01, -0.01, 0.01, 10.0, 60.0)

    # Bernstein <-> UVW exact round-trip (with and without p_deg2)
    t0 = math.tan(math.radians(5.0))
    t1 = math.tan(math.radians(45.0))
    for u, v, w, p in ((0.015, -0.005, 0.010, 0.0), (0.02, -0.008, 0.006, 0.003)):
        b0, delta1, b2 = _uvw_to_bernstein(u, v, w, t0, t1, p_deg2=p)
        u2, v2, w2 = _bernstein_to_uvw(b0, delta1, b2, t0, t1, p_deg2=p)
        assert u2 == pytest.approx(u, rel=1e-10, abs=1e-12)
        assert v2 == pytest.approx(v, rel=1e-10, abs=1e-12)
        assert w2 == pytest.approx(w, rel=1e-10, abs=1e-12)

    # All Bernstein domain corners satisfy H_G^2 >= min_hg2 everywhere
    min_hg2 = 1e-6
    for b0 in (min_hg2, 0.01, 1.0):
        for b2 in (min_hg2, 0.01, 1.0):
            for delta1 in (0.0, 0.001, 1.0, 20.0):
                u, v, w = _bernstein_to_uvw(b0, delta1, b2, t0, t1, p_deg2=0.001, min_hg2=min_hg2)
                _validate_profile_positivity(u, v, w, 0.0, 0.0, 10.0, 90.0, p_deg2=0.001, min_hg2=min_hg2)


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


def _write_xye(path: Path, pattern: PowderPattern, sigma: np.ndarray, *, data_category: str = "synthetic") -> Path:
    lines = [f"# data_category: {data_category}"]
    for x_val, y_val, s_val in zip(pattern.two_theta, pattern.intensity, sigma):
        lines.append(f"{float(x_val):.6f} {float(y_val):.6f} {float(s_val):.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _cu_cif(tmp_path: Path, a: float = 3.615, u_iso: float = 0.007, name: str = "cu.cif") -> Path:
    return _write_cif(
        tmp_path,
        name,
        f"""
# data_category: synthetic
data_Cu
_cell_length_a {a:.6f}
_cell_length_b {a:.6f}
_cell_length_c {a:.6f}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'F m -3 m'
_space_group_IT_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Cu1 Cu 0.0 0.0 0.0 1.0 {u_iso:.6f}
""",
    )


def _mgo_cif(tmp_path: Path, a: float = 4.212, u_iso: float = 0.005, name: str = "mgo.cif") -> Path:
    return _write_cif(
        tmp_path,
        name,
        f"""
# data_category: synthetic
data_MgO
_cell_length_a {a:.6f}
_cell_length_b {a:.6f}
_cell_length_c {a:.6f}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'F m -3 m'
_space_group_IT_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Mg1 Mg 0.0 0.0 0.0 1.0 {u_iso:.6f}
O1 O 0.5 0.5 0.5 1.0 {u_iso:.6f}
""",
    )


def test_refine_rietveld_native_single_phase_full_recovery(tmp_path: Path) -> None:
    import json

    true_a, true_b, true_c = 8.480, 5.400, 6.960
    true_u = 0.020
    true_ba_x = 0.184
    true_cif = _write_cif(
        tmp_path,
        "ortho_true.cif",
        f"""
# data_category: synthetic
data_OrthoTrue
_cell_length_a {true_a:.6f}
_cell_length_b {true_b:.6f}
_cell_length_c {true_c:.6f}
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
Ba1 Ba {true_ba_x:.6f} 0.25 0.158 1.0 {true_u:.6f}
S1 S 0.438 0.25 0.692 1.0 {true_u:.6f}
O1 O 0.312 0.25 0.543 1.0 {true_u:.6f}
""",
    )
    start_cif = _write_cif(
        tmp_path,
        "ortho_start.cif",
        f"""
# data_category: synthetic
data_OrthoStart
_cell_length_a {true_a * 1.018:.6f}
_cell_length_b {true_b * 1.018:.6f}
_cell_length_c {true_c * 1.018:.6f}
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
Ba1 Ba {true_ba_x + 0.025:.6f} 0.25 0.158 1.0 0.005000
S1 S 0.438 0.25 0.692 1.0 0.005000
O1 O 0.312 0.25 0.543 1.0 0.005000
""",
    )
    true_crys = AsymmetricCrystal.from_cif(true_cif)
    true_inst = InstrumentParams(
        wavelength=1.54059,
        secondary_wavelength=1.54439,
        secondary_ratio=0.5,
        polarization=0.5,
        zero_deg=0.08,
        u_deg2=0.015,
        v_deg2=-0.005,
        w_deg2=0.010,
        x_deg=0.02,
        y_deg=0.01,
    )
    x = np.linspace(15.0, 75.0, 2401)
    clean = simulate_rietveld_pattern(
        true_crys, x, true_inst, scale=2.0e-3, background_coeffs=[120.0, -15.0, 8.0]
    )
    rng = np.random.default_rng(123)
    sigma = np.sqrt(np.maximum(clean.intensity, 1.0))
    obs = PowderPattern(
        x, clean.intensity + rng.normal(0.0, 0.15 * sigma), sigma=sigma, data_category="synthetic"
    )
    xye_path = _write_xye(tmp_path / "ortho.xye", obs, sigma)

    guess_inst = InstrumentParams(
        wavelength=1.54059,
        secondary_wavelength=1.54439,
        secondary_ratio=0.5,
        polarization=0.5,
        zero_deg=0.0,
        u_deg2=0.010,
        v_deg2=0.0,
        w_deg2=0.012,
        x_deg=0.01,
        y_deg=0.0,
    )
    out_dir = tmp_path / "out_single"
    report = refine_rietveld_native(
        start_cif,
        xye_path,
        guess_inst,
        out_dir=out_dir,
        prescale_cell=True,
        refine_shift=True,
        background_degree=4,
    )
    assert report["status"] == "completed"
    assert report["engine"] == "mattercu_native"
    assert report["rwp_percent"] < 2.0
    assert (out_dir / "fit.tsv").is_file()
    assert (out_dir / "summary.json").is_file()
    refined_cif = out_dir / "refined_ortho_start.cif"
    assert refined_cif.is_file()
    summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
    loaded = json.loads(summary_text)
    assert loaded["status"] == "completed"

    # CellEstimate compatibility
    est = CellEstimate.from_rietveld(report, "ortho_start", reviewed=True)
    for got, exp in zip(est.values[:3], (true_a, true_b, true_c)):
        assert abs(got - exp) / exp < 5e-4  # < 0.05%

    refined = AsymmetricCrystal.from_cif(refined_cif)
    ba1 = next(s for s in refined.sites if s.label == "Ba1")
    assert abs(float(ba1.fract_xyz[0]) - true_ba_x) < 0.003
    for site in refined.sites:
        assert abs(site.u_iso - true_u) < 0.005

    true_rho = true_crys.density_g_cm3()
    got_rho = float(report["densities_g_cm3"]["ortho_start"])
    assert abs(got_rho - true_rho) / true_rho < 2e-3  # < 0.2%
    assert report["weight_fractions"]["ortho_start"] == pytest.approx(1.0)
    assert report["weight_fraction_sd"]["ortho_start"] == pytest.approx(0.0)


def test_refine_rietveld_native_multiphase_hill_howard_qpa(tmp_path: Path) -> None:
    import gemmi

    cu_true_cif = _cu_cif(tmp_path, a=3.615, name="cu_true.cif")
    mgo_true_cif = _mgo_cif(tmp_path, a=4.212, name="mgo_true.cif")
    cu_start_cif = _cu_cif(tmp_path, a=3.615 * 1.003, name="cu_start.cif")
    mgo_start_cif = _mgo_cif(tmp_path, a=4.212 * 0.997, name="mgo_start.cif")
    cu_true = AsymmetricCrystal.from_cif(cu_true_cif)
    mgo_true = AsymmetricCrystal.from_cif(mgo_true_cif)

    def _mv(crys: AsymmetricCrystal) -> float:
        vol = float(gemmi.UnitCell(*crys.cell.tolist()).volume)
        return crys.cell_mass_amu() * vol

    overall = 2.5e3
    s_cu = overall * 0.70 / _mv(cu_true)
    s_mgo = overall * 0.30 / _mv(mgo_true)
    inst = InstrumentParams(
        wavelength=1.54059,
        secondary_wavelength=1.54439,
        secondary_ratio=0.5,
        polarization=0.5,
        zero_deg=0.0,
        u_deg2=0.015,
        v_deg2=-0.005,
        w_deg2=0.012,
        x_deg=0.02,
        y_deg=0.01,
    )
    x = np.linspace(30.0, 95.0, 2601)
    clean = simulate_rietveld_pattern(
        {"cu": cu_true, "mgo": mgo_true},
        x,
        inst,
        scale={"cu": s_cu, "mgo": s_mgo},
        background_coeffs=[100.0, -10.0, 3.0],
    )
    rng = np.random.default_rng(99)
    sigma = np.sqrt(np.maximum(clean.intensity, 1.0))
    obs = PowderPattern(
        x, clean.intensity + rng.normal(0.0, 0.2 * sigma), sigma=sigma, data_category="synthetic"
    )
    out_dir = tmp_path / "out_qpa"
    report = refine_rietveld_native(
        {"cu": cu_start_cif, "mgo": mgo_start_cif},
        obs,
        inst,
        out_dir=out_dir,
        background_degree=3,
    )
    assert report["status"] == "completed"
    assert report["rwp_percent"] < 2.0
    wf = report["weight_fractions"]
    wfsd = report["weight_fraction_sd"]
    assert wf["cu"] == pytest.approx(0.70, abs=0.01)
    assert wf["mgo"] == pytest.approx(0.30, abs=0.01)
    assert wf["cu"] + wf["mgo"] == pytest.approx(1.0, abs=1e-9)
    assert math.isfinite(wfsd["cu"]) and wfsd["cu"] > 0.0
    assert math.isfinite(wfsd["mgo"]) and wfsd["mgo"] > 0.0
    assert (out_dir / "refined_cu.cif").is_file()
    assert (out_dir / "refined_mgo.cif").is_file()
    CellEstimate.from_rietveld(report, "cu", reviewed=True)
    CellEstimate.from_rietveld(report, "mgo", reviewed=True)


def test_refine_rietveld_native_march_dollase_preferred_orientation(tmp_path: Path) -> None:
    cif = _tetragonal_cif(tmp_path, a=4.0, c=6.0, name="tetra_po.cif")
    crys = AsymmetricCrystal.from_cif(cif)
    inst = InstrumentParams(
        wavelength=1.54059,
        polarization=0.5,
        u_deg2=0.012,
        v_deg2=-0.003,
        w_deg2=0.010,
        x_deg=0.015,
        y_deg=0.01,
    )
    x = np.linspace(12.0, 75.0, 2521)
    true_r = 0.72
    clean = simulate_rietveld_pattern(
        crys,
        x,
        inst,
        scale=0.1,
        background_coeffs=[50.0, -5.0],
        preferred_orientation=(0, 0, 1),
        march_r=true_r,
    )
    sigma = np.sqrt(np.maximum(clean.intensity, 1.0))
    obs = PowderPattern(x, clean.intensity, sigma=sigma, data_category="synthetic")

    no_po = refine_rietveld_native(
        cif, obs, inst, out_dir=tmp_path / "out_no_po", background_degree=2
    )
    assert no_po["rwp_percent"] > 10.0

    with_po = refine_rietveld_native(
        cif,
        obs,
        inst,
        out_dir=tmp_path / "out_with_po",
        preferred_orientation=(0, 0, 1),
        background_degree=2,
    )
    assert with_po["status"] == "completed"
    assert with_po["rwp_percent"] < 1.0
    got_r = float(with_po["march_r"]["tetra_po"])
    assert abs(got_r - true_r) < 0.03


def test_refine_rietveld_native_synchrotron_short_wavelength(tmp_path: Path) -> None:
    true_a = 5.431
    true_u = 0.008
    true_cif = _write_cif(
        tmp_path,
        "si_sync_true.cif",
        f"""
# data_category: synthetic
data_Si
_cell_length_a {true_a:.6f}
_cell_length_b {true_a:.6f}
_cell_length_c {true_a:.6f}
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
Si1 Si 0.125 0.125 0.125 1.0 {true_u:.6f}
""",
    )
    start_cif = _write_cif(
        tmp_path,
        "si_sync_start.cif",
        f"""
# data_category: synthetic
data_Si
_cell_length_a {true_a * 1.018:.6f}
_cell_length_b {true_a * 1.018:.6f}
_cell_length_c {true_a * 1.018:.6f}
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
Si1 Si 0.125 0.125 0.125 1.0 0.003000
""",
    )
    true_crys = AsymmetricCrystal.from_cif(true_cif)
    true_inst = InstrumentParams(
        wavelength=0.408,
        secondary_wavelength=None,
        polarization=0.95,
        azimuth_deg=0.0,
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
    obs = PowderPattern(
        x, clean.intensity + rng.normal(0.0, 0.15 * sigma), sigma=sigma, data_category="synthetic"
    )
    guess_inst = InstrumentParams(
        wavelength=0.408,
        secondary_wavelength=None,
        polarization=0.95,
        azimuth_deg=0.0,
        zero_deg=0.0,
        u_deg2=0.005,
        v_deg2=0.0,
        w_deg2=0.002,
        x_deg=0.005,
        y_deg=0.0,
    )
    out_dir = tmp_path / "out_sync"
    report = refine_rietveld_native(
        start_cif,
        obs,
        guess_inst,
        out_dir=out_dir,
        prescale_cell=True,
        refine_shift=True,
        background_degree=3,
    )
    assert report["status"] == "completed"
    assert report["prescale"]["applied"] is True
    assert report["rwp_percent"] < 2.0
    est = CellEstimate.from_rietveld(report, "si_sync_start", reviewed=True)
    assert abs(float(est.values[0]) - true_a) / true_a < 5e-4  # < 0.05%
    refined = AsymmetricCrystal.from_cif(out_dir / "refined_si_sync_start.cif")
    assert 0.0 <= refined.sites[0].u_iso <= 0.25
    assert abs(refined.sites[0].u_iso - true_u) < 0.004


def test_refine_rietveld_native_mixed_site_and_guard_rollback(tmp_path: Path) -> None:
    # 5a: Fd-3m:2 substitutional mixed site (W 0.5 + Ta 0.5 at 16d = (0.5, 0.5, 0.5))
    mixed_cif = _write_cif(
        tmp_path,
        "wta_mixed.cif",
        """
# data_category: synthetic
data_WTa
_cell_length_a 7.500000
_cell_length_b 7.500000
_cell_length_c 7.500000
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
W1 W 0.5 0.5 0.5 0.5 0.008
Ta1 Ta 0.5 0.5 0.5 0.5 0.008
""",
    )
    mixed_crys = AsymmetricCrystal.from_cif(mixed_cif)
    inst = InstrumentParams(wavelength=1.54059, polarization=0.5, u_deg2=0.01, w_deg2=0.01)
    x = np.linspace(15.0, 80.0, 1626)
    clean_mix = simulate_rietveld_pattern(
        mixed_crys, x, inst, scale=1.0e-3, background_coeffs=[50.0]
    )
    sigma_mix = np.sqrt(np.maximum(clean_mix.intensity, 1.0))
    obs_mix = PowderPattern(x, clean_mix.intensity, sigma=sigma_mix, data_category="synthetic")
    rep_mix = refine_rietveld_native(
        mixed_cif, obs_mix, inst, out_dir=tmp_path / "out_mixed", background_degree=1
    )
    # Independent U_iso for co-located W/Ta on 16d is collinear (r ~ -1) and must be rejected.
    assert rep_mix["status"] == "incomplete"
    assert "singular" in rep_mix.get("error", "").lower()
    for stage in rep_mix["stages"]:
        if stage["accepted"]:
            assert stage["structure"]["wta_mixed"]["max_site_occupancy"] == pytest.approx(
                1.0, abs=1e-6
            )

    rep_mix_rb = refine_rietveld_native(
        mixed_cif,
        obs_mix,
        inst,
        out_dir=tmp_path / "out_mixed_rb",
        background_degree=1,
        rollback_on_reject=True,
    )
    assert rep_mix_rb["status"] == "completed", rep_mix_rb.get("error")
    assert "stage_rolled_back" in rep_mix_rb["warnings"]
    for stage in rep_mix_rb["stages"]:
        if stage["accepted"]:
            assert stage["structure"]["wta_mixed"]["max_site_occupancy"] == pytest.approx(
                1.0, abs=1e-6
            )

    # 5b: Forced bond collapse rejection during `positions` stage
    start_dimer_cif = _write_cif(
        tmp_path,
        "dimer_start.cif",
        """
# data_category: synthetic
data_DimerStart
_cell_length_a 4.000000
_cell_length_b 5.000000
_cell_length_c 6.000000
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1'
_space_group_IT_number 1
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ba1 Ba 0.0 0.0 0.0 1.0 0.008
O1 O 0.45 0.5 0.5 1.0 0.010
O2 O 0.75 0.5 0.5 1.0 0.010
""",
    )
    # Build synthetic pattern where O1 and O2 sit 0.88 A apart (< 1.10 A guard) while
    # staying within 0.08 frac (< 0.10 shift limit) of start positions.
    bad_dimer_cif = _write_cif(
        tmp_path,
        "dimer_bad.cif",
        """
# data_category: synthetic
data_DimerBad
_cell_length_a 4.000000
_cell_length_b 5.000000
_cell_length_c 6.000000
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1'
_space_group_IT_number 1
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ba1 Ba 0.0 0.0 0.0 1.0 0.008
O1 O 0.51 0.5 0.5 1.0 0.010
O2 O 0.73 0.5 0.5 1.0 0.010
""",
    )
    bad_crys = AsymmetricCrystal.from_cif(bad_dimer_cif)
    x_dim = np.linspace(12.0, 90.0, 1951)
    clean_dim = simulate_rietveld_pattern(
        bad_crys, x_dim, inst, scale=1.0e-2, background_coeffs=[30.0]
    )
    sigma_dim = np.sqrt(np.maximum(clean_dim.intensity, 1.0))
    obs_dim = PowderPattern(x_dim, clean_dim.intensity, sigma=sigma_dim, data_category="synthetic")

    out_halt = tmp_path / "out_halt"
    rep_halt = refine_rietveld_native(
        start_dimer_cif,
        obs_dim,
        inst,
        out_dir=out_halt,
        background_degree=1,
        rollback_on_reject=False,
    )
    assert rep_halt["status"] == "incomplete"
    assert rep_halt["cell_estimates"] == {}
    rejected_halt = [s for s in rep_halt["stages"] if not s["accepted"]]
    assert rejected_halt and rejected_halt[-1]["name"] == "positions"
    assert "distance" in rejected_halt[-1]["reason"].lower()
    # fit.tsv must be preserved from the last accepted stage (not the rejected positions stage).
    fit_table = np.loadtxt(out_halt / "fit.tsv", delimiter="\t", skiprows=1)
    _, obs_col, calc_col, _, _, w_col = fit_table.T
    rwp_tsv = 100.0 * math.sqrt(
        float(np.sum(w_col * (obs_col - calc_col) ** 2) / np.sum(w_col * obs_col**2))
    )
    assert rwp_tsv == pytest.approx(rep_halt["rwp_percent"], rel=1e-6)

    out_rb = tmp_path / "out_rollback"
    rep_rb = refine_rietveld_native(
        start_dimer_cif,
        obs_dim,
        inst,
        out_dir=out_rb,
        background_degree=1,
        rollback_on_reject=True,
    )
    assert rep_rb["status"] == "completed"
    assert "dimer_start" in rep_rb["cell_estimates"]
    rejected_rb = [s for s in rep_rb["stages"] if not s["accepted"]]
    assert any(s["name"] == "positions" and "distance" in s["reason"].lower() for s in rejected_rb)
    assert "stage_rolled_back" in rep_rb["warnings"]
    prof_rb = next(s for s in rep_rb["stages"] if s["name"] == "profile")
    disp_rb = next(s for s in rep_rb["stages"] if s["name"] == "displacements")
    assert not any("::xyz_" in v for v in disp_rb["variables"])
    prof_xyz = [s["xyz"] for s in prof_rb["structure"]["dimer_start"]["sites"]]
    disp_xyz = [s["xyz"] for s in disp_rb["structure"]["dimer_start"]["sites"]]
    np.testing.assert_allclose(disp_xyz, prof_xyz, atol=1e-12)
    final_crys = AsymmetricCrystal.from_cif(out_rb / "refined_dimer_start.cif")
    np.testing.assert_allclose([s.fract_xyz for s in final_crys.sites], prof_xyz, atol=1e-8)
    CellEstimate.from_rietveld(rep_rb, "dimer_start", reviewed=True)


def test_refine_rietveld_native_occupancy_and_validation(tmp_path: Path) -> None:
    true_mgo = _write_cif(
        tmp_path,
        "mgo_vac_true.cif",
        """
# data_category: synthetic
data_MgO
_cell_length_a 4.212000
_cell_length_b 4.212000
_cell_length_c 4.212000
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'F m -3 m'
_space_group_IT_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Mg1 Mg 0.0 0.0 0.0 1.0 0.006
O1 O 0.5 0.5 0.5 0.78 0.006
""",
    )
    start_mgo = _mgo_cif(tmp_path, a=4.212, u_iso=0.006, name="mgo_vac_start.cif")
    inst = InstrumentParams(wavelength=1.54059, polarization=0.5, u_deg2=0.01, w_deg2=0.01)
    x = np.linspace(30.0, 95.0, 2601)
    clean = simulate_rietveld_pattern(
        AsymmetricCrystal.from_cif(true_mgo), x, inst, scale=0.02, background_coeffs=[50.0]
    )
    sigma = np.sqrt(np.maximum(clean.intensity, 1.0))
    obs = PowderPattern(x, clean.intensity, sigma=sigma, data_category="synthetic")
    out_occ = tmp_path / "out_occ"
    rep_occ = refine_rietveld_native(
        start_mgo,
        obs,
        inst,
        out_dir=out_occ,
        occupancy_site="O1",
        background_degree=1,
    )
    assert rep_occ["status"] == "completed"
    disp_stage = next(s for s in rep_occ["stages"] if s["name"] == "displacements")
    occ_stage = next(s for s in rep_occ["stages"] if s["name"] == "occupancy")
    assert occ_stage["accepted"] is True
    assert any("::O1::Occ" in v for v in occ_stage["variables"])
    # U_iso remains frozen during occupancy stage
    u_disp = [s["u_iso"] for s in disp_stage["structure"]["mgo_vac_start"]["sites"]]
    u_occ = [s["u_iso"] for s in occ_stage["structure"]["mgo_vac_start"]["sites"]]
    assert u_occ == pytest.approx(u_disp, abs=1e-12)
    assert occ_stage["rwp_percent"] < disp_stage["rwp_percent"]
    refined = AsymmetricCrystal.from_cif(out_occ / "refined_mgo_vac_start.cif")
    o1 = next(s for s in refined.sites if s.label == "O1")
    assert 0.50 < o1.occupancy < 0.95

    # Validation checks
    with pytest.raises(ValueError, match="Duplicate phase name"):
        refine_rietveld_native([start_mgo, start_mgo], obs, inst, out_dir=tmp_path / "out_dup")
    with pytest.raises(ValueError, match="cycles"):
        refine_rietveld_native(start_mgo, obs, inst, out_dir=tmp_path / "out_cyc", cycles=0)
    with pytest.raises(ValueError, match="background_degree"):
        refine_rietveld_native(
            start_mgo, obs, inst, out_dir=tmp_path / "out_bg", background_degree=-1
        )
    bad_site_rep = refine_rietveld_native(
        start_mgo, obs, inst, out_dir=tmp_path / "out_badsite", occupancy_site="NoSuchSite"
    )
    assert bad_site_rep["status"] == "failed"
    assert bad_site_rep["cell_estimates"] == {}


def test_refine_rietveld_native_prealign_flags_dilation_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mattercu.diffraction.rietveld_native as rn

    true_a = 5.431
    start_a = true_a * 1.0025
    true_cif = _cubic_cif(tmp_path, a=true_a, name="si_pa_true.cif")
    start_cif = _cubic_cif(tmp_path, a=start_a, name="si_pa_start.cif")
    inst = InstrumentParams(wavelength=1.54059, polarization=0.5, u_deg2=0.01, w_deg2=0.01)
    x = np.linspace(25.0, 80.0, 2201)
    clean = simulate_rietveld_pattern(
        AsymmetricCrystal.from_cif(true_cif), x, inst, scale=0.01, background_coeffs=[50.0]
    )
    sigma = np.sqrt(np.maximum(clean.intensity, 1.0))
    obs = PowderPattern(x, clean.intensity, sigma=sigma, data_category="synthetic")

    def _forbid_iso(*args, **kwargs):
        raise AssertionError("_prescale_cell_isotropic must not run when prescale_cell=False")

    monkeypatch.setattr(rn, "_prescale_cell_isotropic", _forbid_iso)

    # 1. prescale_cell=False, le_bail_prealign=True skips isotropic scan and logs post-Le-Bail shift
    orig_run_le_bail = rn.run_le_bail
    seen_lb: dict[str, float] = {}

    def _spy_le_bail(*args, **kwargs):
        res = orig_run_le_bail(*args, **kwargs)
        seen_lb["a"] = float(res.crystal.cell[0])
        return res

    monkeypatch.setattr(rn, "run_le_bail", _spy_le_bail)
    rep = refine_rietveld_native(
        start_cif,
        obs,
        inst,
        out_dir=tmp_path / "out_lb_only",
        prescale_cell=False,
        le_bail_prealign=True,
        background_degree=1,
    )
    assert rep["status"] == "completed"
    ps = rep["prescale"]
    assert ps["isotropic_prescale"] is False
    assert ps["le_bail_prealign"] is True
    assert ps["applied"] is True
    assert ps["warnings"] == []
    assert ps["reasons"] == []
    assert "isotropic_dilation" not in ps["phases"]["si_pa_start"]
    cif_start_a = float(AsymmetricCrystal.from_cif(start_cif).cell[0])
    expected_dil = seen_lb["a"] / cif_start_a - 1.0
    assert ps["dilation"] == pytest.approx(expected_dil, rel=1e-10, abs=1e-12)
    assert ps["phases"]["si_pa_start"]["dilation"] == pytest.approx(
        expected_dil, rel=1e-10, abs=1e-12
    )
    assert abs(ps["dilation"]) > 1e-4

    # 2. Le Bail exception is recorded in prescale warnings/reason (not silently swallowed)
    def _boom_le_bail(*args, **kwargs):
        raise RuntimeError("synthetic_lebail_boom")

    monkeypatch.setattr(rn, "run_le_bail", _boom_le_bail)
    rep_fail = refine_rietveld_native(
        start_cif,
        obs,
        inst,
        out_dir=tmp_path / "out_lb_fail",
        prescale_cell=False,
        le_bail_prealign=True,
        background_degree=1,
    )
    assert rep_fail["status"] == "completed"
    ps_fail = rep_fail["prescale"]
    assert ps_fail["applied"] is False
    assert "le_bail_prealign_failed" in ps_fail["warnings"]
    assert "synthetic_lebail_boom" in ps_fail["reason"]
    assert ps_fail["dilation"] == pytest.approx(0.0)

    # 3. Guard failure inside prealignment (e.g. >10% volume shift) is logged explicitly
    def _wild_le_bail(crystal, *args, **kwargs):
        bad_crys = crystal.with_cell_params([float(crystal.cell[0]) * 1.15])
        zeros = np.zeros(3, dtype=float)
        return LeBailResult(bad_crys, inst, 1.0, 1.0, 1.0, zeros, zeros, zeros, zeros)

    monkeypatch.setattr(rn, "run_le_bail", _wild_le_bail)
    rep_guard = refine_rietveld_native(
        start_cif,
        obs,
        inst,
        out_dir=tmp_path / "out_lb_guard",
        prescale_cell=False,
        le_bail_prealign=True,
        background_degree=1,
    )
    assert rep_guard["prescale"]["applied"] is False
    assert "le_bail_prealign_failed" in rep_guard["prescale"]["warnings"]
    assert "volume" in rep_guard["prescale"]["reason"].lower()


def test_nonfinite_covariance_and_qpa_variance_rejected(tmp_path: Path) -> None:
    from mattercu.diffraction.rietveld_native import _compute_cov_from_jac, _hill_howard_qpa

    jac = np.array([[1.0, 0.2], [0.0, 1.5], [0.5, -0.3]], dtype=float)
    with pytest.raises(ValueError, match="[Nn]onfinite"):
        _compute_cov_from_jac(jac, np.array([1.0, float("nan"), 0.5]), 3, 2, ["a", "b"])
    with pytest.raises(ValueError, match="[Nn]onfinite"):
        _compute_cov_from_jac(jac, np.array([1e200, 0.0, 0.0]), 3, 2, ["a", "b"])

    cu = AsymmetricCrystal.from_cif(_cu_cif(tmp_path))
    mgo = AsymmetricCrystal.from_cif(_mgo_cif(tmp_path))
    scales = np.array([1.0, 0.5], dtype=float)
    for bad_cov in (
        np.array([[float("nan"), 0.0], [0.0, 1.0]]),
        np.array([[float("inf"), 0.0], [0.0, 1.0]]),
        np.array([[-1.0, 0.0], [0.0, -1.0]]),
    ):
        with pytest.raises(ValueError, match="covariance|variance"):
            _hill_howard_qpa(["cu", "mgo"], {"cu": cu, "mgo": mgo}, scales, bad_cov)


def test_refine_rietveld_backend_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    import mattercu.diffraction as diff
    from mattercu.diffraction import refine_rietveld

    # Public API exports
    for symbol in (
        "AsymmetricCrystal",
        "AsymmetricSite",
        "InstrumentParams",
        "LeBailResult",
        "read_instrument_params",
        "read_powder_data",
        "refine_rietveld_native",
        "run_le_bail",
        "simulate_rietveld_pattern",
    ):
        assert hasattr(diff, symbol), f"Missing export mattercu.diffraction.{symbol}"
        assert symbol in diff.__all__, f"Missing {symbol} in mattercu.diffraction.__all__"
    assert diff.__all__ == sorted(diff.__all__)

    # Prepare clean synthetic Cu scan
    cu_true = AsymmetricCrystal.from_cif(_cu_cif(tmp_path, a=3.615, name="cu_disp_true.cif"))
    cu_start = _cu_cif(tmp_path, a=3.615 * 1.003, name="cu_disp_start.cif")
    inst = InstrumentParams(
        wavelength=1.54059,
        secondary_wavelength=1.54439,
        secondary_ratio=0.5,
        polarization=0.5,
        u_deg2=0.015,
        v_deg2=-0.005,
        w_deg2=0.012,
        x_deg=0.02,
        y_deg=0.01,
    )
    x = np.linspace(30.0, 95.0, 1626)
    clean = simulate_rietveld_pattern(cu_true, x, inst, scale=0.05, background_coeffs=[40.0])
    sigma = np.sqrt(np.maximum(clean.intensity, 1.0))
    xye_path = _write_xye(tmp_path / "cu_disp.xye", clean, sigma)

    # Direct native dispatch (no GSAS-II required)
    rep_native = refine_rietveld(
        cu_start,
        xye_path,
        inst,
        out_dir=tmp_path / "out_native",
        backend="native",
        background_degree=2,
        data_category="synthetic",
    )
    assert rep_native["engine"] == "mattercu_native"
    assert rep_native["status"] == "completed"
    assert rep_native["rwp_percent"] < 2.0
    est = CellEstimate.from_rietveld(rep_native, "cu_disp_start", reviewed=True)
    assert abs(float(est.values[0]) - 3.615) / 3.615 < 5e-4

    # Invalid backend raises ValueError
    with pytest.raises(ValueError, match="backend"):
        refine_rietveld(
            cu_start,
            xye_path,
            inst,
            out_dir=tmp_path / "out_bad_backend",
            backend="invalid",  # type: ignore[arg-type]
        )

    # Explicit gsas2 backend rejects native-only options instead of ignoring them
    mgo_cif = _mgo_cif(tmp_path, a=4.212, name="mgo_disp.cif")
    for label, kwargs in (
        ("no_inst", {"instrument": None}),
        ("po", {"instrument": "dummy.prm", "preferred_orientation": (0, 0, 1)}),
        ("multiphase", {"cif": [cu_start, mgo_cif], "instrument": "dummy.prm"}),
        ("bg_deg", {"instrument": "dummy.prm", "background_degree": 4}),
        ("rollback", {"instrument": "dummy.prm", "rollback_on_reject": True}),
    ):
        call_cif = kwargs.pop("cif", cu_start)
        call_inst = kwargs.pop("instrument")
        with pytest.raises(ValueError):
            refine_rietveld(
                call_cif,
                xye_path,
                call_inst,
                out_dir=tmp_path / f"out_gsas2_rej_{label}",
                backend="gsas2",
                **kwargs,
            )

    # backend="auto" chooses native when GSAS-II is absent
    orig_find_spec = importlib.util.find_spec

    def _no_gsas(name: str, package: str | None = None):
        if name == "GSASII":
            return None
        return orig_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _no_gsas)
    rep_auto_native = refine_rietveld(
        cu_start,
        xye_path,
        inst,
        out_dir=tmp_path / "out_auto_native",
        backend="auto",
        background_degree=2,
        data_category="synthetic",
    )
    assert rep_auto_native["engine"] == "mattercu_native"
    assert rep_auto_native["status"] == "completed"

    # backend="auto" chooses native when GSAS-II IS present but options are native-only
    def _has_gsas(name: str, package: str | None = None):
        if name == "GSASII":
            return object()
        return orig_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _has_gsas)
    rep_auto_multiphase = refine_rietveld(
        cu_start,
        xye_path,
        inst,
        out_dir=tmp_path / "out_auto_compat_fallback",
        backend="auto",
        background_degree=2,
        data_category="synthetic",
    )
    assert rep_auto_multiphase["engine"] == "mattercu_native"
    assert rep_auto_multiphase["status"] == "completed"

    # backend="auto" routes to gsas2 when GSAS-II is present and options are compatible
    import mattercu.diffraction.rietveld as rv_mod

    called: dict[str, bool] = {}

    def _stub_gsas_run(inputs, out, report):
        called["gsas2"] = True
        report["status"] = "completed"

    monkeypatch.setattr(rv_mod, "_run", _stub_gsas_run)
    dummy_prm = tmp_path / "dummy.prm"
    dummy_prm.write_text("stub\n", encoding="utf-8")
    rep_auto_gsas = refine_rietveld(
        cu_start,
        xye_path,
        dummy_prm,
        out_dir=tmp_path / "out_auto_gsas",
        backend="auto",
        data_category="synthetic",
    )
    assert called.get("gsas2") is True
    assert rep_auto_gsas["status"] == "completed"


def test_cli_rietveld_native_and_lebail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from mattercu.cli import main

    cu_true = AsymmetricCrystal.from_cif(_cu_cif(tmp_path, a=3.615, name="cu_cli_true.cif"))
    cu_start = _cu_cif(tmp_path, a=3.615 * 1.005, name="cu_cli_start.cif")
    inst = InstrumentParams(
        wavelength=1.54059,
        polarization=0.5,
        zero_deg=0.03,
        u_deg2=0.015,
        v_deg2=-0.005,
        w_deg2=0.012,
        x_deg=0.02,
        y_deg=0.01,
    )
    x = np.linspace(35.0, 95.0, 1501)
    clean = simulate_rietveld_pattern(cu_true, x, inst, scale=0.05, background_coeffs=[40.0])
    sigma = np.sqrt(np.maximum(clean.intensity, 1.0))
    xye_path = _write_xye(tmp_path / "cu_cli.xye", clean, sigma)

    # 1. mattercu xrd rietveld --backend native (without --instrument, passing --wavelength)
    out_rv = tmp_path / "cli_rietveld_native"
    rc = main(
        [
            "xrd",
            "rietveld",
            str(cu_start),
            str(xye_path),
            "--backend",
            "native",
            "--wavelength",
            "1.54059",
            "--prescale-cell",
            "--refine-shift",
            "--data-category",
            "synthetic",
            "--out-dir",
            str(out_rv),
        ]
    )
    assert rc == 0
    rv_payload = json.loads(capsys.readouterr().out)
    assert rv_payload["engine"] == "mattercu_native"
    assert rv_payload["status"] == "completed"
    assert rv_payload["rwp_percent"] < 2.0
    assert (out_rv / "summary.json").is_file()
    assert (out_rv / "fit.tsv").is_file()
    assert (out_rv / "refined_cu_cli_start.cif").is_file()

    # 2. mattercu xrd rietveld --backend gsas2 requires --instrument
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "xrd",
                "rietveld",
                str(cu_start),
                str(xye_path),
                "--backend",
                "gsas2",
                "--out-dir",
                str(tmp_path / "cli_gsas2_no_inst"),
            ]
        )
    capsys.readouterr()

    # 3. mattercu xrd lebail
    out_lb = tmp_path / "cli_lebail"
    rc_lb = main(
        [
            "xrd",
            "lebail",
            str(cu_start),
            str(xye_path),
            "--wavelength",
            "1.54059",
            "--two-theta",
            "35",
            "95",
            "--prescale-cell",
            "--refine-shift",
            "--data-category",
            "synthetic",
            "--out-dir",
            str(out_lb),
        ]
    )
    assert rc_lb == 0
    lb_payload = json.loads(capsys.readouterr().out)
    assert lb_payload["rwp_percent"] < 2.0
    assert abs(float(lb_payload["cell"][0]) - 3.615) / 3.615 < 5e-4
    assert (out_lb / "summary.json").is_file()
    assert (out_lb / "fit.tsv").is_file()
    refined_lb_cif = out_lb / f"refined_{cu_start.stem}.cif"
    assert refined_lb_cif.is_file()
    lb_crys = AsymmetricCrystal.from_cif(refined_lb_cif)
    assert abs(float(lb_crys.cell[0]) - 3.615) / 3.615 < 5e-4


def test_run_le_bail_default_instrument_voigt_and_pure_gaussian(tmp_path: Path) -> None:
    true_a = 3.615
    cu_true = AsymmetricCrystal.from_cif(_cu_cif(tmp_path, a=true_a, name="cu_lb_true.cif"))
    cu_start = AsymmetricCrystal.from_cif(
        _cu_cif(tmp_path, a=true_a * 1.005, name="cu_lb_start.cif")
    )
    x = np.linspace(35.0, 95.0, 1501)
    default_inst = InstrumentParams(wavelength=1.54059)
    assert default_inst.x_deg == 0.0
    assert default_inst.y_deg == 0.0

    # Voigt pattern (true x=0.02, y=0.01) starting from default x=0, y=0
    voigt_inst = InstrumentParams(
        wavelength=1.54059,
        polarization=0.5,
        zero_deg=0.03,
        u_deg2=0.015,
        v_deg2=-0.005,
        w_deg2=0.012,
        x_deg=0.02,
        y_deg=0.01,
    )
    voigt_clean = simulate_rietveld_pattern(
        cu_true, x, voigt_inst, scale=0.05, background_coeffs=[40.0]
    )
    voigt_obs = PowderPattern(
        x,
        voigt_clean.intensity,
        sigma=np.sqrt(np.maximum(voigt_clean.intensity, 1.0)),
        data_category="synthetic",
    )
    voigt_res = run_le_bail(
        cu_start,
        voigt_obs,
        default_inst,
        two_theta_range=(35.0, 95.0),
        prescale_cell=True,
        refine_shift=True,
    )
    assert voigt_res.rwp_percent < 1.0
    assert abs(float(voigt_res.crystal.cell[0]) - true_a) / true_a < 5e-4
    assert voigt_res.instrument.x_deg > 0.005

    # Pure-Gaussian pattern (true x=0.0, y=0.0) starting from default x=0, y=0
    gauss_inst = InstrumentParams(
        wavelength=1.54059,
        polarization=0.5,
        zero_deg=0.02,
        u_deg2=0.015,
        v_deg2=-0.005,
        w_deg2=0.012,
        x_deg=0.0,
        y_deg=0.0,
    )
    gauss_clean = simulate_rietveld_pattern(
        cu_true, x, gauss_inst, scale=0.05, background_coeffs=[40.0]
    )
    gauss_obs = PowderPattern(
        x,
        gauss_clean.intensity,
        sigma=np.sqrt(np.maximum(gauss_clean.intensity, 1.0)),
        data_category="synthetic",
    )
    gauss_res = run_le_bail(
        cu_start,
        gauss_obs,
        default_inst,
        two_theta_range=(35.0, 95.0),
        prescale_cell=True,
        refine_shift=True,
    )
    assert gauss_res.rwp_percent < 1.0
    assert abs(float(gauss_res.crystal.cell[0]) - true_a) / true_a < 5e-4
    assert gauss_res.instrument.x_deg < 2e-3
    assert gauss_res.instrument.y_deg < 2e-3


def test_run_le_bail_validates_max_prescale_dilation(tmp_path: Path) -> None:
    cu = AsymmetricCrystal.from_cif(_cu_cif(tmp_path, a=3.615, name="cu_val.cif"))
    inst = InstrumentParams(wavelength=1.54059, u_deg2=0.01, w_deg2=0.01)
    x = np.linspace(35.0, 95.0, 601)
    obs = simulate_rietveld_pattern(cu, x, inst, scale=0.05, background_coeffs=[40.0])

    for bad in (float("nan"), float("inf"), float("-inf"), -0.01, 1.0, 1.5):
        with pytest.raises(ValueError, match="max_prescale_dilation"):
            run_le_bail(cu, obs, inst, max_prescale_dilation=bad)

    res = run_le_bail(cu, obs, inst, max_prescale_dilation=0.0, max_iter=5)
    assert math.isfinite(res.rwp_percent)


def test_run_le_bail_audit_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mattercu.diffraction.rietveld_native as rn

    cu = AsymmetricCrystal.from_cif(_cu_cif(tmp_path, a=3.615, name="cu_audit.cif"))
    inst = InstrumentParams(wavelength=1.54059, u_deg2=0.01, v_deg2=-0.002, w_deg2=0.01)
    x = np.linspace(35.0, 95.0, 601)

    # C5: zero-intensity scan rejected with ValueError in both _fit_metrics and run_le_bail
    zeros = np.zeros_like(x)
    ones = np.ones_like(x)
    with pytest.raises(ValueError, match="Rwp"):
        rn._fit_metrics(zeros, zeros, ones, 1)
    zero_pat = PowderPattern(x, zeros, sigma=ones, data_category="synthetic")
    with pytest.raises(ValueError, match="Rwp|zero"):
        run_le_bail(cu, zero_pat, inst)

    # SF-3: background_terms=0 keeps background strictly zero
    clean_nobg = simulate_rietveld_pattern(cu, x, inst, scale=0.05)
    obs_nobg = PowderPattern(
        x, clean_nobg.intensity, sigma=np.sqrt(np.maximum(clean_nobg.intensity, 1.0)), data_category="synthetic"
    )
    res_nobg = run_le_bail(cu, obs_nobg, inst, background_terms=0, max_iter=10)
    np.testing.assert_array_equal(res_nobg.background, np.zeros_like(x))

    # SF-5: reflection_hkls, reflection_two_theta, intensity_convention populated
    assert res_nobg.intensity_convention == "unnormalized_lp_removed_group_intensity_primary_plus_secondary"
    assert res_nobg.reflection_two_theta is not None
    assert len(res_nobg.reflection_two_theta) == len(res_nobg.reflection_intensities)
    assert len(res_nobg.reflection_hkls) == len(res_nobg.reflection_intensities)
    assert len(res_nobg.reflection_hkls) > 0
    assert not res_nobg.reflection_two_theta.flags.writeable
    assert np.all(np.isfinite(res_nobg.reflection_two_theta))

    # SF-4: max_iter=1 executes exactly 1 outer iteration and emits max_iter_reached
    calls = {"count": 0}
    orig_em = rn._em_update_intensities

    def _count_em(*args, **kwargs):
        calls["count"] += 1
        return orig_em(*args, **kwargs)

    monkeypatch.setattr(rn, "_em_update_intensities", _count_em)
    res_one = run_le_bail(cu, obs_nobg, inst, max_iter=1, background_terms=2, prescale_cell=False)
    # 1 outer iteration calls _em_update_intensities twice (before and after _fit_params)
    assert calls["count"] == 2
    assert "max_iter_reached" in res_one.warnings
    monkeypatch.setattr(rn, "_em_update_intensities", orig_em)

    # SF-6: rhombohedral alpha=119.5 deg stays strictly inside bounds
    rhomb_cif = _write_cif(
        tmp_path,
        "rhomb_1195.cif",
        """
# data_category: synthetic
data_Rhomb
_cell_length_a 5.000000
_cell_length_b 5.000000
_cell_length_c 5.000000
_cell_angle_alpha 119.5
_cell_angle_beta 119.5
_cell_angle_gamma 119.5
_space_group_name_H-M_alt 'R -3 m:R'
_space_group_IT_number 166
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Si1 Si 0.0 0.0 0.0 1.0 0.006
""",
    )
    rhomb = AsymmetricCrystal.from_cif(rhomb_cif)
    x_r = np.linspace(15.0, 90.0, 1501)
    clean_r = simulate_rietveld_pattern(rhomb, x_r, inst, scale=0.05, background_coeffs=[20.0])
    obs_r = PowderPattern(
        x_r, clean_r.intensity, sigma=np.sqrt(np.maximum(clean_r.intensity, 1.0)), data_category="synthetic"
    )
    res_r = run_le_bail(rhomb, obs_r, inst, max_iter=5, prescale_cell=False, refine_profile=False)
    assert math.isfinite(res_r.rwp_percent)


def test_refine_rietveld_native_deduplicates_colliding_phase_filenames(tmp_path: Path) -> None:
    dir1 = tmp_path / "d1"
    dir2 = tmp_path / "d2"
    dir3 = tmp_path / "d3"
    dir1.mkdir()
    dir2.mkdir()
    dir3.mkdir()
    c1 = _cu_cif(dir1, a=3.615, name="phase.cif")
    c2 = _mgo_cif(dir2, a=4.212, name="phase.cif")
    c3 = _cubic_cif(dir3, a=5.431, name="phase.cif")

    cu_true = AsymmetricCrystal.from_cif(c1)
    mgo_true = AsymmetricCrystal.from_cif(c2)
    si_true = AsymmetricCrystal.from_cif(c3)
    inst = InstrumentParams(
        wavelength=1.54059,
        polarization=0.5,
        u_deg2=0.015,
        v_deg2=-0.005,
        w_deg2=0.012,
        x_deg=0.02,
        y_deg=0.01,
    )
    x = np.linspace(25.0, 95.0, 1751)
    clean = simulate_rietveld_pattern(
        {"p1": cu_true, "p2": mgo_true, "p3": si_true},
        x,
        inst,
        scale={"p1": 0.04, "p2": 0.03, "p3": 0.015},
        background_coeffs=[50.0],
    )
    sigma = np.sqrt(np.maximum(clean.intensity, 1.0))
    obs = PowderPattern(x, clean.intensity, sigma=sigma, data_category="synthetic")

    out_dir = tmp_path / "out_colliding"
    rep = refine_rietveld_native(
        {"phase/1": c1, "phase_1": c2, "phase:1": c3},
        obs,
        inst,
        out_dir=out_dir,
        background_degree=1,
    )
    assert rep["status"] == "completed", rep.get("error")

    # Refined CIFs are distinct and match report["refined_cifs"]
    refined_map = rep["refined_cifs"]
    assert set(refined_map.keys()) == {"phase/1", "phase_1", "phase:1"}
    assert len(set(refined_map.values())) == 3
    for key, src_crys in (("phase/1", cu_true), ("phase_1", mgo_true), ("phase:1", si_true)):
        ref_path = out_dir / refined_map[key]
        assert ref_path.is_file()
        loaded = AsymmetricCrystal.from_cif(ref_path)
        assert loaded.cell[0] == pytest.approx(src_crys.cell[0], rel=5e-3)
        assert loaded.space_group_number == src_crys.space_group_number

    # Copied input CIFs are distinct and uncorrupted
    cif_inputs = rep["inputs"]["cif"]
    assert set(cif_inputs.keys()) == {"phase/1", "phase_1", "phase:1"}
    copied_files = [cif_inputs[k]["file"] for k in ("phase/1", "phase_1", "phase:1")]
    assert len(set(copied_files)) == 3
    for key, src_path in (("phase/1", c1), ("phase_1", c2), ("phase:1", c3)):
        dst_path = out_dir / cif_inputs[key]["file"]
        assert dst_path.is_file()
        assert dst_path.read_bytes() == src_path.read_bytes()


def test_cli_lebail_checks_out_dir_before_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    import mattercu.diffraction.cli as dcli
    from mattercu.cli import main

    cu_cif = _cu_cif(tmp_path, a=3.615, name="cu_exists.cif")
    inst = InstrumentParams(wavelength=1.54059, u_deg2=0.01, w_deg2=0.01)
    x = np.linspace(35.0, 95.0, 301)
    clean = simulate_rietveld_pattern(
        AsymmetricCrystal.from_cif(cu_cif), x, inst, scale=0.05, background_coeffs=[40.0]
    )
    xye_path = _write_xye(
        tmp_path / "cu_exists.xye", clean, np.sqrt(np.maximum(clean.intensity, 1.0))
    )
    out_dir = tmp_path / "already_exists"
    out_dir.mkdir()

    def _forbid_run_le_bail(*args, **kwargs):
        raise AssertionError("run_le_bail must not be called when --out-dir already exists")

    monkeypatch.setattr(dcli, "run_le_bail", _forbid_run_le_bail)
    with pytest.raises(FileExistsError, match="already exists"):
        dcli._run_lebail(
            SimpleNamespace(
                cif=cu_cif,
                pattern=xye_path,
                instrument=None,
                wavelength=1.54059,
                two_theta=None,
                prescale_cell=False,
                refine_shift=False,
                data_category="synthetic",
                out_dir=out_dir,
            )
        )
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "xrd",
                "lebail",
                str(cu_cif),
                str(xye_path),
                "--wavelength",
                "1.54059",
                "--data-category",
                "synthetic",
                "--out-dir",
                str(out_dir),
            ]
        )
    assert "Output directory already exists" in capsys.readouterr().err


def test_native_vs_gsasii_pbso4_cross_validation(tmp_path: Path) -> None:
    import importlib.util
    import os
    import time

    if "MATTERCU_GSASII_TESTDATA" not in os.environ:
        pytest.skip("needs MATTERCU_GSASII_TESTDATA pointing to GSAS-II tests/testinp")
    if importlib.util.find_spec("GSASII") is None:
        pytest.skip("needs GSASII installed")

    import gemmi
    from hashlib import sha256

    from mattercu.diffraction import refine_rietveld
    from mattercu.diffraction._guards import _check_structure
    from mattercu.diffraction.rietveld_native import _validate_profile_positivity

    root = Path(os.environ["MATTERCU_GSASII_TESTDATA"])
    cif = root / "PbSO4-Wyckoff.cif"
    xra = root / "PBSO4.XRA"
    prm = root / "INST_XRY.PRM"
    expected_sha256 = {
        "PbSO4-Wyckoff.cif": "9bc19d0995561afd78a5f0563599c032751621da994e36c7570b4f515d9f0e2f",
        "PBSO4.XRA": "ca2da02fc7e17d2fc912de22a979f8101ba6140f2e8104f9d3aa64f030ca58bb",
        "INST_XRY.PRM": "e59413059bc3b12a51f1c6eebc5d581470320d05a31f11a41dbb32e16d1d16b9",
    }
    for path in (cif, xra, prm):
        assert sha256(path.read_bytes()).hexdigest() == expected_sha256[path.name]

    parsed_inst = read_instrument_params(prm)
    assert parsed_inst.wavelength == pytest.approx(1.5405, abs=1e-6)
    assert parsed_inst.secondary_wavelength == pytest.approx(1.5443, abs=1e-6)
    assert parsed_inst.secondary_ratio == pytest.approx(0.5, abs=1e-6)
    assert parsed_inst.polarization == pytest.approx(0.7, abs=1e-6)
    assert parsed_inst.x_deg == pytest.approx(0.0, abs=1e-12)
    assert parsed_inst.y_deg == pytest.approx(0.0, abs=1e-12)
    assert parsed_inst.p_deg2 > 0.0
    assert parsed_inst.asym == pytest.approx(0.03, abs=1e-6)

    def _min_hg2(inst_dict: dict[str, float], lo: float, hi: float) -> float:
        tth = np.linspace(lo, hi, 2001)
        th = np.deg2rad(0.5 * tth)
        tan_t = np.tan(th)
        a_c = inst_dict["u_deg2"] + inst_dict["p_deg2"]
        b_c = inst_dict["v_deg2"]
        c_c = inst_dict["w_deg2"] + inst_dict["p_deg2"]
        return float(np.min(a_c * tan_t * tan_t + b_c * tan_t + c_c))

    def _assert_pos_and_coords(
        nat_rep: dict, gsas_snap: dict, phase_key: str, out_dir: Path
    ) -> tuple[float, float, float, float]:
        ri = nat_rep["instrument"]
        _validate_profile_positivity(
            ri["u_deg2"],
            ri["v_deg2"],
            ri["w_deg2"],
            ri["x_deg"],
            ri["y_deg"],
            16.0,
            110.0,
            p_deg2=ri["p_deg2"],
        )
        min_hg2 = _min_hg2(ri, 16.0, 110.0)
        assert min_hg2 >= 1e-6
        nat_sites = {
            s["label"]: s for s in nat_rep["stages"][-1]["structure"][phase_key]["sites"]
        }
        gsas_sites = {s["label"]: s for s in gsas_snap["sites"]}
        assert set(nat_sites.keys()) == set(gsas_sites.keys())
        max_coord_diff = 0.0
        for lbl, gs in gsas_sites.items():
            ns = nat_sites[lbl]
            diff = np.asarray(ns["xyz"], dtype=float) - np.asarray(gs["xyz"], dtype=float)
            diff = np.abs(diff - np.rint(diff))
            max_coord_diff = max(max_coord_diff, float(np.max(diff)))
        assert max_coord_diff <= 0.015, f"Max fractional coord diff {max_coord_diff:.5f} > 0.015"
        pb_u_nat = float(nat_sites["Pb"]["u_iso"])
        pb_u_gsas = float(gsas_sites["Pb"]["u_iso"])
        assert abs(pb_u_nat - pb_u_gsas) <= 0.015, (
            f"Pb U_iso native={pb_u_nat:.5f} vs GSAS-II={pb_u_gsas:.5f}"
        )
        ref_cif = out_dir / nat_rep["refined_cifs"][phase_key]
        assert "# data_category: unverified_prediction" in ref_cif.read_text(encoding="utf-8")
        return min_hg2, max_coord_diff, pb_u_nat, pb_u_gsas

    common = {
        "data_category": "published_experiment",
        "two_theta_range": (16, 110),
        "refine_shift": True,
    }

    t0 = time.perf_counter()
    gsas_rep = refine_rietveld(
        cif, xra, prm, out_dir=tmp_path / "gsas2_pbso4", backend="gsas2", **common
    )
    t_gsas = time.perf_counter() - t0
    assert gsas_rep["status"] == "completed", gsas_rep.get("error")
    assert gsas_rep.get("gsas_version")
    gsas_cell = CellEstimate.from_rietveld(gsas_rep, "PbSO4-Wyckoff", reviewed=True)
    gsas_final_snap = gsas_rep["stages"][-1]["structure"]

    t1 = time.perf_counter()
    nat_out = tmp_path / "native_pbso4"
    nat_rep = refine_rietveld(
        cif, xra, prm, out_dir=nat_out, backend="native", **common
    )
    t_nat = time.perf_counter() - t1
    assert nat_rep["status"] == "completed", nat_rep.get("error")
    assert nat_rep["engine"] == "mattercu_native"
    assert nat_rep["rwp_percent"] < 15.0
    nat_cell = CellEstimate.from_rietveld(nat_rep, "PbSO4-Wyckoff", reviewed=True)
    init_nat_snap = nat_rep["stages"][0]["structure"]["PbSO4-Wyckoff"]
    final_nat_snap = nat_rep["stages"][-1]["structure"]["PbSO4-Wyckoff"]
    _check_structure(final_nat_snap, init_nat_snap)
    nat_min_hg2, nat_max_dxyz, nat_pb_u, gsas_pb_u = _assert_pos_and_coords(
        nat_rep, gsas_final_snap, "PbSO4-Wyckoff", nat_out
    )

    for idx, axis in enumerate(("a", "b", "c")):
        rel = abs(float(nat_cell.values[idx]) - float(gsas_cell.values[idx])) / float(
            gsas_cell.values[idx]
        )
        assert rel <= 5e-4, f"Native {axis}={nat_cell.values[idx]:.6f} vs GSAS-II {gsas_cell.values[idx]:.6f} ({rel:.4%})"

    # +1.8% perturbed starting CIF with prescale_cell=True
    doc = gemmi.cif.read_string(cif.read_text(encoding="utf-8-sig"))
    block = doc.sole_block()
    for tag in ("_cell_length_a", "_cell_length_b", "_cell_length_c"):
        val = block.find_value(tag)
        if val is not None:
            block.set_pair(tag, f"{gemmi.cif.as_number(val) * 1.018:.6f}")
    vtag = block.find_value("_cell_volume")
    if vtag is not None:
        block.set_pair("_cell_volume", f"{gemmi.cif.as_number(vtag) * (1.018**3):.6f}")
    perturbed_cif = tmp_path / "PbSO4_perturbed.cif"
    perturbed_cif.write_text(doc.as_string(), encoding="utf-8")

    t2 = time.perf_counter()
    pert_out = tmp_path / "native_pbso4_perturbed"
    pert_rep = refine_rietveld(
        perturbed_cif,
        xra,
        prm,
        out_dir=pert_out,
        backend="native",
        prescale_cell=True,
        **common,
    )
    t_pert = time.perf_counter() - t2
    assert pert_rep["status"] == "completed", pert_rep.get("error")
    assert pert_rep["engine"] == "mattercu_native"
    assert pert_rep["rwp_percent"] < 15.0
    pert_cell = CellEstimate.from_rietveld(pert_rep, "PbSO4_perturbed", reviewed=True)
    init_pert_snap = pert_rep["stages"][0]["structure"]["PbSO4_perturbed"]
    final_pert_snap = pert_rep["stages"][-1]["structure"]["PbSO4_perturbed"]
    _check_structure(final_pert_snap, init_pert_snap)
    pert_min_hg2, pert_max_dxyz, pert_pb_u, _ = _assert_pos_and_coords(
        pert_rep, gsas_final_snap, "PbSO4_perturbed", pert_out
    )

    for idx, axis in enumerate(("a", "b", "c")):
        rel = abs(float(pert_cell.values[idx]) - float(gsas_cell.values[idx])) / float(
            gsas_cell.values[idx]
        )
        assert rel <= 5e-4, f"Perturbed Native {axis}={pert_cell.values[idx]:.6f} vs GSAS-II {gsas_cell.values[idx]:.6f} ({rel:.4%})"

    print(
        f"PBSO4_XVAL | gsas2_ver={gsas_rep['gsas_version']} "
        f"gsas2=({gsas_cell.values[0]:.5f}, {gsas_cell.values[1]:.5f}, {gsas_cell.values[2]:.5f}) "
        f"rwp={gsas_rep['rwp_percent']:.3f}% gof={gsas_rep['stages'][-1].get('gof')} "
        f"Pb_U={gsas_pb_u:.5f} t={t_gsas:.2f}s | "
        f"native=({nat_cell.values[0]:.5f}, {nat_cell.values[1]:.5f}, {nat_cell.values[2]:.5f}) "
        f"rwp={nat_rep['rwp_percent']:.3f}% gof={nat_rep.get('gof')} min_hg2={nat_min_hg2:.6f} "
        f"max_dxyz={nat_max_dxyz:.5f} Pb_U={nat_pb_u:.5f} t={t_nat:.2f}s | "
        f"native_pert=({pert_cell.values[0]:.5f}, {pert_cell.values[1]:.5f}, {pert_cell.values[2]:.5f}) "
        f"rwp={pert_rep['rwp_percent']:.3f}% gof={pert_rep.get('gof')} min_hg2={pert_min_hg2:.6f} "
        f"max_dxyz={pert_max_dxyz:.5f} Pb_U={pert_pb_u:.5f} t={t_pert:.2f}s"
    )


def test_batch_c_c4_c5_h2_h3_regressions(tmp_path: Path) -> None:
    from mattercu.diffraction.rietveld_native import (
        _build_phase_cache,
        _compute_cov_from_jac,
        _effective_coord_bases,
        _eval_phase_unit_profile,
        _validate_profile_positivity,
        _wavelength_components,
    )

    # --- C4: profile positivity enforced in refine_rietveld_native (no negative H_G^2) ---
    cu_cif = _cu_cif(tmp_path, a=3.615, name="cu_c4.cif")
    cu_crys = AsymmetricCrystal.from_cif(cu_cif)
    inst_c4 = InstrumentParams(
        wavelength=1.54059,
        polarization=0.5,
        u_deg2=0.02,
        v_deg2=-0.015,
        w_deg2=0.006,
        x_deg=0.01,
        y_deg=0.005,
    )
    x_c4 = np.linspace(30.0, 100.0, 1401)
    clean_c4 = simulate_rietveld_pattern(cu_crys, x_c4, inst_c4, scale=0.05, background_coeffs=[30.0])
    obs_c4 = PowderPattern(
        x_c4, clean_c4.intensity, sigma=np.sqrt(np.maximum(clean_c4.intensity, 1.0)), data_category="synthetic"
    )
    rep_c4 = refine_rietveld_native(
        cu_cif, obs_c4, inst_c4, out_dir=tmp_path / "out_c4", background_degree=1
    )
    assert rep_c4["status"] == "completed", rep_c4.get("error")
    ri = rep_c4["instrument"]
    _validate_profile_positivity(
        ri["u_deg2"], ri["v_deg2"], ri["w_deg2"], ri["x_deg"], ri["y_deg"], 30.0, 100.0, p_deg2=ri["p_deg2"]
    )
    prof_stage = next(s for s in rep_c4["stages"] if s["name"] == "profile")
    assert "Inst::b0_hg2" in prof_stage["variables"]
    assert "Inst::delta1_hg2" in prof_stage["variables"]
    assert "Inst::b2_hg2" in prof_stage["variables"]

    # Invalid negative-H_G^2 starting instrument must fail instead of silently clamping
    inst_neg = InstrumentParams(
        wavelength=1.54059, u_deg2=1.0, v_deg2=-0.8, w_deg2=0.16, x_deg=0.0, y_deg=0.0
    )
    rep_neg = refine_rietveld_native(
        cu_cif, obs_c4, inst_neg, out_dir=tmp_path / "out_c4_neg", background_degree=1
    )
    assert rep_neg["status"] in {"failed", "incomplete"}
    assert rep_neg["cell_estimates"] == {}
    assert "Gaussian" in rep_neg.get("error", "")

    # --- C5: empty / all-zero / constant / zero-Bragg scans fail cleanly ---
    zero_pat = PowderPattern(x_c4, np.zeros_like(x_c4), sigma=np.ones_like(x_c4), data_category="synthetic")
    rep_zero = refine_rietveld_native(cu_cif, zero_pat, inst_c4, out_dir=tmp_path / "out_c5_zero")
    assert rep_zero["status"] == "failed"
    assert rep_zero["cell_estimates"] == {}
    assert rep_zero.get("error")

    const_pat = PowderPattern(x_c4, np.full_like(x_c4, 100.0), sigma=np.full_like(x_c4, 10.0), data_category="synthetic")
    rep_const = refine_rietveld_native(cu_cif, const_pat, inst_c4, out_dir=tmp_path / "out_c5_const")
    assert rep_const["status"] == "failed"
    assert rep_const["cell_estimates"] == {}

    # Pure sloped background with NO Bragg reflections inside a narrow window (16-25 deg for Cu)
    x_nobrag = np.linspace(16.0, 25.0, 301)
    y_nobrag = 100.0 + 0.5 * (x_nobrag - 16.0)
    nobrag_pat = PowderPattern(x_nobrag, y_nobrag, sigma=np.sqrt(y_nobrag), data_category="synthetic")
    rep_nobrag = refine_rietveld_native(cu_cif, nobrag_pat, inst_c4, out_dir=tmp_path / "out_c5_nobrag", background_degree=1)
    assert rep_nobrag["status"] in {"failed", "incomplete"}
    assert rep_nobrag["cell_estimates"] == {}
    assert "bragg" in rep_nobrag.get("error", "").lower() or "singular" in rep_nobrag.get("error", "").lower()

    # --- H2: orthorhombic P m m m Ni (5,6,7) -> (5.7,5.3,7) at 70-90 deg catches (500) at 85.02 deg ---
    ni_start_cif = _write_cif(
        tmp_path,
        "ni_start.cif",
        """
# data_category: synthetic
data_NiStart
_cell_length_a 5.000000
_cell_length_b 6.000000
_cell_length_c 7.000000
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P m m m'
_space_group_IT_number 47
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ni1 Ni 0.0 0.0 0.0 1.0 0.005
""",
    )
    ni_true_cif = _write_cif(
        tmp_path,
        "ni_true.cif",
        """
# data_category: synthetic
data_NiTrue
_cell_length_a 5.700000
_cell_length_b 5.300000
_cell_length_c 7.000000
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P m m m'
_space_group_IT_number 47
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ni1 Ni 0.0 0.0 0.0 1.0 0.005
""",
    )
    ni_start = AsymmetricCrystal.from_cif(ni_start_cif)
    ni_true = AsymmetricCrystal.from_cif(ni_true_cif)
    inst_ni = InstrumentParams(wavelength=1.54059, polarization=0.5, u_deg2=0.0, v_deg2=0.0, w_deg2=0.02)
    x_ni = np.linspace(70.0, 90.0, 1001)
    comps_ni = _wavelength_components(inst_ni)
    cache_ni = _build_phase_cache(
        "ni",
        ni_start,
        ni_start,
        x_ni,
        inst_ni,
        comps_ni,
        po_axis=None,
        march_r=1.0,
        vary_cell=True,
        vary_positions=False,
        vary_u=False,
        vary_occ=False,
        vary_po=False,
    )
    assert any(np.array_equal(h, [5, 0, 0]) for h in cache_ni.hkls)
    y_cached = _eval_phase_unit_profile(
        cache_ni,
        x_ni,
        ni_true.cell,
        inst_ni,
        comps_ni,
        march_r=1.0,
        dx_free=None,
        u_isos=None,
        occupancies=None,
        recompute_po=False,
    )
    y_fresh = simulate_rietveld_pattern(ni_true, x_ni, inst_ni, scale=1.0).intensity
    np.testing.assert_allclose(y_cached, y_fresh, rtol=1e-10, atol=1e-10)
    # Confirm (500) peak at ~85.02 deg is present with strong intensity
    tth_500 = math.degrees(2.0 * math.asin(5.0 * 1.54059 / (2.0 * 5.7)))
    assert abs(tth_500 - 85.02) < 0.05
    idx_500 = int(np.argmin(np.abs(x_ni - tth_500)))
    assert y_cached[idx_500] > 0.1 * float(np.max(y_cached))

    # --- H3: P 1 2-site origin anchoring gives singular == 0; single-site Cu occupancy rejected ---
    p1_true_cif = _write_cif(
        tmp_path,
        "p1_dimer_true.cif",
        """
# data_category: synthetic
data_P1Dimer
_cell_length_a 4.500000
_cell_length_b 5.200000
_cell_length_c 6.100000
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1'
_space_group_IT_number 1
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ba1 Ba 0.0 0.0 0.0 1.0 0.006
O1 O 0.42 0.48 0.51 1.0 0.008
""",
    )
    p1_start_cif = _write_cif(
        tmp_path,
        "p1_dimer_start.cif",
        """
# data_category: synthetic
data_P1DimerStart
_cell_length_a 4.500000
_cell_length_b 5.200000
_cell_length_c 6.100000
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1'
_space_group_IT_number 1
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ba1 Ba 0.0 0.0 0.0 1.0 0.006
O1 O 0.44 0.46 0.49 1.0 0.008
""",
    )
    p1_start = AsymmetricCrystal.from_cif(p1_start_cif)
    eff = _effective_coord_bases(p1_start)
    assert [b.shape[1] for b in eff] == [0, 3]
    x_p1 = np.linspace(12.0, 90.0, 1951)
    clean_p1 = simulate_rietveld_pattern(
        AsymmetricCrystal.from_cif(p1_true_cif), x_p1, inst_c4, scale=0.02, background_coeffs=[30.0]
    )
    obs_p1 = PowderPattern(
        x_p1, clean_p1.intensity, sigma=np.sqrt(np.maximum(clean_p1.intensity, 1.0)), data_category="synthetic"
    )
    rep_p1 = refine_rietveld_native(
        p1_start_cif, obs_p1, inst_c4, out_dir=tmp_path / "out_h3_p1", background_degree=1
    )
    assert rep_p1["status"] == "completed", rep_p1.get("error")
    pos_stage = next(s for s in rep_p1["stages"] if s["name"] == "positions")
    assert pos_stage["singular"] == 0
    assert len([v for v in pos_stage["variables"] if "::xyz_" in v]) == 3

    # Exact/near-exact collinearity caught in _compute_cov_from_jac
    j_col = np.array([[1.0, -1.0], [2.0, -2.0 + 1e-9], [3.0, -3.0]], dtype=float)
    _, sing_col, _, _ = _compute_cov_from_jac(j_col, np.array([0.1, -0.1, 0.05]), 3, 2, ["a", "b"])
    assert sing_col >= 1

    # Single-site Cu occupancy refinement rejected as collinear with scale
    rep_cu_occ = refine_rietveld_native(
        cu_cif, obs_c4, inst_c4, out_dir=tmp_path / "out_h3_cu_occ", occupancy_site="Cu1"
    )
    assert rep_cu_occ["status"] == "failed"
    assert rep_cu_occ["cell_estimates"] == {}
    assert "single-site" in rep_cu_occ.get("error", "").lower()


def test_batch_c_should_fix_sf6_sf8_sf9_sf10_sf11_sf12(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    import gemmi

    from mattercu.cli import main
    from mattercu.diffraction import refine_rietveld
    from mattercu.diffraction.rietveld_native import _hill_howard_qpa

    # --- SF-6: rhombohedral a=8.0, alpha=119.5 deg feasible in refine_rietveld_native ---
    rhomb_cif = _write_cif(
        tmp_path,
        "rhomb_sf6.cif",
        """
# data_category: synthetic
data_RhombSF6
_cell_length_a 8.000000
_cell_length_b 8.000000
_cell_length_c 8.000000
_cell_angle_alpha 119.5
_cell_angle_beta 119.5
_cell_angle_gamma 119.5
_space_group_name_H-M_alt 'R -3 m:R'
_space_group_IT_number 166
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Si1 Si 0.0 0.0 0.0 1.0 0.006
""",
    )
    inst = InstrumentParams(
        wavelength=1.54059,
        secondary_wavelength=1.54439,
        secondary_ratio=0.5,
        polarization=0.5,
        u_deg2=0.015,
        v_deg2=-0.005,
        w_deg2=0.012,
        x_deg=0.02,
        y_deg=0.01,
    )
    x_r = np.linspace(15.0, 80.0, 1301)
    clean_r = simulate_rietveld_pattern(
        AsymmetricCrystal.from_cif(rhomb_cif), x_r, inst, scale=0.02, background_coeffs=[30.0]
    )
    obs_r = PowderPattern(
        x_r, clean_r.intensity, sigma=np.sqrt(np.maximum(clean_r.intensity, 1.0)), data_category="synthetic"
    )
    rep_r = refine_rietveld_native(
        rhomb_cif, obs_r, inst, out_dir=tmp_path / "out_sf6", background_degree=1
    )
    assert rep_r["status"] == "completed", rep_r.get("error")
    assert rep_r["cell_estimates"]["rhomb_sf6"]["values"][3] == pytest.approx(119.5, abs=0.2)

    # --- SF-8: full covariance QPA SD matches finite differences (scales + cell + occupancy) ---
    cu_cif = _cu_cif(tmp_path, a=3.615, name="cu_sf8.cif")
    mgo_cif = _mgo_cif(tmp_path, a=4.212, name="mgo_sf8.cif")
    cu_crys = AsymmetricCrystal.from_cif(cu_cif)
    mgo_crys = AsymmetricCrystal.from_cif(mgo_cif).with_site_updates(occupancies=[1.0, 0.85])
    crystals = {"cu": cu_crys, "mgo": mgo_crys}
    scales = np.array([2.0, 1.3], dtype=float)
    # Parameter vector: [S_cu, S_mgo, a_cu, a_mgo, occ_O1]
    theta0 = np.array([2.0, 1.3, 3.615, 4.212, 0.85], dtype=float)
    cov_full = np.array(
        [
            [0.04, -0.005, 0.002, 0.001, -0.003],
            [-0.005, 0.03, -0.001, 0.002, 0.004],
            [0.002, -0.001, 0.0004, 0.00005, -0.0002],
            [0.001, 0.002, 0.00005, 0.0005, 0.0003],
            [-0.003, 0.004, -0.0002, 0.0003, 0.0025],
        ],
        dtype=float,
    )
    wf_full, sd_full = _hill_howard_qpa(
        ["cu", "mgo"],
        crystals,
        scales,
        cov_full,
        scale_indices={"cu": 0, "mgo": 1},
        cell_var_indices={"cu": [2], "mgo": [3]},
        occ_var_indices={"mgo": (4, 1)},
    )

    def _w_cu(th: np.ndarray) -> float:
        c_u = cu_crys.with_cell_params([float(th[2])])
        m_g = mgo_crys.with_cell_params([float(th[3])]).with_site_updates(
            occupancies=[1.0, float(th[4])]
        )
        q_cu = float(th[0]) * c_u.cell_mass_amu() * float(gemmi.UnitCell(*c_u.cell.tolist()).volume)
        q_mgo = float(th[1]) * m_g.cell_mass_amu() * float(gemmi.UnitCell(*m_g.cell.tolist()).volume)
        return q_cu / (q_cu + q_mgo)

    g_fd = np.empty(5, dtype=float)
    for k in range(5):
        h = 1e-6 * max(abs(float(theta0[k])), 1.0)
        tp = theta0.copy()
        tm = theta0.copy()
        tp[k] += h
        tm[k] -= h
        g_fd[k] = (_w_cu(tp) - _w_cu(tm)) / (2.0 * h)
    expected_sd = math.sqrt(float(g_fd @ cov_full @ g_fd))
    assert sd_full["cu"] == pytest.approx(expected_sd, rel=1e-7)
    assert sd_full["mgo"] == pytest.approx(expected_sd, rel=1e-7)
    # Confirm full-cov SD actually differs from scale-only SD
    _, sd_scale_only = _hill_howard_qpa(["cu", "mgo"], crystals, scales, cov_full[:2, :2])
    assert abs(sd_full["cu"] - sd_scale_only["cu"]) > 1e-5

    # --- SF-9: duplicate phase keys after stripping whitespace rejected ---
    with pytest.raises(ValueError, match="Duplicate phase name"):
        refine_rietveld_native(
            {"a": cu_cif, " a ": mgo_cif},
            obs_r,
            inst,
            out_dir=tmp_path / "out_sf9",
        )

    # --- SF-10: secondary_ratio override on doublet InstrumentParams + rejected under gsas2 ---
    x_cu = np.linspace(35.0, 95.0, 1201)
    inst_override = InstrumentParams(
        wavelength=1.54059,
        secondary_wavelength=1.54439,
        secondary_ratio=0.30,
        polarization=0.5,
        u_deg2=0.015,
        v_deg2=-0.005,
        w_deg2=0.012,
        x_deg=0.02,
        y_deg=0.01,
    )
    clean_cu = simulate_rietveld_pattern(cu_crys, x_cu, inst_override, scale=0.05, background_coeffs=[40.0])
    obs_cu = PowderPattern(
        x_cu, clean_cu.intensity, sigma=np.sqrt(np.maximum(clean_cu.intensity, 1.0)), data_category="synthetic"
    )
    rep_sr = refine_rietveld_native(
        cu_cif,
        obs_cu,
        inst,  # base secondary_ratio=0.5
        out_dir=tmp_path / "out_sf10",
        secondary_ratio=0.30,
        background_degree=1,
    )
    assert rep_sr["status"] == "completed", rep_sr.get("error")
    assert rep_sr["instrument"]["secondary_ratio"] == pytest.approx(0.30)
    assert rep_sr["radiation"]["I(L2)/I(L1)"] == pytest.approx(0.30)
    with pytest.raises(ValueError, match="secondary_ratio|native"):
        refine_rietveld(
            cu_cif,
            tmp_path / "dummy.xye",
            tmp_path / "dummy.prm",
            out_dir=tmp_path / "out_sf10_gsas",
            backend="gsas2",
            secondary_ratio=0.30,
        )

    # --- SF-11: numpy int64 preferred_orientation serializes in both success and failure JSON ---
    po_np = (np.int64(0), np.int64(0), np.int64(1))
    rep_po_ok = refine_rietveld_native(
        cu_cif,
        obs_cu,
        inst_override,
        out_dir=tmp_path / "out_sf11_ok",
        preferred_orientation=po_np,
        background_degree=1,
    )
    json.loads((tmp_path / "out_sf11_ok" / "summary.json").read_text(encoding="utf-8"))
    assert rep_po_ok["options"]["preferred_orientation"] == [0, 0, 1]
    assert rep_po_ok["weight_fraction_sd_method"] == "full_covariance_propagation"

    zero_cu = PowderPattern(x_cu, np.zeros_like(x_cu), sigma=np.ones_like(x_cu), data_category="synthetic")
    rep_po_fail = refine_rietveld_native(
        cu_cif,
        zero_cu,
        inst_override,
        out_dir=tmp_path / "out_sf11_fail",
        preferred_orientation=po_np,
    )
    assert rep_po_fail["status"] == "failed"
    loaded_fail = json.loads((tmp_path / "out_sf11_fail" / "summary.json").read_text(encoding="utf-8"))
    assert loaded_fail["options"]["preferred_orientation"] == [0, 0, 1]

    # --- SF-12: derived refined CIFs always carry unverified_prediction + lebail --wavelength override ---
    pub_cu_cif = _write_cif(
        tmp_path,
        "cu_pub.cif",
        cu_cif.read_text(encoding="utf-8").replace(
            "# data_category: synthetic", "# data_category: published_experiment"
        ),
    )
    rep_pub = refine_rietveld_native(
        pub_cu_cif, obs_cu, inst_override, out_dir=tmp_path / "out_sf12_rv", background_degree=1
    )
    assert rep_pub["status"] == "completed"
    ref_pub_text = (tmp_path / "out_sf12_rv" / "refined_cu_pub.cif").read_text(encoding="utf-8")
    assert "# data_category: unverified_prediction" in ref_pub_text

    # CLI lebail with --instrument (wrong wavelength) overridden by --wavelength 1.54059
    wrong_prm = tmp_path / "wrong_wav.prm"
    wrong_prm.write_text(
        "\n".join(
            [
                "INS   HTYPE   PXCR",
                "INS  1 ICONS  0.710730  0.000000      0.00      0.00      0.50    0      0.00",
                "INS  1PRCF1   3  15  0.001",
                "INS  1PRCF11  2.0  0.0  5.0  0.0",
                "INS  1PRCF12  0.0  0.0  0.0  0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xye_pub = _write_xye(
        tmp_path / "cu_pub.xye", obs_cu, obs_cu.sigma, data_category="published_experiment"
    )
    out_lb_pub = tmp_path / "out_sf12_lb"
    rc = main(
        [
            "xrd",
            "lebail",
            str(pub_cu_cif),
            str(xye_pub),
            "--instrument",
            str(wrong_prm),
            "--wavelength",
            "1.54059",
            "--out-dir",
            str(out_lb_pub),
        ]
    )
    assert rc == 0
    lb_sum = json.loads(capsys.readouterr().out)
    assert lb_sum["instrument"]["wavelength"] == pytest.approx(1.54059)
    assert "# data_category: unverified_prediction" in (
        out_lb_pub / "refined_cu_pub.cif"
    ).read_text(encoding="utf-8")


def test_gpt_reaudit_closure_regressions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from mattercu.cli import main
    from mattercu.diffraction.rietveld_native import (
        _accumulate_profile_chunks,
        _bernstein_to_uvw,
        _build_phase_cache,
        _compute_cov_from_jac,
        _ensure_phase_cache,
        _eval_phase_unit_profile,
        _eval_pv_component,
        _parse_gsas_std_values,
        _tch_fwhm_eta,
        _uvw_to_bernstein,
        _wavelength_components,
    )

    cu_cif = _cu_cif(tmp_path, a=3.615, name="cu_reaudit.cif")
    cu_crys = AsymmetricCrystal.from_cif(cu_cif)

    # --- C5: exact linear background, pure Poisson noise, and constant Le Bail scan ---
    x_lin = np.linspace(35.0, 95.0, 1201)
    lin_pat = PowderPattern(
        x_lin, 100.0 + x_lin, sigma=np.full_like(x_lin, 10.0), data_category="synthetic"
    )
    inst_lin = InstrumentParams(wavelength=1.5406, x_deg=0.2, y_deg=0.1)
    rep_lin = refine_rietveld_native(cu_cif, lin_pat, inst_lin, out_dir=tmp_path / "out_c5_lin")
    assert rep_lin["status"] in {"failed", "incomplete"}
    assert rep_lin["cell_estimates"] == {}
    assert "bragg" in rep_lin.get("error", "").lower()

    rng = np.random.default_rng(16)
    y_pois = rng.poisson(100, 1201).astype(float)
    pois_pat = PowderPattern(
        x_lin, y_pois, sigma=np.full_like(x_lin, 10.0), data_category="synthetic"
    )
    rep_pois = refine_rietveld_native(
        cu_cif, pois_pat, InstrumentParams(wavelength=1.5406), out_dir=tmp_path / "out_c5_pois"
    )
    assert rep_pois["status"] in {"failed", "incomplete"}
    assert rep_pois["cell_estimates"] == {}
    assert "bragg" in rep_pois.get("error", "").lower()

    const_pat = PowderPattern(
        x_lin, np.full_like(x_lin, 100.0), sigma=np.full_like(x_lin, 10.0), data_category="synthetic"
    )
    with pytest.raises(ValueError, match="constant"):
        run_le_bail(cu_crys, const_pat, InstrumentParams(wavelength=1.5406))
    # SF-3 preserved: background_terms=0 still works on constant 100-count scan
    res_const_nobg = run_le_bail(
        cu_crys, const_pat, InstrumentParams(wavelength=1.5406), background_terms=0, max_iter=2
    )
    np.testing.assert_array_equal(res_const_nobg.background, np.zeros_like(x_lin))

    # --- C4: shifted Cu (111) negative H_G^2 rejected before 00_initial & in fixed-profile Le Bail ---
    x_shift = np.linspace(43.5, 100.0, 2261)
    inst_shift = InstrumentParams(
        wavelength=1.5406,
        zero_deg=0.5,
        u_deg2=0.0,
        v_deg2=0.02,
        w_deg2=-0.02 * math.tan(math.radians(43.45 / 2.0)),
        x_deg=0.04,
    )
    clean_shift = simulate_rietveld_pattern(cu_crys, x_shift, inst_shift, scale=0.05, background_coeffs=[20.0])
    obs_shift = PowderPattern(
        x_shift,
        clean_shift.intensity,
        sigma=np.sqrt(np.maximum(clean_shift.intensity, 1.0)),
        data_category="synthetic",
    )
    out_shift = tmp_path / "out_c4_shift"
    rep_shift = refine_rietveld_native(cu_cif, obs_shift, inst_shift, out_dir=out_shift, background_degree=1)
    assert rep_shift["status"] == "failed"
    assert not any(s.get("accepted") for s in rep_shift["stages"])
    assert not list(out_shift.glob("refined_*.cif"))
    assert not (out_shift / "fit.tsv").exists()
    with pytest.raises(ValueError, match="Gaussian"):
        run_le_bail(cu_crys, obs_shift, inst_shift, refine_profile=False, max_iter=2)

    # Bernstein endpoint counterexample (b0 == min_hg2)
    b0, delta1, b2 = _uvw_to_bernstein(0.01, -0.0025, 1e-6, 0.25, 1.0, min_hg2=1e-6)
    u_rt, v_rt, w_rt = _bernstein_to_uvw(b0, delta1, b2, 0.25, 1.0, min_hg2=1e-6)
    assert u_rt == pytest.approx(0.01, rel=0.0, abs=1e-14)
    assert v_rt == pytest.approx(-0.0025, rel=0.0, abs=1e-14)
    assert w_rt == pytest.approx(1e-6, rel=0.0, abs=1e-14)

    # --- H1: convergence-controlled FCJ quadrature & exact geometric cutoff ---
    def _ref_fcj(x_arr: np.ndarray, tth_val: float, inst_val: InstrumentParams, n_ref: int) -> np.ndarray:
        psi_slit = math.atan(inst_val.asym)
        tth_r = math.radians(tth_val)
        psi_max = min(psi_slit, tth_r if math.cos(tth_r) > 0.0 else math.pi - tth_r)
        gx, gw = np.polynomial.legendre.leggauss(n_ref)
        u = 0.5 * (gx + 1.0)
        w = 0.5 * gw
        psi = psi_max * u
        ratio = np.clip(math.cos(tth_r) / np.cos(psi), -1.0, 1.0)
        shifts = np.rad2deg(np.arccos(ratio)) - tth_val
        raw_w = w * np.maximum(1.0 - psi / psi_slit, 0.0)
        weights = raw_w / np.sum(raw_w)
        h_a, e_a, _ = _tch_fwhm_eta(np.array([tth_val]), inst_val)
        out_y = np.zeros_like(x_arr)
        for s_m, w_m in zip(shifts, weights):
            out_y += w_m * _eval_pv_component(x_arr - tth_val - s_m, h_a[0], e_a[0])
        return out_y

    for tth_val, fwhm_val, asym_val, x_grid, n_ref, tol_l2 in (
        (2.0, 0.01, 0.03, np.linspace(0.7, 2.15, 2901), 2048, 1e-3),
        (1.72, 0.003, 0.03, np.linspace(0.05, 1.80, 3501), 4096, 1e-3),
        (0.5, 0.04, 0.03, np.linspace(0.001, 0.9, 1800), 1024, 1e-3),
    ):
        inst_h1 = InstrumentParams(
            wavelength=0.408, u_deg2=0.0, v_deg2=0.0, w_deg2=fwhm_val**2, asym=asym_val
        )
        y_got = _accumulate_profile_chunks(x_grid, np.array([tth_val]), np.array([1.0]), inst_h1)
        y_ref = _ref_fcj(x_grid, tth_val, inst_h1, n_ref)
        rel_l2 = float(np.linalg.norm(y_got - y_ref) / np.linalg.norm(y_ref))
        assert rel_l2 < tol_l2, f"tth={tth_val}, fwhm={fwhm_val}: rel_l2={rel_l2:.3e}"
        dy = np.diff(y_got)
        maxima = np.flatnonzero(
            (dy[:-1] > 0.0) & (dy[1:] <= 0.0) & (y_got[1:-1] > 0.01 * float(np.max(y_got)))
        )
        assert len(maxima) == 1, f"tth={tth_val}, fwhm={fwhm_val}: {len(maxima)} maxima"

    # --- H2: unclipped reference enumeration ceiling at 0.408 A (87-100 deg) ---
    ni_start_cif = _write_cif(
        tmp_path,
        "ni_h2_start.cif",
        """
# data_category: synthetic
data_NiH2Start
_cell_length_a 5.000000
_cell_length_b 6.000000
_cell_length_c 7.000000
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P m m m'
_space_group_IT_number 47
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ni1 Ni 0.0 0.0 0.0 1.0 0.005
""",
    )
    ni_true_cif = _write_cif(
        tmp_path,
        "ni_h2_true.cif",
        ni_start_cif.read_text(encoding="utf-8")
        .replace("5.000000", "5.700000")
        .replace("6.000000", "5.300000"),
    )
    ni_start = AsymmetricCrystal.from_cif(ni_start_cif)
    ni_true = AsymmetricCrystal.from_cif(ni_true_cif)
    inst_h2 = InstrumentParams(wavelength=0.408, u_deg2=0.0, v_deg2=0.0, w_deg2=0.02)
    x_h2 = np.linspace(87.0, 100.0, 1301)
    comps_h2 = _wavelength_components(inst_h2)
    cache_h2 = _build_phase_cache(
        "ni",
        ni_start,
        ni_start,
        x_h2,
        inst_h2,
        comps_h2,
        po_axis=None,
        march_r=1.0,
        vary_cell=True,
        vary_positions=False,
        vary_u=False,
        vary_occ=False,
        vary_po=False,
    )
    assert any(np.array_equal(h, [20, 0, 0]) for h in cache_h2.hkls)
    from mattercu.diffraction.forward import _friedel_pairs
    from mattercu.diffraction.rietveld_native import _cell_row_lattice, _search_g_limits

    g_lo_h2, g_hi_h2, _ = _search_g_limits(x_h2, inst_h2)
    lat_h2_t = _cell_row_lattice(ni_true.cell)
    lens_h2 = np.linalg.norm(cache_h2.hkls @ np.linalg.inv(lat_h2_t).T, axis=1)
    in_h2 = (lens_h2 >= g_lo_h2) & (lens_h2 <= g_hi_h2)
    hkls_fresh_h2, _ = _friedel_pairs(lat_h2_t, g_lo_h2, g_hi_h2)
    assert len(hkls_fresh_h2) == 8399
    assert set(map(tuple, cache_h2.hkls[in_h2].tolist())) == set(
        map(tuple, hkls_fresh_h2.tolist())
    )
    y_h2_cached = _eval_phase_unit_profile(
        cache_h2,
        x_h2,
        ni_true.cell,
        inst_h2,
        comps_h2,
        march_r=1.0,
        dx_free=None,
        u_isos=None,
        occupancies=None,
        recompute_po=False,
    )
    y_h2_fresh = simulate_rietveld_pattern(ni_true, x_h2, inst_h2, scale=1.0).intensity
    rel_h2 = float(np.linalg.norm(y_h2_cached - y_h2_fresh) / np.linalg.norm(y_h2_fresh))
    # Unmerged cache vs d-merged simulate_rietveld_pattern matches to ~2e-7
    assert rel_h2 < 1e-6
    # Forced smaller cache (g_hi_cached=3.99) must still rebuild past 3.99
    small_h2 = _build_phase_cache(
        "ni",
        ni_start,
        ni_start,
        x_h2,
        inst_h2,
        comps_h2,
        po_axis=None,
        march_r=1.0,
        vary_cell=True,
        vary_positions=False,
        vary_u=False,
        vary_occ=False,
        vary_po=False,
        g_bounds=(3.0, 3.99),
    )
    caches_h2 = {"ni": small_h2}
    rebuilt_h2, g_win_h2 = _ensure_phase_cache(
        caches_h2,
        "ni",
        ni_start,
        ni_start,
        x_h2,
        ni_true.cell,
        inst_h2,
        comps_h2,
        po_axis=None,
        march_r=1.0,
        vary_cell=True,
        vary_positions=False,
        vary_u=False,
        vary_occ=False,
        vary_po=False,
    )
    assert rebuilt_h2.g_hi_cached > 4.0
    assert any(np.array_equal(h, [20, 0, 0]) for h in rebuilt_h2.hkls)
    y_h2_rebuilt = _eval_phase_unit_profile(
        rebuilt_h2,
        x_h2,
        ni_true.cell,
        inst_h2,
        comps_h2,
        march_r=1.0,
        dx_free=None,
        u_isos=None,
        occupancies=None,
        recompute_po=False,
        g_window=g_win_h2,
    )
    assert float(np.linalg.norm(y_h2_rebuilt - y_h2_fresh) / np.linalg.norm(y_h2_fresh)) < 1e-6

    # --- C2: alternate PRCF / PRCF 1 / PRCF 2 matches numbered PRCF1 / PRCF11 / PRCF12 ---
    prm_num = tmp_path / "prcf_num.prm"
    prm_num.write_text(
        "\n".join(
            [
                "INS   HTYPE   PXCR",
                "INS  1 IRAD     3",
                "INS  1 ICONS  1.540500  1.544300       0.0         0       0.7    0       0.5   ",
                "INS  1PRCF1     3    8      0.01",
                "INS  1PRCF11   2.000000E+00  -2.000000E+00   5.000000E+00   0.100000E+00",
                "INS  1PRCF12   1.000000E+00   5.000000E-01   0.150000E-01   0.150000E-01",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    prm_alt = tmp_path / "prcf_alt.prm"
    prm_alt.write_text(
        prm_num.read_text(encoding="utf-8")
        .replace("INS  1PRCF1 ", "INS  1PRCF  ")
        .replace("INS  1PRCF11", "INS  1PRCF 1")
        .replace("INS  1PRCF12", "INS  1PRCF 2"),
        encoding="utf-8",
    )
    assert read_instrument_params(prm_alt) == read_instrument_params(prm_num)

    # Incomplete and mixed PRCF families rejected
    prm_mix = tmp_path / "prcf_mix.prm"
    prm_mix.write_text(
        prm_num.read_text(encoding="utf-8").replace("INS  1PRCF1 ", "INS  1PRCF  "),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Ambiguous|PRCF"):
        read_instrument_params(prm_mix)
    prm_inc = tmp_path / "prcf_inc.prm"
    prm_inc.write_text(
        "\n".join(
            [
                "INS   HTYPE   PXCR",
                "INS  1 ICONS  1.540500  1.544300       0.0         0       0.7    0       0.5   ",
                "INS  1PRCF      3    8      0.01",
                "INS  1PRCF 1   2.0  -2.0  5.0  0.1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Incomplete|PRCF"):
        read_instrument_params(prm_inc)

    # --- SF-1: ICONS blank reserved field + POLA=0.7 + IPOLA=0 + 1.000000 / 0.512345 ---
    for ratio_str, ratio_val in (("  1.000000", 1.0), ("  0.512345", 0.512345)):
        p_ic = tmp_path / f"icons_{ratio_val}.prm"
        p_ic.write_text(
            f"INS   HTYPE   PXCR\nINS  1 ICONS  1.540500  1.544300       0.0                 0.7    0{ratio_str}\n",
            encoding="utf-8",
        )
        inst_ic = read_instrument_params(p_ic)
        assert inst_ic.polarization == pytest.approx(0.7)
        assert inst_ic.secondary_ratio == pytest.approx(ratio_val)

    # --- SF-2: PXCR + IRAD=0 accepted ---
    p_pxcr0 = tmp_path / "pxcr_irad0.prm"
    p_pxcr0.write_text(
        "INS   HTYPE   PXCR\nINS  1 IRAD     0\nINS  1 ICONS  1.540500  0.000000       0.0         0       0.5    0       0.0\n",
        encoding="utf-8",
    )
    assert read_instrument_params(p_pxcr0).wavelength == pytest.approx(1.5405)

    # --- C3: fractional STD intensity variance I / N_ctr ---
    vals_frac, sig_frac = _parse_gsas_std_values([" 2  0.50"], 1)
    assert vals_frac[0] == pytest.approx(0.5)
    assert sig_frac[0] ** 2 == pytest.approx(0.25)

    # --- SF-4: max_iter=1 gives identical gof for refine_profile=True/False ---
    inst_sf = InstrumentParams(wavelength=1.54059, u_deg2=0.01, v_deg2=-0.002, w_deg2=0.01)
    x_sf = np.linspace(35.0, 95.0, 601)
    clean_sf = simulate_rietveld_pattern(cu_crys, x_sf, inst_sf, scale=0.05, background_coeffs=[20.0])
    obs_sf = PowderPattern(
        x_sf, clean_sf.intensity, sigma=np.sqrt(np.maximum(clean_sf.intensity, 1.0)), data_category="synthetic"
    )
    lb_p0 = run_le_bail(cu_crys, obs_sf, inst_sf, max_iter=1, refine_profile=False, prescale_cell=False)
    lb_p1 = run_le_bail(cu_crys, obs_sf, inst_sf, max_iter=1, refine_profile=True, prescale_cell=False)
    assert lb_p1.gof == pytest.approx(lb_p0.gof, rel=1e-12, abs=1e-12)

    # --- SF-5: final Le Bail groups refreshed after degeneracy splitting (38 -> 63) ---
    ortho_start_cif = _write_cif(
        tmp_path,
        "ni_sf5_start.cif",
        ni_start_cif.read_text(encoding="utf-8").replace("6.000000", "5.000000"),
    )
    ortho_true_cif = _write_cif(
        tmp_path,
        "ni_sf5_true.cif",
        ni_start_cif.read_text(encoding="utf-8")
        .replace("5.000000", "5.010000")
        .replace("6.000000", "4.990000"),
    )
    ortho_start = AsymmetricCrystal.from_cif(ortho_start_cif)
    ortho_true = AsymmetricCrystal.from_cif(ortho_true_cif)
    inst_sf5 = InstrumentParams(wavelength=1.54059, u_deg2=0.0, v_deg2=0.0, w_deg2=0.01)
    x_sf5 = np.linspace(15.0, 70.0, 1101)
    clean_sf5 = simulate_rietveld_pattern(ortho_true, x_sf5, inst_sf5, scale=0.05, background_coeffs=[10.0])
    obs_sf5 = PowderPattern(
        x_sf5, clean_sf5.intensity, sigma=np.sqrt(np.maximum(clean_sf5.intensity, 1.0)), data_category="synthetic"
    )
    res_sf5 = run_le_bail(
        ortho_start, obs_sf5, inst_sf5, max_iter=1, refine_profile=False, prescale_cell=False
    )
    assert len(res_sf5.reflection_hkls) == 63
    assert len(res_sf5.reflection_intensities) == 63
    assert res_sf5.intensity_convention == "unnormalized_lp_removed_group_intensity_primary_plus_secondary"
    g_030 = [i for i, grp in enumerate(res_sf5.reflection_hkls) if (0, 3, 0) in grp]
    g_300 = [i for i, grp in enumerate(res_sf5.reflection_hkls) if (3, 0, 0) in grp]
    assert g_030 and g_300 and g_030 != g_300

    # --- CLI p_deg2 preserved in summary.json ---
    inst_prm = read_instrument_params(prm_num)
    clean_cli = simulate_rietveld_pattern(cu_crys, x_sf, inst_prm, scale=0.05, background_coeffs=[20.0])
    xye_cli = _write_xye(
        tmp_path / "cu_pdeg2.xye",
        PowderPattern(x_sf, clean_cli.intensity, sigma=np.sqrt(np.maximum(clean_cli.intensity, 1.0))),
        np.sqrt(np.maximum(clean_cli.intensity, 1.0)),
    )
    out_cli = tmp_path / "out_cli_pdeg2"
    rc = main(
        [
            "xrd",
            "lebail",
            str(cu_cif),
            str(xye_cli),
            "--instrument",
            str(prm_num),
            "--out-dir",
            str(out_cli),
        ]
    )
    assert rc == 0
    cli_sum = json.loads(capsys.readouterr().out)
    assert cli_sum["instrument"]["p_deg2"] == pytest.approx(inst_prm.p_deg2)

    # --- Noiseless s2 == 0 covariance stays nonzero PSD ---
    jac_nl = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]], dtype=float)
    cov_nl, sing_nl, _, _ = _compute_cov_from_jac(jac_nl, np.zeros(3), 3, 2, ["a", "b"])
    assert sing_nl == 0
    assert np.all(np.diag(cov_nl) > 0.0)


def test_gpt_round3_closure_regressions(tmp_path: Path) -> None:
    from mattercu.diffraction.rietveld_native import (
        _compute_cov_from_jac,
        _prescale_cell_isotropic,
    )

    # --- 1. C5 + Smooth Covariance: max(s2, 1.0) continuity & overlapping 2-phase Cu rejection ---
    jac = np.array([[1.0, 0.2], [0.0, 2.0], [1.0, 1.0]], dtype=float)
    dof = 1
    cov_by_s2: dict[float, np.ndarray] = {}
    for s2_val in (0.0, 1e-30, 1.01e-30, 0.5, 1.0, 2.0):
        r_w = np.array([math.sqrt(s2_val * dof), 0.0, 0.0], dtype=float)
        cov_s, sing_s, _, _ = _compute_cov_from_jac(jac, r_w, 3, 2, ["a", "b"])
        assert sing_s == 0
        cov_by_s2[s2_val] = cov_s
    for s2_val in (0.0, 1e-30, 1.01e-30, 0.5):
        np.testing.assert_allclose(cov_by_s2[s2_val], cov_by_s2[1.0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(cov_by_s2[2.0], 2.0 * cov_by_s2[1.0], rtol=1e-12, atol=1e-15)

    cu1_cif = _cu_cif(tmp_path, a=3.615, name="cu_ov1.cif")
    cu2_cif = _cu_cif(tmp_path, a=3.616, name="cu_ov2.cif")
    cu1 = AsymmetricCrystal.from_cif(cu1_cif)
    cu2 = AsymmetricCrystal.from_cif(cu2_cif)
    x_ov = np.linspace(35.0, 95.0, 1201)
    inst_ov = InstrumentParams(wavelength=1.5406, x_deg=0.04, y_deg=0.02)
    y_ov1 = simulate_rietveld_pattern(cu1, x_ov, inst_ov, scale=0.00015).intensity
    y_ov2 = simulate_rietveld_pattern(cu2, x_ov, inst_ov, scale=0.00015).intensity
    pat_ov = PowderPattern(
        x_ov,
        100.0 + y_ov1 + y_ov2,
        sigma=np.full_like(x_ov, 10.0),
        data_category="synthetic",
    )
    rep_ov = refine_rietveld_native(
        {"cu1": cu1_cif, "cu2": cu2_cif},
        pat_ov,
        inst_ov,
        out_dir=tmp_path / "out_r3_overlap",
        background_degree=1,
        rollback_on_reject=True,
    )
    assert rep_ov["status"] != "completed"
    assert rep_ov["cell_estimates"] == {}
    assert "bragg" in rep_ov.get("error", "").lower()

    # --- 2. SF-1: fixed-width ICONS with completely occupied 10-char ratio ---
    for ratio_str, ratio_val in (("0.51234567", 0.51234567), ("1.00000000", 1.0)):
        p_ic = tmp_path / f"icons_full_{ratio_str}.prm"
        p_ic.write_text(
            f"INS   HTYPE   PXCR\n"
            f"INS  1 ICONS  1.540500  1.544300       0.0                 0.7    0{ratio_str}\n",
            encoding="utf-8",
        )
        inst_ic = read_instrument_params(p_ic)
        assert inst_ic.polarization == pytest.approx(0.7)
        assert inst_ic.secondary_ratio == pytest.approx(ratio_val)

    # --- 3. Adversarial #1: single-channel spike rejected even with rollback_on_reject=True ---
    x_spk = np.linspace(35.0, 95.0, 601)
    y_spk = np.full_like(x_spk, 100.0)
    idx_spk = int(np.argmin(np.abs(x_spk - 43.3)))
    y_spk[idx_spk] = 300.0
    pat_spk = PowderPattern(
        x_spk, y_spk, sigma=np.full_like(x_spk, 10.0), data_category="synthetic"
    )
    rep_spk = refine_rietveld_native(
        cu1_cif,
        pat_spk,
        InstrumentParams(wavelength=1.5406, u_deg2=0.01, v_deg2=-0.002, w_deg2=0.01),
        out_dir=tmp_path / "out_r3_spike",
        background_degree=1,
        rollback_on_reject=True,
    )
    assert rep_spk["status"] != "completed"
    assert rep_spk["cell_estimates"] == {}
    assert "bragg" in rep_spk.get("error", "").lower()

    # --- 4. Adversarial #2: _prescale_cell_isotropic unclipped beyond 3.99 A^-1 ---
    ni_cif = _write_cif(
        tmp_path,
        "ni_prescale_r3.cif",
        """
# data_category: synthetic
data_NiR3
_cell_length_a 3.524000
_cell_length_b 3.524000
_cell_length_c 3.524000
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'F m -3 m'
_space_group_IT_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ni1 Ni 0.0 0.0 0.0 1.0 0.005
""",
    )
    ni_true_cif = _write_cif(
        tmp_path,
        "ni_prescale_r3_true.cif",
        ni_cif.read_text(encoding="utf-8").replace("3.524000", f"{3.524 * 1.03:.6f}"),
    )
    ni_ref = AsymmetricCrystal.from_cif(ni_cif)
    ni_true = AsymmetricCrystal.from_cif(ni_true_cif)
    x_ni = np.linspace(104.7, 106.2, 601)
    inst_ni = InstrumentParams(wavelength=0.408, u_deg2=0.0, v_deg2=0.0, w_deg2=0.0005)
    y_ni = simulate_rietveld_pattern(
        ni_true, x_ni, inst_ni, scale=0.05, background_coeffs=[20.0]
    ).intensity
    ni_aligned = _prescale_cell_isotropic(ni_ref, x_ni, y_ni, inst_ni, max_dilation=0.04)
    dil_found = ni_aligned.cell[0] / ni_ref.cell[0] - 1.0
    assert dil_found == pytest.approx(0.03, abs=0.003)

    # --- 5. Adversarial #3: Le Bail rejects exact linear background (100 + x) ---
    x_lin = np.linspace(35.0, 95.0, 1201)
    pat_lin = PowderPattern(
        x_lin, 100.0 + x_lin, sigma=np.full_like(x_lin, 10.0), data_category="synthetic"
    )
    with pytest.raises(ValueError, match="background|Bragg"):
        run_le_bail(
            cu1,
            pat_lin,
            InstrumentParams(wavelength=1.5406, x_deg=0.2, y_deg=0.1),
        )

    # --- 6. Adversarial #4: missing-header and duplicate GSAS-I PRCF records rejected ---
    prcf_base_hdr = "INS  1PRCF1     3    8      0.01"
    prcf_base_c1 = "INS  1PRCF11   2.0  -2.0  5.0  0.1"
    prcf_base_c2 = "INS  1PRCF12   1.0   0.5  0.015 0.015"
    icons_line = (
        "INS  1 ICONS  1.540500  1.544300       0.0         0       0.7    0       0.5   "
    )
    for label, extra_lines, pat_re in (
        ("missing_hdr_num", [prcf_base_c1, prcf_base_c2], "Missing.*PRCF"),
        (
            "missing_hdr_alt",
            [prcf_base_c1.replace("PRCF11", "PRCF 1"), prcf_base_c2.replace("PRCF12", "PRCF 2")],
            "Missing.*PRCF",
        ),
        ("dup_hdr", [prcf_base_hdr, prcf_base_hdr, prcf_base_c1, prcf_base_c2], "Duplicate.*PRCF"),
        ("dup_c1", [prcf_base_hdr, prcf_base_c1, prcf_base_c1, prcf_base_c2], "Duplicate.*PRCF"),
        ("dup_c2", [prcf_base_hdr, prcf_base_c1, prcf_base_c2, prcf_base_c2], "Duplicate.*PRCF"),
    ):
        p_bad = tmp_path / f"prcf_{label}.prm"
        p_bad.write_text(
            "\n".join(["INS   HTYPE   PXCR", icons_line, *extra_lines]) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=pat_re):
            read_instrument_params(p_bad)

    # --- 7. Adversarial #5: Le Bail excludes zero-support (200) group from HKLs & GoF ---
    x_cu_win = np.linspace(35.0, 49.0, 701)
    inst_cu_win = InstrumentParams(wavelength=1.54059, u_deg2=0.0, v_deg2=0.0, w_deg2=0.01)
    clean_cu_win = simulate_rietveld_pattern(
        cu1, x_cu_win, inst_cu_win, scale=0.05, background_coeffs=[20.0]
    )
    obs_cu_win = PowderPattern(
        x_cu_win,
        clean_cu_win.intensity,
        sigma=np.sqrt(np.maximum(clean_cu_win.intensity, 1.0)),
        data_category="synthetic",
    )
    res_cu_win = run_le_bail(
        cu1, obs_cu_win, inst_cu_win, max_iter=1, refine_profile=False, prescale_cell=False
    )
    all_hkls = {h for grp in res_cu_win.reflection_hkls for h in grp}
    assert (2, 0, 0) not in all_hkls
    assert (1, 1, 1) in all_hkls
    assert len(res_cu_win.reflection_hkls) == 1
    assert len(res_cu_win.reflection_intensities) == 1
    # n_params = 1 (cell a) + 1 (shift) + 6 (bg) + 1 (supported group (111)) = 9
    expected_chi2 = float(np.sum((res_cu_win.residual / obs_cu_win.sigma) ** 2))
    expected_gof = math.sqrt(expected_chi2 / (len(x_cu_win) - 9))
    assert res_cu_win.gof == pytest.approx(expected_gof, rel=1e-12, abs=1e-12)


def test_round4_audit_regressions(tmp_path: Path) -> None:
    """Round-4 audit regressions: whitespace ICONS straddling and Le Bail noise warning."""
    # --- 1. R4-1: whitespace ICONS lines must not split tokens across fixed columns ---
    p_single = tmp_path / "icons_ws_single.prm"
    p_single.write_text(
        "INS   HTYPE   PXCR\n"
        "INS  1 ICONS 1.54059001\n",
        encoding="utf-8",
    )
    inst_single = read_instrument_params(p_single)
    assert inst_single.wavelength == pytest.approx(1.54059001, abs=1e-12)
    assert inst_single.secondary_wavelength is None
    assert inst_single.secondary_ratio == pytest.approx(0.0, abs=1e-12)
    assert inst_single.zero_deg == pytest.approx(0.0, abs=1e-12)

    p_ws_col22_32 = tmp_path / "icons_ws_col22_32.prm"
    p_ws_col22_32.write_text(
        "INS   HTYPE   PXCR\n"
        "INS  1 ICONS 1.54059001 1.54439005 0.0\n",
        encoding="utf-8",
    )
    inst_ws2 = read_instrument_params(p_ws_col22_32)
    assert inst_ws2.wavelength == pytest.approx(1.54059001, abs=1e-12)
    assert inst_ws2.secondary_wavelength == pytest.approx(1.54439005, abs=1e-12)
    assert inst_ws2.zero_deg == pytest.approx(0.0, abs=1e-12)

    p_ws_col32_only = tmp_path / "icons_ws_col32_only.prm"
    p_ws_col32_only.write_text(
        "INS   HTYPE   PXCR\n"
        "INS  1 ICONS  1.540590  1.54439005\n",
        encoding="utf-8",
    )
    inst_ws32 = read_instrument_params(p_ws_col32_only)
    assert inst_ws32.wavelength == pytest.approx(1.54059, abs=1e-12)
    assert inst_ws32.secondary_wavelength == pytest.approx(1.54439005, abs=1e-12)
    assert inst_ws32.zero_deg == pytest.approx(0.0, abs=1e-12)

    # Whitespace token straddling col 67 with short ratio must not use fixed-width slicing.
    p_ws_col67 = tmp_path / "icons_ws_col67.prm"
    p_ws_col67.write_text(
        "INS   HTYPE   PXCR\n"
        "INS  1 ICONS  1.540500  1.544300       0.0                 0.7   00.50\n",
        encoding="utf-8",
    )
    inst_ws67 = read_instrument_params(p_ws_col67)
    assert inst_ws67.wavelength == pytest.approx(1.5405, abs=1e-12)
    assert inst_ws67.secondary_wavelength == pytest.approx(1.5443, abs=1e-12)
    assert inst_ws67.zero_deg == pytest.approx(0.0, abs=1e-12)
    # In whitespace fallback, fields are [1.5405, 1.5443, 0.0, 0.7, 0.5] -> IPOLA defaults to 0.
    assert inst_ws67.polarization == pytest.approx(0.5, abs=1e-12)
    assert inst_ws67.secondary_ratio == pytest.approx(0.5, abs=1e-12)

    # Valid fixed-width blank reserved + POLA=0.7 + IPOLA=0 + full 10-char ratio touching col 67.
    for ratio_str, ratio_val in (("0.51234567", 0.51234567), ("1.00000000", 1.0)):
        p_full = tmp_path / f"icons_r4_full_{ratio_str}.prm"
        p_full.write_text(
            "INS   HTYPE   PXCR\n"
            f"INS  1 ICONS  1.540500  1.544300       0.0                 0.7    0{ratio_str}\n",
            encoding="utf-8",
        )
        inst_full = read_instrument_params(p_full)
        assert inst_full.wavelength == pytest.approx(1.5405, abs=1e-12)
        assert inst_full.secondary_wavelength == pytest.approx(1.5443, abs=1e-12)
        assert inst_full.zero_deg == pytest.approx(0.0, abs=1e-12)
        assert inst_full.polarization == pytest.approx(0.7, abs=1e-12)
        assert inst_full.secondary_ratio == pytest.approx(ratio_val, abs=1e-12)

    # Real INST_XRY.PRM format (blank reserved, POLA=0.7, IPOLA=0, Ratio=0.5).
    p_xry = tmp_path / "inst_xry_fmt.prm"
    p_xry.write_text(
        "INS   HTYPE   PXCR\n"
        "INS  1 ICONS  1.540500  1.544300       0.0                 0.7    0       0.5   \n",
        encoding="utf-8",
    )
    inst_xry = read_instrument_params(p_xry)
    assert inst_xry.wavelength == pytest.approx(1.5405, abs=1e-12)
    assert inst_xry.secondary_wavelength == pytest.approx(1.5443, abs=1e-12)
    assert inst_xry.zero_deg == pytest.approx(0.0, abs=1e-12)
    assert inst_xry.polarization == pytest.approx(0.7, abs=1e-12)
    assert inst_xry.secondary_ratio == pytest.approx(0.5, abs=1e-12)

    # R5-1: adjacent occupied fixed-width fields (full-width zero, Lam2, POLA) must parse cleanly.
    for tag, icons_line, exp_lam2, exp_zero, exp_pola in (
        (
            "neg_zero",
            "INS  1 ICONS  1.540500  1.544300-10.000000         0       0.7    0       0.5   \n",
            1.5443,
            -0.1,
            0.7,
        ),
        (
            "pos_zero",
            "INS  1 ICONS  1.540500  1.5443001.25000000         0       0.7    0       0.5   \n",
            1.5443,
            0.0125,
            0.7,
        ),
        (
            "full_lam2",
            "INS  1 ICONS  1.5405001.54439005       0.0         0       0.7    0       0.5   \n",
            1.54439005,
            0.0,
            0.7,
        ),
        (
            "full_pola",
            "INS  1 ICONS  1.540500  1.544300       0.0         00.70000000    0       0.5   \n",
            1.5443,
            0.0,
            0.7,
        ),
    ):
        p_adj = tmp_path / f"icons_r5_{tag}.prm"
        p_adj.write_text("INS   HTYPE   PXCR\n" + icons_line, encoding="utf-8")
        inst_adj = read_instrument_params(p_adj)
        assert inst_adj.wavelength == pytest.approx(1.5405, abs=1e-12)
        assert inst_adj.secondary_wavelength == pytest.approx(exp_lam2, abs=1e-12)
        assert inst_adj.zero_deg == pytest.approx(exp_zero, abs=1e-12)
        assert inst_adj.polarization == pytest.approx(exp_pola, abs=1e-12)
        assert inst_adj.secondary_ratio == pytest.approx(0.5, abs=1e-12)

    # Malformed non-numeric token in whitespace ICONS must raise ValueError (never silently truncate).
    p_bad_ws = tmp_path / "icons_r5_bad_ws.prm"
    p_bad_ws.write_text(
        "INS   HTYPE   PXCR\n"
        "INS  1 ICONS 1.5405 BADTOKEN 0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid GSAS-I ICONS token"):
        read_instrument_params(p_bad_ws)

    # --- 2. R4-2: orthorhombic P m m m Ni (5, 6, 7) pure Poisson noise warns no_bragg_signal ---
    ni_ortho_cif = _write_cif(
        tmp_path,
        "ni_ortho_pmmm_r4.cif",
        """
# data_category: synthetic
data_NiOrthoR4
_cell_length_a 5.000000
_cell_length_b 6.000000
_cell_length_c 7.000000
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P m m m'
_space_group_IT_number 47
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ni1 Ni 0.0 0.0 0.0 1.0 0.005
""",
    )
    ni_ortho = AsymmetricCrystal.from_cif(ni_ortho_cif)
    x_noise = np.linspace(35.0, 95.0, 1201)
    y_noise = np.random.default_rng(16).poisson(100.0, size=len(x_noise)).astype(float)
    inst_noise = InstrumentParams(wavelength=1.5406)
    for sig_val in (10.0, 11.0):
        pat_noise = PowderPattern(
            x_noise,
            y_noise,
            sigma=np.full_like(x_noise, sig_val),
            data_category="synthetic",
        )
        res_noise = run_le_bail(ni_ortho, pat_noise, inst_noise)
        assert "no_bragg_signal" in res_noise.warnings, (
            f"Expected no_bragg_signal for sigma={sig_val}, "
            f"got warnings={res_noise.warnings}, n_groups={len(res_noise.reflection_intensities)}"
        )
