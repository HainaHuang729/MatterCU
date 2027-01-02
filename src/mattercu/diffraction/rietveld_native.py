"""Clean-room native X-ray instrument I/O, TCH/March-Dollase forward kernel, and Le Bail."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from mattercu.constants import validate_data_category

from .crystal_model import AsymmetricCrystal
from .forward import _friedel_pairs, _it92_coefficients, _structure_factors_squared
from .profile import PowderPattern

_GSAS_VAR_TO_FWHM2 = 8.0 * math.log(2.0) * 1e-4
_FWHM_PER_SIGMA = math.sqrt(8.0 * math.log(2.0))
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_H_MIN_DEG = 1e-4
_TAIL_H_MULT = 12.0
_PAIR_CHUNK_SIZE = 500_000
_D_MERGE_TOL_A = 1e-6

# 7-point Gauss-Legendre quadrature on u in (0, 1) with symmetric-slit density 2*(1-u).
_GL_X, _GL_W = np.polynomial.legendre.leggauss(7)
_FCJ_U = 0.5 * (_GL_X + 1.0)
_FCJ_RAW_W = 0.5 * _GL_W * (2.0 * (1.0 - _FCJ_U))
_FCJ_WEIGHTS = _FCJ_RAW_W / np.sum(_FCJ_RAW_W)
_FCJ_U.setflags(write=False)
_FCJ_WEIGHTS.setflags(write=False)

_BANK_RE = re.compile(r"^\s*BANK\s+(\S+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(.*)$", re.IGNORECASE)
_INS_RE = re.compile(r"^\s*INS\s+(\d+)\s*(ICONS|PRCF\s*11|PRCF\s*12)\b\s*(.*)$", re.IGNORECASE)
_LENGTH_NAMES = frozenset({"a", "b", "c"})


@dataclass(frozen=True)
class InstrumentParams:
    """Internal X-ray powder instrument and Thompson-Cox-Hastings profile parameters.

    Gaussian Caglioti parameters (u_deg2, v_deg2, w_deg2) are FWHM^2 in deg^2,
    Lorentzian parameters (x_deg, y_deg) are FWHM in deg, zero_deg and azimuth_deg
    are in degrees, and polarization is p in [0, 1] for
    P(2theta) = 0.5 * ((1 + cos^2(2theta)) + (2*p - 1) * cos(2*azimuth_deg) * sin^2(2theta)).
    """

    wavelength: float
    secondary_wavelength: float | None = None
    secondary_ratio: float = 0.5
    polarization: float = 0.5
    azimuth_deg: float = 0.0
    zero_deg: float = 0.0
    u_deg2: float = 0.005
    v_deg2: float = -0.002
    w_deg2: float = 0.005
    x_deg: float = 0.0
    y_deg: float = 0.0
    asym: float = 0.0

    def __post_init__(self) -> None:
        wav = float(self.wavelength)
        if not math.isfinite(wav) or wav <= 0.0:
            raise ValueError("wavelength must be positive and finite")
        object.__setattr__(self, "wavelength", wav)

        sec = self.secondary_wavelength
        if sec is not None:
            sec = float(sec)
            if not math.isfinite(sec) or sec <= 0.0:
                raise ValueError("secondary_wavelength must be positive and finite")
        object.__setattr__(self, "secondary_wavelength", sec)

        ratio = float(self.secondary_ratio)
        if not math.isfinite(ratio) or ratio < 0.0:
            raise ValueError("secondary_ratio must be finite and nonnegative")
        object.__setattr__(self, "secondary_ratio", ratio)

        pol = float(self.polarization)
        if not math.isfinite(pol) or not 0.0 <= pol <= 1.0:
            raise ValueError("polarization must be finite and lie in [0, 1]")
        object.__setattr__(self, "polarization", pol)

        for field in (
            "azimuth_deg",
            "zero_deg",
            "u_deg2",
            "v_deg2",
            "w_deg2",
            "x_deg",
            "y_deg",
            "asym",
        ):
            val = float(getattr(self, field))
            if not math.isfinite(val):
                raise ValueError(f"{field} must be finite")
            object.__setattr__(self, field, val)
        if self.asym < 0.0:
            raise ValueError("asym must be nonnegative")


@dataclass(frozen=True, eq=False)
class LeBailResult:
    """Result of model-free Le Bail intensity extraction with cell/profile refinement."""

    crystal: AsymmetricCrystal
    instrument: InstrumentParams
    rwp_percent: float
    rp_percent: float
    gof: float
    calculated: np.ndarray
    background: np.ndarray
    residual: np.ndarray
    reflection_intensities: np.ndarray
    warnings: tuple[str, ...] = ()
    data_category: str = "unverified_prediction"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        for name in ("rwp_percent", "rp_percent", "gof"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, val)
        for name in ("calculated", "background", "residual", "reflection_intensities"):
            arr = np.array(getattr(self, name), dtype=float, copy=True)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must contain only finite values")
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)


def _fortran_float(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


def _parse_gsas_prm(text: str) -> InstrumentParams:
    icons: list[float] | None = None
    prcf11: list[float] | None = None
    prcf12: list[float] | None = None
    chosen_bank: int | None = None

    for line in text.splitlines():
        match = _INS_RE.match(line)
        if not match:
            continue
        bank_num = int(match.group(1))
        if chosen_bank is None:
            chosen_bank = bank_num
        elif bank_num != chosen_bank:
            continue
        tag = re.sub(r"\s+", "", match.group(2)).upper()
        tokens = match.group(3).split()
        vals: list[float] = []
        for tok in tokens:
            try:
                vals.append(_fortran_float(tok))
            except ValueError:
                break
        if tag == "ICONS" and vals:
            icons = vals
        elif tag == "PRCF11" and vals:
            prcf11 = vals
        elif tag == "PRCF12" and vals:
            prcf12 = vals

    if icons is None or not icons:
        raise ValueError("Missing GSAS-I INS ICONS wavelength record")
    lam1 = icons[0]
    lam2 = icons[1] if len(icons) > 1 else 0.0
    zero_deg = (icons[2] * 0.01) if len(icons) > 2 else 0.0
    raw_pola = icons[4] if len(icons) > 4 else 1.0
    ipola = int(round(icons[5])) if len(icons) > 5 else 0
    if ipola == 0:
        if not math.isfinite(raw_pola) or raw_pola < 0.0:
            raise ValueError(f"GSAS-I monochromator POLA must be nonnegative, got {raw_pola}")
        polariz = 1.0 / (1.0 + raw_pola)
    elif ipola == 1:
        polariz = raw_pola
    else:
        raise ValueError(f"Unsupported GSAS-I IPOLA flag: {ipola}")
    ratio = icons[6] if len(icons) > 6 else (0.5 if lam2 > 0.0 else 0.0)
    if lam2 <= 0.0 or abs(lam2 - lam1) <= 1e-12 or ratio <= 0.0:
        sec_wav: float | None = None
        sec_ratio = 0.0
    else:
        sec_wav = lam2
        sec_ratio = ratio

    u_deg2 = (_GSAS_VAR_TO_FWHM2 * prcf11[0]) if prcf11 and len(prcf11) > 0 else 0.005
    v_deg2 = (_GSAS_VAR_TO_FWHM2 * prcf11[1]) if prcf11 and len(prcf11) > 1 else -0.002
    w_deg2 = (_GSAS_VAR_TO_FWHM2 * prcf11[2]) if prcf11 and len(prcf11) > 2 else 0.005
    x_deg = (0.01 * prcf11[3]) if prcf11 and len(prcf11) > 3 else 0.0
    y_deg = (0.01 * prcf12[0]) if prcf12 and len(prcf12) > 0 else 0.0
    s_l = prcf12[2] if prcf12 and len(prcf12) > 2 else 0.0
    h_l = prcf12[3] if prcf12 and len(prcf12) > 3 else 0.0
    asym = max(0.0, s_l + h_l)

    return InstrumentParams(
        wavelength=lam1,
        secondary_wavelength=sec_wav,
        secondary_ratio=sec_ratio,
        polarization=polariz,
        azimuth_deg=0.0,
        zero_deg=zero_deg,
        u_deg2=u_deg2,
        v_deg2=v_deg2,
        w_deg2=w_deg2,
        x_deg=x_deg,
        y_deg=y_deg,
        asym=asym,
    )


def _parse_gsas_instprm(text: str) -> InstrumentParams:
    kv: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        kv[key.strip().lower()] = value.strip()

    def _get_float(key: str, default: float) -> float:
        raw = kv.get(key)
        if raw is None or raw == "":
            return default
        return _fortran_float(raw.split()[0])

    has_lam = "lam" in kv
    has_lam1 = "lam1" in kv
    if not has_lam and not has_lam1:
        raise ValueError("Missing wavelength (Lam or Lam1) in GSAS-II .instprm file")

    lam1 = _get_float("lam1", 0.0) if has_lam1 else _get_float("lam", 0.0)
    lam2 = _get_float("lam2", 0.0) if "lam2" in kv else 0.0
    ratio = _get_float("i(l2)/i(l1)", 0.5 if lam2 > 0.0 else 0.0)
    if lam2 <= 0.0 or abs(lam2 - lam1) <= 1e-12 or ratio <= 0.0:
        sec_wav: float | None = None
        sec_ratio = 0.0
    else:
        sec_wav = lam2
        sec_ratio = ratio

    polariz = _get_float("polariz.", _get_float("polariz", 0.5))
    azimuth_deg = _get_float("azimuth", 0.0)
    zero_deg = _get_float("zero", 0.0)
    u_deg2 = _GSAS_VAR_TO_FWHM2 * _get_float("u", 0.0) if "u" in kv else 0.005
    v_deg2 = _GSAS_VAR_TO_FWHM2 * _get_float("v", 0.0) if "v" in kv else -0.002
    w_deg2 = _GSAS_VAR_TO_FWHM2 * _get_float("w", 0.0) if "w" in kv else 0.005
    x_deg = 0.01 * _get_float("x", 0.0) if "x" in kv else 0.0
    y_deg = 0.01 * _get_float("y", 0.0) if "y" in kv else 0.0
    asym = max(0.0, _get_float("sh/l", 0.0)) if "sh/l" in kv else 0.0

    return InstrumentParams(
        wavelength=lam1,
        secondary_wavelength=sec_wav,
        secondary_ratio=sec_ratio,
        polarization=polariz,
        azimuth_deg=azimuth_deg,
        zero_deg=zero_deg,
        u_deg2=u_deg2,
        v_deg2=v_deg2,
        w_deg2=w_deg2,
        x_deg=x_deg,
        y_deg=y_deg,
        asym=asym,
    )


def read_instrument_params(path: str | Path) -> InstrumentParams:
    """Read GSAS-I .prm or GSAS-II .instprm into internal deg/deg^2 InstrumentParams."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8-sig")
    suffix = file_path.suffix.lower()
    if suffix == ".instprm":
        return _parse_gsas_instprm(text)
    if suffix != ".prm":
        non_comment = [
            ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")
        ]
        if non_comment and not any(ln.upper().startswith("INS") for ln in non_comment):
            if any(":" in ln for ln in non_comment):
                return _parse_gsas_instprm(text)
    return _parse_gsas_prm(text)


def _extract_fixed8_fields(line: str, *, allow_repeat: bool) -> list[float] | None:
    stripped = line.rstrip("\r\n")
    if not stripped.strip():
        return []
    out: list[float] = []
    for pos in range(0, min(len(stripped), 80), 8):
        chunk = stripped[pos : pos + 8]
        if not chunk.strip():
            continue
        try:
            out.append(_fortran_float(chunk))
            continue
        except ValueError:
            pass
        if (
            allow_repeat
            and len(chunk) == 8
            and chunk[:2].strip().isdigit()
            and chunk[2] == " "
            and chunk[2:8].strip()
            and " " not in chunk[2:8].strip()
        ):
            try:
                repeat = max(1, int(chunk[:2].strip()))
                val = _fortran_float(chunk[2:8])
                out.extend([val] * repeat)
                continue
            except ValueError:
                return None
        return None
    return out


def _parse_gsas_std_values(lines: list[str], nchan: int) -> tuple[np.ndarray, np.ndarray]:
    data_lines: list[str] = []
    for raw in lines:
        if _BANK_RE.match(raw):
            break
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        data_lines.append(raw)

    # 1. Prefer strict fixed-8 F8.0 (no repeat prefixes).
    plain_vals: list[float] = []
    plain_ok = True
    for raw in data_lines:
        parsed = _extract_fixed8_fields(raw, allow_repeat=False)
        if parsed is None:
            plain_ok = False
            break
        plain_vals.extend(parsed)
    if plain_ok and len(plain_vals) >= nchan:
        intensity = np.asarray(plain_vals[:nchan], dtype=float)
        return intensity, np.sqrt(np.maximum(intensity, 1.0))

    # 2. Allow fixed-8 (I2, F6.0) repeat counts only when the entire block matches nchan exactly.
    repeat_vals: list[float] = []
    repeat_ok = True
    for raw in data_lines:
        parsed = _extract_fixed8_fields(raw, allow_repeat=True)
        if parsed is None:
            repeat_ok = False
            break
        repeat_vals.extend(parsed)
    if repeat_ok and len(repeat_vals) == nchan:
        intensity = np.asarray(repeat_vals, dtype=float)
        return intensity, np.sqrt(np.maximum(intensity, 1.0))

    # 3. Free-format whitespace-delimited fallback.
    ws_vals: list[float] = []
    for raw in data_lines:
        if len(ws_vals) >= nchan:
            break
        ws_vals.extend(_fortran_float(tok) for tok in raw.split())
    if len(ws_vals) < nchan:
        raise ValueError(f"Expected {nchan} STD intensity values, found {len(ws_vals)}")
    intensity = np.asarray(ws_vals[:nchan], dtype=float)
    sigma = np.sqrt(np.maximum(intensity, 1.0))
    return intensity, sigma


def _parse_gsas_esd_pairs(lines: list[str], nchan: int) -> tuple[np.ndarray, np.ndarray]:
    numbers: list[float] = []
    needed = 2 * nchan
    for raw in lines:
        if len(numbers) >= needed:
            break
        if _BANK_RE.match(raw):
            break
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parsed = _extract_fixed8_fields(raw, allow_repeat=False)
        if parsed is None:
            parsed = [_fortran_float(tok) for tok in raw.split()]
        numbers.extend(parsed)
    if len(numbers) < needed:
        raise ValueError(f"Expected {nchan} ESD (intensity, sigma) pairs, found {len(numbers) // 2}")
    pairs = np.asarray(numbers[:needed], dtype=float).reshape(nchan, 2)
    return pairs[:, 0], pairs[:, 1]


def _parse_gsas_fxye(lines: list[str], nchan: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[tuple[float, float, float]] = []
    for raw in lines:
        if len(rows) >= nchan:
            break
        if _BANK_RE.match(raw):
            break
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        toks = stripped.split()
        if len(toks) < 3:
            raise ValueError(f"Invalid FXYE record (expected 3 columns): {raw!r}")
        rows.append((_fortran_float(toks[0]), _fortran_float(toks[1]), _fortran_float(toks[2])))
    if len(rows) < nchan:
        raise ValueError(f"Expected {nchan} FXYE records, found {len(rows)}")
    arr = np.asarray(rows[:nchan], dtype=float)
    return arr[:, 0] * 0.01, arr[:, 1], arr[:, 2]


def read_powder_data(path: str | Path, *, data_category: str | None = None) -> PowderPattern:
    """Read powder diffraction data from .xy/.xye, GSAS-I CONST STD/ESD, or APS 11-BM .fxye."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".xy", ".xye"}:
        return PowderPattern.read(file_path, data_category=data_category)

    text = file_path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    declared: str | None = None
    for ln in lines[:10]:
        stripped = ln.strip()
        if stripped.startswith("# data_category:"):
            declared = stripped.partition(":")[2].strip()
            break
    if declared is not None:
        if data_category is not None and data_category != declared:
            raise ValueError("Supplied data category conflicts with the file header")
        category = declared
    else:
        category = "unverified_prediction" if data_category is None else data_category
    validate_data_category(category)

    bank_idx: int | None = None
    bank_match: re.Match[str] | None = None
    for idx, ln in enumerate(lines):
        m = _BANK_RE.match(ln)
        if m:
            bank_idx = idx
            bank_match = m
            break
    if bank_idx is None or bank_match is None:
        raise ValueError(f"Missing GSAS BANK header in {file_path.name}")

    nchan = int(bank_match.group(2))
    bin_type = bank_match.group(4).upper()
    rest = bank_match.group(5).split()
    if len(rest) < 5:
        raise ValueError(f"Malformed BANK header in {file_path.name}: {lines[bank_idx]!r}")
    start_cdeg = _fortran_float(rest[0])
    step_cdeg = _fortran_float(rest[1])
    data_type = rest[4].upper()
    body = lines[bank_idx + 1 :]

    if data_type == "FXYE":
        two_theta, intensity, sigma = _parse_gsas_fxye(body, nchan)
    elif bin_type == "CONST" and data_type == "STD":
        two_theta = (start_cdeg + np.arange(nchan, dtype=float) * step_cdeg) * 0.01
        intensity, sigma = _parse_gsas_std_values(body, nchan)
    elif bin_type == "CONST" and data_type == "ESD":
        two_theta = (start_cdeg + np.arange(nchan, dtype=float) * step_cdeg) * 0.01
        intensity, sigma = _parse_gsas_esd_pairs(body, nchan)
    else:
        raise ValueError(
            f"Unsupported GSAS BANK format {bin_type}/{data_type} in {file_path.name}"
        )
    return PowderPattern(two_theta, intensity, sigma=sigma, data_category=category)


def _wavelength_components(instrument: InstrumentParams) -> tuple[tuple[float, float], ...]:
    if instrument.secondary_wavelength is None or instrument.secondary_ratio <= 0.0:
        return ((instrument.wavelength, 1.0),)
    total = 1.0 + instrument.secondary_ratio
    return (
        (instrument.wavelength, 1.0 / total),
        (instrument.secondary_wavelength, instrument.secondary_ratio / total),
    )


def _chebyshev_basis(x: np.ndarray, n_terms: int) -> np.ndarray:
    if n_terms <= 0:
        return np.empty((len(x), 0), dtype=float)
    span = float(x[-1] - x[0])
    if span <= 0.0:
        u = np.zeros_like(x)
    else:
        u = 2.0 * (x - x[0]) / span - 1.0
    return np.polynomial.chebyshev.chebvander(u, n_terms - 1)


def _solve_linear_background(
    basis: np.ndarray,
    y_obs: np.ndarray,
    y_model: np.ndarray,
    sigma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if basis.shape[1] == 0:
        return np.zeros_like(y_obs), np.empty(0, dtype=float)
    inv_sig = 1.0 / sigma
    coeffs, _, _, _ = np.linalg.lstsq(
        basis * inv_sig[:, None], (y_obs - y_model) * inv_sig, rcond=None
    )
    return basis @ coeffs, coeffs


def _fit_metrics(
    y_obs: np.ndarray,
    y_calc: np.ndarray,
    sigma: np.ndarray,
    n_params: int,
) -> tuple[float, float, float]:
    resid = y_obs - y_calc
    w = 1.0 / (sigma * sigma)
    chi2 = float(np.sum(w * resid * resid))
    denom_w = float(np.sum(w * y_obs * y_obs))
    rwp = 100.0 * math.sqrt(chi2 / denom_w) if denom_w > 0.0 else 0.0
    denom_p = float(np.sum(np.abs(y_obs)))
    rp = 100.0 * float(np.sum(np.abs(resid))) / denom_p if denom_p > 0.0 else 0.0
    dof = max(len(y_obs) - n_params, 1)
    gof = math.sqrt(chi2 / dof)
    return rwp, rp, gof


def _tch_fwhm_eta(
    tth_deg: np.ndarray, instrument: InstrumentParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    theta = np.deg2rad(tth_deg * 0.5)
    tan_t = np.tan(theta)
    cos_t = np.maximum(np.cos(theta), 1e-12)
    hg2 = instrument.u_deg2 * tan_t * tan_t + instrument.v_deg2 * tan_t + instrument.w_deg2
    clipped = hg2 < _H_MIN_DEG**2
    hg = np.sqrt(np.maximum(hg2, _H_MIN_DEG**2))
    hl = np.maximum(instrument.x_deg / cos_t + instrument.y_deg * tan_t, 0.0)
    h = (
        hg**5
        + 2.69269 * hg**4 * hl
        + 2.42843 * hg**3 * hl**2
        + 4.47163 * hg**2 * hl**3
        + 0.07842 * hg * hl**4
        + hl**5
    ) ** 0.2
    h = np.maximum(h, _H_MIN_DEG)
    q = hl / h
    eta = np.clip(1.36603 * q - 0.47719 * q * q + 0.11116 * q**3, 0.0, 1.0)
    return h, eta, clipped


def _fcj_shifts(tth_deg: np.ndarray, asym: float) -> np.ndarray:
    """Return axial-divergence shift matrix (n_lines, n_quad) in degrees (<= 0 for 2theta < 90)."""
    if asym <= 0.0:
        return np.zeros((len(tth_deg), 1), dtype=float)
    phi = np.minimum(_FCJ_U * asym, 0.5 * math.pi - 1e-4)
    cos_phi = np.cos(phi)[None, :]
    cos_2t = np.cos(np.deg2rad(tth_deg))[:, None]
    active = cos_2t > 0.0
    ratio = np.clip(np.where(active, cos_2t / cos_phi, 0.0), -1.0, 1.0)
    shifted = np.rad2deg(np.arccos(ratio)) - tth_deg[:, None]
    return np.where(active, shifted, 0.0)


def _eval_pv_component(
    dx: np.ndarray,
    h: np.ndarray,
    eta: np.ndarray,
) -> np.ndarray:
    sig = h / _FWHM_PER_SIGMA
    gam = 0.5 * h
    gauss = np.exp(-0.5 * (dx / sig) ** 2) / (_SQRT_2PI * sig)
    lorentz = gam / (math.pi * (dx * dx + gam * gam))
    return (1.0 - eta) * gauss + eta * lorentz


def _accumulate_profile_chunks(
    x: np.ndarray,
    line_tth_deg: np.ndarray,
    line_areas: np.ndarray,
    instrument: InstrumentParams,
) -> np.ndarray:
    y = np.zeros_like(x)
    if len(line_tth_deg) == 0:
        return y
    h_all, eta_all, _ = _tch_fwhm_eta(line_tth_deg, instrument)
    use_asym = instrument.asym > 0.0 and bool(np.any(line_tth_deg < 90.0))
    shifts_all = _fcj_shifts(line_tth_deg, instrument.asym) if use_asym else None
    n_quad = shifts_all.shape[1] if shifts_all is not None else 1

    centers = line_tth_deg + instrument.zero_deg
    rad = _TAIL_H_MULT * h_all
    left_pad = rad - (np.min(shifts_all, axis=1) if shifts_all is not None else 0.0)
    lo_all = x.searchsorted(centers - left_pad)
    hi_all = x.searchsorted(centers + rad)
    sizes = hi_all - lo_all
    keep = np.flatnonzero((sizes > 0) & (line_areas != 0.0))
    if len(keep) == 0:
        return y

    n_x = len(x)
    pos = 0
    while pos < len(keep):
        end = pos
        total = 0
        while end < len(keep) and (total == 0 or total + int(sizes[keep[end]]) <= _PAIR_CHUNK_SIZE):
            total += int(sizes[keep[end]])
            end += 1
        idx = keep[pos:end]
        sz = sizes[idx]
        lo = lo_all[idx]
        k = np.repeat(np.arange(len(idx)), sz)
        starts = np.cumsum(sz) - sz
        grid = np.arange(total) + (lo - starts)[k]
        dx = x[grid] - centers[idx[k]]
        hk = h_all[idx[k]]
        ek = eta_all[idx[k]]
        ak = line_areas[idx[k]]
        if shifts_all is not None and n_quad > 1:
            sk = shifts_all[idx[k]]
            prof = np.zeros_like(dx)
            for m in range(n_quad):
                prof += _FCJ_WEIGHTS[m] * _eval_pv_component(dx - sk[:, m], hk, ek)
        else:
            prof = _eval_pv_component(dx, hk, ek)
        y += np.bincount(grid, weights=ak * prof, minlength=n_x)
        pos = end
    return y


def _march_dollase_factors(
    hkls: np.ndarray,
    lengths: np.ndarray,
    lattice: np.ndarray,
    axis: tuple[int, int, int] | Sequence[float] | None,
    march_r: float,
) -> np.ndarray:
    r = float(march_r)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError("march_r must be finite and positive")
    if axis is None or abs(r - 1.0) <= 1e-15:
        return np.ones(len(hkls), dtype=float)
    axis_vec = np.asarray(axis, dtype=float)
    if axis_vec.shape != (3,) or not np.all(np.isfinite(axis_vec)) or np.linalg.norm(axis_vec) == 0.0:
        raise ValueError("preferred_orientation must be a non-zero 3-vector (h, k, l)")
    recip = np.linalg.inv(lattice).T
    g_h = hkls @ recip
    g_p = axis_vec @ recip
    g_p /= np.linalg.norm(g_p)
    cos_alpha = np.clip((g_h @ g_p) / lengths, -1.0, 1.0)
    cos2 = cos_alpha * cos_alpha
    sin2 = 1.0 - cos2
    return (r * r * cos2 + (1.0 / r) * sin2) ** (-1.5)


def _lp_factor(
    sin_theta: np.ndarray, polarization: float, azimuth_deg: float = 0.0
) -> np.ndarray:
    sin2 = sin_theta * sin_theta
    cos_t = np.sqrt(np.maximum(1.0 - sin2, 1e-24))
    cos_2t = 1.0 - 2.0 * sin2
    cos2_2t = cos_2t * cos_2t
    sin2_2t = 1.0 - cos2_2t
    cos_2az = math.cos(2.0 * math.radians(azimuth_deg))
    pol = 0.5 * ((1.0 + cos2_2t) + (2.0 * polarization - 1.0) * cos_2az * sin2_2t)
    return pol / (sin2 * cos_t)


def _search_g_limits(
    x: np.ndarray, instrument: InstrumentParams
) -> tuple[float, float, tuple[tuple[float, float], ...]]:
    components = _wavelength_components(instrument)
    wavs = [w for w, _ in components]
    w_min, w_max = min(wavs), max(wavs)
    h_est, _, _ = _tch_fwhm_eta(np.array([x[0], x[-1]], dtype=float), instrument)
    base_pad = max(2.0, _TAIL_H_MULT * float(np.max(h_est)))
    # FCJ axial divergence shifts peaks strictly toward lower 2theta for 2theta < 90 deg.
    hi_pad = base_pad + (float(np.rad2deg(instrument.asym)) if float(x[-1]) < 90.0 else 0.0)
    lo_deg = max(1e-3, float(x[0] - instrument.zero_deg - base_pad))
    hi_deg = min(179.999, float(x[-1] - instrument.zero_deg + hi_pad))
    g_min = 2.0 * math.sin(math.radians(lo_deg * 0.5)) / w_max
    g_max = 2.0 * math.sin(math.radians(hi_deg * 0.5)) / w_min
    if g_max >= 4.0:
        raise ValueError("IT92 form factors require sin(theta)/wavelength < 2 inverse angstroms")
    return g_min, g_max, components


def _phase_reflection_lines(
    crystal: AsymmetricCrystal,
    x: np.ndarray,
    instrument: InstrumentParams,
    *,
    preferred_orientation: tuple[int, int, int] | Sequence[float] | None = None,
    march_r: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (line_two_theta_deg, line_areas) without 1/V^2 (Hill-Howard convention)."""
    g_min, g_max, components = _search_g_limits(x, instrument)
    ps = crystal.expand_to_powder_structure()
    coeffs, site_idx = _it92_coefficients(ps.species)
    hkls, lengths = _friedel_pairs(ps.lattice, g_min, g_max)
    if len(hkls) == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    f2 = _structure_factors_squared(ps, hkls, lengths, coeffs, site_idx)
    keep = f2 > 0.0
    if not np.any(keep):
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    hkls = hkls[keep]
    lengths = lengths[keep]
    f2 = f2[keep]
    po = _march_dollase_factors(hkls, lengths, ps.lattice, preferred_orientation, march_r)
    # Factor 2 accounts for both +/- Friedel mates; NO 1/V^2 division (Hill-Howard ZMV scale).
    base_weight = 2.0 * f2 * po

    order = np.argsort(lengths)
    lengths = lengths[order]
    base_weight = base_weight[order]
    d_vals = 1.0 / lengths
    starts = np.r_[0, 1 + np.flatnonzero(np.abs(np.diff(d_vals)) > _D_MERGE_TOL_A)]
    merged_w = np.add.reduceat(base_weight, starts)
    merged_g = np.add.reduceat(lengths * base_weight, starts) / merged_w

    tth_list: list[np.ndarray] = []
    area_list: list[np.ndarray] = []
    for wav, w_comp in components:
        sin_t = merged_g * (0.5 * wav)
        valid = (sin_t > 0.0) & (sin_t < 1.0 - 1e-12)
        if not np.any(valid):
            continue
        st = sin_t[valid]
        tth = np.rad2deg(2.0 * np.arcsin(st))
        areas = (
            merged_w[valid]
            * _lp_factor(st, instrument.polarization, instrument.azimuth_deg)
            * w_comp
        )
        tth_list.append(tth)
        area_list.append(areas)
    if not tth_list:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    return np.concatenate(tth_list), np.concatenate(area_list)


def _normalize_phase_inputs(
    crystal: AsymmetricCrystal | Sequence[AsymmetricCrystal] | Mapping[str, AsymmetricCrystal],
    scale: float | Sequence[float] | Mapping[str, float],
    preferred_orientation: (
        tuple[int, int, int]
        | Sequence[tuple[int, int, int] | None]
        | Mapping[str, tuple[int, int, int] | None]
        | None
    ),
    march_r: float | Sequence[float] | Mapping[str, float],
) -> list[tuple[str, AsymmetricCrystal, float, tuple[int, int, int] | None, float]]:
    if isinstance(crystal, AsymmetricCrystal):
        names = [crystal.name]
        crystals = [crystal]
        single = True
    elif isinstance(crystal, Mapping):
        names = list(crystal.keys())
        crystals = list(crystal.values())
        single = False
    else:
        crystals = list(crystal)
        names = [c.name for c in crystals]
        single = False
    if not crystals:
        raise ValueError("At least one crystal phase is required")

    def _resolve_scalar(val, default, label: str) -> list[float]:
        if isinstance(val, Mapping):
            return [float(val.get(name, default)) for name in names]
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            if len(val) != len(crystals):
                raise ValueError(f"{label} length ({len(val)}) must match phase count ({len(crystals)})")
            return [float(v) for v in val]
        return [float(val)] * len(crystals)

    scales = _resolve_scalar(scale, 1.0, "scale")
    march_rs = _resolve_scalar(march_r, 1.0, "march_r")
    if any(not math.isfinite(s) or s < 0.0 for s in scales):
        raise ValueError("All phase scales must be finite and nonnegative")

    if preferred_orientation is None:
        po_axes: list[tuple[int, int, int] | None] = [None] * len(crystals)
    elif isinstance(preferred_orientation, Mapping):
        po_axes = [preferred_orientation.get(name) for name in names]
    elif single:
        po_axes = [tuple(preferred_orientation)]  # type: ignore[arg-type]
    else:
        po_axes = list(preferred_orientation)  # type: ignore[arg-type]
        if len(po_axes) != len(crystals):
            raise ValueError("preferred_orientation length must match phase count")

    return list(zip(names, crystals, scales, po_axes, march_rs))


def simulate_rietveld_pattern(
    crystal: AsymmetricCrystal | Sequence[AsymmetricCrystal] | Mapping[str, AsymmetricCrystal],
    two_theta: Sequence[float] | np.ndarray,
    instrument: InstrumentParams,
    *,
    scale: float | Sequence[float] | Mapping[str, float] = 1.0,
    background_coeffs: Sequence[float] | np.ndarray | None = None,
    preferred_orientation: (
        tuple[int, int, int]
        | Sequence[tuple[int, int, int] | None]
        | Mapping[str, tuple[int, int, int] | None]
        | None
    ) = None,
    march_r: float | Sequence[float] | Mapping[str, float] = 1.0,
) -> PowderPattern:
    """Simulate a single- or multi-phase TCH pseudo-Voigt powder pattern (Hill-Howard scale)."""
    x = np.array(two_theta, dtype=float, copy=True)
    if (
        x.ndim != 1
        or len(x) < 2
        or not np.all(np.isfinite(x))
        or x[0] <= 0.0
        or x[-1] >= 180.0
        or np.any(np.diff(x) <= 0.0)
    ):
        raise ValueError("Expected increasing 2theta in (0, 180) degrees with at least two points")

    phases = _normalize_phase_inputs(crystal, scale, preferred_orientation, march_r)
    y = np.zeros_like(x)
    if background_coeffs is not None:
        coeffs = np.asarray(background_coeffs, dtype=float)
        if coeffs.ndim != 1 or not np.all(np.isfinite(coeffs)):
            raise ValueError("background_coeffs must be a finite 1D sequence")
        if len(coeffs) > 0:
            u = 2.0 * (x - x[0]) / (x[-1] - x[0]) - 1.0
            y += np.polynomial.chebyshev.chebval(u, coeffs)

    for _, phase_crys, phase_scale, po_axis, r_val in phases:
        if phase_scale == 0.0:
            continue
        tth, areas = _phase_reflection_lines(
            phase_crys,
            x,
            instrument,
            preferred_orientation=po_axis,
            march_r=r_val,
        )
        y += phase_scale * _accumulate_profile_chunks(x, tth, areas, instrument)
    return PowderPattern(x, y, data_category="synthetic")


def _scale_crystal_lengths(crystal: AsymmetricCrystal, factor: float) -> AsymmetricCrystal:
    names = crystal.free_cell_names()
    vals = crystal.free_cell_values().copy()
    for i, name in enumerate(names):
        if name in _LENGTH_NAMES:
            vals[i] *= factor
    return crystal.with_cell_params(vals)


def _prescale_cell_isotropic(
    crystal: AsymmetricCrystal,
    x: np.ndarray,
    y_obs: np.ndarray,
    instrument: InstrumentParams,
    *,
    max_dilation: float,
) -> AsymmetricCrystal:
    if max_dilation <= 0.0:
        return crystal
    # Expand reciprocal search bounds to cover the entire dilation interval.
    g_min, g_max, _ = _search_g_limits(x, instrument)
    g_lo = g_min * (1.0 - max_dilation)
    g_hi = min(g_max * (1.0 + max_dilation), 3.99)
    ps = crystal.expand_to_powder_structure()
    coeffs, site_idx = _it92_coefficients(ps.species)
    hkls, lengths = _friedel_pairs(ps.lattice, g_lo, g_hi)
    if len(hkls) == 0:
        return crystal
    f2 = _structure_factors_squared(ps, hkls, lengths, coeffs, site_idx)
    keep = f2 > 0.0
    if not np.any(keep):
        return crystal
    lengths0 = lengths[keep]
    w0 = np.sqrt(f2[keep])

    # Merge coincident lines once for ultra-fast 1D dilation scan.
    order = np.argsort(lengths0)
    lengths0 = lengths0[order]
    w0 = w0[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.abs(np.diff(1.0 / lengths0)) > _D_MERGE_TOL_A)]
    g_ref = np.add.reduceat(lengths0 * w0, starts) / np.add.reduceat(w0, starts)
    amp_ref = np.add.reduceat(w0, starts)

    step = float(np.median(np.diff(x)))
    y_pos = np.maximum(y_obs - float(np.percentile(y_obs, 10)), 0.0)
    wav = instrument.wavelength
    zero = instrument.zero_deg
    mid_2t = 0.5 * float(x[0] + x[-1])

    def _score_grid(dilations: np.ndarray, sigma_deg: float) -> float:
        y_env = gaussian_filter1d(y_pos, sigma=max(sigma_deg / step, 0.8), mode="constant")
        env_norm = float(np.linalg.norm(y_env))
        if env_norm <= 0.0:
            return 0.0
        best_d = 0.0
        best_s = -1.0
        inv_2s2 = 0.5 / (sigma_deg * sigma_deg)
        rad = 4.0 * sigma_deg
        for dil in dilations:
            sin_t = g_ref * (0.5 * wav / (1.0 + float(dil)))
            valid = (sin_t > 0.0) & (sin_t < 1.0 - 1e-12)
            if not np.any(valid):
                continue
            tth = np.rad2deg(2.0 * np.arcsin(sin_t[valid])) + zero
            in_win = (tth >= x[0] - rad) & (tth <= x[-1] + rad)
            if not np.any(in_win):
                continue
            tth = tth[in_win]
            amp = amp_ref[valid][in_win]
            # Fast cosine similarity between smoothed observed envelope and synthetic Gaussian stick sum.
            y_sim = np.zeros_like(x)
            los = x.searchsorted(tth - rad)
            his = x.searchsorted(tth + rad)
            for c, a, lo, hi in zip(tth, amp, los, his):
                if hi > lo:
                    diff = x[lo:hi] - c
                    y_sim[lo:hi] += a * np.exp(-inv_2s2 * diff * diff)
            sim_norm = float(np.linalg.norm(y_sim))
            if sim_norm <= 0.0:
                continue
            score = float(np.dot(y_env, y_sim)) / (env_norm * sim_norm)
            if score > best_s:
                best_s = score
                best_d = float(dil)
        return best_d

    n_coarse = max(61, int(math.ceil(2.0 * max_dilation / 0.0005)) | 1)
    n_coarse = min(n_coarse, 241)
    coarse_grid = np.linspace(-max_dilation, max_dilation, n_coarse)
    coarse_step = float(coarse_grid[1] - coarse_grid[0])
    sig_coarse = max(4.0 * step, 0.75 * coarse_step * mid_2t)
    d1 = _score_grid(coarse_grid, sig_coarse)

    fine_half = min(max_dilation, 2.0 * coarse_step)
    fine_lo = max(-max_dilation, d1 - fine_half)
    fine_hi = min(max_dilation, d1 + fine_half)
    fine_grid = np.linspace(fine_lo, fine_hi, 41)
    fine_step = float(fine_grid[1] - fine_grid[0])
    sig_fine = max(2.0 * step, 0.75 * fine_step * mid_2t)
    d_best = _score_grid(fine_grid, sig_fine)
    return _scale_crystal_lengths(crystal, 1.0 + d_best)


def _lebail_reflection_groups(
    crystal: AsymmetricCrystal,
    x: np.ndarray,
    instrument: InstrumentParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate space-group-allowed reflections grouped by coincident d-spacing.

    Returns (hkls_all, group_ids, group_mults) so groups stay strictly intact
    and degenerate lines can split continuously during least-squares cell refinement.
    """
    g_min, g_max, _ = _search_g_limits(x, instrument)
    ps = crystal.expand_to_powder_structure()
    hkls, lengths = _friedel_pairs(ps.lattice, g_min, g_max)
    if len(hkls) == 0:
        return np.empty((0, 3), dtype=int), np.empty(0, dtype=int), np.empty(0, dtype=float)
    absent = np.asarray(crystal._spacegroup.operations().systematic_absences(hkls), dtype=bool)
    keep = ~absent
    hkls = hkls[keep]
    lengths = lengths[keep]
    if len(hkls) == 0:
        return np.empty((0, 3), dtype=int), np.empty(0, dtype=int), np.empty(0, dtype=float)
    order = np.argsort(lengths)
    hkls = hkls[order]
    lengths = lengths[order]
    d_vals = 1.0 / lengths
    breaks = np.r_[True, np.abs(np.diff(d_vals)) > _D_MERGE_TOL_A]
    group_ids = np.cumsum(breaks) - 1
    n_groups = int(group_ids[-1]) + 1
    group_mults = np.bincount(group_ids, minlength=n_groups).astype(float)
    return hkls, group_ids, group_mults


def _build_lebail_support(
    x: np.ndarray,
    hkls: np.ndarray,
    group_ids: np.ndarray,
    group_mults: np.ndarray,
    lattice: np.ndarray,
    instrument: InstrumentParams,
    components: tuple[tuple[float, float], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build flat sparse (grid_idx, group_idx, profile_weight) for unit-intensity Le Bail groups."""
    recip = np.linalg.inv(lattice).T
    lengths = np.linalg.norm(hkls @ recip, axis=1)
    n_x = len(x)
    use_asym = instrument.asym > 0.0
    inv_mult = 1.0 / group_mults[group_ids]

    grids: list[np.ndarray] = []
    gids: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for wav, w_comp in components:
        sin_t = lengths * (0.5 * wav)
        valid = (sin_t > 0.0) & (sin_t < 1.0 - 1e-12)
        if not np.any(valid):
            continue
        st = sin_t[valid]
        tth = np.rad2deg(2.0 * np.arcsin(st))
        line_w = (
            _lp_factor(st, instrument.polarization, instrument.azimuth_deg)
            * w_comp
            * inv_mult[valid]
        )
        gid_v = group_ids[valid]
        h_all, eta_all, _ = _tch_fwhm_eta(tth, instrument)
        shifts_all = (
            _fcj_shifts(tth, instrument.asym)
            if (use_asym and bool(np.any(tth < 90.0)))
            else None
        )
        n_quad = shifts_all.shape[1] if shifts_all is not None else 1
        centers = tth + instrument.zero_deg
        rad = _TAIL_H_MULT * h_all
        left_pad = rad - (np.min(shifts_all, axis=1) if shifts_all is not None else 0.0)
        lo_all = x.searchsorted(centers - left_pad)
        hi_all = x.searchsorted(centers + rad)
        sizes = hi_all - lo_all
        keep = np.flatnonzero(sizes > 0)
        if len(keep) == 0:
            continue
        sz = sizes[keep]
        total = int(sz.sum())
        k = np.repeat(np.arange(len(keep)), sz)
        starts = np.cumsum(sz) - sz
        grid = np.arange(total) + (lo_all[keep] - starts)[k]
        idx_k = keep[k]
        dx = x[grid] - centers[idx_k]
        hk = h_all[idx_k]
        ek = eta_all[idx_k]
        if shifts_all is not None and n_quad > 1:
            sk = shifts_all[idx_k]
            prof = np.zeros_like(dx)
            for m in range(n_quad):
                prof += _FCJ_WEIGHTS[m] * _eval_pv_component(dx - sk[:, m], hk, ek)
        else:
            prof = _eval_pv_component(dx, hk, ek)
        grids.append(grid)
        gids.append(gid_v[idx_k])
        weights.append(line_w[idx_k] * prof)

    if not grids:
        return (
            np.empty(0, dtype=int),
            np.empty(0, dtype=int),
            np.empty(0, dtype=float),
        )
    grid_all = np.concatenate(grids)
    gid_all = np.concatenate(gids)
    w_all = np.concatenate(weights)
    # Clamp safety (indices are strictly within [0, n_x)).
    _ = n_x
    return grid_all, gid_all, w_all


def _em_update_intensities(
    x: np.ndarray,
    y_obs: np.ndarray,
    sigma: np.ndarray,
    bg_basis: np.ndarray,
    hkls: np.ndarray,
    group_ids: np.ndarray,
    group_mults: np.ndarray,
    lattice: np.ndarray,
    instrument: InstrumentParams,
    intensities: np.ndarray | None,
    bg: np.ndarray,
    n_em: int,
    *,
    update_bg_after: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    components = _wavelength_components(instrument)
    grid_idx, gid_idx, vals = _build_lebail_support(
        x, hkls, group_ids, group_mults, lattice, instrument, components
    )
    n_groups = len(group_mults)
    n_x = len(x)
    denom = np.bincount(gid_idx, weights=vals, minlength=n_groups)
    if intensities is None or len(intensities) != n_groups:
        y_net = np.maximum(y_obs - bg, 0.0)
        dx = float(np.median(np.diff(x)))
        total_obs_area = max(float(np.sum(y_net)) * dx, 1.0)
        total_unit_area = max(float(np.sum(denom)) * dx, 1e-30)
        cur_i = np.full(n_groups, total_obs_area / total_unit_area, dtype=float)
    else:
        cur_i = np.maximum(intensities.copy(), 0.0)
        if np.all(cur_i <= 0.0):
            cur_i[:] = 1.0

    y_bragg = np.bincount(grid_idx, weights=cur_i[gid_idx] * vals, minlength=n_x)
    for it in range(n_em):
        y_net = np.maximum(y_obs - bg, 0.0)
        eps = 1e-12 * max(float(np.max(y_bragg)), 1.0)
        ratio = np.where(y_bragg > eps, y_net / np.maximum(y_bragg, eps), 0.0)
        numer = np.bincount(gid_idx, weights=ratio[grid_idx] * vals, minlength=n_groups)
        cur_i = np.where(denom > 1e-30, cur_i * numer / np.maximum(denom, 1e-30), 0.0)
        y_bragg = np.bincount(grid_idx, weights=cur_i[gid_idx] * vals, minlength=n_x)
        if bg_basis.shape[1] > 0 and it >= update_bg_after and (it - update_bg_after) % 3 == 0:
            bg, _ = _solve_linear_background(bg_basis, y_obs, y_bragg, sigma)
    if bg_basis.shape[1] > 0:
        bg, _ = _solve_linear_background(bg_basis, y_obs, y_bragg, sigma)
    return cur_i, bg, y_bragg


def _eval_lebail_bragg(
    x: np.ndarray,
    hkls: np.ndarray,
    group_ids: np.ndarray,
    group_mults: np.ndarray,
    intensities: np.ndarray,
    lattice: np.ndarray,
    instrument: InstrumentParams,
    components: tuple[tuple[float, float], ...],
) -> np.ndarray:
    recip = np.linalg.inv(lattice).T
    lengths = np.linalg.norm(hkls @ recip, axis=1)
    per_hkl = intensities[group_ids] / group_mults[group_ids]
    tth_list: list[np.ndarray] = []
    area_list: list[np.ndarray] = []
    for wav, w_comp in components:
        sin_t = lengths * (0.5 * wav)
        valid = (sin_t > 0.0) & (sin_t < 1.0 - 1e-12)
        if not np.any(valid):
            continue
        st = sin_t[valid]
        tth_list.append(np.rad2deg(2.0 * np.arcsin(st)))
        area_list.append(
            per_hkl[valid]
            * _lp_factor(st, instrument.polarization, instrument.azimuth_deg)
            * w_comp
        )
    if not tth_list:
        return np.zeros_like(x)
    return _accumulate_profile_chunks(
        x, np.concatenate(tth_list), np.concatenate(area_list), instrument
    )


def run_le_bail(
    crystal: AsymmetricCrystal,
    pattern: PowderPattern,
    instrument: InstrumentParams | str | Path,
    *,
    two_theta_range: tuple[float, float] | None = None,
    background_terms: int = 6,
    max_iter: int = 25,
    refine_shift: bool = True,
    refine_profile: bool = True,
    prescale_cell: bool = True,
    max_prescale_dilation: float = 0.03,
) -> LeBailResult:
    """Perform model-free Le Bail intensity extraction with symmetry-constrained cell/profile fit."""
    if background_terms < 0:
        raise ValueError("background_terms must be nonnegative")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if max_prescale_dilation < 0.0:
        raise ValueError("max_prescale_dilation must be nonnegative")

    inst = (
        instrument
        if isinstance(instrument, InstrumentParams)
        else read_instrument_params(instrument)
    )
    if two_theta_range is not None:
        lo, hi = map(float, two_theta_range)
        if not 0.0 < lo < hi < 180.0:
            raise ValueError("two_theta_range must satisfy 0 < lo < hi < 180 degrees")
        mask = (pattern.two_theta >= lo) & (pattern.two_theta <= hi)
        if int(np.count_nonzero(mask)) < 10:
            raise ValueError("Selected two_theta_range contains fewer than 10 points")
        x = pattern.two_theta[mask]
        y_obs = pattern.intensity[mask]
        sigma = (
            pattern.sigma[mask]
            if pattern.sigma is not None
            else np.sqrt(np.maximum(y_obs, 1.0))
        )
    else:
        x = pattern.two_theta
        y_obs = pattern.intensity
        sigma = (
            pattern.sigma
            if pattern.sigma is not None
            else np.sqrt(np.maximum(y_obs, 1.0))
        )

    cur_crys = crystal
    cur_inst = inst
    if prescale_cell and max_prescale_dilation > 0.0:
        cur_crys = _prescale_cell_isotropic(
            cur_crys, x, y_obs, cur_inst, max_dilation=max_prescale_dilation
        )

    bg_basis = _chebyshev_basis(x, background_terms)
    bg = np.full_like(y_obs, max(0.0, float(np.percentile(y_obs, 10))))
    components = _wavelength_components(cur_inst)
    warnings: list[str] = []

    free_names = cur_crys.free_cell_names()
    n_cell = len(free_names)
    init_cell = cur_crys.free_cell_values()
    cell_lb = np.empty(n_cell, dtype=float)
    cell_ub = np.empty(n_cell, dtype=float)
    is_rhomb = cur_crys.crystal_system.lower() == "trigonal" and cur_crys._spacegroup.ext == "R"
    for i, name in enumerate(free_names):
        if name in _LENGTH_NAMES:
            cell_lb[i] = max(0.5 * init_cell[i], 0.5)
            cell_ub[i] = 1.5 * init_cell[i]
        else:
            cell_lb[i] = 10.0 if is_rhomb else 30.0
            cell_ub[i] = 119.0 if is_rhomb else 150.0

    def _fit_params(
        hkls: np.ndarray,
        group_ids: np.ndarray,
        group_mults: np.ndarray,
        intensities: np.ndarray,
        *,
        include_profile: bool,
        max_nfev: int,
    ) -> tuple[AsymmetricCrystal, InstrumentParams, bool]:
        p0_list = list(cur_crys.free_cell_values())
        lb_list = list(cell_lb)
        ub_list = list(cell_ub)
        if refine_shift:
            p0_list.append(cur_inst.zero_deg)
            lb_list.append(inst.zero_deg - 2.0)
            ub_list.append(inst.zero_deg + 2.0)
        if include_profile:
            p0_list.extend(
                [
                    np.clip(cur_inst.u_deg2, 0.0, 5.0),
                    np.clip(cur_inst.v_deg2, -2.0, 2.0),
                    np.clip(cur_inst.w_deg2, 1e-6, 5.0),
                    np.clip(cur_inst.x_deg, 0.0, 2.0),
                    np.clip(cur_inst.y_deg, 0.0, 2.0),
                ]
            )
            lb_list.extend([0.0, -2.0, 1e-6, 0.0, 0.0])
            ub_list.extend([5.0, 2.0, 5.0, 2.0, 2.0])
        p0 = np.asarray(p0_list, dtype=float)
        lb = np.asarray(lb_list, dtype=float)
        ub = np.asarray(ub_list, dtype=float)
        inv_sig = 1.0 / sigma

        def _unpack(p: np.ndarray) -> tuple[AsymmetricCrystal, InstrumentParams]:
            cell_vals = p[:n_cell]
            idx = n_cell
            zero_val = float(p[idx]) if refine_shift else cur_inst.zero_deg
            if refine_shift:
                idx += 1
            if include_profile:
                u_val, v_val, w_val, x_val, y_val = (float(v) for v in p[idx : idx + 5])
            else:
                u_val = cur_inst.u_deg2
                v_val = cur_inst.v_deg2
                w_val = cur_inst.w_deg2
                x_val = cur_inst.x_deg
                y_val = cur_inst.y_deg
            trial_crys = cur_crys.with_cell_params(cell_vals)
            trial_inst = InstrumentParams(
                wavelength=cur_inst.wavelength,
                secondary_wavelength=cur_inst.secondary_wavelength,
                secondary_ratio=cur_inst.secondary_ratio,
                polarization=cur_inst.polarization,
                azimuth_deg=cur_inst.azimuth_deg,
                zero_deg=zero_val,
                u_deg2=u_val,
                v_deg2=v_val,
                w_deg2=w_val,
                x_deg=x_val,
                y_deg=y_val,
                asym=cur_inst.asym,
            )
            return trial_crys, trial_inst

        def _residuals(p: np.ndarray) -> np.ndarray:
            try:
                trial_crys, trial_inst = _unpack(p)
            except ValueError:
                return np.full_like(y_obs, 1e6)
            lat = trial_crys.expand_to_powder_structure().lattice
            y_bragg = _eval_lebail_bragg(
                x, hkls, group_ids, group_mults, intensities, lat, trial_inst, components
            )
            trial_bg, _ = _solve_linear_background(bg_basis, y_obs, y_bragg, sigma)
            return (y_bragg + trial_bg - y_obs) * inv_sig

        opt = least_squares(
            _residuals,
            p0,
            bounds=(lb, ub),
            method="trf",
            x_scale="jac",
            max_nfev=max_nfev,
            ftol=1e-7,
            xtol=1e-7,
        )
        new_crys, new_inst = _unpack(opt.x)
        return new_crys, new_inst, bool(opt.success)

    n_em_inner = max(6, min(18, max_iter))
    n_outer = max(1, min(5, max(2, max_iter // 5)))
    prev_rwp = float("inf")
    intensities: np.ndarray | None = None
    prev_hkls: np.ndarray | None = None
    prev_group_ids: np.ndarray | None = None
    hkls = np.empty((0, 3), dtype=int)
    group_ids = np.empty(0, dtype=int)
    group_mults = np.empty(0, dtype=float)
    y_bragg = np.zeros_like(y_obs)
    converged_all = True

    for outer in range(n_outer):
        hkls, group_ids, group_mults = _lebail_reflection_groups(cur_crys, x, cur_inst)
        if len(hkls) == 0:
            raise ValueError("No allowed reflections fall inside the scan window")
        if (
            prev_hkls is None
            or prev_group_ids is None
            or not np.array_equal(hkls, prev_hkls)
            or not np.array_equal(group_ids, prev_group_ids)
        ):
            intensities = None
        prev_hkls = hkls
        prev_group_ids = group_ids
        lat = cur_crys.expand_to_powder_structure().lattice
        # Re-initialize intensities cleanly whenever reflection grouping changes.
        intensities, bg, y_bragg = _em_update_intensities(
            x,
            y_obs,
            sigma,
            bg_basis,
            hkls,
            group_ids,
            group_mults,
            lat,
            cur_inst,
            intensities,
            bg,
            n_em_inner if outer > 0 else max(8, n_em_inner),
            update_bg_after=3,
        )
        include_prof = refine_profile and outer > 0
        old_cell = cur_crys.free_cell_values()
        cur_crys, cur_inst, ok = _fit_params(
            hkls,
            group_ids,
            group_mults,
            intensities,
            include_profile=include_prof,
            max_nfev=120,
        )
        if not ok:
            converged_all = False

        # Re-extract intensities at the updated cell/profile.
        lat = cur_crys.expand_to_powder_structure().lattice
        intensities, bg, y_bragg = _em_update_intensities(
            x,
            y_obs,
            sigma,
            bg_basis,
            hkls,
            group_ids,
            group_mults,
            lat,
            cur_inst,
            intensities,
            bg,
            n_em_inner,
            update_bg_after=2,
        )
        rwp, _, _ = _fit_metrics(y_obs, y_bragg + bg, sigma, n_cell + background_terms)
        rel_cell_shift = float(np.max(np.abs(cur_crys.free_cell_values() - old_cell) / np.maximum(np.abs(old_cell), 1e-12)))
        if outer >= 1 and abs(prev_rwp - rwp) < 1e-3 and rel_cell_shift < 1e-5:
            break
        prev_rwp = rwp

    if not converged_all:
        warnings.append("lebail_optimizer_did_not_fully_converge")
    _, _, clipped = _tch_fwhm_eta(x, cur_inst)
    if bool(np.any(clipped)):
        warnings.append("gaussian_fwhm_clipped_at_floor")

    y_calc = y_bragg + bg
    resid = y_obs - y_calc
    n_params = n_cell + int(refine_shift) + (5 if refine_profile else 0) + background_terms
    rwp, rp, gof = _fit_metrics(y_obs, y_calc, sigma, n_params)
    if rwp > 10.0:
        warnings.append("high_rwp")

    return LeBailResult(
        crystal=cur_crys,
        instrument=cur_inst,
        rwp_percent=rwp,
        rp_percent=rp,
        gof=gof,
        calculated=y_calc,
        background=bg,
        residual=resid,
        reflection_intensities=intensities if intensities is not None else np.empty(0, dtype=float),
        warnings=tuple(warnings),
        data_category="unverified_prediction",
    )
