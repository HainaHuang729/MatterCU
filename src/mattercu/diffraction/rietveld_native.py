"""Clean-room native X-ray instrument I/O, TCH/March-Dollase forward kernel, and Le Bail."""

from __future__ import annotations

import json
import math
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, lsq_linear

from mattercu.constants import validate_data_category

from ._guards import (
    _cell_orth_matrix,
    _check_structure,
    _diagnostics,
    _strong_correlations,
    _write_summary,
)
from .crystal_model import AsymmetricCrystal, _expand_orbit
from .forward import _friedel_pairs, _it92_coefficients, _structure_factors_squared
from .profile import PowderPattern
from .structure import _require_gemmi
from .uncertainty import CellEstimate

_GSAS_VAR_TO_FWHM2 = 8.0 * math.log(2.0) * 1e-4
_FWHM_PER_SIGMA = math.sqrt(8.0 * math.log(2.0))
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_H_MIN_DEG = 1e-4
_TAIL_H_MULT = 12.0
_PAIR_CHUNK_SIZE = 500_000
_D_MERGE_TOL_A = 1e-6

_FCJ_BUCKETS = (7, 15, 31, 63, 129, 257, 513, 1025, 2049, 4097)
_MIN_HG2_DEFAULT = 1e-6


@lru_cache(maxsize=32)
def _leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached Gauss-Legendre nodes and weights mapped to u in (0, 1)."""
    gx, gw = np.polynomial.legendre.leggauss(n)
    u = 0.5 * (gx + 1.0)
    w = 0.5 * gw
    u.setflags(write=False)
    w.setflags(write=False)
    return u, w


_BANK_RE = re.compile(r"^\s*BANK\s+(\S+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(.*)$", re.IGNORECASE)
_INS_GLOBAL_RE = re.compile(r"^\s*INS\s+(HTYPE|BANK)\b\s*(.*)$", re.IGNORECASE)
_INS_BANK_PREFIX_RE = re.compile(r"^INS\s+(\d+)$", re.IGNORECASE)
_INS_RE = re.compile(
    r"^\s*INS\s+(\d+)\s*(IRAD|ICONS|DETAZM|PRCF11|PRCF12|PRCF1|PRCF\s+1|PRCF\s+2|PRCF)\b\s*(.*)$",
    re.IGNORECASE,
)
_ICONS_SLICES = (
    (12, 22),  # Lam1 (F10)
    (22, 32),  # Lam2 (F10)
    (32, 42),  # Zero (F10, centidegrees)
    (42, 52),  # reserved (I10)
    (52, 62),  # POLA (F10)
    (62, 67),  # IPOLA (I5)
    (67, 77),  # Ratio (F10)
)
_PRCF_KEY_MAP = {
    "PRCF1 ": ("numbered", "hdr"),
    "PRCF11": ("numbered", "c1"),
    "PRCF12": ("numbered", "c2"),
    "PRCF  ": ("alternate", "hdr"),
    "PRCF 1": ("alternate", "c1"),
    "PRCF 2": ("alternate", "c2"),
}
_LENGTH_NAMES = frozenset({"a", "b", "c"})


@dataclass(frozen=True)
class InstrumentParams:
    """Internal X-ray powder instrument and Thompson-Cox-Hastings profile parameters.

    Gaussian Caglioti parameters (u_deg2, v_deg2, w_deg2, p_deg2) are FWHM^2 in deg^2
    with H_G^2 = U*tan^2(theta) + V*tan(theta) + W + P/cos^2(theta), Lorentzian
    parameters (x_deg, y_deg) are FWHM in deg, zero_deg and azimuth_deg are in degrees,
    and polarization is p in [0, 1] for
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
    p_deg2: float = 0.0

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
            "p_deg2",
        ):
            val = float(getattr(self, field))
            if not math.isfinite(val):
                raise ValueError(f"{field} must be finite")
            object.__setattr__(self, field, val)
        if self.asym < 0.0:
            raise ValueError("asym must be nonnegative")
        if self.p_deg2 < 0.0:
            raise ValueError("p_deg2 must be nonnegative")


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
    reflection_hkls: tuple[tuple[tuple[int, int, int], ...], ...] = ()
    reflection_two_theta: np.ndarray | None = None
    intensity_convention: str = "unnormalized_lp_removed_group_intensity_primary_plus_secondary"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        if not isinstance(self.intensity_convention, str) or not self.intensity_convention.strip():
            raise ValueError("intensity_convention must be a non-empty string")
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
        if self.reflection_two_theta is not None:
            tth = np.array(self.reflection_two_theta, dtype=float, copy=True)
            if tth.ndim != 1 or not np.all(np.isfinite(tth)):
                raise ValueError("reflection_two_theta must be a finite 1D array")
            if len(tth) != len(self.reflection_intensities):
                raise ValueError(
                    "reflection_two_theta length must match reflection_intensities"
                )
            tth.setflags(write=False)
            object.__setattr__(self, "reflection_two_theta", tth)
        if self.reflection_hkls and len(self.reflection_hkls) != len(self.reflection_intensities):
            raise ValueError("reflection_hkls length must match reflection_intensities")


def _fortran_float(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


def _contiguous_token_at(raw: str, idx: int) -> str:
    lo = idx
    while lo > 0 and not raw[lo - 1].isspace():
        lo -= 1
    hi = idx
    while hi < len(raw) and not raw[hi].isspace():
        hi += 1
    return raw[lo:hi]


def _is_single_fortran_float(token: str) -> bool:
    try:
        return math.isfinite(_fortran_float(token))
    except ValueError:
        return False


def _parse_gsas_icons_fields(line: str, tag_end: int, rest: str) -> list[float | None]:
    """Parse GSAS-I ICONS using exact Fortran columns (3F10, I10, F10, I5, F10)."""
    if tag_end == 12:
        raw = line.rstrip("\r\n")
        if len(raw) >= 22 and not raw[77:].strip():
            fixed_ok = True
            for b in (22, 32, 42, 52, 62, 67):
                if b >= len(raw) or raw[b - 1].isspace() or raw[b].isspace():
                    continue
                span = _contiguous_token_at(raw, b)
                # Adjacent Fortran numbers like "1.544300-10.000000" or
                # "1.5443001.25000000" cannot be one valid float token, so they
                # unambiguously belong to separate fixed-width columns.
                if not _is_single_fortran_float(span):
                    continue
                if b == 67:
                    ipola_chunk = raw[62:67].strip()
                    ratio_chunk = raw[67:77].strip()
                    if (
                        ipola_chunk in {"0", "1"}
                        and len(ratio_chunk) == 10
                        and any(ch in ratio_chunk for ch in (".", "e", "E", "d", "D"))
                    ):
                        continue
                elif b == 52:
                    res_chunk = raw[42:52].strip()
                    pola_chunk = raw[52:62].strip()
                    if (
                        re.fullmatch(r"[+-]?\d+", res_chunk) is not None
                        and len(pola_chunk) == 10
                        and any(ch in pola_chunk for ch in (".", "e", "E", "d", "D"))
                    ):
                        continue
                fixed_ok = False
                break
            slots: list[float | None] = []
            if fixed_ok:
                for idx, (lo, hi) in enumerate(_ICONS_SLICES):
                    chunk = raw[lo:hi]
                    stripped = chunk.strip()
                    if not stripped:
                        slots.append(None)
                        continue
                    if len(stripped.split()) != 1:
                        fixed_ok = False
                        break
                    if idx == 5 and re.fullmatch(r"[+-]?\d+", stripped) is None:
                        fixed_ok = False
                        break
                    try:
                        val = _fortran_float(stripped)
                    except ValueError:
                        fixed_ok = False
                        break
                    if not math.isfinite(val):
                        fixed_ok = False
                        break
                    slots.append(val)
            if fixed_ok and slots[0] is not None and slots[0] > 0.0:
                return slots

    vals: list[float | None] = []
    for tok in rest.split():
        try:
            val = _fortran_float(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid GSAS-I ICONS token {tok!r}") from exc
        if not math.isfinite(val):
            raise ValueError(f"Nonfinite GSAS-I ICONS token {tok!r}")
        vals.append(val)
    return vals


def _parse_gsas_prm(text: str) -> InstrumentParams:
    icons: list[float | None] | None = None
    prcf_family: str | None = None
    prcf_hdr: list[float] | None = None
    prcf_c1: list[float] | None = None
    prcf_c2: list[float] | None = None
    saw_prcf_hdr = False
    azimuth_deg = 0.0
    chosen_bank: int | None = None
    htype: str | None = None
    has_irad0 = False

    def _parse_floats(s: str) -> list[float]:
        out: list[float] = []
        for tok in s.split():
            try:
                out.append(_fortran_float(tok))
            except ValueError:
                break
        return out

    def _record_prcf(fam: str, role: str, vals: list[float]) -> None:
        nonlocal prcf_family, prcf_hdr, prcf_c1, prcf_c2, saw_prcf_hdr
        if prcf_family is None:
            prcf_family = fam
        elif prcf_family != fam:
            raise ValueError(
                "Ambiguous GSAS-I PRCF profile records: cannot mix numbered "
                "PRCF1/PRCF11/PRCF12 with alternate PRCF/PRCF 1/PRCF 2"
            )
        if role == "hdr":
            if saw_prcf_hdr:
                raise ValueError("Duplicate GSAS-I PRCF record: profile header")
            saw_prcf_hdr = True
            prcf_hdr = vals
        elif role == "c1":
            if prcf_c1 is not None:
                raise ValueError("Duplicate GSAS-I PRCF record: coefficient record 1")
            prcf_c1 = vals
        else:
            if prcf_c2 is not None:
                raise ValueError("Duplicate GSAS-I PRCF record: coefficient record 2")
            prcf_c2 = vals

    for line in text.splitlines():
        gmatch = _INS_GLOBAL_RE.match(line)
        if gmatch:
            gtag = gmatch.group(1).upper()
            if gtag == "HTYPE":
                htype_toks = gmatch.group(2).split()
                htype = htype_toks[0].upper() if htype_toks else ""
                if not htype.startswith("PXC"):
                    raise ValueError(
                        "Only constant-wavelength powder X-ray (PXC) instruments are supported, "
                        f"got HTYPE={htype!r}"
                    )
            continue

        # Exact 12-char GSAS-I PRCF record keys distinguish numbered (PRCF1 /PRCF11/PRCF12)
        # from alternate (PRCF  /PRCF 1/PRCF 2) layouts unambiguously.
        if len(line) >= 12:
            prefix_match = _INS_BANK_PREFIX_RE.match(line[:6])
            key6 = line[6:12].upper()
            if prefix_match and key6 in _PRCF_KEY_MAP:
                bank_num = int(prefix_match.group(1))
                if chosen_bank is None:
                    chosen_bank = bank_num
                elif bank_num != chosen_bank:
                    continue
                fam, role = _PRCF_KEY_MAP[key6]
                _record_prcf(fam, role, _parse_floats(line[12:]))
                continue

        match = _INS_RE.match(line)
        if not match:
            continue
        bank_num = int(match.group(1))
        if chosen_bank is None:
            chosen_bank = bank_num
        elif bank_num != chosen_bank:
            continue
        raw_tag = match.group(2).upper()
        tag = re.sub(r"\s+", "", raw_tag)
        rest = match.group(3)
        if tag == "ICONS":
            parsed_icons = _parse_gsas_icons_fields(line, match.end(2), rest)
            if any(v is not None for v in parsed_icons):
                icons = parsed_icons
            continue

        vals = _parse_floats(rest)
        if tag == "IRAD" and vals:
            irad = int(round(vals[0]))
            if abs(vals[0] - irad) > 1e-6 or irad < 0:
                raise ValueError(f"Invalid GSAS-I IRAD flag: {vals[0]}")
            if irad == 0:
                has_irad0 = True
        elif tag == "DETAZM" and vals:
            if not math.isfinite(vals[0]):
                raise ValueError(f"GSAS-I DETAZM must be finite, got {vals[0]}")
            azimuth_deg = vals[0]
        elif tag.startswith("PRCF"):
            if tag == "PRCF11":
                fam, role = "numbered", "c1"
            elif tag == "PRCF12":
                fam, role = "numbered", "c2"
            elif tag == "PRCF1" and raw_tag == "PRCF1":
                fam, role = "numbered", "hdr"
            elif re.fullmatch(r"PRCF\s+1", raw_tag):
                fam, role = "alternate", "c1"
            elif re.fullmatch(r"PRCF\s+2", raw_tag):
                fam, role = "alternate", "c2"
            elif tag == "PRCF":
                fam, role = "alternate", "hdr"
            else:
                raise ValueError(f"Ambiguous GSAS-I PRCF record tag: {raw_tag!r}")
            _record_prcf(fam, role, vals)

    if has_irad0 and (htype is None or not htype.startswith("PXC")):
        raise ValueError(
            "Only constant-wavelength powder X-ray (PXC) instruments are supported; "
            "IRAD=0 indicates neutron or unspecified radiation"
        )

    if icons is None or icons[0] is None:
        raise ValueError("Missing GSAS-I INS ICONS wavelength record")

    def _slot(idx: int, default: float) -> float:
        if idx < len(icons) and icons[idx] is not None:
            return float(icons[idx])  # type: ignore[arg-type]
        return default

    lam1 = float(icons[0])
    lam2 = _slot(1, 0.0)
    zero_deg = _slot(2, 0.0) * 0.01
    ipola_raw = _slot(5, 0.0)
    ipola = int(round(ipola_raw))
    if abs(ipola_raw - ipola) > 1e-6:
        raise ValueError(f"Unsupported GSAS-I IPOLA flag: {ipola_raw}")
    if ipola == 0:
        raw_pola = _slot(4, 0.5)
        if not math.isfinite(raw_pola) or not 0.0 <= raw_pola <= 1.0:
            raise ValueError(
                f"GSAS-I linear polarization POLA must lie in [0, 1], got {raw_pola}"
            )
        polariz = raw_pola
    elif ipola == 1:
        raw_pola = _slot(4, 1.0)
        if not math.isfinite(raw_pola) or raw_pola < 0.0:
            raise ValueError(f"GSAS-I monochromator POLA must be nonnegative, got {raw_pola}")
        polariz = 1.0 / (1.0 + raw_pola)
    else:
        raise ValueError(f"Unsupported GSAS-I IPOLA flag: {ipola}")
    ratio = _slot(6, 0.5 if lam2 > 0.0 else 0.0)
    if lam2 <= 0.0 or abs(lam2 - lam1) <= 1e-12 or ratio <= 0.0:
        sec_wav: float | None = None
        sec_ratio = 0.0
    else:
        sec_wav = lam2
        sec_ratio = ratio

    has_any_prcf = saw_prcf_hdr or prcf_c1 is not None or prcf_c2 is not None
    if has_any_prcf and not saw_prcf_hdr:
        raise ValueError("Missing GSAS-I PRCF profile header before coefficient records")
    if saw_prcf_hdr:
        if not prcf_hdr:
            raise ValueError("Incomplete GSAS-I PRCF profile header")
        ptype = int(round(prcf_hdr[0]))
    else:
        ptype = 2

    if ptype not in {2, 3}:
        raise ValueError(f"Unsupported GSAS-I CW profile function type: {ptype}")

    if has_any_prcf:
        if prcf_c1 is None or prcf_c2 is None:
            raise ValueError(
                "Incomplete GSAS-I PRCF profile records: both coefficient records are required"
            )
        if ptype == 3:
            if len(prcf_c1) < 3 or len(prcf_c2) < 4:
                raise ValueError(
                    "Incomplete GSAS-I PRCF type-3 profile coefficients "
                    "(need >= 3 Gaussian and >= 4 Lorentzian/asymmetry values)"
                )
        elif len(prcf_c1) < 4 or len(prcf_c2) < 1:
            raise ValueError(
                "Incomplete GSAS-I PRCF type-2 profile coefficients "
                "(need >= 4 values on first record and >= 1 value on second)"
            )

    if not has_any_prcf:
        u_deg2, v_deg2, w_deg2, p_deg2 = 0.005, -0.002, 0.005, 0.0
        x_deg, y_deg, asym = 0.0, 0.0, 0.0
    elif ptype == 3:
        assert prcf_c1 is not None and prcf_c2 is not None
        u_deg2 = _GSAS_VAR_TO_FWHM2 * prcf_c1[0]
        v_deg2 = _GSAS_VAR_TO_FWHM2 * prcf_c1[1]
        w_deg2 = _GSAS_VAR_TO_FWHM2 * prcf_c1[2]
        p_deg2 = (_GSAS_VAR_TO_FWHM2 * prcf_c1[3]) if len(prcf_c1) > 3 else 0.0
        x_deg = 0.01 * prcf_c2[0]
        y_deg = 0.01 * prcf_c2[1]
        s_l = prcf_c2[2]
        h_l = prcf_c2[3]
        if not math.isfinite(s_l) or not math.isfinite(h_l) or s_l < 0.0 or h_l < 0.0:
            raise ValueError("FCJ asymmetry coefficients S/L and H/L must be finite and nonnegative")
        asym = s_l + h_l
    else:
        assert prcf_c1 is not None and prcf_c2 is not None
        u_deg2 = _GSAS_VAR_TO_FWHM2 * prcf_c1[0]
        v_deg2 = _GSAS_VAR_TO_FWHM2 * prcf_c1[1]
        w_deg2 = _GSAS_VAR_TO_FWHM2 * prcf_c1[2]
        p_deg2 = 0.0
        x_deg = 0.01 * prcf_c1[3]
        y_deg = 0.01 * prcf_c2[0]
        asym = 0.0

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
        p_deg2=p_deg2,
    )


def _parse_gsas_instprm(text: str) -> InstrumentParams:
    kv: dict[str, str] = {}
    seen_data = False
    first_bank: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            low = line.lower()
            if seen_data and (
                "gsas-ii instrument parameter" in low or re.match(r"^#\s*bank\b", low)
            ):
                break
            continue
        stop = False
        for seg in line.split(";"):
            part = seg.strip()
            if not part or ":" not in part:
                continue
            key, value = part.split(":", 1)
            k = key.strip().lower()
            v = value.strip()
            if k == "bank":
                if seen_data and first_bank is not None and v != first_bank:
                    stop = True
                    break
                if first_bank is None:
                    first_bank = v
                continue
            if seen_data and k in kv and k in {"type", "lam", "lam1"}:
                stop = True
                break
            kv[k] = v
            seen_data = True
        if stop:
            break

    inst_type_raw = kv.get("type", "")
    inst_type = inst_type_raw.split()[0].upper() if inst_type_raw.split() else ""
    if not inst_type.startswith("PXC"):
        raise ValueError(
            "Only constant-wavelength powder X-ray (PXC) instruments are supported, "
            f"got Type={inst_type!r}"
        )

    def _get_float(key: str, default: float) -> float:
        raw = kv.get(key)
        if raw is None or raw == "":
            return default
        return _fortran_float(raw.split()[0])

    has_lam = "lam" in kv
    has_lam1 = "lam1" in kv
    if not has_lam and not has_lam1:
        raise ValueError("Missing wavelength (Lam or Lam1) in GSAS-II .instprm file")

    if "z" in kv:
        z_val = _get_float("z", 0.0)
        if not math.isfinite(z_val) or abs(z_val) > 0.0:
            raise ValueError(f"Unsupported nonzero GSAS-II profile term Z={z_val}")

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
    p_deg2 = _GSAS_VAR_TO_FWHM2 * _get_float("p", 0.0) if "p" in kv else 0.0
    x_deg = 0.01 * _get_float("x", 0.0) if "x" in kv else 0.0
    y_deg = 0.01 * _get_float("y", 0.0) if "y" in kv else 0.0
    asym = _get_float("sh/l", 0.0) if "sh/l" in kv else 0.0
    if not math.isfinite(asym) or asym < 0.0:
        raise ValueError("SH/L asymmetry coefficient must be finite and nonnegative")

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
        p_deg2=p_deg2,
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


def _extract_fixed8_fields(line: str) -> list[float] | None:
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
        except ValueError:
            return None
    return out


def _extract_std_i2_f6(line: str) -> list[tuple[float, float]] | None:
    """Parse GSAS-I STD fixed-width 8-char (I2, F6.0) detector-counter fields."""
    stripped = line.rstrip("\r\n")
    if not stripped.strip():
        return []
    out: list[tuple[float, float]] = []
    for pos in range(0, min(len(stripped), 80), 8):
        chunk = stripped[pos : pos + 8]
        if not chunk.strip():
            continue
        nc_str = chunk[:2]
        val_str = chunk[2:8]
        if not nc_str.strip():
            n_ctr = 1
        elif re.fullmatch(r"\s*\d+", nc_str):
            n_ctr = int(nc_str.strip()) or 1
        else:
            return None
        val_clean = val_str.strip()
        if not val_clean or len(val_clean.split()) != 1:
            return None
        try:
            val = _fortran_float(val_clean)
        except ValueError:
            return None
        if not math.isfinite(val):
            return None
        out.append((val, float(n_ctr)))
    return out


def _parse_gsas_std_values(lines: list[str], nchan: int) -> tuple[np.ndarray, np.ndarray]:
    data_lines: list[str] = []
    for raw in lines:
        if _BANK_RE.match(raw):
            break
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        data_lines.append(raw)

    # 1. Fixed-width GSAS-I STD (I2, F6.0): N_ctr detectors contributing to channel.
    fixed_vals: list[float] = []
    fixed_ctrs: list[float] = []
    fixed_ok = True
    for raw in data_lines:
        parsed = _extract_std_i2_f6(raw)
        if parsed is None:
            fixed_ok = False
            break
        for val, n_ctr in parsed:
            fixed_vals.append(val)
            fixed_ctrs.append(n_ctr)
    if fixed_ok and len(fixed_vals) >= nchan:
        intensity = np.asarray(fixed_vals[:nchan], dtype=float)
        counters = np.asarray(fixed_ctrs[:nchan], dtype=float)
        return intensity, np.sqrt(np.where(intensity > 0.0, intensity, 1.0) / counters)

    # 2. Free-format whitespace-delimited fallback (N_ctr = 1 per channel).
    ws_vals: list[float] = []
    for raw in data_lines:
        if len(ws_vals) >= nchan:
            break
        ws_vals.extend(_fortran_float(tok) for tok in raw.split())
    if len(ws_vals) < nchan:
        raise ValueError(f"Expected {nchan} STD intensity values, found {len(ws_vals)}")
    intensity = np.asarray(ws_vals[:nchan], dtype=float)
    sigma = np.sqrt(np.where(intensity > 0.0, intensity, 1.0))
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
        parsed = _extract_fixed8_fields(raw)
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
    if not math.isfinite(denom_w) or denom_w <= 0.0:
        raise ValueError("Undefined Rwp: zero or nonfinite observed intensity norm")
    rwp = 100.0 * math.sqrt(chi2 / denom_w)
    denom_p = float(np.sum(np.abs(y_obs)))
    if not math.isfinite(denom_p) or denom_p <= 0.0:
        raise ValueError("Undefined Rp: zero or nonfinite observed intensity norm")
    rp = 100.0 * float(np.sum(np.abs(resid))) / denom_p
    dof = max(len(y_obs) - n_params, 1)
    gof = math.sqrt(chi2 / dof)
    return rwp, rp, gof


def _validate_profile_positivity(
    u_deg2: float,
    v_deg2: float,
    w_deg2: float,
    x_deg: float,
    y_deg: float,
    two_theta_lo: float,
    two_theta_hi: float,
    *,
    p_deg2: float = 0.0,
    min_hg2: float = _MIN_HG2_DEFAULT,
) -> None:
    """Validate H_G^2 >= min_hg2 and H_L >= 0 analytically across [two_theta_lo, two_theta_hi]."""
    for name, val in (
        ("u_deg2", u_deg2),
        ("v_deg2", v_deg2),
        ("w_deg2", w_deg2),
        ("x_deg", x_deg),
        ("y_deg", y_deg),
        ("p_deg2", p_deg2),
        ("two_theta_lo", two_theta_lo),
        ("two_theta_hi", two_theta_hi),
        ("min_hg2", min_hg2),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if not 0.0 < two_theta_lo <= two_theta_hi < 180.0:
        raise ValueError("two_theta bounds must satisfy 0 < lo <= hi < 180 degrees")
    if p_deg2 < 0.0:
        raise ValueError("p_deg2 must be nonnegative")
    if min_hg2 <= 0.0:
        raise ValueError("min_hg2 must be positive")

    th0 = math.radians(0.5 * two_theta_lo)
    th1 = math.radians(0.5 * two_theta_hi)
    t0 = math.tan(th0)
    t1 = math.tan(th1)
    a_coef = u_deg2 + p_deg2
    b_coef = v_deg2
    c_coef = w_deg2 + p_deg2
    hg2_vals = [
        a_coef * t0 * t0 + b_coef * t0 + c_coef,
        a_coef * t1 * t1 + b_coef * t1 + c_coef,
    ]
    if a_coef > 0.0:
        t_star = -b_coef / (2.0 * a_coef)
        if t0 < t_star < t1:
            hg2_vals.append(a_coef * t_star * t_star + b_coef * t_star + c_coef)
    hg2_scale = max(min_hg2, abs(a_coef) * t1 * t1 + abs(b_coef) * t1 + abs(c_coef))
    tol = 1e-12 * hg2_scale
    if any(not math.isfinite(val) or val < min_hg2 - tol for val in hg2_vals):
        raise ValueError(
            "Unphysical negative or degenerate Gaussian width squared on fitted 2theta range"
        )

    hl0 = x_deg / math.cos(th0) + y_deg * t0
    hl1 = x_deg / math.cos(th1) + y_deg * t1
    if not math.isfinite(hl0) or not math.isfinite(hl1) or hl0 < 0.0 or hl1 < 0.0:
        raise ValueError(
            "Unphysical negative Lorentzian width on fitted 2theta range"
        )


def _uvw_to_bernstein(
    u_deg2: float,
    v_deg2: float,
    w_deg2: float,
    t0: float,
    t1: float,
    *,
    p_deg2: float = 0.0,
    min_hg2: float = _MIN_HG2_DEFAULT,
) -> tuple[float, float, float]:
    """Map Caglioti (U, V, W) to exact-excess Bernstein coordinates (b0, delta1, b2)."""
    if not t0 < t1:
        raise ValueError("Bernstein interval requires t0 < t1")
    a_coef = u_deg2 + p_deg2
    b_coef = v_deg2
    c_coef = w_deg2 + p_deg2
    b0 = a_coef * t0 * t0 + b_coef * t0 + c_coef
    b2 = a_coef * t1 * t1 + b_coef * t1 + c_coef
    b1 = a_coef * t0 * t1 + 0.5 * b_coef * (t0 + t1) + c_coef
    b1_min = min_hg2 - math.sqrt(max(b0 - min_hg2, 0.0) * max(b2 - min_hg2, 0.0))
    delta1 = max(b1 - b1_min, 0.0)
    return float(b0), float(delta1), float(b2)


def _bernstein_to_uvw(
    b0: float,
    delta1: float,
    b2: float,
    t0: float,
    t1: float,
    *,
    p_deg2: float = 0.0,
    min_hg2: float = _MIN_HG2_DEFAULT,
) -> tuple[float, float, float]:
    """Map exact-excess Bernstein coordinates (b0, delta1, b2) back to Caglioti (U, V, W)."""
    if not t0 < t1:
        raise ValueError("Bernstein interval requires t0 < t1")
    d0 = b0 - min_hg2
    d2 = b2 - min_hg2
    if d0 < 0.0 or d2 < 0.0 or delta1 < 0.0:
        raise ValueError("Bernstein coordinates must satisfy b0, b2 >= min_hg2 and delta1 >= 0")
    b1_min = min_hg2 - math.sqrt(d0 * d2)
    b1 = b1_min + delta1
    span = t1 - t0
    a_coef = (b0 - 2.0 * b1 + b2) / (span * span)
    b_coef = 2.0 * (b1 - b0) / span - 2.0 * a_coef * t0
    c_coef = b0 - b_coef * t0 - a_coef * t0 * t0
    return float(a_coef - p_deg2), float(b_coef), float(c_coef - p_deg2)


def _validate_contributing_profile(
    x: np.ndarray,
    instrument: InstrumentParams,
    line_tth_arrays: Sequence[np.ndarray] = (),
    *,
    extra_shift_margin: float = 0.0,
    min_hg2: float = _MIN_HG2_DEFAULT,
) -> tuple[float, float]:
    """Validate H_G^2 >= min_hg2 and H_L >= 0 over shifted window AND every contributing reflection."""
    win_lo, win_hi = _search_angle_limits(x, instrument)
    win_lo = max(1e-3, win_lo - extra_shift_margin)
    win_hi = min(179.999, win_hi + extra_shift_margin)
    non_empty = [np.asarray(arr, dtype=float) for arr in line_tth_arrays if len(arr) > 0]
    if non_empty:
        all_tth = np.concatenate(non_empty)
        bragg_lo = max(1e-3, min(win_lo, float(np.min(all_tth))))
        bragg_hi = min(179.999, max(win_hi, float(np.max(all_tth))))
    else:
        all_tth = np.empty(0, dtype=float)
        bragg_lo, bragg_hi = win_lo, win_hi

    _validate_profile_positivity(
        instrument.u_deg2,
        instrument.v_deg2,
        instrument.w_deg2,
        instrument.x_deg,
        instrument.y_deg,
        bragg_lo,
        bragg_hi,
        p_deg2=instrument.p_deg2,
        min_hg2=min_hg2,
    )
    if len(all_tth) > 0:
        theta = np.deg2rad(all_tth * 0.5)
        tan_t = np.tan(theta)
        hg2_raw = (
            (instrument.u_deg2 + instrument.p_deg2) * tan_t * tan_t
            + instrument.v_deg2 * tan_t
            + (instrument.w_deg2 + instrument.p_deg2)
        )
        _, _, clipped = _tch_fwhm_eta(all_tth, instrument)
        if bool(np.any(clipped)) or bool(np.any(hg2_raw < min_hg2 * (1.0 - 1e-9))):
            raise ValueError(
                "Negative or clipped Gaussian width squared at contributing reflection"
            )
    return bragg_lo, bragg_hi


def _tch_fwhm_eta(
    tth_deg: np.ndarray, instrument: InstrumentParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    theta = np.deg2rad(tth_deg * 0.5)
    tan_t = np.tan(theta)
    cos_t = np.maximum(np.cos(theta), 1e-12)
    hg2 = (
        (instrument.u_deg2 + instrument.p_deg2) * tan_t * tan_t
        + instrument.v_deg2 * tan_t
        + (instrument.w_deg2 + instrument.p_deg2)
    )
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


def _fcj_geometry(
    tth_deg: np.ndarray, asym: float
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    psi_slit = math.atan(asym)
    tth_rad = np.deg2rad(tth_deg)
    cos_2t = np.cos(tth_rad)
    low = cos_2t > 1e-12
    high = cos_2t < -1e-12
    active = low | high
    cone_lim = np.where(low, tth_rad, np.where(high, math.pi - tth_rad, 0.0))
    psi_max = np.where(active, np.maximum(np.minimum(psi_slit, cone_lim), 0.0), 0.0)
    return psi_slit, cos_2t, active, psi_max


def _fcj_cone_delta_max(tth_deg: np.ndarray, asym: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (low_mask, high_mask, max_shift_deg) under exact FCJ geometry."""
    if asym <= 0.0 or len(tth_deg) == 0:
        zeros = np.zeros(len(tth_deg), dtype=bool)
        return zeros, zeros, np.zeros(len(tth_deg), dtype=float)
    _, cos_2t, active, psi_max = _fcj_geometry(tth_deg, asym)
    low = cos_2t > 1e-12
    high = cos_2t < -1e-12
    ratio = np.clip(np.where(active, cos_2t / np.cos(psi_max), 0.0), -1.0, 1.0)
    delta_max = np.where(active, np.abs(np.rad2deg(np.arccos(ratio)) - tth_deg), 0.0)
    return low, high, delta_max


def _select_fcj_quad_orders(
    tth_deg: np.ndarray, h_deg: np.ndarray, asym: float
) -> np.ndarray:
    """Choose bucketed Gauss-Legendre quadrature order per reflection from shift/FWHM."""
    if asym <= 0.0 or len(tth_deg) == 0:
        return np.ones(len(tth_deg), dtype=int)
    low, high, delta_max = _fcj_cone_delta_max(tth_deg, asym)
    active = low | high
    max_ratio = delta_max / np.maximum(h_deg, _H_MIN_DEG)
    need = np.maximum(7, np.ceil(5.5 * max_ratio).astype(int))
    max_bucket = _FCJ_BUCKETS[-1]
    out = np.where(active, max_bucket, 1)
    for bucket in reversed(_FCJ_BUCKETS):
        out = np.where(active & (need <= bucket), bucket, out)
    return out


def _eval_fcj_chunk(
    dx: np.ndarray,
    h: float | np.ndarray,
    eta: float | np.ndarray,
    shifts: np.ndarray,
    weights: np.ndarray,
    block: int = 64,
) -> np.ndarray:
    n_q = shifts.shape[-1]
    prof = np.zeros_like(dx)
    if shifts.ndim == 1:
        for start in range(0, n_q, block):
            end = min(start + block, n_q)
            prof += np.sum(
                weights[None, start:end]
                * _eval_pv_component(dx[:, None] - shifts[None, start:end], h, eta),
                axis=1,
            )
    else:
        for start in range(0, n_q, block):
            end = min(start + block, n_q)
            prof += np.sum(
                weights[:, start:end]
                * _eval_pv_component(
                    dx[:, None] - shifts[:, start:end], h[:, None], eta[:, None]
                ),
                axis=1,
            )
    return prof


def _eval_fcj_single_converged(
    dx: np.ndarray,
    h: float,
    eta: float,
    tth: float,
    asym: float,
    n_q_init: int,
    *,
    rtol: float = 1e-3,
) -> np.ndarray:
    """Evaluate a high-order FCJ line with bucket-doubling L2 convergence control."""
    tth_arr = np.array([tth], dtype=float)
    idx = _FCJ_BUCKETS.index(n_q_init)
    if idx == len(_FCJ_BUCKETS) - 1:
        s_prev, w_prev = _fcj_shifts_and_weights(tth_arr, asym, _FCJ_BUCKETS[idx - 1])
        p_prev = _eval_fcj_chunk(dx, h, eta, s_prev[0], w_prev[0])
        s_cur, w_cur = _fcj_shifts_and_weights(tth_arr, asym, _FCJ_BUCKETS[idx])
        p_cur = _eval_fcj_chunk(dx, h, eta, s_cur[0], w_cur[0])
        denom = float(np.linalg.norm(p_cur))
        rel = 0.0 if denom == 0.0 else float(np.linalg.norm(p_cur - p_prev)) / denom
        if rel < rtol:
            return p_cur
        raise ValueError(
            f"FCJ axial-divergence quadrature failed to converge for 2theta={tth:.3f} deg "
            f"(order={_FCJ_BUCKETS[idx]}, rel_diff={rel:.2e})"
        )

    s_lo, w_lo = _fcj_shifts_and_weights(tth_arr, asym, _FCJ_BUCKETS[idx])
    p_lo = _eval_fcj_chunk(dx, h, eta, s_lo[0], w_lo[0])
    rel = float("inf")
    for j in range(idx + 1, len(_FCJ_BUCKETS)):
        s_hi, w_hi = _fcj_shifts_and_weights(tth_arr, asym, _FCJ_BUCKETS[j])
        p_hi = _eval_fcj_chunk(dx, h, eta, s_hi[0], w_hi[0])
        denom = float(np.linalg.norm(p_hi))
        rel = 0.0 if denom == 0.0 else float(np.linalg.norm(p_hi - p_lo)) / denom
        if rel < rtol:
            return p_hi
        p_lo = p_hi
    raise ValueError(
        f"FCJ axial-divergence quadrature failed to converge for 2theta={tth:.3f} deg "
        f"(max_order={_FCJ_BUCKETS[-1]}, rel_diff={rel:.2e})"
    )


def _fcj_shifts_and_weights(
    tth_deg: np.ndarray, asym: float, n_quad: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return FCJ axial-divergence shift and normalized weight matrices (n_lines, n_quad).

    Shifts are <= 0 for 2theta < 90 deg, == 0 at 90 deg, and >= 0 for 2theta > 90 deg.
    """
    if asym <= 0.0 or n_quad <= 1 or len(tth_deg) == 0:
        return (
            np.zeros((len(tth_deg), 1), dtype=float),
            np.ones((len(tth_deg), 1), dtype=float),
        )
    psi_slit, cos_2t, active, psi_max = _fcj_geometry(tth_deg, asym)
    u, gw = _leggauss(n_quad)
    psi = psi_max[:, None] * u[None, :]
    ratio = np.clip(np.where(active[:, None], cos_2t[:, None] / np.cos(psi), 0.0), -1.0, 1.0)
    shifted = np.rad2deg(np.arccos(ratio)) - tth_deg[:, None]
    shifts = np.where(active[:, None], shifted, 0.0)
    raw_w = gw[None, :] * np.maximum(1.0 - psi / max(psi_slit, 1e-15), 0.0)
    w_sum = np.sum(raw_w, axis=1, keepdims=True)
    weights = np.where(w_sum > 0.0, raw_w / np.maximum(w_sum, 1e-30), 1.0 / n_quad)
    return shifts, weights


def _eval_pv_component(
    dx: np.ndarray,
    h: np.ndarray | float,
    eta: np.ndarray | float,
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
    quad_orders = _select_fcj_quad_orders(line_tth_deg, h_all, instrument.asym)
    low_all, high_all, dmax_all = _fcj_cone_delta_max(line_tth_deg, instrument.asym)
    centers_all = line_tth_deg + instrument.zero_deg
    rad_all = _TAIL_H_MULT * h_all
    left_all = rad_all + np.where(low_all, dmax_all, 0.0)
    right_all = rad_all + np.where(high_all, dmax_all, 0.0)
    n_x = len(x)

    for n_q in (1, *_FCJ_BUCKETS):
        sel = np.flatnonzero((quad_orders == n_q) & (line_areas != 0.0))
        if len(sel) == 0:
            continue
        tth_s = line_tth_deg[sel]
        areas_s = line_areas[sel]
        h_s = h_all[sel]
        eta_s = eta_all[sel]
        centers_s = centers_all[sel]
        lo_all = x.searchsorted(centers_s - left_all[sel])
        hi_all = x.searchsorted(centers_s + right_all[sel])
        sizes = hi_all - lo_all
        keep = np.flatnonzero(sizes > 0)
        if len(keep) == 0:
            continue

        if n_q >= 129:
            for idx_k in keep:
                lo_i = int(lo_all[idx_k])
                hi_i = int(hi_all[idx_k])
                dx_r = x[lo_i:hi_i] - centers_s[idx_k]
                prof_r = _eval_fcj_single_converged(
                    dx_r,
                    float(h_s[idx_k]),
                    float(eta_s[idx_k]),
                    float(tth_s[idx_k]),
                    instrument.asym,
                    n_q,
                )
                y[lo_i:hi_i] += areas_s[idx_k] * prof_r
            continue

        if n_q > 1:
            shifts_s, weights_s = _fcj_shifts_and_weights(tth_s, instrument.asym, n_q)
        else:
            shifts_s = None
            weights_s = None

        pos = 0
        while pos < len(keep):
            end = pos
            total = 0
            while end < len(keep) and (
                total == 0 or total + int(sizes[keep[end]]) <= _PAIR_CHUNK_SIZE
            ):
                total += int(sizes[keep[end]])
                end += 1
            idx = keep[pos:end]
            sz = sizes[idx]
            lo = lo_all[idx]
            k = np.repeat(np.arange(len(idx)), sz)
            starts = np.cumsum(sz) - sz
            grid = np.arange(total) + (lo - starts)[k]
            ik = idx[k]
            dx = x[grid] - centers_s[ik]
            hk = h_s[ik]
            ek = eta_s[ik]
            ak = areas_s[ik]
            if shifts_s is not None and weights_s is not None:
                prof = _eval_fcj_chunk(dx, hk, ek, shifts_s[ik], weights_s[ik])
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


def _search_angle_limits(x: np.ndarray, instrument: InstrumentParams) -> tuple[float, float]:
    h_est, _, _ = _tch_fwhm_eta(np.array([x[0], x[-1]], dtype=float), instrument)
    base_pad = max(2.0, _TAIL_H_MULT * float(np.max(h_est)))
    # FCJ axial divergence shifts peaks toward lower 2theta below 90 deg and higher above 90 deg.
    asym_pad = float(np.rad2deg(instrument.asym))
    lo_pad = base_pad + (asym_pad if float(x[0]) > 90.0 else 0.0)
    hi_pad = base_pad + (asym_pad if float(x[-1]) < 90.0 else 0.0)
    lo_deg = max(1e-3, float(x[0] - instrument.zero_deg - lo_pad))
    hi_deg = min(179.999, float(x[-1] - instrument.zero_deg + hi_pad))
    return lo_deg, hi_deg


def _search_g_limits(
    x: np.ndarray, instrument: InstrumentParams
) -> tuple[float, float, tuple[tuple[float, float], ...]]:
    components = _wavelength_components(instrument)
    wavs = [w for w, _ in components]
    w_min, w_max = min(wavs), max(wavs)
    lo_deg, hi_deg = _search_angle_limits(x, instrument)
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
    # Expand reciprocal search bounds without clipping at 3.99 on the reference cell.
    g_min, g_max, _ = _search_g_limits(x, instrument)
    g_lo = max(1e-4, g_min * (1.0 - max_dilation))
    g_hi = g_max * (1.0 + max_dilation) * 1.02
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
            g_trial = g_ref / (1.0 + float(dil))
            sin_t = g_trial * (0.5 * wav)
            valid = (g_trial < 4.0 - 1e-9) & (sin_t > 0.0) & (sin_t < 1.0 - 1e-12)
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
        quad_orders = _select_fcj_quad_orders(tth, h_all, instrument.asym)
        low_all, high_all, dmax_all = _fcj_cone_delta_max(tth, instrument.asym)
        centers_all = tth + instrument.zero_deg
        rad_all = _TAIL_H_MULT * h_all
        left_all = rad_all + np.where(low_all, dmax_all, 0.0)
        right_all = rad_all + np.where(high_all, dmax_all, 0.0)

        for n_q in (1, *_FCJ_BUCKETS):
            sel = np.flatnonzero(quad_orders == n_q)
            if len(sel) == 0:
                continue
            tth_s = tth[sel]
            lw_s = line_w[sel]
            gid_s = gid_v[sel]
            h_s = h_all[sel]
            eta_s = eta_all[sel]
            centers_s = centers_all[sel]
            lo_all = x.searchsorted(centers_s - left_all[sel])
            hi_all = x.searchsorted(centers_s + right_all[sel])
            sizes = hi_all - lo_all
            keep = np.flatnonzero(sizes > 0)
            if len(keep) == 0:
                continue
            if n_q >= 129:
                for idx_k in keep:
                    lo_i = int(lo_all[idx_k])
                    hi_i = int(hi_all[idx_k])
                    dx_r = x[lo_i:hi_i] - centers_s[idx_k]
                    prof_r = _eval_fcj_single_converged(
                        dx_r,
                        float(h_s[idx_k]),
                        float(eta_s[idx_k]),
                        float(tth_s[idx_k]),
                        instrument.asym,
                        n_q,
                    )
                    grids.append(np.arange(lo_i, hi_i, dtype=int))
                    gids.append(np.full(hi_i - lo_i, int(gid_s[idx_k]), dtype=int))
                    weights.append(lw_s[idx_k] * prof_r)
                continue
            if n_q > 1:
                shifts_s, weights_s = _fcj_shifts_and_weights(tth_s, instrument.asym, n_q)
            else:
                shifts_s = None
                weights_s = None
            sz = sizes[keep]
            total = int(sz.sum())
            k = np.repeat(np.arange(len(keep)), sz)
            starts = np.cumsum(sz) - sz
            grid = np.arange(total) + (lo_all[keep] - starts)[k]
            idx_k = keep[k]
            dx = x[grid] - centers_s[idx_k]
            hk = h_s[idx_k]
            ek = eta_s[idx_k]
            if shifts_s is not None and weights_s is not None:
                prof = _eval_fcj_chunk(dx, hk, ek, shifts_s[idx_k], weights_s[idx_k])
            else:
                prof = _eval_pv_component(dx, hk, ek)
            grids.append(grid)
            gids.append(gid_s[idx_k])
            weights.append(lw_s[idx_k] * prof)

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
    if not math.isfinite(max_prescale_dilation) or not 0.0 <= max_prescale_dilation < 1.0:
        raise ValueError("max_prescale_dilation must be finite and in [0, 1)")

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

    denom_w0 = float(np.sum((y_obs / sigma) ** 2))
    if not np.all(np.isfinite(y_obs)) or np.all(y_obs <= 0.0) or not math.isfinite(denom_w0) or denom_w0 <= 0.0:
        raise ValueError("Undefined Rwp: zero or nonfinite observed intensity norm")
    bg_basis = _chebyshev_basis(x, background_terms)
    bg_only: np.ndarray | None = None
    chi2_bg: float | None = None
    if background_terms > 0:
        if float(np.ptp(y_obs)) <= 0.0:
            raise ValueError("Observed pattern is constant with no Bragg peaks above background")
        bg_only, _ = _solve_linear_background(bg_basis, y_obs, np.zeros_like(y_obs), sigma)
        chi2_bg = float(np.sum(((y_obs - bg_only) / sigma) ** 2))
        if chi2_bg <= 1e-12 * max(denom_w0, 1.0):
            raise ValueError(
                "Observed pattern is fully explained by background with no Bragg signal"
            )

    cur_crys = crystal
    cur_inst = inst
    if not refine_profile:
        init_hkls, _, _ = _lebail_reflection_groups(cur_crys, x, cur_inst)
        init_comps = _wavelength_components(cur_inst)
        init_lat = cur_crys.expand_to_powder_structure().lattice
        init_tths: list[np.ndarray] = []
        if len(init_hkls) > 0:
            init_lens = np.linalg.norm(init_hkls @ np.linalg.inv(init_lat).T, axis=1)
            for wav, _ in init_comps:
                st = init_lens * (0.5 * wav)
                v_m = (st > 0.0) & (st < 1.0 - 1e-12)
                if np.any(v_m):
                    init_tths.append(np.rad2deg(2.0 * np.arcsin(st[v_m])))
        _validate_contributing_profile(x, cur_inst, init_tths, min_hg2=_MIN_HG2_DEFAULT)
    if prescale_cell and max_prescale_dilation > 0.0:
        cur_crys = _prescale_cell_isotropic(
            cur_crys, x, y_obs, cur_inst, max_dilation=max_prescale_dilation
        )

    bg = (
        np.zeros_like(y_obs)
        if background_terms == 0
        else np.full_like(y_obs, max(0.0, float(np.percentile(y_obs, 10))))
    )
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
        elif is_rhomb:
            cell_lb[i] = max(1e-3, min(10.0, float(init_cell[i]) - 1.0))
            cell_ub[i] = min(119.999, max(119.0, float(init_cell[i]) + 0.4))
        else:
            cell_lb[i] = 30.0
            cell_ub[i] = 150.0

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
        b_lo_prof, b_hi_prof = _search_angle_limits(x, cur_inst)
        if refine_shift:
            b_lo_prof = max(1e-3, b_lo_prof - 2.0)
            b_hi_prof = min(179.999, b_hi_prof + 2.0)
        t0_stage = math.tan(math.radians(0.5 * b_lo_prof))
        t1_stage = math.tan(math.radians(0.5 * b_hi_prof))
        if include_profile:
            b0, delta1, b2 = _uvw_to_bernstein(
                cur_inst.u_deg2,
                cur_inst.v_deg2,
                cur_inst.w_deg2,
                t0_stage,
                t1_stage,
                p_deg2=cur_inst.p_deg2,
                min_hg2=_MIN_HG2_DEFAULT,
            )
            b_hi = max(100.0, 2.0 * b0, 2.0 * b2)
            delta1_hi = max(10.0, 20.0 * abs(delta1) + 1.0)
            p0_list.extend(
                [
                    float(np.clip(b0, _MIN_HG2_DEFAULT, b_hi)),
                    float(np.clip(delta1, 0.0, delta1_hi)),
                    float(np.clip(b2, _MIN_HG2_DEFAULT, b_hi)),
                    float(np.clip(cur_inst.x_deg, 0.0, 2.0)),
                    float(np.clip(cur_inst.y_deg, 0.0, 2.0)),
                ]
            )
            lb_list.extend([_MIN_HG2_DEFAULT, 0.0, _MIN_HG2_DEFAULT, 0.0, 0.0])
            ub_list.extend([b_hi, delta1_hi, b_hi, 2.0, 2.0])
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
                b0_v, delta1_v, b2_v, x_val, y_val = (float(v) for v in p[idx : idx + 5])
                u_val, v_val, w_val = _bernstein_to_uvw(
                    b0_v,
                    delta1_v,
                    b2_v,
                    t0_stage,
                    t1_stage,
                    p_deg2=cur_inst.p_deg2,
                    min_hg2=_MIN_HG2_DEFAULT,
                )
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
                p_deg2=cur_inst.p_deg2,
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
    n_outer = max(1, min(5, max_iter, max(2, max_iter // 5)))
    prev_rwp = float("inf")
    intensities: np.ndarray | None = None
    prev_hkls: np.ndarray | None = None
    prev_group_ids: np.ndarray | None = None
    hkls = np.empty((0, 3), dtype=int)
    group_ids = np.empty(0, dtype=int)
    group_mults = np.empty(0, dtype=float)
    y_bragg = np.zeros_like(y_obs)
    converged_all = True
    outer_converged = False
    profile_seeded = False
    profile_was_refined = False

    for outer in range(n_outer):
        include_prof = refine_profile and outer > 0
        if include_prof:
            profile_was_refined = True
        if include_prof and not profile_seeded:
            profile_seeded = True
            if cur_inst.x_deg < 0.01 or cur_inst.y_deg < 0.005:
                # Seed Lorentzian parameters off the zero lower bound BEFORE EM
                # extraction so extracted intensities and TRF start consistently;
                # lb stays 0.0 so pure-Gaussian scans can refine back to zero.
                cur_inst = InstrumentParams(
                    wavelength=cur_inst.wavelength,
                    secondary_wavelength=cur_inst.secondary_wavelength,
                    secondary_ratio=cur_inst.secondary_ratio,
                    polarization=cur_inst.polarization,
                    azimuth_deg=cur_inst.azimuth_deg,
                    zero_deg=cur_inst.zero_deg,
                    u_deg2=cur_inst.u_deg2,
                    v_deg2=cur_inst.v_deg2,
                    w_deg2=cur_inst.w_deg2,
                    x_deg=max(cur_inst.x_deg, 0.01),
                    y_deg=max(cur_inst.y_deg, 0.005),
                    asym=cur_inst.asym,
                    p_deg2=cur_inst.p_deg2,
                )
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
            outer_converged = True
            break
        prev_rwp = rwp

    # Re-group reflections on the final refined cell so reported groups/HKLs/intensities
    # reflect the exact final degeneracies rather than stale starting-cell groups.
    final_hkls_arr, final_group_ids, final_group_mults = _lebail_reflection_groups(
        cur_crys, x, cur_inst
    )
    if len(final_hkls_arr) == 0:
        raise ValueError("No allowed reflections fall inside the scan window")
    final_lat = cur_crys.expand_to_powder_structure().lattice
    if (
        not np.array_equal(final_hkls_arr, hkls)
        or not np.array_equal(final_group_ids, group_ids)
    ):
        hkls = final_hkls_arr
        group_ids = final_group_ids
        group_mults = final_group_mults
        intensities, bg, y_bragg = _em_update_intensities(
            x,
            y_obs,
            sigma,
            bg_basis,
            hkls,
            group_ids,
            group_mults,
            final_lat,
            cur_inst,
            None,
            bg,
            max(8, n_em_inner),
            update_bg_after=2,
        )

    final_lengths = np.linalg.norm(hkls @ np.linalg.inv(final_lat).T, axis=1)
    contrib_tths: list[np.ndarray] = []
    for wav, _ in components:
        st_c = final_lengths * (0.5 * wav)
        v_c = (st_c > 0.0) & (st_c < 1.0 - 1e-12)
        if np.any(v_c):
            contrib_tths.append(np.rad2deg(2.0 * np.arcsin(st_c[v_c])))
    _validate_contributing_profile(x, cur_inst, contrib_tths, min_hg2=_MIN_HG2_DEFAULT)

    # Filter out reflection groups with zero profile support on the observed grid
    # so unsupported tail-pad groups are neither reported nor counted in GoF.
    _, sup_gids, sup_vals = _build_lebail_support(
        x, hkls, group_ids, group_mults, final_lat, cur_inst, components
    )
    n_raw_groups = len(group_mults)
    sup_sum = np.bincount(sup_gids, weights=sup_vals, minlength=n_raw_groups)
    supported_mask = sup_sum > 0.0
    if not np.any(supported_mask):
        raise ValueError("No allowed reflections fall inside the scan window")
    if not np.all(supported_mask):
        old_to_new = np.full(n_raw_groups, -1, dtype=int)
        old_to_new[supported_mask] = np.arange(
            int(np.count_nonzero(supported_mask)), dtype=int
        )
        keep_hkl = supported_mask[group_ids]
        hkls = hkls[keep_hkl]
        final_lengths = final_lengths[keep_hkl]
        group_ids = old_to_new[group_ids[keep_hkl]]
        group_mults = group_mults[supported_mask]
        if intensities is not None:
            intensities = intensities[supported_mask]

    if not outer_converged:
        warnings.append("max_iter_reached")
    if not converged_all:
        warnings.append("lebail_optimizer_did_not_fully_converge")
    _, _, clipped = _tch_fwhm_eta(x, cur_inst)
    if bool(np.any(clipped)):
        warnings.append("gaussian_fwhm_clipped_at_floor")

    y_calc = y_bragg + bg
    resid = y_obs - y_calc
    final_intensities = intensities if intensities is not None else np.empty(0, dtype=float)
    n_extracted_groups = int(len(final_intensities))
    if background_terms > 0 and bg_only is not None and chi2_bg is not None:
        inv_sigma = 1.0 / sigma
        chi2_fit = float(np.sum((resid * inv_sigma) ** 2))
        max_fitted_bragg_snr = float(np.max(np.abs(y_bragg) * inv_sigma))
        max_obs_above_bg_snr = float(np.max((y_obs - bg_only) * inv_sigma))
        delta_chi2 = chi2_bg - chi2_fit
        if (
            bool(np.all(final_intensities <= 1e-12))
            or max_fitted_bragg_snr < 3.0
            or max_obs_above_bg_snr < 3.0
            or delta_chi2 < max(25.0, 2.0 * n_extracted_groups)
        ):
            warnings.append("no_bragg_signal")
    n_params = (
        n_cell
        + int(refine_shift)
        + (5 if profile_was_refined else 0)
        + background_terms
        + n_extracted_groups
    )
    rwp, rp, gof = _fit_metrics(y_obs, y_calc, sigma, n_params)
    if rwp > 10.0:
        warnings.append("high_rwp")

    n_groups = len(group_mults)
    grouped_hkls: list[list[tuple[int, int, int]]] = [[] for _ in range(n_groups)]
    for hkl_row, gid in zip(hkls.tolist(), group_ids.tolist()):
        grouped_hkls[gid].append((int(hkl_row[0]), int(hkl_row[1]), int(hkl_row[2])))
    final_hkls = tuple(tuple(g) for g in grouped_hkls)
    if n_groups > 0:
        mean_g = np.bincount(group_ids, weights=final_lengths, minlength=n_groups) / group_mults
        sin_t = np.clip(mean_g * (0.5 * components[0][0]), 0.0, 1.0)
        final_tth = np.rad2deg(2.0 * np.arcsin(sin_t))
    else:
        final_tth = np.empty(0, dtype=float)

    return LeBailResult(
        crystal=cur_crys,
        instrument=cur_inst,
        rwp_percent=rwp,
        rp_percent=rp,
        gof=gof,
        calculated=y_calc,
        background=bg,
        residual=resid,
        reflection_intensities=final_intensities,
        warnings=tuple(warnings),
        data_category="unverified_prediction",
        reflection_hkls=final_hkls,
        reflection_two_theta=final_tth,
        intensity_convention="unnormalized_lp_removed_group_intensity_primary_plus_secondary",
    )


_CELL_KEY_MAP = (
    "length_a",
    "length_b",
    "length_c",
    "angle_alpha",
    "angle_beta",
    "angle_gamma",
)


@dataclass(frozen=True)
class _PhaseCache:
    """Precomputed stage-local crystallographic arrays for smooth, Gemmi-free residuals."""

    name: str
    hkls: np.ndarray
    atom_site_idx: np.ndarray
    it92_a: np.ndarray
    it92_b: np.ndarray
    it92_c: np.ndarray
    ops_rot: np.ndarray
    ops_tran: np.ndarray
    atom_site_op_idx: np.ndarray
    initial_xyz: tuple[np.ndarray, ...]
    coord_bases: tuple[np.ndarray, ...]
    site_dof_slices: tuple[tuple[int, int], ...]
    po_axis: tuple[int, int, int] | None
    fixed_frac: np.ndarray
    fixed_occ: np.ndarray
    fixed_u_iso: np.ndarray
    fixed_lengths: np.ndarray | None
    fixed_f0: np.ndarray | None
    fixed_phase_wave: np.ndarray | None
    fixed_f2: np.ndarray | None
    fixed_po: np.ndarray | None
    fixed_tth_by_comp: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] | None
    ref_lattice: np.ndarray | None = None
    g_lo_cached: float = 0.0
    g_hi_cached: float = 0.0
    vary_cell_flag: bool = False


def _effective_coord_bases(crystal: AsymmetricCrystal) -> tuple[np.ndarray, ...]:
    """Project out global floating-origin gauge directions shared by all Wyckoff sites."""
    gauge = crystal.floating_origin_basis().copy()
    for site in crystal.sites:
        if gauge.shape[1] == 0:
            break
        if site.coord_basis.shape[1] == 0:
            gauge = np.empty((3, 0), dtype=float)
            break
        resid = gauge - site.coord_basis @ (site.coord_basis.T @ gauge)
        _, sv, vt = np.linalg.svd(resid, full_matrices=True)
        keep = np.ones(gauge.shape[1], dtype=bool)
        keep[: len(sv)] = sv <= 1e-9
        if np.any(keep):
            gauge = gauge @ vt[keep].T
            gauge, _ = np.linalg.qr(gauge)
        else:
            gauge = np.empty((3, 0), dtype=float)
    if gauge.shape[1] == 0:
        return tuple(site.coord_basis for site in crystal.sites)
    # Because `gauge` lies in span(site.coord_basis) for every site, anchoring
    # site 0 removes all shared global-translation gauge freedom cleanly.
    bases: list[np.ndarray] = []
    for idx, site in enumerate(crystal.sites):
        b_s = site.coord_basis
        if idx > 0 or b_s.shape[1] == 0:
            bases.append(b_s)
            continue
        b_perp = b_s - gauge @ (gauge.T @ b_s)
        u_perp, s_perp, _ = np.linalg.svd(b_perp, full_matrices=False)
        eff = u_perp[:, s_perp > 1e-9].copy()
        for col in range(eff.shape[1]):
            vec = eff[:, col]
            if vec[int(np.argmax(np.abs(vec)))] < 0.0:
                eff[:, col] = -vec
        eff.setflags(write=False)
        bases.append(eff)
    return tuple(bases)


def _pack_eff_to_raw_dx(
    crystal: AsymmetricCrystal,
    eff_bases: Sequence[np.ndarray],
    dx_eff: np.ndarray,
) -> np.ndarray:
    """Embed gauge-fixed site coordinate deltas back into raw Wyckoff coordinates."""
    raw_parts: list[np.ndarray] = []
    eff_off = 0
    for site, eff_b in zip(crystal.sites, eff_bases):
        raw_dof = site.coord_basis.shape[1]
        eff_dof = eff_b.shape[1]
        if raw_dof == 0:
            eff_off += eff_dof
            continue
        if eff_dof == 0:
            raw_parts.append(np.zeros(raw_dof, dtype=float))
        else:
            du_eff = dx_eff[eff_off : eff_off + eff_dof]
            raw_parts.append(site.coord_basis.T @ (eff_b @ du_eff))
        eff_off += eff_dof
    if not raw_parts:
        return np.empty(0, dtype=float)
    return np.concatenate(raw_parts)


def _cell_row_lattice(cell: np.ndarray) -> np.ndarray:
    """Return 3x3 row-basis lattice matrix matching gemmi.UnitCell.orth.mat.T metric."""
    return _cell_orth_matrix({k: float(v) for k, v in zip(_CELL_KEY_MAP, cell)})


def _canonical_orbit_op_indices(
    site_xyz: np.ndarray, ops: tuple[tuple[np.ndarray, np.ndarray], ...]
) -> list[int]:
    """Return indices into `ops` matching the canonical deduplicated Wyckoff orbit."""
    seen: list[np.ndarray] = []
    chosen: list[int] = []
    for idx, (rot, tran) in enumerate(ops):
        pos = (rot @ site_xyz + tran) % 1.0
        pos[pos >= 1.0 - 1e-15] = 0.0
        if any(np.all(np.abs((pos - prev) - np.rint(pos - prev)) < 1e-4) for prev in seen):
            continue
        seen.append(pos)
        chosen.append(idx)
    return chosen


def _build_phase_cache(
    name: str,
    crystal: AsymmetricCrystal,
    initial_crystal: AsymmetricCrystal,
    x: np.ndarray,
    instrument: InstrumentParams,
    components: tuple[tuple[float, float], ...],
    *,
    po_axis: tuple[int, int, int] | None,
    march_r: float,
    vary_cell: bool,
    vary_positions: bool,
    vary_u: bool,
    vary_occ: bool,
    vary_po: bool,
    coord_bases_override: Sequence[np.ndarray] | None = None,
    g_bounds: tuple[float, float] | None = None,
) -> _PhaseCache:
    lattice = _cell_row_lattice(crystal.cell)
    if g_bounds is not None:
        g_lo, g_hi = float(g_bounds[0]), float(g_bounds[1])
        hkls, lengths = _friedel_pairs(lattice, g_lo, g_hi)
    else:
        g_min_data, g_max_data, _ = _search_g_limits(x, instrument)
        if vary_cell:
            envelopes = ((0.82, 1.22), (0.90, 1.12), (0.94, 1.06), (1.0, 1.0))
        else:
            envelopes = ((1.0, 1.0),)
        hkls = np.empty((0, 3), dtype=int)
        lengths = np.empty(0, dtype=float)
        g_lo, g_hi = g_min_data, g_max_data
        for idx_env, (lo_mult, hi_mult) in enumerate(envelopes):
            cand_lo = max(1e-4, g_min_data * lo_mult)
            cand_hi = (g_max_data * hi_mult) if vary_cell else min(g_max_data, 4.0 - 1e-9)
            try:
                hkls, lengths = _friedel_pairs(lattice, cand_lo, cand_hi)
                g_lo, g_hi = cand_lo, cand_hi
                break
            except ValueError as exc:
                msg = str(exc)
                if idx_env == len(envelopes) - 1 or (
                    "Reciprocal search too large" not in msg
                    and "Too many reflections" not in msg
                ):
                    raise
    if len(hkls) > 0:
        absent = np.asarray(crystal._spacegroup.operations().systematic_absences(hkls), dtype=bool)
        hkls = hkls[~absent]
        lengths = lengths[~absent]

    ops_rot = np.asarray([rot for rot, _ in crystal._ops], dtype=float)
    ops_tran = np.asarray([tran for _, tran in crystal._ops], dtype=float)
    expanded_species: list[str] = []
    atom_site_idx: list[int] = []
    atom_op_idx: list[int] = []
    fixed_frac_list: list[np.ndarray] = []
    initial_xyz: list[np.ndarray] = []
    coord_bases: list[np.ndarray] = []
    site_dof_slices: list[tuple[int, int]] = []
    offset = 0
    for s_idx, (site, init_site) in enumerate(zip(crystal.sites, initial_crystal.sites)):
        op_ids = _canonical_orbit_op_indices(site.fract_xyz, crystal._ops)
        orbit, _ = _expand_orbit(site.fract_xyz, crystal._ops)
        for op_i, pos in zip(op_ids, orbit):
            expanded_species.append(site.element)
            atom_site_idx.append(s_idx)
            atom_op_idx.append(op_i)
            fixed_frac_list.append(pos)
        initial_xyz.append(init_site.fract_xyz)
        basis = (
            init_site.coord_basis
            if coord_bases_override is None
            else coord_bases_override[s_idx]
        )
        coord_bases.append(basis)
        dof = basis.shape[1]
        site_dof_slices.append((offset, offset + dof))
        offset += dof

    it92_rows, species_idx = _it92_coefficients(tuple(expanded_species))
    atom_rows = it92_rows[species_idx]
    it92_a = atom_rows[:, :4].copy()
    it92_b = atom_rows[:, 4:8].copy()
    it92_c = atom_rows[:, 8].copy()
    site_idx_arr = np.asarray(atom_site_idx, dtype=int)
    op_idx_arr = np.asarray(atom_op_idx, dtype=int)
    fixed_frac = np.asarray(fixed_frac_list, dtype=float)
    fixed_occ = np.asarray([s.occupancy for s in crystal.sites], dtype=float)
    fixed_u_iso = np.asarray([s.u_iso for s in crystal.sites], dtype=float)

    fixed_lengths: np.ndarray | None = None
    fixed_f0: np.ndarray | None = None
    fixed_phase_wave: np.ndarray | None = None
    fixed_f2: np.ndarray | None = None
    fixed_po: np.ndarray | None = None
    fixed_tth_by_comp: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] | None = None

    if not vary_cell and len(hkls) > 0:
        fixed_lengths = lengths
        s2 = (0.5 * lengths)[:, None] ** 2
        # Shape: (n_hkl, n_atoms)
        fixed_f0 = (
            np.sum(it92_a[None, :, :] * np.exp(-s2[:, :, None] * it92_b[None, :, :]), axis=2)
            + it92_c[None, :]
        )
        fixed_po = _march_dollase_factors(hkls, lengths, lattice, po_axis, march_r)
        if not vary_positions:
            fixed_phase_wave = np.exp(2j * math.pi * (hkls @ fixed_frac.T))
            if not vary_u and not vary_occ:
                b_iso = (8.0 * math.pi * math.pi) * fixed_u_iso[site_idx_arr]
                weights = (
                    fixed_f0
                    * fixed_occ[site_idx_arr][None, :]
                    * np.exp(-s2 * b_iso[None, :])
                )
                amp = np.abs(np.sum(weights * fixed_phase_wave, axis=1))
                amp[amp <= 1e-12 * np.sum(np.abs(weights), axis=1)] = 0.0
                fixed_f2 = amp * amp
                if not vary_po:
                    base_w = 2.0 * fixed_f2 * fixed_po
                    keep = base_w > 0.0
                    comp_lines: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                    if np.any(keep):
                        g_k = lengths[keep]
                        bw_k = base_w[keep]
                        order = np.argsort(g_k)
                        g_k = g_k[order]
                        bw_k = bw_k[order]
                        starts = np.r_[
                            0, 1 + np.flatnonzero(np.abs(np.diff(1.0 / g_k)) > _D_MERGE_TOL_A)
                        ]
                        mg_w = np.add.reduceat(bw_k, starts)
                        mg_g = np.add.reduceat(g_k * bw_k, starts) / mg_w
                        for wav, w_comp in components:
                            sin_t = mg_g * (0.5 * wav)
                            valid = (sin_t > 0.0) & (sin_t < 1.0 - 1e-12)
                            if np.any(valid):
                                st = sin_t[valid]
                                tth = np.rad2deg(2.0 * np.arcsin(st))
                                comp_lines.append((tth, st, mg_w[valid] * w_comp))
                    fixed_tth_by_comp = tuple(comp_lines)

    ref_lat = lattice.copy()
    ref_lat.setflags(write=False)
    return _PhaseCache(
        name=name,
        hkls=hkls,
        atom_site_idx=site_idx_arr,
        it92_a=it92_a,
        it92_b=it92_b,
        it92_c=it92_c,
        ops_rot=ops_rot,
        ops_tran=ops_tran,
        atom_site_op_idx=op_idx_arr,
        initial_xyz=tuple(initial_xyz),
        coord_bases=tuple(coord_bases),
        site_dof_slices=tuple(site_dof_slices),
        po_axis=po_axis,
        fixed_frac=fixed_frac,
        fixed_occ=fixed_occ,
        fixed_u_iso=fixed_u_iso,
        fixed_lengths=fixed_lengths,
        fixed_f0=fixed_f0,
        fixed_phase_wave=fixed_phase_wave,
        fixed_f2=fixed_f2,
        fixed_po=fixed_po,
        fixed_tth_by_comp=fixed_tth_by_comp,
        ref_lattice=ref_lat,
        g_lo_cached=float(g_lo),
        g_hi_cached=float(g_hi),
        vary_cell_flag=bool(vary_cell),
    )


def _ensure_phase_cache(
    caches: dict[str, _PhaseCache],
    phase: str,
    crystal: AsymmetricCrystal,
    initial_crystal: AsymmetricCrystal,
    x: np.ndarray,
    trial_cell: np.ndarray,
    trial_inst: InstrumentParams,
    components: tuple[tuple[float, float], ...],
    *,
    po_axis: tuple[int, int, int] | None,
    march_r: float,
    vary_cell: bool,
    vary_positions: bool,
    vary_u: bool,
    vary_occ: bool,
    vary_po: bool,
    coord_bases_override: Sequence[np.ndarray] | None = None,
) -> tuple[_PhaseCache, tuple[float, float]]:
    """Dynamically expand cached reflection envelope when a trial cell/zero exceeds it."""
    cache = caches[phase]
    g_req_min, g_req_max, _ = _search_g_limits(x, trial_inst)
    if cache.vary_cell_flag and cache.ref_lattice is not None:
        trial_lat = _cell_row_lattice(trial_cell)
        t_mat = cache.ref_lattice.T @ np.linalg.inv(trial_lat).T
        sv = np.linalg.svd(t_mat, compute_uv=False)
        need_lo = g_req_min / max(float(sv[0]), 1e-12)
        need_hi = g_req_max / max(float(sv[-1]), 1e-12)
    else:
        need_lo = g_req_min
        need_hi = g_req_max
    need_rebuild = (need_lo < cache.g_lo_cached and cache.g_lo_cached > 1e-4) or (
        need_hi > cache.g_hi_cached
    )
    if not need_rebuild:
        return cache, (g_req_min, min(g_req_max, 4.0 - 1e-9))
    new_lo = max(1e-4, min(cache.g_lo_cached, need_lo * 0.96))
    new_hi = max(cache.g_hi_cached, need_hi * 1.04)
    rebuilt = _build_phase_cache(
        phase,
        crystal,
        initial_crystal,
        x,
        trial_inst,
        components,
        po_axis=po_axis,
        march_r=march_r,
        vary_cell=vary_cell,
        vary_positions=vary_positions,
        vary_u=vary_u,
        vary_occ=vary_occ,
        vary_po=vary_po,
        coord_bases_override=coord_bases_override,
        g_bounds=(new_lo, new_hi),
    )
    caches[phase] = rebuilt
    return rebuilt, (g_req_min, g_req_max)


def _eval_phase_unit_profile(
    cache: _PhaseCache,
    x: np.ndarray,
    cell: np.ndarray,
    instrument: InstrumentParams,
    components: tuple[tuple[float, float], ...],
    *,
    march_r: float,
    dx_free: np.ndarray | None,
    u_isos: np.ndarray | None,
    occupancies: np.ndarray | None,
    recompute_po: bool,
    g_window: tuple[float, float] | None = None,
) -> np.ndarray:
    """Evaluate unit-scale Bragg profile for one phase using cached arrays."""
    if len(cache.hkls) == 0:
        return np.zeros_like(x)

    if cache.fixed_tth_by_comp is not None and not recompute_po and dx_free is None and u_isos is None and occupancies is None:
        tth_list: list[np.ndarray] = []
        area_list: list[np.ndarray] = []
        for tth, st, base_w in cache.fixed_tth_by_comp:
            tth_list.append(tth)
            area_list.append(base_w * _lp_factor(st, instrument.polarization, instrument.azimuth_deg))
        if not tth_list:
            return np.zeros_like(x)
        return _accumulate_profile_chunks(
            x, np.concatenate(tth_list), np.concatenate(area_list), instrument
        )

    if cache.fixed_lengths is not None:
        lengths = cache.fixed_lengths
        hkls_use = cache.hkls
        lattice = None
    else:
        lattice = _cell_row_lattice(cell)
        lengths = np.linalg.norm(cache.hkls @ np.linalg.inv(lattice).T, axis=1)
        if g_window is not None:
            in_win = (lengths >= g_window[0]) & (lengths <= min(g_window[1], 4.0 - 1e-9))
        else:
            in_win = lengths < 4.0 - 1e-9
        if not np.any(in_win):
            return np.zeros_like(x)
        hkls_use = cache.hkls[in_win]
        lengths = lengths[in_win]

    if cache.fixed_f2 is not None and dx_free is None and u_isos is None and occupancies is None:
        f2 = cache.fixed_f2
    else:
        s2 = (0.5 * lengths)[:, None] ** 2
        if cache.fixed_f0 is not None:
            f0 = cache.fixed_f0
        else:
            f0 = (
                np.sum(
                    cache.it92_a[None, :, :] * np.exp(-s2[:, :, None] * cache.it92_b[None, :, :]),
                    axis=2,
                )
                + cache.it92_c[None, :]
            )
        occ_site = cache.fixed_occ if occupancies is None else occupancies
        u_site = cache.fixed_u_iso if u_isos is None else u_isos
        b_atom = (8.0 * math.pi * math.pi) * u_site[cache.atom_site_idx]
        weights = f0 * occ_site[cache.atom_site_idx][None, :] * np.exp(-s2 * b_atom[None, :])
        if cache.fixed_phase_wave is not None and dx_free is None:
            wave = cache.fixed_phase_wave
        else:
            if dx_free is None:
                frac = cache.fixed_frac
            else:
                site_xyz = np.empty((len(cache.initial_xyz), 3), dtype=float)
                for s_idx, (x0, basis, (lo, hi)) in enumerate(
                    zip(cache.initial_xyz, cache.coord_bases, cache.site_dof_slices)
                ):
                    if hi > lo:
                        site_xyz[s_idx] = (x0 + basis @ dx_free[lo:hi]) % 1.0
                    else:
                        site_xyz[s_idx] = x0
                rots = cache.ops_rot[cache.atom_site_op_idx]
                trans = cache.ops_tran[cache.atom_site_op_idx]
                frac = np.einsum("nij,nj->ni", rots, site_xyz[cache.atom_site_idx]) + trans
            wave = np.exp(2j * math.pi * (hkls_use @ frac.T))
        amp = np.abs(np.sum(weights * wave, axis=1))
        amp[amp <= 1e-12 * np.sum(np.abs(weights), axis=1)] = 0.0
        f2 = amp * amp

    if cache.fixed_po is not None and not recompute_po:
        po = cache.fixed_po
    else:
        lat_po = lattice if lattice is not None else _cell_row_lattice(cell)
        po = _march_dollase_factors(hkls_use, lengths, lat_po, cache.po_axis, march_r)

    base_w = 2.0 * f2 * po
    keep = base_w > 0.0
    if not np.any(keep):
        return np.zeros_like(x)
    g_k = lengths[keep]
    bw_k = base_w[keep]
    tth_list = []
    area_list = []
    for wav, w_comp in components:
        sin_t = g_k * (0.5 * wav)
        valid = (sin_t > 0.0) & (sin_t < 1.0 - 1e-12)
        if not np.any(valid):
            continue
        st = sin_t[valid]
        tth_list.append(np.rad2deg(2.0 * np.arcsin(st)))
        area_list.append(
            bw_k[valid]
            * _lp_factor(st, instrument.polarization, instrument.azimuth_deg)
            * w_comp
        )
    if not tth_list:
        return np.zeros_like(x)
    return _accumulate_profile_chunks(
        x, np.concatenate(tth_list), np.concatenate(area_list), instrument
    )


def _solve_scales_and_bg(
    unit_profiles: list[np.ndarray],
    bg_basis: np.ndarray,
    y_obs: np.ndarray,
    sigma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve weighted linear least squares with scales >= 1e-12 and unconstrained bg."""
    n_phases = len(unit_profiles)
    n_bg = bg_basis.shape[1]
    inv_sig = 1.0 / sigma
    design_cols = [p for p in unit_profiles]
    if n_bg > 0:
        design_cols.append(bg_basis)
    A = np.column_stack(design_cols) * inv_sig[:, None]
    b = y_obs * inv_sig
    col_scale = np.maximum(np.linalg.norm(A, axis=0), 1e-30)
    A_s = A / col_scale[None, :]
    lb = np.full(n_phases + n_bg, -np.inf, dtype=float)
    lb[:n_phases] = 1e-12 * col_scale[:n_phases]
    ub = np.full(n_phases + n_bg, np.inf, dtype=float)
    sol = lsq_linear(A_s, b, bounds=(lb, ub), method="trf")
    params = sol.x / col_scale
    scales = np.maximum(params[:n_phases], 1e-12)
    bg_coeffs = params[n_phases:] if n_bg > 0 else np.empty(0, dtype=float)
    y_bg = bg_basis @ bg_coeffs if n_bg > 0 else np.zeros_like(y_obs)
    y_calc = y_bg + sum(float(s) * p for s, p in zip(scales, unit_profiles))
    return scales, bg_coeffs, y_calc


def _safe_filename_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", name).strip("_")
    return cleaned or "phase"


def _allocate_unique_filename(candidate: str, used: set[str]) -> str:
    """Return `candidate` or insert `_2`, `_3`, ... before its suffix on collision."""
    key = candidate.casefold()
    if key not in used:
        used.add(key)
        return candidate
    path = Path(candidate)
    stem, suffix = path.stem, path.suffix
    idx = 2
    while True:
        alt = f"{stem}_{idx}{suffix}"
        alt_key = alt.casefold()
        if alt_key not in used:
            used.add(alt_key)
            return alt
        idx += 1


def _normalize_cif_mapping(
    cif: str | Path | Sequence[str | Path] | Mapping[str, str | Path],
) -> dict[str, Path]:
    if isinstance(cif, (str, Path)):
        p = Path(cif)
        return {p.stem: p}
    if isinstance(cif, Mapping):
        if not cif:
            raise ValueError("At least one phase CIF is required")
        out: dict[str, Path] = {}
        for k, v in cif.items():
            name = str(k).strip()
            if not name:
                raise ValueError("Phase names must be non-empty strings")
            if name in out:
                raise ValueError(
                    f"Duplicate phase name {name!r} after stripping whitespace"
                )
            out[name] = Path(v)
        return out
    items = [Path(p) for p in cif]
    if not items:
        raise ValueError("At least one phase CIF is required")
    out = {}
    for p in items:
        if p.stem in out:
            raise ValueError(
                f"Duplicate phase name {p.stem!r}; pass a {{phase_name: path}} mapping instead"
            )
        out[p.stem] = p
    return out


def _resolve_instrument(
    instrument: str | Path | InstrumentParams | None,
    *,
    wavelength: float | None,
    secondary_wavelength: float | None,
    secondary_ratio: float | None,
    polarization: float | None,
    azimuth_deg: float | None,
    out: Path,
    report: dict[str, Any],
) -> InstrumentParams:
    sr: float | None = None
    if secondary_ratio is not None:
        sr = float(secondary_ratio)
        if not math.isfinite(sr) or not 0.0 <= sr <= 1.0:
            raise ValueError("secondary_ratio must be finite and lie in [0, 1]")

    if instrument is None:
        lam = 1.5406 if wavelength is None else float(wavelength)
        sec_wav = secondary_wavelength
        sec_rat = (0.5 if sr is None else sr) if sec_wav is not None else 0.0
        pol = 0.5 if polarization is None else float(polarization)
        az = 0.0 if azimuth_deg is None else float(azimuth_deg)
        return InstrumentParams(
            wavelength=lam,
            secondary_wavelength=sec_wav,
            secondary_ratio=sec_rat,
            polarization=pol,
            azimuth_deg=az,
        )
    if isinstance(instrument, InstrumentParams):
        base = instrument
    else:
        inst_path = Path(instrument)
        target = out / "inputs" / "instrument" / inst_path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inst_path, target)
        report["inputs"]["instrument"] = {
            "file": str(target.relative_to(out)),
            "sha256": sha256(target.read_bytes()).hexdigest(),
        }
        base = read_instrument_params(target)

    sec_wav = base.secondary_wavelength if secondary_wavelength is None else secondary_wavelength
    if sec_wav is None:
        sec_rat = 0.0
    elif sr is not None:
        sec_rat = sr
    elif secondary_wavelength is not None:
        sec_rat = (
            base.secondary_ratio
            if base.secondary_wavelength is not None and base.secondary_ratio > 0.0
            else 0.5
        )
    else:
        sec_rat = base.secondary_ratio
    return InstrumentParams(
        wavelength=base.wavelength if wavelength is None else float(wavelength),
        secondary_wavelength=sec_wav,
        secondary_ratio=sec_rat,
        polarization=base.polarization if polarization is None else float(polarization),
        azimuth_deg=base.azimuth_deg if azimuth_deg is None else float(azimuth_deg),
        zero_deg=base.zero_deg,
        u_deg2=base.u_deg2,
        v_deg2=base.v_deg2,
        w_deg2=base.w_deg2,
        x_deg=base.x_deg,
        y_deg=base.y_deg,
        asym=base.asym,
        p_deg2=base.p_deg2,
    )


def _coerce_hkl_tuple(raw: Any, label: str) -> tuple[int, int, int]:
    is_array = isinstance(raw, np.ndarray) and raw.shape == (3,)
    if not is_array and (
        isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 3
    ):
        raise ValueError(f"{label} must be a non-zero 3-vector of integers")
    out: list[int] = []
    for c in raw:
        if isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)):
            raise ValueError(f"{label} entries must be integers (got {c!r})")
        out.append(int(c))
    if all(c == 0 for c in out):
        raise ValueError(f"{label} must be a non-zero 3-vector")
    return (out[0], out[1], out[2])


def _normalize_preferred_orientation(
    po: Mapping[str, tuple[int, int, int]] | tuple[int, int, int] | None,
    phase_names: list[str],
) -> dict[str, tuple[int, int, int]]:
    if po is None:
        return {}
    if isinstance(po, Mapping):
        out: dict[str, tuple[int, int, int]] = {}
        for k, v in po.items():
            if k not in phase_names:
                raise ValueError(f"Unknown phase {k!r} in preferred_orientation")
            out[k] = _coerce_hkl_tuple(v, f"preferred_orientation axis for {k!r}")
        return out
    if len(phase_names) != 1:
        raise ValueError(
            "Pass preferred_orientation as {phase_name: (h, k, l)} for multi-phase refinements"
        )
    return {phase_names[0]: _coerce_hkl_tuple(po, "preferred_orientation axis")}


def _normalize_occupancy_sites(
    occ_site: str | Mapping[str, str] | None,
    phase_names: list[str],
    crystals: Mapping[str, AsymmetricCrystal],
) -> dict[str, str]:
    if occ_site is None:
        return {}
    if isinstance(occ_site, Mapping):
        out = {str(k): str(v) for k, v in occ_site.items()}
    elif isinstance(occ_site, str):
        if ":" in occ_site and occ_site.split(":", 1)[0] in phase_names:
            p, lbl = occ_site.split(":", 1)
            out = {p: lbl}
        elif len(phase_names) == 1:
            out = {phase_names[0]: occ_site}
        else:
            raise ValueError(
                "Specify occupancy_site as {phase_name: site_label} or 'phase:label' for multi-phase runs"
            )
    else:
        raise ValueError("occupancy_site must be a string, mapping, or None")

    for p, lbl in out.items():
        if p not in crystals:
            raise ValueError(f"Unknown phase {p!r} in occupancy_site")
        if lbl not in {s.label for s in crystals[p].sites}:
            raise ValueError(f"Unknown occupancy site {lbl!r} in phase {p!r}")
        if sum(1 for s in crystals[p].sites if s.occupancy > 0.0) <= 1:
            raise ValueError(
                f"Cannot refine site occupancy on a single-site phase {p!r} "
                "simultaneously with phase scale factor (collinear S * occ^2)"
            )
    return out


def _compute_cov_from_jac(
    jac_phys: np.ndarray,
    r_w: np.ndarray,
    n_obs: int,
    n_vars: int,
    var_names: list[str],
) -> tuple[np.ndarray, int, list[list[Any]], list[str]]:
    """Compute column-normalized SVD covariance matrix in physical parameter units."""
    dof = max(n_obs - n_vars, 1)
    with np.errstate(over="ignore", invalid="ignore"):
        s2 = float(np.sum(r_w * r_w)) / dof
    if not math.isfinite(s2) or s2 < 0.0:
        raise ValueError("Nonfinite residual variance")
    s2_eff = max(float(s2), 1.0)
    col_norm = np.linalg.norm(jac_phys, axis=0)
    safe_norm = np.where(col_norm > 1e-30, col_norm, 1.0)
    jac_norm = jac_phys / safe_norm[None, :]
    _, sv, vt = np.linalg.svd(jac_norm, full_matrices=False)
    sv_max = float(sv[0]) if len(sv) > 0 else 0.0
    tol = 1e-8 * sv_max
    active = sv > tol
    singular_count = int(np.count_nonzero(~active))
    inv_sv2 = np.where(active, 1.0 / np.where(active, sv * sv, 1.0), 0.0)
    cov_norm = s2_eff * ((vt.T * inv_sv2[None, :]) @ vt)
    cov_phys = cov_norm / np.outer(safe_norm, safe_norm)
    cov_phys = 0.5 * (cov_phys + cov_phys.T)
    if not np.all(np.isfinite(cov_phys)):
        raise ValueError("Nonfinite parameter covariance")

    warnings: list[str] = []
    diag = np.diag(cov_phys)
    if np.all(diag > 0.0):
        strong = _strong_correlations({"covMatrix": cov_phys, "varyList": var_names})
    else:
        pos = np.flatnonzero(diag > 0.0)
        if len(pos) > 1:
            sub = cov_phys[np.ix_(pos, pos)]
            sub_names = [var_names[int(i)] for i in pos]
            strong = _strong_correlations({"covMatrix": sub, "varyList": sub_names})
        else:
            strong = []
        warnings.append("singular_or_bound_parameter")
    if any(abs(float(row[2])) >= 1.0 - 1e-6 for row in strong):
        singular_count = max(singular_count, 1)
    return cov_phys, singular_count, strong, warnings


def _build_cell_estimates(
    phase_names: list[str],
    crystals: Mapping[str, AsymmetricCrystal],
    cov_phys: np.ndarray,
    cell_var_indices: Mapping[str, list[int]],
    source_id: str,
) -> dict[str, dict[str, Any]]:
    estimates: dict[str, dict[str, Any]] = {}
    for p in phase_names:
        crys = crystals[p]
        idx = cell_var_indices[p]
        cov_free = cov_phys[np.ix_(idx, idx)]
        jac_cell = crys.cell_jacobian()
        cov_6 = jac_cell @ cov_free @ jac_cell.T
        cov_6 = 0.5 * (cov_6 + cov_6.T)
        fixed_rows = np.all(jac_cell == 0.0, axis=1)
        cov_6[fixed_rows, :] = 0.0
        cov_6[:, fixed_rows] = 0.0
        est = {
            "names": ["a", "b", "c", "alpha", "beta", "gamma"],
            "values": [float(v) for v in crys.cell],
            "covariance": cov_6.tolist(),
            "source_id": source_id,
            "data_category": "unverified_prediction",
        }
        CellEstimate(**est)
        estimates[p] = est
    return estimates


def _hill_howard_qpa(
    phase_names: list[str],
    crystals: Mapping[str, AsymmetricCrystal],
    scales: np.ndarray,
    cov_matrix: np.ndarray | None,
    *,
    scale_indices: Mapping[str, int] | None = None,
    cell_var_indices: Mapping[str, Sequence[int]] | None = None,
    occ_var_indices: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute Hill-Howard (ZMV) weight fractions and full-covariance SDs."""
    gemmi = _require_gemmi()
    n_phases = len(phase_names)
    masses = np.empty(n_phases, dtype=float)
    vols = np.empty(n_phases, dtype=float)
    for i, p in enumerate(phase_names):
        crys = crystals[p]
        vols[i] = float(gemmi.UnitCell(*crys.cell.tolist()).volume)
        masses[i] = crys.cell_mass_amu()
    mvs = masses * vols
    qs = scales * mvs
    total_q = float(np.sum(qs))
    if not math.isfinite(total_q) or total_q <= 0.0:
        raise ValueError("Invalid Hill-Howard ZMV scale product")
    w_vec = qs / total_q
    weight_fractions = {p: float(w_vec[i]) for i, p in enumerate(phase_names)}
    if n_phases == 1 or cov_matrix is None:
        return weight_fractions, {p: 0.0 for p in phase_names}

    cov_arr = np.asarray(cov_matrix, dtype=float)
    if cov_arr.ndim != 2 or cov_arr.shape[0] != cov_arr.shape[1] or not np.all(
        np.isfinite(cov_arr)
    ):
        raise ValueError("Nonfinite or malformed covariance matrix")

    if scale_indices is None:
        if cov_arr.shape != (n_phases, n_phases):
            raise ValueError("Nonfinite or malformed scale covariance matrix")
        sds: dict[str, float] = {}
        for i, p in enumerate(phase_names):
            grad = (mvs / total_q) * (
                (np.arange(n_phases) == i).astype(float) - w_vec[i]
            )
            var = float(grad @ cov_arr @ grad)
            if not math.isfinite(var) or var < -1e-18:
                raise ValueError(f"Invalid weight-fraction variance for phase {p!r}: {var}")
            sds[p] = math.sqrt(max(var, 0.0))
        return weight_fractions, sds

    n_vars = cov_arr.shape[0]
    dq = np.zeros((n_phases, n_vars), dtype=float)
    for i, p in enumerate(phase_names):
        dq[i, int(scale_indices[p])] += mvs[i]
        crys = crystals[p]
        if cell_var_indices and p in cell_var_indices:
            c_vals = crys.free_cell_values()
            for k, v_idx in enumerate(cell_var_indices[p]):
                h = max(1e-6 * abs(float(c_vals[k])), 1e-6)
                c_plus = c_vals.copy()
                c_minus = c_vals.copy()
                c_plus[k] += h
                c_minus[k] -= h
                v_plus = float(gemmi.UnitCell(*crys._full_cell_from_free(c_plus).tolist()).volume)
                v_minus = float(
                    gemmi.UnitCell(*crys._full_cell_from_free(c_minus).tolist()).volume
                )
                dvol = (v_plus - v_minus) / (2.0 * h)
                dq[i, int(v_idx)] += float(scales[i]) * masses[i] * dvol
        if occ_var_indices and p in occ_var_indices:
            v_idx, s_idx = occ_var_indices[p]
            site = crys.sites[s_idx]
            elem_weight = float(gemmi.Element(site.element).weight)
            dq[i, int(v_idx)] += float(scales[i]) * vols[i] * site.multiplicity * elem_weight

    dq_total = np.sum(dq, axis=0)
    sds = {}
    for i, p in enumerate(phase_names):
        grad = (dq[i] - w_vec[i] * dq_total) / total_q
        var = float(grad @ cov_arr @ grad)
        if not math.isfinite(var) or var < -1e-18:
            raise ValueError(f"Invalid weight-fraction variance for phase {p!r}: {var}")
        sds[p] = math.sqrt(max(var, 0.0))
    return weight_fractions, sds


def _pattern_sha256(pattern: PowderPattern) -> str:
    h = sha256()
    h.update(np.ascontiguousarray(pattern.two_theta, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(pattern.intensity, dtype=np.float64).tobytes())
    if pattern.sigma is not None:
        h.update(np.ascontiguousarray(pattern.sigma, dtype=np.float64).tobytes())
    return h.hexdigest()


def _instrument_dict(inst: InstrumentParams) -> dict[str, Any]:
    return {
        "wavelength": float(inst.wavelength),
        "secondary_wavelength": (
            None if inst.secondary_wavelength is None else float(inst.secondary_wavelength)
        ),
        "secondary_ratio": float(inst.secondary_ratio),
        "polarization": float(inst.polarization),
        "azimuth_deg": float(inst.azimuth_deg),
        "zero_deg": float(inst.zero_deg),
        "u_deg2": float(inst.u_deg2),
        "v_deg2": float(inst.v_deg2),
        "w_deg2": float(inst.w_deg2),
        "x_deg": float(inst.x_deg),
        "y_deg": float(inst.y_deg),
        "asym": float(inst.asym),
        "p_deg2": float(inst.p_deg2),
    }


def _radiation_dict(inst: InstrumentParams) -> dict[str, Any]:
    rad: dict[str, Any] = {
        "polarization": float(inst.polarization),
        "azimuth_deg": float(inst.azimuth_deg),
    }
    if inst.secondary_wavelength is not None and inst.secondary_ratio > 0.0:
        rad.update(
            Lam1=float(inst.wavelength),
            Lam2=float(inst.secondary_wavelength),
            **{"I(L2)/I(L1)": float(inst.secondary_ratio)},
        )
    else:
        rad["Lam"] = float(inst.wavelength)
    return rad


def _write_fit_and_cifs(
    out: Path,
    table: np.ndarray,
    crystals: Mapping[str, AsymmetricCrystal],
) -> dict[str, str]:
    np.savetxt(
        out / "fit.tsv",
        table,
        delimiter="\t",
        header="two_theta_deg\tobserved\tcalculated\tobserved_minus_calculated\tbackground\tweight",
    )
    used: set[str] = set()
    written: dict[str, str] = {}
    for p, crys in crystals.items():
        fname = _allocate_unique_filename(f"refined_{_safe_filename_stem(p)}.cif", used)
        (out / fname).write_text(
            crys.to_cif_string(data_category="unverified_prediction"),
            encoding="utf-8",
        )
        written[p] = fname
    return written


def _background_only_chi2(
    y_obs: np.ndarray, bg_basis: np.ndarray, sigma: np.ndarray
) -> float:
    bg0, _ = _solve_linear_background(bg_basis, y_obs, np.zeros_like(y_obs), sigma)
    r0 = (y_obs - bg0) / sigma
    return float(np.sum(r0 * r0))


def _eval_fresh_per_phase(
    phase_names: list[str],
    crystals: Mapping[str, AsymmetricCrystal],
    scales: np.ndarray,
    bg_coeffs: np.ndarray,
    bg_basis: np.ndarray,
    x: np.ndarray,
    instrument: InstrumentParams,
    po_axes: Mapping[str, tuple[int, int, int]],
    march_r: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Independent cache-free per-phase Bragg profiles and contributing reflection angles."""
    y_bg = bg_basis @ bg_coeffs if bg_basis.shape[1] > 0 else np.zeros_like(x)
    y_bragg_phases: list[np.ndarray] = []
    line_tths: list[np.ndarray] = []
    y_total = y_bg.copy()
    for i, p in enumerate(phase_names):
        tth_p, areas_p = _phase_reflection_lines(
            crystals[p],
            x,
            instrument,
            preferred_orientation=po_axes.get(p),
            march_r=float(march_r.get(p, 1.0)),
        )
        line_tths.append(tth_p)
        yb = float(scales[i]) * _accumulate_profile_chunks(x, tth_p, areas_p, instrument)
        y_bragg_phases.append(yb)
        y_total += yb
    return y_total, y_bg, y_bragg_phases, line_tths


def _eval_fresh_uncached(
    phase_names: list[str],
    crystals: Mapping[str, AsymmetricCrystal],
    scales: np.ndarray,
    bg_coeffs: np.ndarray,
    bg_basis: np.ndarray,
    x: np.ndarray,
    instrument: InstrumentParams,
    po_axes: Mapping[str, tuple[int, int, int]],
    march_r: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Independent cache-free forward evaluation using simulate_rietveld_pattern."""
    y_total, y_bg, _, _ = _eval_fresh_per_phase(
        phase_names, crystals, scales, bg_coeffs, bg_basis, x, instrument, po_axes, march_r
    )
    return y_total, y_bg


def _eval_model_components(
    phase_names: list[str],
    crystals: Mapping[str, AsymmetricCrystal],
    initial_crystals: Mapping[str, AsymmetricCrystal],
    scales: np.ndarray,
    bg_coeffs: np.ndarray,
    bg_basis: np.ndarray,
    x: np.ndarray,
    instrument: InstrumentParams,
    po_axes: Mapping[str, tuple[int, int, int]],
    march_r: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    components = _wavelength_components(instrument)
    y_bg = bg_basis @ bg_coeffs if bg_basis.shape[1] > 0 else np.zeros_like(x)
    y_bragg = np.zeros_like(x)
    for i, p in enumerate(phase_names):
        cache = _build_phase_cache(
            p,
            crystals[p],
            initial_crystals[p],
            x,
            instrument,
            components,
            po_axis=po_axes.get(p),
            march_r=march_r.get(p, 1.0),
            vary_cell=False,
            vary_positions=False,
            vary_u=False,
            vary_occ=False,
            vary_po=False,
        )
        y_bragg += float(scales[i]) * _eval_phase_unit_profile(
            cache,
            x,
            crystals[p].cell,
            instrument,
            components,
            march_r=march_r.get(p, 1.0),
            dx_free=None,
            u_isos=None,
            occupancies=None,
            recompute_po=False,
        )
    return y_bragg + y_bg, y_bg


def _prealign_before_cell(
    phase_names: list[str],
    crystals: dict[str, AsymmetricCrystal],
    initial_crystals: Mapping[str, AsymmetricCrystal],
    initial_snaps: Mapping[str, dict[str, Any]],
    x: np.ndarray,
    y_obs: np.ndarray,
    sigma: np.ndarray,
    bg_basis: np.ndarray,
    instrument: InstrumentParams,
    po_axes: Mapping[str, tuple[int, int, int]],
    march_r: Mapping[str, float],
    *,
    max_dilation: float,
    use_prescale: bool = True,
    use_le_bail: bool,
    refine_shift: bool,
    data_category: str,
) -> tuple[dict[str, AsymmetricCrystal], InstrumentParams, dict[str, Any]]:
    components = _wavelength_components(instrument)
    # Baseline Rietveld Rwp at current crystals
    base_units = [
        _eval_phase_unit_profile(
            _build_phase_cache(
                p,
                crystals[p],
                initial_crystals[p],
                x,
                instrument,
                components,
                po_axis=po_axes.get(p),
                march_r=march_r.get(p, 1.0),
                vary_cell=False,
                vary_positions=False,
                vary_u=False,
                vary_occ=False,
                vary_po=False,
            ),
            x,
            crystals[p].cell,
            instrument,
            components,
            march_r=march_r.get(p, 1.0),
            dx_free=None,
            u_isos=None,
            occupancies=None,
            recompute_po=False,
        )
        for p in phase_names
    ]
    _, _, base_calc = _solve_scales_and_bg(base_units, bg_basis, y_obs, sigma)
    base_rwp, _, _ = _fit_metrics(y_obs, base_calc, sigma, len(phase_names) + bg_basis.shape[1])

    cand_crystals: dict[str, AsymmetricCrystal] = dict(crystals)
    cand_inst = instrument
    iso_dilations: dict[str, float] = {}
    prescale_warnings: list[str] = []
    prescale_reasons: list[str] = []
    le_bail_rwp: float | None = None

    if use_prescale:
        for p in phase_names:
            c0 = crystals[p]
            scaled = _prescale_cell_isotropic(
                c0, x, y_obs, instrument, max_dilation=max_dilation
            )
            cand_crystals[p] = scaled
            iso_dilations[p] = float(scaled.cell[0] / c0.cell[0] - 1.0)

    if use_le_bail and len(phase_names) == 1:
        p = phase_names[0]
        try:
            obs_slice = PowderPattern(x, y_obs, sigma=sigma, data_category=data_category)
            lb_res = run_le_bail(
                cand_crystals[p],
                obs_slice,
                instrument,
                background_terms=min(bg_basis.shape[1], 6),
                max_iter=15,
                refine_shift=refine_shift,
                refine_profile=False,
                prescale_cell=False,
            )
            _check_structure(lb_res.crystal.snapshot_dict(), initial_snaps[p])
            cand_crystals[p] = lb_res.crystal
            cand_inst = lb_res.instrument
            le_bail_rwp = float(lb_res.rwp_percent)
        except (ValueError, RuntimeError) as exc:
            prescale_warnings.append("le_bail_prealign_failed")
            prescale_reasons.append(f"le_bail_prealign_failed: {type(exc).__name__}: {exc}")

    for p in phase_names:
        try:
            _check_structure(cand_crystals[p].snapshot_dict(), initial_snaps[p])
        except ValueError as exc:
            cand_crystals[p] = crystals[p]
            prescale_warnings.append("prescale_guard_rejected")
            prescale_reasons.append(f"prescale_guard_rejected[{p}]: {exc}")

    cand_comps = _wavelength_components(cand_inst)
    cand_units = [
        _eval_phase_unit_profile(
            _build_phase_cache(
                p,
                cand_crystals[p],
                initial_crystals[p],
                x,
                cand_inst,
                cand_comps,
                po_axis=po_axes.get(p),
                march_r=march_r.get(p, 1.0),
                vary_cell=False,
                vary_positions=False,
                vary_u=False,
                vary_occ=False,
                vary_po=False,
            ),
            x,
            cand_crystals[p].cell,
            cand_inst,
            cand_comps,
            march_r=march_r.get(p, 1.0),
            dx_free=None,
            u_isos=None,
            occupancies=None,
            recompute_po=False,
        )
        for p in phase_names
    ]
    _, _, cand_calc = _solve_scales_and_bg(cand_units, bg_basis, y_obs, sigma)
    cand_rwp, _, _ = _fit_metrics(y_obs, cand_calc, sigma, len(phase_names) + bg_basis.shape[1])

    applied = cand_rwp < base_rwp - 1e-3
    if not applied:
        cand_crystals = dict(crystals)
        cand_inst = instrument

    per_phase: dict[str, dict[str, Any]] = {}
    for p in phase_names:
        c0 = crystals[p]
        c_final = cand_crystals[p]
        scale_factor = float(c_final.cell[0] / c0.cell[0])
        entry: dict[str, Any] = {
            "dilation": float(scale_factor - 1.0),
            "scale_factor": scale_factor,
            "cell_ratios": {
                fn: float(cv / v0)
                for fn, cv, v0 in zip(
                    c0.free_cell_names(), c_final.free_cell_values(), c0.free_cell_values()
                )
            },
        }
        if use_prescale:
            entry["isotropic_dilation"] = iso_dilations[p]
        per_phase[p] = entry

    info: dict[str, Any] = {
        "applied": bool(applied),
        "isotropic_prescale": bool(use_prescale),
        "le_bail_prealign": bool(use_le_bail and len(phase_names) == 1),
        "baseline_rwp_percent": float(base_rwp),
        "candidate_rwp_percent": float(cand_rwp),
        "phases": per_phase,
        "warnings": list(dict.fromkeys(prescale_warnings)),
        "reasons": prescale_reasons,
    }
    if prescale_reasons:
        info["reason"] = "; ".join(prescale_reasons)
    if le_bail_rwp is not None:
        info["le_bail_rwp_percent"] = le_bail_rwp
    if len(phase_names) == 1:
        only = per_phase[phase_names[0]]
        info["dilation"] = only["dilation"]
        info["scale_factor"] = only["scale_factor"]
    return cand_crystals, cand_inst, info


def refine_rietveld_native(
    cif: str | Path | Sequence[str | Path] | Mapping[str, str | Path],
    pattern: str | Path | PowderPattern,
    instrument: str | Path | InstrumentParams | None = None,
    *,
    out_dir: str | Path,
    data_category: str | None = None,
    two_theta_range: Sequence[float] | None = None,
    refine_shift: bool = False,
    preferred_orientation: Mapping[str, tuple[int, int, int]] | tuple[int, int, int] | None = None,
    occupancy_site: str | Mapping[str, str] | None = None,
    cycles: int = 8,
    prescale_cell: bool = False,
    max_prescale_dilation: float = 0.03,
    le_bail_prealign: bool | None = None,
    background_degree: int = 6,
    wavelength: float | None = None,
    secondary_wavelength: float | None = None,
    secondary_ratio: float | None = None,
    polarization: float | None = None,
    azimuth_deg: float | None = None,
    rollback_on_reject: bool = False,
) -> dict:
    """Run staged multi-phase native X-ray Rietveld refinement with physical guards.

    Writes fit.tsv, refined_<phase>.cif, and summary.json into a new `out_dir`.
    Compatible with `CellEstimate.from_rietveld(report, phase_name)`.
    """
    if data_category is not None:
        validate_data_category(data_category)
    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
        raise ValueError("cycles must be a positive integer")
    if isinstance(background_degree, bool) or not isinstance(background_degree, int) or background_degree < 0:
        raise ValueError("background_degree must be a nonnegative integer")
    if not math.isfinite(max_prescale_dilation) or not 0.0 < max_prescale_dilation <= 0.05:
        raise ValueError("max_prescale_dilation must be in (0, 0.05]")
    limits: list[float] | None = None
    if two_theta_range is not None:
        limits = [float(v) for v in two_theta_range]
        if len(limits) != 2 or not 0.0 < limits[0] < limits[1] < 180.0:
            raise ValueError("Specify increasing limits in (0, 180) degrees")

    do_le_bail = bool(prescale_cell) if le_bail_prealign is None else bool(le_bail_prealign)
    cif_map = _normalize_cif_mapping(cif)
    phase_names = list(cif_map.keys())
    po_axes = _normalize_preferred_orientation(preferred_orientation, phase_names)

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    options = {
        "two_theta_range": limits,
        "refine_shift": bool(refine_shift),
        "preferred_orientation": None
        if not po_axes
        else (
            {k: [int(c) for c in v] for k, v in po_axes.items()}
            if isinstance(preferred_orientation, Mapping)
            else [int(c) for c in po_axes[phase_names[0]]]
        ),
        "occupancy_site": (
            dict(occupancy_site)
            if isinstance(occupancy_site, Mapping)
            else occupancy_site
        ),
        "cycles": cycles,
        "prescale_cell": bool(prescale_cell),
        "max_prescale_dilation": float(max_prescale_dilation),
        "le_bail_prealign": do_le_bail,
        "background_degree": background_degree,
        "rollback_on_reject": bool(rollback_on_reject),
    }
    report: dict[str, Any] = {
        "engine": "mattercu_native",
        "status": "running",
        "data_category": "unverified_prediction",
        "phases": phase_names,
        "options": options,
        "inputs": {},
        "stages": [],
        "cell_estimates": {},
        "warnings": [],
    }

    try:
        # Copy & hash CIFs
        cif_inputs_meta: dict[str, dict[str, Any]] = {}
        copied_cifs: dict[str, Path] = {}
        cif_dir = out / "inputs" / "cif"
        cif_dir.mkdir(parents=True, exist_ok=True)
        used_names: set[str] = set()
        for p in phase_names:
            src = cif_map[p]
            candidate = (
                src.name
                if src.name.casefold() not in used_names
                else f"{_safe_filename_stem(p)}_{src.name}"
            )
            fname = _allocate_unique_filename(candidate, used_names)
            dst = cif_dir / fname
            shutil.copyfile(src, dst)
            copied_cifs[p] = dst
            cif_inputs_meta[p] = {
                "file": str(dst.relative_to(out)),
                "sha256": sha256(dst.read_bytes()).hexdigest(),
            }
        report["inputs"]["cif"] = (
            cif_inputs_meta[phase_names[0]] if len(phase_names) == 1 else cif_inputs_meta
        )

        # Load pattern
        if isinstance(pattern, PowderPattern):
            if data_category is not None and data_category != pattern.data_category:
                raise ValueError("Supplied data_category conflicts with PowderPattern.data_category")
            obs = pattern
            pat_sha = _pattern_sha256(obs)
            report["inputs"]["pattern"] = {
                "file": None,
                "sha256": pat_sha,
                "data_category": obs.data_category,
            }
        else:
            pat_src = Path(pattern)
            pat_dst = out / "inputs" / "pattern" / pat_src.name
            pat_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(pat_src, pat_dst)
            obs = read_powder_data(pat_dst, data_category=data_category)
            pat_sha = sha256(pat_dst.read_bytes()).hexdigest()
            report["inputs"]["pattern"] = {
                "file": str(pat_dst.relative_to(out)),
                "sha256": pat_sha,
                "data_category": obs.data_category,
            }

        inst = _resolve_instrument(
            instrument,
            wavelength=wavelength,
            secondary_wavelength=secondary_wavelength,
            secondary_ratio=secondary_ratio,
            polarization=polarization,
            azimuth_deg=azimuth_deg,
            out=out,
            report=report,
        )
        base_zero = inst.zero_deg
        report["radiation"] = _radiation_dict(inst)
        report["instrument"] = _instrument_dict(inst)
        report["weights"] = "inverse_variance" if obs.sigma is not None else "inverse_counts"

        # Slice two-theta window
        if limits is not None:
            mask = (obs.two_theta >= limits[0]) & (obs.two_theta <= limits[1])
            if int(np.count_nonzero(mask)) < 10:
                raise ValueError("Selected two_theta_range contains fewer than 10 points")
            x = obs.two_theta[mask]
            y_obs = obs.intensity[mask]
            sigma = (
                obs.sigma[mask] if obs.sigma is not None else np.sqrt(np.maximum(y_obs, 1.0))
            )
        else:
            x = obs.two_theta
            y_obs = obs.intensity
            sigma = obs.sigma if obs.sigma is not None else np.sqrt(np.maximum(y_obs, 1.0))
        if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0):
            raise ValueError("Pattern uncertainties must be finite and positive")
        if len(x) < 2 or not np.all(np.isfinite(y_obs)):
            raise ValueError(
                "Observed pattern has zero, nonpositive, or constant signal; cannot run Rietveld refinement"
            )
        inv_sig = 1.0 / sigma
        weights = inv_sig * inv_sig
        denom_w0 = float(np.sum(weights * y_obs * y_obs))
        if (
            not math.isfinite(denom_w0)
            or denom_w0 <= 0.0
            or np.all(y_obs <= 0.0)
            or float(np.ptp(y_obs)) <= 0.0
        ):
            raise ValueError(
                "Observed pattern has zero, nonpositive, or constant signal; cannot run Rietveld refinement"
            )
        tth_lo = float(x[0])
        tth_hi = float(x[-1])
        report["limits_deg"] = [tth_lo, tth_hi]
        report["points"] = int(len(x))

        # Load asymmetric crystal models
        initial_crystals: dict[str, AsymmetricCrystal] = {}
        initial_snaps: dict[str, dict[str, Any]] = {}
        eff_bases: dict[str, tuple[np.ndarray, ...]] = {}
        for p in phase_names:
            crys = AsymmetricCrystal.from_cif(copied_cifs[p])
            cif_inputs_meta[p]["data_category"] = crys.data_category
            snap = crys.snapshot_dict()
            _check_structure(snap, snap)
            initial_crystals[p] = crys
            initial_snaps[p] = snap
            eff_bases[p] = _effective_coord_bases(crys)

        occ_targets = _normalize_occupancy_sites(occupancy_site, phase_names, initial_crystals)
        n_bg = background_degree + 1
        bg_basis = _chebyshev_basis(x, n_bg)
        chi2_bg = _background_only_chi2(y_obs, bg_basis, sigma)

        # Build stage sequence
        sequence = ["initial", "scale_background", "cell", "profile"]
        if po_axes:
            sequence.append("preferred_orientation")
        sequence.extend(["positions", "displacements"])
        if occ_targets:
            sequence.append("occupancy")

        # Mutable accepted state
        cur_crystals: dict[str, AsymmetricCrystal] = dict(initial_crystals)
        cur_inst = inst
        cur_scales = np.ones(len(phase_names), dtype=float)
        cur_bg = np.zeros(n_bg, dtype=float)
        cur_march_r: dict[str, float] = {p: 1.0 for p in po_axes}
        eff_dof_counts = {p: sum(b.shape[1] for b in eff_bases[p]) for p in phase_names}
        cur_dx_free: dict[str, np.ndarray] = {
            p: np.zeros(eff_dof_counts[p], dtype=float) for p in phase_names
        }
        cur_cell_estimates: dict[str, dict[str, Any]] = {}
        cur_cov_phys: np.ndarray | None = None
        cur_scale_indices: dict[str, int] = {}
        cur_cell_var_indices: dict[str, list[int]] = {}
        cur_occ_var_indices: dict[str, tuple[int, int]] = {}
        cur_warnings: list[str] = []
        accepted_stages: set[str] = set()
        last_rwp: float | None = None
        any_rolled_back = False
        positions_rejected = False
        po_rejected = False

        max_nfev = max(80, 35 * cycles)
        total_free_coords = sum(eff_dof_counts[p] for p in phase_names)

        for i, name in enumerate(sequence):
            stage: dict[str, Any] = {"name": name, "accepted": False}
            report["stages"].append(stage)
            bragg_failed = False
            try:
                if name == "initial":
                    y_calc, y_bg, _, init_line_tths = _eval_fresh_per_phase(
                        phase_names,
                        cur_crystals,
                        cur_scales,
                        cur_bg,
                        bg_basis,
                        x,
                        cur_inst,
                        po_axes,
                        cur_march_r,
                    )
                    _validate_contributing_profile(
                        x, cur_inst, init_line_tths, min_hg2=_MIN_HG2_DEFAULT
                    )
                    rwp, rp, gof = _fit_metrics(y_obs, y_calc, sigma, 0)
                    snaps = {p: cur_crystals[p].snapshot_dict() for p in phase_names}
                    for p in phase_names:
                        _check_structure(snaps[p], initial_snaps[p])
                    stage.update(
                        rwp_percent=rwp,
                        rp_percent=rp,
                        gof=gof,
                        scale=float(cur_scales[0]),
                        scales={p: float(cur_scales[j]) for j, p in enumerate(phase_names)},
                        structure=snaps,
                    )
                    table = np.column_stack((x, y_obs, y_calc, y_obs - y_calc, y_bg, weights))
                    stage.update(_diagnostics(table))
                    report["refined_cifs"] = _write_fit_and_cifs(out, table, cur_crystals)
                    stage["accepted"] = True
                    accepted_stages.add(name)
                    last_rwp = rwp
                    report.update(
                        last_accepted=f"{i:02d}_{name}",
                        rwp_percent=rwp,
                        rp_percent=rp,
                        gof=gof,
                    )
                    _write_summary(out, report)
                    continue

                # Optional Le Bail / isotropic dilation pre-alignment before `cell` stage
                stage_crystals = dict(cur_crystals)
                stage_inst = cur_inst
                if name == "cell" and (prescale_cell or do_le_bail):
                    stage_crystals, stage_inst, prescale_info = _prealign_before_cell(
                        phase_names,
                        stage_crystals,
                        initial_crystals,
                        initial_snaps,
                        x,
                        y_obs,
                        sigma,
                        bg_basis,
                        stage_inst,
                        po_axes,
                        cur_march_r,
                        max_dilation=max_prescale_dilation,
                        use_prescale=bool(prescale_cell),
                        use_le_bail=do_le_bail,
                        refine_shift=bool(refine_shift),
                        data_category=obs.data_category,
                    )
                    report["prescale"] = prescale_info

                vary_cell = i >= 2
                vary_profile = i >= 3
                vary_shift = vary_profile and bool(refine_shift)
                vary_po = (
                    bool(po_axes)
                    and i >= sequence.index("preferred_orientation")
                    and not po_rejected
                )
                vary_positions = (
                    (i >= sequence.index("positions"))
                    and total_free_coords > 0
                    and not positions_rejected
                )
                vary_u = name == "displacements"
                vary_occ = name == "occupancy"

                components = _wavelength_components(stage_inst)
                caches = {
                    p: _build_phase_cache(
                        p,
                        stage_crystals[p],
                        initial_crystals[p],
                        x,
                        stage_inst,
                        components,
                        po_axis=po_axes.get(p),
                        march_r=cur_march_r.get(p, 1.0),
                        vary_cell=vary_cell,
                        vary_positions=vary_positions,
                        vary_u=vary_u,
                        vary_occ=vary_occ,
                        vary_po=vary_po,
                        coord_bases_override=eff_bases[p],
                    )
                    for p in phase_names
                }

                # Refresh linear scale + background start before nonlinear stage solve
                init_units = [
                    _eval_phase_unit_profile(
                        caches[p],
                        x,
                        stage_crystals[p].cell,
                        stage_inst,
                        components,
                        march_r=cur_march_r.get(p, 1.0),
                        dx_free=cur_dx_free[p] if vary_positions else None,
                        u_isos=None,
                        occupancies=None,
                        recompute_po=vary_po,
                    )
                    for p in phase_names
                ]
                lin_scales, lin_bg, lin_calc = _solve_scales_and_bg(init_units, bg_basis, y_obs, sigma)

                scale_var_indices = {p: j for j, p in enumerate(phase_names)}
                occ_indices: dict[str, tuple[int, int]] = {}
                if name == "scale_background":
                    var_names = [f"{p}::Scale" for p in phase_names] + [
                        f"Bg::{k}" for k in range(n_bg)
                    ]
                    n_vars = len(var_names)
                    if len(x) <= n_vars:
                        raise ValueError("Insufficient observations for scale_background stage")
                    cols = [u * inv_sig for u in init_units]
                    if n_bg > 0:
                        cols.append(bg_basis * inv_sig[:, None])
                    jac_phys = np.column_stack(cols)
                    y_bg = bg_basis @ lin_bg if n_bg > 0 else np.zeros_like(y_obs)
                    y_calc = lin_calc
                    r_w = (y_calc - y_obs) * inv_sig
                    cov_phys, singular_count, strong, cov_warns = _compute_cov_from_jac(
                        jac_phys, r_w, len(x), n_vars, var_names
                    )
                    trial_crystals = stage_crystals
                    trial_inst = stage_inst
                    trial_scales = lin_scales
                    trial_bg = lin_bg
                    trial_march_r = dict(cur_march_r)
                    trial_dx = {p: arr.copy() for p, arr in cur_dx_free.items()}
                    cell_var_indices: dict[str, list[int]] = {}
                    converged = True
                    y_calc_fresh, y_bg_fresh, y_bragg_phases, stage_line_tths = _eval_fresh_per_phase(
                        phase_names,
                        trial_crystals,
                        trial_scales,
                        trial_bg,
                        bg_basis,
                        x,
                        trial_inst,
                        po_axes,
                        trial_march_r,
                    )
                    denom_cmp = max(
                        float(np.linalg.norm(y_calc_fresh)), float(np.linalg.norm(y_obs)), 1.0
                    )
                    rel_diff = float(np.linalg.norm(y_calc - y_calc_fresh)) / denom_cmp
                    if rel_diff > 1e-4:
                        raise ValueError(
                            f"Cached and fresh forward evaluations disagree (rel_diff={rel_diff:.2e}) in stage {name!r}"
                        )
                    y_calc = y_calc_fresh
                    y_bg = y_bg_fresh
                else:
                    # Pack dimensionless parameter vector u = p / param_scales
                    var_names = []
                    p0_list: list[float] = []
                    lb_list: list[float] = []
                    ub_list: list[float] = []
                    scale_factors: list[float] = []

                    # 1. Scales
                    for j, p in enumerate(phase_names):
                        s0 = max(float(lin_scales[j]), 1e-12)
                        var_names.append(f"{p}::Scale")
                        p0_list.append(1.0)
                        lb_list.append(1e-6)
                        ub_list.append(np.inf)
                        scale_factors.append(s0)

                    # 2. Background
                    bg_start_idx = len(p0_list)
                    bg_norm = max(float(np.max(np.abs(lin_bg))) if n_bg > 0 else 1.0, 1.0)
                    for k in range(n_bg):
                        var_names.append(f"Bg::{k}")
                        p0_list.append(float(lin_bg[k]) / bg_norm)
                        lb_list.append(-np.inf)
                        ub_list.append(np.inf)
                        scale_factors.append(bg_norm)

                    # 3. Free cell parameters
                    cell_var_indices = {}
                    for p in phase_names:
                        c0 = initial_crystals[p]
                        cc = stage_crystals[p]
                        fnames = cc.free_cell_names()
                        fvals = cc.free_cell_values()
                        init_fvals = c0.free_cell_values()
                        is_rhomb = (
                            cc.crystal_system.lower() == "trigonal"
                            and cc._spacegroup.ext == "R"
                        )
                        idxs: list[int] = []
                        for fname, val, val0 in zip(fnames, fvals, init_fvals):
                            idxs.append(len(p0_list))
                            var_names.append(f"{p}::cell_{fname}")
                            if fname in _LENGTH_NAMES:
                                lo_b = max(0.5, 0.85 * float(val0))
                                hi_b = 1.15 * float(val0)
                            elif is_rhomb:
                                lo_b = max(1e-4, min(10.0, 0.5 * min(float(val0), float(val))))
                                hi_b = min(
                                    119.9999,
                                    max(119.0, 0.5 * (max(float(val0), float(val)) + 120.0)),
                                )
                            else:
                                lo_b = 30.0
                                hi_b = 150.0
                            p0_list.append(float(np.clip(val, lo_b + 1e-6, hi_b - 1e-6)))
                            lb_list.append(lo_b)
                            ub_list.append(hi_b)
                            scale_factors.append(1.0)
                        cell_var_indices[p] = idxs

                    # 4. Shift & strictly-positive Bernstein TCH profile
                    shift_idx: int | None = None
                    prof_idx: int | None = None
                    stage_lo_prof, stage_hi_prof = _search_angle_limits(x, stage_inst)
                    if vary_shift:
                        stage_lo_prof = max(1e-3, stage_lo_prof - 2.0)
                        stage_hi_prof = min(179.999, stage_hi_prof + 2.0)
                    t0_stage = math.tan(math.radians(0.5 * stage_lo_prof))
                    t1_stage = math.tan(math.radians(0.5 * stage_hi_prof))
                    if vary_shift:
                        shift_idx = len(p0_list)
                        var_names.append("Inst::Zero")
                        lo_z, hi_z = base_zero - 2.0, base_zero + 2.0
                        p0_list.append(float(np.clip(stage_inst.zero_deg, lo_z + 1e-6, hi_z - 1e-6)))
                        lb_list.append(lo_z)
                        ub_list.append(hi_z)
                        scale_factors.append(1.0)
                    if vary_profile:
                        prof_idx = len(p0_list)
                        b0, delta1, b2 = _uvw_to_bernstein(
                            stage_inst.u_deg2,
                            stage_inst.v_deg2,
                            stage_inst.w_deg2,
                            t0_stage,
                            t1_stage,
                            p_deg2=stage_inst.p_deg2,
                            min_hg2=_MIN_HG2_DEFAULT,
                        )
                        b_hi = max(100.0, 2.0 * b0, 2.0 * b2)
                        delta1_hi = max(10.0, 20.0 * abs(delta1) + 1.0)
                        for pname, val, lo_b, hi_b in (
                            ("Inst::b0_hg2", b0, _MIN_HG2_DEFAULT, b_hi),
                            ("Inst::delta1_hg2", delta1, 0.0, delta1_hi),
                            ("Inst::b2_hg2", b2, _MIN_HG2_DEFAULT, b_hi),
                            ("Inst::X", stage_inst.x_deg, 0.0, 2.0),
                            ("Inst::Y", stage_inst.y_deg, 0.0, 2.0),
                        ):
                            var_names.append(pname)
                            p0_list.append(float(np.clip(val, lo_b, hi_b)))
                            lb_list.append(lo_b)
                            ub_list.append(hi_b)
                            scale_factors.append(1.0)

                    # 5. March-Dollase r
                    po_indices: dict[str, int] = {}
                    if vary_po:
                        for p in phase_names:
                            if p in po_axes:
                                po_indices[p] = len(p0_list)
                                var_names.append(f"{p}::MarchR")
                                p0_list.append(float(np.clip(cur_march_r.get(p, 1.0), 0.3, 3.0)))
                                lb_list.append(0.3)
                                ub_list.append(3.0)
                                scale_factors.append(1.0)

                    # 6. Gauge-fixed Wyckoff-projected positions (relative to initial x0)
                    pos_slices: dict[str, tuple[int, int]] = {}
                    if vary_positions:
                        for p in phase_names:
                            dof = eff_dof_counts[p]
                            if dof == 0:
                                continue
                            s_lo = len(p0_list)
                            dx0 = cur_dx_free[p]
                            for d_i in range(dof):
                                var_names.append(f"{p}::xyz_{d_i}")
                                p0_list.append(float(np.clip(dx0[d_i], -0.0999, 0.0999)))
                                lb_list.append(-0.1)
                                ub_list.append(0.1)
                                scale_factors.append(1.0)
                            pos_slices[p] = (s_lo, len(p0_list))

                    # 7. Isotropic U_iso (per site, only during `displacements`)
                    u_slices: dict[str, tuple[int, int]] = {}
                    if vary_u:
                        for p in phase_names:
                            s_lo = len(p0_list)
                            for site in stage_crystals[p].sites:
                                var_names.append(f"{p}::{site.label}::Uiso")
                                p0_list.append(float(np.clip(site.u_iso, 0.0, 0.25)))
                                lb_list.append(0.0)
                                ub_list.append(0.25)
                                scale_factors.append(1.0)
                            u_slices[p] = (s_lo, len(p0_list))

                    # 8. Target occupancy (per requested site, holding U_iso fixed)
                    if vary_occ:
                        for p, target_lbl in occ_targets.items():
                            s_idx = next(
                                idx
                                for idx, s in enumerate(stage_crystals[p].sites)
                                if s.label == target_lbl
                            )
                            site = stage_crystals[p].sites[s_idx]
                            occ_indices[p] = (len(p0_list), s_idx)
                            var_names.append(f"{p}::{target_lbl}::Occ")
                            p0_list.append(float(np.clip(site.occupancy, 1e-4, 1.0)))
                            lb_list.append(1e-4)
                            ub_list.append(1.0)
                            scale_factors.append(1.0)

                    n_vars = len(p0_list)
                    if len(x) <= n_vars:
                        raise ValueError(f"Insufficient observations for {name} stage")

                    p0 = np.asarray(p0_list, dtype=float)
                    lb = np.asarray(lb_list, dtype=float)
                    ub = np.asarray(ub_list, dtype=float)
                    pf = np.asarray(scale_factors, dtype=float)
                    n_phases = len(phase_names)

                    def _unpack_state(
                        u_vec: np.ndarray,
                    ) -> tuple[
                        np.ndarray,
                        np.ndarray,
                        dict[str, np.ndarray],
                        InstrumentParams,
                        dict[str, float],
                        dict[str, np.ndarray],
                        dict[str, np.ndarray] | None,
                        dict[str, np.ndarray] | None,
                    ]:
                        phys = u_vec * pf
                        sc = phys[:n_phases]
                        bg_c = phys[bg_start_idx : bg_start_idx + n_bg] if n_bg > 0 else np.empty(0)
                        cell_vecs: dict[str, np.ndarray] = {}
                        for p in phase_names:
                            c_free = phys[cell_var_indices[p]]
                            c_map = stage_crystals[p]._cell_map
                            cell_vecs[p] = np.array(
                                [
                                    float(c_free[idx]) if kind == "free" else float(idx)
                                    for kind, idx in c_map
                                ],
                                dtype=float,
                            )
                        z_val = float(phys[shift_idx]) if shift_idx is not None else stage_inst.zero_deg
                        if prof_idx is not None:
                            b0_v, delta1_v, b2_v, x_v, y_v = (
                                float(val) for val in phys[prof_idx : prof_idx + 5]
                            )
                            u_v, v_v, w_v = _bernstein_to_uvw(
                                b0_v,
                                delta1_v,
                                b2_v,
                                t0_stage,
                                t1_stage,
                                p_deg2=stage_inst.p_deg2,
                                min_hg2=_MIN_HG2_DEFAULT,
                            )
                        else:
                            u_v = stage_inst.u_deg2
                            v_v = stage_inst.v_deg2
                            w_v = stage_inst.w_deg2
                            x_v = stage_inst.x_deg
                            y_v = stage_inst.y_deg
                        t_inst = InstrumentParams(
                            wavelength=stage_inst.wavelength,
                            secondary_wavelength=stage_inst.secondary_wavelength,
                            secondary_ratio=stage_inst.secondary_ratio,
                            polarization=stage_inst.polarization,
                            azimuth_deg=stage_inst.azimuth_deg,
                            zero_deg=z_val,
                            u_deg2=u_v,
                            v_deg2=v_v,
                            w_deg2=w_v,
                            x_deg=x_v,
                            y_deg=y_v,
                            asym=stage_inst.asym,
                            p_deg2=stage_inst.p_deg2,
                        )
                        t_po = {
                            p: float(phys[po_indices[p]]) if p in po_indices else cur_march_r.get(p, 1.0)
                            for p in po_axes
                        }
                        t_dx = {
                            p: phys[pos_slices[p][0] : pos_slices[p][1]]
                            if p in pos_slices
                            else cur_dx_free[p]
                            for p in phase_names
                        }
                        t_u: dict[str, np.ndarray] | None = (
                            {p: phys[u_slices[p][0] : u_slices[p][1]] for p in phase_names}
                            if vary_u
                            else None
                        )
                        t_occ: dict[str, np.ndarray] | None = None
                        if vary_occ:
                            t_occ = {}
                            for p in phase_names:
                                occ_arr = caches[p].fixed_occ.copy()
                                if p in occ_indices:
                                    v_i, s_i = occ_indices[p]
                                    occ_arr[s_i] = float(phys[v_i])
                                t_occ[p] = occ_arr
                        return sc, bg_c, cell_vecs, t_inst, t_po, t_dx, t_u, t_occ

                    def _eval_y(u_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                        sc, bg_c, cell_vecs, t_inst, t_po, t_dx, t_u, t_occ = _unpack_state(u_vec)
                        y_bg_val = bg_basis @ bg_c if n_bg > 0 else np.zeros_like(x)
                        y_br = np.zeros_like(x)
                        for j, p in enumerate(phase_names):
                            p_cache, g_win = _ensure_phase_cache(
                                caches,
                                p,
                                stage_crystals[p],
                                initial_crystals[p],
                                x,
                                cell_vecs[p],
                                t_inst,
                                components,
                                po_axis=po_axes.get(p),
                                march_r=t_po.get(p, 1.0),
                                vary_cell=vary_cell,
                                vary_positions=vary_positions,
                                vary_u=vary_u,
                                vary_occ=vary_occ,
                                vary_po=vary_po,
                                coord_bases_override=eff_bases[p],
                            )
                            y_br += float(sc[j]) * _eval_phase_unit_profile(
                                p_cache,
                                x,
                                cell_vecs[p],
                                t_inst,
                                components,
                                march_r=t_po.get(p, 1.0),
                                dx_free=t_dx[p] if vary_positions else None,
                                u_isos=None if t_u is None else t_u[p],
                                occupancies=None if t_occ is None else t_occ[p],
                                recompute_po=vary_po,
                                g_window=g_win,
                            )
                        return y_br + y_bg_val, y_bg_val

                    def _residual(u_vec: np.ndarray) -> np.ndarray:
                        try:
                            yc, _ = _eval_y(u_vec)
                        except ValueError:
                            return np.full_like(y_obs, 1e6)
                        if not np.all(np.isfinite(yc)):
                            return np.full_like(y_obs, 1e6)
                        return (yc - y_obs) * inv_sig

                    def _build_trial_crystals(opt_x: np.ndarray, t_dx, t_u, t_occ):
                        built: dict[str, AsymmetricCrystal] = {}
                        for p in phase_names:
                            c_free = (opt_x * pf)[cell_var_indices[p]]
                            c_updated = stage_crystals[p].with_cell_params(c_free)
                            dx_arg = t_dx[p] if vary_positions else None
                            u_arg = None if t_u is None else t_u[p]
                            occ_arg = None if t_occ is None else t_occ[p]
                            if dx_arg is not None or u_arg is not None or occ_arg is not None:
                                base_c = AsymmetricCrystal(
                                    cell=c_updated.cell,
                                    sites=initial_crystals[p].sites,
                                    space_group_hm=c_updated.space_group_hm,
                                    space_group_number=c_updated.space_group_number,
                                    crystal_system=c_updated.crystal_system,
                                    name=c_updated.name,
                                    data_category=c_updated.data_category,
                                    _spacegroup=c_updated._spacegroup,
                                    _ops=c_updated._ops,
                                    _free_names=c_updated._free_names,
                                    _cell_map=c_updated._cell_map,
                                )
                                dx_raw = _pack_eff_to_raw_dx(
                                    initial_crystals[p], eff_bases[p], t_dx[p]
                                )
                                c_updated = base_c.with_site_updates(
                                    dx_free=dx_raw,
                                    u_isos=(
                                        [s.u_iso for s in stage_crystals[p].sites]
                                        if u_arg is None
                                        else u_arg
                                    ),
                                    occupancies=(
                                        [s.occupancy for s in stage_crystals[p].sites]
                                        if occ_arg is None
                                        else occ_arg
                                    ),
                                )
                            built[p] = c_updated
                        return built

                    opt = None
                    y_calc = np.zeros_like(y_obs)
                    y_bg = np.zeros_like(y_obs)
                    y_calc_fresh = np.zeros_like(y_obs)
                    y_bg_fresh = np.zeros_like(y_obs)
                    y_bragg_phases = []
                    stage_line_tths = []
                    trial_crystals = {}
                    trial_inst = stage_inst
                    trial_scales = lin_scales
                    trial_bg = lin_bg
                    trial_march_r = dict(cur_march_r)
                    trial_dx = {p: arr.copy() for p, arr in cur_dx_free.items()}
                    converged = False
                    rel_diff = float("inf")
                    p_start = p0
                    for attempt in range(2):
                        opt = least_squares(
                            _residual,
                            p_start,
                            bounds=(lb, ub),
                            method="trf",
                            x_scale="jac",
                            ftol=1e-8,
                            xtol=1e-8,
                            gtol=1e-8,
                            max_nfev=max_nfev,
                        )
                        converged = bool(opt.success)
                        (
                            trial_scales,
                            trial_bg,
                            _,
                            trial_inst,
                            trial_march_r,
                            trial_dx,
                            trial_u,
                            trial_occ,
                        ) = _unpack_state(opt.x)
                        y_calc, y_bg = _eval_y(opt.x)
                        trial_crystals = _build_trial_crystals(
                            opt.x, trial_dx, trial_u, trial_occ
                        )
                        y_calc_fresh, y_bg_fresh, y_bragg_phases, stage_line_tths = _eval_fresh_per_phase(
                            phase_names,
                            trial_crystals,
                            trial_scales,
                            trial_bg,
                            bg_basis,
                            x,
                            trial_inst,
                            po_axes,
                            trial_march_r,
                        )
                        denom_cmp = max(
                            float(np.linalg.norm(y_calc_fresh)),
                            float(np.linalg.norm(y_obs)),
                            1.0,
                        )
                        rel_diff = float(np.linalg.norm(y_calc - y_calc_fresh)) / denom_cmp
                        if rel_diff <= 1e-4:
                            break
                        if attempt == 0:
                            # Rebuild caches around the trial state with expanded bounds and re-run once.
                            g_t_min, g_t_max, _ = _search_g_limits(x, trial_inst)
                            for p in phase_names:
                                cur_c = caches[p]
                                exp_lo = max(1e-4, min(cur_c.g_lo_cached, g_t_min * 0.80))
                                exp_hi = max(cur_c.g_hi_cached, g_t_max * 1.25)
                                caches[p] = _build_phase_cache(
                                    p,
                                    trial_crystals[p],
                                    initial_crystals[p],
                                    x,
                                    trial_inst,
                                    components,
                                    po_axis=po_axes.get(p),
                                    march_r=trial_march_r.get(p, 1.0),
                                    vary_cell=vary_cell,
                                    vary_positions=vary_positions,
                                    vary_u=vary_u,
                                    vary_occ=vary_occ,
                                    vary_po=vary_po,
                                    coord_bases_override=eff_bases[p],
                                    g_bounds=(exp_lo, exp_hi),
                                )
                            p_start = opt.x
                        else:
                            raise ValueError(
                                f"Cached and fresh forward evaluations disagree (rel_diff={rel_diff:.2e}) in stage {name!r}"
                            )
                    assert opt is not None
                    y_calc = y_calc_fresh
                    y_bg = y_bg_fresh
                    r_w = (y_calc - y_obs) * inv_sig
                    jac_phys = opt.jac / pf[None, :]
                    cov_phys, singular_count, strong, cov_warns = _compute_cov_from_jac(
                        jac_phys, r_w, len(x), n_vars, var_names
                    )

                # Evaluate metrics, positivity, Bragg signal, and structural invariants FIRST
                rwp, rp, gof = _fit_metrics(y_obs, y_calc, sigma, n_vars)
                snaps = {p: trial_crystals[p].snapshot_dict() for p in phase_names}
                stage.update(
                    rwp_percent=rwp,
                    rp_percent=rp,
                    gof=gof,
                    scale=float(trial_scales[0]),
                    scales={p: float(trial_scales[j]) for j, p in enumerate(phase_names)},
                    converged=converged,
                    singular=singular_count,
                    variables=var_names,
                    strong_correlations=strong,
                    structure=snaps,
                )
                for p in phase_names:
                    _check_structure(snaps[p], initial_snaps[p])
                _validate_contributing_profile(
                    x, trial_inst, stage_line_tths, min_hg2=_MIN_HG2_DEFAULT
                )
                if name == "scale_background":
                    if chi2_bg <= 1e-12 * max(denom_w0, 1.0):
                        bragg_failed = True
                        raise ValueError(
                            "No statistically significant Bragg signal above background "
                            "(background-only model explains observations)"
                        )
                else:
                    chi2_fit = float(np.sum(((y_obs - y_calc) * inv_sig) ** 2))
                    delta_chi2 = chi2_bg - chi2_fit
                    n_bragg_params = max(n_vars - n_bg, 0)
                    max_bragg_snr = float(np.max((y_calc - y_bg) * inv_sig))
                    phase_snrs = [float(np.max(yb * inv_sig)) for yb in y_bragg_phases]
                    obs_bragg_channels = int(
                        np.count_nonzero(
                            ((y_obs - y_bg) * inv_sig >= 3.0)
                            & ((y_calc - y_bg) * inv_sig >= 2.0)
                        )
                    )
                    low_scale_sig = False
                    for j, p in enumerate(phase_names):
                        sc_sd = math.sqrt(
                            max(
                                float(cov_phys[scale_var_indices[p], scale_var_indices[p]]),
                                0.0,
                            )
                        )
                        if sc_sd <= 0.0 or float(trial_scales[j]) / sc_sd < 3.0:
                            low_scale_sig = True
                            break
                    if (
                        max_bragg_snr < 5.0
                        or delta_chi2 < max(25.0, 5.0 * n_bragg_params)
                        or any(psnr < 3.0 for psnr in phase_snrs)
                        or obs_bragg_channels < 2
                        or low_scale_sig
                    ):
                        bragg_failed = True
                        raise ValueError(
                            "No statistically significant Bragg signal above background "
                            f"(max_snr={max_bragg_snr:.2f}, delta_chi2={delta_chi2:.2f}, "
                            f"min_phase_snr={min(phase_snrs, default=0.0):.2f}, "
                            f"obs_bragg_channels={obs_bragg_channels})"
                        )

                if not math.isfinite(rwp) or rwp < 0.0 or not math.isfinite(gof):
                    raise ValueError("Invalid residual or goodness of fit")
                if not np.all(np.isfinite(trial_scales)) or np.any(trial_scales <= 0.0):
                    raise ValueError("Nonpositive or nonfinite phase scale")
                if not converged:
                    raise ValueError(f"Refinement stage {name!r} did not converge")
                if singular_count > 0:
                    raise ValueError(f"Normal matrix is singular in stage {name!r}")
                if last_rwp is not None and rwp > last_rwp + 0.5:
                    raise ValueError(
                        f"Rwp degraded from {last_rwp:.3f}% to {rwp:.3f}% in stage {name!r}"
                    )

                table = np.column_stack((x, y_obs, y_calc, y_obs - y_calc, y_bg, weights))
                diag = _diagnostics(table)
                stage_warnings = list(dict.fromkeys([*diag["warnings"], *cov_warns]))
                if strong:
                    stage_warnings.append("strong_parameter_correlation")
                _, _, clipped = _tch_fwhm_eta(x, trial_inst)
                if bool(np.any(clipped)):
                    stage_warnings.append("gaussian_fwhm_clipped_at_floor")
                stage.update(
                    weighted_residual_lag1=diag["weighted_residual_lag1"],
                    residual_peaks_deg=diag["residual_peaks_deg"],
                    warnings=stage_warnings,
                )

                if vary_cell:
                    stage_ests = _build_cell_estimates(
                        phase_names, trial_crystals, cov_phys, cell_var_indices, pat_sha
                    )
                    stage["cell_estimates"] = stage_ests
                    if len(phase_names) == 1:
                        stage["cell_estimate"] = stage_ests[phase_names[0]]
                    cur_cell_estimates = stage_ests

                # Commit accepted state and write outputs
                cur_crystals = trial_crystals
                cur_inst = trial_inst
                cur_scales = trial_scales
                cur_bg = trial_bg
                cur_march_r = trial_march_r
                cur_dx_free = trial_dx
                cur_cov_phys = cov_phys
                cur_scale_indices = scale_var_indices
                cur_cell_var_indices = cell_var_indices
                cur_occ_var_indices = occ_indices
                cur_warnings = stage_warnings
                last_rwp = rwp
                report["refined_cifs"] = _write_fit_and_cifs(out, table, cur_crystals)
                stage["accepted"] = True
                accepted_stages.add(name)
                report.update(
                    last_accepted=f"{i:02d}_{name}",
                    rwp_percent=rwp,
                    rp_percent=rp,
                    gof=gof,
                    instrument=_instrument_dict(cur_inst),
                )
                if po_axes:
                    report["march_r"] = {p: float(cur_march_r[p]) for p in po_axes}
                _write_summary(out, report)
            except (ValueError, RuntimeError) as exc:
                reason = f"{type(exc).__name__}: {exc}"
                stage["accepted"] = False
                stage["reason"] = reason
                if (
                    not rollback_on_reject
                    or bragg_failed
                    or name in {"scale_background", "cell", "profile"}
                ):
                    report.update(
                        status="incomplete" if report.get("last_accepted") else "failed",
                        error=reason,
                        cell_estimates={},
                    )
                    report = json.loads(json.dumps(report), parse_constant=lambda _: None)
                    _write_summary(out, report)
                    return report
                if name == "positions":
                    positions_rejected = True
                elif name == "preferred_orientation":
                    po_rejected = True
                any_rolled_back = True
                _write_summary(out, report)

        # Finalize report from last accepted state
        if cur_cell_estimates and {"scale_background", "cell", "profile"}.issubset(accepted_stages):
            wf, wfsd = _hill_howard_qpa(
                phase_names,
                cur_crystals,
                cur_scales,
                cur_cov_phys,
                scale_indices=cur_scale_indices,
                cell_var_indices=cur_cell_var_indices,
                occ_var_indices=cur_occ_var_indices,
            )
            final_warnings = list(cur_warnings)
            if any_rolled_back and "stage_rolled_back" not in final_warnings:
                final_warnings.append("stage_rolled_back")
            report.update(
                status="completed",
                cell_estimates=cur_cell_estimates,
                weight_fractions=wf,
                weight_fraction_sd=wfsd,
                weight_fraction_sd_method="full_covariance_propagation",
                densities_g_cm3={p: float(cur_crystals[p].density_g_cm3()) for p in phase_names},
                scales={p: float(cur_scales[j]) for j, p in enumerate(phase_names)},
                warnings=final_warnings,
            )
            if po_axes:
                report["march_r"] = {p: float(cur_march_r[p]) for p in po_axes}
        else:
            report.update(
                status="incomplete" if report.get("last_accepted") else "failed",
                cell_estimates={},
                error=report.get("error", "No cell stage accepted"),
            )
    except Exception as exc:  # noqa: BLE001 - preserve structured failure report
        report.update(
            status="incomplete" if report.get("last_accepted") else "failed",
            error=f"{type(exc).__name__}: {exc}",
            cell_estimates={},
        )
        if report["stages"] and not report["stages"][-1].get("accepted"):
            report["stages"][-1].setdefault("reason", report["error"])
        report = json.loads(json.dumps(report), parse_constant=lambda _: None)

    _write_summary(out, report)
    return report
