"""Flexible CSV, TSV, SECNO, and brixs RIXS spectrum loader with hygiene auditing."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import csv
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from mattercu.inference.magnon_fit import MagnonScan
from mattercu.rixs.reference_series import trace_hash
from .audit_models import (
    AuditDataset,
    DuplicateGroup,
    HygieneReport,
    LoadedSpectrum,
    _ALPHA_ALIASES,
    _DIR_ALIASES,
    _H_ALIASES,
    _INCIDENT_ALIASES,
    _INTENSITY_ALIASES,
    _K_ALIASES,
    _LOSS_EV_ALIASES,
    _LOSS_MEV_ALIASES,
    _L_ALIASES,
    _POL_ALIASES,
    _RES_EV_ALIASES,
    _RES_MEV_ALIASES,
    _SCAN_ID_ALIASES,
    _SIGMA_ALIASES,
    _TEMP_ALIASES,
    _TWOTHETA_ALIASES,
    _match_column,
    _norm_header,
    _safe_float,
)


# ---------------------------------------------------------------------------
# Flexible CSV / TSV / brixs-compatible loader & automatic hygiene checks
# ---------------------------------------------------------------------------


def _detect_delimiter(header_line: str) -> str:
    n_tab = header_line.count("\t")
    n_comma = header_line.count(",")
    n_semi = header_line.count(";")
    if n_tab > 0 and n_tab >= n_comma:
        return "\t"
    if n_semi > 0 and n_comma == 0:
        return ";"
    return ","


def _infer_subtracted(spectra: Sequence[LoadedSpectrum]) -> bool:
    """Heuristically distinguish background/elastic-subtracted vs raw RIXS spectra."""
    if not spectra:
        return True
    zero_peak_votes = 0
    floor_ratios = []
    for sp in spectra:
        x = sp.scan.loss_mev
        y = sp.scan.intensity
        res = max(sp.scan.resolution_fwhm_mev, 10.0)
        ymax = float(np.max(y))
        if ymax <= 0:
            continue
        p10 = float(np.percentile(y, 10))
        floor_ratios.append(p10 / ymax)
        near_zero = np.abs(x) <= 0.35 * res
        dip_zone = (x >= 0.40 * res) & (x <= 1.05 * res)
        if np.any(near_zero):
            y0 = float(np.max(y[near_zero]))
            if np.any(dip_zone) and y0 > 0.35 * ymax and y0 > 1.25 * float(np.min(y[dip_zone])):
                zero_peak_votes += 1
            elif x[0] >= -5.0 and y[0] > 0.75 * ymax:
                zero_peak_votes += 1
    frac_zero_peak = zero_peak_votes / max(len(spectra), 1)
    med_floor = float(np.median(floor_ratios)) if floor_ratios else 0.0
    return not (frac_zero_peak >= 0.40 or med_floor > 0.12)


def _parse_numeric_row(line: str) -> list[float] | None:
    """Parse a headerless 2- or 3-column numeric data row (whitespace or delimited)."""
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    if "\t" in s:
        raw_toks = [t.strip() for t in s.split("\t")]
    elif "," in s:
        raw_toks = [t.strip() for t in s.split(",")]
    elif ";" in s:
        raw_toks = [t.strip() for t in s.split(";")]
    else:
        raw_toks = s.split()
    while raw_toks and raw_toks[-1] == "":
        raw_toks.pop()
    if len(raw_toks) not in (2, 3):
        return None
    vals: list[float] = []
    for tok in raw_toks:
        try:
            vals.append(float(tok))
        except ValueError:
            return None
    return vals


def _parse_value_with_unit(raw: str) -> tuple[float, str]:
    """Extract leading float and lowercase unit suffix from a comment metadata value."""
    m = re.match(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\s*(.*?))?\s*$", raw)
    if not m:
        return float("nan"), ""
    return float(m.group(1)), (m.group(2) or "").strip().lower()


def _parse_comment_metadata(comment_lines: Sequence[str]) -> dict[str, str]:
    """Parse `# key: val` and `# key = val` metadata lines (e.g., native brixs Spectrum.save())."""
    meta: dict[str, str] = {}
    rx = re.compile(r"^([A-Za-z0-9_.\-\(\)\[\]]+(?:\s+[A-Za-z0-9_.\-\(\)\[\]]+){0,2})\s*[:=]\s*(.+?)\s*$")
    for ln in comment_lines:
        body = ln.lstrip()[1:].strip()
        if not body:
            continue
        m = rx.match(body)
        if not m:
            continue
        key_raw, val_raw = m.group(1).strip(), m.group(2).strip()
        nk = _norm_header(key_raw)
        if nk in ("http", "https") or val_raw.startswith("//"):
            continue
        meta[nk] = val_raw
    return meta


def _finalize_loaded_spectra(
    path: Path,
    all_spectra: list[LoadedSpectrum],
    *,
    raw_scan_count: int,
    sigma_present_count: int,
    has_explicit_l: bool,
    energy_unit_converted_from_ev: bool,
    dropped_invalid_ids: list[str],
    unsorted_grid_ids: list[str],
    extreme_negative_ids: list[str],
    inconsistent_step_ids: list[str],
    nonfinite_removed_rows: int,
    warnings: list[str],
    deduplicate: bool,
    near_dup_rtol: float,
    near_dup_x_atol: float,
    default_incident_ev: float | None,
    default_two_theta_deg: float | None,
    metadata_extra: dict[str, Any],
) -> AuditDataset:
    """Shared hygiene finalization and scale-invariant duplicate detection for all loader formats."""
    if not all_spectra:
        raise ValueError(f"No valid spectra survived hygiene filtering in {path}.")

    has_uncertainties = sigma_present_count == len(all_spectra) and sigma_present_count > 0
    if 0 < sigma_present_count < len(all_spectra):
        warnings.append(
            "Uncertainty column was only partially populated; falling back to unweighted RSS "
            "(no statistical p-values or reduced chi2 will be reported)."
        )
        all_spectra = [
            LoadedSpectrum(
                scan_id=sp.scan_id,
                scan=MagnonScan(
                    sp.scan.q_rlu,
                    sp.scan.loss_mev,
                    sp.scan.intensity,
                    sp.scan.resolution_fwhm_mev,
                    sp.scan.temperature_k,
                    sigma=None,
                ),
                h=sp.h,
                k=sp.k,
                l_rlu=sp.l_rlu,
                two_theta_deg=sp.two_theta_deg,
                alpha_deg=sp.alpha_deg,
                incident_ev=sp.incident_ev,
                polarization=sp.polarization,
                source_energy_unit=sp.source_energy_unit,
            )
            for sp in all_spectra
        ]

    if nonfinite_removed_rows > 0:
        warnings.append(f"Removed {nonfinite_removed_rows} rows containing NaN/Inf or non-positive sigma.")
    if unsorted_grid_ids:
        warnings.append(
            f"Unsorted or non-monotonic energy grids auto-sorted in {len(unsorted_grid_ids)} scan(s): "
            f"{', '.join(unsorted_grid_ids)}."
        )
    if inconsistent_step_ids:
        warnings.append(
            f"Inconsistent energy step sizes (>3x or <0.25x median step) in {len(inconsistent_step_ids)} scan(s): "
            f"{', '.join(inconsistent_step_ids)}."
        )
    if extreme_negative_ids:
        warnings.append(
            f"Extreme negative intensities (< -15% of peak) in {len(extreme_negative_ids)} scan(s): "
            f"{', '.join(extreme_negative_ids)}."
        )

    # Scale-invariant exact and near-exact duplicate detection across distinct scan IDs.
    n_all = len(all_spectra)
    hashes = [trace_hash(sp.scan.loss_mev, sp.scan.intensity) for sp in all_spectra]
    parent = list(range(n_all))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    pair_diffs: dict[tuple[int, int], tuple[float, float]] = {}
    for i in range(n_all):
        xi, yi = all_spectra[i].scan.loss_mev, all_spectra[i].scan.intensity
        yi_scale = max(float(np.max(np.abs(yi))), 1e-30)
        for j in range(i + 1, n_all):
            xj, yj = all_spectra[j].scan.loss_mev, all_spectra[j].scan.intensity
            if hashes[i] == hashes[j]:
                union(i, j)
                pair_diffs[(i, j)] = (0.0, 0.0)
            elif xi.shape == xj.shape:
                dx_max = float(np.max(np.abs(xi - xj)))
                dy_max = float(np.max(np.abs(yi - yj)))
                yj_scale = max(float(np.max(np.abs(yj))), 1e-30)
                scale = max(yi_scale, yj_scale)
                if dx_max <= near_dup_x_atol and dy_max <= near_dup_rtol * scale:
                    union(i, j)
                    pair_diffs[(i, j)] = (dx_max, dy_max)

    comp_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_all):
        comp_map[find(idx)].append(idx)

    duplicate_groups: list[DuplicateGroup] = []
    dropped_duplicate_ids: list[str] = []
    dropped_set: set[str] = set()

    for idxs in comp_map.values():
        if len(idxs) < 2:
            continue
        ids = [all_spectra[i].scan_id for i in idxs]
        qs = [[all_spectra[i].h, all_spectra[i].k, all_spectra[i].l_rlu] for i in idxs]
        q_arr = np.asarray(qs, dtype=float)
        conflicting_q = bool(np.max(np.ptp(q_arr, axis=0)) > 1e-4)
        dx_m = 0.0
        dy_m = 0.0
        for a_pos in range(len(idxs)):
            for b_pos in range(a_pos + 1, len(idxs)):
                key = (idxs[a_pos], idxs[b_pos])
                if key in pair_diffs:
                    dx_m = max(dx_m, pair_diffs[key][0])
                    dy_m = max(dy_m, pair_diffs[key][1])
        if conflicting_q:
            to_drop = list(ids) if deduplicate else []
            reason = "duplicate_trace_conflicting_momentum"
            action_note = (
                f"quarantined all {len(ids)} scans ({', '.join(ids)})"
                if deduplicate
                else f"flagged all {len(ids)} scans (kept due to deduplicate=False)"
            )
        else:
            to_drop = list(ids[1:]) if deduplicate else []
            reason = "duplicate_trace_same_momentum"
            action_note = (
                f"kept {ids[0]}, dropped {', '.join(ids[1:])}"
                if deduplicate
                else f"flagged duplicates ({', '.join(ids)})"
            )
        duplicate_groups.append(
            DuplicateGroup(
                scan_ids=ids,
                q_list=qs,
                conflicting_q=conflicting_q,
                max_abs_diff_x=dx_m,
                max_abs_diff_y=dy_m,
                dropped_ids=to_drop,
                reason=reason,
            )
        )
        for d_id in to_drop:
            dropped_duplicate_ids.append(d_id)
            dropped_set.add(d_id)
        warnings.append(
            f"Duplicate spectra detected across distinct scan IDs ({', '.join(ids)}; "
            f"max|ΔE|={dx_m:.2e} meV, max|ΔI|={dy_m:.2e}): {action_note}."
        )

    clean_spectra = [sp for sp in all_spectra if sp.scan_id not in dropped_set]
    if not clean_spectra:
        raise ValueError("All spectra were excluded by hygiene/deduplication checks.")

    inferred_subtracted = _infer_subtracted(clean_spectra)

    hygiene = HygieneReport(
        raw_scan_count=raw_scan_count,
        clean_scan_count=len(clean_spectra),
        has_uncertainties=has_uncertainties,
        has_explicit_l=has_explicit_l,
        inferred_subtracted=inferred_subtracted,
        energy_unit_converted_from_ev=energy_unit_converted_from_ev,
        duplicate_groups=duplicate_groups,
        dropped_duplicate_ids=dropped_duplicate_ids,
        dropped_invalid_ids=dropped_invalid_ids,
        unsorted_grid_ids=unsorted_grid_ids,
        nonfinite_removed_rows=nonfinite_removed_rows,
        extreme_negative_ids=extreme_negative_ids,
        inconsistent_step_ids=inconsistent_step_ids,
        goldstone_excluded_ids=[],
        warnings=warnings,
    )

    tth_vals = [sp.two_theta_deg for sp in clean_spectra if sp.two_theta_deg is not None]
    inc_vals = [sp.incident_ev for sp in clean_spectra if sp.incident_ev is not None]
    metadata = {
        "source_path": str(path),
        **metadata_extra,
        "temperature_k": float(np.median([sp.scan.temperature_k for sp in clean_spectra])),
        "resolution_mev": float(np.median([sp.scan.resolution_fwhm_mev for sp in clean_spectra])),
        "incident_ev": float(np.median(inc_vals)) if inc_vals else default_incident_ev,
        "two_theta_deg": float(np.median(tth_vals)) if tth_vals else default_two_theta_deg,
        "polarization": clean_spectra[0].polarization,
    }
    return AuditDataset(
        spectra=clean_spectra,
        all_spectra=all_spectra,
        hygiene=hygiene,
        metadata=metadata,
    )


def _load_headerless_brixs_spectra(
    path: Path,
    raw_lines: Sequence[str],
    *,
    deduplicate: bool,
    near_dup_rtol: float,
    near_dup_x_atol: float,
    default_temperature_k: float,
    default_resolution_mev: float,
    default_incident_ev: float | None,
    default_two_theta_deg: float | None,
    default_polarization: str,
    default_l_rlu: float,
    default_h_rlu: float = 0.0,
    default_k_rlu: float = 0.0,
) -> AuditDataset:
    """Load native headerless 2- or 3-column `#`-commented brixs Spectrum.save() files."""
    blocks: list[tuple[list[str], list[list[float]]]] = []
    cur_comments: list[str] = []
    cur_rows: list[list[float]] = []
    nonfinite_removed_rows = 0

    for ln in raw_lines:
        stripped = ln.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            if cur_rows:
                blocks.append((cur_comments, cur_rows))
                cur_comments = []
                cur_rows = []
            cur_comments.append(ln)
            continue
        parsed = _parse_numeric_row(ln)
        if parsed is None:
            nonfinite_removed_rows += 1
            continue
        cur_rows.append(parsed)
    if cur_rows:
        blocks.append((cur_comments, cur_rows))

    if not blocks:
        raise ValueError(f"No valid numeric spectrum rows found in {path}.")

    warnings: list[str] = []
    dropped_invalid_ids: list[str] = []
    unsorted_grid_ids: list[str] = []
    extreme_negative_ids: list[str] = []
    inconsistent_step_ids: list[str] = []
    all_spectra: list[LoadedSpectrum] = []
    sigma_present_count = 0
    any_ev_converted = False
    any_explicit_l = False
    used_sids: set[str] = set()

    def _pick_meta(meta: dict[str, str], keys: Sequence[str]) -> tuple[str | None, str | None]:
        for k in keys:
            if k in meta:
                return k, meta[k]
        return None, None

    for b_idx, (c_lines, num_rows) in enumerate(blocks):
        meta = _parse_comment_metadata(c_lines)
        _, sid_raw = _pick_meta(meta, ("scan_id", "id", "spectrum", "spectrum_id", "name", "label", "title"))
        base_sid = sid_raw.strip() if sid_raw else (path.stem if len(blocks) == 1 else f"{path.stem}_{b_idx + 1}")
        sid = base_sid
        suffix = 2
        while sid in used_sids:
            sid = f"{base_sid}_{suffix}"
            suffix += 1
        used_sids.add(sid)

        # Units (meV vs eV)
        _, unit_raw = _pick_meta(meta, ("units", "unit", "x_units", "x_unit", "energy_units", "energy_unit"))
        unit_str = (unit_raw or "").strip().lower()
        explicit_ev = bool(unit_str and "ev" in unit_str and "mev" not in unit_str)
        explicit_mev = bool(unit_str and "mev" in unit_str)

        raw_x = [r[0] for r in num_rows if math.isfinite(r[0])]
        inferred_ev = False
        if not explicit_ev and not explicit_mev and raw_x:
            max_abs_x = max(abs(v) for v in raw_x)
            if 0.0 < max_abs_x <= 5.0:
                inferred_ev = True
        is_ev = explicit_ev or inferred_ev
        energy_scale = 1000.0 if is_ev else 1.0
        if is_ev:
            any_ev_converted = True
            if explicit_ev:
                warnings.append(f"{sid}: converted headerless brixs energy axis from eV to meV (units='{unit_raw}').")
            else:
                warnings.append(f"{sid}: auto-converted headerless brixs energy axis from eV to meV (×1000).")

        # Momentum H, K, L
        _, h_raw = _pick_meta(meta, (*_H_ALIASES, "qh_rlu"))
        _, k_raw = _pick_meta(meta, (*_K_ALIASES, "qk_rlu"))
        _, l_raw = _pick_meta(meta, (*_L_ALIASES, "ql_rlu"))
        _, dir_raw = _pick_meta(meta, _DIR_ALIASES)

        h_val = _parse_value_with_unit(h_raw)[0] if h_raw is not None else float(default_h_rlu)
        if k_raw is not None:
            k_val = _parse_value_with_unit(k_raw)[0]
        elif dir_raw is not None:
            d_str = dir_raw.strip().lower().replace(" ", "")
            if d_str in ("h0", "(h,0)", "h,0", "100", "x"):
                k_val = 0.0
            elif d_str in ("hh", "(h,h)", "h,h", "110", "m"):
                k_val = h_val
            elif d_str in ("0k", "(0,k)", "0,k", "0h", "(0,h)"):
                k_val = h_val
                h_val = 0.0
            else:
                k_val = float(default_k_rlu)
        else:
            k_val = float(default_k_rlu)

        if l_raw is not None:
            l_val = _parse_value_with_unit(l_raw)[0]
            any_explicit_l = True
        else:
            l_val = float(default_l_rlu)

        if not np.isfinite([h_val, k_val, l_val]).all():
            dropped_invalid_ids.append(sid)
            warnings.append(f"{sid}: non-finite momentum coordinates (H, K, L) in comment metadata; scan excluded.")
            continue

        # Temperature
        _, t_raw = _pick_meta(meta, ("t", *_TEMP_ALIASES))
        temp_k = _parse_value_with_unit(t_raw)[0] if t_raw is not None else float(default_temperature_k)
        if not (math.isfinite(temp_k) and temp_k >= 0):
            temp_k = float(default_temperature_k)

        # Resolution
        res_key, res_raw = _pick_meta(
            meta,
            (*_RES_MEV_ALIASES, *_RES_EV_ALIASES, "resolution", "res", "fwhm", "resolution_fwhm"),
        )
        if res_raw is not None:
            res_num, res_unit = _parse_value_with_unit(res_raw)
            if math.isfinite(res_num) and res_num > 0:
                if (res_key in _RES_EV_ALIASES) or (res_unit and "ev" in res_unit and "mev" not in res_unit):
                    res_mev = res_num * 1000.0
                elif (res_key in _RES_MEV_ALIASES) or (res_unit and "mev" in res_unit):
                    res_mev = res_num
                elif is_ev and res_num < 2.0:
                    res_mev = res_num * 1000.0
                else:
                    res_mev = res_num
            else:
                res_mev = float(default_resolution_mev)
        else:
            res_mev = float(default_resolution_mev)

        # Optional beamline metadata
        _, inc_raw = _pick_meta(meta, (*_INCIDENT_ALIASES, "e_in", "ein", "energy", "photon_energy", "omega_in"))
        inc_ev = _parse_value_with_unit(inc_raw)[0] if inc_raw is not None else default_incident_ev
        if inc_ev is not None and not (math.isfinite(inc_ev) and inc_ev > 1.0):
            inc_ev = default_incident_ev

        _, tth_raw = _pick_meta(meta, (*_TWOTHETA_ALIASES, "tth"))
        tth_deg = _parse_value_with_unit(tth_raw)[0] if tth_raw is not None else default_two_theta_deg
        if tth_deg is not None and not (math.isfinite(tth_deg) and 0 < tth_deg <= 180):
            tth_deg = default_two_theta_deg

        _, alpha_raw = _pick_meta(meta, (*_ALPHA_ALIASES, "theta", "th"))
        alpha_deg = _parse_value_with_unit(alpha_raw)[0] if alpha_raw is not None else None
        if alpha_deg is not None and not math.isfinite(alpha_deg):
            alpha_deg = None

        _, pol_raw = _pick_meta(meta, _POL_ALIASES)
        pol = pol_raw.strip() if pol_raw and pol_raw.strip() else default_polarization

        xs: list[float] = []
        ys: list[float] = []
        ss: list[float] = []
        has_3col = all(len(r) == 3 for r in num_rows)
        for r in num_rows:
            xv = r[0] * energy_scale
            yv = r[1]
            if not (math.isfinite(xv) and math.isfinite(yv)):
                nonfinite_removed_rows += 1
                continue
            if has_3col:
                sv = r[2]
                if not (math.isfinite(sv) and sv > 0):
                    nonfinite_removed_rows += 1
                    continue
                ss.append(sv)
            xs.append(xv)
            ys.append(yv)

        if len(xs) < 6:
            dropped_invalid_ids.append(sid)
            warnings.append(f"{sid}: fewer than 6 finite energy bins ({len(xs)}); scan excluded.")
            continue

        x_arr = np.asarray(xs, dtype=float)
        y_arr = np.asarray(ys, dtype=float)
        s_arr = np.asarray(ss, dtype=float) if (has_3col and len(ss) == len(xs)) else None

        if np.any(np.diff(x_arr) <= 0):
            unsorted_grid_ids.append(sid)
            order = np.argsort(x_arr, kind="mergesort")
            x_arr = x_arr[order]
            y_arr = y_arr[order]
            if s_arr is not None:
                s_arr = s_arr[order]
            if np.any(np.diff(x_arr) == 0):
                ux, inv = np.unique(x_arr, return_inverse=True)
                counts = np.bincount(inv)
                y_arr = np.bincount(inv, weights=y_arr) / counts
                if s_arr is not None:
                    s_arr = np.sqrt(np.bincount(inv, weights=s_arr**2)) / counts
                x_arr = ux
            if len(x_arr) < 6:
                dropped_invalid_ids.append(sid)
                warnings.append(f"{sid}: too few unique energy bins after sorting; scan excluded.")
                continue

        dx = np.diff(x_arr)
        med_dx = float(np.median(dx))
        if med_dx > 0 and (float(np.max(dx)) / med_dx > 3.0 or float(np.min(dx)) / med_dx < 0.25):
            inconsistent_step_ids.append(sid)

        ymax = float(np.max(y_arr))
        ymin = float(np.min(y_arr))
        if ymax <= 0 or ymin < -0.15 * ymax:
            extreme_negative_ids.append(sid)

        if s_arr is not None:
            sigma_present_count += 1

        scan = MagnonScan(
            q_rlu=(float(h_val), float(k_val), float(l_val)),
            loss_mev=x_arr,
            intensity=y_arr,
            resolution_fwhm_mev=float(res_mev),
            temperature_k=float(temp_k),
            sigma=s_arr,
        )
        all_spectra.append(
            LoadedSpectrum(
                scan_id=sid,
                scan=scan,
                h=float(h_val),
                k=float(k_val),
                l_rlu=float(l_val),
                two_theta_deg=None if tth_deg is None else float(tth_deg),
                alpha_deg=None if alpha_deg is None else float(alpha_deg),
                incident_ev=None if inc_ev is None else float(inc_ev),
                polarization=pol,
                source_energy_unit="ev" if is_ev else "mev",
            )
        )

    return _finalize_loaded_spectra(
        path,
        all_spectra,
        raw_scan_count=len(blocks),
        sigma_present_count=sigma_present_count,
        has_explicit_l=any_explicit_l,
        energy_unit_converted_from_ev=any_ev_converted,
        dropped_invalid_ids=dropped_invalid_ids,
        unsorted_grid_ids=unsorted_grid_ids,
        extreme_negative_ids=extreme_negative_ids,
        inconsistent_step_ids=inconsistent_step_ids,
        nonfinite_removed_rows=nonfinite_removed_rows,
        warnings=warnings,
        deduplicate=deduplicate,
        near_dup_rtol=near_dup_rtol,
        near_dup_x_atol=near_dup_x_atol,
        default_incident_ev=default_incident_ev,
        default_two_theta_deg=default_two_theta_deg,
        metadata_extra={
            "format": "brixs_headerless",
            "delimiter": "whitespace_or_delimited",
            "column_mapping": {"loss": "col_0", "intensity": "col_1"},
        },
    )


def load_audit_spectra(
    source: str | Path,
    *,
    deduplicate: bool = True,
    near_dup_rtol: float = 1e-4,
    near_dup_x_atol: float = 1e-3,
    default_temperature_k: float = 30.0,
    default_resolution_mev: float = 67.0,
    default_incident_ev: float | None = None,
    default_two_theta_deg: float | None = None,
    default_polarization: str = "pi",
    default_l_rlu: float = 0.0,
    default_h_rlu: float = 0.0,
    default_k_rlu: float = 0.0,
) -> AuditDataset:
    """Load calibrated 1D magnetic RIXS spectra from MatterCU, benchmark, or brixs CSV/TSV/text files.

    Supports flexible column aliasing, native headerless 2-column `#`-commented
    `brixs` `Spectrum.save()` files, automatic eV -> meV conversion,
    scale-invariant exact/near-exact duplicate trace detection across scan IDs,
    full-condition grouping when `scan_id` is absent, and data hygiene
    diagnostics without fabricating missing uncertainties.
    """
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"RIXS spectra file not found: {path}")

    raw_lines = path.read_text(encoding="utf-8-sig").splitlines()
    data_lines = [ln for ln in raw_lines if ln.strip() and not ln.lstrip().startswith("#")]
    if len(data_lines) < 2:
        raise ValueError(f"No data rows found in {path}.")

    # Native headerless 2-column (or 3-column) `#`-commented brixs Spectrum.save() format:
    # if the first non-comment row parses cleanly as 2 or 3 numbers, never mistake it for a header.
    first_numeric = _parse_numeric_row(data_lines[0])
    if first_numeric is not None:
        return _load_headerless_brixs_spectra(
            path,
            raw_lines,
            deduplicate=deduplicate,
            near_dup_rtol=near_dup_rtol,
            near_dup_x_atol=near_dup_x_atol,
            default_temperature_k=default_temperature_k,
            default_resolution_mev=default_resolution_mev,
            default_incident_ev=default_incident_ev,
            default_two_theta_deg=default_two_theta_deg,
            default_polarization=default_polarization,
            default_l_rlu=default_l_rlu,
            default_h_rlu=default_h_rlu,
            default_k_rlu=default_k_rlu,
        )

    delimiter = _detect_delimiter(data_lines[0])
    reader = csv.DictReader(data_lines, delimiter=delimiter)
    fieldnames = [f for f in (reader.fieldnames or []) if f is not None]
    if not fieldnames:
        raise ValueError(f"Missing header row in {path}.")

    norm_to_orig: dict[str, str] = {}
    for col in fieldnames:
        nk = _norm_header(col)
        if nk not in norm_to_orig:
            norm_to_orig[nk] = col

    used: set[str] = set()
    scan_id_col = _match_column(norm_to_orig, _SCAN_ID_ALIASES, exclude=used)
    if scan_id_col:
        used.add(scan_id_col)

    loss_mev_col = _match_column(norm_to_orig, _LOSS_MEV_ALIASES, exclude=used)
    loss_ev_col = None
    if loss_mev_col:
        used.add(loss_mev_col)
    else:
        loss_ev_col = _match_column(norm_to_orig, _LOSS_EV_ALIASES, exclude=used)
        if loss_ev_col:
            used.add(loss_ev_col)
    if not loss_mev_col and not loss_ev_col:
        raise ValueError(
            f"Could not find energy-loss column in {fieldnames}. "
            "Expected e.g. loss_mev, energy_loss_mev, eloss_mev, loss_ev, or energy_loss_ev."
        )

    intensity_col = _match_column(norm_to_orig, _INTENSITY_ALIASES, exclude=used)
    if not intensity_col:
        raise ValueError(
            f"Could not find intensity column in {fieldnames}. "
            "Expected e.g. intensity, intensity_au, counts, or y."
        )
    used.add(intensity_col)

    sigma_col = _match_column(norm_to_orig, _SIGMA_ALIASES, exclude=used)
    if sigma_col:
        used.add(sigma_col)

    h_col = _match_column(norm_to_orig, _H_ALIASES, pattern=r"^h_.+_rlu$", exclude=used)
    if h_col:
        used.add(h_col)
    k_col = _match_column(norm_to_orig, _K_ALIASES, pattern=r"^k_.+_rlu$", exclude=used)
    if k_col:
        used.add(k_col)
    l_col = _match_column(norm_to_orig, _L_ALIASES, pattern=r"^l_.+_rlu$", exclude=used)
    if l_col:
        used.add(l_col)
    dir_col = _match_column(norm_to_orig, _DIR_ALIASES, exclude=used)
    if dir_col:
        used.add(dir_col)

    if not h_col:
        raise ValueError(
            f"Could not find momentum H column in {fieldnames}. Expected H, h_rlu, or h_*_rlu."
        )
    if not k_col and not dir_col:
        raise ValueError(
            f"Could not find momentum K or direction column in {fieldnames}. "
            "Provide K (e.g. K, k_rlu) or direction (e.g. h0 / hh)."
        )

    temp_col = _match_column(norm_to_orig, _TEMP_ALIASES, exclude=used)
    if temp_col:
        used.add(temp_col)
    res_mev_col = _match_column(norm_to_orig, _RES_MEV_ALIASES, exclude=used)
    res_ev_col = None
    if res_mev_col:
        used.add(res_mev_col)
    else:
        res_ev_col = _match_column(norm_to_orig, _RES_EV_ALIASES, exclude=used)
        if res_ev_col:
            used.add(res_ev_col)
    inc_col = _match_column(norm_to_orig, _INCIDENT_ALIASES, exclude=used)
    if inc_col:
        used.add(inc_col)
    tth_col = _match_column(norm_to_orig, _TWOTHETA_ALIASES, exclude=used)
    if tth_col:
        used.add(tth_col)
    alpha_col = _match_column(norm_to_orig, _ALPHA_ALIASES, exclude=used)
    if alpha_col:
        used.add(alpha_col)
    pol_col = _match_column(norm_to_orig, _POL_ALIASES, exclude=used)
    if pol_col:
        used.add(pol_col)

    energy_scale = 1000.0 if loss_ev_col is not None else 1.0
    loss_col = loss_ev_col if loss_ev_col is not None else loss_mev_col
    assert loss_col is not None

    def _round_or_raw(raw_str: str, ndigits: int) -> Any:
        v = _safe_float(raw_str)
        return round(v, ndigits) if math.isfinite(v) else raw_str

    # Group rows by explicit scan_id, or by full distinguishing experimental condition tuple.
    grouped_rows: dict[Any, list[dict[str, str]]] = {}
    key_to_sid: dict[Any, str] = {}
    used_sids: set[str] = set()

    for row in reader:
        if row is None or None in row:
            continue
        if scan_id_col:
            sid_val = (row.get(scan_id_col) or "").strip()
            if not sid_val:
                continue
            gkey: Any = sid_val
            if gkey not in key_to_sid:
                key_to_sid[gkey] = sid_val
                used_sids.add(sid_val)
        else:
            d_raw = (row.get(dir_col) or "").strip().lower() if dir_col else ""
            h_raw = (row.get(h_col) or "").strip()
            k_raw = (row.get(k_col) or "").strip() if k_col else ""
            l_raw = (row.get(l_col) or "").strip() if l_col else ""
            tth_raw = (row.get(tth_col) or "").strip() if tth_col else ""
            inc_raw = (row.get(inc_col) or "").strip() if inc_col else ""
            pol_raw = (row.get(pol_col) or "").strip().lower() if pol_col else ""
            temp_raw = (row.get(temp_col) or "").strip() if temp_col else ""
            alpha_raw = (row.get(alpha_col) or "").strip() if alpha_col else ""

            h_k = _round_or_raw(h_raw, 5)
            if k_col:
                k_k = _round_or_raw(k_raw, 5)
            else:
                k_k = ""
            l_k = _round_or_raw(l_raw, 5) if l_col else ""
            tth_k = _round_or_raw(tth_raw, 4) if tth_col else ""
            inc_k = _round_or_raw(inc_raw, 4) if inc_col else ""
            temp_k_key = _round_or_raw(temp_raw, 3) if temp_col else ""
            alpha_k = _round_or_raw(alpha_raw, 4) if alpha_col else ""

            gkey = (d_raw, h_k, k_k, l_k, tth_k, inc_k, pol_raw, temp_k_key, alpha_k)
            if gkey not in key_to_sid:
                if dir_col:
                    base_sid = f"{d_raw}_{h_raw}"
                    if k_col and k_raw:
                        base_sid += f"_K{k_raw}"
                else:
                    base_sid = f"q_{h_raw}_{k_raw if k_col else '0'}"
                if l_col and l_raw:
                    base_sid += f"_L{l_raw}" if dir_col else f"_{l_raw}"
                if tth_col and tth_raw:
                    base_sid += f"_2th{tth_raw}"
                if inc_col and inc_raw:
                    base_sid += f"_E{inc_raw}"
                if pol_col and pol_raw:
                    base_sid += f"_{pol_raw}"
                if temp_col and temp_raw:
                    base_sid += f"_T{temp_raw}"
                if alpha_col and alpha_raw:
                    base_sid += f"_a{alpha_raw}"
                if not base_sid.strip("_"):
                    continue
                cand_sid = base_sid
                suf = 2
                while cand_sid in used_sids:
                    cand_sid = f"{base_sid}_{suf}"
                    suf += 1
                key_to_sid[gkey] = cand_sid
                used_sids.add(cand_sid)
        grouped_rows.setdefault(gkey, []).append(row)

    grouped: dict[str, list[dict[str, str]]] = {
        key_to_sid[k]: v for k, v in grouped_rows.items()
    }

    if not grouped:
        raise ValueError(f"No valid scan groups found in {path}.")

    warnings: list[str] = []
    if loss_ev_col is not None:
        warnings.append(f"Auto-converted energy loss column '{loss_ev_col}' from eV to meV (×1000).")

    dropped_invalid_ids: list[str] = []
    unsorted_grid_ids: list[str] = []
    extreme_negative_ids: list[str] = []
    inconsistent_step_ids: list[str] = []
    nonfinite_removed_rows = 0

    all_spectra: list[LoadedSpectrum] = []
    sigma_present_count = 0

    for sid, rows in grouped.items():
        first = rows[0]
        h_val = _safe_float(first.get(h_col))
        if k_col:
            k_val = _safe_float(first.get(k_col))
        else:
            d_str = (first.get(dir_col) or "").strip().lower().replace(" ", "")
            if d_str in ("h0", "(h,0)", "h,0", "100", "x"):
                k_val = 0.0
            elif d_str in ("hh", "(h,h)", "h,h", "110", "m"):
                k_val = h_val
            elif d_str in ("0k", "(0,k)", "0,k", "0h", "(0,h)"):
                k_val = h_val
                h_val = 0.0
            else:
                dropped_invalid_ids.append(sid)
                warnings.append(f"{sid}: unrecognized direction '{first.get(dir_col)}'; scan excluded.")
                continue

        l_val = _safe_float(first.get(l_col)) if l_col else float(default_l_rlu)
        if not np.isfinite([h_val, k_val, l_val]).all():
            dropped_invalid_ids.append(sid)
            warnings.append(f"{sid}: non-finite momentum coordinates (H, K, L); scan excluded.")
            continue

        xs: list[float] = []
        ys: list[float] = []
        ss: list[float] = []
        scan_has_sigma = sigma_col is not None
        for r in rows:
            xv = _safe_float(r.get(loss_col)) * energy_scale
            yv = _safe_float(r.get(intensity_col))
            if not (math.isfinite(xv) and math.isfinite(yv)):
                nonfinite_removed_rows += 1
                continue
            if scan_has_sigma and sigma_col is not None:
                sv_raw = (r.get(sigma_col) or "").strip()
                if not sv_raw:
                    scan_has_sigma = False
                else:
                    sv = _safe_float(sv_raw)
                    if not (math.isfinite(sv) and sv > 0):
                        nonfinite_removed_rows += 1
                        continue
                    ss.append(sv)
            xs.append(xv)
            ys.append(yv)

        if len(xs) < 6:
            dropped_invalid_ids.append(sid)
            warnings.append(f"{sid}: fewer than 6 finite energy bins ({len(xs)}); scan excluded.")
            continue

        x_arr = np.asarray(xs, dtype=float)
        y_arr = np.asarray(ys, dtype=float)
        s_arr = np.asarray(ss, dtype=float) if (scan_has_sigma and len(ss) == len(xs)) else None

        if np.any(np.diff(x_arr) <= 0):
            unsorted_grid_ids.append(sid)
            order = np.argsort(x_arr, kind="mergesort")
            x_arr = x_arr[order]
            y_arr = y_arr[order]
            if s_arr is not None:
                s_arr = s_arr[order]
            # Merge any duplicate energy bins cleanly.
            if np.any(np.diff(x_arr) == 0):
                ux, inv = np.unique(x_arr, return_inverse=True)
                counts = np.bincount(inv)
                y_arr = np.bincount(inv, weights=y_arr) / counts
                if s_arr is not None:
                    s_arr = np.sqrt(np.bincount(inv, weights=s_arr**2)) / counts
                x_arr = ux
            if len(x_arr) < 6:
                dropped_invalid_ids.append(sid)
                warnings.append(f"{sid}: too few unique energy bins after sorting; scan excluded.")
                continue

        dx = np.diff(x_arr)
        med_dx = float(np.median(dx))
        if med_dx > 0 and (float(np.max(dx)) / med_dx > 3.0 or float(np.min(dx)) / med_dx < 0.25):
            inconsistent_step_ids.append(sid)

        ymax = float(np.max(y_arr))
        ymin = float(np.min(y_arr))
        if ymax <= 0 or ymin < -0.15 * ymax:
            extreme_negative_ids.append(sid)

        temp_k = _safe_float(first.get(temp_col)) if temp_col else float(default_temperature_k)
        if not (math.isfinite(temp_k) and temp_k >= 0):
            temp_k = float(default_temperature_k)
        if res_mev_col:
            res_mev = _safe_float(first.get(res_mev_col))
        elif res_ev_col:
            res_mev = _safe_float(first.get(res_ev_col)) * 1000.0
        else:
            res_mev = float(default_resolution_mev)
        if not (math.isfinite(res_mev) and res_mev > 0):
            res_mev = float(default_resolution_mev)

        inc_ev = _safe_float(first.get(inc_col)) if inc_col else default_incident_ev
        if inc_ev is not None and not (math.isfinite(inc_ev) and inc_ev > 1.0):
            inc_ev = default_incident_ev
        tth_deg = _safe_float(first.get(tth_col)) if tth_col else default_two_theta_deg
        if tth_deg is not None and not (math.isfinite(tth_deg) and 0 < tth_deg <= 180):
            tth_deg = default_two_theta_deg
        alpha_deg = _safe_float(first.get(alpha_col)) if alpha_col else None
        if alpha_deg is not None and not math.isfinite(alpha_deg):
            alpha_deg = None
        pol = (first.get(pol_col) or "").strip() if pol_col else default_polarization
        if not pol:
            pol = default_polarization

        if s_arr is not None:
            sigma_present_count += 1

        scan = MagnonScan(
            q_rlu=(float(h_val), float(k_val), float(l_val)),
            loss_mev=x_arr,
            intensity=y_arr,
            resolution_fwhm_mev=float(res_mev),
            temperature_k=float(temp_k),
            sigma=s_arr,
        )
        all_spectra.append(
            LoadedSpectrum(
                scan_id=sid,
                scan=scan,
                h=float(h_val),
                k=float(k_val),
                l_rlu=float(l_val),
                two_theta_deg=None if tth_deg is None else float(tth_deg),
                alpha_deg=None if alpha_deg is None else float(alpha_deg),
                incident_ev=None if inc_ev is None else float(inc_ev),
                polarization=pol,
                source_energy_unit="ev" if loss_ev_col is not None else "mev",
            )
        )

    return _finalize_loaded_spectra(
        path,
        all_spectra,
        raw_scan_count=len(grouped),
        sigma_present_count=sigma_present_count,
        has_explicit_l=bool(l_col is not None),
        energy_unit_converted_from_ev=loss_ev_col is not None,
        dropped_invalid_ids=dropped_invalid_ids,
        unsorted_grid_ids=unsorted_grid_ids,
        extreme_negative_ids=extreme_negative_ids,
        inconsistent_step_ids=inconsistent_step_ids,
        nonfinite_removed_rows=nonfinite_removed_rows,
        warnings=warnings,
        deduplicate=deduplicate,
        near_dup_rtol=near_dup_rtol,
        near_dup_x_atol=near_dup_x_atol,
        default_incident_ev=default_incident_ev,
        default_two_theta_deg=default_two_theta_deg,
        metadata_extra={
            "delimiter": "\\t" if delimiter == "\t" else delimiter,
            "column_mapping": {
                "scan_id": scan_id_col,
                "loss": loss_col,
                "intensity": intensity_col,
                "sigma": sigma_col,
                "H": h_col,
                "K": k_col,
                "L": l_col,
                "direction": dir_col,
                "temperature_k": temp_col,
                "resolution": res_mev_col or res_ev_col,
                "incident_ev": inc_col,
                "two_theta_deg": tth_col,
                "alpha_deg": alpha_col,
                "polarization": pol_col,
            },
        },
    )


