"""CLI command and self-contained offline HTML report for `mattercu rixs-scan audit`."""

from __future__ import annotations

import csv
from dataclasses import asdict
import hashlib
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mattercu.constants import VALID_DATA_CATEGORIES
from mattercu.rixs.audit import (
    AuditResult,
    VALID_AUDIT_MODELS,
    _json_safe,
    audit_magnon_dataset,
    dispersion_j1j2,
    dispersion_j1j2jperp,
)

__all__ = ["add_audit_parser", "render_audit_html", "run_audit"]


def add_audit_parser(actions) -> Any:
    """Register the `audit` subcommand on `mattercu rixs-scan`."""
    p = actions.add_parser(
        "audit",
        help="Audit magnetic RIXS conclusions for duplicates, degeneracies, assumption flips, and next scans.",
    )
    p.add_argument("input", type=Path, help="Input RIXS CSV/TSV file (MatterCU, SECNO benchmark, or brixs export)")
    p.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    p.add_argument("--model", choices=VALID_AUDIT_MODELS, default="j1j2", help="Spin-wave hypothesis family")
    p.add_argument("--zc", type=float, default=1.18, help="Quantum renormalization factor Zc (S=1/2)")
    p.add_argument("--temperature-k", type=float, default=30.0, help="Fallback temperature in K")
    p.add_argument("--resolution-mev", type=float, default=67.0, help="Fallback Gaussian FWHM in meV")
    p.add_argument("--incident-ev", type=float, default=847.5, help="Incident photon energy in eV")
    p.add_argument("--two-theta-deg", type=float, default=150.0, help="Nominal scattering angle 2theta in deg")
    p.add_argument("--polarization", type=str, default="pi", help="Fallback incident polarization")
    p.add_argument("--a-ang", type=float, default=3.86, help="In-plane tetragonal lattice constant a (Angstrom)")
    p.add_argument("--c-ang", type=float, default=3.27, help="Out-of-plane tetragonal lattice constant c (Angstrom)")
    p.add_argument("--min-grazing-deg", type=float, default=10.0, help="Minimum safe grazing angle (deg)")
    p.add_argument(
        "--two-theta-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN_DEG", "MAX_DEG"),
        help="Reachable spectrometer 2theta range (deg); defaults to [17, min(163, two_theta_deg)]",
    )
    p.add_argument("--grazing-in", action="store_true", help="Use grazing-incidence instead of grazing-exit")
    sub_grp = p.add_mutually_exclusive_group()
    sub_grp.add_argument("--subtracted", action="store_true", help="Force elastic/background-subtracted mode")
    sub_grp.add_argument("--unsubtracted", action="store_true", help="Force raw unsubtracted mode (elastic + bg)")
    p.add_argument("--keep-duplicates", action="store_true", help="Keep duplicate spectra instead of quarantining")
    p.add_argument("--profile-points", type=int, default=15, help="Number of fixed-parameter profile points")
    p.add_argument("--top-k", type=int, default=8, help="Number of recommended next measurements")
    p.add_argument(
        "--data-category",
        choices=VALID_DATA_CATEGORIES,
        default="unverified_prediction",
    )
    return p


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    cols = fieldnames if fieldnames is not None else (list(rows[0].keys()) if rows else [])
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            clean = {k: ("" if row.get(k) is None else row.get(k)) for k in cols}
            writer.writerow(clean)


# ---------------------------------------------------------------------------
# Offline inline SVG chart generators (zero external CDN or JS dependencies)
# ---------------------------------------------------------------------------


def _svg_sensitivity_chart(result: AuditResult) -> str:
    """Horizontal bar chart of primary parameter across assumption stress tests."""
    param_key = "j2_mev" if result.model == "j1j2" else "jperp_mev"
    param_label = "J₂ (meV)" if param_key == "j2_mev" else "J⊥ (meV)"
    rows = [r for r in result.assumptions if r.status == "ok" and getattr(r, param_key) is not None]
    if not rows:
        return '<svg viewBox="0 0 640 120" width="100%" height="120"><text x="20" y="60" fill="#64748b">No converged assumption fits to plot.</text></svg>'

    vals = [float(getattr(r, param_key)) for r in rows]
    vmin = min(0.0, min(vals))
    vmax = max(0.0, max(vals))
    pad = max(2.0, 0.18 * (vmax - vmin or 10.0))
    lo, hi = vmin - pad, vmax + pad

    left, right, top, bottom = 215, 620, 32, 34
    row_h = 30
    height = top + bottom + row_h * len(rows)
    width = 660

    def sx(v: float) -> float:
        return left + (v - lo) / (hi - lo) * (right - left)

    x0 = sx(0.0)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;height:auto;display:block;" role="img" aria-label="Assumption sensitivity bar chart">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="{left}" y="20" font-size="12" font-weight="600" fill="#0f172a">Inferred {html.escape(param_label)} Across Fitting Assumptions</text>',
    ]

    # Grid ticks
    ticks = np.linspace(lo, hi, 5)
    for t in ticks:
        tx = sx(float(t))
        parts.append(f'<line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{height - bottom}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="{height - 12}" text-anchor="middle" font-size="10" fill="#64748b">{t:.1f}</text>')

    # Prominent zero reference line
    parts.append(
        f'<line x1="{x0:.1f}" y1="{top - 4}" x2="{x0:.1f}" y2="{height - bottom + 4}" stroke="#0f172a" stroke-width="1.5" stroke-dasharray="4 3"/>'
    )

    for idx, (row, v) in enumerate(zip(rows, vals)):
        cy = top + idx * row_h + row_h / 2
        bh = 18
        bx = min(x0, sx(v))
        bw = max(2.0, abs(sx(v) - x0))
        color = "#2563eb" if v < 0 else "#dc2626" if (param_key == "j2_mev" and result.sign_flip_detected) else "#0d9488"
        label = row.assumption.replace("_", " ")
        if len(label) > 30:
            label = label[:28] + "…"
        parts.append(
            f'<text x="{left - 10}" y="{cy + 4:.1f}" text-anchor="end" font-size="11" fill="#334155">{html.escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{bx:.1f}" y="{cy - bh / 2:.1f}" width="{bw:.1f}" height="{bh}" fill="{color}" rx="3" opacity="0.88"/>'
        )
        tx = sx(v) + (6 if v >= 0 else -6)
        anchor = "start" if v >= 0 else "end"
        parts.append(
            f'<text x="{tx:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}" font-size="11" font-family="ui-monospace,monospace" fill="#0f172a">{v:+.2f}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_profile_chart(result: AuditResult) -> str:
    """1D profile curve (Delta chi2 or relative Delta RSS %) vs fixed J2 or J_perp."""
    pts = [p for p in result.profile if p.converged]
    if len(pts) < 2:
        return '<svg viewBox="0 0 640 120" width="100%" height="120"><text x="20" y="60" fill="#64748b">Profile curve unavailable.</text></svg>'

    xs = [p.scan_value_mev for p in pts]
    if result.has_uncertainties:
        ys = [float(p.delta_chi2 or 0.0) for p in pts]
        y_label = "Δχ²"
        band_y = 4.0 * max(1.0, float(result.baseline_fit.reduced_chi2 or 1.0))
    else:
        ys = [100.0 * p.rel_rss_increase for p in pts]
        y_label = "ΔRSS / RSS (%)"
        in_ys = [y for p, y in zip(pts, ys) if p.within_equivalence_band]
        band_y = max(in_ys) if in_ys else 3.0

    x_lo, x_hi = min(xs), max(xs)
    if x_hi <= x_lo:
        x_lo, x_hi = x_lo - 1.0, x_hi + 1.0
    y_max = max(max(ys), band_y * 1.4, 1.0) * 1.12

    width, height = 660, 260
    left, right, top, bottom = 68, 630, 30, 44

    def sx(v: float) -> float:
        return left + (v - x_lo) / (x_hi - x_lo) * (right - left)

    def sy(v: float) -> float:
        return (height - bottom) - min(v, y_max) / y_max * (height - top - bottom)

    x_title = "Fixed J₂ (meV)" if result.profile_param == "j2_mev" else "Fixed J⊥ (meV)"
    chart_aria = "Profile Δχ² curve" if result.has_uncertainties else "Unweighted RSS sensitivity profile curve"
    chart_title = (
        f"1D Δχ² Profile Curve: {y_label} vs {x_title}"
        if result.has_uncertainties
        else f"1D Sensitivity Profile (Unweighted): {y_label} vs {x_title}"
    )
    band_caption = "Δχ² equivalence band" if result.has_uncertainties else "Sensitivity equivalence band (unweighted)"
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;height:auto;display:block;" role="img" aria-label="{html.escape(chart_aria)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="{left}" y="18" font-size="12" font-weight="600" fill="#0f172a">{html.escape(chart_title)}</text>',
    ]

    # Shaded equivalence band
    y_band_px = sy(band_y)
    parts.append(
        f'<rect x="{left}" y="{y_band_px:.1f}" width="{right - left}" height="{(height - bottom) - y_band_px:.1f}" fill="#dcfce7" opacity="0.65"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{y_band_px:.1f}" x2="{right}" y2="{y_band_px:.1f}" stroke="#16a34a" stroke-width="1.2" stroke-dasharray="5 3"/>'
    )
    parts.append(
        f'<text x="{right - 4}" y="{max(top + 12, y_band_px - 4):.1f}" text-anchor="end" font-size="10" fill="#15803d">{html.escape(band_caption)}</text>'
    )

    # Axes and ticks
    for t in np.linspace(0, y_max, 5):
        ty = sy(float(t))
        parts.append(f'<line x1="{left}" y1="{ty:.1f}" x2="{right}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{ty + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{t:.1f}</text>')
    for t in np.linspace(x_lo, x_hi, 6):
        tx = sx(float(t))
        parts.append(f'<line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{height - bottom}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="{height - 22}" text-anchor="middle" font-size="10" fill="#64748b">{t:.1f}</text>')

    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{left}" y1="{height - bottom}" x2="{right}" y2="{height - bottom}" stroke="#334155" stroke-width="1.2"/>')

    # Null vertical line x=0
    if x_lo <= 0.0 <= x_hi:
        x0 = sx(0.0)
        parts.append(f'<line x1="{x0:.1f}" y1="{top}" x2="{x0:.1f}" y2="{height - bottom}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{x0 + 4:.1f}" y="{top + 12}" font-size="10" fill="#475569">Null = 0</text>')

    # Profile polyline and markers
    poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
    parts.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2.2" points="{poly}"/>')
    for p, x, y in zip(pts, xs, ys):
        fill = "#16a34a" if p.within_equivalence_band else "#ffffff"
        stroke = "#15803d" if p.within_equivalence_band else "#1d4ed8"
        parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')

    parts.append(f'<text x="{(left + right) / 2:.1f}" y="{height - 5}" text-anchor="middle" font-size="11" fill="#334155">{html.escape(x_title)}</text>')
    parts.append(
        f'<text x="16" y="{(top + height - bottom) / 2:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 16 {(top + height - bottom) / 2:.1f})">{html.escape(y_label)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_dispersion_chart(result: AuditResult) -> str:
    """Plot competing-model dispersions + observed poles + top recommended next point."""
    width, height = 660, 290
    left, right, top, bottom = 64, 635, 36, 48
    pa = result.comparison_models["params_a"]
    pb = result.comparison_models["params_b"]
    la = result.comparison_models["label_a"]
    lb = result.comparison_models["label_b"]
    top_rec = result.recommendations[0] if result.recommendations else None

    if result.model == "j1j2":
        # Two-cut display: (H, 0) mapped to u in [0, 0.50], (H, H) mapped to u in [0.56, 0.91]
        h0_grid = np.linspace(0.03, 0.50, 48)
        hh_grid = np.linspace(0.03, 0.35, 33)
        q_h0 = np.column_stack([h0_grid, np.zeros_like(h0_grid)])
        q_hh = np.column_stack([hh_grid, hh_grid])
        ea_h0 = dispersion_j1j2(q_h0, pa["j1_mev"], pa["j2_mev"], zc=result.zc)
        eb_h0 = dispersion_j1j2(q_h0, pb["j1_mev"], pb["j2_mev"], zc=result.zc)
        ea_hh = dispersion_j1j2(q_hh, pa["j1_mev"], pa["j2_mev"], zc=result.zc)
        eb_hh = dispersion_j1j2(q_hh, pb["j1_mev"], pb["j2_mev"], zc=result.zc)

        def map_u(h: float, k: float) -> float:
            if abs(k) <= 0.3 * abs(h) + 1e-6:
                return float(np.clip(abs(h), 0.0, 0.50))
            return 0.56 + float(np.clip(abs(h), 0.0, 0.35))

        u_lo, u_hi = 0.0, 0.92
        obs_pts = [(map_u(o["H"], o["K"]), o["obs_pole_mev"]) for o in result.scan_observations]
        rec_u = map_u(top_rec.h, top_rec.k) if top_rec else None
        all_e = list(ea_h0) + list(eb_h0) + list(ea_hh) + list(eb_hh) + [p[1] for p in obs_pts]
        if top_rec:
            all_e.extend([top_rec.pred_a_mev, top_rec.pred_b_mev])
        e_max = max(max(all_e), 50.0) * 1.12

        def sx(u: float) -> float:
            return left + (u - u_lo) / (u_hi - u_lo) * (right - left)

        def sy(e: float) -> float:
            return (height - bottom) - max(0.0, e) / e_max * (height - top - bottom)

        parts = [
            f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;height:auto;display:block;" role="img" aria-label="Competing dispersion comparison">',
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
            f'<text x="{left}" y="18" font-size="12" font-weight="600" fill="#0f172a">Competing Dispersions &amp; Recommended Next Point</text>',
        ]

        for t in np.linspace(0, e_max, 5):
            ty = sy(float(t))
            parts.append(f'<line x1="{left}" y1="{ty:.1f}" x2="{right}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(f'<text x="{left - 8}" y="{ty + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{t:.0f}</text>')

        # Cut divider between (H,0) and (H,H)
        div_x = sx(0.53)
        parts.append(f'<line x1="{div_x:.1f}" y1="{top}" x2="{div_x:.1f}" y2="{height - bottom}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4 4"/>')

        for u_tick, lbl in [(0.0, "(0,0)"), (0.25, "(0.25,0)"), (0.50, "(0.5,0)"), (0.56, "(0,0)"), (0.81, "(0.25,0.25)")]:
            tx = sx(u_tick)
            parts.append(f'<text x="{tx:.1f}" y="{height - 26}" text-anchor="middle" font-size="10" fill="#475569">{lbl}</text>')
        parts.append(f'<text x="{sx(0.25):.1f}" y="{height - 8}" text-anchor="middle" font-size="11" fill="#334155">(H, 0) cut</text>')
        parts.append(f'<text x="{sx(0.74):.1f}" y="{height - 8}" text-anchor="middle" font-size="11" fill="#334155">(H, H) cut</text>')

        parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#334155" stroke-width="1.2"/>')
        parts.append(f'<line x1="{left}" y1="{height - bottom}" x2="{right}" y2="{height - bottom}" stroke="#334155" stroke-width="1.2"/>')

        # Curves for (H,0) and (H,H)
        for u_arr, ea_arr, eb_arr in ((h0_grid, ea_h0, eb_h0), (0.56 + hh_grid, ea_hh, eb_hh)):
            pts_a = " ".join(f"{sx(float(u)):.1f},{sy(float(e)):.1f}" for u, e in zip(u_arr, ea_arr))
            pts_b = " ".join(f"{sx(float(u)):.1f},{sy(float(e)):.1f}" for u, e in zip(u_arr, eb_arr))
            parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="{pts_a}"/>')
            parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6 4" points="{pts_b}"/>')

        for u_o, e_o in obs_pts:
            parts.append(f'<circle cx="{sx(u_o):.1f}" cy="{sy(e_o):.1f}" r="3.6" fill="#0f172a" opacity="0.82"/>')

        if top_rec and rec_u is not None:
            rx = sx(rec_u)
            ya, yb = sy(top_rec.pred_a_mev), sy(top_rec.pred_b_mev)
            parts.append(f'<line x1="{rx:.1f}" y1="{ya:.1f}" x2="{rx:.1f}" y2="{yb:.1f}" stroke="#d97706" stroke-width="3.0"/>')
            parts.append(f'<circle cx="{rx:.1f}" cy="{ya:.1f}" r="5" fill="#f59e0b" stroke="#78350f" stroke-width="1.5"/>')
            parts.append(f'<circle cx="{rx:.1f}" cy="{yb:.1f}" r="5" fill="#f59e0b" stroke="#78350f" stroke-width="1.5"/>')
            anchor = "end" if rx > right - 120 else "start"
            lx = rx - 8 if anchor == "end" else rx + 8
            parts.append(
                f'<text x="{lx:.1f}" y="{min(ya, yb) - 6:.1f}" text-anchor="{anchor}" font-size="10.5" font-weight="600" fill="#b45309">★ Next: ({top_rec.h:.2f},{top_rec.k:.2f}) Δ={top_rec.separation_mev:.1f} meV</text>'
            )

    else:
        # 3D J_perp vs Delta: plot omega_0 vs L at the recommended low-q in-plane momentum!
        h_ref = top_rec.h if top_rec else 0.06
        k_ref = top_rec.k if top_rec else 0.0
        l_grid = np.linspace(0.05, 0.50, 46)
        q_l = np.column_stack([np.full_like(l_grid, h_ref), np.full_like(l_grid, k_ref), l_grid])
        ea_l = dispersion_j1j2jperp(
            q_l, pa["j1_mev"], pa["j2_mev"], pa.get("jperp_mev", 0.0), pa.get("delta_mev", 0.0), zc=result.zc
        )
        eb_l = dispersion_j1j2jperp(
            q_l, pb["j1_mev"], pb["j2_mev"], pb.get("jperp_mev", 0.0), pb.get("delta_mev", 0.0), zc=result.zc
        )
        low_q_obs = [o for o in result.scan_observations if math.hypot(o["H"] - h_ref, o["K"] - k_ref) < 0.08]
        all_e = list(ea_l) + list(eb_l) + [o["obs_pole_mev"] for o in low_q_obs]
        e_max = max(max(all_e), 50.0) * 1.15

        def sx(lv: float) -> float:
            return left + (lv - 0.0) / 0.52 * (right - left)

        def sy(e: float) -> float:
            return (height - bottom) - max(0.0, e) / e_max * (height - top - bottom)

        parts = [
            f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;height:auto;display:block;" role="img" aria-label="Out-of-plane L dispersion comparison">',
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
            f'<text x="{left}" y="18" font-size="12" font-weight="600" fill="#0f172a">3D L-Dependence at (H,K)=({h_ref:.2f},{k_ref:.2f}): J⊥ vs Gap Δ</text>',
        ]

        for t in np.linspace(0, e_max, 5):
            ty = sy(float(t))
            parts.append(f'<line x1="{left}" y1="{ty:.1f}" x2="{right}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(f'<text x="{left - 8}" y="{ty + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{t:.0f}</text>')
        for t in np.linspace(0.0, 0.5, 6):
            tx = sx(float(t))
            parts.append(f'<text x="{tx:.1f}" y="{height - 24}" text-anchor="middle" font-size="10" fill="#475569">{t:.1f}</text>')
        parts.append(f'<text x="{(left + right) / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="11" fill="#334155">Out-of-plane L (r.l.u.)</text>')

        parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#334155" stroke-width="1.2"/>')
        parts.append(f'<line x1="{left}" y1="{height - bottom}" x2="{right}" y2="{height - bottom}" stroke="#334155" stroke-width="1.2"/>')

        pts_a = " ".join(f"{sx(float(lv)):.1f},{sy(float(e)):.1f}" for lv, e in zip(l_grid, ea_l))
        pts_b = " ".join(f"{sx(float(lv)):.1f},{sy(float(e)):.1f}" for lv, e in zip(l_grid, eb_l))
        parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="{pts_a}"/>')
        parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6 4" points="{pts_b}"/>')

        for o in low_q_obs:
            parts.append(f'<circle cx="{sx(o["L"]):.1f}" cy="{sy(o["obs_pole_mev"]):.1f}" r="4" fill="#0f172a" opacity="0.85"/>')

        if top_rec:
            rx = sx(top_rec.l_rlu)
            ya, yb = sy(top_rec.pred_a_mev), sy(top_rec.pred_b_mev)
            parts.append(f'<line x1="{rx:.1f}" y1="{ya:.1f}" x2="{rx:.1f}" y2="{yb:.1f}" stroke="#d97706" stroke-width="3.0"/>')
            parts.append(f'<circle cx="{rx:.1f}" cy="{ya:.1f}" r="5" fill="#f59e0b" stroke="#78350f" stroke-width="1.5"/>')
            parts.append(f'<circle cx="{rx:.1f}" cy="{yb:.1f}" r="5" fill="#f59e0b" stroke="#78350f" stroke-width="1.5"/>')
            parts.append(
                f'<text x="{rx + 8:.1f}" y="{min(ya, yb) - 6:.1f}" font-size="10.5" font-weight="600" fill="#b45309">★ Next: 2θ={top_rec.two_theta_deg:.0f}°, L={top_rec.l_rlu:.2f} (Δ={top_rec.separation_mev:.1f} meV)</text>'
            )

    # Compact legend in top-right / top-left
    parts.append(f'<line x1="{left + 6}" y1="{top + 6}" x2="{left + 26}" y2="{top + 6}" stroke="#2563eb" stroke-width="2.2"/>')
    parts.append(f'<text x="{left + 32}" y="{top + 10}" font-size="10" fill="#1e3a8a">{html.escape(la[:42])}</text>')
    parts.append(f'<line x1="{left + 6}" y1="{top + 21}" x2="{left + 26}" y2="{top + 21}" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="5 3"/>')
    parts.append(f'<text x="{left + 32}" y="{top + 25}" font-size="10" fill="#991b1b">{html.escape(lb[:42])}</text>')
    parts.append(
        f'<text x="16" y="{(top + height - bottom) / 2:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 16 {(top + height - bottom) / 2:.1f})">Magnon Pole ω₀ (meV)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_audit_html(
    result: AuditResult,
    *,
    input_name: str = "dataset.csv",
) -> str:
    """Render a clean, self-contained, zero-CDN offline HTML physics audit report."""
    verdict_colors = {
        "ROBUST": ("#dcfce7", "#166534", "#16a34a"),
        "SENSITIVE_TO_ASSUMPTIONS": ("#fef3c7", "#92400e", "#d97706"),
        "DEGENERATE_OR_UNIDENTIFIABLE": ("#fee2e2", "#991b1b", "#dc2626"),
        "MODEL_MISMATCH": ("#fce7f3", "#831843", "#be185d"),
    }
    bg_c, fg_c, bd_c = verdict_colors.get(result.verdict, ("#f1f5f9", "#0f172a", "#64748b"))

    def fmt(val: float | None, spec: str = ".2f") -> str:
        if val is None or not math.isfinite(val):
            return "—"
        return format(val, spec)

    hygiene_items = "".join(
        f"<li>{html.escape(w)}</li>" for w in result.hygiene.warnings
    ) or "<li>No data hygiene anomalies detected.</li>"

    uncertainty_note = (
        "Input file includes 1σ intensity uncertainties: reduced χ² and Δχ² equivalence bands are reported."
        if result.has_uncertainties
        else "Input file has NO uncertainty column (sigma): only unweighted RSS and relative RSS sensitivity are reported — no statistical p-values or fake χ²ν are fabricated."
    )

    assumption_trs = []
    for r in result.assumptions:
        j2_cls = ""
        if r.j2_mev is not None and result.sign_flip_detected:
            j2_cls = ' style="color:#dc2626;font-weight:600;"' if r.j2_mev > 0 else ' style="color:#2563eb;font-weight:600;"'
        assumption_trs.append(
            "<tr>"
            f"<td>{html.escape(r.assumption)}</td>"
            f"<td>{html.escape(r.status)}</td>"
            f"<td>{r.n_scans}</td>"
            f"<td class='num'>{fmt(r.j1_mev)}</td>"
            f"<td class='num'{j2_cls}>{fmt(r.j2_mev)}</td>"
            f"<td class='num'>{fmt(r.jperp_mev)}</td>"
            f"<td class='num'>{fmt(r.delta_mev)}</td>"
            f"<td class='num'>{fmt(r.gamma_mev)}</td>"
            f"<td class='num'>{fmt(r.rss, '.4f')}</td>"
            f"<td class='num'>{fmt(r.normalized_l2, '.3f')}</td>"
            "</tr>"
        )

    rec_trs = []
    for rec in result.recommendations:
        rec_trs.append(
            "<tr>"
            f"<td class='num'>{rec.rank}</td>"
            f"<td class='num'>({rec.h:.2f}, {rec.k:.2f}, {rec.l_rlu:.2f})</td>"
            f"<td class='num'>{rec.two_theta_deg:.1f}°</td>"
            f"<td class='num'>{rec.alpha_deg:.1f}°</td>"
            f"<td class='num'>{rec.grazing_out_deg:.1f}°</td>"
            f"<td class='num'>{rec.pred_a_mev:.1f}</td>"
            f"<td class='num'>{rec.pred_b_mev:.1f}</td>"
            f"<td class='num'><strong>{rec.separation_mev:.1f}</strong></td>"
            f"<td class='num'>{rec.score_mev_per_cost:.1f}</td>"
            "</tr>"
        )

    if result.holdout.n_folds > 0:
        fold_trs: list[str] = []
        for f in result.holdout.folds:
            tp = f.train_params
            if result.model == "j1j2":
                param_str = (
                    f"J₁={fmt(tp.get('j1_mev'))}, J₂={fmt(tp.get('j2_mev'))}, γ={fmt(tp.get('gamma_mev'))}"
                )
            else:
                param_str = (
                    f"J₁={fmt(tp.get('j1_mev'))}, J₂={fmt(tp.get('j2_mev'))}, "
                    f"J⊥={fmt(tp.get('jperp_mev'))}, Δ={fmt(tp.get('delta_mev'))}, γ={fmt(tp.get('gamma_mev'))}"
                )
            worst_str = (
                f"{f.worst_scan_id} ({fmt(f.worst_scan_error_mev)} meV)"
                if f.worst_scan_id is not None
                else "—"
            )
            held_preview = ", ".join(f.held_out_ids)
            if len(held_preview) > 64:
                held_preview = held_preview[:61] + "…"
            fold_trs.append(
                "<tr>"
                f"<td class='num'>{f.fold}</td>"
                f"<td class='num'>{f.n_train}</td>"
                f"<td class='num'>{f.valid_holdout_count}/{f.n_holdout}</td>"
                f"<td><code>{html.escape(held_preview)}</code></td>"
                f"<td><code>{html.escape(param_str)}</code></td>"
                f"<td class='num'>{fmt(f.pole_mae_mev)}</td>"
                f"<td>{html.escape(worst_str)}</td>"
                f"<td class='num'>{fmt(f.normalized_l2, '.3f')}</td>"
                f"<td>{'ok' if f.converged else 'nonconverged'}</td>"
                "</tr>"
            )
        holdout_html = (
            f"<p><strong>Grouped Physical-Q Momentum Holdout ({result.holdout.n_folds} folds, "
            f"{result.holdout.n_evaluated_scans} valid held-out scans, zero Q-overlap):</strong> "
            f"Mean pole MAE = <code>{fmt(result.holdout.mean_pole_mae_mev)} meV</code> "
            f"(max fold MAE = <code>{fmt(result.holdout.max_pole_mae_mev)} meV</code>), "
            f"mean holdout normalized spectral L2 = <code>{fmt(result.holdout.mean_normalized_l2, '.3f')}</code>.</p>"
            "<table>"
            "<thead><tr>"
            "<th class='num'>Fold</th><th class='num'>Train N</th><th class='num'>Valid/Holdout</th>"
            "<th>Held-Out Scans</th><th>Fold Train Parameters (meV)</th>"
            "<th class='num'>Pole MAE (meV)</th><th>Worst Held-Out Scan</th>"
            "<th class='num'>Norm L2</th><th>Status</th>"
            "</tr></thead>"
            f"<tbody>{''.join(fold_trs)}</tbody>"
            "</table>"
        )
    else:
        holdout_html = (
            f"<p><strong>Grouped Physical-Q Momentum Holdout:</strong> "
            f"{html.escape(result.holdout.skipped_reason or 'Not run.')}</p>"
        )

    svg_sens = _svg_sensitivity_chart(result)
    svg_prof = _svg_profile_chart(result)
    svg_disp = _svg_dispersion_chart(result)

    band_label = (
        "Δχ² Equivalence Band"
        if result.has_uncertainties
        else "Sensitivity Equivalence Band (Unweighted)"
    )
    band_str = (
        f"[{result.profile_band_mev[0]:.2f}, {result.profile_band_mev[1]:.2f}] meV "
        f"(width {result.profile_band_width_mev:.2f} meV)"
        if result.profile_band_mev[0] is not None and result.profile_band_width_mev is not None
        else "—"
    )
    flags_html = (
        "<p style='margin:8px 0 0 0;font-size:12.5px;color:#991b1b;'><strong>Diagnostic Flags:</strong> "
        + " ".join(f"<code>{html.escape(fl)}</code>" for fl in result.verdict_flags)
        + "</p>"
        if result.verdict_flags
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MatterCU RIXS Physics Conclusion Audit — {html.escape(input_name)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 24px; background: #f8fafc; color: #0f172a; line-height: 1.5; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 16px; margin-bottom: 20px; }}
  h1 {{ font-size: 22px; margin: 0; }}
  .sub {{ color: #475569; font-size: 13px; margin-top: 4px; }}
  .badge {{ display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 13px; letter-spacing: 0.03em; background: {bg_c}; color: {fg_c}; border: 1.5px solid {bd_c}; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  .card h2 {{ font-size: 15px; margin: 0 0 10px 0; color: #0f172a; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-top: 12px; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; }}
  .kpi .val {{ font-size: 16px; font-weight: 700; margin-top: 2px; font-family: ui-monospace, SFMono-Regular, monospace; }}
  .plots {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 7px 9px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f8fafc; color: #334155; font-weight: 600; }}
  td.num, th.num {{ text-align: right; font-family: ui-monospace, SFMono-Regular, monospace; }}
  .warn-box {{ background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; padding: 10px 14px; font-size: 13px; }}
  .warn-box ul {{ margin: 6px 0 0 18px; padding: 0; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MatterCU RIXS Physics Conclusion Audit</h1>
      <div class="sub">Input: <code>{html.escape(input_name)}</code> · Model: <code>{html.escape(result.model)}</code> (Zc={result.zc:.2f}) · Clean scans: {result.hygiene.clean_scan_count}/{result.hygiene.raw_scan_count} · Runtime: {result.runtime_s:.2f}s</div>
    </div>
    <div class="badge">{html.escape(result.verdict)}</div>
  </header>

  <div class="card">
    <h2>Executive Physics Conclusion</h2>
    <p style="margin:0;">{html.escape(result.summary_text)}</p>
    {flags_html}
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Baseline J₁ / J₂ (meV)</div><div class="val">{fmt(result.baseline_fit.params.get('j1_mev'))} / {fmt(result.baseline_fit.params.get('j2_mev'))}</div></div>
      <div class="kpi"><div class="lbl">Null Model Supported</div><div class="val">{'YES' if result.null_model_supported else 'NO'}</div></div>
      <div class="kpi"><div class="lbl">Sign Flip Detected</div><div class="val">{'YES' if result.sign_flip_detected else 'NO'}</div></div>
      <div class="kpi"><div class="lbl">{html.escape(band_label)}</div><div class="val">{html.escape(band_str)}</div></div>
      <div class="kpi"><div class="lbl">Distinct Basins Found</div><div class="val">{len(result.distinct_basins)}</div></div>
    </div>
  </div>

  <div class="card">
    <h2>Data Hygiene &amp; Uncertainty Disclosure</h2>
    <p style="margin:0 0 10px 0;font-size:13px;color:#334155;">{html.escape(uncertainty_note)}</p>
    <div class="warn-box">
      <strong>Hygiene Checks</strong> (mode: {'subtracted' if result.subtracted else 'unsubtracted'}; quarantined duplicates: {len(result.hygiene.dropped_duplicate_ids)})
      <ul>{hygiene_items}</ul>
    </div>
  </div>

  <div class="card">
    <h2>Diagnostic Visuals</h2>
    <div class="plots">
      <div>{svg_sens}</div>
      <div>{svg_prof}</div>
      <div>{svg_disp}</div>
    </div>
  </div>

  <div class="card">
    <h2>Assumption Sensitivity Stress-Test Matrix</h2>
    <table>
      <thead>
        <tr>
          <th>Assumption</th><th>Status</th><th>N</th>
          <th class="num">J₁ (meV)</th><th class="num">J₂ (meV)</th>
          <th class="num">J⊥ (meV)</th><th class="num">Δ (meV)</th>
          <th class="num">γ (meV)</th><th class="num">RSS / χ²</th><th class="num">Norm L2</th>
        </tr>
      </thead>
      <tbody>{"".join(assumption_trs)}</tbody>
    </table>
    <div style="margin-top:12px;font-size:13px;">{holdout_html}</div>
  </div>

  <div class="card">
    <h2>Minimal Discriminating Next-Measurement Recommendations</h2>
    <p style="margin:0 0 10px 0;font-size:13px;color:#334155;">
      Beamline kinematics: E_in = {result.kinematics['incident_ev']:.1f} eV, a = {result.kinematics['a_ang']:.2f} Å, c = {result.kinematics['c_ang']:.2f} Å,
      min grazing angle ≥ {result.kinematics['min_grazing_deg']:.1f}°, 2θ ∈ [{result.kinematics['two_theta_range'][0]:.1f}°, {result.kinematics['two_theta_range'][1]:.1f}°].
    </p>
    <table>
      <thead>
        <tr>
          <th class="num">#</th><th class="num">(H, K, L)</th><th class="num">2θ</th>
          <th class="num">α</th><th class="num">Exit</th>
          <th class="num">Model A (meV)</th><th class="num">Model B (meV)</th>
          <th class="num">|ΔE₀| (meV)</th><th class="num">|ΔE₀|/Cost</th>
        </tr>
      </thead>
      <tbody>{"".join(rec_trs) or '<tr><td colspan="9">No reachable candidate points satisfied the grazing constraints.</td></tr>'}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


def run_audit(args) -> int:
    """Execute `mattercu rixs-scan audit` and write structured JSON, CSVs, and offline HTML."""
    out_dir: Path = Path(args.out)
    input_path: Path = Path(args.input)

    target_files = [
        out_dir / "audit_summary.json",
        out_dir / "assumptions.csv",
        out_dir / "profile.csv",
        out_dir / "recommendations.csv",
        out_dir / "audit_report.html",
    ]
    if any(p.exists() for p in target_files):
        raise ValueError("Choose a fresh output directory to preserve earlier results.")

    subtracted: bool | None = None
    if getattr(args, "subtracted", False):
        subtracted = True
    elif getattr(args, "unsubtracted", False):
        subtracted = False

    tth_nom = float(args.two_theta_deg)
    if not (math.isfinite(tth_nom) and 0.0 < tth_nom <= 180.0):
        raise ValueError("two_theta_deg must be finite and in (0, 180].")
    if args.two_theta_range is None:
        tth_hi_cap = min(163.0, tth_nom)
        eff_two_theta_range = (min(17.0, tth_hi_cap), tth_hi_cap)
    else:
        eff_two_theta_range = (float(args.two_theta_range[0]), float(args.two_theta_range[1]))

    result = audit_magnon_dataset(
        input_path,
        model=args.model,
        zc=args.zc,
        subtracted=subtracted,
        incident_ev=args.incident_ev,
        two_theta_deg=tth_nom,
        a_ang=args.a_ang,
        c_ang=args.c_ang,
        min_grazing_deg=args.min_grazing_deg,
        two_theta_range=eff_two_theta_range,
        grazing_exit=not getattr(args, "grazing_in", False),
        profile_points=args.profile_points,
        top_k=args.top_k,
        deduplicate=not getattr(args, "keep_duplicates", False),
        default_temperature_k=args.temperature_k,
        default_resolution_mev=args.resolution_mev,
        default_polarization=getattr(args, "polarization", "pi"),
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    payload = result.to_dict()
    payload["format"] = "mattercu.rixs_audit.v1"
    payload["data_category"] = getattr(args, "data_category", "unverified_prediction")
    payload["input_name"] = input_path.name
    payload["input_sha256"] = hashlib.sha256(input_path.read_bytes()).hexdigest()

    # 1. audit_summary.json (strict allow_nan=False)
    with (out_dir / "audit_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(_json_safe(payload), stream, ensure_ascii=False, allow_nan=False, indent=2)

    # 2. assumptions.csv
    assumption_cols = [
        "assumption",
        "status",
        "damping",
        "background_order",
        "energy_shift_mev",
        "n_scans",
        "j1_mev",
        "j2_mev",
        "jperp_mev",
        "delta_mev",
        "gamma_mev",
        "rss",
        "dof",
        "reduced_chi2",
        "rms_residual",
        "normalized_l2",
        "note",
    ]
    _write_csv(
        out_dir / "assumptions.csv",
        [_json_safe(asdict(r)) for r in result.assumptions],
        fieldnames=assumption_cols,
    )

    # 3. profile.csv
    profile_cols = [
        "scan_param",
        "scan_value_mev",
        "j1_mev",
        "j2_mev",
        "jperp_mev",
        "delta_mev",
        "gamma_mev",
        "rss",
        "delta_rss",
        "rel_rss_increase",
        "delta_chi2",
        "within_equivalence_band",
        "converged",
    ]
    _write_csv(
        out_dir / "profile.csv",
        [_json_safe(asdict(p)) for p in result.profile],
        fieldnames=profile_cols,
    )

    # 4. recommendations.csv (directly compatible with `mattercu rixs-scan fast-plan`)
    rec_cols = [
        "rank",
        "scan_id",
        "H",
        "K",
        "L",
        "two_theta_deg",
        "grazing_mode",
        "polarization",
        "exposure_min",
        "info_gain",
        "required",
        "alpha_deg",
        "grazing_out_deg",
        "grazing_in_deg",
        "phi_deg",
        "pred_a_mev",
        "pred_b_mev",
        "separation_mev",
        "cost",
        "score_mev_per_cost",
        "label_a",
        "label_b",
        "rationale",
    ]
    grazing_mode_str = "out" if result.kinematics.get("grazing_exit", True) else "in"
    raw_pol = str(result.kinematics.get("polarization") or getattr(args, "polarization", "pi") or "pi").strip()
    pol_key = raw_pol.lower()
    pol_map = {
        "pi": "pi",
        "lh": "pi",
        "sigma": "sigma",
        "lv": "sigma",
        "cl": "CL",
        "circular_left": "CL",
        "cr": "CR",
        "circular_right": "CR",
    }
    rec_pol = pol_map.get(pol_key, "pi")
    rec_rows = []
    for rec in result.recommendations:
        rec_rows.append(
            _json_safe(
                {
                    "rank": rec.rank,
                    "scan_id": f"rec_{rec.rank:02d}",
                    "H": rec.h,
                    "K": rec.k,
                    "L": rec.l_rlu,
                    "two_theta_deg": rec.two_theta_deg,
                    "grazing_mode": grazing_mode_str,
                    "polarization": rec_pol,
                    "exposure_min": 20.0,
                    "info_gain": round(rec.score_mev_per_cost, 6),
                    "required": False,
                    "alpha_deg": rec.alpha_deg,
                    "grazing_out_deg": rec.grazing_out_deg,
                    "grazing_in_deg": rec.grazing_in_deg,
                    "phi_deg": rec.phi_deg,
                    "pred_a_mev": rec.pred_a_mev,
                    "pred_b_mev": rec.pred_b_mev,
                    "separation_mev": rec.separation_mev,
                    "cost": rec.cost,
                    "score_mev_per_cost": rec.score_mev_per_cost,
                    "label_a": rec.label_a,
                    "label_b": rec.label_b,
                    "rationale": rec.rationale,
                }
            )
        )
    _write_csv(
        out_dir / "recommendations.csv",
        rec_rows,
        fieldnames=rec_cols,
    )

    # 5. audit_report.html (self-contained offline HTML)
    html_text = render_audit_html(result, input_name=input_path.name)
    with (out_dir / "audit_report.html").open("x", encoding="utf-8") as stream:
        stream.write(html_text)

    compact = _json_safe(
        {
            "verdict": result.verdict,
            "verdict_flags": result.verdict_flags,
            "model": result.model,
            "clean_scans": result.hygiene.clean_scan_count,
            "dropped_duplicates": result.hygiene.dropped_duplicate_ids,
            "baseline_params": result.baseline_fit.params,
            "profile_band_kind": result.profile_band_kind,
            "profile_band_mev": list(result.profile_band_mev),
            "null_model_supported": result.null_model_supported,
            "sign_flip_detected": result.sign_flip_detected,
            "degeneracy_detected": result.degeneracy_detected,
            "top_recommendation": (
                {
                    "scan_id": "rec_01",
                    "H": result.recommendations[0].h,
                    "K": result.recommendations[0].k,
                    "L": result.recommendations[0].l_rlu,
                    "two_theta_deg": result.recommendations[0].two_theta_deg,
                    "alpha_deg": result.recommendations[0].alpha_deg,
                    "grazing_out_deg": result.recommendations[0].grazing_out_deg,
                    "separation_mev": result.recommendations[0].separation_mev,
                }
                if result.recommendations
                else None
            ),
            "runtime_s": round(result.runtime_s, 3),
        }
    )
    print(json.dumps(compact, ensure_ascii=False, allow_nan=False))
    return 0
