"""Self-contained offline SVG/HTML dashboard renderer for live RIXS triage."""

from __future__ import annotations

import html
from typing import Any

import numpy as np


def _svg_polyline(xs: np.ndarray, ys: np.ndarray, x0: float, x1: float, y0: float, y1: float, pad_l: float, pad_t: float, plot_w: float, plot_h: float) -> str:
    dx = max(x1 - x0, 1e-12)
    dy = max(y1 - y0, 1e-12)
    pts = []
    for xv, yv in zip(xs, ys):
        if not (np.isfinite(xv) and np.isfinite(yv)):
            continue
        px = pad_l + (float(xv) - x0) / dx * plot_w
        py = pad_t + plot_h - (float(yv) - y0) / dy * plot_h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def _render_spectrum_svg(result: Any) -> str:
    w, h = 640, 320
    pad_l, pad_r, pad_t, pad_b = 58, 20, 26, 44
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    x = result.loss_mev
    if x.size < 2:
        return "<svg width='640' height='120'><text x='20' y='60'>No spectrum data</text></svg>"

    x0, x1 = float(x[0]), float(x[-1])
    y_all = np.concatenate([result.cumulative_intensity, result.fit_total, result.fit_magnetic, result.fit_background])
    y0 = float(min(0.0, np.min(y_all)))
    y1 = float(np.max(y_all))
    if y1 <= y0:
        y1 = y0 + 1.0
    y1 = y0 + 1.08 * (y1 - y0)

    def sx(v: float) -> float:
        return pad_l + (v - x0) / max(x1 - x0, 1e-12) * pw

    def sy(v: float) -> float:
        return pad_t + ph - (v - y0) / max(y1 - y0, 1e-12) * ph

    t_lo, t_hi = result.target_window_mev
    sh_x0 = sx(max(x0, t_lo))
    sh_x1 = sx(min(x1, t_hi))
    shade = (
        f'<rect x="{sh_x0:.1f}" y="{pad_t}" width="{max(0.0, sh_x1 - sh_x0):.1f}" '
        f'height="{ph}" fill="#e0f2fe" opacity="0.55"/>'
        if sh_x1 > sh_x0
        else ""
    )

    obs_pts = _svg_polyline(x, result.cumulative_intensity, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
    tot_pts = _svg_polyline(x, result.fit_total, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
    mag_pts = _svg_polyline(x, result.fit_magnetic, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
    el_pts = _svg_polyline(x, result.fit_elastic, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
    bg_pts = _svg_polyline(x, result.fit_background, x0, x1, y0, y1, pad_l, pad_t, pw, ph)

    # Filled polygon for magnetic peak component.
    base_y = sy(max(0.0, y0))
    mag_fill = (
        f'<polygon points="{sx(x0):.1f},{base_y:.1f} {mag_pts} {sx(x1):.1f},{base_y:.1f}" '
        'fill="#2563eb" opacity="0.18"/>'
        if mag_pts
        else ""
    )

    peak_marker = ""
    if result.latest_peak_mev is not None and x0 <= result.latest_peak_mev <= x1:
        px = sx(result.latest_peak_mev)
        peak_marker = (
            f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" '
            'stroke="#1d4ed8" stroke-dasharray="4,3" stroke-width="1.3"/>'
            f'<text x="{min(px + 4, w - 95):.1f}" y="{pad_t + 14}" font-size="11" fill="#1d4ed8">'
            f'Peak {result.latest_peak_mev:.1f} meV</text>'
        )

    xticks = np.linspace(x0, x1, 6)
    yticks = np.linspace(y0, y1, 5)
    grid_lines = []
    for xv in xticks:
        px = sx(float(xv))
        grid_lines.append(
            f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{px:.1f}" y="{pad_t + ph + 16}" font-size="10" text-anchor="middle" fill="#475569">{xv:.0f}</text>'
        )
    for yv in yticks:
        py = sy(float(yv))
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{py + 3:.1f}" font-size="10" text-anchor="end" fill="#475569">{yv:.3g}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Latest cumulative RIXS spectrum and fit">'
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>'
        f'{shade}'
        f'{"".join(grid_lines)}'
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>'
        f'{mag_fill}'
        f'<polyline points="{bg_pts}" fill="none" stroke="#64748b" stroke-width="1.3" stroke-dasharray="5,3"/>'
        f'<polyline points="{el_pts}" fill="none" stroke="#d97706" stroke-width="1.3" stroke-dasharray="3,2"/>'
        f'<polyline points="{mag_pts}" fill="none" stroke="#2563eb" stroke-width="2.0"/>'
        f'<polyline points="{obs_pts}" fill="none" stroke="#0f172a" stroke-width="1.4" opacity="0.72"/>'
        f'<polyline points="{tot_pts}" fill="none" stroke="#dc2626" stroke-width="1.8"/>'
        f'{peak_marker}'
        f'<text x="{pad_l + pw / 2:.1f}" y="{h - 8}" font-size="11" text-anchor="middle" fill="#334155">Energy Loss (meV)</text>'
        f'<text x="16" y="{pad_t + ph / 2:.1f}" font-size="11" text-anchor="middle" fill="#334155" '
        f'transform="rotate(-90 16 {pad_t + ph / 2:.1f})">Cumulative Intensity</text>'
        f'<g font-size="10" fill="#334155">'
        f'<line x1="{pad_l + 6}" y1="13" x2="{pad_l + 20}" y2="13" stroke="#0f172a" stroke-width="1.6"/>'
        f'<text x="{pad_l + 24}" y="16">Observed</text>'
        f'<line x1="{pad_l + 85}" y1="13" x2="{pad_l + 99}" y2="13" stroke="#dc2626" stroke-width="1.8"/>'
        f'<text x="{pad_l + 103}" y="16">Total Fit</text>'
        f'<line x1="{pad_l + 158}" y1="13" x2="{pad_l + 172}" y2="13" stroke="#2563eb" stroke-width="2.0"/>'
        f'<text x="{pad_l + 176}" y="16">Magnetic</text>'
        f'<line x1="{pad_l + 234}" y1="13" x2="{pad_l + 248}" y2="13" stroke="#d97706" stroke-width="1.5" stroke-dasharray="3,2"/>'
        f'<text x="{pad_l + 252}" y="16">Elastic</text>'
        f'<line x1="{pad_l + 298}" y1="13" x2="{pad_l + 312}" y2="13" stroke="#64748b" stroke-width="1.5" stroke-dasharray="5,3"/>'
        f'<text x="{pad_l + 316}" y="16">Background</text>'
        f'</g></svg>'
    )


def _render_convergence_svg(result: Any) -> str:
    w, h = 540, 320
    pad_l, pad_r, pad_t, pad_b = 54, 22, 26, 44
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    if not result.has_timing:
        pts = [
            (float(fe.frame_index), fe.peak_se_mev)
            for fe in result.frames
            if not fe.excluded and fe.peak_se_mev is not None and np.isfinite(fe.peak_se_mev)
        ]
    else:
        pts = [
            (float(fe.elapsed_s) / 60.0, fe.peak_se_mev)
            for fe in result.frames
            if not fe.excluded
            and fe.elapsed_s is not None
            and fe.peak_se_mev is not None
            and np.isfinite(fe.peak_se_mev)
        ]
    if not pts:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Uncertainty convergence">'
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>'
            f'<text x="{w / 2:.0f}" y="{h / 2:.0f}" font-size="13" text-anchor="middle" fill="#64748b">'
            'Peak uncertainty unresolved in current frames</text></svg>'
        )

    ts = np.array([p[0] for p in pts], dtype=float)
    ses = np.array([p[1] for p in pts], dtype=float)
    x0 = 0.0
    t_forecast_end = ts[-1]
    if result.has_timing and result.estimated_remaining_min is not None and result.estimated_remaining_min > 0.0:
        t_forecast_end = min(ts[-1] + result.estimated_remaining_min, max(ts[-1] * 2.5, result.planned_minutes))
    x1 = max(float(t_forecast_end) * 1.08, float(ts[-1]) * 1.25, 1.0)
    y0 = 0.0
    y1 = max(float(np.max(ses)) * 1.18, result.target_se_mev * 1.6, 1.0)

    def sx(v: float) -> float:
        return pad_l + (v - x0) / max(x1 - x0, 1e-12) * pw

    def sy(v: float) -> float:
        return pad_t + ph - (v - y0) / max(y1 - y0, 1e-12) * ph

    grid_lines = []
    for xv in np.linspace(x0, x1, 6):
        px = sx(float(xv))
        grid_lines.append(
            f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{px:.1f}" y="{pad_t + ph + 16}" font-size="10" text-anchor="middle" fill="#475569">{xv:.1f}</text>'
        )
    for yv in np.linspace(y0, y1, 5):
        py = sy(float(yv))
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{py + 3:.1f}" font-size="10" text-anchor="end" fill="#475569">{yv:.1f}</text>'
        )

    target_y = sy(result.target_se_mev)
    se_line = _svg_polyline(ts, ses, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
    circles = "".join(
        f'<circle cx="{sx(float(t)):.1f}" cy="{sy(float(s)):.1f}" r="4" fill="#2563eb"/>'
        for t, s in zip(ts, ses)
    )

    forecast_poly = ""
    if result.has_timing and ts[-1] > 0.0:
        c_est = float(ses[-1] * np.sqrt(ts[-1]))
        tf = np.linspace(max(float(ts[0]) * 0.8, 0.05), x1, 40)
        sf = np.minimum(c_est / np.sqrt(tf), y1)
        forecast_pts = _svg_polyline(tf, sf, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
        forecast_poly = f'<polyline points="{forecast_pts}" fill="none" stroke="#94a3b8" stroke-dasharray="4,3" stroke-width="1.4"/>'

    x_label = "Elapsed Exposure (min)" if result.has_timing else "Frame Index (timing unavailable)"
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Peak SE convergence">'
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>'
        f'{"".join(grid_lines)}'
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>'
        f'<line x1="{pad_l}" y1="{target_y:.1f}" x2="{pad_l + pw}" y2="{target_y:.1f}" '
        'stroke="#16a34a" stroke-dasharray="6,3" stroke-width="1.5"/>'
        f'<text x="{pad_l + pw - 4}" y="{max(pad_t + 12, target_y - 5):.1f}" font-size="10" text-anchor="end" fill="#15803d">'
        f'Target SE {result.target_se_mev:.1f} meV</text>'
        f'{forecast_poly}'
        f'<polyline points="{se_line}" fill="none" stroke="#2563eb" stroke-width="2.2"/>'
        f'{circles}'
        f'<text x="{pad_l + pw / 2:.1f}" y="{h - 8}" font-size="11" text-anchor="middle" fill="#334155">{x_label}</text>'
        f'<text x="16" y="{pad_t + ph / 2:.1f}" font-size="11" text-anchor="middle" fill="#334155" '
        f'transform="rotate(-90 16 {pad_t + ph / 2:.1f})">Peak Uncertainty SE (meV)</text>'
        f'<g font-size="10" fill="#334155">'
        f'<line x1="{pad_l + 6}" y1="13" x2="{pad_l + 20}" y2="13" stroke="#2563eb" stroke-width="2.2"/>'
        f'<text x="{pad_l + 24}" y="16">Measured Peak SE</text>'
        f'<line x1="{pad_l + 128}" y1="13" x2="{pad_l + 142}" y2="13" stroke="#94a3b8" stroke-dasharray="4,3" stroke-width="1.5"/>'
        f'<text x="{pad_l + 146}" y="16">1/sqrt(t) Forecast</text>'
        f'</g></svg>'
    )


def render_live_report_html(result: Any) -> str:
    """Render a self-contained zero-CDN offline HTML live QC dashboard."""
    palette = {
        "STOP_ENOUGH": ("#15803d", "#dcfce7", "#86efac"),
        "CONTINUE": ("#1d4ed8", "#dbeafe", "#93c5fd"),
        "CHECK_INSTRUMENT": ("#b45309", "#fef3c7", "#fcd34d"),
        "SWITCH_SPOT_OR_ENERGY": ("#b91c1c", "#fee2e2", "#fca5a5"),
    }
    fg, bg, border = palette.get(result.decision, ("#334155", "#f1f5f9", "#cbd5e1"))

    def fmt(val: float | None, spec: str = ".2f", suffix: str = "") -> str:
        if val is None or not np.isfinite(val):
            return "—"
        return f"{val:{spec}}{suffix}"

    if result.decision == "STOP_ENOUGH":
        headline_metric = (
            f"Estimated {result.minutes_saved:.1f} min saved (vs {result.planned_minutes:.1f} min plan)"
            if result.minutes_saved is not None
            else "Peak converged (timing unavailable; minutes saved not computed)"
        )
    elif result.decision == "CONTINUE":
        headline_metric = f"Estimated remaining: {fmt(result.estimated_remaining_min, '.1f', ' min')}"
    elif result.decision == "CHECK_INSTRUMENT":
        headline_metric = f"Hygiene alerts: {', '.join(result.hygiene_flags) or 'Review required'}"
    else:
        headline_metric = (
            f"Elapsed {fmt(result.elapsed_min, '.1f', ' min')} — consider switching spot or incident energy"
        )

    reason_items = "".join(f"<li>{html.escape(r)}</li>" for r in result.reasons)
    caveat_box = (
        f'<div class="caveat"><strong>Physical-Dispersion Guard:</strong> '
        f"{html.escape(result.physical_dispersion_caveat)}</div>"
        if result.physical_dispersion_caveat
        else ""
    )

    rows_html = []
    for fe in result.frames:
        row_cls = ' class="excluded"' if fe.excluded else ""
        flags_txt = ", ".join(fe.flags) if fe.flags else ("OK" if fe.fit_valid else "LOW_SNR")
        rows_html.append(
            f"<tr{row_cls}>"
            f"<td>{fe.frame_index}</td>"
            f"<td>{html.escape(fe.frame_id)}</td>"
            f"<td>{fmt(fe.elapsed_s, '.0f')}</td>"
            f"<td>{fmt(fe.i0_ratio, '.2f', 'x')}</td>"
            f"<td>{fmt(fe.zero_shift_mev, '+.2f')}</td>"
            f"<td>{fmt(fe.peak_mev, '.1f')}</td>"
            f"<td>{fmt(fe.peak_se_mev, '.2f')}</td>"
            f"<td>{fe.snr:.1f}</td>"
            f"<td>{fmt(fe.chi2_red, '.2f')}</td>"
            f"<td>{html.escape(flags_txt)}</td>"
            "</tr>"
        )

    spec_svg = _render_spectrum_svg(result)
    conv_svg = _render_convergence_svg(result)
    snr_rate_txt = (
        f" ({result.latest_snr_per_sqrt_min:.1f}/&radic;min)"
        if result.latest_snr_per_sqrt_min is not None
        else ""
    )
    saved_or_rem_txt = (
        (f"{result.minutes_saved:.1f}m saved" if result.minutes_saved is not None else "N/A (no timing)")
        if result.decision == "STOP_ENOUGH"
        else fmt(result.estimated_remaining_min, ".1f", " min")
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MatterCU Live RIXS Triage — {html.escape(result.decision)}</title>
<style>
  :root {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; background: #f8fafc; }}
  body {{ margin: 0; padding: 20px; max-width: 1240px; margin-inline: auto; }}
  .banner {{ background: {bg}; border: 2px solid {border}; color: {fg}; border-radius: 12px; padding: 18px 22px; margin-bottom: 18px; }}
  .banner-top {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; }}
  .decision {{ font-size: 28px; font-weight: 800; letter-spacing: 0.03em; margin: 0; }}
  .sub {{ font-size: 15px; font-weight: 600; }}
  .banner ul {{ margin: 10px 0 0 18px; padding: 0; font-size: 14px; color: #1e293b; }}
  .caveat {{ background: #fffbeb; border-left: 4px solid #d97706; padding: 10px 14px; border-radius: 6px; margin-bottom: 16px; font-size: 13px; color: #78350f; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
  .charts {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; margin-bottom: 18px; }}
  @media (max-width: 900px) {{ .charts {{ grid-template-columns: 1fr; }} }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
  .card h2 {{ font-size: 14px; margin: 0 0 10px 0; color: #334155; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  tr.excluded {{ background: #fef2f2; color: #991b1b; }}
  footer {{ margin-top: 16px; font-size: 12px; color: #64748b; }}
</style>
</head>
<body>
  <section class="banner">
    <div class="banner-top">
      <h1 class="decision">{html.escape(result.decision)}</h1>
      <div class="sub">{html.escape(headline_metric)}</div>
    </div>
    <ul>{reason_items}</ul>
  </section>
  {caveat_box}
  <section class="kpis">
    <div class="kpi"><div class="kpi-label">Elapsed Time</div><div class="kpi-val">{fmt(result.elapsed_min, '.2f', ' min')}</div></div>
    <div class="kpi"><div class="kpi-label">Magnetic Peak</div><div class="kpi-val">{fmt(result.latest_peak_mev, '.1f')} &plusmn; {fmt(result.latest_peak_se_mev, '.2f')} meV</div></div>
    <div class="kpi"><div class="kpi-label">Magnetic SNR</div><div class="kpi-val">{result.latest_snr:.1f}{snr_rate_txt}</div></div>
    <div class="kpi"><div class="kpi-label">Elastic / Target</div><div class="kpi-val">{fmt(result.latest_elastic_to_target_ratio, '.1f', 'x')}</div></div>
    <div class="kpi"><div class="kpi-label">Frames (Mode)</div><div class="kpi-val">{result.n_frames_valid}/{result.n_frames_total} ({html.escape(result.detected_frame_mode)})</div></div>
    <div class="kpi"><div class="kpi-label">Remaining / Saved</div><div class="kpi-val">{saved_or_rem_txt}</div></div>
  </section>
  <section class="charts">
    <div class="card">
      <h2>Latest Cumulative Spectrum &amp; Single-Polarization Fit Decomposition</h2>
      {spec_svg}
    </div>
    <div class="card">
      <h2>Peak Uncertainty Convergence &amp; 1/&radic;t Forecast</h2>
      {conv_svg}
    </div>
  </section>
  <section class="card">
    <h2>Frame-by-Frame Live QC Log</h2>
    <table>
      <thead>
        <tr>
          <th>#</th><th>Frame ID</th><th>Elapsed (s)</th><th>I0 Ratio</th>
          <th>Zero Shift (meV)</th><th>Peak (meV)</th><th>Peak SE (meV)</th>
          <th>SNR</th><th>&chi;&sup2;<sub>red</sub></th><th>Status / Flags</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </section>
  <footer>
    MatterCU Fast Measurement Live QC &bull; Resolution {result.resolution_mev:.1f} meV FWHM &bull;
    T = {result.temperature_k:.1f} K &bull; Target window [{result.target_window_mev[0]:.0f}, {result.target_window_mev[1]:.0f}] meV &bull;
    Duplicates skipped: {result.n_duplicates_skipped} &bull; Offline self-contained report (no external assets)
  </footer>
</body>
</html>
"""
