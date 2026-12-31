"""Offline English screenshot reader. Numeric captions and plot coordinates are separate."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import unicodedata
import numpy as np

_NUM = r"([+-]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)"
_SEP = r"\s*[:=]\s*"
_CHARS = str.maketrans({"−": "-", "–": "-", "﹣": "-", "º": "°"})
_DIRS = []


@lru_cache(maxsize=1)
def _reader():
    if sys.platform != "darwin":
        raise RuntimeError(
            "Native OCR needs macOS Vision and swiftc. OCR JSON can be replayed on other platforms."
        )
    tmp = tempfile.TemporaryDirectory(prefix="mattercu-ocr-")
    _DIRS.append(tmp)
    d = Path(tmp.name)
    exe = d / "vision"
    src = Path(__file__).with_name("read_screen.swift")
    res = subprocess.run(
        [
            "swiftc",
            "-module-cache-path",
            str(Path(tempfile.gettempdir()) / "mattercu-vision-modules"),
            str(src),
            "-o",
            str(exe),
        ],
        capture_output=True,
        timeout=200,
    )
    if res.returncode:
        raise RuntimeError(
            "Could not compile local Vision reader. Check the macOS command line tools."
        )
    return exe


def recognize(image, *, engine=None):
    buff = io.BytesIO()
    image.save(buff, format="PNG")
    r = subprocess.run(
        [str(engine or _reader())],
        input=buff.getvalue(),
        capture_output=True,
        timeout=30,
    )
    if r.returncode:
        raise RuntimeError("Local macOS Vision did not return OCR results.")
    return json.loads(r.stdout)


def _normal(text):
    return unicodedata.normalize("NFKC", text).translate(_CHARS).strip()


def _lines(tokens):
    # Merge nearby label/value pairs only when they are on the same row.
    groups = []
    for token in sorted(tokens, key=lambda v: v["box"][1]):
        x, y, r, b = token["box"]
        cy = (y + b) / 2
        g = next((z for z in groups if abs(z[0] - cy) < 0.38 * min(z[1], b - y)), None)
        if g is None:
            g = [cy, b - y, []]
            groups.append(g)
        g[2].append((x, r, _normal(token["text"]), token["score"]))
    for cy, h, items in groups:
        line = ""
        right = -1
        score = 1.0
        for x, r, t, s in sorted(items):
            if line and (x - right > 0.032 or x < right - 0.01):
                yield line, score
                line = ""
                score = 1.0
            line = (line + " " + t).strip()
            score = min(score, s)
            right = r
        if line:
            yield line, score


def captions(tokens):
    fields = {}
    alerts = []
    evidence = {}
    lines = list(_lines(tokens))
    text = "\n".join(t for t, _ in lines)

    def find(name, pattern, convert=float, critical=False):
        matches = [
            (m.group(1), s) for t, s in lines for m in re.finditer(pattern, t, re.I)
        ]
        if not matches:
            return
        try:
            values = {convert(v) for v, s in matches}
            if len(values) != 1 or not all(
                math.isfinite(v) for v in values if not isinstance(v, str)
            ):
                raise ValueError()
        except (ValueError, OverflowError):
            alerts.append("ambiguous_" + name)
            return
        confidence = min(v[1] for v in matches)
        if critical and confidence < 0.8:
            alerts.append("low_confidence_" + name)
        fields[name] = values.pop()
        evidence[name] = [matches[0][0], round(confidence, 3)]

    # Mask the entire scattering-angle label first, including spaced "2 theta".
    end = r"(?=$|[°\s;,])"
    scatter = r"(?<!\w)(?:tth|2\s*(?:th(?:eta)?|θ)|two[ -]?theta)"
    find("tth", scatter + _SEP + _NUM + end)
    lines = [
        (re.sub(scatter + "(?=" + _SEP + ")", "SCATTER", t, flags=re.I), s)
        for t, s in lines
    ]
    find("th", r"(?<!\w)(?:th(?:eta)?|θ)" + _SEP + _NUM + end, critical=True)
    find("offset", r"\bth\s+offset" + _SEP + _NUM + end)
    for k in "xyz":
        find(k, r"(?<!\w)" + k + _SEP + _NUM + r"\s*mm\b")
    find("energy_ev", r"\b(?:AGM|incident energy|E_in)" + _SEP + _NUM + r"\s*eV\b")
    find("pol", r"\bpol(?:arization)?" + _SEP + r"(pi|sigma|lh|lv)\b", str.lower)
    find("temp_k", r"\b(?:sample temperature|temp|T)" + _SEP + _NUM + r"\s*K\b")
    # The live instantaneous meter is not the average over a frame.
    find("i0_A", r"(?<!\w)(?:I|l)[o0]" + _SEP + _NUM + r"\s*(?:Amp|A)\b")
    find(
        "mean_i0",
        r"\b(?:mean|avg)\s*(?:i|l|1)[o0]"
        + _SEP
        + _NUM
        + r"(?:\s*(?:Amp|A))?(?=\s*(?:$|[,;|]))",
        critical=True,
    )
    find(
        "seconds",
        r"\b(?:exposure(?:\s+time)?|dwell|live time|exp)"
        + _SEP
        + _NUM
        + r"\s*(?:s|sec(?:onds?)?)\b",
        critical=True,
    )
    find(
        "counts",
        r"(?<!\w)(?:raw|roi|total|gross)(?:\s+roi)?\s+counts"
        + _SEP
        + r"(\d+)(?![.,]\d)(?=\s*(?:$|[;|]))",
        int,
        True,
    )
    find(
        "frame",
        r"\b(?:frame(?:\s+(?:id|number))?|file number)\s*[:=#]\s*(\d{1,12})(?![.\d/])",
        int,
        True,
    )
    find("window", r"\b(?:roi|window)\s+(?:id|name)" + _SEP + r"([\w-]+)", str.lower)
    find(
        "progress",
        r"(?:Taking RIXS data[ .]*|frame\s*[:=]?\s*)(\d+\s*/\s*\d+)",
        lambda v: v.replace(" ", ""),
    )

    def test(p):
        return bool(re.search(p, text, re.I))

    fields["magpie"] = test(r"blue\s*magpie|taking RIXS data")
    fields["running"] = test(
        r"\b(?:taking RIXS data|acquiring|in progress|remaining time|running|collecting|pending|unfinished|incomplete)\b"
    )
    fields["complete"] = test(
        r"\b(?:status|state|acquisition)\s*[:=]\s*(?:complete[d]?|finished|done)\b"
    )
    fields["independent"] = test(
        r"\b(?:independent|single)[ -]?(?:frame|exposure)\b|\bmode\s*[:=]\s*independent\b"
    )
    if test(
        r"\b(?:cumulative|accumulated|summed|integrated frames|saturated|aborted|shutter closed|exposure failed|clipped|log scale|logarithmic)\b"
    ):
        alerts.append("unsafe_frame")
    if (
        test(
            r"\b(?:rate|counts?\s*/\s*s|cps|adu|normalized|normalised|subtracted|smoothed|net counts)\b"
        )
        and "counts" in fields
    ):
        alerts.append("ambiguous_units")
    if test(r"\b(?:mean|avg)\s*(?:i|l|1)[o0]\b") and "mean_i0" not in fields:
        alerts.append("bad_flux")
    if (
        fields.get("mean_i0", 1) <= 0
        or fields.get("seconds", 1) <= 0
        or fields.get("i0_A", 1) <= 0
    ):
        alerts.append("nonpositive_scale")
    if "progress" in fields:
        a, b = map(int, fields["progress"].split("/"))
        if a != b:
            fields["running"] = True
    fields["unit"] = (
        "meV"
        if test(r"\b(?:energy\s*)?loss\s*[\[(]?\s*mev\b")
        else "pixel"
        if test(r"\by[- ]?pixel\b")
        else "display"
    )
    fields["evidence"] = evidence
    return fields, alerts


def _scale(ticks):
    # At least three collinear, monotone labels, respecting all the labels.
    ticks = sorted(ticks)
    if len(ticks) < 3:
        return None
    x, y = np.array(ticks).T
    if np.ptp(x) < 40 or not (np.all(np.diff(y) > 0) or np.all(np.diff(y) < 0)):
        return None
    m, b = np.polyfit(x, y, 1)
    err = np.max(np.abs((y - b) / m - x))
    if err > max(1.9, 0.007 * np.ptp(x)):
        return None
    return float(m), float(b), float(err)


def _ticks(tokens, w, h, magpie):
    pts = []
    for t in tokens:
        if t["score"] < 0.45:
            continue
        x, y, r, b = t["box"]
        if magpie and (x < 0.465 or y < 0.57 or b > 0.907):
            continue
        v = _normal(t["text"]).strip().rstrip(".- ").rstrip()
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", v):
            pts.append(((x + r) * w / 2, (y + b) * h / 2, float(v), r * w))
    axes = []
    for u, v, _, _ in pts:
        row = [(x, z) for x, y, z, j in pts if abs(y - v) < max(3, h * 0.006)]
        sx = _scale(row)
        if sx is None or sx[0] <= 0 or np.ptp([p[0] for p in row]) < w * 0.23:
            continue
        lo = min(x for x, _ in row)
        for _, _, _, edge in pts:
            col = [
                (y, z)
                for x, y, z, j in pts
                if abs(j - edge) < max(8, w * 0.022)
                and y < v - h * 0.022
                and x < lo + w * 0.01
            ]
            sy = _scale(col)
            if sy is None or sy[0] >= 0 or np.ptp([p[0] for p in col]) < h * 0.09:
                continue
            axes.append(
                (
                    len(row) + len(col),
                    sx,
                    sy,
                    lo,
                    max(x for x, _ in row),
                    min(y for y, _ in col),
                    v,
                )
            )
    return max(axes, default=None)


def graph(image, tokens, fields):
    """Digitise a single chromatic trace only. Never output raw photons."""
    w, h = image.size
    axes = _ticks(tokens, w, h, fields["magpie"])
    if axes is None:
        return None, "axes"
    n, sx, sy, left, right, top, bottom = axes
    x0, x1 = round(left), round(right)
    y0, y1 = max(0, round(top - 0.07 * h)), round(bottom - 0.012 * h)
    rgb = np.array(image.crop((x0, y0, x1 + 1, y1)), dtype=float)
    sat = rgb.max(2) - rgb.min(2)
    colour = (sat > 54) & (rgb.max(2) > 92)
    if not 0.0005 < colour.mean() < 0.18:
        return None, "not_line"
    cols = colour.sum(0)
    if np.mean(cols > 0) < 0.97:
        return None, "gaps"
    # Reject two colours or two vertically separated lines.
    rgbnorm = (rgb - rgb.min(2)[:, :, None]) / np.maximum(1, sat[:, :, None])
    chroma = rgbnorm[colour]
    if (
        np.mean(np.linalg.norm(chroma - np.median(chroma, axis=0), axis=1) > 0.45)
        > 0.08
    ):
        return None, "mixed_traces"
    rows = np.arange(y1 - y0)[:, None]
    low = np.where(colour, rows, y1).min(0)
    high = np.where(colour, rows, -1).max(0)
    if np.mean((high - low + 1 - cols) > 4) > 0.02:
        return None, "split_trace"
    if (low <= 1).sum() > 1 or (high >= len(rows) - 2).sum() > 1:
        return None, "clipped"
    ok = np.where(cols > 0)[0]
    if np.max(np.diff(ok)) > max(5, len(cols) * 0.02):
        return None, "gaps"
    y = (rows * colour * sat).sum(0) / np.maximum((colour * sat).sum(0), 1)
    x = (ok + x0) * sx[0] + sx[1]
    v = (y[ok] + y0) * sy[0] + sy[1]
    if np.ptp(v) < abs(sy[0]) * 8:
        return None, "no_contrast"
    grid = np.linspace(x[0], x[-1], 256)
    curve = np.interp(grid, x, v)
    return dict(
        x=grid.round(4).tolist(),
        y=curve.round(5).tolist(),
        unit=fields["unit"],
        tick_count=n,
        resid_px=round(max(sx[2], sy[2]), 3),
        peak_display=round(float(x[v.argmax()]), 3),
        quantity="display_only",
    ), None


def inspect_screen(data, theta, *, engine=None, tokens=None):
    from PIL import Image, ImageOps

    if (
        isinstance(theta, bool)
        or not math.isfinite(float(theta))
        or abs(float(theta)) > 360
    ):
        raise ValueError("请输入有效样品角。")
    if len(data) > 12_000_000:
        raise ValueError("截图过大，请使用 12 MB 以内的 PNG 或 JPEG。")
    with Image.open(io.BytesIO(data)) as im:
        if (
            im.width * im.height > 16_000_000
            or im.format not in ("PNG", "JPEG")
            or min(im.size) < 80
        ):
            raise ValueError("请保留完整坐标与读数，使用 PNG 或 JPEG。")
        image = ImageOps.exif_transpose(im).convert("RGB")
    sha = hashlib.sha256(image.tobytes()).hexdigest()
    if tokens is None:
        tokens = recognize(image, engine=engine)
    f, bad = captions(tokens)
    trace, reason = graph(image, tokens, f)
    if "th" not in f:
        bad.append("no_th")
    elif abs(f["th"] - float(theta)) > 0.0500001:
        bad.append("angle_mismatch")
    if f["running"]:
        bad.append("acquiring")
    elif not f["complete"]:
        bad.append("no_end")
    if "frame" not in f:
        bad.append("no_frame")
    raw = "counts" in f and "seconds" in f and f["independent"] and not f["magpie"]
    if trace is None and reason in ("mixed_traces", "split_trace", "gaps", "clipped"):
        bad.append("ambiguous_graph")
    if not raw and not trace:
        bad.append("no_data")
    if not raw and reason is None and not f["independent"]:
        bad.append("no_mode")
    kind = "raw" if raw else "curve" if trace else "unknown"
    return dict(
        theta=float(theta),
        sha=sha,
        fields=f,
        trace=trace,
        trace_error=reason,
        kind=kind,
        flags=bad,
        usable=not bad,
        spatially_verified=False,
    )
