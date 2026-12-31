"""Offline sample-alignment, camera, angle-guide, and screenshot CLI subcommands."""

from __future__ import annotations

import base64
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from .._io import _save
from ..angle_guide import advise_angle
from ..positioning import Locator, Review, assess_witness, calibrate, check_outline
from ..screen_policy import advise_screens, policy
from ..screen_read import inspect_screen
from ..stripe import (
    COLOURS,
    View,
    check_camera_origin,
    check_return,
    fit_camera,
    register_views,
    segment_bands,
    segment_stripe,
    stripe_correction,
)

__all__ = [
    "add_field_parsers",
    "add_locate_parser",
    "add_screen_parser",
    "replay_location",
    "run_guide",
    "run_locate",
    "run_screen",
    "run_stripe",
    "serve",
]


# ---------------------------------------------------------------------------
# Marker-based sample location replay (`locate`)
# ---------------------------------------------------------------------------


def add_locate_parser(actions):
    p = actions.add_parser(
        "locate", help="Replay marker calibration and same-area checks (advisory only)."
    )
    p.add_argument("input", type=Path, help="One mount, see docs/rixs_positioning.md")
    p.add_argument("--out", type=Path, required=True, help="Fresh output directory")


class _Missing(Exception):
    pass


def replay_location(doc):
    if not isinstance(doc, dict) or doc.get("category") not in (
        "synthetic",
        "unverified_prediction",
    ):
        raise ValueError("need a synthetic or unverified_prediction location log")
    mount = doc.get("mount_id")
    target = doc.get("target_id")
    if not all(isinstance(s, str) and s.strip() for s in (mount, target)):
        raise ValueError("need mount and target identifiers")
    angles = np.asarray(doc.get("angles_deg"), float)
    records = doc.get("packets", [])
    checks = doc.get("witnesses", {})
    if (
        angles.ndim != 1
        or not len(angles)
        or not np.isfinite(angles).all()
        or not isinstance(records, list)
        or not isinstance(checks, dict)
        or any(str(k) not in {str(i) for i in range(len(angles))} for k in checks)
    ):
        raise ValueError("invalid angles, packets or witnesses")
    state = dict(mount_id=mount, target_id=target, advisory=True, consumed=0)
    rows = []
    pending = []
    index = -1

    def receive(p):
        j = state["consumed"]
        if len(records) == j:
            state.update(
                status="pending",
                batch=p.name,
                theta_deg=p.theta_deg,
                index=index,
                seconds=p.seconds,
                focus=p.focus,
                n=len(p.xyz_mm),
            )
            pending.extend(dict(x_mm=x, y_mm=y, z_mm=z) for x, y, z in p.xyz_mm)
            raise _Missing()
        packet = records[j]
        if (
            not isinstance(packet, dict)
            or packet.get("name") != p.name
            or packet.get("theta_deg") != p.theta_deg
            or packet.get("seconds") != p.seconds
            or packet.get("index") != index
            or packet.get("mount_id") != mount
        ):
            raise ValueError(f"unexpected batch {j}")
        xyz = np.asarray(packet.get("xyz_mm"), float)
        if (
            xyz.shape != p.xyz_mm.shape
            or not np.isfinite(xyz).all()
            or np.max(np.abs(xyz - p.xyz_mm)) > 0.005
            or (xyz < loc.low).any()
            or (xyz > loc.high).any()
        ):
            raise ValueError(f"readback mismatch at batch {j}")
        state["consumed"] += 1
        return packet.get("counts")

    try:
        pivot = calibrate(doc.get("reference"))
        state["calibration"] = asdict(pivot)
        loc = Locator(
            pivot,
            doc.get("limits_mm"),
            float(doc.get("focus_sigma_mm", np.nan)),
            receive,
            edge_method=doc.get("edge_method", "change"),
        )
        state["registration"] = loc.register()
        if "outline" in doc:
            state["outline"] = check_outline(
                state["registration"], doc["outline"], mount_id=mount, target_id=target
            )
        for index, angle in enumerate(angles):
            row = dict(
                index=index,
                theta_deg=float(angle),
                status="review",
                reason="",
                x_mm=None,
                y_mm=None,
                z_mm=None,
                dx_um=None,
                dy_um=None,
                dz_um=None,
            )
            try:
                guess = loc.recover(angle)
                status = assess_witness(
                    guess,
                    checks.get(str(index)),
                    mount_id=mount,
                    target_id=target,
                    index=index,
                )
                if status == "review":
                    raise Review("independent area check failed")
                x, y, z = guess["xyz_mm"]
                dx, dy, dz = guess["correction_um"]
                row.update(
                    status=status, x_mm=x, y_mm=y, z_mm=z, dx_um=dx, dy_um=dy, dz_um=dz
                )
            except Review as exc:
                row["reason"] = str(exc)
            rows.append(row)
        state["status"] = (
            "complete" if all(r["status"] != "review" for r in rows) else "review"
        )
    except _Missing:
        pass
    except Review as exc:
        state.update(status="review", reason=str(exc))
    if state["consumed"] != len(records) or set(checks) - {
        str(r["index"]) for r in rows
    }:
        raise ValueError("unconsumed batch or premature witness")
    state["counts"] = {
        key: sum(r["status"] == key for r in rows)
        for key in ("review", "candidate", "corroborated")
    }
    return state, rows, pending


def run_locate(args):
    doc = json.loads(args.input.read_text(encoding="utf-8-sig"))
    state, rows, pending = replay_location(doc)
    tables = {}
    if rows:
        tables["locations.csv"] = rows
    if pending:
        tables["pending.csv"] = pending
    return _save(args, tables, data_category=doc["category"], **state)


# ---------------------------------------------------------------------------
# Manual angle-feedback and conditional camera workflows (`guide`, `stripe`)
# ---------------------------------------------------------------------------


def add_field_parsers(actions):
    for name, description in (
        ("guide", "Return one QC step from angle/result pairs, without motor access."),
        ("stripe", "Segment a photo or replay a calibrated image log."),
    ):
        p = actions.add_parser(name, help=description)
        p.add_argument("input", type=Path)
        p.add_argument("--out", required=True, type=Path)
        if name == "stripe":
            p.add_argument(
                "--target",
                choices=COLOURS,
                default=None,
                help="One unique hue for a standalone photo",
            )


def _category(doc):
    if not isinstance(doc, dict) or doc.get(
        "category", "unverified_prediction"
    ) not in ("synthetic", "unverified_prediction"):
        raise ValueError("expected a synthetic or unverified_prediction log")
    return doc.get("category", "unverified_prediction")


def run_guide(args):
    doc = json.loads(args.input.read_text(encoding="utf-8-sig"))
    source = _category(doc)
    out = advise_angle(doc)
    return _save(
        args, {"step.csv": [out]}, advisory=True, data_category=source, next_step=out
    )


def _load(path):
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def _file(base, name):
    if not isinstance(name, str) or not name:
        raise ValueError("image path required")
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("use only images in the session folder")
    return path


def _replay(doc, base, state, rows):
    if not isinstance(doc.get("mount_id"), str) or not doc["mount_id"].strip():
        raise ValueError("one mount_id required per log")
    target = doc.get("target")
    if target not in COLOURS:
        raise ValueError("explicit target hue required for calibrated tracking")
    lim = np.asarray(doc.get("limits_mm"), float)
    if lim.shape != (2, 3) or not np.isfinite(lim).all() or (lim[0] >= lim[1]).any():
        raise ValueError("need a valid XYZ box")

    def allowed(coords):
        xyz = np.asarray(coords, float)
        if (
            xyz.shape != (3,)
            or not np.isfinite(xyz).all()
            or (xyz < lim[0]).any()
            or (xyz > lim[1]).any()
        ):
            raise Review("outside coordinate box")
        return xyz

    cache = {}

    def read(item):
        if not isinstance(item, dict):
            raise ValueError("expected one view")
        name = item.get("image")
        p = _file(base, name)
        if p in cache:
            raise ValueError("duplicate image")
        cache[p] = hashlib.sha256(p.read_bytes()).hexdigest()
        if cache[p] in state["hashes"].values():
            raise ValueError("duplicated image content")
        state["hashes"][name] = cache[p]
        a = _load(p)
        shape = list(a.shape[:2])
        if state.setdefault("image_shape", shape) != shape:
            raise Review("camera resolution changed")
        return a

    def parse(row):
        if not isinstance(row, dict):
            raise ValueError("expected camera view")
        return View(
            float(row.get("theta_deg", np.nan)),
            allowed(row.get("xyz_mm")),
            segment_stripe(read(row), target),
        )

    pivot = calibrate(doc.get("reference"))
    training = []
    for r in doc.get("calibration", []):
        if not isinstance(r, dict):
            raise ValueError("expected calibration record")
        allowed(r.get("xyz_mm"))
        training.append(dict(r, image=read(r)) if "image" in r else r)
    camera = fit_camera(pivot, training)
    state.update(
        frame=pivot.frame,
        mount_id=doc["mount_id"],
        target=target,
        camera_holdout_um=camera.holdout_um,
        camera_px_per_mm=camera.matrix.tolist(),
        camera_origin_px=camera.origin.tolist(),
    )
    visits = [parse(r) for r in doc.get("views", [])]
    reg = register_views(pivot, camera, visits)
    state["registration"] = reg.summary()
    previous = -1
    for item in doc.get("returns", []):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("index"), int)
            or isinstance(item.get("index"), bool)
            or item["index"] <= previous
        ):
            raise ValueError("ordered unique return indices required")
        previous = item["index"]
        row = dict(
            index=previous,
            theta_deg=None,
            status="review",
            reason="",
            x_mm=None,
            y_mm=None,
            z_mm=None,
            anchor_error_um=None,
            estimated_surface_um=None,
            measured_depth_um=None,
        )
        try:
            view = parse(item.get("view"))
            row["theta_deg"] = view.theta_deg
            if "anchor_uv_px" in item:
                row["anchor_error_um"] = check_camera_origin(
                    camera, item["anchor_uv_px"]
                )
            elif doc.get("require_anchor") is True:
                raise Review("missing fixed camera reference")
            stage = stripe_correction(pivot, camera, reg, view)
            xyz = allowed(stage["xyz_mm"])
            status = stage["status"]
            if "settled" in item:
                last = parse(item["settled"])
                if last.theta_deg != view.theta_deg:
                    raise Review("mismatched settled angle")
                if abs(last.xyz_mm - xyz).max() > 0.12:
                    raise Review("unexpected final pose")
                if item.get("independent_depth") is not True:
                    raise Review("independent depth required")
                report = check_return(
                    pivot,
                    camera,
                    reg,
                    last,
                    depth_residual_um=float(item.get("depth_residual_um", np.nan)),
                    bound_um=float(item.get("bound_um", np.nan)),
                )
                row["estimated_surface_um"] = report["estimated_surface_um"]
                row["measured_depth_um"] = report["measured_depth_um"]
                status = report["status"]
                xyz = last.xyz_mm
            row.update(status=status, x_mm=xyz[0], y_mm=xyz[1], z_mm=xyz[2])
        except Review as err:
            row.update(reason=str(err))
        rows.append(row)
    state["status"] = (
        "review" if any(r["status"] == "review" for r in rows) else "replayed"
    )


def run_stripe(args):
    state = dict(advisory=True, hashes={}, data_category="unverified_prediction")
    tables = {}
    mask = bands = None
    try:
        if args.input.suffix.lower() == ".json":
            doc = json.loads(args.input.read_text(encoding="utf-8-sig"))
            state["data_category"] = _category(doc)
            if args.target and args.target != doc.get("target"):
                raise ValueError("target must match log")
            rows = []
            _replay(doc, args.input.parent, state, rows)
            if rows:
                tables["tracking.csv"] = rows
        else:
            image = _load(args.input)
            if args.target is None:
                bands = segment_bands(image)
                body, labels = bands
                summary = dict(
                    outline_pixels=int(body.sum()),
                    band_pixels={
                        c: int((labels == i + 1).sum()) for i, c in enumerate(COLOURS)
                    },
                )
                state.update(status="segmented", photo=summary, depth_verified=False)
            else:
                mask = segment_stripe(image, args.target)
                bands = (mask.outline, mask.labels)
                state.update(
                    status="pixels_only", photo=mask.summary(), depth_verified=False
                )
    except Review as err:
        state.update(status="review", reason=str(err))
    except ImportError as exc:
        raise ValueError(
            "install mattercu[vision] for RGB and subpixel registration"
        ) from exc
    if bands is not None:
        for name in ("outline.png", "bands.png", "target.png"):
            if (args.out / name).exists():
                raise ValueError("choose a fresh directory")
    status = _save(args, tables, **state)
    if bands is not None:
        from PIL import Image

        palette = np.array(
            [
                [0, 0, 0],
                [219, 65, 56],
                [236, 193, 56],
                [34, 179, 121],
                [55, 201, 213],
                [65, 107, 224],
                [203, 72, 190],
            ],
            np.uint8,
        )
        Image.fromarray(bands[0].astype(np.uint8) * 255).save(args.out / "outline.png")
        Image.fromarray(palette[bands[1]]).save(args.out / "bands.png")
        if mask is not None:
            Image.fromarray(mask.target.astype(np.uint8) * 255).save(
                args.out / "target.png"
            )
    return status


# ---------------------------------------------------------------------------
# Screenshot assistant (`screen`)
# ---------------------------------------------------------------------------


def add_screen_parser(actions):
    p = actions.add_parser(
        "screen",
        help="Review a screenshot or start the local angle-by-angle assistant.",
    )
    p.add_argument("input", type=Path, nargs="?")
    p.add_argument("--theta", type=float)
    p.add_argument(
        "--state",
        type=Path,
        help="Existing session.json with earlier confirmed readings",
    )
    p.add_argument(
        "--ocr",
        type=Path,
        help="Use previously exported Vision lines instead of running Vision",
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--serve", action="store_true")
    p.add_argument("--open-browser", action="store_true")


def _check(doc, record=None):
    cfg = policy(**doc.get("config", {"reorder": False}))
    history = doc.get("events", [])
    if not isinstance(history, list) or len(history) > 1200:
        raise ValueError("一次只接受一条扫描线的记录。")
    if record is not None:
        history = [*history, record]
    out = advise_screens(history, cfg)
    valid = out["accepted"] == len(history)
    session = dict(schema=10, config=cfg, events=history[: out["accepted"]])
    return dict(session=session, record=record, decision=out, valid=valid)


def run_screen(args):
    if args.serve:
        if args.input or args.out or args.theta is not None or args.ocr or args.state:
            raise ValueError("Use --serve alone, optionally with --open-browser.")
        return serve(args.open_browser)
    if args.input is None or args.theta is None or not args.out:
        raise ValueError("Use IMAGE --theta TH --out NEW_DIRECTORY or --serve.")
    doc = json.loads(args.state.read_text()) if args.state else {}
    tokens = json.loads(args.ocr.read_text()) if args.ocr else None
    if isinstance(tokens, dict):
        if (
            "sha" in tokens
            and tokens["sha"] != hashlib.sha256(args.input.read_bytes()).hexdigest()
        ):
            raise ValueError("OCR source mismatch.")
        tokens = tokens["tokens"]
    record = inspect_screen(args.input.read_bytes(), args.theta, tokens=tokens)
    result = _check(doc, record)
    args.out.mkdir(parents=True, exist_ok=False)
    for name in ("session", "decision", "record"):
        (args.out / (name + ".json")).write_text(
            json.dumps(result[name], indent=2, allow_nan=False)
        )
    if record["trace"]:
        g = record["trace"]
        with (args.out / "display.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["axis_" + g["unit"], "intensity_display_only"])
            w.writerows(zip(g["x"], g["y"]))
    print(json.dumps(result["decision"], ensure_ascii=False))
    return 0


def serve(open_browser=False, port=0):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import webbrowser

    screen_html_path = Path(__file__).resolve().parents[1] / "screen.html"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, content, status=200, typ="application/json"):
            data = (
                content
                if isinstance(content, bytes)
                else json.dumps(content, allow_nan=False).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", typ + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/" or self.headers.get("Host") != host:
                return self.send({}, 404)
            self.send(screen_html_path.read_bytes(), typ="text/html")

        def do_POST(self):
            if (
                self.path != "/read"
                or self.headers.get("Host") != host
                or self.headers.get("Origin") != url
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send({}, 403)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 1 <= n <= 24_000_000:
                    raise ValueError("请缩小图片或分开记录。")
                doc = json.loads(self.rfile.read(n))
                rec = None
                if "image" in doc:
                    image = base64.b64decode(doc["image"], validate=True)
                    rec = inspect_screen(image, doc["theta"])
                result = _check(doc, rec)
                self.send(result)
            except (
                ValueError,
                TypeError,
                RuntimeError,
                KeyError,
                AttributeError,
                OverflowError,
                OSError,
                IndexError,
                ZeroDivisionError,
                subprocess.SubprocessError,
            ) as err:
                self.send(dict(error=str(err)[:200] or "请核对输入"), 400)

    with HTTPServer(("127.0.0.1", port), Handler) as s:
        host = f"127.0.0.1:{s.server_port}"
        url = "http://" + host
        print("MatterCU 本机回传页  " + url + "   Ctrl+C 退出", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            s.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
