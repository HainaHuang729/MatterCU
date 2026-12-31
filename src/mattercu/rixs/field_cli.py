"""Manual angle-feedback and conditional camera workflows. Offline only."""
import hashlib
import json
from pathlib import Path
import numpy as np

from .angle_guide import advise_angle
from .positioning import calibrate, Review
from .scan_workflow import _save
from .stripe import (
    COLOURS,
    View,
    segment_stripe,
    segment_bands,
    fit_camera,
    register_views,
    stripe_correction,
    check_return,
    check_camera_origin,
)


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
