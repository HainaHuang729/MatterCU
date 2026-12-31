"""Replay offline positioning records in acquisition order. Never move hardware."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np

from .positioning import Locator, Review, calibrate, assess_witness, check_outline
from .scan_workflow import _save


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
