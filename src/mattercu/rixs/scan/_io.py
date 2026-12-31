"""Shared CSV/JSON I/O helpers for offline RIXS scan workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def json_safe(obj: Any) -> Any:
    """Recursively sanitize numpy scalars/arrays, paths, dataclasses, and non-finite floats for strict JSON."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [json_safe(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return json_safe(asdict(obj))
    return obj


def csv_cell(val: Any) -> Any:
    """Format a scalar or sequence value cleanly for CSV export."""
    if val is None:
        return ""
    if isinstance(val, (float, np.floating)):
        v = float(val)
        return v if math.isfinite(v) else ""
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (list, tuple)):
        return " | ".join(str(x) for x in val)
    return val


def write_csv_rows(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
    *,
    format_cells: bool = False,
) -> None:
    """Write rows to a new UTF-8-SIG CSV file (fail if path already exists)."""
    cols = list(fieldnames) if fieldnames is not None else (list(rows[0].keys()) if rows else [])
    with Path(path).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        if format_cells:
            for row in rows:
                writer.writerow({k: csv_cell(row.get(k)) for k in cols})
        else:
            for row in rows:
                writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in cols})


def input_fingerprint(path: Path) -> tuple[str, str]:
    """Return (name, sha256) for a single file or a directory of CSV files."""
    p = Path(path)
    if p.is_file():
        return p.name, hashlib.sha256(p.read_bytes()).hexdigest()
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".csv")
        h = hashlib.sha256()
        for f in files:
            h.update(f.name.encode("utf-8"))
            h.update(b"\0")
            h.update(f.read_bytes())
        return p.name, h.hexdigest()
    raise ValueError(f"Input path does not exist: {p}")


def _read(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(line for line in stream if not line.startswith("#"))
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not set(required) <= set(names):
            raise ValueError(f"Expected unique columns including {', '.join(required)}.")
        rows = list(reader)
    if not rows or any(
        None in row or not (row.get("scan_id") or "").strip() or any(v is None for v in row.values())
        for row in rows
    ):
        raise ValueError("Need nonempty scan IDs and well-formed CSV rows.")
    return rows


def _write(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save(args, outputs, **summary):
    meta = {k: v for k, v in vars(args).items() if k not in ("input", "out", "references", "anchor_spectra")}
    if getattr(args, "anchor_spectra", None):
        meta["anchor_name"] = args.anchor_spectra.name
        meta["anchor_sha256"] = hashlib.sha256(args.anchor_spectra.read_bytes()).hexdigest()
    if getattr(args, "references", None):
        meta["reference_name"] = args.references.name
        meta["reference_sha256"] = hashlib.sha256(args.references.read_bytes()).hexdigest()
    meta.update(
        summary,
        input_name=args.input.name,
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
    )
    args.out.mkdir(exist_ok=True, parents=True)
    preview = json.dumps(
        {"format": "mattercu.scan.v1", "meta": meta, "tables": outputs},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    paths = [args.out / name for name in [*outputs, "run.json", "review.json"]]
    if any(path.exists() for path in paths):
        raise ValueError("Choose a fresh output directory to preserve earlier results.")
    for name, rows in outputs.items():
        if rows:
            _write(args.out / name, rows)
    with (args.out / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, ensure_ascii=False, allow_nan=False, indent=2)
    with (args.out / "review.json").open("x", encoding="utf-8") as stream:
        stream.write(preview)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _positive(x, field):
    if not np.isfinite(x).all() or np.any(np.asarray(x) <= 0):
        raise ValueError(f"{field} must be finite and positive.")
    return x


def _load_scans(path, *, references=None, max_gap_s=None, film=False, factors=None):
    from .calibration import film_transmission
    from .reference_series import at_time, trace_hash
    from mattercu.inference.magnon_fit import MagnonScan

    fields = [
        "scan_id",
        "sample",
        "H",
        "K",
        "L",
        "temperature_k",
        "resolution_mev",
        "polarization",
    ]
    added = []
    if references is not None:
        added.extend(["calibration_id", "time_s"])
    if film:
        added.extend(["alpha_deg", "two_theta_deg", "thickness_nm", "mu_in_nm_inv"])
    required = [*fields, "loss_mev", "intensity", *added]
    if film:
        required.append("mu_out_nm_inv")
    groups = {}
    for row in _read(path, required):
        groups.setdefault(row["scan_id"], []).append(row)
    for name, rows in groups.items():

        def col(key):
            return np.array([float(row[key]) for row in rows])

        first = rows[0]
        if references is not None and "zero_offset_mev" in first:
            raise ValueError("Use reference spectra or a supplied zero_offset_mev, never both.")
        if film and "transmission" in first:
            raise ValueError("Use film attenuation or supplied transmission, never both.")
        meta = {key: first[key] for key in [*fields, *added]}
        for key in [
            "two_theta_deg",
            "alpha_deg",
            "incident_ev",
            "zero_offset_mev",
            "series_id",
        ]:
            if key in first:
                meta[key] = first[key]
        if any(not val.strip() or any(row[key] != val for row in rows) for key, val in meta.items()):
            raise ValueError(f"{name}: missing or changing scan metadata. Use unique scan IDs.")
        signature = trace_hash(col("loss_mev"), col("intensity"))
        if references is not None:
            if signature in references[1]:
                raise ValueError(f"{name}: sample trace is identical to a calibration standard.")
            meta.update(
                at_time(
                    references[0],
                    meta["calibration_id"],
                    float(meta["time_s"]),
                    float(meta["resolution_mev"]),
                    max_gap_s=max_gap_s,
                )
            )
        offset = float(meta.get("zero_offset_mev", 0))
        loss = col("loss_mev") - offset
        if not np.isfinite(loss).all() or np.any(np.diff(loss) <= 0):
            raise ValueError(f"{name}: provide a strictly increasing, finite calibrated energy grid.")
        correction = np.ones(len(rows))
        for key in ("monitor", "transmission"):
            if key in first:
                values = _positive(col(key), key)
                if key == "transmission" and np.any(values > 1):
                    raise ValueError("Use transmission in (0,1].")
                correction *= values
        if film:
            if float(meta["thickness_nm"]) <= 0:
                raise ValueError("Film thickness must be positive.")
            attenuation = film_transmission(
                float(meta["thickness_nm"]),
                float(meta["mu_in_nm_inv"]),
                col("mu_out_nm_inv"),
                float(meta["alpha_deg"]),
                float(meta["two_theta_deg"]),
            )
            correction *= attenuation
            meta.update(
                film_factor_min=float(attenuation.min()),
                film_factor_max=float(attenuation.max()),
            )
            if factors is not None:
                factors[name] = attenuation
        _positive(correction, "combined intensity factor")
        sigma = col("sigma") / correction if "sigma" in first else None
        continuum = col("continuum") / correction if "continuum" in first else None
        q = tuple(float(meta[v]) for v in ("H", "K", "L"))
        if not np.isfinite(q).all() or not np.isfinite(col("intensity")).all():
            raise ValueError(f"{name}: nonfinite HKL or intensity.")
        resolution = float(meta["resolution_mev"])
        temperature = float(meta["temperature_k"])
        _positive(resolution, "resolution_mev")
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("Nonnegative finite temperature required.")
        if sigma is not None:
            _positive(sigma, "sigma")
        meta.update(
            monitor_corrected="monitor" in first,
            transmission_corrected="transmission" in first,
        )
        yield (
            meta,
            MagnonScan(
                q,
                loss,
                col("intensity") / correction,
                resolution,
                temperature,
                sigma=sigma,
                continuum=continuum,
            ),
            signature,
        )
