"""Stable numerical input and executable-source fingerprints for scientific caches."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import numpy as np


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value):
    if isinstance(value, (np.ndarray, np.generic)):
        a = np.asarray(value)
        if a.dtype.hasobject:
            raise TypeError("Object arrays have no portable checkpoint representation")
        return ["array", np.lib.format.dtype_to_descr(a.dtype), a.shape, sha256(a.tobytes(order="C")).hexdigest()]
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("Input mapping keys must be strings")
        return ["map", [[k, _canonical(value[k])] for k in sorted(value)]]
    if isinstance(value, (tuple, list)):
        return ["sequence", [_canonical(v) for v in value]]
    if isinstance(value, bytes):
        return ["bytes", sha256(value).hexdigest()]
    if isinstance(value, Path):
        return ["path", str(value)]
    if isinstance(value, complex):
        return ["complex", value.real.hex(), value.imag.hex()]
    if isinstance(value, float):
        return ["float", value.hex()]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    raise TypeError(f"Unsupported canonical input type {type(value).__name__}")


def canonical_hash(value) -> str:
    data = json.dumps(_canonical(value), ensure_ascii=False, separators=(",", ":")).encode()
    return sha256(data).hexdigest()


def artifact_hash(path: Path) -> str:
    if path.is_dir():
        return canonical_hash({str(f.relative_to(path)): file_hash(f) for f in path.rglob("*") if f.is_file()})
    return file_hash(path)


def code_tree_hash(code_root: Path | None = None) -> str:
    """Git tree plus current dirty bytes, or the installed package sources outside Git."""
    package = Path(__file__).resolve().parents[1]
    root = Path(code_root).resolve() if code_root is not None else package.parent.parent
    scope = ["."] if code_root is not None else ["src", "pyproject.toml"]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL)

    try:
        tree = git("rev-parse", "HEAD^{tree}").strip()
        changed = git("diff", "--relative", "--name-only", "-z", "HEAD", "--", *scope)
        new = git("ls-files", "-z", "--others", "--exclude-standard", "--", *scope)
        names = sorted(set(os.fsdecode(p) for p in (changed + new).split(b"\0") if p))
    except (OSError, subprocess.CalledProcessError):
        root = package if code_root is None else root
        tree = b"source-distribution"
        names = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                       if p.is_file() and not {".git", "__pycache__"}.intersection(p.relative_to(root).parts))
    contents = {name: file_hash(root / name) if (root / name).is_file() else None for name in names}
    return canonical_hash([tree, contents])
