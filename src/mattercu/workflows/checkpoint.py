"""Fenced, crash-recoverable task checkpoints on a shared POSIX filesystem."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import BinaryIO
from uuid import uuid4

import numpy as np

from mattercu.contracts._hdf5 import require_h5py
from mattercu.contracts.hashing import artifact_hash, canonical_hash, code_tree_hash, file_hash
from mattercu.contracts.quantum_solver import SEED_SCHEME


class CheckpointCorruptionError(ValueError):
    """A published shard or its manifest failed verification."""


def _sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish_json(path, data):
    with NamedTemporaryFile("w", dir=path.parent, prefix=".json-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, sort_keys=True, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)
    _sync_directory(path.parent)


@dataclass
class TaskClaim:
    """The kernel releases the per-key advisory lock on worker exit, including SIGKILL."""

    key: str
    token: str
    inputs: Mapping
    directory: Path
    lock: BinaryIO
    pid: int
    _publishing: RLock = field(default_factory=RLock, repr=False)

    def release(self):
        with self._publishing:
            if not self.lock.closed:
                self.lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class TaskStore:
    """One checksummed shard and atomic completion manifest per immutable scientific input.

    The inputs mapping holds the sector, grids, precision, tolerances and sample identity.
    Entries in source_artifacts map logical names to files whose current contents are hashed.
    A shared store requires coherent POSIX flock, fsync and same-directory rename.
    """

    def __init__(self, root, *, schema="mattercu.task.v1", code_hash=None, code_root=None, format="npz"):
        if format not in ("npz", "hdf5"):
            raise ValueError("Task storage format must be npz or hdf5")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.schema = schema
        self.code_hash = code_hash if code_hash is not None else code_tree_hash(code_root)
        self.format = format

    def key(self, inputs: Mapping) -> str:
        sources = {k: artifact_hash(Path(v)) for k, v in inputs.get("source_artifacts", {}).items()}
        if inputs.get("source_hashes", sources) != sources:
            raise ValueError("Source artifacts changed since the task manifest was frozen")
        scientific_inputs = {**inputs, "source_artifacts": sources}
        return canonical_hash(dict(schema=self.schema, code=self.code_hash, seed_scheme=SEED_SCHEME,
                                   inputs=scientific_inputs))

    def _lock(self, directory, *, wait=False):
        import fcntl
        # Never unlink this inode. All attempts, including recovery, fence on the same lock.
        stream = (directory / ".lock").open("a+b")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            return None
        return stream

    def _verified(self, directory, marker):
        try:
            record = json.loads(marker.read_bytes())
            token = record["token"]
            if (record["key"] != directory.name or record["schema"] != self.schema
                    or record["code_hash"] != self.code_hash or len(token) != 32
                    or any(c not in "0123456789abcdef" for c in token)):
                raise ValueError("Invalid checkpoint identity")
            ext = {"npz": "npz", "hdf5": "h5"}[record["format"]]
            shard = directory / f"{token}.{ext}"
            if file_hash(shard) != record["sha256"]:
                raise ValueError("Invalid shard checksum")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise CheckpointCorruptionError(f"Checkpoint checksum/manifest failure in {directory}") from exc
        return record, shard

    def _recover_locked(self, directory):
        manifest = directory / "manifest.json"
        pending = directory / "pending.json"
        if manifest.exists():
            return self._verified(directory, manifest)
        if pending.exists():
            # A checksummed intent precedes the shard rename. A temp file alone is never accepted.
            try:
                result = self._verified(directory, pending)
            except CheckpointCorruptionError as exc:
                if not isinstance(exc.__cause__, FileNotFoundError):
                    raise
                pending.unlink()
            else:
                os.replace(pending, manifest)
                _sync_directory(directory)
                return result
        return None

    def claim(self, inputs: Mapping, *, wait=False) -> TaskClaim | None:
        """Claim new work. Scheduled owners can wait for a competing worker to finish or exit."""
        key = self.key(inputs)
        directory = self.root / key
        directory.mkdir(exist_ok=True)
        _sync_directory(self.root)
        lock = self._lock(directory, wait=wait)
        if lock is None:
            return None
        try:
            try:
                if self._recover_locked(directory) is not None:
                    lock.close()
                    return None
            except CheckpointCorruptionError:
                # Holding the fence allows this worker to repair a failed completion by replay.
                (directory / "manifest.json").unlink(missing_ok=True)
                (directory / "pending.json").unlink(missing_ok=True)
            for pattern in (".shard-*", ".json-*", "*.npz", "*.h5"):
                for abandoned in directory.glob(pattern):
                    abandoned.unlink()
            token = uuid4().hex
            lock.seek(0)
            lock.truncate()
            lock.write(token.encode("ascii"))
            lock.flush()
            return TaskClaim(key, token, inputs, directory, lock, os.getpid())
        except BaseException:
            lock.close()
            raise

    def commit(self, claim: TaskClaim, result: Mapping) -> Path:
        """Publish a checksummed shard, then its completion manifest under the same fence."""
        with claim._publishing:
            if claim.lock.closed or claim.pid != os.getpid() or claim.directory.parent != self.root:
                raise ValueError("Stale task claim")
            claim.lock.seek(0)
            if claim.lock.read().decode() != claim.token:
                raise ValueError("Stale task claim token")
            with claim:
                if self.key(claim.inputs) != claim.key:
                    raise ValueError("Task inputs changed during computation")
                return self._publish_shard(claim, result)

    def _publish_shard(self, claim, result):
        arrays = {k: np.asarray(v) for k, v in result.items()}
        if any(not k.isidentifier() or k == "file" or a.dtype.hasobject for k, a in arrays.items()):
            raise ValueError("Checkpoint datasets require named, pickle-free arrays")
        directory = claim.directory
        ext = "npz" if self.format == "npz" else "h5"
        shard = directory / f"{claim.token}.{ext}"
        temp = directory / f".shard-{claim.token}"
        with temp.open("w+b") as f:
            if self.format == "npz":
                np.savez(f, **arrays)
            else:
                with require_h5py().File(f, "w") as h5:
                    for name, array in arrays.items():
                        h5.create_dataset(name, data=array)
            f.flush()
            os.fsync(f.fileno())
        record = dict(key=claim.key, token=claim.token, schema=self.schema, code_hash=self.code_hash,
                      format=self.format, sha256=file_hash(temp))
        pending = directory / "pending.json"
        _publish_json(pending, record)
        os.replace(temp, shard)
        _sync_directory(directory)
        self._verified(directory, pending)
        os.replace(pending, directory / "manifest.json")
        _sync_directory(directory)
        return shard

    def _completion(self, key):
        directory = self.root / key
        if not directory.is_dir():
            return None
        manifest = directory / "manifest.json"
        if manifest.exists():
            return self._verified(directory, manifest)
        if not (directory / "pending.json").exists():
            return None
        lock = self._lock(directory)
        if lock is None:
            return None
        with lock:
            return self._recover_locked(directory)

    def recover(self, inputs: Mapping) -> dict[str, np.ndarray] | None:
        """Verify and load a completion, or finish publication after a writer died."""
        completed = self._completion(self.key(inputs))
        if completed is None:
            return None
        record, shard = completed
        if record["format"] == "npz":
            with np.load(shard, allow_pickle=False) as arrays:
                return dict(arrays)
        with require_h5py().File(shard, "r") as h5:
            return {k: dataset[()] for k, dataset in h5.items()}

    def publish_epoch(self, inputs, *, scope):
        """Publish the exact accepted prefix only after verifying every member shard."""
        records = []
        for task in inputs:
            result = self._completion(self.key(task))
            if result is None:
                raise ValueError("Cannot publish an epoch with missing shards")
            record, _ = result
            records.append({"key": record["key"], "sha256": record["sha256"]})
        path = self.root / f"epoch-{canonical_hash(scope)}.json"
        _publish_json(path, dict(schema=self.schema, code_hash=self.code_hash, shards=records))
        return path
