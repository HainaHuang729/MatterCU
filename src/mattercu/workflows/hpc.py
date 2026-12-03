"""Task-level RIXS fan-out with replayable Philox streams and ordered UQ reduction."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from functools import partial
import json
import os
from pathlib import Path

import numpy as np

from mattercu.contracts.hashing import artifact_hash, canonical_hash
from mattercu.contracts.prediction_config import PredictionConfig
from mattercu.contracts.quantum_solver import SEED_SCHEME, sample_rng
from mattercu.backends.fock import build_fock_solver
from mattercu.rixs.predictor import UnifiedRIXSPredictor
from .checkpoint import CheckpointCorruptionError, TaskStore


def build_predictor(*, fock_solver_factory=build_fock_solver, library=None):
    """Inject the selected Fock implementation at the workflow boundary."""
    return UnifiedRIXSPredictor(library, fock_solver_factory=fock_solver_factory)


def _prediction_worker(checkpoint_path):
    frozen_scans = {}

    def evaluate(task, rng):
        config = PredictionConfig.from_dict(task["config"])
        draw = task.get("sample_parameters", config.uncertainty.propagate_parameter_uq)
        config.uncertainty.propagate_parameter_uq = False  # one spectrum per shard
        conditions = task.get("conditions")
        energies, bins = len(config.geometry.ominc_ev), len(config.geometry.eloss_ev)
        rows = len(conditions) if conditions is not None else energies*len(config.geometry.q_rlu_list)+4
        checkpoint_bytes = 16384 + 2048*rows + 8*(2*rows*bins + 2*bins + 2*energies)
        predictor = build_predictor(fock_solver_factory=partial(build_fock_solver, checkpoint_path=checkpoint_path,
                                    checkpoint_bytes=checkpoint_bytes, scan_output_bytes=8*rows*(4*bins+8)))
        row = task.get("reference_row")
        if draw and (conditions is None or row is None):
            # Use the nominal resonance slice even when a draw moves the XAS maximum.
            identity = canonical_hash([task["config"], task["source_hashes"], conditions])
            if identity not in frozen_scans:
                nominal = predictor.predict(config, conditions=conditions)
                frozen_scans[identity] = nominal.scan_conditions, nominal.metadata["reference_row"]
            conditions, nominal_row = frozen_scans[identity]
            row = nominal_row if row is None else row
        result = predictor.predict(config, conditions=conditions, parameter_rng=rng if draw else None)
        row = result.metadata["reference_row"] if row is None else row
        spectrum = result.instrument_spectrum[row]
        return dict(spectrum=spectrum, peak_ev=result.eloss_ev[spectrum.argmax()],
                    ominc_ev=result.ominc_ev, eloss_ev=result.eloss_ev, xas=result.xas_intrinsic,
                    intrinsic=result.intrinsic_spectrum, instrument=result.instrument_spectrum,
                    scan_conditions=np.bytes_(json.dumps([s.to_dict() for s in result.scan_conditions])),
                    solver_diagnostics=np.bytes_(json.dumps(result.metadata["solver_diagnostics"])),
                    solver_profile=np.bytes_(json.dumps(result.metadata.get("solver_profile"))))
    return evaluate


def _tasks(manifest, base, standard_worker):
    common = manifest.get("defaults", {})
    tasks = []
    hashes_by_path = {}
    for raw in manifest["tasks"]:
        task = {**common, **raw}
        task["root_seed"] = manifest.get("root_seed", 0)
        task["seed_scheme"] = SEED_SCHEME
        task.setdefault("purpose", 0)
        task.setdefault("stream_ids", [])
        # The stable stream prefix is supplied by the manifest, independent of worker layout.
        ids = [*task["stream_ids"], task["sample_id"], task["purpose"], task["root_seed"]]
        if any(not isinstance(i, (int, np.integer)) or i < 0 for i in ids):
            raise ValueError("Seed, stream, sample_id and purpose must be nonnegative integer IDs")
        artifacts = {k: str(base / v) for k, v in task.get("source_artifacts", {}).items()}
        if standard_worker:
            cfg = task.get("config", manifest.get("config"))
            if isinstance(cfg, (str, Path)):
                path = base / cfg
                cfg = PredictionConfig.from_yaml(path)
            if not isinstance(cfg, PredictionConfig):
                cfg = PredictionConfig.from_dict(cfg)
            # Snapshot the fully defaulted schema and all file inputs consumed by the predictor.
            cfg = PredictionConfig.from_dict(cfg.to_dict())
            if cfg.structure_path:
                cfg.structure_path = str(base / cfg.structure_path)
                artifacts["structure"] = cfg.structure_path
            if cfg.abinitio_workdir:
                wd = base / cfg.abinitio_workdir
                cfg.abinitio_workdir = str(wd)
                for name in ("04_wannier90/wannier90_hr.dat", "crpa_uj.json", "hp.out", "02_scf/scf.out",
                             "05_tb2j/TB2J_results/exchange.out"):
                    if (wd / name).is_file():
                        artifacts[name] = str(wd / name)
            task["config"] = cfg.to_dict()
        task["source_artifacts"] = artifacts
        for path in artifacts.values():
            if path not in hashes_by_path:
                hashes_by_path[path] = artifact_hash(Path(path))
        task.setdefault("source_hashes", {k: hashes_by_path[path] for k, path in artifacts.items()})
        tasks.append(task)
    if not tasks:
        raise ValueError("Manifest requires at least one task")
    return sorted(tasks, key=lambda t: (tuple(t["stream_ids"]), t["purpose"], t["sample_id"]))


def _placement(mode, comm, count):
    if mode == "mpi":
        if comm is None:
            try:
                from mpi4py import MPI
            except ImportError as exc:
                raise ImportError("MPI task fan-out requires mpi4py") from exc
            comm = MPI.COMM_WORLD
        return comm.Get_rank(), comm.Get_size(), comm
    if mode in ("array", "slurm"):
        task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
        minimum = int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0))
        step = int(os.environ.get("SLURM_ARRAY_TASK_STEP", 1))
        size = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", count))
        rank, rem = divmod(task_id - minimum, step)
        if rem or not 0 <= rank < size:
            raise ValueError("Array element outside its declared Slurm layout")
        return rank, size, None
    if mode != "serial":
        raise ValueError("Manifest mode must be serial, array or mpi")
    return 0, 1, None


class _SamplePrefix:
    """Only contiguous samples in the globally ordered manifest may affect a stopping decision."""

    def __init__(self, policy):
        self.tasks = []
        self.rows = []
        self.policy = policy
        self.summary = {}
        self.stopped = False

    def consume(self, store):
        while not self.stopped and len(self.rows) < len(self.tasks):
            try:
                row = store.recover(self.tasks[len(self.rows)])
            except CheckpointCorruptionError:
                # Its assigned worker must reacquire the fence and replay this task.
                break
            if row is None:
                break
            self.rows.append(row)
            if self.policy is not None:
                self._aggregate()

    def _aggregate(self):
        p = self.policy
        samples = np.stack([row[p.get("field", "spectrum")] for row in self.rows])
        n = len(samples)
        self.summary = dict(n=n, mean=samples.mean(axis=0))
        if n < 2:
            return
        mcse = samples.std(axis=0, ddof=1) / np.sqrt(n)
        band = np.diff(np.percentile(samples, (2.5, 97.5), axis=0), axis=0)
        half = np.diff(np.percentile(samples[:n//2], (2.5, 97.5), axis=0), axis=0)
        self.summary.update(mcse=mcse, quantile_band_mcse=float(np.max(abs(band-half))))
        tolerances = []
        if "atol" in p:
            tolerances.append(np.max(mcse) <= p["atol"])
        if "mcse_tol_mev" in p:
            peaks = [row["peak_ev"] for row in self.rows]
            error = float(np.std(peaks, ddof=1) / np.sqrt(n) * 1000)
            self.summary["peak_mcse_mev"] = error
            tolerances.append(error <= p["mcse_tol_mev"])
        if "quantile_mcse_tol" in p:
            tolerances.append(self.summary["quantile_band_mcse"] <= p["quantile_mcse_tol"])
        self.stopped = bool(tolerances and n >= p.get("min_samples", 24) and all(tolerances))


def run_manifest(manifest, worker=None, *, store, mode="serial", comm=None, chunk_size=1):
    """Run a mapping or JSON/YAML file of immutable, globally indexed tasks.

    Each task has sample_id, optional stream_ids and purpose, and either a prediction
    config or inputs for worker(task, rng). A manifest can set root_seed, defaults and
    mcse (field, min_samples, atol, mcse_tol_mev, quantile_mcse_tol). MPI ranks and
    array elements share a TaskStore. Array calls return partial until the accepted
    prefixes are complete. Completed speculative samples remain available for replay.
    """
    base = Path.cwd()
    if not isinstance(manifest, Mapping):
        import yaml

        path = Path(manifest).resolve()
        base = path.parent
        manifest = yaml.safe_load(path.read_text())
    if not isinstance(store, TaskStore):
        store = TaskStore(store)
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    tasks = _tasks(manifest, base, worker is None)
    run = _prediction_worker(store.root) if worker is None else worker
    rank, size, comm = _placement(mode, comm, len(tasks))
    groups = defaultdict(lambda: _SamplePrefix(manifest.get("mcse")))
    for task in tasks:
        group = groups[tuple(task["stream_ids"]), task["purpose"]]
        if group.tasks and group.tasks[-1]["sample_id"] == task["sample_id"]:
            raise ValueError("Duplicate sample_id in a stream and purpose")
        group.tasks.append(task)

    def execute():
        for i, task in enumerate(tasks):
            if i // chunk_size % size != rank:
                continue
            group = groups[tuple(task["stream_ids"]), task["purpose"]]
            if group.policy is not None:
                group.consume(store)
                if group.stopped:
                    continue
            claim = store.claim(task, wait=True)
            if claim is not None:
                with claim:
                    rng = sample_rng(task["root_seed"], task["sample_id"], task["purpose"], task["stream_ids"])
                    store.commit(claim, run(task, rng))

    if comm is None:
        execute()
    else:
        # Exchange failures too, so a Python exception on one rank cannot strand peers at a barrier.
        failure = None
        try:
            execute()
        except Exception as exc:
            failure = f"rank {rank}: {type(exc).__name__}: {exc}"
        failures = [error for error in comm.allgather(failure) if error]
        if failures:
            raise RuntimeError("; ".join(failures))

    accepted, results, aggregates = [], [], []
    complete = True
    for (stream, purpose), group in groups.items():
        group.consume(store)
        n = len(group.rows)
        accepted.extend(group.tasks[:n])
        results.extend(group.rows)
        aggregates.append(dict(stream_ids=stream, purpose=purpose, sample_ids=[t["sample_id"] for t in group.tasks[:n]],
                               converged=group.stopped, **group.summary))
        complete &= group.stopped or n == len(group.tasks)
    epoch = None
    if complete:
        scope = dict(tasks=[store.key(t) for t in tasks], mcse=manifest.get("mcse"))
        epoch = store.publish_epoch(accepted, scope=scope)
    return dict(complete=complete, results=results, aggregates=aggregates, epoch=epoch)
