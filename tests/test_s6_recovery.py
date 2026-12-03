"""Crash windows, content-addressed inputs, worker fencing and ordered Philox reduction."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Barrier

import numpy as np
import pytest

from mattercu.contracts.hashing import code_tree_hash
from mattercu.electronic.abinitio_params import AbInitioCacheManifest
from mattercu.electronic.workflow import SlurmConfig
from mattercu.workflows import TaskStore, build_predictor, run_manifest
from mattercu.workflows.checkpoint import CheckpointCorruptionError


@pytest.mark.parametrize("window", ["before_shard", "before_manifest"])
def test_sigkill_and_recover_from_another_worker(tmp_path, window):
    code = """
import os, signal, sys
from mattercu.workflows import TaskStore
s = TaskStore(sys.argv[1], code_hash="reference")
c = s.claim({"sample_id": 4})
replace = os.replace
def crash(src, dst):
    if ((sys.argv[2] == "before_shard" and dst.suffix == ".npz")
            or (sys.argv[2] == "before_manifest" and dst.name == "manifest.json")):
        os.kill(os.getpid(), signal.SIGKILL)
    return replace(src, dst)
os.replace = crash
s.commit(c, {"spectrum": [1, 2, 3]})
"""
    proc = subprocess.run([sys.executable, "-c", code, str(tmp_path), window])
    assert proc.returncode == -signal.SIGKILL
    store = TaskStore(tmp_path, code_hash="reference")
    task = {"sample_id": 4}
    result = store.recover(task)
    if window == "before_shard":
        assert result is None
        with store.claim(task) as second:
            store.commit(second, {"spectrum": [1, 2, 3]})
    else:
        np.testing.assert_equal(result["spectrum"], [1, 2, 3])
    assert store.claim(task) is None
    assert len(list(tmp_path.glob("*/*.npz"))) == len(list(tmp_path.glob("*/manifest.json"))) == 1
    assert not list(tmp_path.glob("*/.shard-*"))


def test_duplicate_claim_fence_and_checksum_replay(tmp_path):
    store = TaskStore(tmp_path, code_hash="v1")
    task = {"sector": [4, 2], "grid": np.linspace(0, 1, 10)}
    gate = Barrier(8)
    def contender(_):
        gate.wait()
        return store.claim(task)
    with ThreadPoolExecutor(8) as pool:
        claims = [c for c in pool.map(contender, range(8)) if c is not None]
    abandoned, = claims
    abandoned.release()
    with store.claim(task) as owner:
        with pytest.raises(ValueError, match="Stale"):
            store.commit(abandoned, {"value": [4]})
        shard = store.commit(owner, {"value": [3]})
    with shard.open("ab") as stream:
        stream.write(b"truncated transfer")
    with pytest.raises(CheckpointCorruptionError, match="checksum"):
        store.recover(task)
    with pytest.raises(CheckpointCorruptionError):
        store.publish_epoch([task], scope="incomplete")
    assert not list(tmp_path.glob("epoch-*"))
    with store.claim(task) as repair:
        store.commit(repair, {"value": [3]})
    assert store.recover(task)["value"].item() == 3


def test_canonical_inputs_schema_artifact_and_dirty_code(tmp_path):
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "clone", "-q", "--local", "--shared", "--no-checkout",
                    str(Path(__file__).resolve().parents[1]), str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "checkout", "HEAD", "--", "src/mattercu/contracts"], check=True)
    code = checkout / "src/mattercu/contracts"
    module = code / "quantum_solver.py"
    original = module.read_bytes()
    store = TaskStore(tmp_path / "results", code_root=code)
    source = tmp_path / "wannier_hr.dat"
    source.write_bytes(b"input")
    task = dict(grid=np.arange(6, dtype="float64"), source_artifacts={"hr": source}, sector=(2, 1),
                execution={"precision": "fp64", "eigen_tolerance": 1e-10}, seed_scheme="seedsequence_philox_v1")
    key = store.key(task)
    assert store.key(dict(reversed(list(task.items())))) == key
    for changes in (dict(grid=task["grid"].astype("f4")), dict(grid=task["grid"].reshape(3, 2)),
                    dict(sector=(1, 1)), dict(execution={"precision": "mixed"}), dict(seed_scheme="v2")):
        assert store.key({**task, **changes}) != key
    with store.claim(task) as claim:
        store.commit(claim, {"x": [1]})
    assert TaskStore(store.root, code_root=code, schema="v2").recover(task) is None
    module.write_text("coefficient = 2")
    assert TaskStore(store.root, code_root=code).recover(task) is None
    dirty = code_tree_hash(code)
    module.write_text("coefficient = 3")
    assert code_tree_hash(code) != dirty
    module.write_bytes(original)
    assert code_tree_hash(code) == store.code_hash
    (code / "new_kernel.py").write_text("gain = 3")
    assert code_tree_hash(code) != store.code_hash
    source.write_bytes(b"changed")
    assert store.recover(task) is None


def test_optional_hdf5_shard(tmp_path):
    pytest.importorskip("h5py")
    task = {"sample_id": 8}
    store = TaskStore(tmp_path, format="hdf5", code_hash="v1")
    array = np.array([1-2j], dtype="complex128")
    with store.claim(task) as claim:
        store.commit(claim, {"spectrum": array})
    restored = TaskStore(tmp_path, code_hash="v1").recover(task)
    np.testing.assert_array_equal(restored["spectrum"], array)


def test_slurm_allocation_bounded_requeue_and_cache_identity(tmp_path):
    slurm = SlurmConfig(modules=(), gpus=2, cpus_per_task=4, nodelist="a6", array_concurrency=2,
                        signal="B:USR1@60", max_requeues=1)
    script = slurm.render_array_script(["exit 1", "exit 0", "exit 0"])
    for directive in ("gpus=2", "cpus-per-task=4", "nodelist=a6", "array=0-2%2", "signal=B:USR1@60", "requeue"):
        assert f"#SBATCH --{directive}\n" in script
    sh = tmp_path / "job.sh"
    sh.write_text(script)
    scontrol = tmp_path / "scontrol"
    scontrol.write_text('#!/bin/sh\necho "$@" >> requeues\n')
    scontrol.chmod(0o755)
    env = dict(os.environ, SLURM_JOB_ID="732", PATH=str(tmp_path)+":"+os.environ["PATH"])
    for restart, expected in (("0", 0), ("1", 1)):
        rc = subprocess.run(["bash", sh], cwd=tmp_path, env=dict(env, SLURM_RESTART_COUNT=restart)).returncode
        assert rc == expected
    assert (tmp_path / "requeues").read_text().splitlines() == ["requeue 732"]

    inp, out = tmp_path/"scf.in", tmp_path/"scf.out"
    inp.write_text("kgrid=8")
    out.write_text("converged")
    cache = AbInitioCacheManifest(tmp_path, "material", "input", input_files={"scf": inp.name})
    cache.record_stage("scf", True, {"out": out.name}, code_sha256="tree")
    cache = AbInitioCacheManifest.load(cache.save())
    assert cache.is_stage_complete("scf", code_sha256="tree")
    assert not cache.is_stage_complete("scf", code_sha256="tree2")
    assert not cache.is_stage_complete("scf", input_sha256="changed", code_sha256="tree")
    inp.write_text("kgrid=12")
    assert not cache.is_stage_complete("scf", code_sha256="tree")
    inp.write_text("kgrid=8")
    out.write_text("wrong output")
    assert not cache.is_stage_complete("scf", code_sha256="tree")


class _Comm:
    def __init__(self, rank, size):
        self.rank, self.size = rank, size

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    def allgather(self, value):
        return [value] * self.size


def test_layout_retry_and_prefix_invariant_philox(tmp_path, monkeypatch):
    tasks = [dict(sample_id=i, stream_ids=[17, 3], purpose=5) for i in range(14)]
    manifest = dict(tasks=tasks, root_seed=918, mcse=dict(min_samples=5, atol=1.))
    def draw(task, rng):
        return {"spectrum": rng.random(3)}

    serial = run_manifest(manifest, draw, store=TaskStore(tmp_path/"serial", code_hash="fixed"))
    reversed_manifest = {**manifest, "tasks": tasks[::-1]}
    array_store = TaskStore(tmp_path/"array", code_hash="fixed")
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "3")
    for rank in (2, 1, 0):
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", str(rank))
        array = run_manifest(reversed_manifest, draw, store=array_store, mode="array", chunk_size=2)
        if rank != 0:
            assert not array["complete"] and not array["results"] and array["epoch"] is None

    # One MPI rank completed part of a three-rank run before a different layout resumed.
    mpi_store = TaskStore(tmp_path/"mpi", code_hash="fixed")
    partial = run_manifest(manifest, draw, store=mpi_store, mode="mpi", comm=_Comm(1, 3))
    assert not partial["complete"] and partial["results"] == []
    def resume(task, rng):
        assert task["sample_id"] % 3 != 1, "Previously committed sample was executed twice"
        return draw(task, rng)
    for rank in (1, 0):
        mpi = run_manifest(reversed_manifest, resume, store=mpi_store, mode="mpi", comm=_Comm(rank, 2), chunk_size=3)
    def forbidden(*args):
        raise AssertionError("Completed prefix was executed on retry")
    retry = run_manifest(manifest, forbidden, store=mpi_store)
    expected = [np.random.Generator(np.random.Philox(np.random.SeedSequence(918, spawn_key=(17, 3, i, 5)))).random(3)
                for i in range(5)]
    for result in (serial, array, mpi, retry):
        assert result["complete"] and result["aggregates"][0]["sample_ids"] == list(range(5))
        np.testing.assert_array_equal([r["spectrum"] for r in result["results"]], expected)
        np.testing.assert_equal(result["aggregates"][0], serial["aggregates"][0])
        assert len(json.loads(result["epoch"].read_text())["shards"]) == 5


def test_concurrent_rank_failure_and_epoch_recovery(tmp_path):
    store = TaskStore(tmp_path, code_hash="v1")
    manifest = dict(root_seed=13, tasks=[{"sample_id": i} for i in range(9)])
    def launch(size, worker):
        barrier, failures = Barrier(size), [None]*size
        class Comm(_Comm):
            def allgather(self, value):
                failures[self.rank] = value
                barrier.wait(timeout=20)
                return failures.copy()
        with ThreadPoolExecutor(size) as pool:
            return [pool.submit(run_manifest, manifest, worker, store=store, mode="mpi", comm=Comm(i, size))
                    for i in range(size)]

    def interrupted(task, rng):
        if task["sample_id"] == 4:
            raise RuntimeError("worker interrupted")
        return {"x": rng.random()}
    for future in launch(3, interrupted):
        with pytest.raises(RuntimeError, match="rank 1.*worker interrupted"):
            future.result()
    assert not list(tmp_path.glob("epoch-*.json"))
    replayed = []
    def resume(task, rng):
        replayed.append(task["sample_id"])
        return {"x": rng.random()}
    for future in launch(2, resume):
        result = future.result()
        assert result["complete"] and len(json.loads(result["epoch"].read_text())["shards"]) == 9
    assert sorted(replayed) == [4, 7]


def test_manifest_predictor_samples_match_in_process_frozen_scan_uq(tmp_path):
    from mattercu.contracts import ChannelConfig, GeometryConfig, ParameterSpec, PredictionConfig

    cfg = PredictionConfig(material="NdNiO2", mode="literature_constrained",
                           channels=ChannelConfig(quantum_backend="matrix_free_fock", local_model_type="atomic_3d9"),
                           geometry=GeometryConfig(ominc_ev=[852.8, 853.1], eloss_ev=np.linspace(-.1, 2, 25),
                                                   q_rlu_list=[[.25, 0, 0]]),
                           parameters={"j_exch_mev": ParameterSpec(70., uncertainty=5.)})
    cfg.uncertainty.n_mc_samples = 4
    cfg.uncertainty.propagate_full_2d_uq = True
    nominal = build_predictor().predict(cfg)
    cfg.to_yaml(tmp_path / "config.yaml")
    manifest = dict(root_seed=cfg.uncertainty.seed, config="config.yaml",
                    tasks=[dict(sample_id=k) for k in range(4)])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    result = run_manifest(path, store=tmp_path / "shards", chunk_size=2)
    assert result["complete"]
    spectra = [nominal.instrument_spectrum]
    for row in result["results"]:
        assert json.loads(row["scan_conditions"].item()) == [s.to_dict() for s in nominal.scan_conditions]
        assert not json.loads(row["solver_diagnostics"].item())["dense_input"]
        spectra.append(row["instrument"])
    np.testing.assert_allclose(np.percentile(spectra, 97.5, axis=0), nominal.uq_bands["scan_high_95"],
                               rtol=0, atol=1e-13)


@pytest.fixture(scope="module")
def s6_archive():
    def finite_number(token):
        value = float(token)
        assert math.isfinite(value), f"Non-finite archived value: {token}"
        return value

    path = Path(__file__).resolve().parents[1] / "benchmarks/results/s6_hpc_scaling_summary.json"
    payload = path.read_bytes()
    archive = json.loads(payload, parse_float=finite_number, parse_constant=finite_number)
    # Pin the measured snapshot, including its source-file digests, independently of the current checkout.
    assert sha256(payload).hexdigest() == "78cb1130b9d6be433c790e6fb1964f824eaa06ae97f89ff5ac29c55a7a7f4a85"
    return archive


def test_s6_archive_provenance_and_crossover(s6_archive):
    meta = s6_archive["metadata"]
    assert (meta["schema_version"], meta["issue"], meta["date"], meta["seed"]) == (1, 15, "2026-12-04", 1506)
    assert meta["code_hash"] == "8614a4173b8fac2c0fda4ce780af5cfff4c1d491d74bab51665f681f628e878e"
    assert meta["harness_hash"] == "763e9261d7c38774aabdf34f2ef9149ca7d8bb26c114a9ffd3bd869926ca1e31"
    probes = s6_archive["hardware_probes"]
    assert (probes["c1"]["gpu_model"], probes["a6"]["gpu_model"]) == ("NVIDIA A800-SXM4-80GB", "NVIDIA RTX A6000")
    assert probes["local_mac"]["machine"] == "arm64" and probes["local_mac"]["code_hash"] != meta["code_hash"]
    gpu = s6_archive["live_gpu_pytest_summary"]
    assert (gpu["host"], gpu["job_id"], gpu["passed"], gpu["skipped"], gpu["failed"]) == ("c1", 493583, 56, 11, 0)
    local = s6_archive["local_verification"]
    summary = local["pytest_summary"]
    assert local["host"] == "local_mac" and summary["failed"] == 0 and summary["elapsed_s"] > 0
    assert summary["skipped"] == sum(local["skips_by_dependency"].values())
    crossover = s6_archive["crossover"]
    assert set(crossover) == {"c1", "local_mac"}
    assert set(crossover["local_mac"]) == {"numpy_t1"}
    for host, runs in crossover.items():
        anchor = runs["numpy_t1"]
        for config, run in runs.items():
            assert run["source"] in meta["source_sha256"][host]
            assert run["input_hash"] == anchor["input_hash"]
            for case, row in run["cases"].items():
                assert row["status"] == "ok"
                cpu_time = anchor["cases"][case]["warm_median_s"]
                if config != "numpy_t1":
                    assert cpu_time < row["warm_median_s"]
                if "cpu_to_gpu_speedup" in row:
                    assert host == "c1" and run["baseline_source"] == anchor["source"]
                    assert row["cpu_to_gpu_speedup"] == pytest.approx(cpu_time / row["warm_median_s"])
                if config == "cupy_mixed":
                    assert (row["effective_backend"], row["effective_precision"]) == ("numpy", "fp64")
                    assert row["parity_passed"] is False and "shifted_residual" in row["fallback_reason"]


def test_s6_archive_scaling_and_precision(s6_archive):
    protocol = s6_archive["metadata"]["protocol"]
    assert (protocol["krylov_cap"], protocol["spectrum_change_tolerance"]) == (64, 1e-6)
    for suite, names in (("strong_scaling", ("v24h6", "v28h7", "v32h8")),
                         ("weak_scaling", ("v20h6", "v24h7", "v26h8"))):
        assert s6_archive[suite]["host"] == "c1"
        for name in names:
            case = s6_archive[suite][name]
            runs = case["runs"]
            baselines = {r["source"]: r for r in runs.values() if r["ranks"] == 1}
            for row in runs.values():
                assert row["source"] in s6_archive["metadata"]["source_sha256"]["c1"]
                if row.get("dry_run"):
                    assert row["status"] == "admitted" and "warm_median_s" not in row
                    continue
                change = row["spectrum_relative_change"]
                if suite == "strong_scaling":
                    assert row["status"] == "unconverged" and change > protocol["spectrum_change_tolerance"]
                else:
                    assert row["status"] == "ok" and change <= protocol["spectrum_change_tolerance"]
                    assert len(row["peak_vram_bytes"]) == row["ranks"]
                if row["requested_precision"] == "mixed":
                    assert row["effective_precision"] == "fp64" and row["parity_passed"] is False
                    assert "eigen_residual" in row["fallback_reason"] and row["parity_s"] >= row["fallback_s"] > 0
                if "baseline_source" in row:
                    base = baselines[row["baseline_source"]]
                    assert base["requested_backend"] == row["requested_backend"]
                    assert base["requested_precision"] == row["requested_precision"]
                    assert row["warm_time_ratio"] == pytest.approx(base["warm_median_s"] / row["warm_median_s"])
                    for task in ("matvec", "fixed_krylov"):
                        ratio = base[task]["warm_median_s"] / row[task]["warm_median_s"]
                        assert row[task]["speedup"] == pytest.approx(ratio)
                    if suite == "strong_scaling":
                        assert row["strong_speedup"] is None and row["problem_hash"] == base["problem_hash"]
            traffic = case["transport_comparison"]
            assert traffic["halo_bytes"] == runs["gpu2_cupy_fp64_halo"]["exchange_bytes"]
            if traffic["status"] == "measured":
                assert traffic["allgather_bytes"] == runs["gpu2_cupy_fp64_allgather"]["exchange_bytes"]
                assert traffic["halo_bytes"] < traffic["allgather_bytes"]
            else:
                assert traffic["status"] == "halo_only" and traffic["allgather_bytes"] is None


def test_s6_archive_challenges_and_recovery(s6_archive):
    strong = s6_archive["strong_scaling"]["v32h8"]["runs"]
    assert strong["gpu1_cupy_fp64_preflight"]["dry_run"] is True
    live = strong["gpu2_cupy_fp64_halo"]
    assert live["dimensions"] == [10_518_300, 20_195_136] and live["warm_median_s"] > 0
    assert "baseline_source" not in live
    weak = s6_archive["weak_scaling"]["v26h8"]["runs"]
    assert weak["gpu1_cupy_fp64"]["dimensions"] == [4_686_825, 4_686_825]
    halo = weak["gpu2_cupy_fp64_halo"]
    assert halo["dimensions"] == [9_373_650, 9_373_650]
    assert halo["matvec"]["speedup"] < 1 < halo["weak_efficiency"]
    gaps = {g["topic"]: g["status"] for g in s6_archive["negative_results_and_gaps"]}
    assert gaps["v24h6_cpu_numpy_t1"] == gaps["v28h7_cpu_numba"] == "cancelled"
    assert gaps["jax"] == "unavailable" and gaps["multi_node_rdma_roce"] == "not_evaluated"
    mpi = s6_archive["orchestration"]["mpi_tasks_4rank"]
    assert mpi["complete"] and mpi["rank_hosts"] == ["c1"] * 4 and mpi["recovered_prefix"] == 4
    assert 0 < mpi["checkpoint_resume"]["warm_median_s"] < mpi["cold_or_resumed_wall_s"]
    slurm = s6_archive["orchestration"]["slurm_array"]
    array = slurm["live"]
    assert slurm["verify_elements"] == 4 and slurm["generated_script_nodelist"] == "a6"
    assert (array["host"], array["job_array"], array["array_spec"]) == ("c1", "493641_[0-3]", "0-3%2")
    assert [(t["array_task_id"], t["exit_code"]) for t in array["elements"]] == [(i, "0:0") for i in range(4)]
    assert [t["recovered_prefix"] for t in array["elements"]] == [1, 2, 3, 4]
    assert array["complete"] and array["recovered_prefix"] == 4 and array["checkpoint_resume_med_s"] > 0
