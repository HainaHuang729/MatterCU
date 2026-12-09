"""Tests for Issue #5 & post-v0.6 rebrand cleanup: MatterCU namespace, removed shim, and CLI."""

from __future__ import annotations

import importlib
import importlib.util
import json
import subprocess
import sys
import warnings

import numpy as np
import pytest

import mattercu as mc


def test_mattercu_primary_import_and_clean_warnings() -> None:
    assert mc.__version__ == "0.6.0"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        reloaded = importlib.reload(mc)
        assert reloaded.__version__ == "0.6.0"
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) == 0


def test_legacy_nickelsim_shim_removed() -> None:
    assert importlib.util.find_spec("nickelsim") is None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("nickelsim")


def test_rebrand_physics_bitwise_invariance() -> None:
    ham_a = mc.SpinHamiltonian.heisenberg_square(J1=58.0, spin=0.5)
    ham_b = mc.SpinHamiltonian.heisenberg_square(J1=58.0, spin=0.5)
    kp = mc.square_2d_path(n_per_segment=10, supercell_matrix=ham_a.material.metadata["supercell_matrix"])

    e_a = mc.LSWTSolver(ham_a).solve(kp).energies_mev
    e_b = mc.LSWTSolver(ham_b).solve(kp).energies_mev
    assert np.array_equal(e_a, e_b)

    sum_rule = mc.XPSSpectrumModel("nio6_3d9_ct").total_spectral_weight_sum_rule()
    assert sum_rule == pytest.approx(6.0, abs=1e-12)


def test_mattercu_cli_works_and_doctor_json_valid() -> None:
    for cmd in (["info"], ["validate"]):
        proc = subprocess.run(
            [sys.executable, "-m", "mattercu.cli", *cmd],
            check=True,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0
        assert proc.stdout.strip()

    doc_proc = subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "doctor", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(doc_proc.stdout)
    assert payload["package"] == "mattercu"
    assert payload["core_ok"] is True
