"""Tests for Issue #5: MatterCU rebrand, compatibility shim, physics invariance, and CLIs."""

from __future__ import annotations

import importlib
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


def test_nickelsim_shim_emits_deprecation_and_preserves_identity() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        ns = importlib.import_module("nickelsim")
        importlib.reload(ns)
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) >= 1
    assert "mattercu" in str(dep_warnings[0].message).lower()

    # Core top-level & nested submodule classes/exceptions share exact identity
    assert ns.__version__ == mc.__version__
    assert ns.Material is mc.Material
    assert ns.SpinHamiltonian is mc.SpinHamiltonian
    assert ns.ProvenanceViolationError is mc.ProvenanceViolationError

    import nickelsim.platform.contracts as ns_contracts
    import mattercu.platform.contracts as mc_contracts
    import nickelsim.rixs.cluster_multiplet as ns_cm
    import mattercu.rixs.cluster_multiplet as mc_cm

    assert ns_contracts.MaterialState is mc_contracts.MaterialState
    assert ns_cm.NiOClusterRIXSModel is mc_cm.NiOClusterRIXSModel

    # Submodule lazy attribute access works and missing submodule raises ModuleNotFoundError
    assert ns.structure.la3ni2o7().name == mc.structure.la3ni2o7().name
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("nickelsim.nonexistent_submodule_xyz")


def test_rebrand_physics_bitwise_invariance() -> None:
    import nickelsim as ns

    ham_mc = mc.SpinHamiltonian.heisenberg_square(J1=58.0, spin=0.5)
    ham_ns = ns.SpinHamiltonian.heisenberg_square(J1=58.0, spin=0.5)
    kp = mc.square_2d_path(n_per_segment=10, supercell_matrix=ham_mc.material.metadata["supercell_matrix"])

    e_mc = mc.LSWTSolver(ham_mc).solve(kp).energies_mev
    e_ns = ns.LSWTSolver(ham_ns).solve(kp).energies_mev
    assert np.array_equal(e_mc, e_ns)

    sum_mc = mc.XPSSpectrumModel("nio6_3d9_ct").total_spectral_weight_sum_rule()
    sum_ns = ns.XPSSpectrumModel("nio6_3d9_ct").total_spectral_weight_sum_rule()
    assert sum_mc == sum_ns == pytest.approx(6.0, abs=1e-12)


@pytest.mark.parametrize("module_name", ["mattercu.cli", "nickelsim.cli"])
def test_both_clis_work_and_doctor_json_valid(module_name: str) -> None:
    for cmd in (["info"], ["validate"]):
        proc = subprocess.run(
            [sys.executable, "-m", module_name, *cmd],
            check=True,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0
        assert proc.stdout.strip()

    doc_proc = subprocess.run(
        [sys.executable, "-m", module_name, "doctor", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(doc_proc.stdout)
    assert payload["package"] == "mattercu"
    assert payload["legacy_alias"] == "nickelsim"
    assert payload["core_ok"] is True
