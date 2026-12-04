"""CI architectural boundary guardrails, PEP 562 lazy loading, and compatibility shim tests (Issue #7)."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

import pytest


def _top_level_imported_packages(pkg_name: str) -> set[str]:
    """Collect all top-level (module-scope) `mattercu.<subpkg>` dependencies of a subpackage."""
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "mattercu" / pkg_name
    deps: set[str] = set()
    for py_file in pkg_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mattercu."):
                dst = node.module.split(".")[1]
                if dst != pkg_name:
                    deps.add(dst)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("mattercu."):
                        dst = alias.name.split(".")[1]
                        if dst != pkg_name:
                            deps.add(dst)
    return deps


def _all_imported_packages(pkg_name: str) -> set[str]:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "mattercu" / pkg_name
    deps: set[str] = set()
    for py_file in pkg_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mattercu."):
                dst = node.module.split(".")[1]
                if dst != pkg_name:
                    deps.add(dst)
    return deps


def test_acyclic_domain_layer_import_boundaries() -> None:
    # Layer 0: contracts depends ONLY on constants (no circular/upward imports)
    assert _all_imported_packages("contracts") <= {"constants"}

    # Layer 1: structure depends ONLY on constants / contracts
    assert _all_imported_packages("structure") <= {"constants", "contracts"}

    # Layer 1b: electronic has ZERO top-level imports from rixs, inference, emulator, discovery, workflows, cli
    elec_top = _top_level_imported_packages("electronic")
    assert elec_top.isdisjoint({"rixs", "inference", "emulator", "discovery", "workflows", "cli"})

    # Layer 2: quantum depends ONLY on constants, contracts, structure, hamiltonian
    quantum_all = _all_imported_packages("quantum")
    assert quantum_all <= {"constants", "contracts", "structure", "hamiltonian"}

    # Layer 2b: native impurity and lattice solvers
    assert _all_imported_packages("correlated") <= {
        "constants", "contracts", "structure", "electronic", "hamiltonian", "quantum", "spectroscopy",
    }

    # Layer 3/4: backends must never depend upward on discovery, workflows, or cli
    assert _all_imported_packages("backends").isdisjoint({"discovery", "workflows", "cli"})


def test_moved_rixs_stubs_have_no_implementations() -> None:
    rixs_dir = Path(__file__).resolve().parents[1] / "src" / "mattercu" / "rixs"
    moved_stubs = (
        "atomic.py",
        "cluster_multiplet.py",
        "schur_embedding.py",
        "bilayer_embedding.py",
        "prediction_config.py",
        "schemas.py",
        "differentiable.py",
        "sample_constraints.py",
        "joint_inversion.py",
        "emulator.py",
        "gpu_backend.py",
    )
    for fname in moved_stubs:
        p = rixs_dir / fname
        src = p.read_text(encoding="utf-8")
        lines = src.splitlines()
        assert len(lines) < 40, f"{fname} still contains {len(lines)} lines instead of a thin stub."
        tree = ast.parse(src)
        defs = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        assert len(defs) == 0, f"{fname} still defines classes {[d.name for d in defs]}"


def test_pep562_lazy_root_import_and_optional_dependency_isolation() -> None:
    code = """
import sys
# Block optional dependencies to prove clean import without jax/edrixs/phonopy/numba
for mod in ('jax', 'edrixs', 'phonopy', 'numba', 'triqs'):
    sys.modules[mod] = None

import mattercu as mc
assert mc.__version__ == '0.6.0'
heavy = [m for m in ('matplotlib', 'mattercu.correlated', 'mattercu.emulator.multi_fidelity', 'mattercu.inference.joint_inversion', 'mattercu.workflows') if m in sys.modules]
assert not heavy, f'Unexpected heavy imports on `import mattercu`: {heavy}'

# Touch each canonical domain package lazily
import mattercu.contracts
import mattercu.quantum
import mattercu.inference
import mattercu.emulator
import mattercu.backends
import mattercu.rixs
import mattercu.discovery
from mattercu.electronic import run_edrixs_spectrum
assert callable(run_edrixs_spectrum)
"""
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert proc.returncode == 0


def test_canonical_and_legacy_shim_object_identity() -> None:
    import mattercu as mc
    import mattercu.backends
    import mattercu.contracts
    import mattercu.discovery
    import mattercu.emulator
    import mattercu.inference
    import mattercu.quantum
    import mattercu.rixs.bilayer_embedding
    import mattercu.rixs.cluster_multiplet
    import mattercu.rixs.differentiable
    import mattercu.rixs.emulator
    import mattercu.rixs.gpu_backend
    import nickelsim as ns

    assert mattercu.rixs.cluster_multiplet.NiOClusterRIXSModel is mattercu.quantum.NiOClusterRIXSModel
    assert mattercu.rixs.bilayer_embedding.BilayerEmbeddingModel is mattercu.quantum.BilayerEmbeddingModel
    assert mattercu.rixs.differentiable.DifferentiableRIXSModel is mattercu.inference.DifferentiableRIXSModel
    assert mattercu.rixs.emulator.MultiFidelityRIXSEmulator is mattercu.emulator.MultiFidelityRIXSEmulator
    assert mattercu.rixs.emulator._spectral_metrics is mattercu.emulator.multi_fidelity._spectral_metrics
    assert mattercu.rixs.gpu_backend.BatchRIXSExecutor is mattercu.backends.BatchRIXSExecutor
    assert mc.MultiFidelityRIXSEmulator is mattercu.emulator.MultiFidelityRIXSEmulator
    assert mc.run_inverse_materials_design is mattercu.discovery.run_inverse_materials_design
    assert ns.MultiFidelityRIXSEmulator is mc.MultiFidelityRIXSEmulator
