"""CI architectural boundary guardrails, PEP 562 lazy loading, and compatibility shim tests (Issue #7)."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys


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

    # Diffraction (#34): depends only on constants, contracts, structure, inference
    assert _all_imported_packages("diffraction") <= {"constants", "contracts", "structure", "inference"}


def _internal_import_cycles(pkg_relpath: str) -> list[list[str]]:
    pkg_parts = pkg_relpath.split("/")
    pkg_dotted = ".".join(["mattercu", *pkg_parts])
    pkg_dir = Path(__file__).resolve().parents[1].joinpath("src", "mattercu", *pkg_parts)
    graph: dict[str, set[str]] = {}
    for py_file in sorted(pkg_dir.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        mod = py_file.stem
        deps: set[str] = set()
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1 and node.module:
                    target = node.module.split(".")[0]
                    if target != mod:
                        deps.add(target)
                elif node.level == 0 and node.module and node.module.startswith(f"{pkg_dotted}."):
                    remainder = node.module[len(pkg_dotted) + 1 :]
                    target = remainder.split(".")[0]
                    if target != mod:
                        deps.add(target)
        graph[mod] = deps

    visited: set[str] = set()
    stack: list[str] = []
    cycles: list[list[str]] = []

    def dfs(u: str) -> None:
        visited.add(u)
        stack.append(u)
        for v in sorted(graph.get(u, ())):
            if v in stack:
                cycles.append(stack[stack.index(v) :] + [v])
            elif v not in visited and v in graph:
                dfs(v)
        stack.pop()

    for node in sorted(graph):
        if node not in visited:
            dfs(node)
    return cycles


def test_diffraction_and_rixs_have_no_internal_import_cycles() -> None:
    assert _internal_import_cycles("diffraction") == []
    assert _internal_import_cycles("rixs") == []
    assert _internal_import_cycles("rixs/scan") == []
    assert _internal_import_cycles("rixs/scan/cli") == []

    # Domain modules under rixs/scan must never import upward from rixs/scan/cli
    scan_dir = Path(__file__).resolve().parents[1] / "src" / "mattercu" / "rixs" / "scan"
    for py_file in sorted(scan_dir.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not (
                    (node.level == 1 and node.module.split(".")[0] == "cli")
                    or node.module.startswith("mattercu.rixs.scan.cli")
                ), f"{py_file.name} imports upward from scan.cli"


def test_rixs_scan_package_data_and_compat_aliases() -> None:
    scan_dir = Path(__file__).resolve().parents[1] / "src" / "mattercu" / "rixs" / "scan"
    assert (scan_dir / "read_screen.swift").is_file()
    assert (scan_dir / "screen.html").is_file()

    import mattercu.rixs as rixs
    import mattercu.rixs.scan as scan
    import mattercu.rixs.scan.audit as scan_audit
    import mattercu.rixs.scan.cli as scan_cli
    import mattercu.rixs.scan.cli.alignment as scan_alignment
    import mattercu.rixs.scan.cli.lines as scan_lines
    import mattercu.rixs.scan.live_triage as scan_live
    import mattercu.rixs.scan.positioning as scan_positioning

    assert rixs.scan is scan
    assert rixs.audit_magnon_dataset is scan_audit.audit_magnon_dataset
    assert rixs.triage_live_frames is scan_live.triage_live_frames
    assert rixs.replay_location is scan_alignment.replay_location
    assert rixs.replay_campaign is scan_lines.replay_campaign
    assert rixs.positioning is scan_positioning
    assert rixs.positioning.Review is scan_positioning.Review
    assert rixs.scan_workflow is scan_cli
    assert rixs.scan_workflow.add_scan_parser is scan_cli.add_scan_parser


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
# Block optional dependencies to prove clean import without jax/edrixs/phonopy/numba/gemmi/vision
for mod in ('jax', 'edrixs', 'phonopy', 'numba', 'triqs', 'gemmi', 'skimage', 'PIL'):
    sys.modules[mod] = None

import mattercu as mc
assert mc.__version__ == '0.6.0'
heavy = [m for m in ('matplotlib', 'mattercu.correlated', 'mattercu.diffraction', 'mattercu.emulator.multi_fidelity', 'mattercu.inference.joint_inversion', 'mattercu.workflows') if m in sys.modules]
assert not heavy, f'Unexpected heavy imports on `import mattercu`: {heavy}'

# Touch each canonical domain package lazily
import mattercu.contracts
import mattercu.diffraction
import mattercu.quantum
import mattercu.inference
import mattercu.emulator
import mattercu.backends
import mattercu.rixs
import mattercu.rixs.scan
import mattercu.discovery
assert mc.diffraction is mattercu.diffraction
assert mattercu.rixs.scan is mattercu.rixs.scan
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

    assert mattercu.rixs.cluster_multiplet.NiOClusterRIXSModel is mattercu.quantum.NiOClusterRIXSModel
    assert mattercu.rixs.bilayer_embedding.BilayerEmbeddingModel is mattercu.quantum.BilayerEmbeddingModel
    assert mattercu.rixs.differentiable.DifferentiableRIXSModel is mattercu.inference.DifferentiableRIXSModel
    assert mattercu.rixs.emulator.MultiFidelityRIXSEmulator is mattercu.emulator.MultiFidelityRIXSEmulator
    assert mattercu.rixs.emulator._spectral_metrics is mattercu.emulator.multi_fidelity._spectral_metrics
    assert mattercu.rixs.gpu_backend.BatchRIXSExecutor is mattercu.backends.BatchRIXSExecutor
    assert mc.MultiFidelityRIXSEmulator is mattercu.emulator.MultiFidelityRIXSEmulator
    assert mc.run_inverse_materials_design is mattercu.discovery.run_inverse_materials_design
