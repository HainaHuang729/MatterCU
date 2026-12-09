# Migration Guide: `NickelSim` → `MatterCU` (Issue #5)

**MatterCU** (*Matter Computing Unified*, `mattercu`) is the official evolution of `NickelSim`, uniting Issues #2 (Unified A/B/C RIXS), #3 (CU-Suite algorithms & multi-fidelity emulation), #4 (Unified Quantum Materials Platform), and #5 (MatterCU rebrand) in a single modular repository.

## 1. Namespace & Availability Check Record (2026-12-02)
- **GitHub repository**: `HainaHuang729/MatterCU` — available prior to in-place rename (no collision); renamed from `HainaHuang729/NickelSim` while preserving full commit history, branches, tags, visibility (`PUBLIC`), and Issues #2/#3/#4/#5. GitHub automatically redirects legacy `NickelSim` URLs.
- **Python distribution / PyPI**: `mattercu` — checked via `https://pypi.org/pypi/mattercu/json` (`HTTP 404`, unclaimed / zero collision).
- **CLI entrypoint**: `mattercu` — legacy `nickelsim` console script and `src/nickelsim/` shim have now been retired.

## 2. Migration Steps for Users & HPC Workflows

1. **Update your Git remote** (existing local clones work unchanged after updating `origin`):
   ```bash
   git remote set-url origin git@github.com:HainaHuang729/MatterCU.git
   ```
2. **Reinstall the package**:
   ```bash
   pip install -e ".[dev]"
   ```
3. **Update Python imports**:
   ```python
   # Canonical import (PEP 562 lazy top-level facade + decoupled domain packages)
   import mattercu as mc
   from mattercu.contracts import MaterialState, PredictionConfig
   from mattercu.quantum import NiOClusterRIXSModel, FeshbachSchurSolver
   from mattercu.inference import DifferentiableRIXSModel, run_joint_inversion
   from mattercu.emulator import MultiFidelityRIXSEmulator
   from mattercu.backends import BatchRIXSExecutor
   from mattercu.discovery import run_inverse_materials_design
   ```
   All `mattercu.rixs.<moved>` paths remain supported via thin PEP 562 compatibility shims, alongside `tb2j_to_mattercu_matrix` (`tb2j_to_nickelsim_matrix` alias preserved for old scripts) and serialized CIF tags (`_nickelsim_spin`, `_nickelsim_g_factor`, `_nickelsim_magnetic`, `_nickelsim_ion_type`).
4. **Update CLI commands & Slurm scripts**:
   ```bash
   mattercu info
   mattercu doctor --json
   mattercu predict-rixs examples/configs/la3ni2o7_abinitio.yaml --mode ab_initio --dry-run
   ```

## 3. Deprecation Timeline & Removal Status
- **`v0.6.x` (Issue #5)**: Full `nickelsim` package and CLI compatibility shim (`src/nickelsim/`) emitted `DeprecationWarning` while downstream scripts migrated to `mattercu`.
- **Current state (Retired)**: `src/nickelsim/`, `nickelsim` CLI entry point, and all test/benchmark/example `nickelsim` imports have been retired and removed (`import nickelsim` raises `ModuleNotFoundError`), leaving `mattercu` as the sole package namespace while keeping archived `_nickelsim_*` CIF tag parsing intact.

## 4. Scientific Boundaries
Renaming does **not** alter physical models or claim completion of unimplemented capabilities. See [`docs/platform_architecture_audit.md`](platform_architecture_audit.md) for the live **Implemented / Planned / Unverified** matrix (including open work on live CHPC `La3Ni2O7` Mode A `hp.x`+Wannier, blind validation against raw synchrotron counts, and internal DMFT/ARPES solvers).
