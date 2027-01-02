# Native Multi-Phase X-Ray Rietveld & Le Bail Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a pure BSD-3-Clause, zero-external-binary native X-ray Le Bail and multi-phase staged Rietveld refinement engine in `mattercu.diffraction` with full 7-crystal-system symmetry constraints, Wyckoff coordinate projection, synchrotron `< 0.5 Å` support, March–Dollase texture, `ZMV` QPA, and 3D periodic bond-length guards, cross-validated against GSAS-II 5.12.0.

**Architecture:** Split cleanly into three focused acyclic modules under `src/mattercu/diffraction/`: `_guards.py` (shared 3D LLL periodic distance & structure invariants extracted from `rietveld.py`), `crystal_model.py` (Gemmi-backed asymmetric-unit crystal model with stabilizer-projected Wyckoff coordinates, 7-system cell Jacobians, and CIF export), and `rietveld_native.py` (instrument/data I/O, vectorized TCH pseudo-Voigt + March–Dollase forward model, Le Bail extraction, and staged multi-phase Rietveld optimizer emitting `CellEstimate.from_rietveld`-compatible reports). Integrate cleanly into `rietveld.py` (`backend="gsas2"|"native"|"auto"`), `__init__.py`, and `cli.py`.

**Tech Stack:** Python 3.10+, NumPy, SciPy (`scipy.optimize.least_squares`, `scipy.optimize.nnls`), Gemmi, pytest, ruff.

**Spec:** [2027-01-02-native-rietveld-lebail-design.md](../specs/2027-01-02-native-rietveld-lebail-design.md)

## Global Constraints

- BSD-3-Clause clean-room implementation only: NEVER vendor, copy, or import GSAS-II/FullProf source code inside `_guards.py`, `crystal_model.py`, or `rietveld_native.py`.
- Zero new mandatory dependencies beyond `mattercu[diffraction]` (`numpy`, `scipy`, `gemmi`).
- `tests/test_issue7_architecture_boundaries.py` must pass: `diffraction` depends only on `{"constants", "contracts", "structure", "inference"}` with zero internal import cycles.
- Preserve 100% backward compatibility on `refine_rietveld(...)` default `backend="gsas2"` and all existing `tests/test_diffraction*.py` tests.
- Every numerical output carries explicit `data_category` provenance and finite covariance/residual validation (`allow_nan=False`).

## Review Focus

1. **Special Wyckoff positions with diagonal/coupled coordinates** (e.g., hexagonal `(x, 2x, 1/4)` or cubic `(x, x, x)`): stabilizer projection must never drift off the Wyckoff plane or change site multiplicity after multiple optimization steps. -> Covered in Task 2 tests.
2. **Origin choice 2 (`Fd-3m:2`) & rhombohedral (`R -3 c :R` vs `:H`)**: expansion, cell parametrization, and periodic distance checks must match Gemmi/GSAS-II without halving or doubling multiplicity. -> Covered in Task 2 tests.
3. **Hard-X-ray synchrotron narrow 2θ scans (`λ < 0.5 Å`, e.g., `0.408 Å`, `3.5°–24.5°`) with `+1.8%` perturbed cell**: Le Bail pre-alignment and staged Rietveld must converge cleanly with synchrotron polarization `p ~ 0.95–0.99` and zero laboratory-wavelength exceptions. -> Covered in Task 4 tests.
4. **Substitutional disorder / shared sites (e.g., `W 0.5` + `Ta 0.5` at `(0.5, 0.5, 0.5)`)**: periodic distance checks and occupancy refinement must treat co-located sites summing `<= 1.0` as valid while rejecting over-occupied (`> 1.05`) or collapsed (`< 1.10 Å`) bonds. -> Covered in Task 1 & Task 4 tests.
5. **Unconverged / unphysical refinement stages (negative `U_iso`, negative peak width, collapsed bond)**: staged refinement must halt/roll back without corrupting `fit.tsv` or exporting unreviewed `cell_estimates`. -> Covered in Task 4 tests.

---

### Task 1: Extract Shared Periodic Physical Guards into `_guards.py`

**Files:**
- Create: `src/mattercu/diffraction/_guards.py`
- Modify: `src/mattercu/diffraction/rietveld.py`
- Test: `tests/test_diffraction_rietveld.py`

**Interfaces:**
- Consumes: `numpy`, `gemmi` (lazy via `structure._require_gemmi`)
- Produces: `_element_symbol`, `_cell_orth_matrix`, `_lll_reduce_basis`, `_min_distances_from_expanded`, `_expand_model_sites`, `_check_structure`, `_model_geometry_fingerprint`, `_diagnostics`, `_strong_correlations`, `_write_summary`

- [ ] **Step 1: Write failing import test verifying `_guards` API and zero cycles**

Add a test in `tests/test_diffraction_rietveld.py` importing `_check_structure`, `_min_distances_from_expanded`, and `_element_symbol` directly from `mattercu.diffraction._guards`.

- [ ] **Step 2: Run test to verify RED**

Run: `.venv/bin/python -m pytest -q tests/test_diffraction_rietveld.py -k test_guards_module_exports`
Expected: FAIL with `ModuleNotFoundError: No module named 'mattercu.diffraction._guards'`

- [ ] **Step 3: Create `src/mattercu/diffraction/_guards.py` and re-export in `rietveld.py`**

Move `_element_symbol`, `_cell_orth_matrix`, `_lll_reduce_basis`, `_min_distances_from_expanded`, `_expand_model_sites`, `_check_structure`, `_model_geometry_fingerprint`, `_diagnostics`, `_strong_correlations`, and `_write_summary` into `_guards.py` verbatim; import them into `rietveld.py` so existing `rietveld.*` callers/tests stay 100% compatible.

- [ ] **Step 4: Verify GREEN & zero import cycles**

Run: `ruff check src/mattercu/diffraction/_guards.py src/mattercu/diffraction/rietveld.py tests/test_diffraction_rietveld.py && .venv/bin/python -m pytest -q tests/test_diffraction_rietveld.py tests/test_issue7_architecture_boundaries.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mattercu/diffraction/_guards.py src/mattercu/diffraction/rietveld.py tests/test_diffraction_rietveld.py
git commit -m "diffraction: extract shared periodic physical guards into _guards.py"
```

---

### Task 2: Asymmetric-Unit Crystal Model (`crystal_model.py`)

**Files:**
- Create: `src/mattercu/diffraction/crystal_model.py`
- Test: `tests/test_diffraction_crystal_model.py`

**Interfaces:**
- Consumes: `structure.PowderStructure`, `structure._require_gemmi`, `_guards._min_distances_from_expanded`, `_guards._model_geometry_fingerprint`, `_guards._element_symbol`
- Produces: `AsymmetricSite`, `AsymmetricCrystal` (`from_cif`, `free_cell_names`, `free_cell_values`, `with_cell_params`, `cell_jacobian`, `free_coord_count`, `with_site_updates`, `expand_to_powder_structure`, `snapshot_dict`, `cell_mass_amu`, `density_g_cm3`, `to_cif_string`)

- [ ] **Step 1: Write failing unit tests in `tests/test_diffraction_crystal_model.py`**

Cover:
1. Loading CIFs across all 7 crystal systems (cubic `Fd-3m:2`, tetragonal `P 4/m m m`, hexagonal `P 63/m` with diagonal/mirror sites, trigonal `:H` and `:R`, orthorhombic `P n m a`, monoclinic `P 2_1/c` without IT number, triclinic `P 1`).
2. `expand_to_powder_structure()` matches `PowderStructure.from_cif()` sites, occupancies, and `b_iso` identically.
3. Wyckoff stabilizer projection: verify `coord_basis.shape == (3, d)` for fixed (`d=0`, e.g., `(0,0,0)`), 1D axis (`d=1`, e.g., `(1/3, 2/3, z)` or `(x, x, x)`), 2D mirror plane (`d=2`, e.g., `(x, y, 1/4)`), and general (`d=3`) sites; verify `with_site_updates` preserves exact multiplicity after arbitrary free perturbations!
4. `cell_jacobian` matches numerical finite-difference Jacobian `(6, n_free)` to `1e-10`.
5. `cell_mass_amu()`, `density_g_cm3()`, and `to_cif_string()` round-trip cleanly via `AsymmetricCrystal.from_cif`.
6. Review Focus #2 & #4: `Fd-3m:2` mixed site (`W 0.5 + Ta 0.5` at `(0.5, 0.5, 0.5)`) expands to 16 sites each with `max_site_occupancy == 1.0` and passes `_check_structure`.

- [ ] **Step 2: Run test to verify RED**

Run: `.venv/bin/python -m pytest -q tests/test_diffraction_crystal_model.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'mattercu.diffraction.crystal_model'`

- [ ] **Step 3: Implement `src/mattercu/diffraction/crystal_model.py`**

Implement `AsymmetricSite` and `AsymmetricCrystal` using Gemmi's `gemmi.cif.read_string` (with H–M subscript normalization), `sg.operations()`, stabilizer projector $P = \frac{1}{|G_{x_0}|} \sum_{k \in G_{x_0}} R_k$ (SVD/eigh for `+1` eigenspace basis), exact 7-system metric mapping & analytic `cell_jacobian`, exact thermal conversion `b_iso = 8 * pi^2 * u_iso` when expanding to `PowderStructure`, and clean CIF serialization.

- [ ] **Step 4: Run test to verify GREEN**

Run: `ruff check src/mattercu/diffraction/crystal_model.py tests/test_diffraction_crystal_model.py && .venv/bin/python -m pytest -q tests/test_diffraction_crystal_model.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mattercu/diffraction/crystal_model.py tests/test_diffraction_crystal_model.py
git commit -m "diffraction: add symmetry-constrained AsymmetricCrystal model with Wyckoff projection"
```

---

### Task 3: Instrument/Data I/O, Vectorized TCH Profile Kernel & Le Bail Extraction (`rietveld_native.py` Part 1)

**Files:**
- Create: `src/mattercu/diffraction/rietveld_native.py`
- Test: `tests/test_diffraction_rietveld_native.py`

**Interfaces:**
- Consumes: `crystal_model.AsymmetricCrystal`, `forward._it92_coefficients`, `forward._friedel_pairs`, `forward._structure_factors_squared`, `profile.PowderPattern`, `_guards.*`
- Produces: `InstrumentParams`, `LeBailResult`, `read_instrument_params`, `read_powder_data`, `simulate_rietveld_pattern`, `run_le_bail`

- [ ] **Step 1: Write failing tests in `tests/test_diffraction_rietveld_native.py`**

Cover:
1. `read_instrument_params` parses both GSAS-I `.prm` (lab Cu Kα1/Kα2 doublet + synchrotron monochromatic) and GSAS-II `.instprm` into exact `InstrumentParams` (centideg² → deg²).
2. `read_powder_data` reads `.xy`/`.xye`, GSAS-I `BANK CONST STD/ESD`, and `.fxye` (centidegrees → degrees).
3. `simulate_rietveld_pattern` produces exact TCH pseudo-Voigt profile with polarization factor, Kα₁/Kα₂ doublet, Chebyshev background, and March–Dollase texture (`r != 1.0` changes `(00l)/(hk0)` ratio monotonically while `r == 1.0` equals random powder).
4. `run_le_bail` recovers cell parameters (`< 0.05%` error) and `Rwp < 2%` on both:
   - a synthetic Cu Kα orthorhombic pattern started from a `+2.0%` perturbed cell, and
   - a synthetic synchrotron (`λ = 0.408 Å`, `3.5°–24.5°`, `polarization = 0.95`) cubic pattern started from a `+1.8%` perturbed cell (Review Focus #3).

- [ ] **Step 2: Run test to verify RED**

Run: `.venv/bin/python -m pytest -q tests/test_diffraction_rietveld_native.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'mattercu.diffraction.rietveld_native'`

- [ ] **Step 3: Implement I/O, vectorized TCH + March–Dollase kernel, and `run_le_bail` in `src/mattercu/diffraction/rietveld_native.py`**

Key design details:
- Internal profile units use standard Caglioti FWHM² in deg² (`H_G^2 = U tan^2(theta) + V tan(theta) + W`, `H_L = X / cos(theta) + Y tan(theta)`). `read_instrument_params` converts GSAS-I `.prm` / GSAS-II `.instprm` Gaussian variance parameters (`U, V, W` in centideg²) via `8 * ln(2) * 1e-4` and Lorentzian `X, Y` (centideg) via `1e-2`, plus GSAS-I `INS 1 ICONS` (`Lam1, Lam2, Zero[centideg], _, Polariz, _, Ratio`) and `PRCF12` Finger–Cox–Jephcoat `S/L, H/L` asymmetry parameters.
- Forward kernel evaluates exact per-unit-cell intensities $y_{\text{calc}} = b(2\theta) + \sum_p S_p \sum_{hkl \text{ (both } \pm\text{)}} |F_{hkl}|^2 LP(2\theta) P_{hkl}(r_p) \Omega(2\theta - 2\theta_{hkl})$ (no $1/V_p^2$ factor inside $|F_{hkl}|^2$, matching Hill–Howard $w_p \propto S_p M_{\text{cell},p} V_p$), vectorized over active peak windows (`±12 H`) in pure NumPy.
- In `run_le_bail`: optional coarse 1D isotropic cell scale scan over `[-max_prescale_dilation, +max_prescale_dilation]` when `prescale_cell=True` (using fast peak/correlation overlap — works at ALL wavelengths including `< 0.5 Å`!), followed by alternating Le Bail intensity extraction + `scipy.optimize.least_squares` over `(free_cell, zero_deg, U, V, W, X, Y)`.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `ruff check src/mattercu/diffraction/rietveld_native.py tests/test_diffraction_rietveld_native.py && .venv/bin/python -m pytest -q tests/test_diffraction_rietveld_native.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mattercu/diffraction/rietveld_native.py tests/test_diffraction_rietveld_native.py
git commit -m "diffraction: add native X-ray instrument I/O, TCH/March-Dollase forward kernel, and Le Bail extraction"
```

---

### Task 4: Staged Multi-Phase Native Rietveld Optimizer & Physical Guards (`rietveld_native.py` Part 2)

**Files:**
- Modify: `src/mattercu/diffraction/rietveld_native.py`
- Test: `tests/test_diffraction_rietveld_native.py`

**Interfaces:**
- Consumes: Task 1–3 components
- Produces: `refine_rietveld_native(cif, pattern, instrument=None, *, out_dir, data_category=None, two_theta_range=None, refine_shift=False, preferred_orientation=None, occupancy_site=None, cycles=8, prescale_cell=False, max_prescale_dilation=0.03, background_degree=6, wavelength=None, secondary_wavelength=None, secondary_ratio=0.5, polarization=None, rollback_on_reject=False) -> dict`

- [ ] **Step 1: Write failing tests in `tests/test_diffraction_rietveld_native.py`**

Cover:
1. **Single-phase full structural recovery**: synthetic Cu Kα orthorhombic/tetragonal crystal with `+1.8%` perturbed cell, perturbed Wyckoff free coordinate (`+0.025`), perturbed `U_iso` (`0.005` vs true `0.020`), and non-zero `zero_deg = 0.08°`: `refine_rietveld_native(..., prescale_cell=True, refine_shift=True)` completes with `status == "completed"`, recovers `a, b, c` within `< 0.05%`, atomic coordinate within `< 0.003`, `U_iso` within `< 0.005`, `density_g_cm3` within `< 0.2%`, exports valid `fit.tsv`, `refined_*.cif`, `summary.json`, and loads cleanly into `CellEstimate.from_rietveld(report, phase_name, reviewed=True)`.
2. **Multi-phase Hill–Howard `ZMV` QPA**: synthetic 70/30 wt% two-phase mixture (`Cu` + `MgO` or two distinct structures): recovers weight fractions within `±1.0 wt%` and propagates positive finite `weight_fraction_sd`.
3. **March–Dollase preferred orientation**: synthetic textured pattern (`r = 0.72` along `(0, 0, 1)`): recovers `r` within `±0.03` and drops `Rwp` from `> 10%` to `< 1%`.
4. **Synchrotron `< 0.5 Å` perturbed cell (`+1.8%`)** (Review Focus #3): recovers true cell `< 0.05%` and valid `U_iso` with `prescale_cell=True`.
5. **Physical guard & rollback enforcement** (Review Focus #4 & #5):
   - Substitutional mixed site (`W 0.5 + Ta 0.5` at `(0.5, 0.5, 0.5)` in `Fd-3m:2`) refines cleanly with `max_site_occupancy == 1.0`.
   - Forced unphysical occupancy / bond-collapse rejection halts cleanly (`status == "incomplete"`, empty `cell_estimates`, rejected stage logged with reason) or rolls back when `rollback_on_reject=True`.

- [ ] **Step 2: Run test to verify RED**

Run: `.venv/bin/python -m pytest -q tests/test_diffraction_rietveld_native.py -k "refine_rietveld_native"`
Expected: FAIL with `ImportError` / `AttributeError`

- [ ] **Step 3: Implement `refine_rietveld_native` in `src/mattercu/diffraction/rietveld_native.py`**

Implement staged refinement (`initial → scale_background → cell → profile → [preferred_orientation] → positions → displacements → [occupancy]`):
- Compute exact weighted covariance `cov = s2 * pinv(J^T J)` from converged `scipy.optimize.least_squares` Jacobian `res.jac`, check for strong correlations (`|r| > 0.95`), map free cell covariance via `J_cell @ cov_cell @ J_cell.T` into `CellEstimate`-compatible `cell_estimates`.
- Enforce `_check_structure(model, initial)` at every stage; write `fit.tsv`, `refined_<phase>.cif`, and `summary.json` (with `allow_nan=False`).
- Compute multi-phase Hill–Howard weight fractions $w_p = \frac{S_p M_{\text{cell},p} V_p}{\sum_q S_q M_{\text{cell},q} V_q}$ and linear error propagation from scale covariance.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `ruff check src/mattercu/diffraction/rietveld_native.py tests/test_diffraction_rietveld_native.py && .venv/bin/python -m pytest -q tests/test_diffraction_rietveld_native.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mattercu/diffraction/rietveld_native.py tests/test_diffraction_rietveld_native.py
git commit -m "diffraction: implement staged multi-phase native X-ray Rietveld optimizer"
```

---

### Task 5: Wire Unified Backend (`rietveld.py`, `__init__.py`, `cli.py`) & Cross-Validate Against Real GSAS-II 5.12.0

**Files:**
- Modify: `src/mattercu/diffraction/rietveld.py`
- Modify: `src/mattercu/diffraction/__init__.py`
- Modify: `src/mattercu/diffraction/cli.py`
- Modify: `docs/diffraction_rietveld.md`
- Test: `tests/test_diffraction_rietveld_native.py`

**Interfaces:**
- Consumes: `rietveld_native.refine_rietveld_native`, `rietveld_native.run_le_bail`, `crystal_model.AsymmetricCrystal`
- Produces: `refine_rietveld(..., backend="gsas2"|"native"|"auto")`, public exports in `mattercu.diffraction.__all__`, CLI `mattercu xrd rietveld --backend {gsas2,native,auto}`

- [ ] **Step 1: Write failing integration & GSAS-II cross-validation tests**

Add to `tests/test_diffraction_rietveld_native.py`:
1. `test_refine_rietveld_backend_dispatch`: calls `refine_rietveld(..., backend="native")` without GSAS-II and verifies `report["engine"] == "mattercu_native"` and `status == "completed"`.
2. `test_native_vs_gsasii_pbso4_cross_validation` (skipped only if `MATTERCU_GSASII_TESTDATA` unset): runs BOTH `refine_rietveld(..., backend="gsas2")` and `refine_rietveld(..., backend="native")` on real measured `PBSO4.XRA` + `INST_XRY.PRM` + `PbSO4-Wyckoff.cif` (and on `+1.8%` perturbed `PbSO4` with `prescale_cell=True`), verifying:
   - Native engine recovers `a, b, c` within `<= 0.05%` of GSAS-II 5.12.0 (`8.4814, 5.3995, 6.9613 Å`);
   - Native `Rwp < 15%` and physical structure passes `_check_structure`;
   - `CellEstimate.from_rietveld` works identically on both reports.
3. CLI smoke test for `mattercu xrd rietveld --backend native`.

- [ ] **Step 2: Run tests to verify RED**

Run: `.venv/bin/python -m pytest -q tests/test_diffraction_rietveld_native.py -k "backend_dispatch or cross_validation or cli"`
Expected: FAIL (`backend` unexpected keyword argument)

- [ ] **Step 3: Wire `backend` in `rietveld.py`, export symbols in `__init__.py`, update `cli.py` and `docs/diffraction_rietveld.md`**

- Keep `refine_rietveld` default `backend="gsas2"` so all existing tests stay untouched.
- Add `--backend {gsas2,native,auto}` to `mattercu xrd rietveld` and a `mattercu xrd lebail` subcommand in `cli.py`.
- Document native vs GSAS-II backend capabilities and parity boundaries in `docs/diffraction_rietveld.md`.

- [ ] **Step 4: Full Verification Gate (ruff + GSAS-II cross-validation + architecture + full repo pytest)**

Run:
1. `ruff check src/mattercu/diffraction tests/test_diffraction*.py`
2. `MATTERCU_GSASII_TESTDATA=/Users/amadeus/opt/GSAS-II/tests/testinp /Users/amadeus/opt/gsas2-mattercu/bin/python -m pytest -q tests/test_diffraction*.py tests/test_heuristic_*.py tests/test_issue7_architecture_boundaries.py tests/test_issue5_mattercu_rebrand.py`
3. `.venv/bin/python -m pytest -q`
Expected: `0` ruff errors, `0` failures across both suites, live `PbSO4` native vs GSAS-II 5.12.0 cross-validation PASS!

- [ ] **Step 5: Commit**

```bash
git add src/mattercu/diffraction/rietveld.py src/mattercu/diffraction/__init__.py src/mattercu/diffraction/cli.py docs/diffraction_rietveld.md tests/test_diffraction_rietveld_native.py
git commit -m "diffraction: wire native Rietveld/Le Bail backend and GSAS-II cross-validation"
```
