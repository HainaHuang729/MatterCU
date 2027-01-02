# Native Multi-Phase X-Ray Rietveld & Le Bail Engine (Phase 1) — Design Specification

- **Date:** 2027-01-02
- **Status:** Draft for approval (Approach A selected)
- **Target Repo:** `MatterCU` (`/Users/amadeus/Documents/ChatGPT/工作/MatterCU`)
- **License:** BSD-3-Clause (clean-room pure Python / NumPy / SciPy / Gemmi implementation; zero GSAS-II or FullProf source redistribution)

---

## 1. Intent & Why

`MatterCU` already provides strong deterministic powder-diffraction building blocks (`PowderStructure`, `powder_reflections`, `fit_bragg_brentano`, `fit_peaks`, `analyze_broadening`, `index_peaks`, and an optional GSAS-II adapter `refine_rietveld`). However:
1. FullProf (`fp2k`) is a closed-source binary and GSAS-II carries a grant-back open-source license plus heavy compiled Fortran/C++ ABI dependencies (Python 3.11 / NumPy 1.26 lock-in). Neither can be cleanly recompiled or vendored into BSD-3 `MatterCU`.
2. `fit_bragg_brentano` only supports laboratory wavelengths `[0.5, 3.0] Å` with a single isotropic lattice-dilation scalar and fixed atomic parameters. It cannot refine anisotropic crystal-system cell parameters, atomic positions (`xyz`), isotropic thermal factors (`U_iso`), site occupancies, preferred orientation, or hard-X-ray synchrotron patterns (`< 0.5 Å`), nor perform Le Bail intensity extraction.

Phase 1 delivers a **clean-room, zero-external-binary, BSD-3-Clause native X-ray Rietveld and Le Bail engine** inside `mattercu.diffraction` that achieves numerical parity with GSAS-II on standard single- and multi-phase laboratory and synchrotron powder X-ray refinements, while keeping GSAS-II as an optional cross-validation backend.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **7-crystal-system symmetry-constrained cell refinement** (cubic, tetragonal, hexagonal, trigonal `:H` & `:R`, orthorhombic, monoclinic any unique axis, triclinic) with exact 6×6 `CellEstimate`-compatible covariance matrices.
- **Exact space-group Wyckoff coordinate projection** so refining asymmetric-unit fractional coordinates `xyz` never breaks site symmetry across all 230 International Tables space groups and origin choices.
- **Iterative Le Bail extraction (`run_le_bail`)** for model-free cell/profile pre-alignment (solving large initial lattice shifts `+1%..3%` on both laboratory and synchrotron `< 0.5 Å` patterns).
- **Full staged multi-phase X-ray Rietveld refinement (`refine_rietveld_native`)**:
  - Arbitrary X-ray wavelength (lab Cu/Mo/Co/Ag Kα₁/Kα₂ doublets AND synchrotron `< 0.5 Å` with exact polarization factor).
  - Stages: `initial → scale_background → cell → profile → preferred_orientation (optional) → positions → displacements → occupancy (optional)`.
  - TCH pseudo-Voigt profile (`U, V, W, X, Y`) + low-angle axial asymmetry + Chebyshev background + March–Dollase preferred orientation + Hill–Howard (`ZMV`) multi-phase weight fractions with propagated uncertainties.
  - Shared **3D LLL-reduced periodic minimum interatomic distance guard** (`>= 1.10 Å` non-H, `>= 0.75 Å` H), `U_iso ∈ [0.0, 0.25]` Å², `occ ∈ (0, 1]`, site-multiplicity preservation, and automatic stage rollback on any physical or statistical rejection.
- **Backward-compatible API & CLI**: keep `refine_rietveld(..., backend="gsas2")` default unchanged; add `backend="native" | "auto" | "gsas2"`, export `run_le_bail`, `refine_rietveld_native`, `AsymmetricCrystal`, and add `mattercu xrd rietveld --backend native|gsas2`.
- **GSAS-II 5.12.0 cross-validation**: on real measured `PbSO4` (`PBSO4.XRA`), recover unit-cell lengths within `< 0.05%` of GSAS-II 5.12.0 and converged physical `Rwp` / coordinates / `U_iso`.

### Non-Goals (Deferred to Phase 2 / Optional Backends)
- Neutron CW/TOF diffraction and TOF back-to-back exponential profiles (Phase 2).
- Low-symmetry orthorhombic/monoclinic blind indexing (Phase 2).
- Anisotropic displacement parameters (`U_ani`), magnetic structures, 2D area-detector integration, PDF, or binary `.gpx` serialization.

### Anti-Goals
- Never vendor, recompile, or import GSAS-II/FullProf source code inside the native engine.
- Never add mandatory heavy dependencies (`jax`, `numba`, `torch`) to `mattercu[diffraction]`.
- Never violate `tests/test_issue7_architecture_boundaries.py` (no upward imports out of `diffraction`, zero internal import cycles).
- Never accept a lower `Rwp` stage that introduces negative `U_iso`, `occ > 1`, degenerate cells, or collapsed periodic interatomic distances.

---

## 3. Approaches Considered

1. **Approach A (Selected): Dedicated `crystal_model.py` + `_guards.py` + `rietveld_native.py` (pure NumPy/SciPy + Gemmi)**
   - Clean separation of asymmetric-unit crystallography, shared periodic physical guards, and vectorized Le Bail / Rietveld optimization. Zero regression risk on `bragg_brentano.py` calibration tests; naturally extensible to Phase 2 neutron backends.
2. **Approach B (Rejected): Expand `bragg_brentano.py` in place**
   - `bragg_brentano.py` is tightly coupled to fixed-structure variable projection, `[0.5, 3] Å` lab limits, and `PhaseResponseCalibration`. Overloading it with Wyckoff coordinate refinement, Le Bail, and multi-stage rollback would create a fragile monolith.
3. **Approach C (Rejected for Phase 1): Require JAX autodiff/JIT**
   - `jax` is an optional GPU extra not installed in standard CPU environments. Pure NumPy/SciPy keeps `mattercu[diffraction]` lightweight and universally installable.

---

## 4. Module Architecture & Contracts

All new modules live under `src/mattercu/diffraction/` with strictly acyclic imports:
`_guards.py` ← `crystal_model.py` ← `rietveld_native.py` ← `rietveld.py` ← `cli.py` (and `__init__.py`).

### 4.1 `_guards.py` (Shared Physical & Periodic Geometry Invariants)
- Extracted cleanly from `rietveld.py` (zero behavioral change to existing GSAS-II tests):
  - `_element_symbol(label: str) -> str`
  - `_cell_orth_matrix(cell: Mapping[str, float]) -> np.ndarray`
  - `_lll_reduce_basis(basis: np.ndarray) -> np.ndarray`
  - `_min_distances_from_expanded(expanded, cell) -> tuple[float | None, tuple[str, str] | None, float | None, tuple[str, str] | None]`
  - `_check_structure(model, initial, *, min_non_h_distance=1.10, min_h_distance=0.75) -> None`
  - `_model_geometry_fingerprint(snap) -> str`

### 4.2 `crystal_model.py` (Asymmetric-Unit Crystallography & Symmetry Projection)
- `AsymmetricSite`: `label`, `element`, `fract_xyz` `(3,)`, `occupancy`, `u_iso` (Å²), `multiplicity`, `symmetry_code`, `coord_basis` `(3, d)` where `d ∈ {0, 1, 2, 3}` is the exact orthonormal basis of the `+1`-eigenspace of the site-stabilizer projector $P_{x_0} = \frac{1}{|G_{x_0}|} \sum_{k \in G_{x_0}} R_k$.
- `AsymmetricCrystal`:
  - `from_cif(path, *, data_category=None) -> AsymmetricCrystal`: loads via Gemmi (reusing H–M screw-axis subscript normalization `P 2_1/c -> P 21/c`), rejects anisotropic `U_ani`, validates space group & cell compatibility, builds stabilizer-projected `coord_basis` for every asymmetric site, and caches `sg.operations()`.
  - `free_cell_names() -> tuple[str, ...]`: minimal symmetry-allowed free cell parameters for all 7 crystal systems (handles rhombohedral `:R` vs hexagonal `:H` and monoclinic unique axis `a`/`b`/`c`).
  - `with_cell_params(free_values) -> AsymmetricCrystal` & `cell_jacobian(free_values) -> np.ndarray` `(6, n_free)` mapping free parameters to `(a, b, c, alpha, beta, gamma)`.
  - `with_site_updates(dx_free, u_isos, occupancies) -> AsymmetricCrystal`: updates `fract_xyz = (x0 + B @ du) % 1.0`, guaranteeing invariant Wyckoff multiplicity.
  - `expand_to_powder_structure() -> PowderStructure`: expands asymmetric sites to full unit-cell `PowderStructure` (exact drop-in match with `PowderStructure.from_cif`).
  - `snapshot_dict() -> dict`: builds the exact snapshot dictionary consumed by `_check_structure` (including `min_non_h_distance_angstrom`, `min_h_distance_angstrom`, `max_site_occupancy`, `cell`, `sites`, `geometry_fingerprint`).
  - `cell_mass_amu() -> float` & `density_g_cm3() -> float`.
  - `to_cif_string() -> str`: exports a clean, standard isotropic CIF with refined cell, positions, occupancies, and `U_iso`.

### 4.3 `rietveld_native.py` (Instrument I/O, Le Bail & Staged Multi-Phase Rietveld)
- **Data & Instrument Readers**:
  - `InstrumentParams` dataclass: `wavelength` (Å), `secondary_wavelength` (`float | None`), `secondary_ratio` (`float`), `polarization` (`float`, default `0.5` unpolarized lab; `0.95..0.99` synchrotron), `zero_deg`, `u_deg2`, `v_deg2`, `w_deg2`, `x_deg`, `y_deg`, `asym` (`0.0`).
  - `read_instrument_params(path: Path) -> InstrumentParams`: parses both **GSAS-I `.prm`** (`INS  1 ICONS`, `INS  1PRCF11/12`, converting centideg² → deg²) and **GSAS-II `.instprm`** (`Lam`/`Lam1`/`Lam2`/`U`/`V`/`W`/`X`/`Y`/`Polariz.`).
  - `read_powder_data(path: Path, *, data_category=None) -> PowderPattern`: supports `.xy` / `.xye` (delegating to `PowderPattern.read`), GSAS-I `BANK ... CONST ... STD/ESD` (`.xra`, `.gsa`, `.dat`), and APS 11-BM `.fxye` (centidegrees → degrees).
- **Forward Profile Kernel (Vectorized NumPy)**:
  - Generates unique reflections (`_friedel_pairs` + exact coherent $|F_{hkl}|^2$ via neutral IT92 form factors, optional Cromer–Liberman dispersion, polarization factor $LP = \frac{(1-p) + p \cos^2(2\theta)}{\sin^2\theta \cos\theta}$, optional March–Dollase preferred orientation $P_{hkl}(r)$).
  - TCH pseudo-Voigt profile (`H_G`, `H_L` → `H`, `η`) evaluated on active peak support (`|Δ2θ| <= 12 H`) with optional low-angle asymmetry and Kα₁/Kα₂ doublet summation.
  - Analytical linear least-squares / NNLS background (Chebyshev polynomials on `[-1, 1]`) + phase scale factors (variable projection inside Le Bail / coarse search, joint weighted `least_squares` with `method="trf"` in final Rietveld stages for exact parameter covariance `J^T W J`).
- **Le Bail Extraction (`run_le_bail`)**:
  - Given `AsymmetricCrystal` + `PowderPattern` + `InstrumentParams`: optional 1D coarse isotropic cell pre-scan (`±max_prescale_dilation`) when initial cell offset is large, followed by alternating Le Bail reflection intensity update $I_{hkl}^{(k+1)} = I_{hkl}^{(k)} \sum_i \frac{\max(y_i - b_i, 0)}{\max(y_{\text{calc},i} - b_i, \epsilon)} \Omega_i(hkl)$ and nonlinear `(cell, zero, U, V, W, X, Y)` optimization.
  - Returns `LeBailResult` (`crystal`, `instrument`, `rwp_percent`, `rp_percent`, `gof`, `calculated`, `background`, `residual`, `reflection_intensities`, `warnings`).
- **Staged Multi-Phase Rietveld (`refine_rietveld_native`)**:
  - Accepts single CIF or sequence/mapping of CIFs (`cif: Path | Sequence[Path] | Mapping[str, Path]`), `pattern`, optional `instrument` (path or `InstrumentParams`), `out_dir`, `two_theta_range`, `refine_shift`, `refine_preferred_orientation` (`dict[str, tuple[int,int,int]] | None`), `occupancy_site`, `prescale_cell`, `le_bail_prealign` (default `True` when `prescale_cell=True`), `cycles`.
  - Runs strict stage sequence:
    1. `initial` (unrefined baseline snapshot + physical check)
    2. `scale_background` (Chebyshev background + phase scale factors)
    3. `cell` (symmetry-constrained free cell parameters for all phases; preceded by Le Bail cell pre-alignment if `prescale_cell=True` — works on BOTH lab and `< 0.5 Å` synchrotron!)
    4. `profile` (`Zero` if `refine_shift`, plus `U, V, W, X, Y` with positive FWHM bounds)
    5. `preferred_orientation` (only when `preferred_orientation` axes specified; March–Dollase `r ∈ [0.3, 3.0]`)
    6. `positions` (Wyckoff-projected `xyz` for free atomic sites)
    7. `displacements` (`U_iso ∈ [0.0, 0.25]` Å² per phase or per site)
    8. `occupancy` (only when `occupancy_site` specified; `occ ∈ (0, 1]`)
  - **Strict Physical & Statistical Gate per Stage**:
    - Calls `_check_structure(model, initial)` (exact 3D LLL periodic bond distances, `U_iso`, `occ`, volume drift, site multiplicity).
    - Rejects non-convergence, singular normal matrix, negative peak widths, or `Rwp` degradation `> 0.5%`.
    - On rejection: records rejected stage with exact `reason`, rolls back to last accepted state (or stops cleanly with `status="incomplete"` when early structural/cell stages fail, matching `refine_rietveld` contract; optional late stages like `displacements` can either halt with `incomplete` or support `rollback_late_stages=True` policy — default matches `refine_rietveld`'s explicit stop-on-rejection semantics unless `rollback_on_reject=True` is opted in!).
  - **Outputs written to `out_dir`**:
    - `summary.json` (100% compatible with `CellEstimate.from_rietveld(report, phase_name)`! Includes `engine: "mattercu_native"`, `phases`, `weight_fractions`, `weight_fraction_sd`, `densities_g_cm3`, `stages`, `cell_estimates`, `rwp_percent`, `gof`, `warnings`)
    - `fit.tsv` (same 6-column TSV header as `rietveld.py`)
    - `refined_<phase>.cif` (standard isotropic CIF per phase)

### 4.4 Integration in `rietveld.py`, `__init__.py`, and `cli.py`
- `rietveld.py`: imports shared physical guards from `_guards.py`; adds `backend: Literal["gsas2", "native", "auto"] = "gsas2"` to `refine_rietveld(...)` (`"auto"` uses `"native"` if GSAS-II is unavailable or `"gsas2"` if installed; `"gsas2"` preserves 100% backward compatibility).
- `__init__.py`: exports `AsymmetricCrystal`, `AsymmetricSite`, `InstrumentParams`, `LeBailResult`, `refine_rietveld_native`, `run_le_bail`.
- `cli.py`: adds `--backend {gsas2,native,auto}` to `mattercu xrd rietveld` and optional `mattercu xrd lebail`.

---

## 5. Verification & Cross-Validation Criteria

1. **Unit & Symmetry Tests (no GSAS-II required)**:
   - Wyckoff projection preserves exact site multiplicity across cubic (`Fd-3m:2`), hexagonal (`P 63/m`), trigonal (`R -3 :H` & `:R`), tetragonal (`P 4/m m m`), orthorhombic (`P n m a`), monoclinic (`P 2_1/c`), and triclinic (`P 1`).
   - Synthetic noiseless & noisy single-phase and two-phase mixtures: recovers perturbed cell (`+2%`), atomic coordinate shifts (`0.02` frac), `U_iso`, March–Dollase `r = 0.75`, and exact two-phase `ZMV` weight fractions (`±0.5 wt%`) and crystallographic density (`±0.1%`).
   - Synchrotron short wavelength (`0.408 Å`, `2θ = 3.5°–24.5°`) with `+1.8%` perturbed starting cell converges cleanly via Le Bail pre-alignment + native Rietveld.
   - Physical guard rejects bond collapse (`< 1.10 Å`) and negative `U_iso` identically to `rietveld.py`.
2. **Real Experimental Cross-Validation vs GSAS-II 5.12.0** (`MATTERCU_GSASII_TESTDATA`):
   - Real `PbSO4` (`PBSO4.XRA` + `INST_XRY.PRM` + `PbSO4-Wyckoff.cif`): native engine matches GSAS-II 5.12.0 refined `a, b, c` within `<= 0.05%` (and perturbed `+1.8%` `PbSO4` recovers true cell within `<= 0.05%` without GSAS-II!), passes `_check_structure`, and produces valid `CellEstimate.from_rietveld`.
3. **Architecture & Lint Guardrails**:
   - `ruff check` → `0` errors.
   - `tests/test_issue7_architecture_boundaries.py` → `0` import cycles, allowed layer dependencies intact.
   - Full repo `pytest` (`MatterCU/.venv` + `gsas2-mattercu`) → `0` regressions.
