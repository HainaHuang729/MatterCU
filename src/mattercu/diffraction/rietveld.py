"""Optional GSAS-II adapter for one constant-wavelength X-ray histogram and one CIF."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import traceback
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np

from mattercu.constants import validate_data_category

from ._guards import (
    _MIN_H_DISTANCE_ANGSTROM as _MIN_H_DISTANCE_ANGSTROM,
    _MIN_NON_H_DISTANCE_ANGSTROM as _MIN_NON_H_DISTANCE_ANGSTROM,
    _cell_orth_matrix as _cell_orth_matrix,
    _check_structure as _check_structure,
    _diagnostics as _diagnostics,
    _element_symbol as _element_symbol,
    _exact_shift_grid as _exact_shift_grid,
    _expand_model_sites_gemmi as _expand_model_sites_gemmi,
    _is_hydrogen as _is_hydrogen,
    _lll_reduce_3d as _lll_reduce_3d,
    _min_distances_from_expanded as _min_distances_from_expanded,
    _model_geometry_fingerprint as _model_geometry_fingerprint,
    _strong_correlations as _strong_correlations,
    _write_summary as _write_summary,
)
from .bragg_brentano import fit_bragg_brentano
from .profile import PowderPattern
from .rietveld_native import InstrumentParams, refine_rietveld_native
from .structure import PowderStructure
from .uncertainty import CellEstimate


def _prescale_cif_if_needed(
    cif_path, data, hist, radiation, max_dilation, out, data_category
):
    """Estimate isotropic lattice mismatch via wide-dilation Bragg-Brentano before GSAS-II."""
    import gemmi

    lam1_raw = radiation.get("Lam1") if "Lam1" in radiation else radiation.get("Lam")
    if lam1_raw is None or not math.isfinite(float(lam1_raw)) or float(lam1_raw) <= 0:
        raise ValueError("Missing valid primary wavelength in GSAS-II instrument parameters")
    lam1 = float(lam1_raw)
    if not 0.5 <= lam1 <= 3.0:
        return cif_path, {
            "applied": False,
            "dilation": 0.0,
            "scale_factor": 1.0,
            "reason": f"wavelength_outside_bragg_brentano_range: {lam1:.6f}",
        }
    lam2_raw = radiation.get("Lam2")
    ratio_raw = float(radiation.get("I(L2)/I(L1)", 0.5))
    lam2 = (
        float(lam2_raw)
        if (
            lam2_raw is not None
            and lam1 < float(lam2_raw) <= 1.05 * lam1
            and 0.0 < ratio_raw <= 1.0
        )
        else None
    )

    lo, hi = hist["Limits"][1]
    cols = [np.ma.asarray(hist.getdata(k)) for k in ("x", "yobs", "yweight")]
    grid, obs_y, weight = cols
    use = ((grid >= lo) & (grid <= hi) & (weight > 0)).filled(False)
    use &= ~np.any(np.ma.getmaskarray(np.ma.column_stack(cols)), axis=1)
    x = np.asarray(grid[use], dtype=float)
    y = np.asarray(obs_y[use], dtype=float)
    w = np.asarray(weight[use], dtype=float)
    if (
        len(x) < 16
        or len(x) > 4_000_000
        or np.ptp(x) < 30.0
        or float(np.max(x)) > 165.0
        or np.ptp(y) <= 0.0
    ):
        return cif_path, {
            "applied": False,
            "dilation": 0.0,
            "scale_factor": 1.0,
            "reason": "insufficient_scan_range_for_prescale",
        }
    order = np.argsort(x)
    x, y, w = x[order], y[order], w[order]
    step = float(np.median(np.diff(x)))
    low_fwhm = max(0.02, 2.0 * step)
    if low_fwhm >= 0.44:
        return cif_path, {
            "applied": False,
            "dilation": 0.0,
            "scale_factor": 1.0,
            "reason": "step_too_coarse_for_bragg_brentano",
        }
    fwhm_bb = float(min(0.44, max(0.115, low_fwhm * 1.15)))
    pat = PowderPattern(x, y, 1.0 / np.sqrt(w), data_category=data_category)

    try:
        fit = fit_bragg_brentano(
            {cif_path.stem: data},
            pat,
            wavelength=lam1,
            secondary_wavelength=lam2,
            secondary_ratio=ratio_raw if lam2 is not None else 0.5,
            fwhm_deg=fwhm_bb,
            max_dilation=max_dilation,
            init_mode="safe_heuristic",
        )
    except (ValueError, RuntimeError) as exc:
        return cif_path, {
            "applied": False,
            "dilation": 0.0,
            "scale_factor": 1.0,
            "reason": f"prescale_failed: {type(exc).__name__}: {exc}",
        }
    dil = float((fit.profile_parameters or {}).get(f"dilation/{cif_path.stem}", 0.0))
    bad_warnings = {"unsupported_candidate", "boundary_solution"} & set(fit.warnings)
    if bad_warnings or not fit.phases or not fit.phases[0].supported:
        return cif_path, {
            "applied": False,
            "dilation": dil,
            "scale_factor": 1.0,
            "bb_rwp_percent": float(fit.rwp_percent),
            "reason": f"prescale_untrusted: warnings={sorted(fit.warnings)}",
        }
    if abs(dil) <= 0.002:
        return cif_path, {
            "applied": False,
            "dilation": dil,
            "scale_factor": 1.0,
            "bb_rwp_percent": float(fit.rwp_percent),
        }

    scale = 1.0 + dil
    doc = gemmi.cif.read_string(cif_path.read_text(encoding="utf-8-sig"))
    block = doc.sole_block()
    for tag in ("_cell_length_a", "_cell_length_b", "_cell_length_c"):
        val = block.find_value(tag)
        if val is not None:
            num = gemmi.cif.as_number(val)
            if math.isfinite(num) and num > 0:
                block.set_pair(tag, f"{num * scale:.6f}")
    vtag = block.find_value("_cell_volume")
    if vtag is not None:
        vnum = gemmi.cif.as_number(vtag)
        if math.isfinite(vnum) and vnum > 0:
            block.set_pair("_cell_volume", f"{vnum * (scale**3):.6f}")
    scaled_path = out / "inputs" / "cif" / f"{cif_path.stem}_prescaled.cif"
    scaled_path.write_text(doc.as_string(), encoding="utf-8")
    return scaled_path, {
        "applied": True,
        "dilation": dil,
        "scale_factor": scale,
        "bb_rwp_percent": float(fit.rwp_percent),
        "file": str(scaled_path.relative_to(out)),
    }


def _snapshot(phase):
    from GSASII import GSASIIspc as spc

    sg = phase["General"]["SGData"]
    sites = []
    expanded: list[tuple[str, str, np.ndarray, float]] = []
    occupancy = Counter()
    for atom in phase.atoms():
        xyz = np.asarray(atom.coordinates, float)
        symmetry, multiplicity, *_ = spc.SytSym(xyz, sg)
        if atom.data[atom.cia] != "I":
            raise ValueError(
                "Only isotropic atomic displacement parameters are supported"
            )
        if (symmetry, multiplicity) != tuple(atom.data[atom.cs : atom.cs + 2]):
            raise ValueError(f"Site symmetry or multiplicity changed at {atom.label}")
        for equivalent, *_ in spc.GenAtom(xyz, sg):
            eq_arr = np.asarray(equivalent, dtype=float) % 1.0
            occupancy[tuple(np.round(eq_arr, 7) % 1)] += atom.occupancy
            expanded.append(
                (str(atom.element), str(atom.label), eq_arr, float(atom.occupancy))
            )
        sites.append(
            {
                "label": atom.label,
                "element": atom.element,
                "xyz": xyz.tolist(),
                "symmetry": symmetry,
                "multiplicity": int(multiplicity),
                "occupancy": float(atom.occupancy),
                "u_iso": float(atom.data[atom.cia + 1]),
            }
        )

    cell = {k: float(v) for k, v in phase.get_cell().items()}
    min_non_h, pair_non_h, min_h, pair_h = _min_distances_from_expanded(expanded, cell)
    snap = {
        "space_group": sg["SpGrp"],
        "max_site_occupancy": float(max(occupancy.values(), default=0)),
        "cell": cell,
        "sites": sites,
        "min_non_h_distance_angstrom": min_non_h,
        "min_non_h_pair": list(pair_non_h) if pair_non_h is not None else None,
        "min_h_distance_angstrom": min_h,
        "min_h_pair": list(pair_h) if pair_h is not None else None,
    }
    snap["geometry_fingerprint"] = _model_geometry_fingerprint(snap)
    return snap


def _cell_estimate(phase, cov, source):
    """Transform only independent reciprocal metric entries, including their cross terms."""
    from GSASII import GSASIIlattice as lattice
    from GSASII import GSASIIstrIO as io

    prefix = f"{phase.id}::"
    names = list(cov["varyList"])
    idx = [
        i for i, key in enumerate(names) if key in {prefix + f"A{k}" for k in range(6)}
    ]
    params = np.asarray(cov["variables"])[idx]

    def direct(values):
        mapping = dict(zip((names[i] for i in idx), values))
        metric, _ = io.cellFill(prefix, phase["General"]["SGData"], mapping, {})
        return np.asarray(lattice.A2cell(metric))

    values = direct(params)
    if not np.allclose(values, list(phase.get_cell().values())[:6], rtol=1e-7):
        raise ValueError("GSAS-II reciprocal and direct cell disagree")
    delta = np.diag(np.maximum(np.abs(params), 1e-5) * 1e-5)
    jac = np.column_stack(
        [
            (direct(params + d) - direct(params - d)) / (2 * d[i])
            for i, d in enumerate(delta)
        ]
    )
    # A symmetry-fixed angle can pick up floating-point noise under differentiation.
    _, errors = phase.get_cell_and_esd()
    expected = np.array(list(errors.values())[:6])
    if np.any(expected[:3] <= 0):
        raise ValueError("Missing GSAS-II cell uncertainties")
    jac[expected == 0] = 0
    cell_cov = jac @ np.asarray(cov["covMatrix"])[np.ix_(idx, idx)] @ jac.T
    if not np.allclose(np.sqrt(np.diag(cell_cov)), expected, rtol=2e-3, atol=1e-9):
        raise ValueError("Cell uncertainty disagrees with GSAS-II")
    result = {
        "names": ["a", "b", "c", "alpha", "beta", "gamma"],
        "values": values.tolist(),
        "covariance": ((cell_cov + cell_cov.T) / 2).tolist(),
        "source_id": source,
        "data_category": "unverified_prediction",
    }
    CellEstimate(**result)
    return result


def _check_fit(stage, previous_rwp):
    rwp = stage["rwp_percent"]
    if not np.isfinite(rwp) or rwp < 0 or not (0 < stage["scale"] < np.inf):
        raise ValueError("Invalid residual or nonpositive histogram scale")
    if previous_rwp is not None:
        if not stage["converged"] or stage["singular"]:
            raise ValueError(
                "Refinement did not converge or the normal matrix is singular"
            )
        if rwp > previous_rwp + 1e-6:
            raise ValueError("Rwp increased on the same histogram")


def _configure(project, name, shift, occupancy_site):
    hist = project.histograms()[0]
    phase = project.phases()[0]
    if name == "scale_background":
        hist.set_refinements(
            {
                "Background": {"no. coeffs": 6, "refine": True},
                "Sample Parameters": {"Scale": True},
            }
        )
    elif name == "cell":
        phase.set_refinements({"Cell": True})
    elif name == "profile":
        phase.set_HAP_refinements({"Mustrain": {"refine": True}}, [hist])
        if shift:
            hist.set_refinements({"Sample Parameters": {"Shift": True}})
    elif name == "positions":
        phase.set_refinements({"Atoms": {"all": "X"}})
    elif name == "displacements":
        phase.set_refinements({"Atoms": {"all": "XU"}})
    elif name == "occupancy":
        # Keep U fixed when testing a vacancy on one chemically motivated site.
        phase.set_refinements({"Atoms": {"all": "X"}})
        phase.atom(occupancy_site).refinement_flags = "XF"


def _profile(hist):
    lo, hi = hist["Limits"][1]
    cols = [
        np.ma.asarray(hist.getdata(k))
        for k in ("x", "yobs", "ycalc", "background", "yweight")
    ]
    grid, obs, calc, background, weight = cols
    use = ((grid >= lo) & (grid <= hi) & (weight > 0)).filled(False)
    use &= ~np.any(np.ma.getmaskarray(np.ma.column_stack(cols)), axis=1)
    table = np.column_stack((grid, obs, calc, obs - calc, background, weight))[use]
    if not len(table) or not np.isfinite(table).all():
        raise ValueError("Missing or nonfinite points in fitted range")
    return table


def _check_result(cov, path):
    # The scripting wrapper can return normally after a failed fit.
    if not cov.get("freshCOV") or Path(cov["title"]).resolve() != path:
        raise ValueError("Missing current-stage GSAS-II covariance")
    if "frozen" in cov["Rvals"].get("msg", "").lower():
        raise ValueError("GSAS-II froze parameters during refinement")
    if any(
        name.endswith((":Zero", ":Lam", ":Lam1", ":Lam2")) for name in cov["varyList"]
    ):
        raise ValueError("Instrument zero and wavelength must remain fixed")


def _run(inputs, out, report):
    try:
        import GSASII
        from GSASII import GSASIIscriptable as g2
    except ImportError as exc:
        raise ImportError(
            "Install GSAS-II and its compiled libraries in this Python environment"
        ) from exc
    report["gsas_version"] = GSASII.__version__
    options = report["options"]
    site = options["occupancy_site"]
    data = PowderStructure.from_cif(inputs["cif"])
    report["inputs"]["cif"]["data_category"] = data.data_category
    hint = (
        "Topas xye"
        if inputs["pattern"].suffix.lower() in (".xy", ".xye")
        else "GSAS powder"
    )
    report["weights"] = "GSAS powder importer"
    if hint == "Topas xye":
        obs = PowderPattern.read(
            inputs["pattern"],
            data_category=report["inputs"]["pattern"]["data_category"],
        )
        if np.any(obs.intensity <= 0):
            raise ValueError("GSAS-II would mask nonpositive XY/XYE intensities")
        report["inputs"]["pattern"]["data_category"] = obs.data_category
        report["weights"] = (
            "inverse_variance" if obs.sigma is not None else "inverse_counts"
        )
    elif report["inputs"]["pattern"]["data_category"] is None:
        report["inputs"]["pattern"]["data_category"] = "unverified_prediction"
    project = g2.G2Project(newgpx=str(out / "00_initial.gpx"))
    hist = project.add_powder_histogram(
        str(inputs["pattern"]), str(inputs["instrument"]), fmthint=hint
    )
    inst = hist["Instrument Parameters"][0]
    if inst["Type"][1] != "PXC":
        raise ValueError("Expected constant-wavelength powder X-ray data")
    report["radiation"] = {
        k: float(inst[k][1])
        for k in ("Lam", "Lam1", "Lam2", "I(L2)/I(L1)")
        if k in inst
    }
    limits = options["two_theta_range"]
    if limits is not None:
        if not hist["Limits"][0][0] <= limits[0] < limits[1] <= hist["Limits"][0][1]:
            raise ValueError("Limits must be inside the imported histogram")
        hist.set_refinements({"Limits": list(limits)})
    report["limits_deg"] = list(map(float, hist["Limits"][1]))
    phase_cif = inputs["cif"]
    if options.get("prescale_cell"):
        phase_cif, prescale_info = _prescale_cif_if_needed(
            inputs["cif"],
            data,
            hist,
            report["radiation"],
            options["max_prescale_dilation"],
            out,
            report["inputs"]["pattern"]["data_category"],
        )
        report["prescale"] = prescale_info
    phase = project.add_phase(
        str(phase_cif), phasename=inputs["cif"].stem, histograms=[hist]
    )
    initial = _snapshot(phase)
    _check_structure(initial, initial)
    if Counter(_element_symbol(s) for s in data.species) != Counter(
        _element_symbol(a["element"])
        for a in initial["sites"]
        for _ in range(a["multiplicity"])
    ):
        raise ValueError("GSAS-II and Gemmi disagree on the expanded sites")
    if site is not None and site not in {a["label"] for a in initial["sites"]}:
        raise ValueError(f"Unknown occupancy site {site}")
    sequence = [
        "initial",
        "scale_background",
        "cell",
        "profile",
        "positions",
        "displacements",
    ]
    if site is not None:
        sequence.append("occupancy")
    last_rwp = None
    for i, name in enumerate(sequence):
        path = out / f"{i:02d}_{name}.gpx"
        stage = {"name": name, "project": path.name, "accepted": False}
        report["stages"].append(stage)
        if i:
            project.save(str(path))
        _configure(project, name, options["refine_shift"], site)
        project.set_Controls("cycles", options["cycles"] if i else 0)
        project.refine(makeBack=False)
        hist, phase = project.histograms()[0], project.phases()[0]
        model = _snapshot(phase)
        stage.update(
            rwp_percent=float(hist.residuals["wR"]),
            scale=float(hist["Sample Parameters"]["Scale"][0]),
            structure=model,
        )
        if i:
            cov = project["Covariance"]["data"]
            _check_result(cov, path)
            stats = cov["Rvals"]
            stage.update(
                converged=bool(stats["converged"]),
                singular=int(stats["SVD0"]),
                gof=float(stats["GOF"]),
                variables=list(cov["varyList"]),
                strong_correlations=_strong_correlations(cov),
            )
            if stats["Nobs"] <= stats["Nvars"] or not np.isfinite(stage["gof"]):
                raise ValueError("Insufficient observations or invalid goodness of fit")
            if name == "occupancy" and not any(
                "::Afrac:" in k for k in stage["variables"]
            ):
                raise ValueError("Requested occupancy was not refined")
        _check_structure(model, initial)
        _check_fit(stage, last_rwp)
        table = _profile(hist)
        if i and len(table) != stats["Nobs"]:
            raise ValueError("Exported profile length differs from fitted observations")
        stage.update(_diagnostics(table))
        if stage.get("strong_correlations"):
            stage["warnings"].append("strong_parameter_correlation")
        if i >= 2:
            estimate = _cell_estimate(phase, cov, report["inputs"]["pattern"]["sha256"])
            stage["cell_estimate"] = estimate
        np.savetxt(
            out / "fit.tsv",
            table,
            delimiter="\t",
            header="two_theta_deg\tobserved\tcalculated\tobserved_minus_calculated\tbackground\tweight",
        )
        stage["accepted"] = True
        last_rwp = stage["rwp_percent"]
        report.update(last_accepted=path.name, rwp_percent=last_rwp, points=len(table))
        _write_summary(out, report)
    report["cell_estimates"] = {phase.name: estimate}
    report["warnings"] = stage["warnings"]
    report["status"] = "completed"


def refine_rietveld(
    cif,
    pattern,
    instrument: str | Path | InstrumentParams | None = None,
    *,
    out_dir,
    backend: Literal["gsas2", "native", "auto"] = "gsas2",
    data_category=None,
    two_theta_range=None,
    refine_shift=False,
    preferred_orientation=None,
    occupancy_site=None,
    cycles=8,
    prescale_cell=False,
    max_prescale_dilation=0.03,
    background_degree=6,
    rollback_on_reject=False,
    wavelength=None,
    secondary_wavelength=None,
    secondary_ratio=None,
    polarization=None,
    azimuth_deg=None,
    le_bail_prealign=None,
) -> dict:
    """Record a staged X-ray Rietveld refinement in a new directory.

    The default `backend="gsas2"` keeps backward compatibility with the external
    GSAS-II adapter (single-phase CW X-ray, stop at first rejection, one process
    per run). Set `backend="native"` to use MatterCU's clean-room multi-phase
    engine (`refine_rietveld_native`), or `backend="auto"` to select `"gsas2"`
    when GSAS-II is installed and all arguments are GSAS-II-compatible, falling
    back to `"native"` otherwise.

    The returned status is completed, incomplete or failed. Only completed runs
    export cell_estimates. Check residuals and chemistry before using any cell.
    When `prescale_cell=True`, wide-dilation matching (and Le Bail pre-alignment
    for `backend="native"`) brings shifted starting cells into convergence range.
    """
    if backend not in {"gsas2", "native", "auto"}:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected 'gsas2', 'native', or 'auto'"
        )
    is_multi_phase = isinstance(cif, Mapping) or (
        isinstance(cif, Sequence) and not isinstance(cif, (str, bytes))
    )
    native_only_reasons: list[str] = []
    if instrument is None:
        native_only_reasons.append("instrument is required for backend='gsas2'")
    elif isinstance(instrument, InstrumentParams):
        native_only_reasons.append("InstrumentParams object requires backend='native'")
    if is_multi_phase:
        native_only_reasons.append("multi-phase cif input requires backend='native'")
    if isinstance(pattern, PowderPattern):
        native_only_reasons.append("in-memory PowderPattern input requires backend='native'")
    if preferred_orientation is not None:
        native_only_reasons.append("preferred_orientation requires backend='native'")
    if background_degree != 6:
        native_only_reasons.append("background_degree != 6 requires backend='native'")
    if rollback_on_reject:
        native_only_reasons.append("rollback_on_reject=True requires backend='native'")
    if isinstance(occupancy_site, Mapping):
        native_only_reasons.append(
            "per-phase occupancy_site mapping requires backend='native'"
        )
    if (
        wavelength is not None
        or secondary_wavelength is not None
        or secondary_ratio is not None
        or polarization is not None
        or azimuth_deg is not None
        or le_bail_prealign is not None
    ):
        native_only_reasons.append(
            "explicit wavelength/secondary_ratio/polarization/azimuth_deg/le_bail_prealign options require backend='native'"
        )

    if backend == "auto":
        resolved = (
            "gsas2"
            if (
                importlib.util.find_spec("GSASII") is not None
                and not native_only_reasons
            )
            else "native"
        )
    else:
        resolved = backend

    if resolved == "native":
        return refine_rietveld_native(
            cif,
            pattern,
            instrument,
            out_dir=out_dir,
            data_category=data_category,
            two_theta_range=two_theta_range,
            refine_shift=refine_shift,
            preferred_orientation=preferred_orientation,
            occupancy_site=occupancy_site,
            cycles=cycles,
            prescale_cell=prescale_cell,
            max_prescale_dilation=max_prescale_dilation,
            le_bail_prealign=le_bail_prealign,
            background_degree=background_degree,
            wavelength=wavelength,
            secondary_wavelength=secondary_wavelength,
            secondary_ratio=secondary_ratio,
            polarization=polarization,
            azimuth_deg=azimuth_deg,
            rollback_on_reject=rollback_on_reject,
        )

    if native_only_reasons:
        raise ValueError(
            "Incompatible options for backend='gsas2': "
            + "; ".join(native_only_reasons)
        )

    if data_category is not None:
        validate_data_category(data_category)
    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
        raise ValueError("cycles must be a positive integer")
    if not np.isfinite(max_prescale_dilation) or not 0 < max_prescale_dilation <= 0.05:
        raise ValueError("max_prescale_dilation must be in (0, 0.05]")
    if two_theta_range is not None:
        two_theta_range = list(map(float, two_theta_range))
        if (
            len(two_theta_range) != 2
            or not 0 < two_theta_range[0] < two_theta_range[1] < 180
        ):
            raise ValueError("Specify increasing limits in (0,180) degrees")
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    options = {
        "two_theta_range": two_theta_range,
        "refine_shift": refine_shift,
        "occupancy_site": occupancy_site,
        "cycles": cycles,
        "prescale_cell": bool(prescale_cell),
        "max_prescale_dilation": float(max_prescale_dilation),
    }
    report = {
        "status": "running",
        "data_category": "unverified_prediction",
        "options": options,
        "inputs": {},
        "stages": [],
        "cell_estimates": {},
    }
    inputs = {}
    with (
        (out / "engine.log").open("w", encoding="utf-8") as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        try:
            for role, filename in (
                ("cif", cif),
                ("instrument", instrument),
                ("pattern", pattern),
            ):
                target = out / "inputs" / role / Path(filename).name
                target.parent.mkdir(parents=True)
                shutil.copyfile(filename, target)
                inputs[role] = target
                report["inputs"][role] = {
                    "file": str(target.relative_to(out)),
                    "sha256": sha256(target.read_bytes()).hexdigest(),
                }
            report["inputs"]["pattern"]["data_category"] = data_category
            _run(inputs, out, report)
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - preserve external engine failures
            traceback.print_exc()
            report.update(
                status="incomplete" if report.get("last_accepted") else "failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            report["cell_estimates"] = {}
            if report["stages"]:
                stage = report["stages"][-1]
                stage["reason"] = report["error"]
            # Preserve the audit even if the engine emitted NaN.
            report = json.loads(json.dumps(report), parse_constant=lambda _: None)
        _write_summary(out, report)
    return report
