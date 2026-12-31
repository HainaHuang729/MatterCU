"""Optional GSAS-II adapter for one constant-wavelength X-ray histogram and one CIF."""

from __future__ import annotations

import json
import shutil
import traceback
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path

import numpy as np

from mattercu.constants import validate_data_category

from .profile import PowderPattern
from .structure import PowderStructure
from .uncertainty import CellEstimate


def _snapshot(phase):
    from GSASII import GSASIIspc as spc

    sg = phase["General"]["SGData"]
    sites = []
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
            occupancy[tuple(np.round(equivalent, 7) % 1)] += atom.occupancy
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

    return {
        "space_group": sg["SpGrp"],
        "max_site_occupancy": float(max(occupancy.values(), default=0)),
        "cell": {k: float(v) for k, v in phase.get_cell().items()},
        "sites": sites,
    }


def _check_structure(model, initial):
    cell = np.array(list(model["cell"].values()))
    if (
        not np.isfinite(cell).all()
        or np.any(cell <= 0)
        or np.any(cell[3:6] >= 180)
        or abs(cell[-1] / initial["cell"]["volume"] - 1) > 0.10
    ):
        raise ValueError("Invalid cell or volume change exceeds 10%")
    if model["max_site_occupancy"] > 1 + 1e-8:
        raise ValueError("Summed site occupancy exceeds one")
    sites = model["sites"]
    if (
        model["space_group"] != initial["space_group"]
        or not sites
        or len(sites) != len(initial["sites"])
        or len({a["label"] for a in sites}) != len(sites)
    ):
        raise ValueError("Check the space group and unique site labels")
    for site, start in zip(sites, initial["sites"]):
        if any(
            site[k] != start[k]
            for k in ("label", "symmetry", "element", "multiplicity")
        ):
            raise ValueError("Site identity, symmetry or multiplicity changed")
        if not 0 <= site["occupancy"] <= 1:
            raise ValueError(f"Invalid occupancy at {site['label']}")
        if not 0 <= site["u_iso"] <= 0.25:
            raise ValueError(f"Uiso outside [0, 0.25] Å² at {site['label']}")
        delta = np.subtract(site["xyz"], start["xyz"])
        if not np.isfinite(delta).all() or np.max(np.abs(delta - np.rint(delta))) > 0.1:
            raise ValueError(f"Check fractional coordinate change at {site['label']}")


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


def _write_summary(out, report):
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _diagnostics(table):
    x, _, _, residual, _, weights = table.T
    z = residual * np.sqrt(weights)
    edges = np.flatnonzero(np.diff(np.r_[False, z > 5, False]))
    peaks = [
        float(x[i + np.argmax(z[i:j])]) for i, j in edges.reshape(-1, 2) if j - i >= 3
    ]
    lag = None
    if len(z) > 2 and np.std(z[:-1]) > 0 and np.std(z[1:]) > 0:
        lag = float(np.corrcoef(z[:-1], z[1:])[0, 1])
    warnings = []
    if peaks:
        warnings.append("unexplained_positive_residual")
    if lag is not None and abs(lag) > 0.3:
        warnings.append("correlated_residuals")
    return {
        "weighted_residual_lag1": lag,
        "residual_peaks_deg": peaks,
        "warnings": warnings,
    }


def _strong_correlations(cov):
    matrix = np.asarray(cov["covMatrix"])
    if not np.isfinite(matrix).all() or (np.diag(matrix) <= 0).any():
        raise ValueError("Invalid variances of refined parameters")
    sd = np.sqrt(np.diag(matrix))
    corr = matrix / np.outer(sd, sd)
    names = cov["varyList"]
    return [
        [names[i], names[j], float(corr[i, j])]
        for i, j in zip(*np.where(np.triu(np.abs(corr), k=1) > 0.95))
    ]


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
    phase = project.add_phase(
        str(inputs["cif"]), phasename=inputs["cif"].stem, histograms=[hist]
    )
    initial = _snapshot(phase)
    _check_structure(initial, initial)
    if Counter(data.species) != Counter(
        a["element"] for a in initial["sites"] for _ in range(a["multiplicity"])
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
    instrument,
    *,
    out_dir,
    data_category=None,
    two_theta_range=None,
    refine_shift=False,
    occupancy_site=None,
    cycles=8,
) -> dict:
    """Record a staged GSAS-II refinement in a new directory. Stop at first rejection.

    The returned status is completed, incomplete or failed. Only completed runs
    export cell_estimates. Check residuals and chemistry before using any cell.
    Use one process per run because GSAS-II uses process-global state.
    """
    if data_category is not None:
        validate_data_category(data_category)
    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
        raise ValueError("cycles must be a positive integer")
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
