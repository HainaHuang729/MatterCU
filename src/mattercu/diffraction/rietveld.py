"""Optional GSAS-II adapter for one constant-wavelength X-ray histogram and one CIF."""

from __future__ import annotations

import json
import math
import re
import shutil
import traceback
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path

import numpy as np

from mattercu.constants import validate_data_category

from .bragg_brentano import fit_bragg_brentano
from .profile import PowderPattern
from .structure import PowderStructure
from .uncertainty import CellEstimate

_MIN_NON_H_DISTANCE_ANGSTROM = 1.10
_MIN_H_DISTANCE_ANGSTROM = 0.75


def _element_symbol(element: str) -> str:
    """Normalize element strings like 'Fe3+', 'Fe+3', 'O2-' to bare chemical symbols."""
    return re.sub(r"[^A-Za-z]", "", str(element)).strip().capitalize()


def _is_hydrogen(element: str) -> bool:
    return _element_symbol(element).upper() in {"H", "D"}


def _cell_orth_matrix(cell_dict: dict[str, float]) -> np.ndarray:
    """Return 3x3 matrix M so Cartesian row vector = frac @ M; validate metric."""

    def _pick(long_key: str, short_key: str) -> float:
        return float(cell_dict[long_key] if long_key in cell_dict else cell_dict[short_key])

    a = _pick("length_a", "a")
    b = _pick("length_b", "b")
    c = _pick("length_c", "c")
    alpha_deg = _pick("angle_alpha", "alpha")
    beta_deg = _pick("angle_beta", "beta")
    gamma_deg = _pick("angle_gamma", "gamma")
    vals = (a, b, c, alpha_deg, beta_deg, gamma_deg)
    if not all(math.isfinite(v) for v in vals) or min(a, b, c) <= 0.0:
        raise ValueError("Invalid nonpositive or nonfinite cell lengths")
    if not all(0.0 < ang < 180.0 for ang in (alpha_deg, beta_deg, gamma_deg)):
        raise ValueError("Cell angles must lie strictly in (0, 180) degrees")
    al, be, ga = map(math.radians, (alpha_deg, beta_deg, gamma_deg))
    ca, cb, cg = math.cos(al), math.cos(be), math.cos(ga)
    sg = math.sin(ga)
    if sg <= 1e-9:
        raise ValueError("Degenerate unit cell metric (sin(gamma) ~ 0)")
    cy = (ca - cb * cg) / sg
    cz_sq = 1.0 - cb * cb - cy * cy
    if cz_sq <= 1e-9:
        raise ValueError("Degenerate unit cell metric (non-positive-definite Gram matrix)")
    orth = np.array(
        [
            [a, 0.0, 0.0],
            [b * cg, b * sg, 0.0],
            [c * cb, c * cy, c * math.sqrt(cz_sq)],
        ],
        dtype=float,
    )
    gram = orth @ orth.T
    if float(np.min(np.linalg.eigvalsh(gram))) <= 1e-9:
        raise ValueError("Degenerate unit cell metric (non-positive-definite Gram matrix)")
    return orth


def _lll_reduce_3d(basis: np.ndarray, delta: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """LLL-reduce a 3x3 row basis; returns (reduced_basis, unimodular_U) with B_red = U @ basis."""
    b = basis.astype(float).copy()
    u = np.eye(3, dtype=int)

    def _gs(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b_star = np.zeros_like(mat)
        mu = np.eye(3, dtype=float)
        for i in range(3):
            v = mat[i].copy()
            for j in range(i):
                denom = float(np.dot(b_star[j], b_star[j]))
                mu[i, j] = float(np.dot(mat[i], b_star[j])) / denom if denom > 0 else 0.0
                v -= mu[i, j] * b_star[j]
            b_star[i] = v
        return b_star, mu

    b_star, mu = _gs(b)
    k = 1
    for _ in range(200):
        if k >= 3:
            break
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                q = int(round(mu[k, j]))
                b[k] -= q * b[j]
                u[k] -= q * u[j]
                b_star, mu = _gs(b)
        lhs = float(np.dot(b_star[k], b_star[k]))
        rhs = (delta - mu[k, k - 1] ** 2) * float(np.dot(b_star[k - 1], b_star[k - 1]))
        if lhs < rhs - 1e-12:
            b[[k, k - 1]] = b[[k - 1, k]]
            u[[k, k - 1]] = u[[k - 1, k]]
            b_star, mu = _gs(b)
            k = max(k - 1, 1)
        else:
            k += 1
    return b, u


def _exact_shift_grid(b_red: np.ndarray, radius: float) -> np.ndarray:
    """Guaranteed integer lattice shift grid containing every vector of length <= radius."""
    inv_b = np.linalg.inv(b_red)
    col_norms = np.linalg.norm(inv_b, axis=0)
    bounds = [max(1, min(12, int(math.ceil(radius * float(cn) + 0.5)))) for cn in col_norms]
    ranges = [np.arange(-b, b + 1, dtype=float) for b in bounds]
    mesh = np.meshgrid(*ranges, indexing="ij")
    return np.column_stack([m.ravel() for m in mesh])


def _min_distances_from_expanded(
    expanded: list[tuple[str, str, np.ndarray, float]], cell_dict: dict[str, float]
) -> tuple[float | None, tuple[str, str] | None, float | None, tuple[str, str] | None]:
    """Compute exact periodic minimum non-H and H-involving interatomic distances (Å)."""
    if not expanded:
        return None, None, None, None
    orth = _cell_orth_matrix(cell_dict)
    b_red, u_mat = _lll_reduce_3d(orth)
    u_inv = np.rint(np.linalg.inv(u_mat)).astype(int)

    fracs = np.asarray([e[2] for e in expanded], dtype=float)
    fracs_red = fracs @ u_inv
    is_h = [_is_hydrogen(e[0]) for e in expanded]
    labels = [e[1] for e in expanded]
    occs = [float(e[3]) for e in expanded]
    n = len(expanded)

    basis_norms = np.linalg.norm(b_red, axis=1)
    # Upper bound on nearest periodic vector for any point in [-0.5, 0.5]^3 + self-image
    r_self = float(np.min(basis_norms)) + 1e-6
    r_pair = 0.5 * float(np.sum(basis_norms)) + 1e-6
    shifts_self = _exact_shift_grid(b_red, r_self)
    shifts_self = shifts_self[np.any(shifts_self != 0.0, axis=1)]
    self_d = float(np.min(np.linalg.norm(shifts_self @ b_red, axis=1)))
    shifts_pair = _exact_shift_grid(b_red, r_pair)

    min_non_h: float | None = None
    pair_non_h: tuple[str, str] | None = None
    min_h: float | None = None
    pair_h: tuple[str, str] | None = None

    for i in range(n):
        if is_h[i]:
            if min_h is None or self_d < min_h:
                min_h, pair_h = self_d, (labels[i], labels[i])
        else:
            if min_non_h is None or self_d < min_non_h:
                min_non_h, pair_non_h = self_d, (labels[i], labels[i])

        if i + 1 >= n:
            continue
        df = fracs_red[i] - fracs_red[i + 1 :]
        df -= np.rint(df)
        cart = (df[:, None, :] + shifts_pair[None, :, :]) @ b_red
        dists = np.min(np.linalg.norm(cart, axis=2), axis=1)
        for offset, d_val in enumerate(dists):
            d = float(d_val)
            j = i + 1 + offset
            # Only skip coincident sites when combined occupancy is physically valid (<= 1),
            # e.g. substitutional disorder on the exact same Wyckoff coordinate.
            if d < 1e-4 and (occs[i] + occs[j]) <= 1.0 + 1e-6:
                continue
            if is_h[i] or is_h[j]:
                if min_h is None or d < min_h:
                    min_h, pair_h = d, (labels[i], labels[j])
            else:
                if min_non_h is None or d < min_non_h:
                    min_non_h, pair_non_h = d, (labels[i], labels[j])
    return min_non_h, pair_non_h, min_h, pair_h


def _model_geometry_fingerprint(model: dict) -> str:
    """Stable hash of cell, space group, and site coordinates/occupancies/elements."""
    payload = {
        "sg": model.get("space_group"),
        "cell": {k: round(float(v), 9) for k, v in model.get("cell", {}).items()},
        "sites": [
            (
                str(s["label"]),
                str(s["element"]),
                [round(float(x), 9) for x in s["xyz"]],
                round(float(s["occupancy"]), 9),
            )
            for s in model.get("sites", [])
        ],
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _expand_model_sites_gemmi(
    model: dict,
) -> list[tuple[str, str, np.ndarray, float]] | None:
    """Expand asymmetric-unit sites using Gemmi symmetry ops, validating per-site multiplicity."""
    try:
        import gemmi
    except ImportError:
        return None
    sg_name = str(model.get("space_group", "")).strip()
    candidates_sg = []
    sg0 = gemmi.find_spacegroup_by_name(sg_name)
    if sg0 is not None:
        candidates_sg.append(sg0)
    norm_name = re.sub(r"([2346])_([1-5])", r"\1\2", sg_name)
    if norm_name != sg_name:
        sg1 = gemmi.find_spacegroup_by_name(norm_name)
        if sg1 is not None and sg1 not in candidates_sg:
            candidates_sg.append(sg1)
    # Also try origin choice 2 if the space group has multiple origin settings.
    for base_sg in list(candidates_sg):
        alt = gemmi.find_spacegroup_by_name(f"{base_sg.hm}:2")
        if alt is not None and alt not in candidates_sg:
            candidates_sg.append(alt)

    for sg in candidates_sg:
        ops = sg.operations()
        expanded: list[tuple[str, str, np.ndarray, float]] = []
        mult_ok = True
        for site in model.get("sites", []):
            xyz = np.asarray(site["xyz"], dtype=float)
            seen: list[np.ndarray] = []
            for op in ops:
                pos = np.asarray(op.apply_to_xyz(xyz.tolist()), dtype=float) % 1.0
                if any(
                    np.all(np.abs((pos - prev) - np.rint(pos - prev)) < 1e-4)
                    for prev in seen
                ):
                    continue
                seen.append(pos)
                expanded.append(
                    (str(site["element"]), str(site["label"]), pos, float(site["occupancy"]))
                )
            expected_m = site.get("multiplicity")
            if expected_m is not None and len(seen) != int(expected_m):
                mult_ok = False
                break
        if mult_ok:
            return expanded
    return None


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


def _check_structure(
    model,
    initial,
    *,
    min_non_h_distance: float = _MIN_NON_H_DISTANCE_ANGSTROM,
    min_h_distance: float = _MIN_H_DISTANCE_ANGSTROM,
):
    cell = np.array(list(model["cell"].values()))
    if (
        not np.isfinite(cell).all()
        or np.any(cell <= 0)
        or np.any(cell[3:6] >= 180)
        or abs(cell[-1] / initial["cell"]["volume"] - 1) > 0.10
    ):
        raise ValueError("Invalid cell or volume change exceeds 10%")
    # Strictly validate positive-definite metric tensor (rejects degenerate/zero-volume cells).
    _cell_orth_matrix(model["cell"])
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

    # Prefer GSAS-II's own GenAtom distance calculation when snapshot geometry is intact
    # (preserves non-default origin choices such as Fd-3m:2); recompute via Gemmi otherwise.
    use_snapshot_dist = (
        model.get("geometry_fingerprint") == _model_geometry_fingerprint(model)
        and (
            model.get("min_non_h_distance_angstrom") is not None
            or model.get("min_h_distance_angstrom") is not None
        )
    )
    if use_snapshot_dist:
        min_non_h = model.get("min_non_h_distance_angstrom")
        pair_non_h = tuple(model["min_non_h_pair"]) if model.get("min_non_h_pair") else ("site", "site")
        min_h = model.get("min_h_distance_angstrom")
        pair_h = tuple(model["min_h_pair"]) if model.get("min_h_pair") else ("site", "site")
    else:
        expanded = _expand_model_sites_gemmi(model)
        if expanded is not None:
            min_non_h, pair_non_h, min_h, pair_h = _min_distances_from_expanded(
                expanded, model["cell"]
            )
        else:
            min_non_h = model.get("min_non_h_distance_angstrom")
            min_h = model.get("min_h_distance_angstrom")
            pair_non_h = pair_h = ("site", "site")

    if min_non_h is not None and min_non_h < min_non_h_distance:
        raise ValueError(
            f"Unphysical short non-H interatomic distance {min_non_h:.3f} Å "
            f"(< {min_non_h_distance:.2f} Å) between "
            f"{pair_non_h[0]} and {pair_non_h[1]}"
        )
    if min_h is not None and min_h < min_h_distance:
        raise ValueError(
            f"Unphysical short H interatomic distance {min_h:.3f} Å "
            f"(< {min_h_distance:.2f} Å) between "
            f"{pair_h[0]} and {pair_h[1]}"
        )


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
    instrument,
    *,
    out_dir,
    data_category=None,
    two_theta_range=None,
    refine_shift=False,
    occupancy_site=None,
    cycles=8,
    prescale_cell=False,
    max_prescale_dilation=0.03,
) -> dict:
    """Record a staged GSAS-II refinement in a new directory. Stop at first rejection.

    The returned status is completed, incomplete or failed. Only completed runs
    export cell_estimates. Check residuals and chemistry before using any cell.
    Use one process per run because GSAS-II uses process-global state.
    When `prescale_cell=True`, runs wide-dilation Bragg-Brentano matching first
    to bring starting CIFs with >0.2% lattice offset into GSAS-II's convergence basin.
    """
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
