"""Shared periodic structural, numerical, and diagnostic guards for powder refinement."""

from __future__ import annotations

import json
import math
import re
from hashlib import sha256

import numpy as np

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
