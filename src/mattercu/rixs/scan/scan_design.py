"""Offline, costed selection of magnetic RIXS scans for one sample and polarization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from mattercu.contracts.geometry import RIXSGeometry
from mattercu.rixs.spectrometer import geometry_for_inplane_q
from mattercu.structure.crystal import Material


@dataclass(frozen=True)
class ScanGeometry:
    """Coplanar elastic-limit geometry. L is the magnitude, as in scan tables."""

    geometry: RIXSGeometry
    abs_l_rlu: float
    grazing_deg: float


def scan_geometry(h, k, *, a_ang, c_ang, energy_ev, two_theta_deg, grazing_exit=True):
    """Tetragonal (001) surface. Reject below-surface rays even inside the Ewald limit."""
    if (
        not np.isfinite([h, k, a_ang, c_ang, energy_ev, two_theta_deg]).all()
        or min(a_ang, c_ang) <= 0
        or energy_ev <= 1
        or not 0 < two_theta_deg <= 180
    ):
        raise ValueError("Expected finite HK, positive a,c, incident energy >1 eV and 0 < 2theta <= 180.")
    lattice = Material(np.diag([a_ang, a_ang, c_ang]), sites=[])
    geom, l_signed = geometry_for_inplane_q([h, k], lattice, energy_ev, two_theta_deg)
    grazing = geom.theta_deg
    if grazing <= 0:
        raise ValueError("The required ray is tangent to or below the surface.")
    if grazing_exit:
        # Keep the requested HK in the k_in - k_out convention under branch exchange.
        geom = RIXSGeometry(energy_ev, two_theta_deg, two_theta_deg - grazing, (geom.phi_deg + 180) % 360)
    return ScanGeometry(geom, abs(l_signed), grazing)


@dataclass(frozen=True)
class ScanCandidate:
    """One allowed scan. Cost units are chosen by the caller, noise is relative to prior SD."""

    scan_id: str
    h: float
    k: float
    l_rlu: float
    cost: float = 1.0
    noise: float = 0.2
    weight: float = 1.0
    setup: str = ""  # same label for scans not requiring an instrument change


@dataclass(frozen=True)
class PlannedScan:
    scan_id: str
    cost: float  # including setup change from the preceding scan
    cumulative: float
    gain: float
    remaining_variance: float


def _kernel(candidates, length_hk, length_l):
    """Unit-variance Matern 3/2. A periodic chord distance respects L -> L+1."""
    if not len(candidates) or min(length_hk, length_l) <= 0 or not np.isfinite([length_hk, length_l]).all():
        raise ValueError("Provide candidates and finite positive length scales.")
    ids = [c.scan_id for c in candidates]
    if any(not s for s in ids) or len(set(ids)) != len(ids):
        raise ValueError("Every candidate needs a distinct nonempty scan_id.")
    a = np.array([(c.h, c.k, c.l_rlu, c.cost, c.noise, c.weight) for c in candidates], float)
    if not np.isfinite(a).all() or np.any(a[:, 3:5] <= 0) or np.any(a[:, 5] < 0) or not np.any(a[:, 5] > 0):
        raise ValueError("Expect finite HKL, positive cost and noise, nonnegative weights with positive sum.")
    angle = 2 * np.pi * a[:, 2]
    scale = 2 * np.pi * length_l
    x = np.column_stack((a[:, :2] / length_hk, np.sin(angle) / scale, np.cos(angle) / scale))
    r = np.sqrt(3.0) * cdist(x, x)
    return (1 + r) * np.exp(-r)


def _uniform_order(candidates, available, budget):
    """Equal allocation to two high-symmetry lines, with boundary points when possible."""
    costs = {c.cost for c in candidates}
    if len(costs) != 1 or len({c.setup for c in candidates}) != 1:
        raise ValueError("Uniform selection requires equal costs and a single setup.")
    lines = [[], []]
    for i in np.flatnonzero(available):
        c = candidates[i]
        if c.k != 0 and c.k != c.h:
            raise ValueError("Uniform selection supports (H,0) and (H,H) lines only.")
        lines[int(c.k != 0)].append(i)
    n = min(int(available.sum()), int(np.floor(budget / costs.pop() + 1e-12)))
    if n <= 0:
        return []
    counts = [min(len(lines[0]), (n + 1) // 2)]
    counts.append(min(len(lines[1]), n - counts[0]))
    counts[0] = n - counts[1]
    order = []
    for group, count in zip(lines, counts):
        group.sort(key=lambda i: candidates[i].h)
        if count == 1:
            order.append(group[len(group) // 2])
        elif count > 1:
            order.extend(group[j] for j in np.rint(np.linspace(0, len(group) - 1, count)).astype(int))
    return order


def plan_rixs_scans(
    candidates: Sequence[ScanCandidate],
    budget: float,
    *,
    completed: Sequence[str] = (),
    required: Sequence[str] = (),
    strategy: str = "variance",
    change_cost: float = 0.0,
    length_hk: float = 0.12,
    length_l: float = 0.30,
) -> list[PlannedScan]:
    """Greedily reduce weighted posterior variance per unit cost, conditional on completed scans.

    Required IDs consume budget first. Uniform gives an equal allocation to
    the two named lines, followed by even index spacing on each ordered grid.
    Budget is additional. The last completed ID sets the initial instrument setup.
    Weights specify the prediction target, including points already measured.
    The reported variances use a fixed prior mean and are dimensionless design scores.
    """
    if not np.isfinite([budget, change_cost]).all() or min(budget, change_cost) < 0:
        raise ValueError("Budget and change_cost must be finite and nonnegative.")
    K = _kernel(candidates, length_hk, length_l)
    ids = {c.scan_id: i for i, c in enumerate(candidates)}
    if len(set(completed)) != len(completed) or not set(completed) <= ids.keys():
        raise ValueError("Completed scans must be unique known IDs.")
    if (
        len(set(required)) != len(required)
        or not set(required) <= ids.keys()
        or set(completed) & set(required)
    ):
        raise ValueError("Required scans must be unique known IDs that have not been completed.")
    if strategy not in ("uniform", "variance"):
        raise ValueError("Unknown scan selection strategy.")
    weights = np.array([c.weight for c in candidates], float)
    weights /= weights.sum()
    noise2 = np.square([c.noise for c in candidates])
    available = np.ones(len(candidates), bool)
    current = None

    def condition(i):
        nonlocal current
        v = K[i].copy()
        K[:] -= np.outer(v, v) / (K[i, i] + noise2[i])
        available[i] = False
        current = candidates[i].setup

    for name in completed:
        condition(ids[name])
    result = []
    spent = 0.0
    pending = [ids[key] for key in required]
    uniform = None
    while np.any(available):
        costs = np.array(
            [c.cost + (change_cost if current is not None and current != c.setup else 0) for c in candidates]
        )
        feasible = available & (costs + spent <= budget * (1 + 1e-13))
        gains = (weights @ (K * K)) / (K.diagonal() + noise2)
        if pending:
            i = pending.pop(0)
            if not feasible[i]:
                raise ValueError("Insufficient budget for the required scans.")
        elif strategy == "uniform":
            if uniform is None:
                uniform = _uniform_order(candidates, available, budget - spent)
            if not uniform or not feasible[uniform[0]]:
                break
            i = uniform.pop(0)
        else:
            if not np.any(feasible):
                break
            i = int(np.argmax(np.where(feasible, gains / costs, -np.inf)))
            if gains[i] <= np.finfo(float).eps:
                break
        spent += float(costs[i])
        condition(i)
        result.append(
            PlannedScan(
                candidates[i].scan_id,
                float(costs[i]),
                spent,
                float(gains[i]),
                max(0.0, float(weights @ K.diagonal())),
            )
        )
    return result


def predict_scan_values(
    candidates: Sequence[ScanCandidate],
    measured: dict[str, float],
    *,
    length_hk: float = 0.12,
    length_l: float = 0.30,
) -> dict[str, float]:
    """Estimate a scalar observable at all candidates using only supplied measurements.

    Generalized least-squares constant mean with the same covariance as plan_rixs_scans.
    Each call must use one sample, temperature and polarization. No transfer across films.
    """
    K = _kernel(candidates, length_hk, length_l)
    ids = {c.scan_id: i for i, c in enumerate(candidates)}
    if not measured or not set(measured) <= ids.keys() or not np.isfinite(list(measured.values())).all():
        raise ValueError("Provide finite observations for known scan IDs.")
    idx = [ids[name] for name in measured]
    y = np.array(list(measured.values()), float)
    cov = K[np.ix_(idx, idx)] + np.diag([candidates[i].noise ** 2 for i in idx])
    ch = cho_factor(cov)
    v = cho_solve(ch, np.ones(len(y)))
    mean = v @ y / v.sum()
    pred = mean + K[:, idx] @ cho_solve(ch, y - mean)
    return {c.scan_id: float(p) for c, p in zip(candidates, pred)}
