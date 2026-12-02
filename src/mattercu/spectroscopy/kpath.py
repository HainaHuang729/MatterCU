"""High-symmetry reciprocal-space path builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class KPath:
    """Interpolated reciprocal-space trajectory in r.l.u."""

    q_rlu: np.ndarray
    distance: np.ndarray
    tick_positions: list[float]
    tick_labels: list[str]
    points_rlu: np.ndarray

    @classmethod
    def from_points(
        cls,
        points: Sequence[tuple[str, Sequence[float]]],
        n_per_segment: int = 50,
        reciprocal_lattice: np.ndarray | None = None,
        supercell_matrix: np.ndarray | None = None,
    ) -> KPath:
        """Interpolate piecewise-linear path through labeled high-symmetry points.

        If `supercell_matrix` P is supplied, input points are interpreted in the parent
        structural r.l.u. and converted to magnetic-cell r.l.u. via `q_mag = q_struct @ P.T`.
        """
        if len(points) < 2:
            raise ValueError("KPath requires at least 2 high-symmetry points.")

        labels = [p[0] for p in points]
        pts = np.array([p[1] for p in points], dtype=np.float64)
        if supercell_matrix is not None:
            P = np.asarray(supercell_matrix, dtype=np.float64)
            pts = pts @ P.T

        metric = np.eye(3, dtype=np.float64)
        if reciprocal_lattice is not None:
            B = np.asarray(reciprocal_lattice, dtype=np.float64)
            metric = B @ B.T

        q_list: list[np.ndarray] = []
        s_list: list[np.ndarray] = []
        tick_pos: list[float] = [0.0]
        cum_s = 0.0

        for seg in range(len(pts) - 1):
            p0, p1 = pts[seg], pts[seg + 1]
            dq = p1 - p0
            seg_len = float(np.sqrt(max(dq @ metric @ dq, 0.0)))
            t = np.linspace(0.0, 1.0, n_per_segment, endpoint=(seg == len(pts) - 2))
            seg_q = p0[None, :] + t[:, None] * dq[None, :]
            seg_s = cum_s + t * seg_len
            q_list.append(seg_q)
            s_list.append(seg_s)
            cum_s += seg_len
            tick_pos.append(cum_s)

        return cls(
            q_rlu=np.vstack(q_list),
            distance=np.concatenate(s_list),
            tick_positions=tick_pos,
            tick_labels=labels,
            points_rlu=pts,
        )


def square_2d_path(
    n_per_segment: int = 50,
    supercell_matrix: np.ndarray | None = None,
    reciprocal_lattice: np.ndarray | None = None,
    qz: float = 0.0,
) -> KPath:
    """Standard 2D square-lattice path: Gamma -> X -> M -> Gamma."""
    pts = [
        ("Γ", [0.0, 0.0, qz]),
        ("X", [0.5, 0.0, qz]),
        ("M", [0.5, 0.5, qz]),
        ("Γ", [0.0, 0.0, qz]),
    ]
    return KPath.from_points(
        pts,
        n_per_segment=n_per_segment,
        reciprocal_lattice=reciprocal_lattice,
        supercell_matrix=supercell_matrix,
    )
