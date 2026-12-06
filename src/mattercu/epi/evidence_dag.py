"""EPI0 EvidenceDependencyDAG: Acyclic provenance graph, shared-parent covariance & effective N_eff."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np

from mattercu.contracts.epi import SourceLineageRecord

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


class EvidenceDependencyDAG:
    """Directed acyclic evidence graph distinguishing genuinely independent vs shared-ancestor sources."""

    def __init__(self, records: Sequence[SourceLineageRecord]) -> None:
        self._records: dict[str, SourceLineageRecord] = {}
        for rec in records:
            if rec.source_id in self._records:
                raise ValueError(f"Duplicate source_id in EvidenceDependencyDAG: {rec.source_id!r}")
            self._records[rec.source_id] = rec
        self._validate_acyclic_and_parents()
        self._ancestors: dict[str, set[str]] = {sid: self._compute_ancestors(sid) for sid in self._records}

    def _validate_acyclic_and_parents(self) -> None:
        in_degree: dict[str, int] = {sid: 0 for sid in self._records}
        children: dict[str, list[str]] = {sid: [] for sid in self._records}
        for sid, rec in self._records.items():
            for pid in rec.parent_ids:
                if pid not in self._records:
                    raise ValueError(f"Source {sid!r} references unknown parent_id {pid!r}")
                if pid == sid:
                    raise ValueError(f"Self-loop detected in EvidenceDependencyDAG for {sid!r}")
                in_degree[sid] += 1
                children[pid].append(sid)

        q: deque[str] = deque(sid for sid, deg in in_degree.items() if deg == 0)
        visited = 0
        while q:
            cur = q.popleft()
            visited += 1
            for nxt in children[cur]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    q.append(nxt)
        if visited != len(self._records):
            raise ValueError("Cycle detected in EvidenceDependencyDAG")

    def _compute_ancestors(self, source_id: str) -> set[str]:
        seen: set[str] = set()
        stack = list(self._records[source_id].parent_ids)
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(self._records[cur].parent_ids)
        return seen

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(self._records.keys())

    def ancestors(self, source_id: str) -> frozenset[str]:
        return frozenset(self._ancestors[source_id])

    def _artifact_tokens(self, source_id: str) -> set[str]:
        rec = self._records[source_id]
        tokens = set(rec.upstream_inputs)
        if rec.data_reuse_group:
            tokens.add(f"reuse:{rec.data_reuse_group}")
        tokens.add(f"sample:{rec.sample_id}")
        tokens.add(f"impl:{rec.implementation_id}")
        for anc in self._ancestors[source_id]:
            anc_rec = self._records[anc]
            tokens.add(f"node:{anc}")
            tokens.update(anc_rec.upstream_inputs)
            if anc_rec.data_reuse_group:
                tokens.add(f"reuse:{anc_rec.data_reuse_group}")
        return tokens

    def independence_report(self, id_a: str, id_b: str) -> dict[str, Any]:
        """Classify pairwise independence across all 5 EPI0 dimensions."""
        a = self._records[id_a]
        b = self._records[id_b]
        anc_a = self._ancestors[id_a] | {id_a}
        anc_b = self._ancestors[id_b] | {id_b}
        shared_nodes = sorted(anc_a & anc_b)
        shared_inputs = sorted(
            (
                set(a.upstream_inputs)
                | {u for nid in self._ancestors[id_a] for u in self._records[nid].upstream_inputs}
            )
            & (
                set(b.upstream_inputs)
                | {u for nid in self._ancestors[id_b] for u in self._records[nid].upstream_inputs}
            )
        )
        same_reuse = bool(a.data_reuse_group and a.data_reuse_group == b.data_reuse_group)
        indep = {
            "independent_implementation": a.implementation_id != b.implementation_id,
            "independent_numerical_method": a.numerical_method != b.numerical_method,
            "independent_physical_assumptions": a.physical_assumptions_id != b.physical_assumptions_id,
            "independent_sample": (a.sample_id != b.sample_id) and not same_reuse,
            "independent_measurement_modality": (a.modality_id != b.modality_id) and not same_reuse,
        }
        return {
            "pair": (id_a, id_b),
            "shared_ancestor_nodes": shared_nodes,
            "shared_upstream_inputs": shared_inputs,
            "shared_data_reuse_group": a.data_reuse_group if same_reuse else None,
            "dimensions": indep,
            "is_genuinely_independent_evidence": (not shared_nodes)
            and (not shared_inputs)
            and (not same_reuse),
        }

    def overlap_correlation_matrix(
        self, subset_ids: Sequence[str] | None = None
    ) -> tuple[tuple[str, ...], np.ndarray]:
        """Build positive-semidefinite Jaccard/overlap dependency matrix G across sources."""
        ids = tuple(self.source_ids if subset_ids is None else subset_ids)
        n = len(ids)
        if n == 0:
            return (), np.zeros((0, 0), dtype=np.float64)
        tokens = [self._artifact_tokens(sid) for sid in ids]
        g = np.eye(n, dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                ui = tokens[i] | tokens[j]
                inter = tokens[i] & tokens[j]
                # Exact binary feature dot-product kernel ensures guaranteed PSD G
                jaccard = len(inter) / float(max(len(ui), 1))
                # Downweight if same sample/reuse group directly shared
                a, b = self._records[ids[i]], self._records[ids[j]]
                same_reuse = bool(a.data_reuse_group and a.data_reuse_group == b.data_reuse_group)
                if same_reuse or ids[i] in self._ancestors[ids[j]] or ids[j] in self._ancestors[ids[i]]:
                    jaccard = max(jaccard, 0.75)
                g[i, j] = g[j, i] = jaccard
        # Project any negative numerical eigenvalues gently to PSD
        with threadpool_limits(limits=1):
            vals, vecs = np.linalg.eigh(g)
        vals_clipped = np.maximum(vals, 1e-9)
        g_psd = (vecs * vals_clipped[None, :]) @ vecs.T
        d = np.sqrt(np.maximum(np.diag(g_psd), 1e-12))
        g_corr = g_psd / np.outer(d, d)
        np.fill_diagonal(g_corr, 1.0)
        return ids, g_corr

    def effective_sample_size(self, subset_ids: Sequence[str] | None = None) -> dict[str, Any]:
        """Compute N_eff = (tr G)^2 / tr(G^2) and flag double-counted shared sources."""
        ids, g_corr = self.overlap_correlation_matrix(subset_ids)
        n_raw = len(ids)
        if n_raw == 0:
            return {"source_ids": [], "n_raw": 0, "n_effective": 0.0, "redundant_fraction": 0.0}
        tr_g = float(np.trace(g_corr))
        tr_g2 = float(np.sum(g_corr * g_corr))
        n_eff = (tr_g * tr_g) / max(tr_g2, 1e-12)
        double_counted_pairs: list[dict[str, Any]] = []
        for i in range(n_raw):
            for j in range(i + 1, n_raw):
                rep = self.independence_report(ids[i], ids[j])
                if not rep["is_genuinely_independent_evidence"] or g_corr[i, j] > 0.2:
                    double_counted_pairs.append(
                        {
                            "pair": [ids[i], ids[j]],
                            "overlap_corr": float(g_corr[i, j]),
                            "shared_ancestor_nodes": rep["shared_ancestor_nodes"],
                            "shared_upstream_inputs": rep["shared_upstream_inputs"],
                            "shared_data_reuse_group": rep["shared_data_reuse_group"],
                        }
                    )
        return {
            "source_ids": list(ids),
            "n_raw": int(n_raw),
            "n_effective": float(n_eff),
            "redundant_fraction": float(max(0.0, 1.0 - n_eff / max(float(n_raw), 1.0))),
            "double_counted_pairs": double_counted_pairs,
        }
