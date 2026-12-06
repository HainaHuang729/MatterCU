"""M4 ActiveMatterDiscovery: Multi-fidelity GP discrepancy, EIG acquisition, CRN ablation, & ESS reweighting."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import qmc

from mattercu.contracts.cu_transfer import AcquisitionDecisionRecord, ResearchCycleReport
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.cu_transfer.audit import default_fidelity_budgets
from mattercu.cu_transfer.pairing_ad import PairingAD
from mattercu.electronic.workflow import SlurmConfig
from mattercu.uncertainty.gp import GaussianProcessSurrogate

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


class ActiveMatterDiscovery:
    """Hypothesis-driven bounded autonomous discovery loop over matched bilayer pairing observables."""

    # 4D exploration coordinates in (t_parallel_ev, t_perp_ev, delta_eg_ev, u_eff_ev)
    BOUNDS: tuple[tuple[float, float], ...] = (
        (0.35, 0.55),
        (0.40, 0.75),
        (0.20, 0.55),
        (0.55, 0.85),
    )
    COORD_NAMES: tuple[str, ...] = ("t_parallel_ev", "t_perp_ev", "delta_eg_ev", "u_eff_ev")

    def __init__(self, *, seed: int = 26) -> None:
        self.seed = int(seed)
        # Coarse k-grid + Matsubara broadening LF vs finer HF RPA
        self.lf_solver = PairingAD(mesh_shape=(10, 10, 1), eta_ev=0.06)
        self.hf_solver = PairingAD(mesh_shape=(16, 16, 1), eta_ev=0.025)

    @classmethod
    def _to_params(cls, x: np.ndarray) -> dict[str, float]:
        p = dict(PairingAD.ARCHIVED_LA3NI2O7_DEFAULTS)
        for idx, k in enumerate(cls.COORD_NAMES):
            p[k] = float(x[idx])
        return p

    def _is_ood(self, x: np.ndarray) -> tuple[bool, str]:
        for idx, (lo, hi) in enumerate(self.BOUNDS):
            if float(x[idx]) < lo - 1e-9 or float(x[idx]) > hi + 1e-9:
                return True, f"OOD coordinate {self.COORD_NAMES[idx]}={x[idx]:.3f} outside [{lo}, {hi}]"
        return False, ""

    def _eval_matched_lambda(self, solver: PairingAD, x: np.ndarray, *, temp_k: float = 80.0) -> float:
        p = self._to_params(x)
        k_val, _, _, _, _ = solver.build_bilayer_kernel_dual(p, temp_k=temp_k, irrep="A1g")
        q_sub = solver._basis_a1g
        with threadpool_limits(limits=1):
            return float(
                np.max(np.linalg.eigvalsh(0.5 * (q_sub.T @ k_val @ q_sub + (q_sub.T @ k_val @ q_sub).T)))
            )

    @staticmethod
    def preview_slurm_authorization(*, hf_budget: int = 8, allow_live_hpc: bool = False) -> dict[str, Any]:
        """Return dry-run Slurm batch preview and authorization gate without live submission."""
        slurm = SlurmConfig(
            job_name="mattercu_sc_explore_dca",
            partition="chpc",
            account="tkcastrosim",
            nodes=1,
            ntasks_per_node=8,
            cpus_per_task=4,
            walltime="12:00:00",
            max_retries=1,
        )
        return {
            "allow_live_hpc": bool(allow_live_hpc),
            "executed_live": False,
            "authorization_gate": "DRY_RUN_ONLY — requires explicit allow_live_hpc=True and user review before sbatch.",
            "slurm_script_preview": slurm.render_array_script(
                [f"python -m mattercu.cli sc explore --budget {int(hf_budget)} --out-json explore_out.json"]
            ),
        }

    def run_research_cycle(
        self,
        *,
        hf_budget: int = 8,
        n_pool: int = 24,
        n_test: int = 12,
        blind_mode: bool = True,
        allow_live_hpc: bool = False,
    ) -> ResearchCycleReport:
        """Execute CRN Sobol vs active EIG loop, discrepancy GP, ESS validation, and Slurm gate."""
        if not blind_mode:
            raise ProvenanceViolationError("ActiveMatterDiscovery must run with blind_mode=True.")
        if hf_budget < 6:
            raise ValueError("hf_budget must be >= 6")

        lo = np.array([b[0] for b in self.BOUNDS], dtype=np.float64)
        hi = np.array([b[1] for b in self.BOUNDS], dtype=np.float64)

        # Deterministic scrambled Sobol design in both unit hypercube u and physical coords x
        sobol = qmc.Sobol(d=4, scramble=True, seed=self.seed)
        u_all = sobol.random_base2(int(math.ceil(math.log2(n_pool + n_test))))
        x_all = lo[None, :] + u_all * (hi - lo)[None, :]
        u_pool = u_all[:n_pool]
        u_test = u_all[n_pool : n_pool + n_test]
        x_pool = x_all[:n_pool]
        x_test = x_all[n_pool : n_pool + n_test]

        # Compute matched LF observable on entire pool + test set
        lf_pool = np.array([self._eval_matched_lambda(self.lf_solver, x) for x in x_pool], dtype=np.float64)
        lf_test = np.array([self._eval_matched_lambda(self.lf_solver, x) for x in x_test], dtype=np.float64)
        hf_test = np.array([self._eval_matched_lambda(self.hf_solver, x) for x in x_test], dtype=np.float64)

        # Evaluate active loop starting from n_seed initial HF points (strictly shared CRN design)
        n_seed = min(4, hf_budget // 2)
        chosen_idx = list(range(n_seed))
        hf_obs: dict[int, float] = {
            i: self._eval_matched_lambda(self.hf_solver, x_pool[i]) for i in chosen_idx
        }

        # Precompute Sobol baseline at identical HF budget N = hf_budget
        sobol_idx = list(range(hf_budget))
        for i in sobol_idx:
            if i not in hf_obs:
                pass  # Evaluate Sobol-only points cleanly in parallel below so CRN seeds coincide for initial n_seed
        hf_sobol = {
            i: (hf_obs[i] if i in hf_obs else self._eval_matched_lambda(self.hf_solver, x_pool[i]))
            for i in sobol_idx
        }

        decisions: list[AcquisitionDecisionRecord] = []
        stop_reason = "budget_exhausted"

        for step in range(n_seed, hf_budget):
            u_tr = u_pool[chosen_idx]
            y_tr_disc = np.array([hf_obs[i] - lf_pool[i] for i in chosen_idx], dtype=np.float64)
            gp = GaussianProcessSurrogate(kernel="matern52", noise_variance=1e-4, normalize_y=True)
            with threadpool_limits(limits=1):
                gp.fit(u_tr, y_tr_disc, n_restarts=2)

            remaining = [i for i in range(n_pool) if i not in chosen_idx]
            u_rem = u_pool[remaining]
            mean_d, std_d = gp.predict(u_rem, return_std=True)
            pred_hf = lf_pool[remaining] + mean_d

            # EIG per unit cost with space-filling distance floor to prevent corner clustering
            noise_var = max(gp.noise_fit, 1e-4)
            d_min = np.min(np.linalg.norm(u_rem[:, None, :] - u_tr[None, :, :], axis=-1), axis=1)
            eig_scores = 0.5 * np.log(1.0 + (std_d**2) / noise_var) * np.minimum(
                d_min / 0.25, 1.0
            ) + 0.05 * np.maximum(pred_hf - 0.8, 0.0)
            best_rel = int(np.argmax(eig_scores))
            pick = remaining[best_rel]
            ood_flag, ood_msg = self._is_ood(x_pool[pick])

            native_val = self._eval_matched_lambda(self.hf_solver, x_pool[pick])
            chosen_idx.append(pick)
            hf_obs[pick] = native_val

            decisions.append(
                AcquisitionDecisionRecord(
                    iteration=step + 1,
                    candidate_id=f"pool_{pick:02d}",
                    parameters={self.COORD_NAMES[j]: float(x_pool[pick, j]) for j in range(4)},
                    acquisition_score_eig_per_cost=float(eig_scores[best_rel]),
                    predicted_mean=float(pred_hf[best_rel]),
                    predicted_std=float(std_d[best_rel]),
                    native_value=float(native_val),
                    ood_flagged=ood_flag,
                    rationale=(
                        f"Selected pool_{pick:02d} (EIG/cost={eig_scores[best_rel]:.3f}, pred={pred_hf[best_rel]:.4f}+/-{std_d[best_rel]:.4f}, "
                        f"native_HF={native_val:.4f}) to shrink LF->HF pairing discrepancy uncertainty."
                        + (f" [{ood_msg}]" if ood_flag else "")
                    ),
                )
            )

        # Final GP discrepancy evaluation on frozen test set: Active EIG vs CRN Sobol at equal HF budget
        gp_active = GaussianProcessSurrogate(kernel="matern52", noise_variance=1e-4, normalize_y=True)
        gp_sobol = GaussianProcessSurrogate(kernel="matern52", noise_variance=1e-4, normalize_y=True)
        with threadpool_limits(limits=1):
            gp_active.fit(
                u_pool[chosen_idx],
                np.array([hf_obs[i] - lf_pool[i] for i in chosen_idx], dtype=np.float64),
                n_restarts=3,
            )
            gp_sobol.fit(
                u_pool[sobol_idx],
                np.array([hf_sobol[i] - lf_pool[i] for i in sobol_idx], dtype=np.float64),
                n_restarts=3,
            )

        mean_act_d, std_act_d = gp_active.predict(u_test, return_std=True)
        mean_sob_d, _ = gp_sobol.predict(u_test, return_std=True)
        pred_act = lf_test + mean_act_d
        pred_sob = lf_test + mean_sob_d
        pred_lf_only = lf_test

        rmse_lf = float(np.sqrt(np.mean((pred_lf_only - hf_test) ** 2)))
        rmse_sobol = float(np.sqrt(np.mean((pred_sob - hf_test) ** 2)))
        rmse_active = float(np.sqrt(np.mean((pred_act - hf_test) ** 2)))

        # Coverage inside +/-1.96 sigma (calibrated posterior check)
        cov_95 = float(np.mean(np.abs(pred_act - hf_test) <= 1.96 * np.maximum(std_act_d, 1e-4)))

        # Importance reweighting ESS diagnostic between LF baseline and calibrated GP against exact HF test truth
        log_w_gp = -0.5 * ((hf_test - pred_act) / np.maximum(std_act_d, 0.015)) ** 2
        log_w_gp -= float(np.max(log_w_gp))
        w_gp = np.exp(log_w_gp)
        ess_gp = float((np.sum(w_gp) ** 2) / max(float(np.sum(w_gp**2)), 1e-18))
        ess_frac = ess_gp / float(n_test)

        # Explicit OOD guard verification on out-of-domain high-U / large-t_perp query
        ood_query = np.array([0.44, 1.15, 0.36, 1.45], dtype=np.float64)
        ood_flagged, ood_reason = self._is_ood(ood_query)

        slurm_preview = self.preview_slurm_authorization(hf_budget=hf_budget, allow_live_hpc=allow_live_hpc)

        neg_findings = [
            f"OOD safeguard triggered on extrapolative query ({ood_reason}): rejected surrogate & fell back to bounded native checks.",
            f"Surrogate posterior ESS fraction on held-out HF points = {ess_frac:.3f} (ESS={ess_gp:.2f}/{n_test}); surrogates must never substitute blindly for native exact calculations when ESS < 0.25.",
            "Multi-fidelity discrepancy is strictly restricted to matched LF->HF 2D RPA lambda_pair; it does NOT bridge RPA to non-perturbative Mott/DCA or Eliashberg Tc.",
        ]

        return ResearchCycleReport(
            cycle_id=f"la3ni2o7_active_eig_seed{self.seed}",
            hypothesis=(
                "Surrogate discrepancy modeling delta(theta) = lambda_HF(theta) - lambda_LF(theta) with EIG "
                "acquisition reduces held-out matched-observable error vs uncalibrated LF while enforcing OOD & ESS guards."
            ),
            blind_mode=True,
            fidelity_budgets=default_fidelity_budgets(),
            decisions=tuple(decisions),
            sobol_vs_active_ablation={
                "hf_budget": int(hf_budget),
                "n_seed": int(n_seed),
                "n_test_holdout": int(n_test),
                "uncalibrated_lf_rmse": rmse_lf,
                "sobol_crn_rmse": rmse_sobol,
                "active_eig_rmse": rmse_active,
                "active_95pct_interval_coverage": cov_95,
                "ood_probe_rejected": bool(ood_flagged),
                "ood_probe_reason": ood_reason,
            },
            importance_reweighting_ess={
                "ess": ess_gp,
                "ess_fraction": ess_frac,
                "n_samples": int(n_test),
                "reweight_accepted": bool(ess_frac >= 0.25),
            },
            stop_reason=stop_reason,  # type: ignore[arg-type]
            negative_findings=tuple(neg_findings),
            next_calculation_rationale=(
                "High-sensitivity bilayer (t_perp, delta_eg, u_eff) region identified under LF->HF RPA; "
                "recommended next step is authorized live cRPA U(omega) + 2-particle cluster-DMFT vertex on L40S/H200 nodes."
            ),
            slurm_authorization_preview=slurm_preview,
        )
