# RFC-001 Upstream Audit: Bridging Local Quantum RIXS Operators and Collective Spin Dynamics

This document audits upstream open-source tools and physics approximations relevant to GitHub Issue #1 before implementing `nickelsim.rixs`.

## 1. Upstream API & License Audit

| Upstream Package | License | Relevant APIs Audited | Role & Boundary in `nickelsim.rixs` |
| :--- | :--- | :--- | :--- |
| **EDRIXS** (`NSLS-II/edrixs`) | GPL-3.0 | `edrixs.get_trans_oper("dp")`, `edrixs.ed_1v1c_py`, `edrixs.rixs_1v1c_py` | Reference conventions for $2p \leftrightarrow 3d$ real-harmonic dipole matrices and Kramers–Heisenberg amplitudes. Because EDRIXS is GPL-3.0 and requires compiled Fortran/MPI setups on some platforms, NickelSim implements a pure-Python/NumPy/SciPy atomic CPU reference solver in `nickelsim.rixs.atomic` (MIT/BSD-clean) plus `AtomicRIXSModel.from_edrixs_params()` to ingest EDRIXS-compatible parameters without linking GPL code. |
| **Sunny.jl** (`SunnySuite/Sunny.jl`) | MIT | `SpinWaveTheory`, `intensities`, `dynamical_correlations`, `FormFactor`, `ssf_custom` | General $SU(N)$ / dipole dynamical correlation tensors. `nickelsim.rixs.response.from_sunny_export()` ingests Sunny JSON/HDF5 exports (mode-resolved or grid-resolved sublattice correlators) and provides a Julia export template. |
| **SpinW** (`SpinW/spinw`) | GPL-3.0 | `spinw.spinwave`, `Sab` ($3\times 3$ sublattice/total spin-spin correlators) | `nickelsim.rixs.response.from_spinw_export()` reads exported JSON/HDF5 correlator dictionaries without requiring MATLAB or GPL linking. |
| **TB2J** (`mailhexu/TB2J`) | BSD-2-Clause | Wannier90/DFT exchange tensor outputs (`J_iso`, `DMI`, `J_ani`) | Future `HamiltonianBuilder` / `ModelDownfolding` input source; Phase 3 will import TB2J exchange tensors directly into `SpinHamiltonian`. |

## 2. Physics Scope & Local Effective RIXS Operator Approximations

Following Ament *et al.* (*Phys. Rev. Lett.* **103**, 117003, 2009), Haverkort (*Phys. Rev. Lett.* **105**, 167404, 2010), and Jia *et al.* (*Phys. Rev. X* **6**, 021020, 2016), at a transition-metal $L$-edge ($2p \to 3d \to 2p$), the local Kramers–Heisenberg scattering operator at site $m$ is:
$$\hat{\mathcal{R}}_m(\omega_{\mathrm{in}}, \boldsymbol{\epsilon}_{\mathrm{in}}, \boldsymbol{\epsilon}_{\mathrm{out}}) = \sum_{n} \frac{\hat{D}_m^\dagger(\boldsymbol{\epsilon}_{\mathrm{out}}^*) |n\rangle\langle n| \hat{D}_m(\boldsymbol{\epsilon}_{\mathrm{in}})}{\omega_{\mathrm{in}} - (E_n - E_0) + i\Gamma_c}$$
Projecting $\hat{\mathcal{R}}_m$ onto the low-energy magnetic ground-state manifold $\mathcal{M}_{\mathrm{gs}}$ (dimension $d_{\mathrm{gs}} = 2S + 1$) yields:
$$\hat{\mathcal{R}}_m^{\mathrm{eff}} = c_{0,m} \hat{I} + \sum_{\alpha \in \{x,y,z\}} c_m^\alpha \hat{S}_m^\alpha + \hat{\mathcal{R}}_m^{\mathrm{higher}}$$

### Explicit Approximations & Missing Channels in P0
1. **Fast-local / single-site core-hole approximation**: Intermediate core-hole propagation is restricted to the local ion/cluster (`2p^5 3d^{n+1}`); nonlocal core-hole screening and itinerant particle-hole continua are omitted.
2. **Single-spin dipole projection**: Only rank-0 (elastic/charge scalar $c_{0,m}$) and rank-1 (single-spin dipole $c_m^\alpha \hat{S}_m^\alpha$) projections are contracted with two-point collective spin correlators $\mathcal{S}_{mn}^{\alpha\beta}(\mathbf{q}, \omega)$.
3. **Missing channels explicitly flagged**:
   - Two-magnon / bimagnon $\mathbf{S}_i \cdot \mathbf{S}_j$ exchange-mediated channels (e.g. from slower core-hole dynamics or indirect RIXS) require four-spin correlators and are **not** included in P0 (`UnsupportedOperatorChannelError` raised if requested).
   - Rank-2 quadrupolar / orbital $dd$ channels ($S=1$ $3d^8$ or mixed-orbital $t_{2g}/e_g$ transitions) are measured via `projection_residual` and `dd_weight_outside_manifold` and reported in `metadata["missing_channels"]` rather than silently discarded.
4. **Coherent sublattice contraction**: Unlike naive multiplication of scalar $I_{\mathrm{pol}} \times S(\mathbf{q}, \omega)$, P0 contracts the full complex site- and spin-resolved tensor:
   $$I_{\mathrm{RIXS}}(\mathbf{q}, \omega) = \mathrm{Re}\sum_{m, n, \alpha, \beta} (c_m^\alpha)^* \, \mathcal{S}_{mn}^{\alpha\beta}(\mathbf{q}, \omega) \, c_n^\beta$$
   preserving all inter-sublattice ($m \ne n$) and spin-channel ($\alpha \ne \beta$) interference phases.
