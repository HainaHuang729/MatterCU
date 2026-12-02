# NickelSim Phase 1 Physics & Numerical Algorithm Design

## 1. Units and Physical Constants

All internal calculations use a single coherent unit system (CODATA 2018):
- **Energy**: $\text{meV}$
- **Length**: $\text{\AA}$
- **Time**: $\text{ps}$
- **Temperature**: $\text{K}$
- **Magnetic field**: $\text{T}$
- $k_B = 0.08617333262\ \text{meV/K}$, $\hbar = 0.6582119569\ \text{meV}\cdot\text{ps}$, $\mu_B = 0.057883818060\ \text{meV/T}$.

Lattice vectors $\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3$ are stored as rows of $A \in \mathbb{R}^{3\times 3}$. The reciprocal lattice matrix is $B = 2\pi (A^{-1})^T$, satisfying $A B^T = 2\pi I_3$ so that $\mathbf{r}_{\text{cart}} \cdot \mathbf{Q}_{\text{cart}} = 2\pi\, \mathbf{f} \cdot \mathbf{q}_{\text{rlu}}$.

## 2. Spin Hamiltonian Convention

For spins $\mathbf{S}_i$ of magnitude $S_i$ at sublattice $m(i)$ and unit cell $\mathbf{R}_i$:
$$\mathcal{H} = \frac{1}{2} \sum_{i, j}^{\text{directed}} \mathbf{S}_i^T \mathbf{J}_{ij} \mathbf{S}_j + \sum_i \mathbf{S}_i^T \mathbf{A}_i \mathbf{S}_i - \sum_i \mathbf{h}_i \cdot \mathbf{S}_i$$
- $J > 0$ denotes **antiferromagnetic** coupling; $J < 0$ denotes **ferromagnetic** coupling.
- Each undirected bond $(a, b, \Delta\mathbf{R}, \mathbf{J})$ expands into $(a \to b, +\Delta\mathbf{R}, \mathbf{J})$ and $(b \to a, -\Delta\mathbf{R}, \mathbf{J}^T)$.
- A Dzyaloshinskii–Moriya interaction $\mathbf{D}_{ij} \cdot (\mathbf{S}_i \times \mathbf{S}_j)$ adds the antisymmetric matrix
  $$M_{\text{DM}}(\mathbf{D}) = \begin{pmatrix} 0 & D_z & -D_y \\ -D_z & 0 & D_x \\ D_y & -D_x & 0 \end{pmatrix}$$
  to $\mathbf{J}_{ij}$.
- Zeeman energy uses $\mathbf{h}_i = g_i \mu_B \mathbf{B}_{\text{ext}}$ in $\text{meV}$.
- Effective field on site $i$:
  $$\mathbf{B}_i^{\text{eff}} = -\frac{\partial \mathcal{H}}{\partial \mathbf{S}_i} = -\sum_{j \in \mathcal{N}_{\text{dir}}(i)} \mathbf{J}_{ij} \mathbf{S}_j - 2\mathbf{A}_i \mathbf{S}_i + \mathbf{h}_i$$

## 3. General $N$-Sublattice Colpa Linear Spin-Wave Theory (LSWT)

At each magnetic sublattice $m \in \{0, \dots, N_{\text{sub}}-1\}$ with classical spin vector $\mathbf{S}_m = S_m \hat{\mathbf{e}}_m^3$, we construct an orthonormal right-handed local frame $(\hat{\mathbf{e}}_m^1, \hat{\mathbf{e}}_m^2, \hat{\mathbf{e}}_m^3)$ and define $\mathbf{u}_m = \hat{\mathbf{e}}_m^1 + i\hat{\mathbf{e}}_m^2$, $\mathbf{v}_m = \hat{\mathbf{e}}_m^3$. Expanding Holstein–Primakoff bosons to quadratic order gives the $2N_{\text{sub}} \times 2N_{\text{sub}}$ Bogoliubov–de Gennes Hamiltonian:
$$H_{\text{BdG}}(\mathbf{q}) = \begin{pmatrix} \mathcal{A}(\mathbf{q}) & \mathcal{B}(\mathbf{q}) \\ \mathcal{B}^*(-\mathbf{q}) & \mathcal{A}^*(-\mathbf{q}) \end{pmatrix}$$
where, with $\tilde{\mathbf{J}}_{mn}(\mathbf{q}) = \mathbf{J}_{mn}(\mathbf{q}) + 2\delta_{mn}\mathbf{A}_m$:
$$\mathcal{A}_{mn}(\mathbf{q}) = \frac{\sqrt{S_m S_n}}{2} \mathbf{u}_m^T \tilde{\mathbf{J}}_{mn}(\mathbf{q}) \mathbf{u}_n^* - \delta_{mn}\left(\sum_l S_l \mathbf{v}_m^T \tilde{\mathbf{J}}_{ml}(\mathbf{0}) \mathbf{v}_l - \mathbf{h}_m \cdot \mathbf{v}_m\right)$$
$$\mathcal{B}_{mn}(\mathbf{q}) = \frac{\sqrt{S_m S_n}}{2} \mathbf{u}_m^T \tilde{\mathbf{J}}_{mn}(\mathbf{q}) \mathbf{u}_n$$
Using Colpa's para-unitary Cholesky method ($H_{\text{BdG}} + \epsilon I = L L^\dagger$, $K g K^\dagger = U \Lambda U^\dagger$, $g = \text{diag}(+I_N, -I_N)$), we obtain mode energies $\hbar\omega_\nu(\mathbf{q}) > 0$ and dynamical structure factor weights:
$$V_{\alpha, \nu}(\mathbf{q}) = \frac{1}{\sqrt{N_{\text{sub}}}} \sum_{m=0}^{N_{\text{sub}}-1} \sqrt{\frac{S_m}{2}} e^{-i 2\pi \mathbf{q}\cdot\mathbf{f}_m} \left( u_m^\alpha T_{m+N,\nu} + (u_m^\alpha)^* T_{m,\nu} \right)$$
$$S^{\alpha\beta}(\mathbf{q}, \omega) = \sum_{\nu=0}^{N_{\text{sub}}-1} V_{\alpha,\nu}(\mathbf{q}) V_{\beta,\nu}^*(\mathbf{q})\, \delta(\hbar\omega - \hbar\omega_\nu(\mathbf{q}))$$
(with optional Bose-Einstein factor $n_B(\omega)+1$ at $T > 0$).

## 4. Classical & Stochastic Spin Dynamics (LLG / SLLG)

The Landau–Lifshitz–Gilbert equation in meV/ps units is:
$$\frac{d\mathbf{S}_i}{dt} = -\frac{1}{\hbar(1 + \alpha^2)} \left[ \mathbf{S}_i \times \mathbf{B}_i^{\text{eff}} + \frac{\alpha}{S_i} \mathbf{S}_i \times \left(\mathbf{S}_i \times \mathbf{B}_i^{\text{eff}}\right) \right]$$
- **Deterministic ($\alpha \ge 0, T = 0$)**: Integrated via the **Implicit Midpoint Rule** ($\mathbf{S}^{n+1} - \mathbf{S}^n = \Delta t\, \mathbf{f}(\frac{\mathbf{S}^{n+1}+\mathbf{S}^n}{2})$ solved by fixed-point iteration to $10^{-12}$). This preserves $|\mathbf{S}_i(t)| = S_i$ to machine precision and conserves total energy $\mathcal{H}$ at $\alpha = 0$ to $O(10^{-13})$ with $O(\Delta t^2)$ time-reversibility.
- **Stochastic ($T > 0, \alpha > 0$)**: Integrated via the **Stratonovich–Heun** predictor-corrector scheme with uncorrelated Gaussian thermal fields $\boldsymbol{\xi}_i \sim \mathcal{N}(0, I_3)$ scaled by $\sigma_i = \sqrt{2 \alpha \hbar k_B T / (S_i \Delta t)}$, ensuring convergence to the Boltzmann distribution $\propto e^{-\mathcal{H}/(k_B T)}$.

## 5. Monte Carlo & Statistical Error Quantification

- **Graph-Colored Vectorized Sweeps**: Periodic supercell bonds are colored greedily so no two spins of the same color share a bond, enabling exact detailed-balance vectorized Metropolis updates across each color class.
- **Heisenberg Acceleration**: Adaptive Gaussian-cone proposals (targeting 40–55% acceptance during thermalization) combined with microcanonical over-relaxation sweeps.
- **Autocorrelation & Errors**: Integrated autocorrelation time $\tau_{\text{int}}$ is computed via the Madras–Sokal self-consistent window ($W \ge 5\tau_{\text{int}}$); statistical errors on $U_4$, $C_v$, $\chi$, and $\langle E \rangle$ use jackknife resampling over independent blocks.

## 6. Parseval-Normalized FFT $S(\mathbf{q}, \omega)$ & Scattering

Using temporal window $w_n$ normalized so $\sum_{n=0}^{N_t-1} w_n^2 = N_t$:
$$S^{\alpha\beta}(\mathbf{q}, \omega_k) = \frac{\Delta t_{\text{samp}}}{2\pi \hbar N_t N_{\text{cell}} N_{\text{sub}}} \left(\sum_{\mathbf{R}, m, n} w_n e^{-i 2\pi \mathbf{q}\cdot(\mathbf{R}+\mathbf{f}_m)} e^{+i\omega_k t_n} S^\alpha_{\mathbf{R},m}(t_n)\right) (\cdots)_\beta^*$$
which satisfies the discrete Parseval sum rule $\sum_k S^{\alpha\beta}(\mathbf{q}, E_k)\Delta E = S^{\alpha\beta}_{\text{static}}(\mathbf{q})$.
Inelastic neutron scattering applies $|f_{\text{ion}}(Q)|^2 \sum_{\alpha\beta} (\delta_{\alpha\beta} - \hat{Q}_\alpha \hat{Q}_\beta) S^{\alpha\beta}(\mathbf{q}, \omega)$.

## 7. Known Assumptions, Model Validity Boundaries & Limitations

1. **No Superconducting $T_c$ Prediction**: Classical spin models, LSWT, and classical Monte Carlo describe magnetic order and spin excitations only. They cannot predict electronic pairing, gap symmetry, or superconducting $T_c$.
2. **Quantum Renormalization ($S=1/2$)**: Classical LSWT omits $1/S$ magnon-magnon interactions and quantum zero-point renormalization (e.g., $Z_c \approx 1.18$ in 2D $S=1/2$ Heisenberg AFM); reported effective $J$ values fitted to LSWT absorb these quantum factors.
3. **RIXS Approximation Scope**: Phase 1 `rixs_sqw_approximation` computes polarization-weighted dynamical structure factors (fast-collision limit). Full core-hole Kramers–Heisenberg RIXS cross-sections require multiplet exact diagonalization (EDRIXS integration planned in Phase 3).
4. **Ambient-Pressure $\text{La}_3\text{Ni}_2\text{O}_7$**: The Phase 1 bilayer preset models the strong-$J_\perp$ bilayer Heisenberg excitation regime; realistic ambient-pressure SDW/charge-stripe ordering and high-pressure electronic transitions require multi-orbital/DFT inputs (Phase 3).
5. **CPU-Only Backend in Phase 1**: `backend="jax"` and `backend="cuda"` raise `NotImplementedError` until Phase 2.
