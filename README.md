# NickelSim

**Open-source computational platform for strongly correlated quantum materials, spin dynamics, thermodynamics, and scattering spectroscopy.**

NickelSim is designed to bridge first-principles / microscopic spin Hamiltonians and experimental observables—specifically inelastic neutron scattering (INS) and resonant inelastic X-ray scattering (RIXS)—with emphasis on layered nickelates ($\text{La}_3\text{Ni}_2\text{O}_7$, $\text{La}_4\text{Ni}_3\text{O}_{10}$, $R\text{NiO}_2$), cuprates ($\text{La}_2\text{CuO}_4$), and altermagnets ($\alpha\text{-Fe}_2\text{O}_3$).

> **Scientific Scope & Provenance Policy**
> Every preset, simulation result, and benchmark in NickelSim is explicitly labeled with one of five provenance categories:
> `analytical_benchmark` · `synthetic` · `published_experiment` · `dft_computed` · `unverified_prediction`.
> Classical and semiclassical spin models implemented in Phase 1 do **not** predict superconducting transition temperatures $T_c$ or capture electronic pairing mechanisms.

## Installation

```bash
git clone https://github.com/HainaHuang729/NickelSim.git && cd NickelSim
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Optional integrations (`ase`, `pymatgen`, `spglib`, `jax`):
```bash
pip install -e ".[structure,gpu]"
```

## Quick Start

```python
import nickelsim as ns

material = ns.Material.from_cif("data/structures/La3Ni2O7.cif")
model = ns.SpinHamiltonian.from_parameters(
    material,
    exchange_parameters={
        "J_parallel": 3.5,   # meV (in-plane Ni-Ni)
        "J_perp": 64.0,      # meV (interlayer apical-O Ni-Ni)
    },
    data_category="published_experiment",
    reference="Chen et al., Nat. Commun. 15, 9597 (2024)",
)

sim = ns.Simulation(model, mode="lswt", backend="auto", temperature=100.0)
result = sim.run()
sqw = result.structure_factor()
result.plot(save_path="la3ni2o7_lswt.png")
```

## CLI Usage

```bash
nickelsim info
nickelsim run examples/configs/la3ni2o7_lswt.yaml
nickelsim validate
```

## Implemented Capabilities (Phase 1, Issue #1 RIXS, & Phase 2 HPC)

- **Module A (`nickelsim.structure`)**: General 3D crystal & lattice engine, CIF/POSCAR/XYZ I/O, supercell transformation matrices (e.g. $\sqrt{2}\times\sqrt{2}$ Néel cells), strain/doping/vacancy tools, periodic neighbor search, optional ASE/pymatgen/spglib adapters.
- **Module B (`nickelsim.electronic`)**: Wannier90 `*_hr.dat` parser/writer & Bloch evaluator, TB2J `exchange.out`/JSON parser with exact spin-convention conversion, Quantum ESPRESSO `pw.x` SCF I/O, `ModelDownfolding` (crystal field + $4t^2/U_{\text{eff}}$ validity diagnostics), and `HamiltonianBuilder`.
- **Module C (`nickelsim.hamiltonian`)**: Vectorized spin Hamiltonian engine supporting isotropic Heisenberg, XXZ, anisotropic exchange tensors, Dzyaloshinskii–Moriya interaction, single-ion anisotropy, and Zeeman fields, plus damped LLG / Barzilai–Borwein ground-state relaxation.
- **Module D (`nickelsim.spin`, `nickelsim.backends`)**: Spin-length-preserving Implicit Midpoint LLG ($\alpha = 0$ energy conservation $<10^{-12}$), Stratonovich–Heun stochastic LLG, HDF5 checkpoint/restart, and optional JAX XLA/GPU LLG (`JAXLLGSimulator`).
- **Module E (`nickelsim.montecarlo`)**: Graph-colored vectorized Metropolis Monte Carlo + microcanonical over-relaxation (`NumPy` and `Numba JIT` `nogil` kernels), **Parallel Tempering** (`ParallelTemperingSimulator`), Madras–Sokal $\tau_{\text{int}}$, jackknife errors, and Binder cumulant crossings.
- **Module F (`nickelsim.spectroscopy`, `nickelsim.rixs`)**: General $N$-sublattice Colpa Bogoliubov LSWT, Parseval-normalized FFT $S(\mathbf{q}, \omega)$, magnetic form factors, INS polarization factors, instrumental resolution convolution, and a forward quantum **RIXS** pipeline (`AtomicRIXSModel`, `ScatteringOperator`, `CollectiveResponse`, `VirtualSpectrometer`, `quantify_rixs_sensitivity`) bridging local $2p \leftrightarrow 3d$ Kramers–Heisenberg amplitudes with sublattice-resolved collective spin dynamics (including Sunny.jl / SpinW import adapters and versioned HDF5 outputs).
- **Module G (`nickelsim.phase`)**: Automated 2D parameter–temperature `PhaseDiagramEngine` with thread/MPI parallelism, bootstrap phase-boundary uncertainties, HDF5 export, and `plot_phase_diagram`.

## License

BSD-3-Clause (see [LICENSE](LICENSE)). External GPL tools (Quantum ESPRESSO, Wannier90, EDRIXS) are interfaced strictly via subprocess and file I/O in Phase 3 without vendoring or linking.
