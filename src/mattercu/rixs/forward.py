"""Condition-resolved intrinsic KH and collective spectra on a common eV loss axis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Callable, Sequence

import numpy as np

from mattercu.contracts.prediction_config import (
    PredictionConfig, ProvenanceViolationError, validate_microscopic_source, validate_prediction_config,
)
from mattercu.contracts.rixs_channels import (
    ChannelSource, MissingMicroscopicParameterError, PhononCouplingData, ScanCondition,
    SpectralBlock, loss_profiles,
)
from mattercu.contracts.quantum_solver import QuantumSolverProtocol, outgoing_weight
from mattercu.hamiltonian.spin import SpinHamiltonian
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.fock_problem import FockProblemSolver
from mattercu.quantum.magnetic_rixs import (
    CuL3KHBlocks, SpinIsometry, dipole_operator, endpoint_exchange_operator, project_cu_l3_vertices,
)
from mattercu.quantum.spin_response import spin_lehmann
from mattercu.quantum.vibronic import VibronicVertices, holstein_rixs
from mattercu.spectroscopy.lswt import LSWTSolver
from mattercu.spectroscopy.two_magnon import pair_response
from .spectrometer import apply_instrument_response_2d, self_absorption_factor


@dataclass
class ForwardInputs:
    """Prepared microscopic inputs. A provider returns disjoint analysed blocks at the given scan.

    Block coefficients default to one. metadata['coefficients'] and ['operator_channels']
    can give one complex coefficient and one channel name per operator. O1, O2 and
    holstein designate the dipole, exchange and vibronic channels respectively.
    """
    local_solver: QuantumSolverProtocol | None = None
    cluster: NiOClusterRIXSModel | FockProblemSolver | None = None
    spin_hamiltonian: SpinHamiltonian | None = None
    manifold_dim: int | None = None
    kh_blocks: CuL3KHBlocks | None = None
    spin_isometry: SpinIsometry | None = None
    exchange_changes: dict = field(default_factory=dict)
    spin_shape: tuple = (1, 1, 1)
    pair_mesh: tuple = (32, 32)
    phonon_coupling: PhononCouplingData | None = None
    phonon_bands: object | None = None
    vibronic_vertices: VibronicVertices | None = None
    max_intermediate_quanta: int = 12
    block_provider: Callable[[ScanCondition, np.ndarray], Sequence[SpectralBlock]] | None = None
    input_hashes: dict = field(default_factory=dict)
    loss_centers_ev: np.ndarray | None = None
    legacy_sampled_local: bool = False


@dataclass
class ChannelSpectrum:
    scan_conditions: tuple[ScanCondition, ...]
    loss_edges_ev: np.ndarray
    intrinsic_spectrum: np.ndarray
    instrument_spectrum: np.ndarray
    channels: dict[str, np.ndarray]
    channel_sources: dict
    truncations: list[str]
    missing_channels: list[str]
    channel_breakdown: dict
    out_of_window_weights: dict
    legacy_local_density: np.ndarray | None = None


_CHANNELS = {"O1": "one_magnon", "O2": "two_magnon", "holstein": "vibronic"}
_ELECTRONIC_GAPS = {
    "extended_nonlocal_ct": "Electronic final space is finite",
    "interacting_electron_hole": "No interacting electron-hole vertex",
    "retarded_screening": "No dynamical screening vertex",
}


def analysed_conditions(scan):
    if isinstance(scan.pol_out, str) and scan.pol_out.lower() in ("unpolarized", "unanalysed", "unanalyzed", "all"):
        return tuple(replace(scan, pol_out=p) for p in ("pi", "sigma"))
    return (scan,)


def _block_density(block, weights, edges, fwhm):
    """Integrate poles or piecewise constant bin densities over output bins."""
    widths = np.diff(edges)
    if block.poles_ev is not None:
        # LSWT is a density per meV at the spectroscopy boundary.
        scale = 1000.0 if block.metadata.get("solver") == "colpa_lswt" else 1.0
        density = np.zeros(len(widths))
        for j in range(0, len(weights), 512):
            sl = slice(j, j+512)
            profile = loss_profiles(edges*scale, block.poles_ev[sl]*scale, fwhm*scale, bin_integrals=True)
            density += (profile @ weights[sl]) / (widths*scale)
        return scale * density
    src = block.bin_edges_ev
    if fwhm == 0 and np.array_equal(edges, src):
        return weights / widths
    # Integral of the Lorentzian CDF over a uniformly weighted source bin.
    def primitive(x):
        if fwhm == 0:
            return np.maximum(x, 0)
        eta = fwhm/2
        return x*(0.5+np.arctan(x/eta)/np.pi) - eta/(2*np.pi)*np.log1p((x/eta)**2)

    density = np.zeros(len(widths))
    for j in range(0, len(weights), 512):
        stop = min(j+512, len(weights))
        p = primitive(edges[:, None] - src[j:stop+1])
        deposited = -np.diff(np.diff(p, axis=1), axis=0)
        density += deposited @ (weights[j:stop]/np.diff(src[j:stop+1]))
    return density / widths


def _components(block):
    ids = block.operator_ids
    c = np.asarray(block.metadata.get("coefficients", np.ones(len(ids))), complex)
    names = tuple(block.metadata.get("operator_channels", [_CHANNELS.get(k, k) for k in ids]))
    if len(names) != len(ids) or c.shape != (len(ids),):
        raise ValueError("Each operator needs one channel and one coefficient")
    outside = np.asarray(block.metadata.get("outside_window_gram", np.zeros((len(c), len(c)))), complex)
    groups = {name: c*(np.asarray(names) == name) for name in dict.fromkeys(names)}
    weights = {name: block.contract(v) for name, v in groups.items()}
    tails = {name: float(np.vdot(v, outside @ v).real) for name, v in groups.items()}
    if len(groups) > 1:
        weights["interference"] = block.contract(c) - sum(weights.values())
        tails["interference"] = float(np.vdot(c, outside @ c).real) - sum(tails.values())
    return weights, tails


def _lswt_block(lswt, scan, dipole, cache):
    q = scan.q_rlu
    key = (*q, scan.temperature_k)
    if key not in cache:
        cache[key] = lswt.solve(np.array([q, -q]), temperature_K=scan.temperature_k)
    res = cache[key]
    energies, weights = [], []
    for sign, row in ((1, 0), (-1, 1)):
        e = res.energies_mev[row]
        active = e > 0  # exclude the elastic/Goldstone block at its actual q
        vec = dipole if sign == 1 else dipole.conj()
        amp = np.einsum("kma,ma->k", res.v_sublattice[row].conj(), vec)
        bose = res.bose_factors[row] - int(sign == -1)
        energies.extend(sign * e[active] / 1000)
        weights.extend((abs(amp)**2 * bose)[active])
    return SpectralBlock.from_sticks(("O1",), "one_magnon", energies, weights, "per_absorber",
                                     {"solver": "colpa_lswt", "model": "linear_spin_wave"})


def _common_local_normalization(data, dim):
    """Verify the local KH operator and its P projector used for a spin/local weight ratio."""
    cluster = data.cluster
    if (cluster is None or data.local_solver is not cluster or dim != 2 or data.kh_blocks is None
            or data.spin_isometry is None or not data.kh_blocks.local
            or len(data.kh_blocks.local) != len(data.spin_isometry.local)):
        return False
    if hasattr(cluster, "matches_local_block"):
        return all(cluster.matches_local_block(b, w) for b, w in zip(data.kh_blocks.local, data.spin_isometry.local))
    vi, vn = cluster.evecs_init, cluster.evecs_inter
    subspace = vi[:, :dim] @ vi[:, :dim].conj().T
    h_init = (vi * cluster.evals_init_ev) @ vi.conj().T
    h_inter = (vn * cluster.evals_inter_ev) @ vn.conj().T
    def same(a, b):
        return np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=0, atol=1e-10)
    return all(same(b.dipoles, cluster._D_abs) and same(b.gamma_ev, cluster.gamma_ev)
               and same(b.edge_ev, cluster.edge_energy_ev) and same(b.h_inter_ev, h_inter)
               and same(b.h_initial_ev, h_init) and same(w @ w.conj().T, subspace)
               for b, w in zip(data.kh_blocks.local, data.spin_isometry.local))


class _CollectiveChannels:
    def __init__(self, config, inputs, dimension):
        self.cfg = config
        self.inputs = inputs
        self.dim = dimension
        self.ham = inputs.spin_hamiltonian
        self.lswt_cache = {}
        self.lswt = None
        self.spin_basis = None
        self.truncations = set()
        self.diagnostics = []
        self.numerator = (inputs.cluster.l3_scalar_numerator(dimension)
                          if inputs.cluster is not None else None)
        if self.ham is not None and config.channels.include_collective_magnon and inputs.block_provider is None:
            if inputs.kh_blocks is None and inputs.cluster is not None and dimension:
                self.spin_basis = inputs.cluster.projected_spin_basis(dimension).reshape(4, -1).T
            if config.channels.magnetic_continuum_solver not in ("dense", "ed", "lanczos", "kpm"):
                self.lswt = LSWTSolver(self.ham)

    def magnetic(self, scan, edges):
        data, ham = self.inputs, self.ham
        if ham is None:
            return
        transform = np.asarray(ham.material.metadata.get("supercell_matrix", np.eye(3)))
        magnetic = replace(scan, q_rlu=scan.q_rlu @ transform.T)
        q = magnetic.q_rlu
        vertex = self.cfg.channels.magnetic_vertex
        ucl = vertex in ("ucl", "localized_d10_ucl")
        if data.kh_blocks is not None:
            if data.spin_isometry is None:
                raise MissingMicroscopicParameterError("Connected KH vertices require a dressed spin_isometry")
            positions = np.asarray(data.kh_blocks.positions_rlu)
            if positions.shape != (ham.n_sub, 3) or not np.allclose(
                    positions, ham.material.magnetic_frac_coords(), rtol=0, atol=1e-9):
                raise ValueError("KH absorber positions must match the spin Hamiltonian's magnetic cell")
            pair_changes = {key: data.exchange_changes[key] for key in data.kh_blocks.pairs if key in data.exchange_changes}
            vertices = project_cu_l3_vertices(data.kh_blocks, data.spin_isometry, pair_changes, magnetic)
            dip = vertices.dipole
            ops = dict(vertices.operators)
            if not data.kh_blocks.pairs:
                ops.pop("O2")
            self.diagnostics.append(dict(projection_residual=max(vertices.gram_residual.values(), default=0.),
                                         ucl_discrepancy=max(vertices.direct_ucl_discrepancy.values(), default=0.)))
        elif self.spin_basis is not None:
            kh = data.cluster.projected_kh(self.dim, scan.ein_ev, *scan.polarizations()).ravel()
            coeff = np.linalg.lstsq(self.spin_basis, kh, rcond=None)[0]
            residual = np.linalg.norm(kh - self.spin_basis @ coeff) / max(np.linalg.norm(kh), 1e-30)
            self.diagnostics.append(dict(projection_residual=float(residual)))
            dip = np.broadcast_to(coeff[1:], (ham.n_sub, 3))
            ops = {"O1": dipole_operator(ham, q, dip)}
        else:
            return
        if ucl:
            if data.kh_blocks is not None:
                numerator = vertices.scalar_numerator
                z = np.array([scan.ein_ev-b.edge_ev+1j*b.gamma_ev for b in data.kh_blocks.local])
            elif self.numerator is not None:
                ein, eout = scan.polarizations()
                numerator = np.full(ham.n_sub, np.vdot(eout, self.numerator @ ein))
                z = scan.ein_ev-data.cluster.edge_energy_ev+1j*data.cluster.gamma_ev
            else:
                raise MissingMicroscopicParameterError("UCL requires a separated L3 scalar numerator")
            site = numerator / z**2
            endpoints = []
            for bond in ham.bonds:
                key = (bond.sub_a, bond.sub_b, bond.dR)
                changes = data.exchange_changes.get(key)
                if changes is None and vertex == "localized_d10_ucl":
                    j = np.trace(bond.matrix)/3
                    if not np.allclose(bond.matrix, j*np.eye(3)):
                        raise MissingMicroscopicParameterError("Scalar exchange quench requires isotropic bonds")
                    changes = (-j/1000, -j/1000)
                if changes is None:
                    raise MissingMicroscopicParameterError(f"UCL requires endpoint exchange changes in eV for {key}")
                endpoints.append(site[[bond.sub_a, bond.sub_b]] * changes)
            ops["O2"] = endpoint_exchange_operator(ham, q, endpoints)
            self.truncations.add("single_pole_UCL_first_exchange_insertion")
        solver = self.cfg.channels.magnetic_continuum_solver
        if solver in ("dense", "ed", "lanczos", "kpm"):
            yield spin_lehmann(ham, ops, q, shape=data.spin_shape, temperature_k=scan.temperature_k,
                               backend="dense" if solver == "ed" else solver)
        else:
            yield _lswt_block(self.lswt, magnetic, dip, self.lswt_cache)
            self.truncations.update(("longitudinal_dipole_pairs", "rank_one_three_magnon", "elastic_goldstone_block"))
            if solver in ("ladder", "bare", "pair", "two_magnon") and "O2" in ops:
                yield pair_response(ham, {"O2": ops["O2"]}, q, edges, mesh=data.pair_mesh,
                                    temperature_k=scan.temperature_k, interaction=solver != "bare")
            elif solver not in (None, "lswt", "ladder", "bare", "pair", "two_magnon"):
                raise MissingMicroscopicParameterError(f"Unsupported microscopic continuum solver {solver}")

    def blocks(self, scan, edges):
        data = self.inputs
        if data.block_provider is not None:
            yield from data.block_provider(scan, edges)
            return
        if self.cfg.channels.include_collective_magnon:
            yield from self.magnetic(scan, edges)
        if not self.cfg.channels.include_collective_phonon:
            return
        vertices = data.vibronic_vertices
        if vertices is None and self.numerator is not None:
            vertices = VibronicVertices(self.numerator[None], data.cluster.edge_energy_ev, data.cluster.gamma_ev,
                                        np.zeros((1, 3)))
        if vertices is not None and data.phonon_coupling is not None:
            block = holstein_rixs(data.phonon_coupling, vertices, scan,
                                  max_final_quanta=self.cfg.channels.max_phonon_order,
                                  max_intermediate_quanta=data.max_intermediate_quanta)
            # The electronic projector owns the elastic line. Exclude the entire degenerate block.
            keep = abs(block.poles_ev) > 1e-12
            self.truncations.add("vibronic_zero_loss_excluded")
            yield replace(block, poles_ev=block.poles_ev[keep], gram=block.gram[keep])
        elif data.phonon_bands is not None and self.cfg.channels.phonon_elph_coupling_mev is not None:
            if self.cfg.strict_physics:
                raise ProvenanceViolationError("A scalar phonon coupling fallback lacks mode-resolved provenance")
            if vertices is None:
                return
            q = np.asarray(data.phonon_bands.q_points_rlu) - scan.q_rlu
            matches = np.flatnonzero(np.all(abs(q-np.rint(q)) < 1e-9, axis=1))
            if not len(matches):
                return
            omega = np.asarray(data.phonon_bands.frequencies_mev[matches[0]]) / 1000
            if np.any(omega < 0):
                raise MissingMicroscopicParameterError("Unstable phonon mode in the measured scan")
            omega = omega[omega > 0]
            d, z = vertices.analysed(scan, 1)
            g = self.cfg.channels.phonon_elph_coupling_mev / 1000
            strength = abs(d[0]*g/z[0]**2)**2
            thermal = np.exp(-omega/(8.617333262e-5*scan.temperature_k)) if scan.temperature_k else np.zeros_like(omega)
            bose = thermal/(1-thermal)
            self.truncations.add("scalar_coupling_one_phonon_UCL")
            yield SpectralBlock.from_sticks(("holstein",), "vibronic", np.r_[omega, -omega],
                                            strength*np.r_[1+bose, bose], "per_absorber",
                                            {"model": "scalar_coupling_one_phonon_UCL"})


def _local_spectra(solver, requests, absorption, edges, centers, fwhm, want_samples):
    """Group identical incident Jones vectors, thermal traces and elastic projectors."""
    mass_cache, xas_cache = {}, {}
    extended = np.r_[-np.inf, edges, np.inf]
    batch = getattr(solver, "compute_scan_batch", None)
    groups = {}
    for energy, temp, ein, eout, exclude, pp in requests:
        group = groups.setdefault((temp, ein, exclude, pp), {})
        group.setdefault(energy, {})[eout] = None
    for energy, temp, ein in absorption:
        if not any(key[:2] == (temp, ein) for key in groups):
            groups.setdefault((temp, ein, 0, False), {})
    for (temp, ein, exclude, pp), energies in groups.items():
        options = dict(intrinsic_fwhm_ev=fwhm, temperature_k=temp, exclude_gs_manifold_dim=exclude,
                       exclude_pp_only=pp, outgoing_aggregation="sum")
        incoming = np.frombuffer(ein, complex)
        sa_keys = [key for key in absorption if key[1:] == (temp, ein) and key not in xas_cache]
        if batch is None:
            for energy, row in energies.items():
                for out in row:
                    args = incoming, np.frombuffer(out, complex)
                    mass = solver.compute_rixs_2d([energy], extended, *args, bin_integrals=True, **options)[0]
                    sampled = solver.compute_rixs_2d([energy], centers, *args, **options)[0] if want_samples else None
                    mass_cache[(energy, temp, ein, out, exclude, pp)] = mass, sampled
            for key in sa_keys:
                xas_cache[key] = solver.compute_xas(np.r_[key[0], key[0]-centers], incoming, temp)
            continue
        # Atomic tail bins, sample points and self-absorption share the same intermediate projection.
        xas_axes = [np.r_[key[0], key[0]-centers] for key in sa_keys]
        xas_axis = np.concatenate(xas_axes) if xas_axes else np.array(list(energies))
        layouts = [tuple(row) for row in energies.values()]
        if len(set(layouts)) <= 1:
            outgoing = np.array([np.frombuffer(p, complex) for p in next(iter(layouts), ())]).reshape(-1, 3)
        else:
            outgoing = np.zeros((len(energies), max(map(len, layouts)), 3), complex)
            for k, layout in enumerate(layouts):
                outgoing[k, :len(layout)] = [np.frombuffer(p, complex) for p in layout]
        result = batch(list(energies), extended, incoming, outgoing,
                       sample_axis_ev=centers if want_samples else None, xas_energies_ev=xas_axis, **options)
        for k, (energy, row) in enumerate(energies.items()):
            for a, out in enumerate(row):
                sampled = result.resolved_samples[k, a] if want_samples else None
                mass_cache[(energy, temp, ein, out, exclude, pp)] = result.resolved_masses[k, a], sampled
        for k, key in enumerate(sa_keys):
            n = len(centers)+1
            xas_cache[key] = result.xas[k*n:(k+1)*n]
    return mass_cache, xas_cache


def evaluate_scan(config: PredictionConfig, inputs: ForwardInputs | dict, scan_conditions,
                  loss_edges_ev, *, outgoing_aggregation="sum") -> ChannelSpectrum:
    """Sum orthogonal analysers and final sectors, then apply a single detector response."""
    validate_prediction_config(config)
    data = ForwardInputs(**inputs) if isinstance(inputs, dict) else inputs
    if data.local_solver is None and data.cluster is not None and config.channels.include_local_multiplet:
        data = replace(data, local_solver=data.cluster)
    if config.strict_physics and data.phonon_coupling is not None:
        validate_microscopic_source(data.phonon_coupling.provenance)
    scans = (scan_conditions,) if isinstance(scan_conditions, ScanCondition) else tuple(scan_conditions)
    edges = np.asarray(loss_edges_ev, float)
    if not scans or edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("Provide scan conditions and strictly increasing finite loss edges")
    widths = np.diff(edges)
    centers = (edges[1:]+edges[:-1])/2 if data.loss_centers_ev is None else np.asarray(data.loss_centers_ev)
    inst, channels = config.instrument, config.channels
    fwhm = channels.intrinsic_final_fwhm_ev
    if fwhm is None:
        fwhm = inst.intrinsic_broadening_mev / 1000
    if not np.isfinite(fwhm) or fwhm < 0:
        raise ValueError("Invalid intrinsic final FWHM")
    dim = data.manifold_dim if data.manifold_dim is not None else channels.exclude_local_gs_manifold_dim
    if dim is None:
        dim = {"atomic_3d9": 2, "nio6_3d9_ct": 2, "cuo4_bath": 2, "atomic_3d8": 3, "nio6_3d8_ct": 3,
               "bilayer_ni2o_ct": 9}.get(channels.local_model_type, 0)
    if dim < 0:
        raise ValueError("Negative manifold dimension")
    collective = _CollectiveChannels(config, data, dim)
    shape = (len(scans), len(widths))
    densities, outside, sources = {}, {}, {}
    available = []
    trunc = set()
    measured = [{} for _ in scans]
    legacy = np.zeros(shape) if data.legacy_sampled_local else None
    local_requests, absorption_requests = {}, {}
    exclusions = []
    sa = np.ones(shape) if inst.apply_self_absorption else None

    def add(name, row, density, tail, model, backend, projector, scope):
        if name not in densities:
            densities[name] = np.zeros(shape)
            outside[name] = np.zeros(len(scans))
            sources[name] = asdict(ChannelSource("computed", model, backend, dict(data.input_hashes), projector, scope))
        densities[name][row] += density
        outside[name][row] += tail

    for row, scan in enumerate(scans):
        analyser_channels = []
        row_exclusions = []
        for analysed in analysed_conditions(scan):
            ein, eout = analysed.polarizations()
            computed = set()
            analyser_channels.append(computed)
            sectors = set()
            spin_present = False
            for block in collective.blocks(analysed, edges):
                if block.sector_id in sectors:
                    raise ValueError("Operators with shared final states require one coherent Gram block")
                sectors.add(block.sector_id)
                model = block.metadata.get("model", block.sector_id)
                if config.strict_physics:
                    validate_microscopic_source({**block.metadata, "model": model})
                parts, omitted = _components(block)
                if "local_dd_ct" in parts and channels.include_local_multiplet and data.local_solver is not None:
                    raise ValueError("The local KH solver already owns the local electronic sector")
                magnetic = bool({"one_magnon", "two_magnon"} & parts.keys())
                if magnetic and spin_present and (block.sector_id == "spin" or "spin" in sectors):
                    raise ValueError("Exact spin response already owns the magnetic final sector")
                spin_present |= magnetic
                population = 1.
                if magnetic and data.cluster is not None and channels.include_local_multiplet:
                    population = float(data.cluster._boltzmann_weights(scan.temperature_k)[:dim].sum())
                for name, weight in parts.items():
                    density = _block_density(block, weight, edges, fwhm)
                    tail = weight.sum() - density @ widths + omitted[name]
                    add(name, row, population*density, population*tail, model,
                        block.metadata.get("backend", block.metadata.get("solver", model)),
                        "P_to_P" if magnetic else block.sector_id, block.normalization_id)
                    measured[row].setdefault(name, set()).add(block.normalization_id)
                    computed.add(name)
                if "max_final_quanta" in block.metadata:
                    trunc.add(f"final_phonon_quanta<={block.metadata['max_final_quanta']}")
                    trunc.add(f"intermediate_phonon_quanta<={block.metadata['max_intermediate_quanta']}")
            if channels.include_local_multiplet and data.local_solver is not None:
                if spin_present and dim == 0:
                    raise MissingMicroscopicParameterError("Spin plus local KH needs a nonempty P projector")
                exclude = dim if spin_present else (channels.exclude_local_gs_manifold_dim or 0)
                row_exclusions.append(exclude)
                if spin_present:
                    trunc.add("elastic_P_to_P")
                key = (scan.ein_ev, scan.temperature_k, ein.tobytes(), eout.tobytes(), exclude, spin_present)
                local_requests.setdefault(key, []).append(row)
                computed.add("local_dd_ct")
        available.append(set.intersection(*analyser_channels))
        exclusions.append(row_exclusions)
        if sa is not None:
            if data.local_solver is None or scan.geometry is None:
                raise MissingMicroscopicParameterError("Self-absorption requires XAS and scattering angles")
            key = (scan.ein_ev, scan.temperature_k, ein.tobytes())
            absorption_requests.setdefault(key, []).append(row)

    if local_requests or absorption_requests:
        args = local_requests, absorption_requests, edges, centers, fwhm, legacy is not None
        previous_reason = getattr(data.local_solver, "reason", None)
        accepted = getattr(data.local_solver, "accepted_emissions", 0)
        local, absorption = _local_spectra(data.local_solver, *args)
        if (previous_reason is None and getattr(data.local_solver, "reason", None)
                and getattr(data.local_solver, "accepted_emissions", 0) > accepted):
            # A later polarization can invalidate a candidate after earlier groups finished.
            local, absorption = _local_spectra(data.local_solver, *args)
        for key, rows in local_requests.items():
            mass, sampled = local[key]
            exclude, pp = key[-2:]
            for row in rows:
                add("local_dd_ct", row, mass[1:-1]/widths, mass[0]+mass[-1], channels.local_model_type,
                    channels.quantum_backend, "complement_P_to_P" if pp else f"final_index>={exclude}",
                    "per_absorber")
                if legacy is not None:
                    legacy[row] += sampled / len(analysed_conditions(scans[row]))
        for key, rows in absorption_requests.items():
            mu = absorption[key]
            for row in rows:
                sa[row] = self_absorption_factor(mu[0], mu[1:], scans[row].geometry)
    for row, scan in enumerate(scans):
        weight = outgoing_weight(outgoing_aggregation, len(analysed_conditions(scan)))
        for name in densities:
            densities[name][row] *= weight
            outside[name][row] *= weight

    missing = dict(_ELECTRONIC_GAPS)
    expected = {"one_magnon", "two_magnon", "local_dd_ct"}
    if channels.include_collective_phonon or channels.phonon_solver:
        expected.add("vibronic")
    alias = {"bimagnon_two_site_exchange": "two_magnon", "collective_magnon": "one_magnon",
             "collective_phonon": "vibronic"}
    for name in expected:
        if not all(name in row for row in available):
            missing[name] = "Channel disabled or microscopic inputs unavailable at the requested conditions"
    if "two_magnon" in missing:
        missing["bimagnon_two_site_exchange"] = "Missing connected two-site KH vertex or pair response"
    if not inst.has_absolute_calibration():
        missing["absolute_cross_section_calibration"] = "Missing absolute cross-section calibration"
    matched_local = data.block_provider is None and _common_local_normalization(data, dim)
    if "one_magnon" in densities and "local_dd_ct" in densities and not matched_local:
        missing["collective_to_local_absolute_ratio_uncalibrated"] = "Relative spin embedding lacks a verified common normalization"
    partition = getattr(data.local_solver, "inter_partition", None)
    bath = (partition is not None and partition.label in ("ligand_hole", "planar_ligand_hole")
            and len(partition.q_indices) > 0)
    intersite = ((channels.local_model_type == "bilayer_ni2o_ct" and getattr(data.cluster, "t_perp_ev", 0.) != 0)
                 or (channels.local_model_type == "ni2o11_40orb" and channels.ni2o11_max_ligand_holes != 0))
    for name, covered in (("finite_cluster_nonlocal_ct", intersite), ("bath_self_energy", bath)):
        covered = covered and "local_dd_ct" in densities
        if covered:
            reason = (f"Finite {partition.label} Schur self-energy over {len(partition.q_indices)} intermediate states"
                      if name == "bath_self_energy" else "Intersite CT within the retained explicit cluster")
            sources[name] = {**sources["local_dd_ct"], "status": "partial",
                             "reason": reason}
            trunc.add(name)
        else:
            missing[name] = "Outside the configured local solver space"
    for name, reason in missing.items():
        if name in sources:
            sources[name].update(status="partial", reason=reason)
        else:
            sources[name] = asdict(ChannelSource("missing", "", "", {}, "", "", reason))
    for name in channels.required_channels:
        canonical = alias.get(name, name)
        if canonical not in sources or sources[canonical]["status"] == "missing" or canonical in missing:
            raise MissingMicroscopicParameterError(f"Required channel {name}: {missing.get(canonical, 'missing input')}")
    if "local_dd_ct" in densities and channels.quantum_backend == "edrixs_ni2o11":
        trunc.update(("thermal_trace_retained_initial_states", f"ligand_hole_cap={channels.ni2o11_max_ligand_holes}"))
    intrinsic = sum(densities.values(), np.zeros(shape))
    if np.any(intrinsic < -1e-10*max(1., abs(intrinsic).max())):
        raise ValueError("Coherent assembly produced negative spectral weight")
    gain = None
    if inst.normalization == "absolute":
        gain = np.prod([inst.absolute_calibration[k] for k in ("dipole", "flux", "solid_angle", "sample", "efficiency")])
    elif inst.flux_calibration_factor is not None:
        gain = inst.flux_calibration_factor
    detector = inst.detector_efficiency
    if gain is not None:
        detector = gain * np.asarray(1. if detector is None else detector)
    instrument, detector_meta = apply_instrument_response_2d(
        centers, intrinsic, resolution_fwhm_mev=inst.resolution_fwhm_mev, kernel=inst.resolution_kernel,
        detector_efficiency=detector, self_absorption_weights=sa, normalization=inst.normalization, loss_edges_ev=edges)
    integrated = {}
    for label, name in (("W_1", "one_magnon"), ("W_2", "two_magnon"), ("W_dd_ct", "local_dd_ct")):
        integrated[label] = [float(densities[name][r] @ widths) if name in vals else None for r, vals in enumerate(available)]
    spin_scales_match = [len(m.get("two_magnon", ())) == 1 and m["two_magnon"] == m.get("one_magnon")
                         for m in measured]
    for label, denom, common in (("W_2_over_W_1", "W_1", spin_scales_match),
                                 ("W_2_over_W_dd_ct", "W_dd_ct", [matched_local]*len(scans))):
        integrated[label] = [w/d if scale_ok and w is not None and d else None
                             for w, d, scale_ok in zip(integrated["W_2"], integrated[denom], common)]
    tails = {k: v.tolist() for k, v in outside.items()}
    tails["detector"] = detector_meta["out_of_window_weight"]
    breakdown = dict(**integrated, out_of_window_weights=tails, spectrum_status="partial" if missing else "complete",
                     exclude_local_gs_manifold_dim=max((d for row in exclusions for d in row), default=0),
                     local_exclusions_by_analyser=exclusions,
                     double_counting_avoided=True, outgoing_aggregation=outgoing_aggregation, intensity_density_unit="per_eV",
                     intrinsic_final_fwhm_ev=fwhm, instrument=detector_meta,
                     available_by_scan=[sorted(a) for a in available], vertex_diagnostics=collective.diagnostics)
    return ChannelSpectrum(scans, edges, intrinsic, instrument, densities, sources,
                           sorted(trunc | collective.truncations | {"mixed_spin_phonon_final_states"}),
                           sorted(missing), breakdown, tails, legacy)
