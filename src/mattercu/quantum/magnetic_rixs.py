"""Dressed Cu L3 KH projections and cell-periodic spin scattering operators."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mattercu.contracts.rixs_channels import MissingMicroscopicParameterError, ScanCondition
from .atomic import spin_matrices_half

BondKey = tuple[int, int, tuple[int, int, int]]


@dataclass(frozen=True)
class SpinOperator:
    """Cell terms in sum_R exp(+2 pi i q.R) O_R / sqrt(N_spins).

    Coefficients already include intracell phases. Bond keys are (a,b,dR),
    counted once. Ring keys index oriented plaquettes in the Hamiltonian.
    """
    site: np.ndarray | None = None
    bonds: dict[BondKey, complex] = field(default_factory=dict)
    rings: dict[int, complex] = field(default_factory=dict)
    q_rlu: np.ndarray | None = None

    def check_q(self, q):
        if self.q_rlu is not None and not np.allclose(self.q_rlu, q, rtol=0, atol=1e-10):
            raise ValueError("Operator coefficients were evaluated at a different q")


def dipole_operator(ham, q_rlu, components) -> SpinOperator:
    q = np.asarray(q_rlu, float)
    phase = np.exp(2j * np.pi * (ham.material.magnetic_frac_coords() @ q))
    return SpinOperator(site=phase[:, None] * np.broadcast_to(components, (ham.n_sub, 3)), q_rlu=q)


def endpoint_exchange_operator(ham, q_rlu, endpoint_weights=None) -> SpinOperator:
    """Unit endpoints by default, or explicit amplitudes [undirected bond, endpoint]."""
    q = np.asarray(q_rlu, float)
    positions = ham.material.magnetic_frac_coords()
    weights = np.ones((len(ham.bonds), 2)) if endpoint_weights is None else np.asarray(endpoint_weights)
    if weights.shape != (len(ham.bonds), 2):
        raise ValueError("Expected two endpoint weights per undirected bond")
    out = {}
    for bond, (wa, wb) in zip(ham.bonds, weights):
        a, b, dr = bond.sub_a, bond.sub_b, bond.dR
        value = (wa * np.exp(2j * np.pi * (positions[a] @ q))
                 + wb * np.exp(2j * np.pi * ((positions[b] + dr) @ q)))
        out[a, b, dr] = out.get((a, b, dr), 0.) + value
    return SpinOperator(bonds=out, q_rlu=q)


def fleury_loudon(ham, channel: str) -> SpinOperator:
    """Optical q=0 Fleury–Loudon tensor projected onto square-lattice irreps (J in eV)."""
    pos = ham.material.magnetic_frac_coords()
    bonds = {}
    for bond in ham.bonds:
        a, b, dr = bond.sub_a, bond.sub_b, bond.dR
        direction = (pos[b] + dr - pos[a]) @ ham.material.lattice
        x, y, _ = direction / np.linalg.norm(direction)
        forms = {"A1g": x*x + y*y, "B1g": x*x - y*y, "B2g": 2*x*y}
        if channel not in forms:
            raise ValueError("Expected A1g, B1g or B2g")
        j = np.trace(bond.matrix) / 3
        if not np.allclose(bond.matrix, j * np.eye(3)):
            raise ValueError("Fleury–Loudon scalar exchange requires isotropic bonds")
        key = (a, b, dr)
        bonds[key] = bonds.get(key, 0.) + j * 1e-3 * forms[channel]
    return SpinOperator(bonds=bonds, q_rlu=np.zeros(3))


@dataclass(frozen=True)
class CoreKHBlock:
    """Absolute core-excited H in eV and crystal-frame absorption dipoles [xyz, int, val].

    h_initial_ev, when supplied, is in the valence basis relative to the common
    ground energy. edge_ev fixes the single-pole detuning used for the UCL check.
    l3_projector restricts its numerator if the supplied manifold also includes
    other edges. The exact resolvent always includes the entire supplied block.
    """
    h_inter_ev: np.ndarray
    dipoles: np.ndarray
    edge_ev: float
    gamma_ev: float
    h_initial_ev: np.ndarray | None = None
    l3_projector: np.ndarray | None = None

    def evaluate(self, ein_ev, eps_in, eps_out):
        h, dip = np.asarray(self.h_inter_ev), np.asarray(self.dipoles)
        if self.gamma_ev <= 0 or not np.allclose(h, h.conj().T, atol=1e-12, rtol=0):
            raise ValueError("KH requires a Hermitian intermediate Hamiltonian and positive HWHM")
        din, dout = (np.tensordot(eps, dip, axes=1) for eps in (eps_in, eps_out))
        en, vn = np.linalg.eigh(h)
        if self.h_initial_ev is None:
            ei, vi = np.zeros(din.shape[1]), np.eye(din.shape[1])
        else:
            h0 = np.asarray(self.h_initial_ev)
            if not np.allclose(h0, h0.conj().T, atol=1e-12, rtol=0):
                raise ValueError("KH initial Hamiltonian must be Hermitian")
            ei, vi = np.linalg.eigh(h0)
        denom = (ein_ev - en[:, None]) + ei + 1j * self.gamma_ev
        kh = (dout.conj().T @ vn) @ ((vn.conj().T @ din @ vi) / denom) @ vi.conj().T
        selected = din
        if self.l3_projector is not None:
            p = np.asarray(self.l3_projector)
            if (p.shape != h.shape or not np.allclose(p, p.conj().T, atol=1e-11)
                    or not np.allclose(p @ p, p, atol=1e-11)):
                raise ValueError("L3 numerator requires an orthogonal intermediate projector")
            selected = p @ din
        return kh, dout.conj().T @ selected


@dataclass(frozen=True)
class CuL3KHBlocks:
    local: tuple[CoreKHBlock, ...]
    # One two-site problem for a core on each endpoint, both in (a,b) product order.
    pairs: dict[BondKey, tuple[CoreKHBlock, CoreKHBlock]]
    positions_rlu: np.ndarray


@dataclass(frozen=True)
class SpinIsometry:
    """Columns embed the global spin product basis into the valence configurations."""
    local: tuple[np.ndarray, ...]
    pairs: dict[BondKey, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class VertexSet:
    scalar: np.ndarray
    dipole: np.ndarray
    scalar_numerator: np.ndarray
    operators: dict[str, SpinOperator]
    ucl_bonds: dict[BondKey, complex]
    gram_residual: dict
    direct_ucl_discrepancy: dict
    endpoint_coefficients: dict


def _project(matrix, isometry, dimension):
    w = np.asarray(isometry, complex)
    if w.shape != (len(matrix), dimension) or not np.allclose(w.conj().T @ w, np.eye(dimension), atol=1e-10):
        raise ValueError("Spin embedding must have orthonormal columns in the KH valence basis")
    return w.conj().T @ matrix @ w


def _gram_fit(matrix, operators):
    columns = np.asarray(operators).reshape(len(operators), -1).T
    coeff = np.linalg.solve(columns.conj().T @ columns, columns.conj().T @ matrix.ravel())
    residual = np.linalg.norm(matrix.ravel() - columns @ coeff)
    return coeff, residual / max(np.linalg.norm(matrix), np.finfo(float).tiny)


def project_cu_l3_vertices(kh_blocks: CuL3KHBlocks, spin_isometry: SpinIsometry,
                           exchange_changes, scan: ScanCondition) -> VertexSet:
    """Resolve analysed exact local and connected two-site matrices on the same spin basis.

    exchange_changes[key] gives (J_core(a)-J, J_core(b)-J) in eV. Its only role
    is the independent single-pole UCL comparison against the direct projection.
    """
    eps_in, eps_out = scan.polarizations()
    positions = np.asarray(kh_blocks.positions_rlu, float)
    n = len(kh_blocks.local)
    if positions.shape != (n, 3) or len(spin_isometry.local) != n:
        raise ValueError("Local KH blocks, spin isometries and absorber positions must agree")
    basis = [np.eye(2), *spin_matrices_half()]
    exchange = sum(np.kron(s, s) for s in basis[1:])
    phases = np.exp(2j * np.pi * (positions @ scan.q_rlu))
    d, v, numerator, local = [], [], [], []
    residual, discrepancy, direct, ucl, endpoints = {}, {}, {}, {}, {}
    for a, (block, w) in enumerate(zip(kh_blocks.local, spin_isometry.local)):
        kh, num = block.evaluate(scan.ein_ev, eps_in, eps_out)
        local.append(_project(kh, w, 2))
        coeff, residual[a] = _gram_fit(local[-1], basis)
        d.append(coeff[0])
        v.append(coeff[1:])
        projected_num = _project(num, w, 2)
        numerator.append(np.trace(projected_num) / 2)
        z = scan.ein_ev - block.edge_ev + 1j * block.gamma_ev
        discrepancy[a] = np.linalg.norm(local[-1] - projected_num/z) / max(np.linalg.norm(local[-1]), 1e-30)

    if set(kh_blocks.pairs) != set(exchange_changes):
        raise MissingMicroscopicParameterError("Every connected bond needs two core KH blocks and exchange changes")
    seen = set()
    for key, pair in kh_blocks.pairs.items():
        a, b, dr = key
        reverse = (b, a, tuple(-x for x in dr))
        if reverse in seen:
            raise ValueError("Each undirected KH bond must appear exactly once with its two endpoints")
        seen.add(key)
        if len(pair) != 2 or len(exchange_changes[key]) != 2:
            raise MissingMicroscopicParameterError("Missing core-excited endpoint of a bond")
        w = spin_isometry.pairs.get(key)
        if w is None:
            w = np.kron(spin_isometry.local[a], spin_isometry.local[b])
        embedding = (np.kron(local[a], basis[0]), np.kron(basis[0], local[b]))
        endpoint, leading = [], []
        for side, (site, block) in enumerate(zip((a, b), pair)):
            kh, _ = block.evaluate(scan.ein_ev, eps_in, eps_out)
            connected = _project(kh, w, 4) - embedding[side]
            coeff, residual[key, side] = _gram_fit(connected, [exchange])
            endpoint.append(coeff[0])
            ref = kh_blocks.local[site]
            z = scan.ein_ev - ref.edge_ev + 1j * ref.gamma_ev
            leading.append(numerator[site] * exchange_changes[key][side] / z**2)
        phases_ab = [phases[a], phases[b] * np.exp(2j * np.pi * (scan.q_rlu @ dr))]
        direct[key], ucl[key] = np.dot(phases_ab, endpoint), np.dot(phases_ab, leading)
        endpoints[key] = np.asarray(endpoint)
        discrepancy[key] = np.linalg.norm(np.subtract(endpoint, leading)) / max(np.linalg.norm(endpoint), 1e-30)
    ops = {"O1": SpinOperator(site=phases[:, None] * np.asarray(v), q_rlu=scan.q_rlu),
           "O2": SpinOperator(bonds=direct, q_rlu=scan.q_rlu)}
    return VertexSet(np.asarray(d), np.asarray(v), np.asarray(numerator), ops, ucl,
                     residual, discrepancy, endpoints)

