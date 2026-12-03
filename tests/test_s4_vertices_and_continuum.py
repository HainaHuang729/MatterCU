"""Core-excited Cu–ligand, Colpa, HP-kernel and continuum oracles."""

from dataclasses import replace
from itertools import combinations_with_replacement

import numpy as np
import pytest

from mattercu.contracts import RIXSGeometry, ScanCondition
from mattercu.hamiltonian import RingExchange, SpinHamiltonian
from mattercu.quantum import (
    AtomicRIXSModel, CoreKHBlock, CuL3KHBlocks, DirectLanczosRIXSSolver, FeshbachSchurSolver,
    MatrixFreeKrylovRIXSSolver, NiOClusterRIXSModel, SpinIsometry, SpinOperator,
    endpoint_exchange_operator, fleury_loudon, project_cu_l3_vertices, spin_lehmann,
)
from mattercu.spectroscopy import LSWTSolver, compare_pair_to_ed, pair_response
from mattercu.spectroscopy.two_magnon import _PairBasis, _kernel_factors, _quartic_terms


SPIN = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]) / 2
EXCHANGE = sum(np.kron(s, s) for s in SPIN)
KEY = (0, 1, (0, 0, 0))
Q = np.array([.37, 0, 0])


def cu_ligand_dimer():
    # Valence |3d9,s>, |3d10 L,s> doublet dressed by an explicit hybridization.
    val = np.array([[0., .42], [.42, 1.7]])
    ev, orbital = np.linalg.eigh(val)
    w = np.kron(orbital[:, :1], np.eye(2))
    hi = np.kron(val - ev[0]*np.eye(2), np.eye(2))
    # Cartesian 2p core shell: L_a[p_b,p_c] = -i epsilon_abc.
    ls = np.zeros((3, 3, 3), complex)
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        ls[a, b, c], ls[a, c, b] = -1j, 1j
    soc = sum(np.kron(l, s) for l, s in zip(ls, SPIN))
    hc = (np.kron(np.array([[930.7, .21], [.21, 932.1]]), np.eye(6))
          - 1.4*np.kron(np.eye(2), soc))
    # x2-y2 selection: x and y address different p orbitals with opposite signs.
    dipoles = np.array([scale*np.kron(np.diag([1., .30]), np.kron(p[:, None], np.eye(2)))
                        for p, scale in zip(np.eye(3), (1., -1., 0.))])
    local = CoreKHBlock(hc, dipoles, 930., .27, hi)
    s_val, s_core = [np.kron(np.eye(2), s) for s in SPIN], [np.kron(np.eye(6), s) for s in SPIN]
    j0 = .13
    hval = np.kron(hi, np.eye(4)) + np.kron(np.eye(4), hi) + j0*sum(np.kron(s, s) for s in s_val)
    changes = (-.13, -.09)
    pairs = []
    for side, dj in enumerate(changes):
        def assemble(a, b):
            return np.kron(a, b) if side == 0 else np.kron(b, a)
        h = assemble(hc, np.eye(4)) + assemble(np.eye(12), hi)
        h += (j0+dj) * sum(assemble(a, b) for a, b in zip(s_core, s_val))
        d = np.array([assemble(dp, np.eye(4)) for dp in dipoles])
        pairs.append(CoreKHBlock(h, d, 930., .27, hval))
    kh = CuL3KHBlocks((local, local), {KEY: tuple(pairs)}, np.array([[0, 0, 0], [.5, 0, 0]]))
    return kh, SpinIsometry((w, w), {KEY: np.kron(w, w)}), {KEY: changes}


def direct_kh(block, w, scan, pin, pout):
    # Independent linear systems in core configuration space for each initial spin eigenstate.
    en, vi = np.linalg.eigh(w.conj().T @ block.h_initial_ev @ w)
    din = np.einsum("a,aij->ij", pin, block.dipoles) @ w @ vi
    dout = np.einsum("a,aij->ij", pout, block.dipoles) @ w
    cols = [np.linalg.solve((scan.ein_ev+ei+1j*block.gamma_ev)*np.eye(len(block.h_inter_ev))
                            - block.h_inter_ev, din[:, i]) for i, ei in enumerate(en)]
    return dout.conj().T @ np.column_stack(cols) @ vi.conj().T


@pytest.mark.parametrize("energy", [929.85, 930.42])
@pytest.mark.parametrize("polarizations", [("pi", "pi"), ("CL", "sigma")])
def test_local_and_connected_projection_against_two_site_core_cluster(energy, polarizations):
    kh, iso, changes = cu_ligand_dimer()
    geo = RIXSGeometry(energy, 137., 42., 17.)
    angle = .31
    rot = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    scan = ScanCondition(energy, Q, geo, rot, *polarizations)
    pin = rot.T @ geo.polarization_in(polarizations[0])
    pout = rot.T @ geo.polarization_out(polarizations[1])
    vertex = project_cu_l3_vertices(kh, iso, changes, scan)
    loc = direct_kh(kh.local[0], iso.local[0], scan, pin, pout)
    rebuilt = vertex.scalar[0]*np.eye(2) + np.einsum("a,aij->ij", vertex.dipole[0], SPIN)
    np.testing.assert_allclose(rebuilt, loc, atol=2e-12)
    endpoint = []
    for side, embed in enumerate((np.kron(loc, np.eye(2)), np.kron(np.eye(2), loc))):
        full = direct_kh(kh.pairs[KEY][side], iso.pairs[KEY], scan, pin, pout)
        connected = full - embed
        coeff = np.trace(EXCHANGE @ connected) / .75
        endpoint.append(coeff)
        residual = np.linalg.norm(connected - coeff*EXCHANGE) / np.linalg.norm(connected)
        assert vertex.gram_residual[KEY, side] == pytest.approx(residual, abs=1e-10)
    phase = np.exp(2j*np.pi*Q[0]/2)
    np.testing.assert_allclose(vertex.operators["O2"].bonds[KEY], endpoint[0]+phase*endpoint[1], atol=2e-12)
    np.testing.assert_allclose(vertex.operators["O1"].site[1], phase*vertex.dipole[0], atol=2e-12)
    assert np.linalg.norm(vertex.dipole) > 1e-3 and np.linalg.norm(endpoint) > 1e-3
    assert vertex.direct_ucl_discrepancy[KEY] > 1e-3


def test_kh_to_ucl_limit_and_nonfactorized_dressed_isometry():
    kh, iso, changes = cu_ligand_dimer()
    scan = ScanCondition(930., Q, pol_in=[1, 0, 0], pol_out=[1, 0, 0])
    errors = []
    for detuning in (10., 100., 1000.):
        v = project_cu_l3_vertices(kh, iso, changes, replace(scan, ein_ev=930.+detuning))
        errors.append(v.direct_ucl_discrepancy[KEY])
    assert errors[2] < .002 and errors[2] < .12*errors[1] < .02*errors[0]
    # An entangling change of valence basis must transform both dipoles and the pair embedding.
    u = np.linalg.qr(np.random.default_rng(13).normal(size=(16, 16)))[0]
    rotated = tuple(replace(b, dipoles=b.dipoles @ u, h_initial_ev=u.T @ b.h_initial_ev @ u)
                    for b in kh.pairs[KEY])
    a = project_cu_l3_vertices(kh, iso, changes, scan)
    b = project_cu_l3_vertices(replace(kh, pairs={KEY: rotated}),
                               replace(iso, pairs={KEY: u.T @ iso.pairs[KEY]}), changes, scan)
    np.testing.assert_allclose(a.endpoint_coefficients[KEY], b.endpoint_coefficients[KEY], atol=2e-12)


def test_excited_initial_denominator_and_analyser_sum_all_backends():
    model = NiOClusterRIXSModel("atomic_3d9")
    ein = np.array([.3j, .8, .4])
    outs = np.array([[0., 1., 0.], [1., 0., 0.]])
    photon, loss = model.edge_energy_ev+.21, np.linspace(-1.6, 1.6, 31)
    temp = 5000.
    ei = model.evals_init_ev
    thermal = np.exp(-ei/(8.617333262e-5*temp))
    thermal /= thermal.sum()
    ref = np.zeros((2, len(loss)))
    for j, pol in enumerate(outs):
        di, do = (np.einsum("a,ani->ni", e, model._D_eig) for e in (ein, pol))
        for i, energy in enumerate(ei):
            amp = do.conj().T @ (di[:, i] / (photon + energy - model.evals_inter_ev + 1j*model.gamma_ev))
            profile = .02/np.pi / ((loss[:, None] - ei + energy)**2 + .02**2)
            ref[j] += thermal[i] * (profile @ abs(amp)**2)
    for solver in (model, FeshbachSchurSolver.from_cluster_model(model),
                   DirectLanczosRIXSSolver.from_cluster_model(model), MatrixFreeKrylovRIXSSolver.from_cluster_model(model)):
        kwargs = dict(temperature_k=temp, intrinsic_fwhm_ev=.04)
        def calc(out, **kw):
            return solver.compute_rixs_2d([photon], loss, ein, out, **kwargs, **kw)[0]
        both = calc(outs, outgoing_aggregation="sum")
        np.testing.assert_allclose(both, ref.sum(axis=0), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(both, calc(outs[0]) + calc(outs[1]), atol=1e-12)
        np.testing.assert_allclose(2*calc(outs), both, atol=1e-12)
        with pytest.raises(ValueError, match="outgoing_aggregation"):
            calc(outs, outgoing_aggregation="invalid")


def test_colpa_metric_dispersion_and_optical_vs_resonant_selection():
    ham = SpinHamiltonian.heisenberg_square(J1=1000.)
    k = np.array([[.23, .31, 0], [.16, -.27, 0]])
    modes = LSWTSolver(ham).bogoliubov_modes(k)
    metric = modes.U.conj().swapaxes(1, 2) @ modes.U - modes.V.conj().swapaxes(1, 2) @ modes.V
    np.testing.assert_allclose(metric, np.broadcast_to(np.eye(2), metric.shape), atol=1e-12)
    gamma = np.cos(np.pi*k[:, 0])*np.cos(np.pi*k[:, 1])
    np.testing.assert_allclose(modes.energies_ev.T, np.tile(2*np.sqrt(1-gamma**2), (2, 1)), atol=1e-12)
    np.testing.assert_allclose(modes.sublattice_positions_rlu, ham.material.magnetic_frac_coords())
    edges = np.linspace(0, 5, 81)
    def bare(op, q):
        return pair_response(ham, {"op": op}, q, edges, mesh=(16, 16), interaction=False).moment(0)[0, 0].real
    for channel in ("A1g", "B2g"):
        assert bare(fleury_loudon(ham, channel), [0, 0, 0]) < 1e-25
    assert bare(fleury_loudon(ham, "B1g"), [0, 0, 0]) > .5
    for q in ([0, 0, 0], [1, 0, 0]):  # structural Gamma and (pi,pi) in magnetic RLU
        assert bare(endpoint_exchange_operator(ham, q), q) < 1e-25
    q = [.5, .25, 0]
    assert bare(endpoint_exchange_operator(ham, q), q) > .01
    with pytest.raises(ValueError, match="different q"):
        bare(fleury_loudon(ham, "B1g"), q)
    longer = SpinHamiltonian.heisenberg_square(J1=1000., J2=70.)
    assert max(abs(c) for c in fleury_loudon(longer, "B2g").bonds.values()) > .06


def test_bare_pair_weights_and_ladder_mesh_convergence(record_property):
    ham = SpinHamiltonian.heisenberg_square(J1=1000.)
    ops = {"B1g": fleury_loudon(ham, "B1g")}
    edges = np.linspace(0., 5., 101)
    measured = []
    for n in (32, 64, 128):
        bare = pair_response(ham, ops, [0, 0, 0], edges, mesh=(n, n), interaction=False)
        # Independent one-site unfolded AF dispersion and full unordered-boson vertex.
        h, k = (np.indices((n, n)) + .5)/n
        cx, cy = np.cos(np.pi*(h-k)), np.cos(np.pi*(h+k))
        gamma = (cx + cy)/2
        weight = .5*((cx-cy)**2/(1-gamma**2))/n**2
        independent, _ = np.histogram(4*np.sqrt(1-gamma**2), edges, weights=weight)
        np.testing.assert_allclose(bare.contract([1]), independent, atol=2e-12)
        ladder = pair_response(ham, ops, [0, 0, 0], edges, mesh=(n, n))
        np.testing.assert_allclose(bare.moment(0), ladder.moment(0), atol=1e-12)
        assert ladder.metadata["m1_ev"][0, 0].real < .80*bare.metadata["m1_ev"][0, 0].real
        assert np.linalg.norm(ladder.gram - bare.gram) > .1
        measured.append([ladder.moment(0)[0, 0].real, ladder.metadata["m1_ev"][0, 0].real])
    record_property("B1g_BSE_mesh_M0_M1", str(measured))
    drift = np.abs(np.diff(measured, axis=0))
    assert np.all(drift[1] < .1*drift[0]) and np.max(drift[1]) < 2e-7


def test_same_hamiltonian_j2_j3_ring_bse_and_ed_model_discrepancy(record_property):
    ring = RingExchange(((0, (0, 0, 0)), (0, (1, 0, 0)), (0, (1, 1, 0)), (0, (0, 1, 0))), 50.)
    fold = [[1, 1, 0], [-1, 1, 0], [0, 0, 1]]
    def model(j2, j3, rings):
        return SpinHamiltonian.heisenberg_square(J1=1000., J2=j2, J3=j3, magnetic_cell="primitive",
                                                 ring_exchanges=rings).to_magnetic_supercell(fold)
    models = [model(0, 0, ()), model(45, 30, ()), model(45, 30, (ring,))]
    assert len(models[-1].ring_exchanges) == 2
    edges = np.linspace(0, 8, 101)
    def spectrum(ham, interaction):
        return pair_response(ham, {"B1g": fleury_loudon(ham, "B1g")}, [0, 0, 0], edges,
                             mesh=(24, 24), interaction=interaction)
    bare, interacting = [[spectrum(ham, flag) for ham in models] for flag in (False, True)]
    assert np.linalg.norm(bare[0].gram - bare[1].gram) > .1
    # In a spin-1/2 Neel product state the cyclic permutation starts at quartic order.
    np.testing.assert_allclose(bare[1].gram, bare[2].gram, atol=1e-12)
    assert np.linalg.norm(interacting[1].gram - interacting[2].gram) > .05
    ed = spin_lehmann(models[-1], {"B1g": fleury_loudon(models[-1], "B1g")}, [0, 0, 0], shape=(2, 2, 1))
    report = compare_pair_to_ed(interacting[-1], ed, [1])
    record_property("eight_site_ED_vs_pair_BSE", str(report))
    assert report["ed_weight"] > 0 and report["pair_weight"] > 0
    assert abs(report["weight_difference"]) > .01 and report["binned_l1_difference"] > 0
    coldea = SpinHamiltonian.la2cuo4_coldea2001()
    assert coldea.metadata["effective_ring_fit"] and not coldea.ring_exchanges
    coldea.ring_exchanges = models[-1].ring_exchanges
    with pytest.raises(ValueError, match="double counts"):
        spectrum(coldea, True)


def test_quartic_kernel_against_independent_finite_spin_two_particle_hamiltonian():
    # The exactly polarized FM vacuum has U=1, V=0. Expand exact spin ladder
    # matrix elements in the two-spin-deviation sector, independently of HP vertices.
    n, q = 6, np.zeros(3)
    ham = SpinHamiltonian.heisenberg_chain(J=-1000., spin=1.)
    solver = LSWTSolver(ham)
    k = np.zeros((n, 3))
    k[:, 0] = np.arange(n)/n
    modes, partners = solver.bogoliubov_modes(k), solver.bogoliubov_modes(-k)
    f, sign = _kernel_factors(_PairBasis(modes, partners), _quartic_terms(solver), q, np.ones((n, 1, 1)))
    actual = (f*sign) @ f.conj().T
    states = list(combinations_with_replacement(range(n), 2))
    plane = np.empty((len(states), n), complex)
    for row, (a, b) in enumerate(states):
        plane[row] = (2*np.cos(2*np.pi*k[:, 0]*(a-b)) / (n*np.sqrt(2*(1+(a == b))))
                      * modes.U[:, 0, 0] * partners.U[:, 0, 0])
    def spin_correction(s):
        h = np.zeros((len(states), len(states)))
        for col, state in enumerate(states):
            occupation = np.bincount(state, minlength=n)
            for a in range(n):
                b = (a+1) % n
                h[col, col] -= occupation[a]*occupation[b]
                for to, fr in ((a, b), (b, a)):
                    ni, nj = occupation[to], occupation[fr]
                    if nj:
                        out = list(state)
                        out.remove(fr)
                        out.append(to)
                        row = states.index(tuple(sorted(out)))
                        hop = np.sqrt((2*s-ni)*(ni+1)*(2*s-nj+1)*nj)/2
                        h[row, col] -= hop - s*np.sqrt((ni+1)*nj)
        return plane.conj().T @ h @ plane
    expected = 2*spin_correction(400.) - spin_correction(200.)
    np.testing.assert_allclose(actual, expected, atol=5e-7)


def test_thermal_difference_scattering_against_free_ferromagnetic_magnons():
    base = SpinHamiltonian.heisenberg_square(J1=-100., magnetic_cell="primitive")
    ham = SpinHamiltonian(base.material, base.bonds, magnetic_field=(0, 0, 80))
    q = np.array([.5, 0, 0])
    op = SpinOperator(bonds={(0, 0, (1, 0, 0)): 1.}, q_rlu=q)
    edges = np.linspace(-.23, .23, 68)
    temp, shape = 700., (12, 6)
    actual = pair_response(ham, {"bond": op}, q, edges, temperature_k=temp, mesh=shape)
    k = q[:2]/2 + (np.indices(shape).reshape(2, -1).T+.5)/shape
    p = k - q[:2]
    def dispersion(k):
        return ham.zeeman_mev[0, 2]*1e-3 + .1*(2-np.cos(2*np.pi*k).sum(axis=1))
    w, wp = dispersion(k), dispersion(p)
    vertex = .5*(-1-np.exp(-2j*np.pi*q[0])+np.exp(2j*np.pi*p[:, 0])+np.exp(-2j*np.pi*k[:, 0]))
    thermal = lambda e: 1/np.expm1(e/(8.617333262e-5*temp))
    weights = abs(vertex)**2 * thermal(wp)*(1+thermal(w))/np.prod(shape)
    ref = np.histogram(w-wp, bins=edges, weights=weights)[0]
    np.testing.assert_allclose(actual.contract([1]), ref, atol=1e-12)
    assert np.sum(ref[:len(ref)//2]) > 0



def test_isolated_l3_pole_core_quench_at_resonance():
    kh, iso, _ = cu_ligand_dimer()
    local = kh.local[0]
    en, vn = np.linalg.eigh(local.h_inter_ev)
    quartet = vn[:, abs(en-en[0]) < 1e-10]
    assert quartet.shape[1] == 4
    proj = quartet @ quartet.conj().T
    edge = en[0]
    scan = ScanCondition(edge, Q, pol_in=[1, 0, 0], pol_out=[1, 0, 0])
    selected = replace(local, edge_ev=edge, l3_projector=proj)
    full, numerator = selected.evaluate(edge, *scan.polarizations())
    dx = local.dipoles[0]
    np.testing.assert_allclose(numerator, dx.conj().T @ proj @ dx, atol=1e-12)
    isolated = replace(selected, dipoles=proj @ local.dipoles)
    isolated_kh = isolated.evaluate(edge, *scan.polarizations())[0]
    assert np.linalg.norm(full-isolated_kh) > 1e-3
    errors = []
    for j in (.10, .01, .001):
        val_spin = [np.kron(np.eye(2), s) for s in SPIN]
        valence = (np.kron(local.h_initial_ev, np.eye(4)) + np.kron(np.eye(4), local.h_initial_ev)
                   + j*sum(np.kron(s, s) for s in val_spin))
        # The filled Cu d shell removes the core-site exchange in the intermediate state.
        pair = []
        for side in (0, 1):
            def place(a, b):
                return np.kron(a, b) if side == 0 else np.kron(b, a)
            core = place(local.h_inter_ev, np.eye(4)) + place(np.eye(12), local.h_initial_ev)
            dip = np.array([place(d, np.eye(4)) for d in isolated.dipoles])
            pair.append(CoreKHBlock(core, dip, edge, local.gamma_ev, valence))
        blocks = replace(kh, local=(isolated, isolated), pairs={KEY: tuple(pair)})
        vertex = project_cu_l3_vertices(blocks, iso, {KEY: (-j, -j)}, scan)
        errors.append(vertex.direct_ucl_discrepancy[KEY])
        assert vertex.direct_ucl_discrepancy[0] < 1e-10
    assert errors[-1] < .002 and errors[-1] < .11*errors[1] < .013*errors[0]


def test_thermal_pair_gain_loss_balance_before_detector_response():
    ham = SpinHamiltonian.heisenberg_square(J1=100.)
    op = fleury_loudon(ham, "B1g")
    factor = .6+.8j
    ops = {"B1g": op, "cB1g": replace(op, bonds={b: factor*c for b, c in op.bonds.items()})}
    edges = np.linspace(-.6, .6, 121)
    temp = 240.
    for interaction in (False, True):
        block = pair_response(ham, ops, [0, 0, 0], edges, temperature_k=temp,
                              mesh=(12, 12), interaction=interaction)
        np.testing.assert_allclose(block.gram[:, 0, 1], factor*block.gram[:, 0, 0], atol=2e-13)
        intensity = block.contract([1, 0])
        pos = (edges[:-1] > .01) & (intensity > 1e-10)
        # Detailed balance on the underlying sticks bounds each bin's gain/loss ratio.
        ratio = intensity[::-1][pos]/intensity[pos]
        kt = temp*8.617333262e-5
        assert len(ratio) > 3
        assert np.all(ratio >= np.exp(-edges[1:][pos]/kt)*(1-1e-7))
        assert np.all(ratio <= np.exp(-edges[:-1][pos]/kt)*(1+1e-7))


def test_local_atomic_kh_uses_each_initial_column_energy():
    model = AtomicRIXSModel.pure_dx2_y2()
    pin, pout = np.array([1, 1j, 0])/np.sqrt(2), np.array([0, 1, 0])
    photon = model.edge_energy_ev + .15
    di, do = [np.tensordot(e, model._D_eig, axes=1) for e in (pin, pout)]
    expected = np.column_stack([do.conj().T @ (di[:, i]/(photon + ei - model.evals_inter_ev + 1j*model.gamma_ev))
                                for i, ei in enumerate(model.evals_init_ev)])
    np.testing.assert_allclose(model.kramers_heisenberg_operator(photon, pin, pout), expected, atol=1e-12)
