"""Versioned FP1 descriptor definitions and their execution prerequisites."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from functools import partial
from graphlib import TopologicalSorter

from mattercu.contracts.sc import CostLevel, DescriptorSpec

CATALOG_VERSION = "mattercu.sc.catalog.v1"
DESIGN_CAPACITY_BLUEPRINT = {
    "category_counts": {
        "composition": 145,
        "crystal_structure": 40,
        "electronic_structure": 60,
        "magnetism_spin": 40,
        "correlated_many_body": 40,
        "rixs_spectroscopy": 80,
        "other_spectroscopy": 60,
        "lattice_epc": 40,
        "finite_temp_pairing": 40,
        "dimensionless": 50,
    },
    "total": 595,
    "is_forced_training_dim": False,
}
_COST = ("L0", "L1", "L2", "L3")


class FingerprintRegistry(Mapping[str, DescriptorSpec]):
    """A descriptor mapping independent of the solver/plugin registry."""

    CATALOG_VERSION = CATALOG_VERSION

    def __init__(self, specs: Iterable[DescriptorSpec] = ()):
        self._specs: dict[str, DescriptorSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: DescriptorSpec) -> None:
        if not isinstance(spec, DescriptorSpec):
            raise TypeError("Expected a DescriptorSpec")
        if spec.feature_id in self:
            raise ValueError(f"Duplicate feature_id {spec.feature_id}")
        self._specs[spec.feature_id] = spec

    def __getitem__(self, feature_id: str) -> DescriptorSpec:
        return self._specs[feature_id]

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def resolve_execution_order(
        self, feature_ids: Iterable[str] | None = None, max_cost_level: CostLevel = "L3"
    ) -> tuple[DescriptorSpec, ...]:
        """Include transitive prerequisites of selected, affordable features in cost/topological order."""
        if max_cost_level not in _COST:
            raise ValueError(f"Unknown cost level {max_cost_level}")
        graph = {uid: self[uid].dependencies for uid in sorted(self)}
        for uid, deps in graph.items():
            for dep in deps:
                if dep not in self:
                    raise ValueError(f"Unknown dependency {dep} of {uid}")
                if self[dep].cost_level > self[uid].cost_level:
                    raise ValueError(f"Dependency {dep} exceeds the cost level of {uid}")
        order = tuple(TopologicalSorter(graph).static_order())
        requested = self if feature_ids is None else feature_ids
        if isinstance(requested, str):
            requested = (requested,)
        selected = {uid for uid in requested if self[uid].cost_level <= max_cost_level}
        for uid in reversed(order):
            if uid in selected:
                selected.update(graph[uid])
        # Stable sort retains the topological order within each tier.
        return tuple(
            sorted((self[uid] for uid in order if uid in selected), key=lambda spec: spec.cost_level)
        )


def default_fingerprint_registry() -> FingerprintRegistry:
    """FP1 definitions. Availability and convergence are recorded separately for each condition."""
    registry = FingerprintRegistry()

    def add(feature_id, unit, definition, physical_meaning, **metadata):
        registry.register(
            DescriptorSpec(
                feature_id=feature_id,
                unit=unit,
                definition=definition,
                value_kind="scalar",
                physical_meaning=physical_meaning,
                **metadata,
            )
        )

    comp = partial(
        add,
        category="composition",
        cost_level="L0",
        normalization="Weight elements by their nominal atomic fractions.",
        required_inputs=("condition stoichiometry", "versioned elemental property table"),
        applicability_domain="Resolved elemental fractions and complete tabulated properties.",
        convergence_threshold="Stoichiometric fractions must sum to one within 1e-8.",
    )
    comp(
        "comp_en_mean",
        "Pauling",
        "Atomic-fraction mean of elemental Pauling electronegativities.",
        "Average electron-attracting tendency.",
    )
    comp(
        "comp_en_std",
        "Pauling",
        "Population standard deviation of elemental Pauling electronegativities.",
        "Electronegativity contrast within the composition.",
        dependencies=("comp_en_mean",),
    )
    comp(
        "comp_valence_e_mean",
        "electron/atom",
        "Atomic-fraction mean of neutral-atom valence counts (s,p,d,f).",
        "Nominal electronic filling per atom.",
    )
    comp(
        "comp_covalent_r_mean",
        "angstrom",
        "Atomic-fraction mean of tabulated single-bond covalent radii.",
        "Chemical length scale.",
    )
    comp(
        "comp_tm_o_ratio",
        "1",
        "Number of transition-metal atoms divided by the number of oxygen atoms.",
        "Relative metal and anion content.",
        normalization="Use formula-unit counts with a positive O count.",
        required_inputs=("condition stoichiometry", "transition-metal species assignment"),
    )
    comp(
        "comp_tm_formal_valence",
        "e",
        "Mean formal transition-metal charge from formula charge neutrality.",
        "Nominal ionic electron counting.",
        normalization="Per transition metal with declared counterion charges.",
        required_inputs=("condition stoichiometry", "counterion oxidation states"),
        applicability_domain="Unique mean charge for the specified TM sublattice and oxygen stoichiometry.",
    )

    struct = partial(
        add,
        category="crystal_structure",
        cost_level="L0",
        normalization="Use the declared conventional setting, periodic images and site multiplicities.",
        required_inputs=("condition-matched CIF", "basal-plane and inequivalent-site assignments"),
        applicability_domain="Resolved structure in a common conventional axis setting.",
        convergence_threshold="Adjacent image shells must give invariant neighbors and distances within 1e-4 angstrom.",
    )
    struct(
        "struct_d_tm_o_ab_ang",
        "angstrom",
        "Shortest first-shell equatorial TM–O length (short octahedral Fe–O bond for corundum).",
        "In-plane metal–ligand hybridization length.",
    )
    struct(
        "struct_a_plane_ang",
        "angstrom",
        "Shorter of the two independent basal nearest-neighbor TM repeat lengths.",
        "Effective in-plane TM spacing.",
    )
    struct(
        "struct_d_interlayer_ang",
        "angstrom",
        "Smallest perpendicular separation of adjacent Cu/Ni oxide planes, including periodic images.",
        "Closest interplane coupling distance.",
    )
    struct(
        "struct_d_apical_o_ang",
        "angstrom",
        "Site mean of the nearest long axial TM–O bond in the 2.1–3.1 angstrom shell.",
        "Axial coordination in the hopping-range comparison.",
        applicability_domain="Resolved occupied apical O neighbors.",
        baseline_literature_ref="pavarini_prl_2001",
    )
    struct(
        "struct_tm_o_tm_angle_deg",
        "degree",
        "Mean in-plane TM–O–TM angle over resolved bridging O sites (first-shell bridges in corundum).",
        "Tilt of the ligand-mediated hopping path.",
    )
    struct(
        "struct_b_over_a",
        "1",
        "Ratio of longer to shorter independent basal metal-sublattice repeats.",
        "In-plane metric anisotropy.",
    )
    struct(
        "struct_c_over_a",
        "1",
        "Mean stacking repeat per Cu/Ni plane divided by the shorter basal TM spacing.",
        "Cell anisotropy within a common layer-count convention.",
    )
    struct(
        "struct_tm_coord_num",
        "neighbors/TM",
        "Site-weighted mean count of ligands in the first TM coordination shell.",
        "Metal coordination environment.",
        required_inputs=("condition-matched CIF", "documented first-shell cutoff"),
    )

    elec = partial(
        add,
        category="electronic_structure",
        cost_level="L1",
        data_origin_kind="reused_archived",
        normalization="One active orbital per TM in a common Wannier gauge, with real-space degeneracies removed.",
        required_inputs=("Wannier90 H(R)", "orbital gauge and bond-shell map"),
        applicability_domain="Matched cell, filling, active orbital and downfolding window.",
        convergence_threshold="Hermiticity residual below 1e-6 eV and stable shell assignment.",
    )
    for feature_id, shell, meaning in (
        ("elec_t1_ev", "first axial", "Nearest-neighbor in-plane kinetic scale."),
        ("elec_t2_ev", "diagonal second", "Diagonal hopping and Fermi-surface curvature."),
        ("elec_t3_ev", "axial third", "Longer-range hopping along a basal axis."),
    ):
        elec(feature_id, "eV", f"Signed real mean in-plane hopping in the {shell} neighbor shell.", meaning)
    elec(
        "elec_t2_over_t1_pavarini",
        "1",
        "Hopping-range proxy |t2|/(|t1|+2|t2|).",
        "Bounded literature comparator for axial-orbital mediation.",
        dependencies=("elec_t1_ev", "elec_t2_ev"),
        required_inputs=(),
        normalization="Common gauge and nonzero |t1|.",
        baseline_literature_ref="pavarini_prl_2001",
    )
    elec(
        "elec_t_perp_ev",
        "eV",
        "Signed intrabilayer hopping between aligned active dx2-y2 orbitals.",
        "Interplane electronic coupling.",
    )
    elec(
        "elec_delta_eg_ev",
        "eV",
        "Onsite H(x2-y2,x2-y2) minus H(z2,z2) in local octahedral axes.",
        "Signed eg crystal-field splitting.",
    )
    elec(
        "elec_u_lr_hp_ev",
        "eV",
        "Site-resolved static Hubbard U from Quantum ESPRESSO hp.x linear response.",
        "Projector-dependent screened interaction.",
        required_inputs=("converged hp.x report", "Hubbard projector identity"),
        normalization="Diagonal response for the specified TM shell.",
        applicability_domain="Matching hp.x projector and reference state.",
        convergence_threshold="Report the q mesh and require U to change by less than 0.1 eV upon refinement.",
    )
    elec(
        "elec_d_bandwidth_ev",
        "eV",
        "Global maximum minus minimum eigenvalue of the selected d-band manifold.",
        "Kinetic bandwidth of the specified subspace.",
        kq_path="uniform full-Brillouin-zone mesh",
        convergence_threshold="Bandwidth shift below 0.01 eV on k-mesh refinement.",
    )

    mag = partial(
        add,
        category="magnetism_spin",
        cost_level="L1",
        normalization="H = sum over unordered pairs J_ij S_i.S_j, positive J is antiferromagnetic.",
        required_inputs=("exchange bond table", "spin lengths and pair-count convention"),
        applicability_domain="Documented stable spin reference and equivalent bond-shell mapping.",
        convergence_threshold="Resolve the shell and exchange sign within its reported numerical error.",
    )
    for uid, shell, meaning in (
        ("mag_j1_mev", "first in-plane", "Nearest-neighbor spin coupling."),
        ("mag_j2_mev", "second in-plane", "Frustrating longer-range coupling."),
        ("mag_j_perp_mev", "intrabilayer", "Spin coupling within a two-plane dimer."),
    ):
        mag(uid, "meV", f"Bond-multiplicity-weighted mean isotropic J on the {shell} shell.", meaning)
    mag(
        "mag_j2_over_j1",
        "1",
        "Signed exchange ratio J2/J1.",
        "Relative frustration.",
        normalization="Common spin convention and resolved nonzero J1.",
        required_inputs=(),
        dependencies=("mag_j1_mev", "mag_j2_mev"),
    )
    lswt = partial(
        mag,
        cost_level="L2",
        dependencies=("mag_j1_mev",),
        required_inputs=(
            "complete spin Hamiltonian",
            "converged magnetic reference",
            "LSWT poles and intensities",
        ),
        normalization="Positive-frequency LSWT in the declared structural reciprocal coordinates.",
        convergence_threshold="Stable real modes, with energies converged to 0.1 meV.",
    )
    lswt(
        "mag_zb_magnon_mev",
        "meV",
        "Highest positive LSWT mode at (1/2,0,0) in structural r.l.u.",
        "Zone-boundary spin-wave scale.",
        kq_path="(1/2,0,0) structural r.l.u.",
    )
    lswt(
        "mag_bandwidth_mev",
        "meV",
        "Largest minus smallest physical magnon energy along the registered path.",
        "Spread of spin-wave energies.",
        kq_path="Gamma–X–M–Gamma in structural r.l.u. (Gamma–X–Z–Gamma in the corundum primitive frame).",
    )
    lswt(
        "mag_lswt_norm_sqw_weight",
        "1",
        "Pole weight at X in 0–0.5 eV divided by path-mean weight in that window.",
        "Redistribution of transverse spin intensity.",
        kq_path="Arc-length weighted path including X (corundum uses primitive r.l.u.).",
        energy_window_ev=(0.0, 0.5),
        normalization="Same transverse S(q,omega), spin normalization and positive path mean.",
    )

    corr = partial(
        add,
        category="correlated_many_body",
        cost_level="L2",
        normalization="Same TM 3d / ligand p basis, active electron count and double-counting convention.",
        required_inputs=("charge-transfer cluster Hamiltonian", "local basis and filling"),
        applicability_domain="Matched metal–ligand subspaces and interaction convention.",
        convergence_threshold="Retain the specified charge sectors and ground-state residual below 1e-8 eV.",
    )
    corr(
        "corr_u_dd_ev",
        "eV",
        "Spherical mean direct d-shell repulsion in the cluster interaction convention.",
        "Effective local d–d interaction in the correlated model.",
    )
    corr(
        "corr_jh_ev",
        "eV",
        "Mean intra-atomic Hund exchange in the declared cluster interaction convention.",
        "Energetic preference for aligned local spins.",
    )
    corr(
        "corr_delta_ct_ev",
        "eV",
        "Unhybridized configuration energy E(d^(n+1)L) minus E(d^n).",
        "Model cost of transferring a ligand electron to the metal.",
    )
    cluster_inputs = ("corr_u_dd_ev", "corr_jh_ev", "corr_delta_ct_ev")
    corr(
        "corr_ligand_hole_nl",
        "hole/cluster",
        "Ground-state expectation of total holes in the active ligand subspace.",
        "Ligand-hole admixture.",
        required_inputs=("converged cluster state", "ligand-hole number operator"),
        dependencies=cluster_inputs,
    )
    corr(
        "corr_metal_dhole_nd",
        "hole/cluster",
        "Ground-state expectation of total holes in the active metal d subspace.",
        "Metal d-hole population.",
        required_inputs=("converged cluster state", "metal d-hole number operator"),
        dependencies=cluster_inputs,
    )
    corr(
        "corr_covalency_ratio",
        "1",
        "Ligand-hole fraction nL/(nL+nd) in the active cluster.",
        "Partition of holes between ligand and metal.",
        dependencies=("corr_ligand_hole_nl", "corr_metal_dhole_nd"),
        required_inputs=(),
        normalization="Same cluster, positive total hole count.",
    )

    rixs = partial(
        add,
        category="rixs_spectroscopy",
        cost_level="L2",
        normalization="Intrinsic L3 pole weights at the aligned edge for pi incidence, summing outgoing pi and sigma.",
        dependencies=cluster_inputs,
        required_inputs=("intrinsic RIXS loss spectrum", "L3 edge, geometry, resolution and resonance"),
        applicability_domain="Matched edge and geometry with identifiable dd and CT windows.",
        convergence_threshold="On grid refinement peak shifts below 0.01 eV and fractional area shifts below 0.01.",
        kq_path="local L3 response at fixed experimental geometry",
    )
    dd, ct = (0.15, 3.0), (3.0, 8.0)
    total_area = "Divide window area by inelastic area in [0.15,8] eV. Assign the 3 eV boundary to CT."
    rixs(
        "rixs_dd_peak_ev",
        "eV",
        "Energy loss at maximal dd-band intensity in [0.15,3) eV.",
        "Dominant local orbital-excitation energy.",
        energy_window_ev=dd,
    )
    rixs(
        "rixs_dd_weight_frac",
        "1",
        "Fractional area of the dd loss window.",
        "Relative dd spectral weight.",
        energy_window_ev=dd,
        normalization=total_area,
    )
    rixs(
        "rixs_ct_onset_ev",
        "eV",
        "First loss with CT intensity at least 5% of its window maximum.",
        "Operational charge-transfer spectral onset.",
        energy_window_ev=ct,
    )
    rixs(
        "rixs_ct_weight_frac",
        "1",
        "Fractional area of the CT loss window.",
        "Relative charge-transfer spectral weight.",
        energy_window_ev=ct,
        normalization=total_area,
    )
    rixs(
        "rixs_dd_to_ct_weight_ratio",
        "1",
        "Integrated dd weight divided by integrated CT weight.",
        "Relative excitation-channel strength.",
        dependencies=("rixs_dd_weight_frac", "rixs_ct_weight_frac"),
        required_inputs=(),
        normalization="Common edge, geometry and positive CT area.",
    )
    rixs(
        "rixs_pol_dichroism_ratio",
        "1",
        "Integrated (I_pi-I_sigma)/(I_pi+I_sigma) in the dd window.",
        "Linear polarization selectivity.",
        energy_window_ev=dd,
        required_inputs=("matched pi/sigma incident spectra", "common outgoing polarization sum"),
        normalization="Same sample and geometry, common intensity scale and positive total weight.",
    )
    rixs(
        "rixs_dd_first_moment_ev",
        "eV",
        "First energy moment of intensity in the dd window divided by its area.",
        "Centroid of the orbital excitation band.",
        energy_window_ev=dd,
    )

    xas = partial(
        add,
        dependencies=cluster_inputs,
        category="other_spectroscopy",
        cost_level="L2",
        normalization="Same L3 edge, E0 alignment, background subtraction and dipole polarization.",
        required_inputs=("L3 absorption spectrum", "edge reference E0 and background"),
        applicability_domain="Resolved L3 manifold and declared energy origin.",
        convergence_threshold="Grid refinement shifts centroid below 0.01 eV and area fraction below 0.01.",
    )
    xas(
        "spec_xas_l3_centroid_ev",
        "eV",
        "Intensity-weighted mean E-E0 over the L3 window.",
        "Center of the unoccupied L3 excitation distribution.",
        energy_window_ev=(-2, 10),
    )
    xas(
        "spec_xas_satellite_frac",
        "1",
        "Satellite area at 3–10 eV above E0 divided by L3 area from -2 to 10 eV.",
        "High-energy satellite weight.",
        energy_window_ev=(3, 10),
    )
    add(
        "spec_ins_zb_kinematic_ratio",
        "1",
        "Neutron k_f/k_i = sqrt(1-E_zb/E_i) at positive energy loss.",
        "Kinematic intensity prefactor for the zone-boundary mode.",
        category="other_spectroscopy",
        cost_level="L2",
        dependencies=("mag_zb_magnon_mev",),
        required_inputs=("FP1 comparison incident neutron energy of 500 meV",),
        kq_path="(1/2,0,0) structural r.l.u.",
        normalization="Use the same meV scale for transfer and incident energy.",
        applicability_domain="Accessible scattering geometry and E_i greater than or equal to E_zb.",
        convergence_threshold="Use resolved incident energy and converged zone-boundary mode.",
    )

    add(
        "lat_gamma_min_optical_cm1",
        "cm^-1",
        "Lowest signed optical frequency of the archived Gamma mode set.",
        "Zone-center optical stability for the sampled branches.",
        category="lattice_epc",
        cost_level="L1",
        data_origin_kind="reused_archived",
        status="verified",
        kq_path="Gamma",
        required_inputs=("S2 phonon frequencies", "acoustic/optical assignment and displacement subspace"),
        normalization="Remove translational modes and retain the archive's signed-frequency convention.",
        applicability_domain="Matching S2 cell and pressure. La3Ni2O7 samples c-axis displacements only.",
        convergence_threshold="Reproduce the S2 minimum within 0.01 cm^-1 and record the sampled subspace.",
    )
    epc = partial(
        add,
        category="lattice_epc",
        cost_level="L3",
        data_origin_kind="planned_external",
        status="planned",
        required_inputs=("converged electron-phonon matrix elements", "alpha2F on a positive frequency mesh"),
        applicability_domain="Dynamically stable metallic phase in a phonon-mediated model.",
        normalization="Fermi-surface averaged Eliashberg function in one declared frequency convention.",
        convergence_threshold="Require changes below 5% on electron and phonon mesh refinement.",
    )
    epc(
        "epc_lambda_ep",
        "1",
        "Twice the integral of alpha2F(omega)/omega over positive phonon frequencies.",
        "Mass-enhancement coupling to phonons.",
    )
    epc(
        "epc_omega_log_k",
        "K",
        "Exponentiated logarithmic phonon-energy mean weighted by 2 alpha2F/(lambda omega), expressed in kelvin.",
        "Logarithmic phonon energy scale.",
        dependencies=("epc_lambda_ep",),
    )
    pair = partial(
        add,
        category="finite_temp_pairing",
        cost_level="L3",
        status="planned",
        data_origin_kind="planned_external",
        temperature_k=300.0,
        normalization="Fixed absolute 300 K, per-site unit-norm form factor in a documented basis.",
        required_inputs=("finite-temperature two-particle solver", "lattice or cluster Hamiltonian"),
        applicability_domain="Converged normal-state two-particle calculation in a matched sector.",
        convergence_threshold="Require size and Matsubara-cutoff refinement changes below 5%.",
    )
    pair(
        "pair_chi_dwave_300k",
        "eV^-1",
        "Imaginary-time integral of the connected d-wave pair correlation per site at 300 K.",
        "Finite-temperature d-wave pairing response.",
    )
    pair(
        "pair_lambda_leading_300k",
        "1",
        "Leading eigenvalue of the linearized particle-particle kernel at 300 K.",
        "Strength of the leading pairing instability at the comparison temperature.",
    )

    def ratio(uid, definition, meaning, level, numerator, denominator, baseline=None):
        add(
            uid,
            "1",
            definition,
            meaning,
            category="dimensionless",
            cost_level=level,
            dependencies=(numerator, denominator),
            normalization="Use matched conditions, units and a resolved nonzero denominator.",
            applicability_domain="Both inputs apply to the same active subspace and condition.",
            convergence_threshold="Propagate input uncertainties and reject a denominator indistinguishable from zero.",
            baseline_literature_ref=baseline,
        )

    ratio(
        "dim_u_over_w",
        "Cluster U_dd divided by active d-band bandwidth W.",
        "Local correlation strength.",
        "L2",
        "corr_u_dd_ev",
        "elec_d_bandwidth_ev",
    )
    ratio(
        "dim_delta_ct_over_u",
        "Model charge-transfer energy divided by cluster U_dd.",
        "Competition of charge-transfer and local repulsion scales.",
        "L2",
        "corr_delta_ct_ev",
        "corr_u_dd_ev",
    )
    ratio(
        "dim_abs_t2_over_t1",
        "Absolute ratio of diagonal to nearest-neighbor hopping |t2/t1|.",
        "Unbounded literature hopping-range proxy.",
        "L1",
        "elec_t2_ev",
        "elec_t1_ev",
        "pavarini_prl_2001",
    )
    ratio(
        "dim_j1_over_abs_t1",
        "J1 in meV divided by (1000 times |t1| in eV).",
        "Spin exchange relative to hopping.",
        "L1",
        "mag_j1_mev",
        "elec_t1_ev",
    )
    return registry
