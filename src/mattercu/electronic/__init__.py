"""Module B: Electronic Structure, DFT/Wannier90/TB2J/Phonopy Interfaces, and Coupling Workflows."""

from __future__ import annotations

from typing import Any

from mattercu.electronic.abinitio_params import (
    ATOMIC_CORE_REFERENCE_TABLE,
    AbInitioCacheManifest,
    AtomicEdgeReference,
    assemble_ab_initio_rixs_parameters,
    audit_ndnio2_chpc_archive,
    decode_complex_matrix,
    extract_dp_cluster_parameters_from_wannier,
    generate_qe_hp_input,
    get_atomic_edge_reference,
    parse_crpa_uj,
    parse_qe_hp_output,
)
from mattercu.electronic.coupling import (
    AbInitioCouplingTable,
    BirchMurnaghanEOS,
    HarrisonSuperexchangeModel,
    PressureStrainWorkflow,
    apply_epitaxial_biaxial_strain,
    bond_geometry_with_bridging_oxygen,
)
from mattercu.electronic.downfolding import (
    HamiltonianBuilder,
    MissingMicroscopicParameterError,
    ModelDownfolding,
)
from mattercu.electronic.phonon_coupling import project_core_force_difference
from mattercu.electronic.phonopy_io import (
    EV_A2_AMU_TO_THZ,
    HAS_PHONOPY,
    THZ_TO_MEV,
    PhononBandResult,
    PhononStabilityReport,
    compute_harmonic_phonons_from_force_constants,
    generate_phonopy_supercell_inputs,
    parse_phonopy_band_yaml,
    parse_phonopy_thermal_yaml,
)
from mattercu.electronic.qe import (
    generate_pw2wannier90_input,
    generate_qe_dynmat_input,
    generate_qe_nscf_input,
    generate_qe_ph_input,
    generate_qe_scf_input,
    generate_qe_vc_relax_input,
    parse_qe_dynmat_output,
    parse_qe_ph_output,
    parse_qe_scf_output,
    parse_qe_vc_relax_output,
    run_qe_scf,
)
from mattercu.electronic.tb2j import (
    TB2JBond,
    TB2JData,
    parse_tb2j_exchange,
    tb2j_to_mattercu_matrix,
    tb2j_to_nickelsim_matrix,
)
from mattercu.electronic.wannier90 import (
    Wannier90Hamiltonian,
    generate_wannier90_win,
    parse_wannier90_hr,
    write_wannier90_hr,
)
from mattercu.electronic.workflow import (
    AbInitioPipeline,
    AbInitioWorkflowConfig,
    AbInitioWorkflowResult,
    SlurmConfig,
)


def import_tb2j_exchange(*args: Any, **kwargs: Any) -> TB2JData:
    """Alias for `parse_tb2j_exchange`."""
    return parse_tb2j_exchange(*args, **kwargs)


def __getattr__(name: str) -> Any:
    if name == "run_edrixs_spectrum":
        from mattercu.rixs.edrixs_interface import run_edrixs_spectrum

        globals()[name] = run_edrixs_spectrum
        return run_edrixs_spectrum
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = [
    "Wannier90Hamiltonian",
    "parse_wannier90_hr",
    "write_wannier90_hr",
    "generate_wannier90_win",
    "TB2JBond",
    "TB2JData",
    "parse_tb2j_exchange",
    "import_tb2j_exchange",
    "tb2j_to_mattercu_matrix",
    "tb2j_to_nickelsim_matrix",
    "generate_qe_scf_input",
    "generate_qe_vc_relax_input",
    "generate_qe_nscf_input",
    "generate_pw2wannier90_input",
    "generate_qe_ph_input",
    "generate_qe_dynmat_input",
    "parse_qe_scf_output",
    "parse_qe_vc_relax_output",
    "parse_qe_ph_output",
    "parse_qe_dynmat_output",
    "run_qe_scf",
    "HAS_PHONOPY",
    "THZ_TO_MEV",
    "EV_A2_AMU_TO_THZ",
    "PhononStabilityReport",
    "PhononBandResult",
    "project_core_force_difference",
    "generate_phonopy_supercell_inputs",
    "compute_harmonic_phonons_from_force_constants",
    "parse_phonopy_band_yaml",
    "parse_phonopy_thermal_yaml",
    "SlurmConfig",
    "AbInitioWorkflowConfig",
    "AbInitioWorkflowResult",
    "AbInitioPipeline",
    "BirchMurnaghanEOS",
    "apply_epitaxial_biaxial_strain",
    "bond_geometry_with_bridging_oxygen",
    "AbInitioCouplingTable",
    "HarrisonSuperexchangeModel",
    "PressureStrainWorkflow",
    "MissingMicroscopicParameterError",
    "ModelDownfolding",
    "HamiltonianBuilder",
    "run_edrixs_spectrum",
    "ATOMIC_CORE_REFERENCE_TABLE",
    "AtomicEdgeReference",
    "AbInitioCacheManifest",
    "get_atomic_edge_reference",
    "generate_qe_hp_input",
    "parse_qe_hp_output",
    "parse_crpa_uj",
    "decode_complex_matrix",
    "extract_dp_cluster_parameters_from_wannier",
    "assemble_ab_initio_rixs_parameters",
    "audit_ndnio2_chpc_archive",
]
