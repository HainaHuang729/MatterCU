"""Forward quantum RIXS spectroscopy pipeline bridging local Kramers-Heisenberg operators and collective spin dynamics."""

from nickelsim.rixs.atomic import (
    AtomicRIXSModel,
    angular_momentum_d,
    angular_momentum_p,
    dipole_transition_dp,
    spin_matrices_half,
)
from nickelsim.rixs.edrixs_interface import (
    HAS_EDRIXS,
    EDRIXSConfig,
    EDRIXSResult,
    build_edrixs_hopping_matrix,
    edrixs_config_from_atomic_model,
    edrixs_config_from_wannier,
    export_edrixs_inputs,
    parse_edrixs_output,
    run_edrixs_spectrum,
)
from nickelsim.rixs.operator import ScatteringOperator, direct_cluster_kramers_heisenberg_rixs
from nickelsim.rixs.response import (
    CollectiveResponse,
    contract_rixs_response,
    sunny_export_julia_template,
)
from nickelsim.rixs.schemas import (
    SCHEMA_VERSION,
    CollectiveResponseTensor,
    LocalBasisSpec,
    RIXSSpectrum,
    ScatteringAmplitudeTensor,
    UnsupportedOperatorChannelError,
)
from nickelsim.rixs.sensitivity import (
    SensitivityResult,
    compare_ab_initio_vs_fitted,
    quantify_rixs_sensitivity,
)
from nickelsim.rixs.spectrometer import (
    HBAR_C_EV_ANG,
    RIXSGeometry,
    VirtualSpectrometer,
    geometry_for_inplane_q,
)

__all__ = [
    "SCHEMA_VERSION",
    "HBAR_C_EV_ANG",
    "LocalBasisSpec",
    "ScatteringAmplitudeTensor",
    "CollectiveResponseTensor",
    "RIXSSpectrum",
    "UnsupportedOperatorChannelError",
    "dipole_transition_dp",
    "angular_momentum_p",
    "angular_momentum_d",
    "spin_matrices_half",
    "AtomicRIXSModel",
    "ScatteringOperator",
    "direct_cluster_kramers_heisenberg_rixs",
    "CollectiveResponse",
    "contract_rixs_response",
    "sunny_export_julia_template",
    "RIXSGeometry",
    "geometry_for_inplane_q",
    "VirtualSpectrometer",
    "SensitivityResult",
    "quantify_rixs_sensitivity",
    "compare_ab_initio_vs_fitted",
    "HAS_EDRIXS",
    "EDRIXSConfig",
    "EDRIXSResult",
    "build_edrixs_hopping_matrix",
    "edrixs_config_from_atomic_model",
    "edrixs_config_from_wannier",
    "export_edrixs_inputs",
    "parse_edrixs_output",
    "run_edrixs_spectrum",
]
