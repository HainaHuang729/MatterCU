"""SC0 pilot conditions, source fingerprints and preregistered parent-grouped evaluation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import json
from pathlib import Path
import sysconfig
from typing import Any

from mattercu.contracts.hashing import file_hash
from mattercu.contracts.records import SplitLeakageError
from mattercu.contracts.sc import (
    DatasetSourceManifest,
    FrozenSplitProtocol,
    MaterialConditionRecord,
    TcMeasurement,
)
from mattercu.sc.audit import external_database_audit_matrix


_ROOT = Path(__file__).resolve().parents[3]
_SOURCE_REVISION = "30e5cb5b87ce0ec24349f60c5f9878f5b43f7003"
_BLOB_URL = f"https://github.com/HainaHuang729/MatterCU/blob/{_SOURCE_REVISION}/"

# Expected bytes are pinned independently of the directory being verified.
_CIFS = {
    "EuAl4": "7fdcfb5c417b688ddeb1ac09c1e5f36788658c97221f455e5bba020dc3c248a6",
    "La2CuO4": "9aa07e63418b2ffee3cb9b04d5bd5d79b357b27f0d9f18c643486b95fbf1c62b",
    "La3Ni2O7": "43e44ff88b5bb61473f5060707a1fb68d64a2d9df1697d04e20ff6f898093725",
    "La3Ni2O7_I4mmm_prim": "8329b7938379bf8a117eb8781d246895576875d8464f025a7034268531082653",
    "La4Ni3O10": "d2883d880d419a809d892d9948415f2be7922b5c844555e361ec1f32337ac8a4",
    "NdNiO2": "04bd89bc6c606735e6c3517ada2b7c53aa78ed7dc4d145a121618509cda4d5de",
    "PrNiO2": "97f7abfdad3de54d09f2b0958b031f577a1d758a32283670d1be49c296687204",
    "SLCO": "d4748eb5b230f86b28d795f28e707ebab9648bc4d00afd1a74c59a4ac030a6a7",
    "SmNiO2": "e3e3f9b81e9be42c2de5bf24dd8c22a89409a295e4dee80ec0fc88a4bf3b2d9a",
    "SrCuO2": "8f423af157e757fe9b8c7c85a0e01e10ac9271bacce1678529c19b778a9bdfad",
    "alpha_Fe2O3": "1e360d667c2f6ca2b3113436bd93f2f419e8aa42a09d1552240d4921c4548a17",
}

_ARCHIVES = {
    "data/electronic/ndnio2_tb2j_exchange.out": "06b8403683dc3dfdee22ced2abb923432f2288a1c156524e9350d265e9adafbb",
    "data/electronic/ndnio2_wannier90_hr.dat": "113d1cbd6aa92cdaff3d3dab2e21805fa145d07739b71123bb23a6106722992d",
    "benchmarks/results/abinitio_s2_closure_summary.json": "02c4f05cfda05e149d27159fecb237c6d57cdc93d6aee397bd7ca1e342111437",
    "benchmarks/results/abinitio_ndnio2_chpc_summary.json": "516d23562a6e9808da81174f1e141eaf5fec479aee0e383a0ed4861fcf28e2f9",
    "benchmarks/results/abinitio_la3ni2o7_phy_summary.json": "3ce97c0c7daf5156ffb86b1384bac153cb317a443b04c42067f7a793cf4679ac",
    "benchmarks/results/abinitio_srcuo2_phy_summary.json": "a10186d3bbfca20d064322387d3f83594484d7272cdc270044e7b351aa455e0e",
    "benchmarks/results/s8_materials_discovery_summary.json": "7c2b9ee675970bdf7aa33bab578facb506b38cb2a745321e3a5241094ff781db",
}

# Primary experimental context. Exact pilot criteria, adopted uncertainties and floors
# are attributed separately to the supplied v1 curation.
_PAPERS = {
    "lsco_transport": (
        "H. Takagi et al., Superconductor-to-nonsuperconductor transition in "
        "(La1-xSrx)2CuO4 as investigated by transport and magnetic measurements, "
        "Phys. Rev. B 40, 2254 (1989).",
        "https://link.aps.org/abstract/10.1103/PhysRevB.40.2254",
    ),
    "slco_synthesis": (
        "C. U. Jung et al., Synthesis and characterization of the infinite-layer "
        "superconductor Sr0.9La0.1CuO2.",
        "https://arxiv.org/abs/cond-mat/0010304",
    ),
    "nd_film_li": (
        "D. Li et al., Superconductivity in an infinite-layer nickelate, Nature 572, " "624–627 (2019).",
        "https://www.nature.com/articles/s41586-019-1496-5",
    ),
    "pr_film_osada": (
        "M. Osada et al., A superconducting praseodymium nickelate with infinite layer "
        "structure, Nano Letters 20, 5735–5740 (2020).",
        "https://arxiv.org/abs/2006.13369",
    ),
    "bilayer_sun": (
        "H. Sun et al., Signatures of superconductivity near 80 K in a nickelate under high "
        "pressure, Nature 621, 493–498 (2023).",
        "https://www.nature.com/articles/s41586-023-06408-7",
    ),
    "trilayer_zhu": (
        "Y. Zhu et al., Superconductivity in pressurized trilayer La4Ni3O10−δ single "
        "crystals, Nature 631, 531–536 (2024).",
        "https://www.nature.com/articles/s41586-024-07553-3",
    ),
}
_PUBLIC_DATABASES = {
    "supercon_stanev2018": "supercon_stanev2018",
    "3dsc": "3dsc_mp",
    "materials_project": "materials_project",
    "jarvis_dft_epc": "jarvis_dft_epc",
    "materials_cloud_epc": "materials_cloud_epc",
}


def _bundled_path(relative: str, root: Path | None) -> Path:
    if root is None and not (_ROOT / "src/mattercu").is_dir():
        section = "structures" if relative.startswith("data/structures/") else "spectral"
        root = Path(sysconfig.get_path("data")) / "share/mattercu" / section
        relative = Path(relative).name
    base = _ROOT if root is None else Path(root)
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("Bundled path escapes the artifact root")
    return path


def _cif_reference(path: Path) -> str:
    # Verification must still be able to report a missing or damaged input.
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("# reference:"):
                    return line.partition(":")[2].strip()
                if line.startswith("data_"):
                    break
    except (OSError, UnicodeError):
        pass
    return f"MatterCU v0.6.0 structural preset {path.name}."


def default_source_manifests(root: Path | None = None) -> tuple[DatasetSourceManifest, ...]:
    """Read the repository CIF citations and return the v1 expected hashes and metadata."""
    manifests = []
    for stem, digest in _CIFS.items():
        path = f"data/structures/{stem}.cif"
        manifests.append(
            DatasetSourceManifest(
                f"cif_{stem.lower()}",
                stem + " structural cell",
                _cif_reference(_bundled_path(path, root)),
                "",
                _BLOB_URL + path,
                _SOURCE_REVISION,
                "BSD-3-Clause",
                True,
                "bundled_cif",
                path,
                digest,
                "Repository structural representation. Check the composition, phase and sample-specific proxy note.",
            )
        )
    for path, digest in _ARCHIVES.items():
        name = Path(path).stem
        citation = {
            "ndnio2_wannier90_hr": "MatterCU NdNiO2 five-orbital benchmark based on Botana and Norman, "
            "Phys. Rev. X 10, 011024 (2020).",
            "ndnio2_tb2j_exchange": "MatterCU NdNiO2 TB2J-convention exchange benchmark, file header and bond table.",
        }.get(name, f"MatterCU v0.6.0 archived calculation report, {name}.")
        manifests.append(
            DatasetSourceManifest(
                name,
                Path(path).name,
                citation,
                "",
                _BLOB_URL + path,
                _SOURCE_REVISION,
                "BSD-3-Clause",
                True,
                "bundled_summary",
                path,
                digest,
                "Microscopic benchmark or calculation archive. Match model and cell before reuse.",
            )
        )
    for entry in external_database_audit_matrix():
        if entry.database_id in _PUBLIC_DATABASES:
            manifests.append(
                DatasetSourceManifest(
                    _PUBLIC_DATABASES[entry.database_id],
                    entry.name,
                    entry.citation,
                    entry.doi,
                    entry.download_url,
                    entry.version,
                    entry.license_spdx,
                    entry.license_spdx == "CC-BY-4.0",
                    "public_metadata_only",
                    structure_experiment_match_note=entry.known_gaps_and_caveats[0],
                )
            )
    manifests.append(
        DatasetSourceManifest(
            "sc0_pilot_curation",
            "SC0 pilot label register",
            "MatterCU-SC Milestone 1 Slice SC-A, pilot_condition_dataset, specified conditions 1–16.",
            "",
            "",
            "v1",
            "NOASSERTION",
            False,
            "public_metadata_only",
            structure_experiment_match_note="Source of the nominal condition coordinates, "
            "representative transition criteria, uncertainties and censoring floors. Raw sample traces are unavailable here.",
        )
    )
    for source_id, (citation, url) in _PAPERS.items():
        manifests.append(
            DatasetSourceManifest(
                source_id,
                citation.partition(",")[0],
                citation,
                "",
                url,
                "Published experimental study",
                "NOASSERTION",
                False,
                "public_metadata_only",
                structure_experiment_match_note="Primary experimental context for the indicated composition and treatment.",
            )
        )
    return tuple(manifests)


def _verify_file(source: DatasetSourceManifest, root: Path | None) -> str:
    if not source.local_path or not source.sha256:
        raise ValueError("A local artifact requires its path and expected SHA-256")
    if source.access_mode.startswith("bundled_"):
        path = _bundled_path(source.local_path, root)
    else:
        path = (_ROOT if root is None else Path(root)) / source.local_path
    digest = file_hash(path)
    if digest != source.sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {source.local_path}: {digest}")
    return digest


def verify_source_manifests(
    manifests: Iterable[DatasetSourceManifest], root: Path | None = None
) -> dict[str, Any]:
    """Hash local files, report each failure, and leave metadata-only sources offline."""
    verified, errors, metadata_only = {}, {}, []
    seen = set()
    for manifest in manifests:
        uid = manifest.source_id
        if uid in seen:
            errors[uid] = "Duplicate source_id"
        elif manifest.access_mode == "public_metadata_only":
            metadata_only.append(uid)
        else:
            try:
                verified[uid] = _verify_file(manifest, root)
            except (OSError, ValueError) as exc:
                errors[uid] = str(exc)
        seen.add(uid)
    return dict(all_verified=not errors, verified_files=verified, metadata_only=metadata_only, errors=errors)


def import_external_manifest(path: Path) -> DatasetSourceManifest:
    """Validate metadata and any referenced bytes in place. Relative paths are manifest-relative."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Expected one source manifest JSON object")
    try:
        manifest = DatasetSourceManifest(**payload)
    except TypeError as exc:
        raise ValueError(f"Invalid external source manifest fields: {exc}") from exc
    if manifest.access_mode != "public_metadata_only":
        _verify_file(manifest, path.parent)
    return manifest


def _censored(floor: float) -> TcMeasurement:
    return TcMeasurement(
        "no_sc_observed",
        tc_definition="upper_bound_censored",
        measurement_floor_k=floor,
        notes="SC0 v1 censoring floor for this specimen class. The primary low-temperature "
        "trace and its detection limit are not bundled.",
    )


def _transition(value, uncertainty, criterion, method="resistivity", *, optimal=False):
    return TcMeasurement(
        "measured_sc",
        value,
        criterion,
        uncertainty,
        method,
        is_optimal_doping_tc_max=optimal,
        notes="Representative SC0 v1 transition and adopted uncertainty at the stated "
        "nominal condition. The cited study supplies the experimental context.",
    )


def _condition(
    uid,
    family,
    parent,
    phase,
    layers,
    form,
    treatment,
    order,
    tc,
    *,
    cif=None,
    formula=None,
    doping=0.0,
    doping_type="nominally unsubstituted",
    oxygen=None,
    pressure=0.0,
    strain=0.0,
    stoich="Nominal parent composition.",
    proxy="",
    paper=None,
    experimental=True,
):
    stem = cif or parent
    sources = [f"cif_{stem.lower()}", "sc0_pilot_curation"]
    if paper:
        sources.append(paper)
    return MaterialConditionRecord(
        condition_id=uid,
        material_family=family,
        parent_compound=parent,
        formula=formula or parent,
        stoichiometry_note=stoich,
        structure_ref=f"data/structures/{stem}.cif",
        actual_phase=phase,
        n_layers=layers,
        doping_level=doping,
        doping_type=doping_type,
        oxygen_content=oxygen,
        pressure_gpa=pressure,
        epitaxial_strain_pct=strain,
        sample_form=form,
        sample_treatment=treatment,
        magnetic_or_structural_phase=order,
        tc=tc,
        source_ids=tuple(sources),
        is_experimental_condition=experimental,
        proxy_structure_note=proxy,
    )


def pilot_condition_dataset() -> tuple[MaterialConditionRecord, ...]:
    """The 16 specified rows. Oxygen counts, when given, are nominal formula-unit counts."""
    il = "P4/mmm (infinite layer)"
    film_proxy = (
        "Parent average cell. Sr substitution and the SrTiO3 (STO) epitaxial constraint require "
        "a film-specific structure. Strain 0 is the reference setting; mismatch is unquantified."
    )
    bilayer = "La3Ni2O7"
    trilayer = "La4Ni3O10"
    return (
        _condition(
            "la2cuo4_parent_0gpa",
            "cuprate",
            "La2CuO4",
            "Bmab (low-temperature orthorhombic)",
            1,
            "single_crystal",
            "Undoped bulk reference",
            "antiferromagnetic parent",
            _censored(4.2),
            oxygen=4,
            proxy="Idealized tetragonal metric omits the orthorhombic octahedral tilts.",
        ),
        _condition(
            "lsco_opt_x015_0gpa",
            "cuprate",
            "La2CuO4",
            "K2NiF4-type layered cuprate",
            1,
            "single_crystal",
            "Sr-substituted bulk crystal",
            "optimally hole-doped layered phase",
            _transition(38, 1, "midpoint", optimal=True),
            formula="La1.85Sr0.15CuO4",
            doping=0.15,
            doping_type="Sr substitution (holes per Cu, nominal)",
            oxygen=4,
            stoich="Nominal x=0.15.",
            proxy="La2CuO4.cif supplies the parent crystal frame without Sr disorder.",
            paper="lsco_transport",
        ),
        _condition(
            "srcuo2_parent_0gpa",
            "cuprate",
            "SrCuO2",
            il,
            1,
            "polycrystal",
            "Infinite-layer bulk parent at ambient measurement pressure",
            "CuO2 square planes",
            _censored(4.2),
            oxygen=2,
            stoich="Infinite-layer polymorph, distinct from chain SrCuO2.",
        ),
        _condition(
            "slco_x010_0gpa",
            "cuprate",
            "SrCuO2",
            il,
            1,
            "polycrystal",
            "High-pressure synthesized, measured at ambient pressure",
            "electron-doped infinite layer",
            _transition(43, 1.5, "onset", "magnetic susceptibility"),
            cif="SLCO",
            formula="Sr0.9La0.1CuO2",
            doping=0.10,
            doping_type="La substitution (electrons per Cu, nominal)",
            oxygen=2,
            stoich="SLCO.cif represents nominal x=0.10. The ordered Sr3LaCu4O8 supercell has x=0.25.",
            proxy="Average P4/mmm cell lists an Sr site without explicit partial La occupancy.",
            paper="slco_synthesis",
        ),
        _condition(
            "ndnio2_parent_0gpa",
            "nickelate",
            "NdNiO2",
            il,
            1,
            "polycrystal",
            "Reduced bulk parent reference",
            "infinite-layer parent",
            _censored(2),
            stoich="Undoped reduced bulk control, distinct from epitaxial films.",
        ),
        _condition(
            "nd08sr02nio2_film_0gpa",
            "nickelate",
            "NdNiO2",
            il,
            1,
            "thin_film",
            "Topotactic reduction of epitaxial Sr-doped precursor on STO",
            "reduced epitaxial infinite layer",
            _transition(11, 3, "midpoint"),
            formula="Nd0.8Sr0.2NiO2",
            doping=0.2,
            doping_type="Sr substitution (holes per Ni, nominal)",
            stoich="Nominal x=0.20 film.",
            proxy=film_proxy,
            paper="nd_film_li",
        ),
        _condition(
            "prnio2_parent_0gpa",
            "nickelate",
            "PrNiO2",
            il,
            1,
            "polycrystal",
            "Reduced bulk parent reference",
            "infinite-layer parent",
            _censored(2),
        ),
        _condition(
            "pr08sr02nio2_film_0gpa",
            "nickelate",
            "PrNiO2",
            il,
            1,
            "thin_film",
            "Topotactic reduction of epitaxial Sr-doped precursor on STO",
            "reduced epitaxial infinite layer",
            _transition(10, 2.5, "midpoint"),
            formula="Pr0.8Sr0.2NiO2",
            doping=0.2,
            doping_type="Sr substitution (holes per Ni, nominal)",
            stoich="Nominal x=0.20 film.",
            proxy=film_proxy,
            paper="pr_film_osada",
        ),
        _condition(
            "smnio2_parent_0gpa",
            "nickelate",
            "SmNiO2",
            il,
            1,
            "thin_film",
            "Undoped reduced parent reference",
            "nominal infinite-layer parent",
            _censored(2),
            stoich="Only the undoped Sm parent is in this pilot.",
            proxy="Ideal parent cell. Residual oxygen and substrate mismatch are unquantified.",
        ),
        _condition(
            "la3ni2o7_amam_0gpa",
            "nickelate",
            bilayer,
            "Amam (pseudo-tetragonal proxy cell)",
            2,
            "single_crystal",
            "Ambient-pressure bulk bilayer",
            "orthorhombic tilted bilayer",
            _censored(1.8),
            proxy="The high-symmetry repository cell omits Amam tilts and sample oxygen disorder.",
            paper="bilayer_sun",
        ),
        _condition(
            "la3ni2o7_fmmm_i4mmm_20gpa",
            "nickelate",
            bilayer,
            "Fmmm/I4/mmm",
            2,
            "single_crystal",
            "Diamond-anvil compression of bulk bilayer",
            "high-pressure bilayer",
            _transition(80, 3, "onset"),
            cif="La3Ni2O7_I4mmm_prim",
            pressure=20,
            proxy="Symmetric I4/mmm primitive representation. "
            "The phase assignment and lattice metric depend on the specimen and pressure.",
            paper="bilayer_sun",
        ),
        _condition(
            "la4ni3o10_ambient_0gpa",
            "nickelate",
            trilayer,
            "P21/a (high-symmetry trilayer proxy cell)",
            3,
            "single_crystal",
            "Ambient-pressure bulk trilayer",
            "monoclinic trilayer",
            _censored(2),
            proxy="The average trilayer cell omits the ambient monoclinic distortions.",
            paper="trilayer_zhu",
        ),
        _condition(
            "la4ni3o10_hp_69gpa",
            "nickelate",
            trilayer,
            "I4/mmm (high-pressure trilayer)",
            3,
            "single_crystal",
            "Diamond-anvil compression of bulk trilayer",
            "compressed trilayer",
            _transition(30, 2, "onset"),
            pressure=69,
            stoich="Nominal La4Ni3O10; sample delta is unresolved.",
            proxy="Shared high-symmetry trilayer cell lacks a refinement at 69 GPa.",
            paper="trilayer_zhu",
        ),
        _condition(
            "alpha_fe2o3_control_0gpa",
            "altermagnet_control",
            "alpha-Fe2O3",
            "R-3c (corundum)",
            None,
            "single_crystal",
            "Ambient bulk hematite",
            "antiferromagnetic hematite",
            _censored(4.2),
            formula="Fe2O3",
            cif="alpha_Fe2O3",
            oxygen=3,
        ),
        _condition(
            "eual4_cdw_control_0gpa",
            "intermetallic_cdw_control",
            "EuAl4",
            "BaAl4-type tetragonal parent",
            None,
            "single_crystal",
            "Ambient bulk intermetallic",
            "charge-density-wave and magnetic order",
            _censored(1.8),
            oxygen=0,
            proxy="Average parent cell omits the low-temperature CDW modulation.",
        ),
        _condition(
            "srcuo2_virtual_strain_m1pct",
            "cuprate",
            "SrCuO2",
            il,
            1,
            "computational_cell",
            "Virtual biaxial compression by 1 percent",
            "imposed strain on the parent frame",
            TcMeasurement("unknown", notes="Virtual strain scan must never become an experimental Tc label."),
            strain=-1,
            oxygen=2,
            experimental=False,
            proxy="Reference geometry before imposed strain.",
        ),
    )


_DISCOVERY_PARENTS = frozenset(("La2CuO4", "NdNiO2", "SmNiO2", "La3Ni2O7", "alpha-Fe2O3"))
_HOLDOUT_PARENTS = frozenset(("SrCuO2", "PrNiO2", "La4Ni3O10", "EuAl4"))
_PILOT_ID = "mattercu_sc0_pilot_v1"
_PILOT_DIGEST = "017d5dd9b45149465d4cdd1e6f8d5bf28cb4834575b0219acfdb734aa98a38b0"
_RULES = (
    "Freeze all phases, treatments, pressures and compositions of each parent on the same side.",
    "Use only experimental conditions in discovery, validation and independent holdout.",
    "Within each discovery family leave one whole parent out. A singleton family has no estimable CV fold.",
    "For cross-family transfer test the named independent holdout family with every member of that family "
    "excluded from discovery training. Report transfer separately from within-family results.",
    "Fit selection, transformations and hyperparameters on discovery only. Open the independent holdout once.",
    "Regress measured transitions by criterion. Use censored floors for classification or censoring analyses. "
    "Keep unknown transitions unlabelled and report optimal-doping maxima separately.",
)


def _assignments(records):
    seen, virtual = set(), []
    discovery, holdout = [], []
    by_family_parent = defaultdict(lambda: defaultdict(list))
    cross = defaultdict(list)
    for row in records:
        uid = row.condition_id
        if uid in seen:
            raise SplitLeakageError(f"Duplicate condition ID {uid}")
        seen.add(uid)
        if not row.is_experimental_condition:
            virtual.append(uid)
        elif row.parent_compound in _DISCOVERY_PARENTS:
            discovery.append(uid)
            by_family_parent[row.material_family][row.parent_compound].append(uid)
        elif row.parent_compound in _HOLDOUT_PARENTS:
            holdout.append(uid)
            cross[row.material_family].append(uid)
        else:
            raise SplitLeakageError(f"No preregistered assignment for parent {row.parent_compound}")
    folds = {
        family: tuple(tuple(sorted(parents[p])) for p in sorted(parents))
        for family, parents in sorted(by_family_parent.items())
        if len(parents) > 1
    }
    return dict(
        discovery_condition_ids=tuple(sorted(discovery)),
        holdout_condition_ids=tuple(sorted(holdout)),
        excluded_virtual_condition_ids=tuple(sorted(virtual)),
        within_family_folds=folds,
        cross_family_holdouts={family: tuple(sorted(ids)) for family, ids in sorted(cross.items())},
    )


def _verify_pilot_identity(protocol):
    if protocol.protocol_id == _PILOT_ID and protocol.protocol_sha256 != _PILOT_DIGEST:
        raise SplitLeakageError("Assignments or rules differ from the frozen SC0 v1 pilot")


def build_frozen_split_protocol(
    records: Iterable[MaterialConditionRecord], protocol_id: str = _PILOT_ID
) -> FrozenSplitProtocol:
    """Bind v1 to its preregistration. Changed condition inventories require a distinct protocol ID."""
    protocol = FrozenSplitProtocol(
        protocol_id=protocol_id,
        version="1",
        split_group_keys=("parent_compound",),
        preregistered_rules=_RULES,
        protocol_sha256="",
        **_assignments(records),
    )
    _verify_pilot_identity(protocol)
    return protocol


def validate_split_protocol(
    records: Iterable[MaterialConditionRecord], protocol: FrozenSplitProtocol
) -> None:
    """Reconstruct every assignment from independent condition provenance before checking the digest."""
    expected = _assignments(records)
    if (
        protocol.version != "1"
        or protocol.split_group_keys != ("parent_compound",)
        or protocol.preregistered_rules != _RULES
    ):
        raise SplitLeakageError("Protocol no longer matches the preregistered parent-grouping rules")
    for name, value in expected.items():
        if getattr(protocol, name) != value:
            raise SplitLeakageError(f"{name} differs from the complete preregistered parent-grouped split")
    if protocol.protocol_sha256 != protocol.content_hash():
        raise SplitLeakageError("Frozen protocol SHA-256 mismatch")
    _verify_pilot_identity(protocol)
