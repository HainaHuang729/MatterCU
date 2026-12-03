"""End-to-end automated QE -> Wannier90 -> TB2J -> Phonopy cluster workflow manager."""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

from mattercu.contracts.hashing import canonical_hash, code_tree_hash, file_hash

from mattercu.electronic.downfolding import HamiltonianBuilder
from mattercu.electronic.phonopy_io import (
    PhononBandResult,
    generate_phonopy_supercell_inputs,
    parse_phonopy_band_yaml,
)
from mattercu.electronic.qe import (
    generate_pw2wannier90_input,
    generate_qe_nscf_input,
    generate_qe_scf_input,
    generate_qe_vc_relax_input,
    parse_qe_scf_output,
    parse_qe_vc_relax_output,
)
from mattercu.electronic.tb2j import TB2JData, parse_tb2j_exchange
from mattercu.electronic.wannier90 import (
    Wannier90Hamiltonian,
    generate_wannier90_win,
    parse_wannier90_hr,
)
from mattercu.hamiltonian.spin import SpinHamiltonian
from mattercu.structure.crystal import Material


@dataclass
class SlurmConfig:
    """Slurm scheduler script configuration for HPC execution."""

    job_name: str = "mattercu_dft"
    partition: str = "chpc"
    account: str = ""
    nodes: int = 1
    ntasks_per_node: int = 32
    walltime: str = "24:00:00"
    modules: tuple[str, ...] = ("qe", "wannier90")
    array: str | None = None
    mem_gb: int | None = None
    conda_env: str | None = None
    max_retries: int = 0
    gpus: int | None = None
    cpus_per_task: int | None = None
    nodelist: str | None = None
    array_concurrency: int | None = None
    signal: str | None = None
    max_requeues: int = 0

    def __post_init__(self):
        for value in (self.cpus_per_task, self.array_concurrency):
            if value is not None and value < 1:
                raise ValueError("CPU count and array concurrency must be positive")
        if self.max_requeues < 0 or (self.gpus is not None and self.gpus < 0):
            raise ValueError("GPU and requeue counts must be nonnegative")

    def render_header(self) -> str:
        lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name={self.job_name}",
            f"#SBATCH --partition={self.partition}",
            f"#SBATCH --nodes={int(self.nodes)}",
            f"#SBATCH --ntasks-per-node={int(self.ntasks_per_node)}",
            f"#SBATCH --time={self.walltime}",
        ]
        if self.mem_gb is not None:
            lines.append(f"#SBATCH --mem={int(self.mem_gb)}G")
        if self.array:
            indices = self.array.split("%")[0] + f"%{self.array_concurrency}" if self.array_concurrency else self.array
            lines.append(f"#SBATCH --array={indices}")
        for name, value in (("gpus", self.gpus), ("cpus-per-task", self.cpus_per_task),
                            ("nodelist", self.nodelist), ("signal", self.signal)):
            if value is not None:
                lines.append(f"#SBATCH --{name}={value}")
        if self.max_requeues:
            lines.append("#SBATCH --requeue")
        if self.account:
            lines.append(f"#SBATCH --account={self.account}")
        lines.append("")
        if self.conda_env:
            lines.append("source /home/apps/anaconda3/etc/profile.d/conda.sh || true")
            lines.append(f"conda activate {self.conda_env}")
        else:
            for mod in self.modules:
                lines.append(f"module load {mod}")
        lines.append("")
        return "\n".join(lines)

    def render_array_script(
        self,
        commands_by_task: Sequence[str],
        *,
        manifest_file: str = "abinitio_manifest.json",
    ) -> str:
        """Render a Slurm array job script with bounded retries and cache-skip checks."""
        if not commands_by_task:
            raise ValueError("commands_by_task must be non-empty.")
        hdr = replace(self, array=self.array or f"0-{len(commands_by_task) - 1}").render_header()

        lines = [
            hdr.rstrip("\n"),
            "set -euo pipefail",
            f'MANIFEST={shlex.quote(manifest_file)}',
            f"MAX_RETRIES={max(int(self.max_retries), 0)}",
            f"MAX_REQUEUES={self.max_requeues}",
            'if [[ "$MAX_REQUEUES" -gt 0 && "${SLURM_RESTART_COUNT:-0}" -gt "$MAX_REQUEUES" ]]; then exit 1; fi',
            'requeue_or_fail() {',
            '  if [[ -n "${SLURM_JOB_ID:-}" && "${SLURM_RESTART_COUNT:-0}" -lt "$MAX_REQUEUES" ]]; then',
            '    scontrol requeue "${SLURM_JOB_ID}" && exit 0',
            '  fi',
            '  exit 1',
            '}',
        ]
        if self.signal and self.max_requeues:
            signo = self.signal.split(":")[-1].split("@")[0]
            lines.append(f"trap requeue_or_fail {shlex.quote(signo)}")
        lines += [
            "COMMANDS=(",
        ]
        for cmd in commands_by_task:
            lines.append(f"  {shlex.quote(cmd)}")
        lines.extend(
            [
                ")",
                'TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"',
                'CMD="${COMMANDS[$TASK_ID]}"',
                'DONE_MARKER=".task_${TASK_ID}.done"',
                'hash_input() { if command -v sha256sum >/dev/null; then sha256sum; else shasum -a 256; fi; }',
                'fingerprint=$( { printf "%s\\0" "$CMD"; if [[ -f "$MANIFEST" ]]; then cat "$MANIFEST"; fi; } | hash_input )',
                'if [[ -f "$DONE_MARKER" && "$(cat "$DONE_MARKER")" == "$fingerprint" ]]; then',
                '  echo "Task $TASK_ID already completed ($DONE_MARKER); skipping."',
                "  exit 0",
                "fi",
                "attempt=0",
                "while true; do",
                '  bash -c "$CMD" &',
                '  if wait "$!"; then',
                '    printf "%s\\n" "$fingerprint" > "$DONE_MARKER.$$"',
                '    mv "$DONE_MARKER.$$" "$DONE_MARKER"',
                "    exit 0",
                "  fi",
                "  attempt=$((attempt + 1))",
                '  if [[ "$attempt" -gt "$MAX_RETRIES" ]]; then',
                '    echo "Task $TASK_ID failed after $attempt attempts; manifest=$MANIFEST" >&2',
                "    requeue_or_fail",
                "  fi",
                '  echo "Retrying task $TASK_ID (attempt $attempt/$MAX_RETRIES)..." >&2',
                "done",
                "",
            ]
        )
        return "\n".join(lines)


@dataclass
class AbInitioWorkflowConfig:
    """Configuration for the automated QE -> Wannier90 -> TB2J -> Phonopy pipeline."""

    prefix: str
    pseudopotentials: dict[str, str]
    num_wann: int
    num_bands: int
    projections: Sequence[str]
    ecutwfc_ry: float = 70.0
    ecutrho_ry: float = 560.0
    scf_kgrid: tuple[int, int, int] = (8, 8, 4)
    nscf_kgrid: tuple[int, int, int] = (8, 8, 4)
    hubbard_u: dict[str, float] | None = None
    spin_polarized: bool = True
    starting_magnetization: dict[str, float] | None = None
    run_vc_relax: bool = False
    press_gpa: float = 0.0
    cell_dofree: str = "all"
    dis_win_min: float | None = None
    dis_win_max: float | None = None
    dis_froz_min: float | None = None
    dis_froz_max: float | None = None
    tb2j_efermi_ev: float | None = None
    tb2j_rcut_ang: float = 8.0
    run_phonopy: bool = False
    phonopy_supercell: tuple[int, int, int] = (2, 2, 1)
    phonopy_displacement_ang: float = 0.01
    exclude_bands: str | None = None
    slurm: SlurmConfig | None = None


@dataclass
class AbInitioWorkflowResult:
    """Parsed ab-initio outputs and downfolded Hamiltonian with strict provenance."""

    material: Material
    vc_relax_info: dict[str, Any] | None = None
    scf_info: dict[str, Any] | None = None
    wannier_hr: Wannier90Hamiltonian | None = None
    tb2j_data: TB2JData | None = None
    spin_hamiltonian: SpinHamiltonian | None = None
    phonon_bands: PhononBandResult | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _count_excluded_bands(exclude_bands: str | None) -> int:
    """Count total excluded band indices in a Wannier90 `exclude_bands` specification."""
    if not exclude_bands:
        return 0
    count = 0
    for token in exclude_bands.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid exclude_bands range '{part}'")
            count += hi - lo + 1
        else:
            int(part)
            count += 1
    return count


class AbInitioPipeline:
    """Orchestrate QE -> Wannier90 -> TB2J -> Phonopy directories, scripts, and parsing."""

    def __init__(self, material: Material, config: AbInitioWorkflowConfig) -> None:
        self.material = material
        self.config = config

    def prepare_workdir(self, workdir: str | Path) -> dict[str, Path]:
        """Create staged directory layout, input decks, and execution scripts."""
        root = Path(workdir)
        root.mkdir(parents=True, exist_ok=True)
        (root / "tmp").mkdir(exist_ok=True)
        (root / "pseudo").mkdir(exist_ok=True)
        cfg = self.config
        created: dict[str, Path] = {}

        cif_root = root / f"{cfg.prefix}.cif"
        self.material.to_cif(cif_root)
        created["cif"] = cif_root
        poscar_root = root / "POSCAR"
        self.material.to_poscar(poscar_root)
        created["poscar"] = poscar_root

        if cfg.run_vc_relax:
            d_rel = root / "01_vc_relax"
            d_rel.mkdir(exist_ok=True)
            vc_in = d_rel / "vc_relax.in"
            vc_in.write_text(
                generate_qe_vc_relax_input(
                    self.material,
                    prefix=cfg.prefix,
                    pseudopotentials=cfg.pseudopotentials,
                    press_gpa=cfg.press_gpa,
                    cell_dofree=cfg.cell_dofree,
                    ecutwfc_ry=cfg.ecutwfc_ry,
                    ecutrho_ry=cfg.ecutrho_ry,
                    kgrid=cfg.scf_kgrid,
                    hubbard_u=cfg.hubbard_u,
                    spin_polarized=cfg.spin_polarized,
                    starting_magnetization=cfg.starting_magnetization,
                    outdir="../tmp",
                    pseudo_dir="../pseudo",
                ),
                encoding="utf-8",
            )
            created["vc_relax_in"] = vc_in

        d_scf = root / "02_scf"
        d_scf.mkdir(exist_ok=True)
        self.material.to_cif(d_scf / f"{cfg.prefix}.cif")
        scf_in = d_scf / "scf.in"
        scf_in.write_text(
            generate_qe_scf_input(
                self.material,
                prefix=cfg.prefix,
                pseudopotentials=cfg.pseudopotentials,
                ecutwfc_ry=cfg.ecutwfc_ry,
                ecutrho_ry=cfg.ecutrho_ry,
                kgrid=cfg.scf_kgrid,
                hubbard_u=cfg.hubbard_u,
                spin_polarized=cfg.spin_polarized,
                starting_magnetization=cfg.starting_magnetization,
                outdir="../tmp",
                pseudo_dir="../pseudo",
            ),
            encoding="utf-8",
        )
        created["scf_in"] = scf_in

        d_nscf = root / "03_nscf"
        d_nscf.mkdir(exist_ok=True)
        nscf_in = d_nscf / "nscf.in"
        nscf_in.write_text(
            generate_qe_nscf_input(
                self.material,
                prefix=cfg.prefix,
                pseudopotentials=cfg.pseudopotentials,
                kgrid=cfg.nscf_kgrid,
                nbnd=cfg.num_bands,
                ecutwfc_ry=cfg.ecutwfc_ry,
                ecutrho_ry=cfg.ecutrho_ry,
                hubbard_u=cfg.hubbard_u,
                spin_polarized=cfg.spin_polarized,
                starting_magnetization=cfg.starting_magnetization,
                outdir="../tmp",
                pseudo_dir="../pseudo",
            ),
            encoding="utf-8",
        )
        created["nscf_in"] = nscf_in

        d_wan = root / "04_wannier90"
        d_wan.mkdir(exist_ok=True)
        win_num_bands = int(cfg.num_bands) - _count_excluded_bands(cfg.exclude_bands)
        if win_num_bands < int(cfg.num_wann):
            raise ValueError(
                f"After excluding {cfg.exclude_bands!r}, remaining num_bands={win_num_bands} < num_wann={cfg.num_wann}."
            )
        if cfg.spin_polarized:
            win_up_path = d_wan / f"{cfg.prefix}_up.win"
            win_up_path.write_text(
                generate_wannier90_win(
                    self.material,
                    seedname=f"{cfg.prefix}_up",
                    num_wann=cfg.num_wann,
                    num_bands=win_num_bands,
                    projections=cfg.projections,
                    mp_grid=cfg.nscf_kgrid,
                    dis_win_min=cfg.dis_win_min,
                    dis_win_max=cfg.dis_win_max,
                    dis_froz_min=cfg.dis_froz_min,
                    dis_froz_max=cfg.dis_froz_max,
                    exclude_bands=cfg.exclude_bands,
                ),
                encoding="utf-8",
            )
            win_dn_path = d_wan / f"{cfg.prefix}_dn.win"
            win_dn_path.write_text(
                generate_wannier90_win(
                    self.material,
                    seedname=f"{cfg.prefix}_dn",
                    num_wann=cfg.num_wann,
                    num_bands=win_num_bands,
                    projections=cfg.projections,
                    mp_grid=cfg.nscf_kgrid,
                    dis_win_min=cfg.dis_win_min,
                    dis_win_max=cfg.dis_win_max,
                    dis_froz_min=cfg.dis_froz_min,
                    dis_froz_max=cfg.dis_froz_max,
                    exclude_bands=cfg.exclude_bands,
                ),
                encoding="utf-8",
            )
            pw2wan_up = d_wan / "pw2wan_up.in"
            pw2wan_up.write_text(
                generate_pw2wannier90_input(
                    cfg.prefix, f"{cfg.prefix}_up", spin_component="up", outdir="../tmp"
                ),
                encoding="utf-8",
            )
            pw2wan_dn = d_wan / "pw2wan_dn.in"
            pw2wan_dn.write_text(
                generate_pw2wannier90_input(
                    cfg.prefix, f"{cfg.prefix}_dn", spin_component="down", outdir="../tmp"
                ),
                encoding="utf-8",
            )
            created["wannier_win"] = win_up_path
            created["wannier_win_dn"] = win_dn_path
            created["pw2wan_in"] = pw2wan_up
            created["pw2wan_dn_in"] = pw2wan_dn
            tb2j_up = f"../04_wannier90/{cfg.prefix}_up"
            tb2j_dn = f"../04_wannier90/{cfg.prefix}_dn"
        else:
            win_path = d_wan / f"{cfg.prefix}.win"
            win_path.write_text(
                generate_wannier90_win(
                    self.material,
                    seedname=cfg.prefix,
                    num_wann=cfg.num_wann,
                    num_bands=win_num_bands,
                    projections=cfg.projections,
                    mp_grid=cfg.nscf_kgrid,
                    dis_win_min=cfg.dis_win_min,
                    dis_win_max=cfg.dis_win_max,
                    dis_froz_min=cfg.dis_froz_min,
                    dis_froz_max=cfg.dis_froz_max,
                    exclude_bands=cfg.exclude_bands,
                ),
                encoding="utf-8",
            )
            pw2wan_path = d_wan / "pw2wan.in"
            pw2wan_path.write_text(
                generate_pw2wannier90_input(
                    cfg.prefix, cfg.prefix, spin_component="none", outdir="../tmp"
                ),
                encoding="utf-8",
            )
            created["wannier_win"] = win_path
            created["pw2wan_in"] = pw2wan_path
            tb2j_up = f"../04_wannier90/{cfg.prefix}"
            tb2j_dn = f"../04_wannier90/{cfg.prefix}"

        d_tb2j = root / "05_tb2j"
        d_tb2j.mkdir(exist_ok=True)
        mag_elements = " ".join(dict.fromkeys(s.species for s in self.material.magnetic_sites))
        elem_flag = f"--elements {mag_elements}" if mag_elements else ""
        if cfg.tb2j_efermi_ev is not None:
            efermi_setup = f"EFERMI={cfg.tb2j_efermi_ev:.6f}"
        else:
            efermi_setup = (
                "EFERMI=$(grep -i 'Fermi energy' ../02_scf/scf.out | tail -n 1 | "
                "awk '{for(i=1;i<=NF;i++) if($i~/^-?[0-9]+\\.[0-9]+$/) v=$i} END{print v}')"
            )
        tb2j_sh = d_tb2j / "run_tb2j.sh"
        tb2j_sh.write_text(
            "\n".join(
                [
                    "#!/bin/bash",
                    "set -euo pipefail",
                    efermi_setup,
                    f'wann2J.py --posfile ../POSCAR --prefix_up {tb2j_up} '
                    f'--prefix_down {tb2j_dn} {elem_flag} --efermi "${{EFERMI}}" --rcut {cfg.tb2j_rcut_ang:.2f} '
                    f"--kmesh {cfg.nscf_kgrid[0]} {cfg.nscf_kgrid[1]} {cfg.nscf_kgrid[2]}",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        created["tb2j_sh"] = tb2j_sh

        phonon_inputs = []
        if cfg.run_phonopy:
            d_ph = root / "06_phonopy"
            displacements = generate_phonopy_supercell_inputs(
                self.material,
                supercell_matrix=cfg.phonopy_supercell,
                displacement_ang=cfg.phonopy_displacement_ang,
                workdir=d_ph,
                pseudopotentials=cfg.pseudopotentials,
                prefix=f"{cfg.prefix}_ph",
                kgrid=cfg.scf_kgrid,
            )
            created["phonopy_dir"] = d_ph
            phonon_inputs = [d_ph / "phonopy_manifest.json", *(Path(rec["input_path"]) for rec in displacements)]

        run_lines = [
            "#!/bin/bash",
            "set -euo pipefail",
            "MPIRUN=${MPIRUN:-mpirun -np 1}",
        ]
        if cfg.run_vc_relax:
            run_lines.append("(cd 01_vc_relax && ${MPIRUN} pw.x -in vc_relax.in > vc_relax.out)")
        run_lines.extend(
            [
                "(cd 02_scf && ${MPIRUN} pw.x -in scf.in > scf.out)",
                "(cd 03_nscf && ${MPIRUN} pw.x -in nscf.in > nscf.out)",
            ]
        )
        if cfg.spin_polarized:
            run_lines.extend(
                [
                    f"(cd 04_wannier90 && wannier90.x -pp {cfg.prefix}_up && ${{MPIRUN}} pw2wannier90.x -in pw2wan_up.in > pw2wan_up.out && wannier90.x {cfg.prefix}_up)",
                    f"(cd 04_wannier90 && wannier90.x -pp {cfg.prefix}_dn && ${{MPIRUN}} pw2wannier90.x -in pw2wan_dn.in > pw2wan_dn.out && wannier90.x {cfg.prefix}_dn)",
                ]
            )
        else:
            run_lines.append(
                f"(cd 04_wannier90 && wannier90.x -pp {cfg.prefix} && ${{MPIRUN}} pw2wannier90.x -in pw2wan.in > pw2wan.out && wannier90.x {cfg.prefix})"
            )
        run_lines.extend(
            [
                "(cd 05_tb2j && bash run_tb2j.sh)",
                "",
            ]
        )
        run_sh = root / "run_pipeline.sh"
        run_sh.write_text("\n".join(run_lines), encoding="utf-8")
        created["run_pipeline_sh"] = run_sh

        if cfg.slurm is not None:
            slurm_sh = root / "submit_slurm.sh"
            slurm_sh.write_text(cfg.slurm.render_header() + "bash run_pipeline.sh\n", encoding="utf-8")
            created["submit_slurm_sh"] = slurm_sh

        manifest_path = root / "manifest.json"
        inputs = {name: str(path.relative_to(root)) for name, path in created.items() if path.is_file()}
        inputs.update({f"phonopy/{path.name}": str(path.relative_to(root)) for path in phonon_inputs})
        hashes = {k: file_hash(root / name) for k, name in inputs.items()}
        manifest_path.write_text(
            json.dumps(
                {
                    "prefix": cfg.prefix,
                    "material": self.material.name,
                    "press_gpa": cfg.press_gpa,
                    "run_vc_relax": cfg.run_vc_relax,
                    "run_phonopy": cfg.run_phonopy,
                    "input_files": inputs,
                    "input_sha256": canonical_hash(hashes),
                    "code_sha256": code_tree_hash(),
                    "files": {k: str(v) for k, v in created.items()},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        created["manifest"] = manifest_path
        return created

    def load_results(
        self,
        workdir: str | Path,
        site_label_to_sublattice: dict[str, int] | None = None,
    ) -> AbInitioWorkflowResult:
        """Parse any completed QE / Wannier90 / TB2J / Phonopy outputs from `workdir`."""
        root = Path(workdir)
        cfg = self.config
        active_material = self.material

        vc_info: dict[str, Any] | None = None
        vc_out = root / "01_vc_relax" / "vc_relax.out"
        if vc_out.exists():
            vc_info = parse_qe_vc_relax_output(vc_out, template_material=self.material)
            if vc_info.get("relaxed_material") is not None:
                active_material = vc_info["relaxed_material"]

        scf_info: dict[str, Any] | None = None
        scf_out = root / "02_scf" / "scf.out"
        if scf_out.exists():
            scf_info = parse_qe_scf_output(scf_out)

        hr: Wannier90Hamiltonian | None = None
        hr_candidates = [
            root / "04_wannier90" / f"{cfg.prefix}_hr.dat",
            root / "04_wannier90" / f"{cfg.prefix}_up_hr.dat",
        ]
        for cand in hr_candidates:
            if cand.exists():
                hr = parse_wannier90_hr(cand)
                break

        tb2j_data: TB2JData | None = None
        spin_ham: SpinHamiltonian | None = None
        tb2j_candidates = [
            root / "05_tb2j" / "TB2J_results" / "exchange.out",
            root / "05_tb2j" / "exchange.out",
            root / "05_tb2j" / "exchange.json",
        ]
        for cand in tb2j_candidates:
            if cand.exists():
                tb2j_data = parse_tb2j_exchange(cand, site_label_to_sublattice=site_label_to_sublattice)
                spin_ham = HamiltonianBuilder.from_tb2j(active_material, tb2j_data)
                break

        phonon_bands: PhononBandResult | None = None
        band_yaml = root / "06_phonopy" / "band.yaml"
        if band_yaml.exists():
            phonon_bands = parse_phonopy_band_yaml(band_yaml)

        return AbInitioWorkflowResult(
            material=active_material,
            vc_relax_info=vc_info,
            scf_info=scf_info,
            wannier_hr=hr,
            tb2j_data=tb2j_data,
            spin_hamiltonian=spin_ham,
            phonon_bands=phonon_bands,
            metadata={
                "data_category": "dft_computed",
                "parameter_source": "ab_initio",
                "workdir": str(root),
            },
        )
