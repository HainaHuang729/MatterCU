#!/bin/bash
#SBATCH --job-name=sc3_05_mgb2
#SBATCH --partition=a
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --time=02:00:00
#SBATCH --output=/home/user/hnhuang/mattercu_work/runs/issue31_sc3_epc/05_mgb2_holdout/slurm_%j.out

set -euo pipefail
export PATH=/home/user/hnhuang/.conda/envs/mattercu_abinitio/bin:$PATH
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd /home/user/hnhuang/mattercu_work/runs/issue31_sc3_epc/05_mgb2_holdout
rm -rf ./tmp ./save ./elph_dir mgb2.dyn* a2F.dos* lambda mgb2.fc mgb2.freq* mgb2.phdos dyna2F
mpirun -np 32 pw.x < scf_dense.in > scf_dense.out
mpirun -np 32 pw.x < scf_coarse.in > scf_coarse.out
mpirun -np 32 ph.x < ph.in > ph.out
q2r.x < q2r.in > q2r.out
matdyn.x < matdyn.in > matdyn.out
python3 - <<'PYEPW'
import glob, shutil
from pathlib import Path
Path("save").mkdir(exist_ok=True)
for i, dyn in enumerate(sorted(glob.glob("mgb2.dyn*")), start=0):
    if dyn.endswith("0"):
        continue
    shutil.copy2(dyn, f"save/mgb2.dyn_q{i}")
for dv in glob.glob("tmp/_ph0/mgb2.q_*/mgb2.dvscf1"):
    qdir = Path(dv).parent.name.replace("mgb2.q_", "")
    shutil.copy2(dv, f"save/mgb2.dvscf_q{qdir}")
if Path("tmp/_ph0/mgb2.dvscf1").exists():
    shutil.copy2("tmp/_ph0/mgb2.dvscf1", "save/mgb2.dvscf_q1")
if Path("tmp/_ph0/mgb2.phsave").exists():
    shutil.copytree("tmp/_ph0/mgb2.phsave", "save/mgb2.phsave", dirs_exist_ok=True)
PYEPW
cd epw_run
rm -rf ./tmp
mpirun -np 16 pw.x < scf.in > scf.out
mpirun -np 16 pw.x -nk 4 < nscf.in > nscf.out
mpirun -np 16 epw.x -nk 16 < epw.in > epw.out || true
echo "DONE 05_mgb2_holdout"
