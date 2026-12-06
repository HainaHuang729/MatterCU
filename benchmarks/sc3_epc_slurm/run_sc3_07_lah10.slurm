#!/bin/bash
#SBATCH --job-name=sc3_07_lah10
#SBATCH --partition=a
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --time=01:30:00
#SBATCH --output=/home/user/hnhuang/mattercu_work/runs/issue31_sc3_epc/07_lah10_170gpa/slurm_%j.out

set -euo pipefail
export PATH=/home/user/hnhuang/.conda/envs/mattercu_abinitio/bin:$PATH
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd /home/user/hnhuang/mattercu_work/runs/issue31_sc3_epc/07_lah10_170gpa
rm -rf ./tmp
mpirun -np 32 pw.x < scf.in > scf.out
mpirun -np 32 ph.x < ph.in > ph.out
q2r.x < q2r.in > q2r.out
matdyn.x < matdyn.in > matdyn.out
echo "DONE 07_lah10"

