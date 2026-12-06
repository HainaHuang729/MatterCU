#!/bin/bash
#SBATCH --job-name=sc3_01b_al_ec80_q6
#SBATCH --partition=a
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --time=01:30:00
#SBATCH --output=/home/user/hnhuang/mattercu_work/runs/issue31_sc3_epc/01b_al_ec80_q6/slurm_%j.out

set -euo pipefail
export PATH=/home/user/hnhuang/.conda/envs/mattercu_abinitio/bin:$PATH
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd /home/user/hnhuang/mattercu_work/runs/issue31_sc3_epc/01b_al_ec80_q6
rm -rf ./tmp
mpirun -np 32 pw.x < scf_dense.in > scf_dense.out
mpirun -np 32 pw.x < scf_coarse.in > scf_coarse.out
mpirun -np 32 ph.x < ph.in > ph.out
q2r.x < q2r.in > q2r.out
matdyn.x < matdyn.in > matdyn.out
echo "DONE 01b_al_ec80_q6"

