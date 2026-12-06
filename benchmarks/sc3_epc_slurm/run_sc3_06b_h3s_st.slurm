#!/bin/bash
#SBATCH --job-name=sc3_06b_h3s_st
#SBATCH --partition=a
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --time=02:00:00
#SBATCH --output=/home/user/hnhuang/mattercu_work/runs/issue31_sc3_epc/06b_h3s_d3s_stable/slurm_%j.out

set -euo pipefail
export PATH=/home/user/hnhuang/.conda/envs/mattercu_abinitio/bin:$PATH
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd /home/user/hnhuang/mattercu_work/runs/issue31_sc3_epc/06b_h3s_d3s_stable
rm -rf ./tmp
mpirun -np 32 pw.x < scf_dense.in > scf_dense.out
mpirun -np 32 pw.x < scf_coarse.in > scf_coarse.out
mpirun -np 32 ph.x < ph_h3s.in > ph_h3s.out
q2r.x < q2r.in > q2r.out
matdyn.x < matdyn_h3s.in > matdyn_h3s.out
cd d3s
rm -rf ./tmp
mpirun -np 32 pw.x < scf_dense.in > scf_dense.out
mpirun -np 32 pw.x < scf_coarse.in > scf_coarse.out
mpirun -np 32 ph.x < ph_d3s.in > ph_d3s.out
q2r.x < q2r.in > q2r.out
matdyn.x < matdyn_d3s.in > matdyn_d3s.out
echo "DONE 06_h3s_d3s"

