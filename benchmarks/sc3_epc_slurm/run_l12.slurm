#!/bin/bash
#SBATCH --job-name=sc3_08_dqmc_l12
#SBATCH --partition=a
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --time=00:45:00
#SBATCH --output=/home/user/hnhuang/mattercu_work/runs/issue31_sc3_epc/08_dqmc_l12/slurm_%j.out

set -euo pipefail
export PATH=/home/user/hnhuang/.conda/envs/mattercu_abinitio/bin:$PATH
export PYTHONPATH=/home/user/hnhuang/mattercu_work/runs/issue31_sc3_epc/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd /home/user/hnhuang/mattercu_work/runs/issue31_sc3_epc/08_dqmc_l12
python3 run_l12.py
