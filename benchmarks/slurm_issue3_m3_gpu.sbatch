#!/bin/bash
#SBATCH --job-name=nickelsim-m3
#SBATCH --account=tkcastrosim
#SBATCH --partition=chpc
#SBATCH --nodelist=chpc-gpu038
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=nickelsim-m3-%j.out

# Submit from the checkout in an activated CUDA/JAX environment.
# sbatch benchmarks/slurm_issue3_m3_gpu.sbatch [--cpu-fallback]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the NickelSim checkout}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_ENABLE_X64=True
device=gpu
case "${1:-}" in
    --cpu-fallback) device=auto ;;
    "") ;;
    *) echo "Usage: sbatch $0 [--cpu-fallback]" >&2; exit 2 ;;
esac

scratch=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/nickelsim-m3-XXXXXX")
export TMPDIR="$scratch" MPLCONFIGDIR="$scratch/matplotlib"
if [[ "$device" == gpu ]]; then
    python -c 'import jax; print(jax.devices("gpu"))'
fi
python -m pytest -v tests/test_issue3_m3_ad_gpu.py --basetemp="$scratch/pytest" \
    -o "cache_dir=$scratch/pytest-cache"
results="benchmarks/results/m3-${SLURM_JOB_ID}"
python benchmarks/run_issue3_m3_ad_gpu_benchmark.py --device "$device" \
    --output-json "$results/benchmark.json" --output-fig "$results/fig13.png"
