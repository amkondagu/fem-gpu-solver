#!/bin/bash
#SBATCH -J fem_overnight
#SBATCH -o fem_overnight.%j.out
#SBATCH -e fem_overnight.%j.err
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 24:00:00

# Submit from the repository root; supply your allocation with sbatch -A.
set -e
module reset
module load gcc/11.2.0
module load cuda/11.4
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
[[ -f scripts/benchmark/run_final.sh ]] || { echo 'Submit from the integration repository root' >&2; exit 1; }
module list

# Some CUDA modules expose nvcc but omit toolkit subdirectories from PATH.
cuda_root=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
for directory in "$cuda_root"/compute-sanitizer "$cuda_root"/nsight-compute*; do
  [[ ! -d "$directory" ]] || export PATH="$directory:$PATH"
done

export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE
# Respect the smaller virtual-node allocation, cgroup affinity, and user override.
source scripts/validation/common.sh
export THREADS=${THREADS:-$(choose_threads 1 2 4 8 16 32 64)}
echo "Job ${SLURM_JOB_ID:-unknown} on $(hostname); THREADS=$THREADS"
exec bash scripts/benchmark/run_final.sh "${RUN_CONFIG:-config/final.env}"
