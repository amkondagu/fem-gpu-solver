#!/bin/bash
#SBATCH -J bump_old
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -o bump_old.%j.out
#SBATCH -e bump_old.%j.err

set -euo pipefail

module load gcc/11.2.0

WORK="$SCRATCH/final/rcm_dev_compare"
MATRIX="$SCRATCH/final/fem-gpu-solver/matrices/SuiteSparse/Bump_2911.mtx"

export OMP_NUM_THREADS=8
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE

cd "$WORK"

echo "Node: $(hostname)"
echo "Started: $(date)"

ls -lh "$WORK/rcm_old" "$MATRIX"

 /usr/bin/time -p "$WORK/rcm_old" "$MATRIX" \
    2>&1 | tee "$WORK/raw/Bump_2911.old.${SLURM_JOB_ID}.txt"

echo "Finished: $(date)"
