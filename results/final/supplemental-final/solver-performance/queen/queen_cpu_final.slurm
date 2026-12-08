#!/bin/bash
#SBATCH -J queen_cpu_final
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 64
#SBATCH -t 08:00:00
#SBATCH -o queen_cpu_final_%j.out
#SBATCH -e queen_cpu_final_%j.err

set -e

module load gcc/11.2.0

cd "$SCRATCH/final/fem-gpu-solver"

export OMP_NUM_THREADS=64
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE

OUT="$SCRATCH/final/queen_final/$SLURM_JOB_ID"
mkdir -p "$OUT"

git rev-parse HEAD > "$OUT/commit.txt"

build/run_cpu_benchmarks \
    matrices/SuiteSparse/Queen_4147.mtx \
    "$OUT/Queen_4147.parallel.csv" \
    --solver jacobi_pcg \
    --rhs ones \
    --rtol 1e-8 \
    --max-iterations 50000 \
    --warmups 1 \
    --repeats 5 \
    --parallel-only \
    --threads 64 \
    --static-only \
    --ordering both
