#!/bin/bash
#SBATCH -J lap2d_scaling
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 64
#SBATCH -p normal
#SBATCH -t 00:20:00
#SBATCH -o lap2d_scaling_%j.out
#SBATCH -e lap2d_scaling_%j.err

set -euo pipefail

cd "$SCRATCH/final/fem-gpu-solver"

export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE
export OMP_THREAD_LIMIT=64

OUT="$SCRATCH/final/lap2d_cpu_scaling/$SLURM_JOB_ID"
mkdir -p "$OUT"

for size in 128 256 512 768; do
    name="lap2d_${size}x${size}"

    matrix=$(find "$SCRATCH/final" -type f \
        -name "${name}.mtx" -print -quit)

    if [[ -z "$matrix" ]]; then
        echo "Missing matrix: $name"
        exit 1
    fi

    echo "Testing $name"

    build/run_cpu_benchmarks \
        "$matrix" "$OUT/${name}.csv" \
        --solver jacobi_pcg \
        --rhs ones \
        --rtol 1e-8 \
        --max-iterations 50000 \
        --warmups 1 \
        --repeats 3 \
        --parallel-only \
        --threads 1,2,4,8,16,32,64 \
        --ordering original
done

echo "Finished: $OUT"
