#!/bin/bash
#SBATCH -J gpu_development
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH -o gpu_development_%j.out
#SBATCH -e gpu_development_%j.err

set -e

module purge
module load gcc cuda

cd "$SCRATCH/final/fem-gpu-solver"

WORK="$SCRATCH/final/gpu_development"
mkdir -p "$WORK"

nvidia-smi > "$WORK/device.txt"
module list > "$WORK/modules.txt" 2>&1
git rev-parse HEAD > "$WORK/commit.txt"

make -f Makefile.optimized \
    TARGET="$WORK/benchmark_optimized"

for m in lap2d_512x512 lap2d_768x768 bcsstk18 \
         G3_circuit thermal2 Flan_1565
do
    MATRIX=$(find \
        "$SCRATCH/final/fem-gpu-solver/matrices" \
        "$SCRATCH/final/new_suitesparse" \
        -name "$m.mtx" -print -quit)

    if [ -n "$MATRIX" ]; then
        echo "========== $m =========="
        echo "Started: $(date)"
        echo "$MATRIX"

        if "$WORK/benchmark_optimized" "$MATRIX" \
            > "$WORK/$m.csv" \
            2> "$WORK/$m.log"
        then
            echo "PASS: $m"
        else
            echo "FAILED: $m"
        fi

        echo "Finished: $(date)"
    else
        echo "Matrix not found: $m"
    fi
done

echo "All benchmarks finished: $(date)"
