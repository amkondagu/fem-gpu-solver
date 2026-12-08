#!/bin/bash
#SBATCH -J refined_cpu
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:45:00
#SBATCH -o refined_cpu.%j.out
#SBATCH -e refined_cpu.%j.err

set -o pipefail

module load gcc/11.2.0

cd "$SCRATCH/final/fem-gpu-solver"

OUT="$SCRATCH/final/refined_pcg_check/cpu/$SLURM_JOB_ID"
mkdir -p "$OUT"

export OMP_NUM_THREADS=8
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE

git rev-parse HEAD > "$OUT/commit.txt"

for m in nos7 s3rmq4m1 s3rmt3m1 s3rmt3m3 s3dkq4m2 s3dkt3m2
do
    echo "========== $m =========="

    build/run_cpu_benchmarks \
        "matrices/NIST_matrices/$m.mtx" \
        "$OUT/$m.serial.csv" \
        --solver jacobi_pcg_refined \
        --rhs ones \
        --rtol 1e-8 \
        --max-iterations 50000 \
        --warmups 0 \
        --repeats 1 \
        --serial-only \
        2>&1 | tee "$OUT/$m.serial.log"

    echo "$m serial ${PIPESTATUS[0]}" | tee -a "$OUT/status.txt"

    build/run_cpu_benchmarks \
        "matrices/NIST_matrices/$m.mtx" \
        "$OUT/$m.parallel.csv" \
        --solver jacobi_pcg_refined \
        --rhs ones \
        --rtol 1e-8 \
        --max-iterations 50000 \
        --warmups 0 \
        --repeats 1 \
        --parallel-only \
        --threads 8 \
        --static-only \
        2>&1 | tee "$OUT/$m.parallel.log"

    echo "$m parallel ${PIPESTATUS[0]}" | tee -a "$OUT/status.txt"
done
