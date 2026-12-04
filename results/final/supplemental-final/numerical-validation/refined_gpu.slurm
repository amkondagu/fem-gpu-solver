#!/bin/bash
#SBATCH -J refined_gpu
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH -o refined_gpu.%j.out
#SBATCH -e refined_gpu.%j.err

set -o pipefail

module load gcc/11.2.0 cuda/11.4

cd "$SCRATCH/final/fem-gpu-solver"

OUT="$SCRATCH/final/refined_pcg_check/gpu/$SLURM_JOB_ID"
mkdir -p "$OUT"

export OMP_NUM_THREADS=8
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE
export CUDA_VISIBLE_DEVICES=0

git rev-parse HEAD > "$OUT/commit.txt"

for m in nos7 s3rmq4m1 s3rmt3m1 s3rmt3m3 s3dkq4m2 s3dkt3m2
do
    echo "========== $m =========="

    build/gpu_cg \
        "matrices/NIST_matrices/$m.mtx" \
        "$OUT/$m.gpu.csv" \
        --solver jacobi_pcg_refined \
        --rhs ones \
        --rtol 1e-8 \
        --max-iterations 50000 \
        --warmups 0 \
        --repeats 1 \
        --spmv subgroup \
        --lanes 8 \
        --block-threads 128 \
        --broadcast 1 \
        2>&1 | tee "$OUT/$m.gpu.log"

    echo "$m gpu ${PIPESTATUS[0]}" | tee -a "$OUT/status.txt"
done
