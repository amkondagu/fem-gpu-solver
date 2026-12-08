#!/bin/bash
#SBATCH -J figure2-gpu
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --array=1-26%4
#SBATCH -o figure2-gpu.%A_%a.out
#SBATCH -e figure2-gpu.%A_%a.err
set -eo pipefail
module reset
module load gcc/11.2.0 cuda/11.4
set -u
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
ROOT=$PWD
IFS=$'\t' read -r id path n single threads spmv lanes < <(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" config/reproduction_cases.tsv)
MATRIX="$ROOT/matrices/$path"
test -f "$MATRIX"
OUT="$ROOT/reproduction_results/${RUN_ID:-figure2}/gpu/$id"
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"
git rev-parse HEAD > "$OUT/commit.txt"
git status --porcelain > "$OUT/working_tree.txt"
sha256sum "$MATRIX" > "$OUT/input.sha256"
module list > "$OUT/modules.txt" 2>&1
nvidia-smi > "$OUT/hardware.txt"
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8
# The GPU driver measures both original and RCM orderings; the plot uses original only.
make -f Makefile.gpu_cg TARGET="$OUT/gpu_cg" NVCCFLAGS='-O3 -lineinfo -std=c++17 -arch=sm_80 -Iinclude -I. -Xcompiler -fopenmp'
"$OUT/gpu_cg" "$MATRIX" "$OUT/gpu.csv" --solver jacobi_pcg --rhs ones --rtol 1e-8 --max-iterations 50000 --warmups 1 --repeats 5 --spmv "$spmv" --lanes "$lanes" --block-threads 256 --broadcast 0
bash scripts/validation/check_results.sh --repeats 5 --both-orderings "$OUT/gpu.csv"
touch "$OUT/SUCCESS"
