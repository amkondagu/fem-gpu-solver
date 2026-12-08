#!/bin/bash
#SBATCH -J figure2-cpu
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 64
#SBATCH -t 24:00:00
#SBATCH --array=1-26%4
#SBATCH -o figure2-cpu.%A_%a.out
#SBATCH -e figure2-cpu.%A_%a.err
set -eo pipefail
module reset
module load gcc/11.2.0
set -u
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
ROOT=$PWD
MANIFEST=config/reproduction_cases.tsv
IFS=$'\t' read -r id path n single threads spmv lanes < <(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$MANIFEST")
MATRIX="$ROOT/matrices/$path"
test -f "$MATRIX"
OUT="$ROOT/reproduction_results/${RUN_ID:-figure2}/cpu/$id"
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT" # Never overwrite an earlier run.
git rev-parse HEAD > "$OUT/commit.txt"
git status --porcelain > "$OUT/working_tree.txt"
sha256sum "$MATRIX" > "$OUT/input.sha256"
module list > "$OUT/modules.txt" 2>&1
lscpu > "$OUT/hardware.txt"
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=64 OMP_NUM_THREADS=8
(( $(nproc) >= threads )) || { echo 'Insufficient allocated CPUs' >&2; exit 1; }
make -j4 cpu BUILD="$OUT/build" CXX=g++ CXXFLAGS='-O3 -march=native -std=c++20 -fopenmp'
exe="$OUT/build/run_cpu_benchmarks"
common=(--solver jacobi_pcg --rhs ones --rtol 1e-8 --max-iterations 50000 --warmups 1 --repeats 5 --ordering original)
if [[ $single != none ]]; then
  args=(--serial-only)
  if [[ $single == openmp ]]; then args=(--parallel-only --threads 1 --static-only); fi
  "$exe" "$MATRIX" "$OUT/single.csv" "${common[@]}" "${args[@]}"
  bash scripts/validation/check_results.sh --repeats 5 "$OUT/single.csv"
fi
"$exe" "$MATRIX" "$OUT/parallel.csv" "${common[@]}" --parallel-only --threads "$threads" --static-only
bash scripts/validation/check_results.sh --repeats 5 "$OUT/parallel.csv"
touch "$OUT/SUCCESS"
