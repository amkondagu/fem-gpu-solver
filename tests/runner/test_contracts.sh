#!/usr/bin/env bash
# CPU-only runner contract tests; no GPU, profiler or Python dependency.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
mkdir -p build
work=$(mktemp -d "$PWD/build/runner-contracts.XXXXXX")
header='matrix,n,nnz,ordering,backend,schedule,threads,repeat,solve_ms,iterations,relative_residual,status,correct,rtol,atol,max_iterations,solver,rhs,verified_solve_ms,spmv,lanes'
fixture() {
  local file=$1 repeats=$2 backend=$3 count=$4 kernel=$5 width=$6 ms=$7 ordering repeat
  echo "$header" > "$file"
  for ordering in original reordered; do for ((repeat=0;repeat<repeats;repeat++)); do
    printf 'case,2,4,%s,%s,static,%s,%s,%s,2,1e-10,converged,1,1e-8,0,100,jacobi_pcg,ones,%s,%s,%s\n' \
      "$ordering" "$backend" "$count" "$repeat" "$ms" "$ms" "$kernel" "$width" >> "$file"
  done; done
}
reject() { if "$@" > "$work/rejected.out" 2>&1; then echo "Unexpected acceptance: $*" >&2; exit 1; fi; }
fixture "$work/complete.csv" 5 serial 1 '' '' 4
bash scripts/validation/check_results.sh --repeats 5 --both-orderings "$work/complete.csv"
awk 'NR==1 || /,original,/' "$work/complete.csv" > "$work/missing-order.csv"
reject bash scripts/validation/check_results.sh --repeats 5 --both-orderings "$work/missing-order.csv"
head -n -1 "$work/complete.csv" > "$work/missing-repeat.csv"
reject bash scripts/validation/check_results.sh --repeats 5 "$work/missing-repeat.csv"
cp "$work/complete.csv" "$work/duplicate.csv"; sed -n '2p' "$work/complete.csv" >> "$work/duplicate.csv"
reject bash scripts/validation/check_results.sh --repeats 5 "$work/duplicate.csv"
sed 's/,converged,1,/,numerical_failure,0,/' "$work/complete.csv" > "$work/failed.csv"
reject bash scripts/validation/check_results.sh "$work/failed.csv"
fixture "$work/bounded.csv" 1 gpu 0 subgroup 2 1
sed -i 's/,2,1e-10,converged,1,/,100,0.1,max_iterations,0,/' "$work/bounded.csv"
reject bash scripts/validation/check_results.sh "$work/bounded.csv"
bash scripts/validation/check_results.sh --repeats 1 --both-orderings --allow-max-iterations "$work/bounded.csv"
fixture "$work/tune-cpu.csv" 3 serial 1 '' '' 4
fixture "$work/tune-parallel.csv" 3 openmp_pcg 2 '' '' 2
fixture "$work/tune-gpu.csv" 3 gpu 0 subgroup 2 1
bash scripts/analysis/select_cases.sh 3 "$work/selection.tsv" "$work/tune-cpu.csv" "$work/tune-parallel.csv" "$work/tune-gpu.csv"
[[ $(cat "$work/selection.tsv") == $'serial\t2\tsubgroup\t2' ]]
bash scripts/data/generate_validation_matrix.sh "$work/case.mtx" 17
grep -q '^289 289 833$' "$work/case.mtx"
source scripts/validation/common.sh
LD_PRELOAD=/opt/apps/xalt/xalt/lib64/libxalt_init.so
[[ $(without_xalt bash -c 'printf "%s" "${LD_PRELOAD-unset}"') == unset ]]
[[ $LD_PRELOAD == /opt/apps/xalt/xalt/lib64/libxalt_init.so ]]
unset LD_PRELOAD
for script in scripts/benchmark/run_final.sh scripts/validation/*.sh scripts/analysis/select_cases.sh scripts/slurm/overnight.slurm; do bash -n "$script"; done
echo 'Runner contracts passed: complete repetitions/orderings, invalid-group rejection, bounded-stop distinction, selection, fixture and XALT isolation.'
