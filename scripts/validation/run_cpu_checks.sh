#!/usr/bin/env bash
# CPU-only preflight; no CUDA, GPU, profiler or cluster access required.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
OUT=${OUT:-results/validation/cpu-$(date -u +%Y%m%dT%H%M%SZ)-$$}
[[ ! -e "$OUT" ]] || { echo 'OUT already exists' >&2; exit 1; }
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
export OUT
exec > >(tee "$OUT/stdout.txt") 2> >(tee "$OUT/stderr.txt" >&2)
status=failed
trap 'printf "%s\n" "$status" > "$OUT/status.txt"' EXIT
export OMP_PLACES=${OMP_PLACES:-cores} OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_DYNAMIC=FALSE
source scripts/validation/common.sh
THREADS=${THREADS:-$(choose_threads 1 2 4 8)}
export THREADS
validate_threads
write_metadata cpu-preflight
hostname
g++ --version
echo "CPU checks: threads=$THREADS; logs=$OUT"
make -B -j4 cpu test CXX=g++ CXXFLAGS='-O3 -march=native -std=c++20 -fopenmp'
bash scripts/data/generate_validation_matrix.sh "$OUT/odd17.mtx"
bash scripts/data/generate_validation_matrix.sh "$OUT/lap64.mtx" 64
for input in "$OUT/odd17.mtx" "$OUT/lap64.mtx"; do
  name=$(basename "$input" .mtx)
  build/run_cpu_benchmarks "$input" "$OUT/$name.csv" --rhs known --threads "$THREADS" --repeats 2 --warmups 1
  bash scripts/validation/check_results.sh "$OUT/$name.csv"
done
for name in lap2d_128x128 lap2d_256x256; do
  input="matrices/generated_symmetric_matrices/$name.mtx"
  if [[ -f "$input" ]]; then
    sha256sum "$input" >> "$OUT/input_hashes.txt"
    build/run_cpu_benchmarks "$input" "$OUT/$name.csv" --threads "$THREADS" --repeats 3 --warmups 1
    bash scripts/validation/check_results.sh "$OUT/$name.csv"
  fi
done
printf '%s\n' "${LD_PRELOAD:-}" > "$OUT/sanitizer_original_ld_preload.txt"
without_xalt make -B BUILD=build/asan CXX=g++ \
  CXXFLAGS='-O1 -g -std=c++20 -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer' test
bash scripts/validation/run_tsan.sh "$OUT/tsan"
if [[ $(cat "$OUT/tsan/status.txt") == passed ]]; then
  status=cpu-checks-passed
else
  status=cpu-checks-passed-tsan-unavailable
fi
echo "CPU preflight: $status; results: $OUT"
