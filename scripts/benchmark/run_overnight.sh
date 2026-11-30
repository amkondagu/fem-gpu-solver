#!/usr/bin/env bash
# One frozen revision: preflight -> validation -> A/B and sweeps -> profiling.
# Collect validation/case failures and continue; required build failures are fatal.
# Modules are loaded by scripts/slurm/overnight.slurm; direct runs need gcc/cuda loaded.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
mode=full
case "${1:-}" in
  --dry-run) mode=dry-run; shift;;
  --validate-only) mode=validate-only; shift;;
esac
[[ $# == 0 ]] || { echo 'Usage: bash scripts/benchmark/run_overnight.sh [--dry-run|--validate-only]' >&2; exit 1; }
export OMP_PLACES=${OMP_PLACES:-cores}
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_DYNAMIC=FALSE
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
MATRIX_DIR=${MATRIX_DIR:-matrices}
THREADS=${THREADS:-1,2,4,8,16,32,64}
REPEATS=${REPEATS:-5}
WARMUPS=${WARMUPS:-1}
RTOL=${RTOL:-1e-8}
MAX_ITERATIONS=${MAX_ITERATIONS:-50000}
TSAN_CXX=${TSAN_CXX:-g++}
export TSAN_CXX
validation_gap=0
profile_failures=0
failures=0
stamp=$(date -u +%Y%m%dT%H%M%SZ)
OUT=${OUT:-results/final/${stamp}-$(git rev-parse --short HEAD)}
[[ ! -e "$OUT" ]] || { echo 'OUT already exists; refusing to mix runs' >&2; exit 1; }
[[ -z $(git status --porcelain --untracked-files=normal) ]] || { echo 'Commit source changes before a frozen run' >&2; exit 1; }
mkdir -p "$OUT"/{cpu,gpu,ab,cpu-before,profiling,sanitizers,stdout,stderr,fixtures,robustness}
OUT=$(realpath "$OUT")
export OUT THREADS REPEATS WARMUPS RTOL MAX_ITERATIONS
git rev-parse HEAD > "$OUT/commit.txt"
status=failed
finish() {
  printf '%s\n' "$status" > "$OUT/status.txt"
  printf 'status=%s\nfailed_checks_or_cases=%s\nprofiling_failures=%s\nvalidation_gap=%s\n' \
    "$status" "$failures" "$profile_failures" "$validation_gap" > "$OUT/summary.txt"
}
trap finish EXIT
sequence=0
run() {
  sequence=$((sequence + 1))
  local label=$1; shift
  printf '%04d %q ' "$sequence" "$label" >> "$OUT/commands.txt"
  printf '%q ' "$@" >> "$OUT/commands.txt"
  printf '\n' >> "$OUT/commands.txt"
  echo "[$sequence] $label"
  local rc=0
  "$@" > >(tee "$OUT/stdout/$sequence-$label.txt") 2> >(tee "$OUT/stderr/$sequence-$label.txt" >&2) || rc=$?
  wait || true
  printf '%s\t%s\t%s\n' "$sequence" "$label" "$rc" >> "$OUT/command_status.tsv"
  return "$rc"
}
note_failure() {
  local label=$1 rc=$2
  printf '%s\t%s\t%s\n' "$sequence" "$label" "$rc" >> "$OUT/failures.tsv"
  if [[ $label == cpu-profile || $label == gpu-profile ]]; then
    profile_failures=$((profile_failures + 1))
  else
    failures=$((failures + 1))
  fi
  echo "FAILED: $label (exit $rc); continuing with remaining work." >&2
}
attempt() {
  local label=$1 rc=0
  run "$@" || rc=$?
  if (( rc != 0 )); then note_failure "$label" "$rc"; fi
  return 0
}
for tool in make g++ awk nvcc; do
  command -v "$tool" >/dev/null || { echo "Required tool unavailable: $tool" >&2; exit 1; }
done
source scripts/validation/common.sh
validate_threads
attempt environment bash -c 'hostname; date -u; uname -a; lscpu; nvidia-smi; g++ --version; nvcc --version; compute-sanitizer --version'
cp "$OUT/stdout/1-environment.txt" "$OUT/environment.txt"
write_metadata overnight-benchmark
{
  printf 'solver=jacobi_pcg\nrhs=ones\natol=0\nrtol=%s\nrepeats=%s\nwarmups=%s\nmax_iterations=%s\n' "$RTOL" "$REPEATS" "$WARMUPS" "$MAX_ITERATIONS"
  printf 'aggregation=median; retain every measured row\n'
  printf 'cpu_solve_ms=allocation, iterations, internal serial certification; setup and extra verification separate\n'
  printf 'gpu_solve_ms=reset, iterations, synchronization, residual restarts; setup, graph capture, final D2H and verification separate\n'
} > "$OUT/methodology.txt"
# Explicit SPD performance set. Numerical-limit matrices never enter these plots.
names=(bcsstk11 bcsstk12 bcsstk13 bcsstk14 bcsstk15 bcsstk16 bcsstk17 bcsstk18
       nos3 s1rmq4m1 s1rmt3m1 s2rmq4m1 s2rmt3m1
       lap2d_128x128 lap2d_256x256 lap2d_512x512 lap2d_768x768)
resolve() {
  local name=$1
  mapfile -d '' -t matches < <(find "$MATRIX_DIR" -type f -name "$name.mtx" -print0)
  [[ ${#matches[@]} == 1 ]] || { echo "Expected exactly one $name.mtx under $MATRIX_DIR" >&2; return 1; }
  realpath "${matches[0]}"
}
if [[ $mode != validate-only ]]; then
  : > "$OUT/inputs.tsv"
  : > "$OUT/input_hashes.txt"
  for name in "${names[@]}"; do
    if ! path=$(resolve "$name"); then
      note_failure "missing-input-$name" 1
      continue
    fi
    printf '%s\t%s\n' "$name" "$path" >> "$OUT/inputs.tsv"
    sha256sum "$path" >> "$OUT/input_hashes.txt"
  done
  attempt dataset-uniqueness awk 'seen[$1] {print "Duplicate final input hash: " $0 > "/dev/stderr"; failed=1} {seen[$1]=1} END {exit failed}' "$OUT/input_hashes.txt"
fi
if [[ $mode == dry-run ]]; then
  run build-plan make -n cpu gpu test
  status=dry-run-passed
  if (( failures )); then status=dry-run-with-failures; exit 1; fi
  exit 0
fi
run cpu-build make -B -j4 cpu CXX=g++ CXXFLAGS="-O3 -march=native -std=c++20 -fopenmp"
attempt cpu-unit-correctness make test CXX=g++ CXXFLAGS="-O3 -march=native -std=c++20 -fopenmp"
run gpu-build make -B gpu NVCCFLAGS="-O3 -lineinfo -std=c++17 -arch=sm_80 -Iinclude -I. -Xcompiler -fopenmp"
run fixture bash scripts/data/generate_validation_matrix.sh "$OUT/fixtures/odd17.mtx"
fixture="$OUT/fixtures/odd17.mtx"
small=(--solver jacobi_pcg --rhs known --rtol "$RTOL" --max-iterations "$MAX_ITERATIONS" --repeats 1 --warmups 0)
attempt cpu-smoke build/run_cpu_benchmarks "$fixture" "$OUT/sanitizers/cpu-smoke.csv" "${small[@]}" --threads "$(choose_threads 1 2 4)"
attempt warp-smoke build/gpu_cg "$fixture" "$OUT/sanitizers/warp.csv" "${small[@]}" --spmv warp
# Exhaustively cover subgroup widths, block sizes, broadcast and grid-stride cap.
for lanes in 2 4 8 16 32; do
  for block in 128 256 512; do
    for broadcast in 0 1; do
      csv="$OUT/sanitizers/subgroup-$lanes-$block-$broadcast.csv"
      config=(--spmv subgroup --lanes "$lanes" --block-threads "$block" --broadcast "$broadcast" --max-blocks 1)
      attempt gpu-smoke build/gpu_cg "$fixture" "$csv" "${small[@]}" "${config[@]}"
      attempt gpu-compare bash scripts/validation/check_results.sh --reference "$OUT/sanitizers/warp.csv" "$csv"
      for sanitizer in memcheck racecheck; do
        attempt "$sanitizer" compute-sanitizer --tool "$sanitizer" --error-exitcode 99 \
          build/gpu_cg "$fixture" "$OUT/sanitizers/$sanitizer-$lanes-$block-$broadcast.csv" "${small[@]}" "${config[@]}"
      done
    done
  done
done
for sanitizer in memcheck racecheck; do
  attempt "warp-$sanitizer" compute-sanitizer --tool "$sanitizer" --error-exitcode 99 \
    build/gpu_cg "$fixture" "$OUT/sanitizers/warp-$sanitizer.csv" "${small[@]}" --spmv warp
done
# TSAN findings remain failures in the report, but do not cancel the sweep.
attempt tsan bash scripts/validation/run_tsan.sh "$OUT/sanitizers/tsan"
tsan_status=$(cat "$OUT/sanitizers/tsan/status.txt" 2>/dev/null || printf failed)
if [[ $tsan_status != passed ]]; then
  validation_gap=1
  echo "TSAN status: $tsan_status; continuing and retaining the finding." >&2
fi
for csv in "$OUT/sanitizers/"*.csv; do
  attempt sanitizer-csv-check bash scripts/validation/check_results.sh "$csv"
done
if [[ $mode == full ]]; then
  for name in bcsstk17 lap2d_256x256; do
    if ! path=$(resolve "$name"); then note_failure "missing-sanitizer-input-$name" 1; continue; fi
    for method in warp subgroup; do
      for sanitizer in memcheck racecheck; do
        attempt "real-$sanitizer" compute-sanitizer --tool "$sanitizer" --error-exitcode 99 \
          build/gpu_cg "$path" "$OUT/sanitizers/$name-$method-$sanitizer.csv" "${small[@]}" --spmv "$method" --lanes 4
      done
    done
  done
fi
printf 'Validation phase finished; failed checks=%s; TSAN status=%s\n' "$failures" "$tsan_status" > "$OUT/validation-summary.txt"
if [[ $mode == validate-only ]]; then
  status=validation-passed
  (( validation_gap == 0 )) || status=validation-with-evidence-gaps
  if (( failures )); then status=validation-with-failures; exit 1; fi
  exit 0
fi

common=(--solver jacobi_pcg --rhs ones --rtol "$RTOL" --max-iterations "$MAX_ITERATIONS" --repeats "$REPEATS" --warmups "$WARMUPS")
# CPU A/B uses the reviewed Aashrith merge snapshot; same release flags/machine.
baseline=6434e9f
base="$OUT/cpu-before/source"
mkdir -p "$base"
extract_baseline() {
  git archive "$baseline" solver.cpp benchmark.cpp run_cpu_benchmarks.cpp read_mtx.cpp read_mtx.h include src | tar -x -C "$base"
}
baseline_ready=0
if run cpu-before-source extract_baseline; then
  if run cpu-before-build g++ -O3 -march=native -std=c++20 -fopenmp -I"$base/include" \
      "$base/run_cpu_benchmarks.cpp" "$base/read_mtx.cpp" "$base/src/spmv.cpp" "$base/src/rcm.cpp" -o "$OUT/cpu-before/run_cpu_benchmarks"; then
    baseline_ready=1
  else note_failure cpu-before-build "$?"; fi
else note_failure cpu-before-source "$?"; fi
baseline_cases=(--static-only)
# The historical driver hard-codes 4/16/32-thread cases. On smaller allocations,
# use its serial reference rather than oversubscribing or mislabeling old timings.
if (( MAX_THREADS < 32 )); then
  baseline_cases=(--serial-only)
fi
for name in bcsstk17 bcsstk18 s1rmq4m1 s2rmt3m1 lap2d_256x256 lap2d_512x512 lap2d_768x768; do
  if ! path=$(resolve "$name"); then note_failure "missing-ab-input-$name" 1; continue; fi
  if (( baseline_ready )); then
    attempt cpu-before "$OUT/cpu-before/run_cpu_benchmarks" "$path" "$OUT/cpu-before/$name.csv" "${common[@]}" "${baseline_cases[@]}"
  fi
  attempt cpu-after build/run_cpu_benchmarks "$path" "$OUT/ab/$name-cpu.csv" "${common[@]}" --threads "$THREADS"
  if (( baseline_ready )); then
    attempt cpu-ab bash scripts/validation/check_results.sh --reference "$OUT/cpu-before/$name.csv" "$OUT/ab/$name-cpu.csv"
  fi
  attempt gpu-warp build/gpu_cg "$path" "$OUT/ab/$name-warp.csv" "${common[@]}" --spmv warp
  for lanes in 2 4 8 16 32; do
    attempt gpu-subgroup build/gpu_cg "$path" "$OUT/ab/$name-subgroup-$lanes.csv" "${common[@]}" --spmv subgroup --lanes "$lanes"
    attempt gpu-ab bash scripts/validation/check_results.sh --reference "$OUT/ab/$name-warp.csv" "$OUT/ab/$name-subgroup-$lanes.csv"
  done
done
# Keep warp and all explicit subgroup configurations in raw data. No unmeasured
# automatic heuristic; configuration identity is written into each GPU CSV row.
while IFS=$'\t' read -r name path; do
  attempt cpu-sweep build/run_cpu_benchmarks "$path" "$OUT/cpu/$name.csv" "${common[@]}" --threads "$THREADS"
  attempt gpu-sweep build/gpu_cg "$path" "$OUT/gpu/$name-warp.csv" "${common[@]}" --spmv warp
  for lanes in 2 4 8 16 32; do
    attempt gpu-sweep build/gpu_cg "$path" "$OUT/gpu/$name-subgroup-$lanes.csv" "${common[@]}" --spmv subgroup --lanes "$lanes"
  done
done < "$OUT/inputs.tsv"
for csv in "$OUT/cpu/"*.csv "$OUT/gpu/"*.csv; do
  attempt final-csv-check bash scripts/validation/check_results.sh "$csv"
done
# Performance data is collected before potentially slow or unavailable profilers.
if profile_matrix=$(resolve lap2d_256x256); then
  IFS=, read -r -a profile_threads <<< "$THREADS"
  for threads in "${profile_threads[@]}"; do
    attempt cpu-profile perf stat -o "$OUT/profiling/perf-$threads.txt" \
      -e task-clock,cycles,instructions,cache-references,cache-misses,context-switches,cpu-migrations \
      build/run_cpu_benchmarks "$profile_matrix" "$OUT/profiling/cpu-$threads.csv" "${common[@]}" --repeats 10 --threads "$threads" --parallel-only --ordering original
  done
  for method in warp subgroup; do
    attempt gpu-profile ncu --set full --launch-count 8 --kernel-name 'regex:.*(spmv_warp_dot_kernel|kernel<).*' \
      --export "$OUT/profiling/ncu-$method" build/gpu_cg "$profile_matrix" \
      "$OUT/profiling/gpu-$method.csv" "${small[@]}" --spmv "$method" --lanes 4
  done
else
  note_failure missing-profile-input 1
fi

attempt final-input-check sha256sum --check "$OUT/input_hashes.txt"
[[ $(git rev-parse HEAD) == $(cat "$OUT/commit.txt") && -z $(git status --porcelain) ]] || { echo 'Source changed during frozen run' >&2; exit 1; }
printf '%s\n' "$profile_failures" > "$OUT/profiling/failure_count.txt"
status=complete
if (( validation_gap || profile_failures )); then status=complete-with-evidence-gaps; fi
if (( failures )); then status=complete-with-failures; fi
echo "Finished all available sweeps and profiling: $OUT ($status)"
# Signal unresolved findings only after all work has been attempted.
if (( failures )); then exit 1; fi
