#!/usr/bin/env bash
# One final campaign. Solver math/tolerances never change after a failed case.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
config=config/final.env
dry=0
if [[ ${1:-} != --dry-run && $# -gt 0 ]]; then config=$1; shift; fi
[[ ${1:-} != --dry-run ]] || { dry=1; shift; }
[[ $# == 0 ]] || { echo 'Usage: bash scripts/benchmark/run_final.sh [CONFIG.env] [--dry-run]' >&2; exit 1; }
source "$config"
source scripts/validation/common.sh
[[ $MODE == confirm || $MODE == tune || $MODE == validate ]] || { echo 'Invalid MODE' >&2; exit 1; }
cores=$(available_cpus)
[[ $RCM_THREADS =~ ^[1-9][0-9]*$ ]] && (( RCM_THREADS <= cores )) || { echo 'RCM_THREADS exceeds allocated CPUs' >&2; exit 1; }
export OMP_NUM_THREADS=$RCM_THREADS OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=$cores
THREADS=$SCALING_THREADS
# Only this explicit thread list is clipped to the allocation; per-case selections are not changed.
IFS=, read -r -a requested <<< "$THREADS"
for n in "${requested[@]}"; do [[ $n =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid SCALING_THREADS' >&2; exit 1; }; done
THREADS=$(choose_threads "${requested[@]}")
export THREADS
validate_threads
declare -A paths singles threads kernels lanes seen_hashes
ids=(); invalid=0
while IFS=$'\t' read -r id path single count kernel width extra; do
  [[ -n $id && $id != \#* ]] || continue
  [[ $id =~ ^[A-Za-z0-9_.-]+$ && -z $extra && -z ${paths[$id]:-} ]] || { echo "Invalid/duplicate case: $id" >&2; invalid=1; continue; }
  [[ $path == /* ]] || path="$MATRIX_ROOT/$path"
  if [[ ! -f $path ]]; then echo "Missing input/placeholder: $id -> $path" >&2; invalid=1; continue; fi
  [[ $(basename "$path" .mtx) == "$id" ]] || { echo "Case ID must match matrix filename: $id" >&2; invalid=1; continue; }
  [[ $single == serial || $single == openmp || $single == auto ]] || invalid=1
  [[ $count == auto || ( $count =~ ^[1-9][0-9]*$ && $count -gt 1 && $count -le $cores ) ]] || { echo "Invalid parallel threads for $id: $count" >&2; invalid=1; }
  [[ $kernel == warp || $kernel == subgroup || $kernel == auto ]] || invalid=1
  [[ $width == auto || $width =~ ^(2|4|8|16|32)$ ]] || invalid=1
  [[ $kernel != warp || $width == 32 ]] || invalid=1
  digest=$(sha256sum "$path"); digest=${digest%% *}
  if [[ -n ${seen_hashes[$digest]:-} ]]; then echo "Duplicate matrix content: $id and ${seen_hashes[$digest]}" >&2; invalid=1; fi
  seen_hashes[$digest]=$id
  ids+=("$id"); paths[$id]=$(realpath "$path"); singles[$id]=$single; threads[$id]=$count; kernels[$id]=$kernel; lanes[$id]=$width
done < "$CASE_MANIFEST"
(( invalid == 0 && ${#ids[@]} > 0 )) || { echo 'Fix the matrix manifest before launching; no benchmarks started.' >&2; exit 1; }
if (( dry )); then
  echo "MODE=$MODE; matrices=${#ids[@]}; RCM=optimized, preprocessing threads=$RCM_THREADS"
  echo "Confirmation: six cases/matrix, $WARMUPS warmup + $REPEATS measurements/case; new auto cases get a $TUNE_REPEATS-repeat tuning pass first."
  echo "Targeted scaling: $SCALING_MATRICES ($THREADS threads); profiles: $PROFILE_MATRICES; bounded GPU sanitizer case: $SANITIZER_MATRIX"
  make -n cpu gpu test
  exit 0
fi
[[ -z $(git status --porcelain) ]] || { echo 'Commit source/config changes before running.' >&2; exit 1; }
for tool in make g++ awk nvcc timeout; do command -v "$tool" >/dev/null || { echo "Required tool missing: $tool" >&2; exit 1; }; done
cuda_root=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
for directory in "$cuda_root"/compute-sanitizer "$cuda_root"/nsight-compute* "$cuda_root"/nsight-systems*/bin; do
  [[ ! -d $directory ]] || export PATH="$directory:$PATH"
done
OUT=${OUT:-results/final/$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)}
[[ ! -e $OUT ]] || { echo 'OUT exists; refusing to mix runs.' >&2; exit 1; }
mkdir -p "$OUT"/{measurements,tuning,scaling,optimization,validation,profiling,logs}
OUT=$(realpath "$OUT"); export OUT
status=failed; failures=0; evidence_gaps=0; sequence=0
finish() {
  printf '%s\n' "$status" > "$OUT/status.txt"
  printf 'status=%s\nfailed_steps=%s\nevidence_gaps=%s\n' "$status" "$failures" "$evidence_gaps" > "$OUT/summary.txt"
}
trap finish EXIT
run() {
  local label=$1 rc=0; shift
  sequence=$((sequence+1))
  printf '%04d %q ' "$sequence" "$label" >> "$OUT/commands.txt"; printf '%q ' "$@" >> "$OUT/commands.txt"; printf '\n' >> "$OUT/commands.txt"
  echo "[$sequence] $label"
  "$@" > >(tee "$OUT/logs/$sequence-$label.out") 2> >(tee "$OUT/logs/$sequence-$label.err" >&2) || rc=$?
  wait || true
  printf '%s\t%s\t%s\n' "$sequence" "$label" "$rc" >> "$OUT/command_status.tsv"
  return "$rc"
}
attempt() {
  local label=$1 rc=0
  run "$@" || rc=$?
  if (( rc )); then failures=$((failures+1)); printf '%s\t%s\t%s\n' "$sequence" "$label" "$rc" >> "$OUT/failures.tsv"; echo "Recorded failure: $label ($rc); continuing." >&2; fi
  return 0
}
profile() {
  local rc=0
  run "$@" || rc=$?
  if (( rc )); then evidence_gaps=$((evidence_gaps+1)); printf '%s\t%s\t%s\n' "$sequence" "$1" "$rc" >> "$OUT/profiling/gaps.tsv"; fi
  return 0
}
write_metadata "final-$MODE"
git ls-files -z src include tests scripts config Makefile Makefile.gpu_cg Makefile.spmv Makefile.optimized | xargs -0 -r sha256sum > "$OUT/source_hashes.txt"
cp "$config" "$OUT/run.env"; cp "$CASE_MANIFEST" "$OUT/requested_cases.tsv"
printf '#matrix\tpath\tcpu_single\tcpu_threads\tgpu_kernel\tgpu_lanes\n' > "$OUT/selected_cases.tsv"
for id in "${ids[@]}"; do sha256sum "${paths[$id]}" >> "$OUT/input_hashes.txt"; done
{
  printf 'mode=%s\nsolver=jacobi_pcg\nrhs=ones\nrtol=%s\natol=0\nmax_iterations=%s\nwarmups=%s\nrepeats=%s\nrcm=optimized\nrcm_threads=%s\n' "$MODE" "$RTOL" "$MAX_ITERATIONS" "$WARMUPS" "$REPEATS" "$RCM_THREADS"
  printf 'headline=verified_solve_ms; setup and RCM preprocessing excluded and reported separately\nfirst_use=accounted_total_ms (includes recorded setup/RCM); file I/O excluded\n'
  printf 'order=each driver runs original then RCM; no counterbalancing claim\nGPU block_threads=256 broadcast=0 max_blocks=0\n'
} > "$OUT/methodology.txt"
attempt environment bash -c 'hostname; date -u; uname -a; lscpu; nvidia-smi; g++ --version; nvcc --version; env | sort | grep -E "^(TACC_|LOADEDMODULES=)" || true'
cpu_flags='-O3 -march=native -std=c++20 -fopenmp'
gpu_flags='-O3 -lineinfo -std=c++17 -arch=sm_80 -Iinclude -I. -Xcompiler -fopenmp'
run cpu-build make -B -j4 cpu CXX=g++ CXXFLAGS="$cpu_flags"
run gpu-build make -B gpu NVCCFLAGS="$gpu_flags"
attempt cpu-correctness make -B test CXX=g++ CXXFLAGS="$cpu_flags"
attempt runner-contracts make test-runner
attempt cpu-asan without_xalt make -B BUILD=build/asan CXX=g++ CXXFLAGS='-O1 -g -std=c++20 -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer' test
attempt cpu-tsan timeout --kill-after=30s "$DIAGNOSTIC_TIMEOUT" bash scripts/validation/run_tsan.sh "$OUT/validation/tsan"
if [[ $(cat "$OUT/validation/tsan/status.txt" 2>/dev/null || echo failed) != passed ]]; then evidence_gaps=$((evidence_gaps+1)); fi
common=(--solver jacobi_pcg --rhs ones --rtol "$RTOL" --max-iterations "$MAX_ITERATIONS")
small=(--solver jacobi_pcg --rhs known --rtol "$RTOL" --max-iterations "$MAX_ITERATIONS" --warmups 0 --repeats 1)
run fixture bash scripts/data/generate_validation_matrix.sh "$OUT/validation/odd17.mtx"
attempt cpu-known-solution build/run_cpu_benchmarks "$OUT/validation/odd17.mtx" "$OUT/validation/cpu.csv" "${small[@]}" --threads "$(choose_threads 1 2 4)"
attempt gpu-known-solution build/gpu_cg "$OUT/validation/odd17.mtx" "$OUT/validation/gpu.csv" "${small[@]}" --spmv subgroup --lanes 2
for csv in "$OUT/validation/cpu.csv" "$OUT/validation/gpu.csv"; do attempt known-residual bash scripts/validation/check_results.sh --repeats 1 --both-orderings "$csv"; done
# A bounded real-matrix run exercises captured graph iterations without hours of racecheck.
bounded_check() {
  local csv=$1 rc=0; shift
  "$@" || rc=$?
  (( rc == 0 || rc == 2 )) || return "$rc"
  bash scripts/validation/check_results.sh --repeats 1 --both-orderings --allow-max-iterations "$csv"
}
if [[ -n ${paths[$SANITIZER_MATRIX]:-} ]]; then
  for method in warp subgroup; do for tool in memcheck racecheck; do
    csv="$OUT/validation/$SANITIZER_MATRIX-$method-$tool.csv"
    attempt "gpu-$tool" bounded_check "$csv" timeout --kill-after=30s "$DIAGNOSTIC_TIMEOUT" compute-sanitizer --tool "$tool" --error-exitcode 99 \
      build/gpu_cg "${paths[$SANITIZER_MATRIX]}" "$csv" "${small[@]}" --max-iterations "$SANITIZER_ITERATIONS" --spmv "$method" --lanes 2
  done; done
else evidence_gaps=$((evidence_gaps+1)); echo "Sanitizer matrix absent: $SANITIZER_MATRIX" >&2; fi
if [[ $MODE == validate ]]; then
  status=validation-complete
  (( evidence_gaps == 0 )) || status=validation-with-evidence-gaps
  (( failures == 0 )) || { status=validation-with-failures; exit 1; }
  exit 0
fi

for id in "${ids[@]}"; do
  if [[ $MODE == tune || ${singles[$id]} == auto || ${threads[$id]} == auto || ${kernels[$id]} == auto || ${lanes[$id]} == auto ]]; then
    mkdir -p "$OUT/tuning/$id"
    tune=("${common[@]}" --warmups "$WARMUPS" --repeats "$TUNE_REPEATS")
    attempt tune-cpu build/run_cpu_benchmarks "${paths[$id]}" "$OUT/tuning/$id/cpu.csv" "${tune[@]}" --threads "$THREADS" --ordering original
    for width in warp 2 4 8 16 32; do
      selection=(--spmv subgroup --lanes "$width"); [[ $width != warp ]] || selection=(--spmv warp)
      attempt tune-gpu build/gpu_cg "${paths[$id]}" "$OUT/tuning/$id/gpu-$width.csv" "${tune[@]}" "${selection[@]}"
    done
    if run select-case bash scripts/analysis/select_cases.sh "$TUNE_REPEATS" "$OUT/tuning/$id/selection.tsv" "$OUT/tuning/$id/"*.csv; then
      IFS=$'\t' read -r chosen_single chosen_threads chosen_kernel chosen_lanes < "$OUT/tuning/$id/selection.tsv"
      singles[$id]=$chosen_single; threads[$id]=$chosen_threads; kernels[$id]=$chosen_kernel; lanes[$id]=$chosen_lanes
    else failures=$((failures+1)); echo "No valid selection for $id; other matrices continue." >&2; continue; fi
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "${paths[$id]}" "${singles[$id]}" "${threads[$id]}" "${kernels[$id]}" "${lanes[$id]}" >> "$OUT/selected_cases.tsv"
  [[ $MODE != tune ]] || continue
  measured=("${common[@]}" --warmups "$WARMUPS" --repeats "$REPEATS")
  single_case=(--serial-only); [[ ${singles[$id]} != openmp ]] || single_case=(--parallel-only --threads 1)
  attempt single-cpu build/run_cpu_benchmarks "${paths[$id]}" "$OUT/measurements/$id.single.csv" "${measured[@]}" "${single_case[@]}"
  attempt parallel-cpu build/run_cpu_benchmarks "${paths[$id]}" "$OUT/measurements/$id.parallel.csv" "${measured[@]}" --parallel-only --threads "${threads[$id]}"
  attempt selected-gpu build/gpu_cg "${paths[$id]}" "$OUT/measurements/$id.gpu.csv" "${measured[@]}" --spmv "${kernels[$id]}" --lanes "${lanes[$id]}"
  for case in single parallel gpu; do attempt measured-residual bash scripts/validation/check_results.sh --repeats "$REPEATS" --both-orderings "$OUT/measurements/$id.$case.csv"; done
done
if [[ $MODE == confirm ]]; then
  # Two scaling curves satisfy Figure 1 without repeating a thread sweep on every input.
  for id in $SCALING_MATRICES; do
    if [[ -z ${paths[$id]:-} ]]; then evidence_gaps=$((evidence_gaps+1)); continue; fi
    attempt scaling build/run_cpu_benchmarks "${paths[$id]}" "$OUT/scaling/$id.csv" "${common[@]}" --warmups "$WARMUPS" --repeats "$REPEATS" --parallel-only --threads "$THREADS" --ordering original
    attempt scaling-residual bash scripts/validation/check_results.sh --repeats "$REPEATS" "$OUT/scaling/$id.csv"
  done
  # Two ordinary (unprofiled) warp baselines support the required optimization story.
  for id in $PROFILE_MATRICES; do
    [[ -n ${paths[$id]:-} ]] || continue
    attempt warp-baseline build/gpu_cg "${paths[$id]}" "$OUT/optimization/$id.warp.csv" "${common[@]}" --warmups "$WARMUPS" --repeats "$REPEATS" --spmv warp
    attempt warp-residual bash scripts/validation/check_results.sh --repeats "$REPEATS" --both-orderings "$OUT/optimization/$id.warp.csv"
  done
  diagnostic=("${common[@]}" --warmups 0 --repeats 1)
  # Profiles are diagnostic and run only after all headline measurements.
  profile perf-version perf --version
  profile ncu-version ncu --version
  profile nsys-version nsys --version
  for id in $PROFILE_MATRICES; do
    if [[ -z ${paths[$id]:-} || ${kernels[$id]} == auto ]]; then evidence_gaps=$((evidence_gaps+1)); continue; fi
    for count in 1 "${threads[$id]}"; do
      profile perf timeout --kill-after=30s "$PERF_TIMEOUT" perf stat -o "$OUT/profiling/$id-perf-$count.txt" -e task-clock,cycles,instructions,cache-references,cache-misses,context-switches,cpu-migrations \
        build/run_cpu_benchmarks "${paths[$id]}" "$OUT/profiling/$id-perf-$count.csv" "${common[@]}" --warmups 1 --repeats 3 --parallel-only --threads "$count" --ordering original
    done
    for method in warp subgroup; do
      profile ncu timeout --kill-after=30s "$NCU_TIMEOUT" ncu --set full --cache-control all --clock-control none --kernel-name-base demangled --kernel-name 'regex:.*(spmv_warp_dot_kernel|kernel<).*' --launch-count 3 \
        --export "$OUT/profiling/$id-$method" build/gpu_cg "${paths[$id]}" "$OUT/profiling/$id-ncu-$method.csv" "${diagnostic[@]}" --spmv "$method" --lanes "${lanes[$id]}"
      profile ncu-export bash -c 'ncu --import "$1" --page raw --csv > "$2"' _ "$OUT/profiling/$id-$method.ncu-rep" "$OUT/profiling/$id-$method-metrics.csv"
    done
  done
  # NVTX is enabled only in this diagnostic executable; normal timings use the uninstrumented build.
  if run timeline-build make -B -f Makefile.gpu_cg TARGET=build/gpu_cg_profile NVCCFLAGS="$gpu_flags -DFEM_ENABLE_NVTX" NVTX_LIBS=-lnvToolsExt; then
    for id in $PROFILE_MATRICES; do
      [[ -n ${paths[$id]:-} && ${kernels[$id]} != auto ]] || continue
      profile timeline timeout --kill-after=30s "$NSYS_TIMEOUT" nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-graph-trace=node --output "$OUT/profiling/$id-timeline" \
        build/gpu_cg_profile "${paths[$id]}" "$OUT/profiling/$id-timeline.csv" "${diagnostic[@]}" --spmv "${kernels[$id]}" --lanes "${lanes[$id]}"
      profile timeline-export nsys export --type sqlite --output "$OUT/profiling/$id-timeline.sqlite" "$OUT/profiling/$id-timeline.nsys-rep"
    done
  else evidence_gaps=$((evidence_gaps+1)); fi
fi
attempt final-input-hashes sha256sum --check "$OUT/input_hashes.txt"
attempt final-source-hashes sha256sum --check "$OUT/source_hashes.txt"
if [[ $(git rev-parse HEAD) != $(awk -F'"' '{print $4}' "$OUT/metadata.json") || -n $(git status --porcelain) ]]; then failures=$((failures+1)); echo 'Source changed during run' >&2; fi
status=complete
(( evidence_gaps == 0 )) || status=complete-with-evidence-gaps
(( failures == 0 )) || { status=complete-with-failures; echo "All remaining work attempted; see $OUT/summary.txt"; exit 1; }
echo "Finished: $OUT ($status)"
