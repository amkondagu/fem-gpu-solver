#!/usr/bin/env bash
# One frozen revision: preflight -> tests -> sanitizers -> profiles -> A/B -> sweep.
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
stamp=$(date -u +%Y%m%dT%H%M%SZ)
OUT=${OUT:-results/final/${stamp}-$(git rev-parse --short HEAD)}
[[ ! -e "$OUT" ]] || { echo 'OUT already exists; refusing to mix runs' >&2; exit 1; }
[[ -z $(git status --porcelain --untracked-files=normal) ]] || { echo 'Commit source changes before a frozen run' >&2; exit 1; }
mkdir -p "$OUT"/{cpu,gpu,ab,cpu-before,profiling,sanitizers,stdout,stderr,fixtures,robustness}
OUT=$(realpath "$OUT")
export OUT THREADS REPEATS WARMUPS RTOL MAX_ITERATIONS
git rev-parse HEAD > "$OUT/commit.txt"
status=failed
finish() { printf '%s\n' "$status" > "$OUT/status.txt"; }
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
  return "$rc"
}
for tool in make g++ python3 nvcc compute-sanitizer; do
  command -v "$tool" >/dev/null || { echo "Required tool unavailable: $tool" >&2; exit 1; }
done
if [[ $mode == full ]]; then
  python3 - <<'PYCPU'
import os
threads = [int(x) for x in os.environ['THREADS'].split(',')]
if not threads or min(threads) < 1 or max(threads) > len(os.sched_getaffinity(0)):
    raise SystemExit('Thread sweep exceeds allocated CPUs; request enough CPUs or explicitly set THREADS')
PYCPU
fi
run environment bash -c 'hostname; date -u; uname -a; lscpu; nvidia-smi; g++ --version; nvcc --version; compute-sanitizer --version'
cp "$OUT/stdout/1-environment.txt" "$OUT/environment.txt"
python3 - <<'PY'
import json, os, subprocess
from pathlib import Path
out = Path(os.environ['OUT'])
metadata = dict(commit=(out/'commit.txt').read_text().strip(), mode='Jacobi-PCG',
    rhs='ones', atol=0, rtol=os.environ['RTOL'], repeats=os.environ['REPEATS'],
    warmups=os.environ['WARMUPS'], max_iterations=os.environ['MAX_ITERATIONS'],
    cpu_threads=os.environ['THREADS'], gpu_configs=['warp','subgroup 2/4/8/16/32'],
    environment={k:v for k,v in os.environ.items() if k.startswith(('OMP_', 'SLURM_', 'CUDA_'))
                 or k in ('CC','CXX','CXXFLAGS','NVCCFLAGS','TSAN_OPTIONS','OMP_TOOL_LIBRARIES')},
    aggregation='median; retain all raw measured rows',
    cpu_solve_ms='solver allocation, iteration and internal serial residual certification; excludes preconditioner setup and extra original-system verification',
    gpu_solve_ms='reset, GPU iterations, synchronization and GPU residual restarts; excludes allocation/H2D, graph capture, final D2H and host verification',
    comparison='use verified_solve_ms and accounted_total_ms for matched verified/end-to-end comparisons; setup and RCM reuse must be stated')
(out/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
PY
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
  for name in "${names[@]}"; do
    path=$(resolve "$name")
    printf '%s\t%s\n' "$name" "$path" >> "$OUT/inputs.tsv"
    sha256sum "$path" >> "$OUT/input_hashes.txt"
  done
  python3 - "$OUT/input_hashes.txt" <<'PY'
import sys
seen = {}
for line in open(sys.argv[1]):
    digest, name = line.rstrip().split(maxsplit=1)
    if digest in seen:
        raise SystemExit(f'Duplicate final input: {seen[digest]} and {name}; repair dataset before running')
    seen[digest] = name
PY
fi
if [[ $mode == dry-run ]]; then
  run build-plan make -n cpu gpu test
  status=dry-run-passed
  exit 0
fi
run cpu-build make -B -j4 cpu CXX=g++ CXXFLAGS="-O3 -march=native -std=c++20 -fopenmp"
run cpu-unit-correctness make test CXX=g++ CXXFLAGS="-O3 -march=native -std=c++20 -fopenmp"
run gpu-build make -B gpu NVCCFLAGS="-O3 -lineinfo -std=c++17 -arch=sm_80 -Iinclude -I. -Xcompiler -fopenmp"
run fixture python3 scripts/data/generate_validation_matrix.py "$OUT/fixtures/odd17.mtx"
fixture="$OUT/fixtures/odd17.mtx"
small=(--solver jacobi_pcg --rhs known --rtol "$RTOL" --max-iterations "$MAX_ITERATIONS" --repeats 1 --warmups 0)
run cpu-smoke build/run_cpu_benchmarks "$fixture" "$OUT/sanitizers/cpu-smoke.csv" "${small[@]}" --threads 1,2,4
run warp-smoke build/gpu_cg "$fixture" "$OUT/sanitizers/warp.csv" "${small[@]}" --spmv warp
# Exhaustively cover subgroup widths, block sizes, broadcast and grid-stride cap.
for lanes in 2 4 8 16 32; do
  for block in 128 256 512; do
    for broadcast in 0 1; do
      csv="$OUT/sanitizers/subgroup-$lanes-$block-$broadcast.csv"
      config=(--spmv subgroup --lanes "$lanes" --block-threads "$block" --broadcast "$broadcast" --max-blocks 1)
      run gpu-smoke build/gpu_cg "$fixture" "$csv" "${small[@]}" "${config[@]}"
      run gpu-compare python3 scripts/validation/check_results.py --reference "$OUT/sanitizers/warp.csv" "$csv"
      for sanitizer in memcheck racecheck; do
        run "$sanitizer" compute-sanitizer --tool "$sanitizer" --error-exitcode 99 \
          build/gpu_cg "$fixture" "$OUT/sanitizers/$sanitizer-$lanes-$block-$broadcast.csv" "${small[@]}" "${config[@]}"
      done
    done
  done
done
for sanitizer in memcheck racecheck; do
  run "warp-$sanitizer" compute-sanitizer --tool "$sanitizer" --error-exitcode 99 \
    build/gpu_cg "$fixture" "$OUT/sanitizers/warp-$sanitizer.csv" "${small[@]}" --spmv warp
done
# Unsupported TSAN startup is recorded explicitly; race reports still stop the job.
run tsan bash scripts/validation/run_tsan.sh "$OUT/sanitizers/tsan"
if [[ $(cat "$OUT/sanitizers/tsan/status.txt") != passed ]]; then
  validation_gap=1
  echo 'TSAN unavailable; continuing with an explicit validation gap.' >&2
fi
python3 scripts/validation/check_results.py "$OUT/sanitizers/"*.csv
if [[ $mode == full ]]; then
  for name in bcsstk17 lap2d_256x256; do
    path=$(resolve "$name")
    for method in warp subgroup; do
      for sanitizer in memcheck racecheck; do
        run "real-$sanitizer" compute-sanitizer --tool "$sanitizer" --error-exitcode 99 \
          build/gpu_cg "$path" "$OUT/sanitizers/$name-$method-$sanitizer.csv" "${small[@]}" --spmv "$method" --lanes 4
      done
    done
  done
fi
printf 'CPU/GPU correctness, memcheck and racecheck passed; TSAN status: %s\n' "$(cat "$OUT/sanitizers/tsan/status.txt")" > "$OUT/validation-summary.txt"
if [[ $mode == validate-only ]]; then
  status=validation-passed
  (( validation_gap == 0 )) || status=validation-passed-tsan-unavailable
  exit 0
fi

common=(--solver jacobi_pcg --rhs ones --rtol "$RTOL" --max-iterations "$MAX_ITERATIONS" --repeats "$REPEATS" --warmups "$WARMUPS")
profile_matrix=$(resolve lap2d_256x256)
IFS=, read -r -a profile_threads <<< "$THREADS"
for threads in "${profile_threads[@]}"; do
  if ! run cpu-profile perf stat -o "$OUT/profiling/perf-$threads.txt" \
    -e task-clock,cycles,instructions,cache-references,cache-misses,context-switches,cpu-migrations \
    build/run_cpu_benchmarks "$profile_matrix" "$OUT/profiling/cpu-$threads.csv" "${common[@]}" --repeats 10 --threads "$threads" --parallel-only --ordering original; then
    profile_failures=$((profile_failures + 1))
    echo "CPU profiling unavailable/failed for $threads threads; benchmark will continue." >&2
  fi
done
for method in warp subgroup; do
  if ! run gpu-profile ncu --set full --launch-count 8 --kernel-name 'regex:.*(spmv_warp_dot_kernel|kernel<).*' \
    --export "$OUT/profiling/ncu-$method" build/gpu_cg "$profile_matrix" \
    "$OUT/profiling/gpu-$method.csv" "${small[@]}" --spmv "$method" --lanes 4; then
    profile_failures=$((profile_failures + 1))
    echo "GPU profiling unavailable/failed for $method; benchmark will continue." >&2
  fi
done
# CPU A/B uses the reviewed Aashrith merge snapshot; same release flags/machine.
baseline=6434e9f
base="$OUT/cpu-before/source"
mkdir -p "$base"
git archive "$baseline" solver.cpp benchmark.cpp run_cpu_benchmarks.cpp read_mtx.cpp read_mtx.h include src | tar -x -C "$base"
run cpu-before-build g++ -O3 -march=native -std=c++20 -fopenmp -I"$base/include" \
  "$base/run_cpu_benchmarks.cpp" "$base/read_mtx.cpp" "$base/src/spmv.cpp" "$base/src/rcm.cpp" -o "$OUT/cpu-before/run_cpu_benchmarks"
baseline_cases=(--static-only)
# The historical driver hard-codes 4/16/32-thread cases. On smaller allocations,
# use its serial reference rather than oversubscribing or mislabeling old timings.
if ! python3 -c 'import os; raise SystemExit(0 if len(os.sched_getaffinity(0)) >= 32 and max(map(int, os.environ["THREADS"].split(","))) >= 32 else 1)'; then
  baseline_cases=(--serial-only)
fi
for name in bcsstk17 bcsstk18 s1rmq4m1 s2rmt3m1 lap2d_256x256 lap2d_512x512 lap2d_768x768; do
  path=$(resolve "$name")
  run cpu-before "$OUT/cpu-before/run_cpu_benchmarks" "$path" "$OUT/cpu-before/$name.csv" "${common[@]}" "${baseline_cases[@]}"
  run cpu-after build/run_cpu_benchmarks "$path" "$OUT/ab/$name-cpu.csv" "${common[@]}" --threads "$THREADS"
  run cpu-ab python3 scripts/validation/check_results.py --reference "$OUT/cpu-before/$name.csv" "$OUT/ab/$name-cpu.csv"
  run gpu-warp build/gpu_cg "$path" "$OUT/ab/$name-warp.csv" "${common[@]}" --spmv warp
  for lanes in 2 4 8 16 32; do
    run gpu-subgroup build/gpu_cg "$path" "$OUT/ab/$name-subgroup-$lanes.csv" "${common[@]}" --spmv subgroup --lanes "$lanes"
    run gpu-ab python3 scripts/validation/check_results.py --reference "$OUT/ab/$name-warp.csv" "$OUT/ab/$name-subgroup-$lanes.csv"
  done
done
# Keep warp and all explicit subgroup configurations in raw data. No unmeasured
# automatic heuristic; configuration identity is written into each GPU CSV row.
while IFS=$'\t' read -r name path; do
  run cpu-sweep build/run_cpu_benchmarks "$path" "$OUT/cpu/$name.csv" "${common[@]}" --threads "$THREADS"
  run gpu-sweep build/gpu_cg "$path" "$OUT/gpu/$name-warp.csv" "${common[@]}" --spmv warp
  for lanes in 2 4 8 16 32; do
    run gpu-sweep build/gpu_cg "$path" "$OUT/gpu/$name-subgroup-$lanes.csv" "${common[@]}" --spmv subgroup --lanes "$lanes"
  done
done < "$OUT/inputs.tsv"
run final-csv-check python3 scripts/validation/check_results.py "$OUT/cpu/"*.csv "$OUT/gpu/"*.csv
run final-input-check sha256sum --check "$OUT/input_hashes.txt"
[[ $(git rev-parse HEAD) == $(cat "$OUT/commit.txt") && -z $(git status --porcelain) ]] || { echo 'Source changed during frozen run' >&2; exit 1; }
printf '%s\n' "$profile_failures" > "$OUT/profiling/failure_count.txt"
status=complete
if (( validation_gap || profile_failures )); then status=complete-with-evidence-gaps; fi
echo "Completed frozen run: $OUT"
