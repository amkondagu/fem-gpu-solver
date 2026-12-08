#!/usr/bin/env bash
# Shared shell helpers; callers set -euo pipefail and run from the repository root.
without_xalt() (
  # Isolate sanitizer processes from XALT's injected library. Preserve other
  # preloads and leave the caller's environment/benchmark configuration intact.
  local preload=${LD_PRELOAD:-} library filtered=
  local -a libraries
  read -r -a libraries <<< "${preload//:/ }"
  for library in "${libraries[@]}"; do
    case "$library" in
      libxalt_init.so|*/libxalt_init.so) ;;
      *) filtered+="${filtered:+:}$library";;
    esac
  done
  if [[ -n $filtered ]]; then export LD_PRELOAD=$filtered; else unset LD_PRELOAD; fi
  "$@"
)
available_cpus() {
  local count limit
  count=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
  for limit in "${SLURM_CPUS_PER_TASK:-}" "${SLURM_CPUS_ON_NODE:-}"; do
    if [[ $limit =~ ^[1-9][0-9]*$ ]] && (( limit < count )); then count=$limit; fi
  done
  printf '%s\n' "$count"
}
choose_threads() {
  local limit count result=
  count=$(available_cpus)
  for limit in "$@"; do
    if (( limit <= count )); then result+="${result:+,}$limit"; fi
  done
  printf '%s\n' "$result"
}
validate_threads() {
  [[ $THREADS =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || { echo 'Invalid THREADS list' >&2; return 1; }
  local count thread
  local -a thread_values
  count=$(available_cpus)
  IFS=, read -r -a thread_values <<< "$THREADS"
  MAX_THREADS=1
  for thread in "${thread_values[@]}"; do
    (( thread <= count )) || { echo "Requested $thread threads; only $count CPUs allocated" >&2; return 1; }
    if (( thread > MAX_THREADS )); then MAX_THREADS=$thread; fi
  done
}
write_metadata() {
  # Values here are restricted to git hex IDs, validated integer lists, and
  # fixed identifiers. Other machine/environment details are stored as text.
  printf '{"commit":"%s","threads":"%s","purpose":"%s"}\n' \
    "$(git rev-parse HEAD)" "$THREADS" "$1" > "$OUT/metadata.json"
  git status --porcelain > "$OUT/source-status.txt"
  find src include tests -type f -print0 | sort -z | xargs -0 -r sha256sum > "$OUT/source_hashes.txt"
  env | LC_ALL=C sort | awk '/^(OMP_|SLURM_|CUDA_|CC=|CXX=|CXXFLAGS=|NVCCFLAGS=|TSAN_|OMP_TOOL_LIBRARIES=|LD_PRELOAD=)/' > "$OUT/relevant_environment.txt"
}
