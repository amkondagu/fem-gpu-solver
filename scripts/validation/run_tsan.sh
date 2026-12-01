#!/usr/bin/env bash
# Unavailable runtimes are recorded; actual race reports and unknown failures fail.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source scripts/validation/common.sh
out=${1:?Usage: bash scripts/validation/run_tsan.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
printf '%s\n' "${LD_PRELOAD:-}" > "$out/original_ld_preload.txt"
compiler=${TSAN_CXX:-g++}
if ! command -v "$compiler" >/dev/null; then
  printf 'unavailable\n' > "$out/status.txt"
  printf 'TSAN compiler unavailable: %s\n' "$compiler" | tee "$out/reason.txt"
  exit 0
fi
"$compiler" --version > "$out/compiler.txt"
make -B BUILD=build/tsan CXX="$compiler" CXXFLAGS='-O1 -g -std=c++20 -fopenmp -fsanitize=thread' \
  build/tsan/test_solver build/tsan/test_rcm > "$out/build.txt" 2>&1 || {
    cat "$out/build.txt" >&2
    printf 'failed\n' > "$out/status.txt"
    exit 1
  }
failed=0
unavailable=0
for test in test_rcm test_solver; do
  rc=0
  TSAN_OPTIONS=halt_on_error=1 without_xalt "build/tsan/$test" > "$out/$test.txt" 2>&1 || rc=$?
  cat "$out/$test.txt"
  if (( rc != 0 )); then
    if grep -q 'FATAL: ThreadSanitizer: unexpected memory mapping' "$out/$test.txt" &&
       ! grep -q 'WARNING: ThreadSanitizer:' "$out/$test.txt"; then
      printf 'unavailable\n' > "$out/status.txt"
      printf 'TSAN runtime could not start; no race result. See %s\n' "$out/$test.txt" | tee "$out/reason.txt"
      unavailable=1
      continue
    fi
    failed=1
  fi
done
if (( failed )); then printf 'failed\n' > "$out/status.txt"; exit 1; fi
if (( unavailable )); then printf 'unavailable\n' > "$out/status.txt"; exit 0; fi
printf 'passed\n' > "$out/status.txt"
