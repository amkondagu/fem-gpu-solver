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
THREADS=${THREADS:-$(python3 -c 'import os; print(",".join(str(n) for n in (1,2,4,8) if n <= len(os.sched_getaffinity(0))))')}
export THREADS
python3 - <<'PY'
import hashlib, json, os, platform, subprocess
from pathlib import Path
threads = [int(x) for x in os.environ['THREADS'].split(',')]
if not threads or min(threads) < 1 or max(threads) > len(os.sched_getaffinity(0)):
    raise SystemExit('THREADS exceeds available CPUs')
metadata = dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    dirty=subprocess.check_output(['git','status','--porcelain'],text=True),
    machine=platform.node(), threads=threads,
    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                   for root in ('src','include','tests') for p in Path(root).rglob('*') if p.is_file()})
Path(os.environ['OUT'],'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
PY
hostname
g++ --version
echo "CPU checks: threads=$THREADS; logs=$OUT"
make -B -j4 cpu test CXX=g++ CXXFLAGS='-O3 -march=native -std=c++20 -fopenmp'
python3 scripts/data/generate_validation_matrix.py "$OUT/odd17.mtx"
python3 scripts/data/generate_validation_matrix.py "$OUT/lap64.mtx" --side 64
for input in "$OUT/odd17.mtx" "$OUT/lap64.mtx"; do
  name=$(basename "$input" .mtx)
  build/run_cpu_benchmarks "$input" "$OUT/$name.csv" --rhs known --threads "$THREADS" --repeats 2 --warmups 1
  python3 scripts/validation/check_results.py "$OUT/$name.csv"
done
for name in lap2d_128x128 lap2d_256x256; do
  input="matrices/generated_symmetric_matrices/$name.mtx"
  if [[ -f "$input" ]]; then
    sha256sum "$input" >> "$OUT/input_hashes.txt"
    build/run_cpu_benchmarks "$input" "$OUT/$name.csv" --threads "$THREADS" --repeats 3 --warmups 1
    python3 scripts/validation/check_results.py "$OUT/$name.csv"
  fi
done
make -B BUILD=build/asan CXX=g++ \
  CXXFLAGS='-O1 -g -std=c++20 -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer' test
bash scripts/validation/run_tsan.sh "$OUT/tsan"
python3 - "$OUT" <<'PY'
import csv, statistics, sys
from pathlib import Path
out=Path(sys.argv[1])
for path in sorted(out.glob('*.csv')):
    rows=list(csv.DictReader(path.open()))
    groups={}
    for row in rows:
        if row['ordering']=='original':
            groups.setdefault((row['backend'],int(row['threads'])),[]).append(float(row['solve_ms']))
    print(path.stem, ':', '; '.join(f'{name}/{threads}t {statistics.median(times):.2f} ms' for (name,threads),times in groups.items()))
PY
if [[ $(cat "$OUT/tsan/status.txt") == passed ]]; then
  status=cpu-checks-passed
else
  status=cpu-checks-passed-tsan-unavailable
fi
echo "CPU preflight: $status; results: $OUT"
