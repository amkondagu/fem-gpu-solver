#!/bin/bash
#SBATCH -J gen-extra-cpu
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o /scratch/11811/emmawang5807/final/generated_extra_cpu_%j.out
#SBATCH -e /scratch/11811/emmawang5807/final/generated_extra_cpu_%j.err

set -euo pipefail

REPO=/scratch/11811/emmawang5807/final/fem-gpu-solver
MATROOT=/scratch/11811/emmawang5807/final/generated_extra
OUT=/scratch/11811/emmawang5807/final/generated_extra_bench/cpu

cd "$REPO"

module purge
module load gcc/11.2.0
unset TSAN_CXX

export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE
export OMP_THREAD_LIMIT=128

mkdir -p "$OUT"/{tuning,measurements,logs}

make -B -j4 cpu CXX=g++ \
  CXXFLAGS='-O3 -march=native -std=c++20 -fopenmp'

COMMON=(
  --solver jacobi_pcg
  --rhs ones
  --rtol 1e-8
  --max-iterations 50000
)

for ID in lap2d_1024x1024 lap2d_1536x1536; do
    MATRIX="$MATROOT/$ID.mtx"

    echo
    echo "================ CPU: $ID ================"

    TUNE="$OUT/tuning/$ID.cpu.csv"

    # Same thread sweep used by the final campaign.
    build/run_cpu_benchmarks \
        "$MATRIX" "$TUNE" \
        "${COMMON[@]}" \
        --warmups 1 \
        --repeats 3 \
        --threads "1,2,4,8,16,32,64" \
        --ordering original \
        2>&1 | tee "$OUT/logs/$ID-tuning.log"

    BEST=$(python3 - "$TUNE" <<'PY'
import csv, statistics, sys

path = sys.argv[1]
groups = {}

with open(path, newline="") as f:
    for r in csv.DictReader(f):
        if r.get("ordering") != "original":
            continue
        if r.get("correct") != "1" or r.get("status") != "converged":
            continue

        backend = r.get("backend", "").lower()
        if "openmp" not in backend:
            continue

        t = int(r["threads"])
        groups.setdefault(t, []).append(float(r["verified_solve_ms"]))

if not groups:
    raise SystemExit("NO VALID OPENMP RESULTS")

med = {t: statistics.median(v) for t, v in groups.items()}
best = min(med, key=med.get)

print(best)
PY
)

    echo "SELECTED OPENMP THREADS: $BEST"
    echo "$BEST" > "$OUT/measurements/$ID.selected_threads.txt"

    # Serial baseline, 5 measured repeats, both original + RCM.
    build/run_cpu_benchmarks \
        "$MATRIX" "$OUT/measurements/$ID.single.csv" \
        "${COMMON[@]}" \
        --warmups 1 \
        --repeats 5 \
        --serial-only \
        2>&1 | tee "$OUT/logs/$ID-serial.log"

    # Tuned OpenMP baseline, 5 measured repeats, both original + RCM.
    build/run_cpu_benchmarks \
        "$MATRIX" "$OUT/measurements/$ID.parallel.csv" \
        "${COMMON[@]}" \
        --warmups 1 \
        --repeats 5 \
        --parallel-only \
        --threads "$BEST" \
        2>&1 | tee "$OUT/logs/$ID-parallel.log"

    bash scripts/validation/check_results.sh \
        --repeats 5 --both-orderings \
        "$OUT/measurements/$ID.single.csv"

    bash scripts/validation/check_results.sh \
        --repeats 5 --both-orderings \
        "$OUT/measurements/$ID.parallel.csv"
done

echo "===== CPU COMPLETE ====="
