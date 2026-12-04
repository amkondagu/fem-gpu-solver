#!/bin/bash
#SBATCH -J gen-extra-gpu
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -o /scratch/11811/emmawang5807/final/generated_extra_gpu_%j.out
#SBATCH -e /scratch/11811/emmawang5807/final/generated_extra_gpu_%j.err

set -euo pipefail

REPO=/scratch/11811/emmawang5807/final/fem-gpu-solver
MATROOT=/scratch/11811/emmawang5807/final/generated_extra
OUT=/scratch/11811/emmawang5807/final/generated_extra_bench/gpu

cd "$REPO"

module purge
module load gcc/11.2.0
module load cuda/11.4
unset TSAN_CXX

mkdir -p "$OUT"/{tuning,measurements,logs}

make -B gpu \
  NVCCFLAGS='-O3 -lineinfo -std=c++17 -arch=sm_80 -Iinclude -I. -Xcompiler -fopenmp'

COMMON=(
  --solver jacobi_pcg
  --rhs ones
  --rtol 1e-8
  --max-iterations 50000
)

for ID in lap2d_1024x1024 lap2d_1536x1536; do
    MATRIX="$MATROOT/$ID.mtx"
    TDIR="$OUT/tuning/$ID"

    mkdir -p "$TDIR"

    echo
    echo "================ GPU: $ID ================"

    # Exact final-campaign tuning candidates: warp + subgroup 2/4/8/16/32.
    for WIDTH in warp 2 4 8 16 32; do
        CSV="$TDIR/gpu-$WIDTH.csv"

        if [[ "$WIDTH" == warp ]]; then
            ARGS=(--spmv warp)
        else
            ARGS=(--spmv subgroup --lanes "$WIDTH")
        fi

        echo "===== TUNING $WIDTH ====="

        build/gpu_cg \
            "$MATRIX" "$CSV" \
            "${COMMON[@]}" \
            --warmups 1 \
            --repeats 3 \
            "${ARGS[@]}" \
            2>&1 | tee "$OUT/logs/$ID-$WIDTH-tuning.log"
    done

    BEST=$(python3 - "$TDIR" <<'PY'
import csv, glob, os, statistics, sys

d = sys.argv[1]
scores = {}

for path in glob.glob(os.path.join(d, "gpu-*.csv")):
    vals = []

    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("ordering") != "original":
                continue
            if r.get("correct") != "1" or r.get("status") != "converged":
                continue
            vals.append(float(r["verified_solve_ms"]))

    if vals:
        name = os.path.basename(path)[4:-4]
        scores[name] = statistics.median(vals)

if not scores:
    raise SystemExit("NO VALID GPU RESULTS")

best = min(scores, key=scores.get)

for k in sorted(scores):
    print(f"{k}: {scores[k]:.6f} ms", file=sys.stderr)

print(best)
PY
)

    echo "SELECTED GPU: $BEST"
    echo "$BEST" > "$OUT/measurements/$ID.selected_gpu.txt"

    if [[ "$BEST" == warp ]]; then
        FINALARGS=(--spmv warp)
    else
        FINALARGS=(--spmv subgroup --lanes "$BEST")
    fi

    # Selected GPU: 5 final repeats, original + RCM.
    build/gpu_cg \
        "$MATRIX" "$OUT/measurements/$ID.gpu.csv" \
        "${COMMON[@]}" \
        --warmups 1 \
        --repeats 5 \
        "${FINALARGS[@]}" \
        2>&1 | tee "$OUT/logs/$ID-selected.log"

    bash scripts/validation/check_results.sh \
        --repeats 5 --both-orderings \
        "$OUT/measurements/$ID.gpu.csv"

    # Also retain a 5-repeat warp baseline for the optimization comparison.
    if [[ "$BEST" != warp ]]; then
        build/gpu_cg \
            "$MATRIX" "$OUT/measurements/$ID.warp.csv" \
            "${COMMON[@]}" \
            --warmups 1 \
            --repeats 5 \
            --spmv warp \
            2>&1 | tee "$OUT/logs/$ID-warp-final.log"

        bash scripts/validation/check_results.sh \
            --repeats 5 --both-orderings \
            "$OUT/measurements/$ID.warp.csv"
    else
        cp "$OUT/measurements/$ID.gpu.csv" \
           "$OUT/measurements/$ID.warp.csv"
    fi
done

echo "===== GPU COMPLETE ====="
