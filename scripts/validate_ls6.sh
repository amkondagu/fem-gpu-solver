#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
phase="${1:-smoke}"
output="${2:-results/validation}"
module load gcc/11.2.0 cuda/12.2 python3/3.9.7 llvm/18.1.7
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_PLACES=cores
export OMP_PROC_BIND=close
nvidia-smi -L >/dev/null
mkdir -p build
make -f Makefile.gpu_cg
make -f Makefile.optimized
g++ -O3 -std=c++20 -fopenmp -Iinclude run_cpu_benchmarks.cpp read_mtx.cpp src/spmv.cpp src/rcm.cpp -o build/run_cpu_benchmarks
g++ -O3 -g -std=c++20 -fopenmp -Iinclude -I. tests/profile_cpu.cpp read_mtx.cpp src/spmv.cpp -o build/profile_cpu
g++ -O2 -std=c++17 -Iinclude tests/test_rcm.cpp src/rcm.cpp -o build/test_rcm
g++ -O2 -std=c++17 -Iinclude -I. tests/test_solver.cpp -o build/test_solver
resource_args=()
if [[ -z "${FEM_CLANG_RESOURCE_DIR:-}" && ! -f "$(clang -print-resource-dir)/lib/linux/libclang_rt.tsan-x86_64.a" ]]; then
    runtime_root="${FEM_RUNTIME_ROOT:-${SCRATCH:-/tmp}/fem-tsan-runtime}"
    if [[ ! -f "$runtime_root/resource/lib/linux/libclang_rt.tsan-x86_64.a" ]]; then
        bash scripts/build_tsan_runtime.sh "$runtime_root"
    fi
    export FEM_CLANG_RESOURCE_DIR="$runtime_root/resource"
fi
if [[ -n "${FEM_CLANG_RESOURCE_DIR:-}" ]]; then resource_args=(-resource-dir "$FEM_CLANG_RESOURCE_DIR"); fi
clang++ "${resource_args[@]}" -O1 -g -std=c++20 -fopenmp -fsanitize=thread -Iinclude run_cpu_benchmarks.cpp read_mtx.cpp src/spmv.cpp src/rcm.cpp -o build/run_cpu_benchmarks_tsan
g++ -O1 -g -std=c++17 -fsanitize=address,undefined -Iinclude -I. tests/test_solver.cpp -o build/test_solver_asan
if [[ "$phase" == all ]]; then
    for step in clean-build smoke contracts sanitize bench coverage kernel-general cpu-coverage confirm profile profile-hot; do
        python3 -u tests/run_validation.py --phase "$step" --output "$output"
    done
else
    python3 -u tests/run_validation.py --phase "$phase" --output "$output"
fi
