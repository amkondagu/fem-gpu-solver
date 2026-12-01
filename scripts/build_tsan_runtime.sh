#!/usr/bin/env bash
# Optional fallback for LS6's LLVM 18 module, which omits compiler-rt.
# Builds the official matching ThreadSanitizer runtime in a caller-owned directory.
set -euo pipefail
root="${1:?Usage: build_tsan_runtime.sh SCRATCH_DIRECTORY}"
module load gcc/11.2.0 llvm/18.1.7 cmake
mkdir -p "$root/source" "$root/resource/lib/linux"
# Build on node-local storage; unpacking thousands of files on Lustre is slow.
task_build_root="$(mktemp -d /tmp/fem-tsan-XXXXXX)"
for package in compiler-rt cmake; do
    archive="$root/source/$package-18.1.7.src.tar.xz"
    if [[ ! -f "$archive" ]]; then
        curl --fail --location --retry 2 "https://github.com/llvm/llvm-project/releases/download/llvmorg-18.1.7/$package-18.1.7.src.tar.xz" -o "$archive"
    fi
    mkdir -p "$task_build_root/$package"
    tar -xf "$archive" --strip-components=1 --exclude='*/test/*' --exclude='*/unittests/*' -C "$task_build_root/$package"
done
cmake -S "$task_build_root/compiler-rt" -B "$task_build_root/build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_C_COMPILER_TARGET=x86_64-unknown-linux-gnu -DCMAKE_CXX_COMPILER_TARGET=x86_64-unknown-linux-gnu \
    -DLLVM_CONFIG_PATH="$(command -v llvm-config)" \
    -DCOMPILER_RT_DEFAULT_TARGET_ONLY=ON -DCOMPILER_RT_BUILD_BUILTINS=OFF \
    -DCOMPILER_RT_BUILD_SANITIZERS=ON -DCOMPILER_RT_SANITIZERS_TO_BUILD=tsan \
    -DCOMPILER_RT_BUILD_XRAY=OFF -DCOMPILER_RT_BUILD_LIBFUZZER=OFF \
    -DCOMPILER_RT_BUILD_PROFILE=OFF -DCOMPILER_RT_INCLUDE_TESTS=OFF
cmake --build "$task_build_root/build" --target clang_rt.tsan-x86_64 clang_rt.tsan_cxx-x86_64 -j 16
cp "$task_build_root/build/lib/linux/"*tsan* "$root/resource/lib/linux/"
ln -sfn "$(clang -print-resource-dir)/include" "$root/resource/include"
printf 'ThreadSanitizer resource directory: %s/resource\n' "$root"
