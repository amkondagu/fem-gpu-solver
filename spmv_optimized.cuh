
#pragma once

#include <cuda_runtime.h>

struct SpmvConfig {
    int lanes = 8;
    int threads = 256;
    bool broadcast = false;
    int max_blocks = 0;
};

void spmv_optimized(
    int n,
    const int* row,
    const int* col,
    const double* a,
    const double* x,
    double* y,
    SpmvConfig cfg,
    cudaStream_t stream = 0
);

// Caller must zero dot before launch.
// Square matrices only.
void spmv_optimized_dot(
    int n,
    const int* row,
    const int* col,
    const double* a,
    const double* x,
    double* y,
    double* dot,
    SpmvConfig cfg,
    cudaStream_t stream = 0
);
