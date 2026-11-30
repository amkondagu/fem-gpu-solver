
#include "spmv_optimized.cuh"

#include <algorithm>
#include <stdexcept>

// W: threads assigned to each row
// FUSED: compute dot(x, y) alongside SpMV
// BROADCAST: broadcast CSR row offsets

template<int W, bool FUSED, bool BROADCAST>
__global__ void kernel(
    int n,
    const int* __restrict__ row,
    const int* __restrict__ col,
    const double* __restrict__ a,
    const double* __restrict__ x,
    double* __restrict__ y,
    double* __restrict__ dot
) {
    constexpr unsigned mask = 0xffffffffu;

    int lane = threadIdx.x % W;
    int group = threadIdx.x / W;
    int groups = blockDim.x / W;

    double local_dot = 0.0;

    // Grid-stride row processing.
    // All threads in a block execute the same
    // number of outer loop iterations.

    for (long long base = (long long)blockIdx.x * groups;
         base < n;
         base += (long long)gridDim.x * groups) {

        long long r = base + group;

        int start = 0;
        int end = 0;

        // Load CSR row offsets.
        // Broadcasting optionally restricts these
        // loads to the first lane of each subgroup.

        if (r < n && (!BROADCAST || lane == 0)) {
            start = row[r];
            end = row[r + 1];
        }

        if constexpr (BROADCAST) {
            start = __shfl_sync(mask, start, 0, W);
            end = __shfl_sync(mask, end, 0, W);
        }

        double sum = 0.0;

        // Each subgroup cooperatively processes
        // the nonzero entries in one row.

        for (long long k = (long long)start + lane;
             k < end;
             k += W) {

            sum += a[k] * x[col[k]];
        }

        // Subwarp reduction.

        for (int offset = W / 2;
             offset > 0;
             offset /= 2) {

            sum += __shfl_down_sync(
                mask,
                sum,
                offset,
                W
            );
        }

        // First lane writes the completed row.

        if (lane == 0 && r < n) {
            y[r] = sum;

            if constexpr (FUSED) {
                local_dot += x[r] * sum;
            }
        }
    }

    // Optional fused dot-product reduction.

    if constexpr (FUSED) {

        __shared__ double partial[32];

        int l = threadIdx.x % 32;
        int w = threadIdx.x / 32;

        // Reduce contributions within each warp.

        for (int offset = 16;
             offset > 0;
             offset /= 2) {

            local_dot += __shfl_down_sync(
                mask,
                local_dot,
                offset
            );
        }

        if (l == 0) {
            partial[w] = local_dot;
        }

        __syncthreads();

        // First warp reduces all warp sums.

        if (w == 0) {

            double sum =
                l < blockDim.x / 32
                    ? partial[l]
                    : 0.0;

            for (int offset = 16;
                 offset > 0;
                 offset /= 2) {

                sum += __shfl_down_sync(
                    mask,
                    sum,
                    offset
                );
            }

            // One atomic addition per block.

            if (l == 0) {
                atomicAdd(dot, sum);
            }
        }
    }
}

// Launch a specific template configuration.

template<int W, bool FUSED>
static void launch(
    int n,
    const int* row,
    const int* col,
    const double* a,
    const double* x,
    double* y,
    double* dot,
    SpmvConfig c,
    cudaStream_t s
) {
    int groups = c.threads / W;

    int blocks = (int)(
        ((long long)n + groups - 1) / groups
    );

    // Optional grid-size cap.

    if (c.max_blocks > 0) {
        blocks = std::min(blocks, c.max_blocks);
    }

    if (c.broadcast) {

        kernel<W, FUSED, true>
            <<<blocks, c.threads, 0, s>>>(
                n, row, col, a, x, y, dot
            );

    } else {

        kernel<W, FUSED, false>
            <<<blocks, c.threads, 0, s>>>(
                n, row, col, a, x, y, dot
            );
    }
}

// Select the requested subgroup width.

template<bool FUSED>
static void dispatch(
    int n,
    const int* row,
    const int* col,
    const double* a,
    const double* x,
    double* y,
    double* dot,
    SpmvConfig c,
    cudaStream_t s
) {
    if (
        n < 0 ||
        c.max_blocks < 0 ||
        (
            c.threads != 128 &&
            c.threads != 256 &&
            c.threads != 512
        )
    ) {
        throw std::invalid_argument(
            "Invalid SpMV configuration"
        );
    }

    if (!n) {
        return;
    }

    switch (c.lanes) {

        case 2:
            launch<2, FUSED>(
                n, row, col, a, x, y, dot, c, s
            );
            break;

        case 4:
            launch<4, FUSED>(
                n, row, col, a, x, y, dot, c, s
            );
            break;

        case 8:
            launch<8, FUSED>(
                n, row, col, a, x, y, dot, c, s
            );
            break;

        case 16:
            launch<16, FUSED>(
                n, row, col, a, x, y, dot, c, s
            );
            break;

        case 32:
            launch<32, FUSED>(
                n, row, col, a, x, y, dot, c, s
            );
            break;

        default:
            throw std::invalid_argument(
                "Invalid subgroup width"
            );
    }
}

// Standalone optimized SpMV.

void spmv_optimized(
    int n,
    const int* r,
    const int* c,
    const double* a,
    const double* x,
    double* y,
    SpmvConfig cfg,
    cudaStream_t s
) {
    dispatch<false>(
        n, r, c, a, x, y, nullptr, cfg, s
    );
}

// Fused optimized SpMV and dot product.

void spmv_optimized_dot(
    int n,
    const int* r,
    const int* c,
    const double* a,
    const double* x,
    double* y,
    double* dot,
    SpmvConfig cfg,
    cudaStream_t s
) {
    dispatch<true>(
        n, r, c, a, x, y, dot, cfg, s
    );
}
