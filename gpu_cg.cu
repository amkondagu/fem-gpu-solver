/*
 * gpu_cg.cu -- GPU-resident Jacobi-preconditioned Conjugate Gradient benchmark.
 *
 * Uses a CUDA Graph to submit one full convergence-check interval
 * of PCG iterations with a single graph launch.
 *
 * Usage:
 *   ./gpu_cg matrix.mtx output.csv
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "read_mtx.h"
#include "rcm.h"
#include "spmv.h"
#include "spmv_kernels.cuh"
#include "spmv_optimized.cuh"
#include <nvtx3/nvToolsExt.h>
#include "solver.cpp"  // Shared host-side extended residual/refinement utilities.

#define CUDA_CHECK(x)                                                      \
    do {                                                                   \
        cudaError_t e_ = (x);                                              \
        if (e_ != cudaSuccess) {                                           \
            std::fprintf(stderr, "%s:%d: %s\n  -> %s\n", __FILE__,         \
                         __LINE__, #x, cudaGetErrorString(e_));             \
            std::exit(2);                                                  \
        }                                                                  \
    } while (0)

namespace {

constexpr int kThreads = 256;
constexpr int kMaxDotBlocks = 1024;
int kMaxIterations = 50000;
double kRtol = 1e-8;
constexpr double kAtol = 0.0;
int kWarmups = 1;
int kRepeats = 5;
std::string solver_method = "jacobi_pcg";
std::string rhs_kind = "ones";
std::string spmv_kind = "warp";
SpmvConfig spmv_config;
constexpr int kCheckInterval = 50;

struct TraceRange {
    explicit TraceRange(const char* label) { nvtxRangePushA(label); }
    ~TraceRange() { nvtxRangePop(); }
};

void solver_spmv(int n, const int* row, const int* col, const double* vals,
                 const double* x, double* y) {
    if (spmv_kind == "optimized")
        spmv_optimized(n, row, col, vals, x, y, spmv_config);
    else spmv_warp(n, row, col, vals, x, y);
}

void solver_spmv_dot(int n, const int* row, const int* col, const double* vals,
                     const double* x, double* y, double* dot, cudaStream_t stream = 0) {
    if (spmv_kind == "optimized")
        spmv_optimized_dot(n, row, col, vals, x, y, dot, spmv_config, stream);
    else spmv_warp_dot(n, row, col, vals, x, y, dot, stream);
}

std::string backend_label() {
    const std::string prefix = solver_method == "jacobi_pcg_refined" ? "gpu_host_refined_" : "gpu_";
    const std::string kernel = spmv_kind == "warp" ? "warp" :
        "optimized_l" + std::to_string(spmv_config.lanes) + "_t" +
        std::to_string(spmv_config.threads) + "_b" + std::to_string(spmv_config.broadcast) +
        "_c" + std::to_string(spmv_config.max_blocks);
    return prefix + kernel + "_" + solver_method;
}

constexpr int kRunning = 0;
constexpr int kNumericalFailure = -1;
constexpr int kNonpositiveCurvature = -2;

static_assert(kCheckInterval % 2 == 0,
              "Graph interval must be even so rho pointer roles remain unchanged");

struct GpuCgResult {
    int iterations = 0;
    double residual_norm = std::numeric_limits<double>::infinity();
    double relative_residual = std::numeric_limits<double>::infinity();
    double solve_ms = 0.0;
    double download_ms = 0.0;
    std::string status = "numerical_failure";
    std::vector<double> x;
    fem::ExtendedVector x_extended;
    int refinement_steps = 0;
};

__global__ void dot_kernel(
    const double* a,
    const double* b,
    int n,
    double* out)
{
    constexpr unsigned int full_mask = 0xffffffffu;
    constexpr int warp_size = 32;

    double local = 0.0;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += blockDim.x * gridDim.x) {
        local += a[i] * b[i];
    }

    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        local += __shfl_down_sync(full_mask, local, offset);
    }

    __shared__ double warp_sums[kThreads / warp_size];

    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    if (lane == 0) {
        warp_sums[warp] = local;
    }

    __syncthreads();

    if (warp == 0) {
        local = (lane < kThreads / warp_size) ? warp_sums[lane] : 0.0;

        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            local += __shfl_down_sync(full_mask, local, offset);
        }

        if (lane == 0) {
            atomicAdd(out, local);
        }
    }
}

__global__ void initialize_pcg_kernel(
    int n,
    const double* r,
    const double* inverse_diagonal,
    double* z,
    double* p)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += blockDim.x * gridDim.x) {
        const double zi = inverse_diagonal[i] * r[i];
        z[i] = zi;
        p[i] = zi;
    }
}

__global__ void update_x_r_z_kernel(
    int n,
    double* x,
    double* r,
    double* z,
    const double* p,
    const double* Ap,
    const double* inverse_diagonal,
    const double* rho,
    const double* pAp,
    double* rho_new,
    double* rr_new,
    int* status)
{
    constexpr unsigned int full_mask = 0xffffffffu;
    constexpr int warp_size = 32;

    if (*status != kRunning) {
        return;
    }

    const double rho_value = *rho;
    const double denom = *pAp;

    if (!isfinite(rho_value) || rho_value <= 0.0 ||
        !isfinite(denom) || denom <= 0.0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *status = (isfinite(denom) && denom <= 0.0)
                ? kNonpositiveCurvature
                : kNumericalFailure;
        }
        return;
    }

    const double alpha = rho_value / denom;

    if (!isfinite(alpha)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *status = kNumericalFailure;
        }
        return;
    }

    double local_rho = 0.0;
    double local_rr = 0.0;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += blockDim.x * gridDim.x) {
        x[i] += alpha * p[i];

        const double new_r = r[i] - alpha * Ap[i];
        const double new_z = inverse_diagonal[i] * new_r;

        r[i] = new_r;
        z[i] = new_z;

        local_rho += new_r * new_z;
        local_rr += new_r * new_r;
    }

    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        local_rho += __shfl_down_sync(full_mask, local_rho, offset);
        local_rr += __shfl_down_sync(full_mask, local_rr, offset);
    }

    __shared__ double warp_rho_sums[kThreads / warp_size];
    __shared__ double warp_rr_sums[kThreads / warp_size];

    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    if (lane == 0) {
        warp_rho_sums[warp] = local_rho;
        warp_rr_sums[warp] = local_rr;
    }

    __syncthreads();

    if (warp == 0) {
        local_rho = (lane < kThreads / warp_size) ? warp_rho_sums[lane] : 0.0;
        local_rr = (lane < kThreads / warp_size) ? warp_rr_sums[lane] : 0.0;

        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            local_rho += __shfl_down_sync(full_mask, local_rho, offset);
            local_rr += __shfl_down_sync(full_mask, local_rr, offset);
        }

        if (lane == 0) {
            atomicAdd(rho_new, local_rho);
            atomicAdd(rr_new, local_rr);
        }
    }
}

__global__ void update_p_kernel(
    int n,
    const double* z,
    double* p,
    const double* rho,
    const double* rho_new,
    const double* rr_new,
    double tolerance_sq,
    int* status,
    int iteration)
{
    if (*status != kRunning) {
        return;
    }

    const double old_rho = *rho;
    const double new_rho = *rho_new;
    const double new_rr = *rr_new;

    if (!isfinite(new_rr) || new_rr < 0.0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *status = kNumericalFailure;
        }
        return;
    }

    if (new_rr <= tolerance_sq) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *status = iteration;
        }
        return;
    }

    if (!isfinite(old_rho) || old_rho <= 0.0 ||
        !isfinite(new_rho) || new_rho <= 0.0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *status = kNumericalFailure;
        }
        return;
    }

    const double beta = new_rho / old_rho;

    if (!isfinite(beta)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *status = kNumericalFailure;
        }
        return;
    }

    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += blockDim.x * gridDim.x) {
        p[i] = z[i] + beta * p[i];
    }
}

__global__ void residual_kernel(
    int n,
    const double* b,
    const double* Ax,
    double* r)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += blockDim.x * gridDim.x) {
        r[i] = b[i] - Ax[i];
    }
}

__global__ void restart_pcg_kernel(
    int n,
    const double* r,
    const double* inverse_diagonal,
    double* z,
    double* p,
    double* rho)
{
    constexpr unsigned int full_mask = 0xffffffffu;
    constexpr int warp_size = 32;

    double local_rho = 0.0;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += blockDim.x * gridDim.x) {
        const double zi = inverse_diagonal[i] * r[i];
        z[i] = zi;
        p[i] = zi;
        local_rho += r[i] * zi;
    }

    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        local_rho += __shfl_down_sync(full_mask, local_rho, offset);
    }

    __shared__ double warp_sums[kThreads / warp_size];

    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    if (lane == 0) {
        warp_sums[warp] = local_rho;
    }

    __syncthreads();

    if (warp == 0) {
        local_rho = (lane < kThreads / warp_size) ? warp_sums[lane] : 0.0;

        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            local_rho += __shfl_down_sync(full_mask, local_rho, offset);
        }

        if (lane == 0) {
            atomicAdd(rho, local_rho);
        }
    }
}

int blocks_for(int n)
{
    return std::max(
        1,
        std::min(kMaxDotBlocks, (n + kThreads - 1) / kThreads));
}

void device_dot(
    const double* a,
    const double* b,
    int n,
    double* out)
{
    CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(double)));

    dot_kernel<<<blocks_for(n), kThreads>>>(a, b, n, out);

    CUDA_CHECK(cudaGetLastError());
}

double stable_norm(const std::vector<double>& values)
{
    long double scale = 0.0L;
    long double sum = 1.0L;

    for (double v : values) {
        const long double mag = std::abs(static_cast<long double>(v));

        if (!std::isfinite(mag)) return std::numeric_limits<double>::infinity();

        if (mag == 0.0L) {
            continue;
        }

        if (mag > scale) {
            const long double ratio = scale / mag;
            sum = 1.0L + sum * ratio * ratio;
            scale = mag;
        } else {
            const long double ratio = mag / scale;
            sum += ratio * ratio;
        }
    }

    return scale == 0.0L
        ? 0.0
        : static_cast<double>(scale * std::sqrt(sum));
}

double cpu_relative_residual(
    const CSR& A,
    const std::vector<double>& b,
    const std::vector<double>& x)
{
    std::vector<double> Ax;
    spmv_serial(A, x, Ax);

    std::vector<double> r(b.size());

    for (std::size_t i = 0; i < b.size(); ++i) {
        r[i] = b[i] - Ax[i];
    }

    const double bnorm = stable_norm(b);
    const double rnorm = stable_norm(r);

    return bnorm > 0.0 ? rnorm / bnorm : rnorm;
}

std::vector<double> build_jacobi_inverse(const CSR& A)
{
    std::vector<double> inverse_diagonal(
        static_cast<std::size_t>(A.numRows), 0.0);

    for (int row = 0; row < A.numRows; ++row) {
        long double diagonal = 0.0L;

        for (int k = A.rowIdx[row]; k < A.rowIdx[row + 1]; ++k) {
            if (A.colIdx[k] == row) {
                diagonal += static_cast<long double>(A.vals[k]);
            }
        }

        if (!std::isfinite(diagonal) || diagonal <= 0.0L) {
            throw std::runtime_error(
                "Jacobi-PCG requires a finite positive diagonal");
        }

        const long double inverse = 1.0L / diagonal;

        if (!std::isfinite(inverse)) {
            throw std::runtime_error(
                "Jacobi inverse diagonal is not finite");
        }

        inverse_diagonal[static_cast<std::size_t>(row)] =
            static_cast<double>(inverse);
    }

    return inverse_diagonal;
}

struct DeviceProblem {
    int n = 0;
    int nnz = 0;

    int* rowIdx = nullptr;
    int* colIdx = nullptr;
    double* vals = nullptr;

    double* b = nullptr;
    double* x = nullptr;
    double* r = nullptr;
    double* z = nullptr;
    double* p = nullptr;
    double* Ap = nullptr;
    double* inverse_diagonal = nullptr;

    double* rho = nullptr;
    double* rho_new = nullptr;
    double* rr_new = nullptr;
    double* pAp = nullptr;

    int* status = nullptr;

    cudaStream_t graph_stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    bool graph_ready = false;

    double setup_ms = 0.0;
    double graph_setup_ms = 0.0;

    DeviceProblem(
        const CSR& A,
        const std::vector<double>& rhs)
    {
        n = A.numRows;
        nnz = static_cast<int>(A.vals.size());

        const auto start = std::chrono::steady_clock::now();
        TraceRange trace("gpu_setup_alloc_and_h2d");

        const std::vector<double> h_inverse_diagonal = solver_method == "cg"
            ? std::vector<double>(static_cast<std::size_t>(n), 1.0) : build_jacobi_inverse(A);

        CUDA_CHECK(cudaMalloc(
            &rowIdx,
            A.rowIdx.size() * sizeof(int)));

        CUDA_CHECK(cudaMalloc(
            &colIdx,
            A.colIdx.size() * sizeof(int)));

        CUDA_CHECK(cudaMalloc(
            &vals,
            A.vals.size() * sizeof(double)));

        CUDA_CHECK(cudaMalloc(
            &b,
            static_cast<std::size_t>(n) * sizeof(double)));

        CUDA_CHECK(cudaMalloc(
            &x,
            static_cast<std::size_t>(n) * sizeof(double)));

        CUDA_CHECK(cudaMalloc(
            &r,
            static_cast<std::size_t>(n) * sizeof(double)));

        CUDA_CHECK(cudaMalloc(
            &z,
            static_cast<std::size_t>(n) * sizeof(double)));

        CUDA_CHECK(cudaMalloc(
            &p,
            static_cast<std::size_t>(n) * sizeof(double)));

        CUDA_CHECK(cudaMalloc(
            &Ap,
            static_cast<std::size_t>(n) * sizeof(double)));

        CUDA_CHECK(cudaMalloc(
            &inverse_diagonal,
            static_cast<std::size_t>(n) * sizeof(double)));

        CUDA_CHECK(cudaMalloc(&rho, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&rho_new, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&rr_new, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&pAp, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&status, sizeof(int)));

        CUDA_CHECK(cudaMemcpy(
            rowIdx,
            A.rowIdx.data(),
            A.rowIdx.size() * sizeof(int),
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            colIdx,
            A.colIdx.data(),
            A.colIdx.size() * sizeof(int),
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            vals,
            A.vals.data(),
            A.vals.size() * sizeof(double),
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            b,
            rhs.data(),
            static_cast<std::size_t>(n) * sizeof(double),
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            inverse_diagonal,
            h_inverse_diagonal.data(),
            static_cast<std::size_t>(n) * sizeof(double),
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaStreamCreate(&graph_stream));
        CUDA_CHECK(cudaDeviceSynchronize());

        setup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    }

    DeviceProblem(const DeviceProblem&) = delete;
    DeviceProblem& operator=(const DeviceProblem&) = delete;

    ~DeviceProblem()
    {
        if (graph_exec) {
            cudaGraphExecDestroy(graph_exec);
        }

        if (graph) {
            cudaGraphDestroy(graph);
        }

        if (graph_stream) {
            cudaStreamDestroy(graph_stream);
        }

        cudaFree(rowIdx);
        cudaFree(colIdx);
        cudaFree(vals);
        cudaFree(b);
        cudaFree(x);
        cudaFree(r);
        cudaFree(z);
        cudaFree(p);
        cudaFree(Ap);
        cudaFree(inverse_diagonal);
        cudaFree(rho);
        cudaFree(rho_new);
        cudaFree(rr_new);
        cudaFree(pAp);
        cudaFree(status);
    }

    void reset(int blocks)
    {
        const std::size_t bytes =
            static_cast<std::size_t>(n) * sizeof(double);

        CUDA_CHECK(cudaMemsetAsync(x, 0, bytes));

        CUDA_CHECK(cudaMemcpyAsync(
            r,
            b,
            bytes,
            cudaMemcpyDeviceToDevice));

        initialize_pcg_kernel<<<blocks, kThreads>>>(
            n, r, inverse_diagonal, z, p);

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemsetAsync(
            status,
            0,
            sizeof(int)));
    }

    void build_graph(
        double tolerance_sq,
        int blocks)
    {
        if (graph_ready) {
            return;
        }

        const auto graph_start = std::chrono::steady_clock::now();
        TraceRange trace("cuda_graph_setup");

        CUDA_CHECK(cudaStreamBeginCapture(
            graph_stream,
            cudaStreamCaptureModeGlobal));

        for (int step = 0; step < kCheckInterval; ++step) {
            CUDA_CHECK(cudaMemsetAsync(
                pAp,
                0,
                sizeof(double),
                graph_stream));

            solver_spmv_dot(
                n, rowIdx, colIdx, vals, p, Ap, pAp, graph_stream);

            CUDA_CHECK(cudaMemsetAsync(
                rho_new,
                0,
                sizeof(double),
                graph_stream));

            CUDA_CHECK(cudaMemsetAsync(
                rr_new,
                0,
                sizeof(double),
                graph_stream));

            update_x_r_z_kernel<<<blocks, kThreads, 0, graph_stream>>>(
                n, x, r, z, p, Ap, inverse_diagonal,
                rho, pAp, rho_new, rr_new, status);

            update_p_kernel<<<blocks, kThreads, 0, graph_stream>>>(
                n, z, p, rho, rho_new, rr_new,
                tolerance_sq, status, step + 1);

            std::swap(rho, rho_new);
        }

        CUDA_CHECK(cudaStreamEndCapture(
            graph_stream,
            &graph));

        CUDA_CHECK(cudaGraphInstantiate(
            &graph_exec,
            graph,
            nullptr,
            nullptr,
            0));

        graph_ready = true;
        graph_setup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - graph_start).count();
    }
};

GpuCgResult solve_gpu(
    DeviceProblem& d,
    const CSR& A,
    const std::vector<double>& rhs,
    double tolerance_override = -1.0,
    int iteration_budget = -1)
{
    GpuCgResult result;

    const int n = d.n;
    const int blocks = blocks_for(n);
    double* const starting_rho = d.rho;

    const double bnorm = stable_norm(rhs);
    const double tolerance = tolerance_override >= 0 ? tolerance_override : std::max(kAtol, kRtol * bnorm);
    const int budget = iteration_budget >= 0 ? iteration_budget : kMaxIterations;
    const double tolerance_sq = tolerance * tolerance;

    d.build_graph(tolerance_sq, blocks);

    const auto start = std::chrono::steady_clock::now();

    {
    TraceRange trace("gpu_iterations_and_host_waits");

    d.reset(blocks);

    device_dot(d.r, d.r, n, d.rr_new);
    device_dot(d.r, d.z, n, d.rho);

    double h_rr = 0.0;
    double h_rho = 0.0;

    CUDA_CHECK(cudaMemcpyAsync(
        &h_rr,
        d.rr_new,
        sizeof(double),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpyAsync(
        &h_rho,
        d.rho,
        sizeof(double),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaStreamSynchronize(0));

    if (!std::isfinite(h_rr) || h_rr < 0.0) {
        result.status = "numerical_failure";
    } else if (std::sqrt(h_rr) <= tolerance) {
        result.status = "converged";
    } else if (!std::isfinite(h_rho) || h_rho <= 0.0) {
        result.status = "numerical_failure";
    } else {
        result.status = "max_iterations";

        d.build_graph(tolerance_sq, blocks);

        int completed = 0;

        while (completed < budget) {
            const int steps = std::min(kCheckInterval, budget - completed);
            if (steps == kCheckInterval) {
                CUDA_CHECK(cudaGraphLaunch(d.graph_exec, d.graph_stream));
            } else {
                // A short final interval also handles residual restarts without
                // exceeding the user's iteration budget. Reuse the same kernels.
                for (int step = 0; step < steps; ++step) {
                    CUDA_CHECK(cudaMemsetAsync(d.pAp, 0, sizeof(double), d.graph_stream));
                    solver_spmv_dot(n, d.rowIdx, d.colIdx, d.vals, d.p, d.Ap,
                                  d.pAp, d.graph_stream);
                    CUDA_CHECK(cudaMemsetAsync(d.rho_new, 0, sizeof(double), d.graph_stream));
                    CUDA_CHECK(cudaMemsetAsync(d.rr_new, 0, sizeof(double), d.graph_stream));
                    update_x_r_z_kernel<<<blocks, kThreads, 0, d.graph_stream>>>(
                        n, d.x, d.r, d.z, d.p, d.Ap, d.inverse_diagonal,
                        d.rho, d.pAp, d.rho_new, d.rr_new, d.status);
                    update_p_kernel<<<blocks, kThreads, 0, d.graph_stream>>>(
                        n, d.z, d.p, d.rho, d.rho_new, d.rr_new,
                        tolerance_sq, d.status, step + 1);
                    CUDA_CHECK(cudaGetLastError());
                    std::swap(d.rho, d.rho_new);
                }
            }

            int h_status = kRunning;

            CUDA_CHECK(cudaMemcpyAsync(
                &h_status,
                d.status,
                sizeof(int),
                cudaMemcpyDeviceToHost,
                d.graph_stream));

            CUDA_CHECK(cudaStreamSynchronize(d.graph_stream));

            if (h_status == kNonpositiveCurvature) {
                completed += steps;
                result.iterations = completed;
                result.status = "nonpositive_curvature";
                break;
            }

            if (h_status == kNumericalFailure) {
                completed += steps;
                result.iterations = completed;
                result.status = "numerical_failure";
                break;
            }

            if (h_status > 0) {
                result.iterations = completed + h_status;

                solver_spmv(
                    n,
                    d.rowIdx,
                    d.colIdx,
                    d.vals,
                    d.x,
                    d.Ap);

                CUDA_CHECK(cudaGetLastError());

                residual_kernel<<<blocks, kThreads>>>(
                    n,
                    d.b,
                    d.Ap,
                    d.r);

                CUDA_CHECK(cudaGetLastError());

                device_dot(d.r, d.r, n, d.rr_new);

                double h_true_rr = 0.0;

                CUDA_CHECK(cudaMemcpyAsync(
                    &h_true_rr,
                    d.rr_new,
                    sizeof(double),
                    cudaMemcpyDeviceToHost));

                CUDA_CHECK(cudaStreamSynchronize(0));

                if (!std::isfinite(h_true_rr) || h_true_rr < 0.0) {
                    result.status = "numerical_failure";
                    break;
                }

                if (std::sqrt(h_true_rr) <= tolerance) {
                    result.status = "converged";
                    break;
                }

                CUDA_CHECK(cudaMemsetAsync(
                    d.rho,
                    0,
                    sizeof(double)));

                restart_pcg_kernel<<<blocks, kThreads>>>(
                    n, d.r, d.inverse_diagonal, d.z, d.p, d.rho);

                CUDA_CHECK(cudaGetLastError());

                CUDA_CHECK(cudaMemsetAsync(
                    d.status,
                    0,
                    sizeof(int)));

                CUDA_CHECK(cudaStreamSynchronize(0));

                completed += h_status;
                continue;
            }

            completed += steps;
            result.iterations = completed;
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    result.solve_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();

    // A short odd interval swaps host pointer roles; the cached graph retains
    // its original addresses for the next solve.
    if (d.rho != starting_rho) std::swap(d.rho, d.rho_new);
    }

    const auto download_start = std::chrono::steady_clock::now();
    result.x.resize(static_cast<std::size_t>(n));

    {
    TraceRange trace("solution_d2h");
    CUDA_CHECK(cudaMemcpy(
        result.x.data(),
        d.x,
        static_cast<std::size_t>(n) * sizeof(double),
        cudaMemcpyDeviceToHost));
    }

    result.download_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - download_start).count();

    return result;
}

// Host-assisted mixed-precision refinement. Matrix and FP64 correction solves
// stay on the GPU; residuals and the accumulated solution use host long double.
GpuCgResult solve_gpu_refined(DeviceProblem& device, const CSR& a,
                              const std::vector<double>& rhs) {
    if (std::numeric_limits<long double>::digits <= std::numeric_limits<double>::digits)
        throw std::runtime_error("Refined PCG requires long double wider than double");
    constexpr double inner_tolerance = 1e-2;
    device.build_graph(inner_tolerance * inner_tolerance, blocks_for(device.n));
    const auto start = std::chrono::steady_clock::now();
    GpuCgResult result;
    result.x_extended.assign(rhs.size(), 0.0L);
    const long double b_norm = fem::extended_vector_norm(fem::ExtendedVector(rhs.begin(), rhs.end()));
    const long double tolerance = std::max(static_cast<long double>(kAtol), kRtol * b_norm);
    auto finish = [&](const char* status) {
        const long double actual = fem::true_residual_norm_extended(a, rhs, result.x_extended);
        result.residual_norm = static_cast<double>(actual);
        result.relative_residual = static_cast<double>(b_norm > 0 ? actual / b_norm : actual);
        result.status = std::isfinite(actual) && actual <= tolerance ? "converged" : status;
        result.x.resize(rhs.size());
        for (std::size_t i = 0; i < rhs.size(); ++i)
            result.x[i] = static_cast<double>(result.x_extended[i]);
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        // Correction downloads are reported separately, without double counting.
        result.solve_ms = std::max(0.0, wall_ms - result.download_ms);
        return result;
    };
    constexpr int max_refinements = 12;
    for (int outer = 0; outer <= max_refinements; ++outer) {
        const auto r = fem::extended_residual(a, rhs, result.x_extended);
        const long double r_norm = fem::extended_vector_norm(r);
        if (!std::isfinite(r_norm)) return finish("numerical_failure");
        if (r_norm <= tolerance) return finish("converged");
        if (result.iterations >= kMaxIterations) return finish("max_iterations");
        if (outer == max_refinements) return finish("precision_limit");
        std::vector<double> normalized_rhs(r.size());
        for (std::size_t i = 0; i < r.size(); ++i)
            normalized_rhs[i] = static_cast<double>(r[i] / r_norm);
        CUDA_CHECK(cudaMemcpy(device.b, normalized_rhs.data(), normalized_rhs.size() * sizeof(double),
                              cudaMemcpyHostToDevice));
        const auto inner = solve_gpu(device, a, normalized_rhs, inner_tolerance,
                                     kMaxIterations - result.iterations);
        result.iterations += inner.iterations;
        result.download_ms += inner.download_ms;
        if (inner.status != "converged" && inner.status != "max_iterations")
            return finish(inner.status.c_str());
        if (!std::all_of(inner.x.begin(), inner.x.end(), [](double v) { return std::isfinite(v); }))
            return finish("numerical_failure");
        for (std::size_t i = 0; i < result.x_extended.size(); ++i)
            result.x_extended[i] += r_norm * static_cast<long double>(inner.x[i]);
        ++result.refinement_steps;
    }
    return finish("precision_limit");
}

void write_header(std::ofstream& out)
{
    out << std::setprecision(17);
    out
        << "matrix,n,nnz,ordering,backend,"
           "repeat,solve_ms,iterations,"
           "relative_residual,status,correct,"
           "reordering_ms,rhs_permutation_ms,"
           "gpu_setup_ms,solve_plus_setup_ms,"
           "accounted_total_ms,rtol,atol,"
           "max_iterations,solver,rhs,graph_setup_ms,solution_download_ms,verification_ms,verified_solve_ms,"
           "solution_precision,refinement_steps,residual_precision,spmv_kernel,lanes,block_threads,broadcast,max_blocks\n";
}

bool run_ordering(
    const std::string& matrix_name,
    const char* ordering,
    const CSR& A,
    const std::vector<double>& rhs,
    double reordering_ms,
    double rhs_permutation_ms,
    const CSR& original,
    const std::vector<double>& original_rhs,
    const std::vector<int>& new_to_old,
    std::ofstream& out)
{
    TraceRange ordering_trace(ordering);
    DeviceProblem device(A, rhs);
    bool all_correct = true;
    auto solve = [&] {
        return solver_method == "jacobi_pcg_refined" ? solve_gpu_refined(device, A, rhs) : solve_gpu(device, A, rhs);
    };
    auto verify = [&](GpuCgResult& result) {
        TraceRange trace("host_original_system_verification");
        if (!result.x_extended.empty()) {
            auto restored = result.x_extended;
            if (!new_to_old.empty()) {
                if (new_to_old.size() != restored.size())
                    throw std::invalid_argument("Permutation dimension mismatch");
                for (std::size_t i = 0; i < restored.size(); ++i)
                    restored[static_cast<std::size_t>(new_to_old[i])] = result.x_extended[i];
            }
            const long double residual = fem::true_residual_norm_extended(original, original_rhs, restored);
            const long double b_norm = fem::extended_vector_norm(fem::ExtendedVector(original_rhs.begin(), original_rhs.end()));
            result.residual_norm = static_cast<double>(residual);
            result.relative_residual = static_cast<double>(b_norm > 0 ? residual / b_norm : residual);
            const bool correct = result.status == "converged" && std::isfinite(residual) &&
                residual <= std::max(static_cast<long double>(kAtol), kRtol * b_norm);
            if (!correct && result.status == "converged") result.status = "numerical_failure";
            return correct;
        }
        auto restored = result.x;
        if (!new_to_old.empty()) {
            if (new_to_old.size() != restored.size())
                throw std::invalid_argument("Permutation dimension mismatch");
            for (std::size_t i = 0; i < restored.size(); ++i)
                restored[static_cast<std::size_t>(new_to_old[i])] = result.x[i];
        }
        const bool finite = std::all_of(restored.begin(), restored.end(),
                                       [](double v) { return std::isfinite(v); });
        result.relative_residual = finite ? cpu_relative_residual(original, original_rhs, restored)
            : std::numeric_limits<double>::infinity();
        result.residual_norm = result.relative_residual * stable_norm(original_rhs);
        const bool correct = result.status == "converged" &&
            std::isfinite(result.relative_residual) && result.relative_residual <= kRtol;
        if (!correct && result.status == "converged") result.status = "numerical_failure";
        return correct;
    };

    std::printf(
        "%s / %s: n=%d nnz=%zu setup=%.3f ms\n",
        matrix_name.c_str(),
        ordering,
        A.numRows,
        A.vals.size(),
        device.setup_ms);

    for (int w = 0; w < kWarmups; ++w) {
        GpuCgResult warm = solve();
        all_correct = verify(warm) && all_correct;

        std::printf(
            "  warmup: %s, %d iterations, rel=%.3e\n",
            warm.status.c_str(),
            warm.iterations,
            warm.relative_residual);
    }

    const bool warmups_correct = all_correct;
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
        GpuCgResult result = solve();
        const auto verification_start = std::chrono::steady_clock::now();
        const bool correct = verify(result) && warmups_correct;
        const double verification_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - verification_start).count();
        all_correct = correct && all_correct;

        const double solve_plus_setup =
            result.solve_ms + device.setup_ms;

        const double accounted_total =
            solve_plus_setup +
            reordering_ms +
            rhs_permutation_ms + device.graph_setup_ms + result.download_ms + verification_ms;

        out
            << '"' << matrix_name << '"'
            << ',' << A.numRows
            << ',' << A.vals.size()
            << ',' << ordering
            << ',' << backend_label()
            << ',' << repeat
            << ',' << result.solve_ms
            << ',' << result.iterations
            << ',' << result.relative_residual
            << ',' << result.status
            << ',' << (correct ? 1 : 0)
            << ',' << reordering_ms
            << ',' << rhs_permutation_ms
            << ',' << device.setup_ms
            << ',' << solve_plus_setup
            << ',' << accounted_total
            << ',' << kRtol
            << ',' << kAtol
            << ',' << kMaxIterations
            << ',' << solver_method
            << ',' << rhs_kind
            << ',' << device.graph_setup_ms
            << ',' << result.download_ms
            << ',' << verification_ms
            << ',' << result.solve_ms + result.download_ms + verification_ms
            << ',' << (result.x_extended.empty() ? "fp64" : "host_extended")
            << ',' << result.refinement_steps
            << ',' << (result.x_extended.empty() ? "fp64_spmv" : "compensated_long_double")
            << ',' << spmv_kind
            << ',' << (spmv_kind == "warp" ? 32 : spmv_config.lanes)
            << ',' << (spmv_kind == "warp" ? 256 : spmv_config.threads)
            << ',' << (spmv_kind == "optimized" && spmv_config.broadcast)
            << ',' << (spmv_kind == "warp" ? 0 : spmv_config.max_blocks)
            << '\n';

        out.flush();
        if (!out) throw std::runtime_error("Failed writing benchmark CSV");

        std::printf(
            "  repeat %d: %.3f ms, "
            "%d iterations, rel=%.3e, %s%s\n",
            repeat,
            result.solve_ms,
            result.iterations,
            result.relative_residual,
            result.status.c_str(),
            correct ? " [OK]" : " [FAIL]");
    }
    return all_correct;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::fprintf(
            stderr,
            "Usage: %s INPUT.mtx OUTPUT.csv [--solver cg|jacobi_pcg|jacobi_pcg_refined] "
            "[--max-iterations N] [--repeats N] [--warmups N] "
            "[--rtol R] [--rhs ones|known] [--spmv warp|optimized] "
            "[--lanes 2|4|8|16|32] [--block-threads 128|256|512] [--broadcast 0|1] [--max-blocks N]\n",
            argv[0]);

        return 1;
    }

    try {
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 == argc) throw std::invalid_argument("Missing value for " + flag);
            const std::string value = argv[++i];
            std::size_t consumed = 0;
            auto integer = [&] {
                const int result = std::stoi(value, &consumed);
                if (consumed != value.size()) throw std::invalid_argument("Invalid integer: " + value);
                return result;
            };
            if (flag == "--solver") solver_method = value;
            else if (flag == "--rhs") rhs_kind = value;
            else if (flag == "--spmv") spmv_kind = value;
            else if (flag == "--lanes") spmv_config.lanes = integer();
            else if (flag == "--block-threads") spmv_config.threads = integer();
            else if (flag == "--max-blocks") spmv_config.max_blocks = integer();
            else if (flag == "--broadcast") {
                const int v = integer();
                if (v != 0 && v != 1) throw std::invalid_argument("Broadcast must be 0 or 1");
                spmv_config.broadcast = v;
            }
            else if (flag == "--max-iterations") kMaxIterations = integer();
            else if (flag == "--repeats") kRepeats = integer();
            else if (flag == "--warmups") kWarmups = integer();
            else if (flag == "--rtol") {
                kRtol = std::stod(value, &consumed);
                if (consumed != value.size()) throw std::invalid_argument("Invalid tolerance");
            } else throw std::invalid_argument("Unknown option: " + flag);
        }
        if ((solver_method != "cg" && solver_method != "jacobi_pcg" && solver_method != "jacobi_pcg_refined") ||
            (rhs_kind != "ones" && rhs_kind != "known") || kMaxIterations < 0 ||
            kRepeats < 1 || kWarmups < 0 ||
            !std::isfinite(kRtol) || kRtol < 0)
            throw std::invalid_argument("Invalid solver or run settings");
        if ((spmv_kind != "warp" && spmv_kind != "optimized") ||
            (spmv_config.lanes != 2 && spmv_config.lanes != 4 && spmv_config.lanes != 8 &&
             spmv_config.lanes != 16 && spmv_config.lanes != 32) ||
            (spmv_config.threads != 128 && spmv_config.threads != 256 && spmv_config.threads != 512) ||
            spmv_config.max_blocks < 0)
            throw std::invalid_argument("Invalid SpMV configuration");
        TraceRange application_trace("application");
        {
            TraceRange trace("cuda_context_initialization");
            CUDA_CHECK(cudaFree(0));
        }

        int device_id = 0;
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDevice(&device_id));
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device_id));
        std::printf("GPU: %s; memory: %.0f MiB; CUDA runtime: %d; solver: %s; rhs: %s\n",
                    properties.name, properties.totalGlobalMem / (1024.0 * 1024.0),
                    CUDART_VERSION, solver_method.c_str(), rhs_kind.c_str());

        const std::string input = argv[1];
        const std::string output = argv[2];

        const std::string matrix_name =
            std::filesystem::path(input).stem().string();

        const CSR original = [&] {
            TraceRange trace("cpu_matrix_read_and_csr");
            return convert_COO_CSR(read_mtx(input));
        }();

        if (original.numRows <= 0 ||
            original.numRows != original.numCols) {
            throw std::runtime_error(
                "PCG requires a nonempty square matrix");
        }

        std::vector<double> rhs(
            static_cast<std::size_t>(original.numRows),
            1.0);
        if (rhs_kind == "known") {
            std::vector<double> known_solution(rhs.size());
            for (std::size_t i = 0; i < known_solution.size(); ++i)
                known_solution[i] = 1.0 + static_cast<double>(i % 7) / 7.0;
            spmv_serial(original, known_solution, rhs);
        }

        nvtxRangePushA("cpu_rcm_and_rhs_permutation");
        const auto rcm_start =
            std::chrono::steady_clock::now();

        const auto permutation =
            compute_rcm(original);

        const CSR reordered =
            apply_rcm(original, permutation);

        const double rcm_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - rcm_start).count();

        const auto rhs_start =
            std::chrono::steady_clock::now();

        const std::vector<double> reordered_rhs =
            permute_vector(rhs, permutation);

        const double rhs_permutation_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - rhs_start).count();
        nvtxRangePop();

        std::ofstream out(output);

        if (!out) {
            throw std::runtime_error(
                "Could not open output CSV: " + output);
        }

        write_header(out);

        std::printf(
            "%s: bandwidth %d -> %d; RCM %.3f ms\n",
            matrix_name.c_str(),
            matrix_bandwidth(original),
            matrix_bandwidth(reordered),
            rcm_ms);

        const bool original_correct = run_ordering(
            matrix_name,
            "original",
            original,
            rhs,
            0.0,
            0.0,
            original,
            rhs,
            {},
            out);

        const bool reordered_correct = run_ordering(
            matrix_name,
            "reordered",
            reordered,
            reordered_rhs,
            rcm_ms,
            rhs_permutation_ms,
            original,
            rhs,
            permutation,
            out);

        return original_correct && reordered_correct ? 0 : 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
