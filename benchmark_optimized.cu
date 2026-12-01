
#include "read_mtx.h"
#include "spmv.h"
#include "spmv_kernels.cuh"
#include "spmv_optimized.cuh"

#include <cusparse.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <iomanip>
#include <random>
#include <stdexcept>
#include <vector>
#include <limits>
#include <string>

#define CUDA(call)                                      \
    do {                                                \
        auto e = (call);                                \
        if (e != cudaSuccess)                           \
            throw std::runtime_error(                   \
                cudaGetErrorString(e));                 \
    } while (0)

#define SP(call)                                        \
    do {                                                \
        auto e = (call);                                \
        if (e != CUSPARSE_STATUS_SUCCESS)                \
            throw std::runtime_error(                   \
                "cuSPARSE error: " +                    \
                std::to_string((int)e));                 \
    } while (0)

// RAII wrapper for GPU memory.

template<class T>
struct Buffer {

    T* p = nullptr;

    explicit Buffer(size_t n) {
        CUDA(cudaMalloc(
            &p,
            std::max(size_t(1), n) * sizeof(T)
        ));
    }

    ~Buffer() {
        cudaFree(p);
    }

    Buffer(const Buffer&) = delete;

    void upload(const std::vector<T>& v) {

        if (!v.empty()) {
            CUDA(cudaMemcpy(
                p,
                v.data(),
                v.size() * sizeof(T),
                cudaMemcpyHostToDevice
            ));
        }
    }
};

using Fn = std::function<void()>;

// Measure median execution time using CUDA events.

double time_ms(const Fn& f, int repeats = 21, int warmups = 3) {

    // Warmup launches.

    for (int i = 0; i < warmups; ++i) {
        f();
    }

    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());

    cudaEvent_t a, b;

    CUDA(cudaEventCreate(&a));
    CUDA(cudaEventCreate(&b));

    std::vector<float> t;

    for (int i = 0; i < repeats; ++i) {

        CUDA(cudaEventRecord(a));

        f();

        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(b));
        CUDA(cudaEventSynchronize(b));

        float ms;

        CUDA(cudaEventElapsedTime(&ms, a, b));

        t.push_back(ms);
    }

    CUDA(cudaEventDestroy(a));
    CUDA(cudaEventDestroy(b));

    std::sort(t.begin(), t.end());

    return t[t.size() / 2];
}

int main(int argc, char** argv) {

    try {

        if (argc < 2) {
            std::cerr
                << "Usage: ./benchmark_optimized matrix.mtx [--kernel naive|warp|optimized|warp_dot|optimized_dot] "
                   "[--lanes N] [--threads N] [--broadcast 0|1] [--max-blocks N] "
                   "[--once] [--repeats N] [--warmups N]\n";

            return 1;
        }

        std::string selected_kernel;
        SpmvConfig selected_config;
        bool once = false;
        int repeats = 21, warmups = 3;
        for (int i = 2; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--once") { once = true; continue; }
            if (i + 1 == argc) throw std::invalid_argument("Missing value for " + flag);
            const std::string value = argv[++i];
            if (flag == "--kernel") { selected_kernel = value; continue; }
            std::size_t used = 0;
            const int v = std::stoi(value, &used);
            if (used != value.size()) throw std::invalid_argument("Invalid integer");
            if (flag == "--lanes") selected_config.lanes = v;
            else if (flag == "--threads") selected_config.threads = v;
            else if (flag == "--max-blocks") selected_config.max_blocks = v;
            else if (flag == "--repeats") repeats = v;
            else if (flag == "--warmups") warmups = v;
            else if (flag == "--broadcast" && (v == 0 || v == 1)) selected_config.broadcast = v;
            else throw std::invalid_argument("Invalid option " + flag);
        }
        if (repeats < 1 || warmups < 0 || selected_config.max_blocks < 0 ||
            (selected_config.lanes != 2 && selected_config.lanes != 4 && selected_config.lanes != 8 &&
             selected_config.lanes != 16 && selected_config.lanes != 32) ||
            (selected_config.threads != 128 && selected_config.threads != 256 && selected_config.threads != 512))
            throw std::invalid_argument("Invalid benchmark settings");
        if (once && selected_kernel.empty())
            throw std::invalid_argument("--once requires --kernel");

        // Read the matrix using the existing reader.

        CSR A = convert_COO_CSR(
            read_mtx(argv[1])
        );

        int n = A.numRows;
        int m = A.numCols;

        size_t nz = A.vals.size();

        if (
            n <= 0 ||
            m <= 0 ||
            nz == 0 ||
            nz > static_cast<size_t>(
                std::numeric_limits<int>::max()
            )
        ) {
            throw std::runtime_error(
                "Requires nonempty CSR with 32-bit indices"
            );
        }

        // Generate a reproducible input vector.

        std::mt19937 gen(379);

        std::uniform_real_distribution<double>
            dist(-1.0, 1.0);

        std::vector<double> x(m);
        std::vector<double> ref;
        std::vector<double> got(n);

        for (auto& v : x) {
            v = dist(gen);
        }

        // Compute CPU reference.

        spmv_serial(A, x, ref);

        // Allocate device buffers.

        Buffer<int> r(A.rowIdx.size());
        Buffer<int> c(nz);

        Buffer<double> a(nz);
        Buffer<double> dx(m);
        Buffer<double> y(n);
        Buffer<double> dot(1);

        r.upload(A.rowIdx);
        c.upload(A.colIdx);
        a.upload(A.vals);
        dx.upload(x);

        // Print device and matrix information.

        int dev;
        cudaDeviceProp prop;

        CUDA(cudaGetDevice(&dev));
        CUDA(cudaGetDeviceProperties(&prop, dev));

        std::cerr
            << prop.name
            << " rows=" << n
            << " nnz=" << nz
            << " avg=" << double(nz) / n
            << "\n";

        // Calculate error scales for correctness checks.
        // Absolute product sums account for cancellation.

        std::vector<long double> scale(n, 1.0L);

        long double expected_dot = 0.0L;
        long double dot_scale = 1.0L;

        for (int i = 0; i < n; ++i) {

            for (int k = A.rowIdx[i];
                 k < A.rowIdx[i + 1];
                 ++k) {

                scale[i] += std::abs(
                    (long double)A.vals[k]
                    * x[A.colIdx[k]]
                );
            }

            if (n == m) {

                expected_dot +=
                    (long double)x[i] * ref[i];

                dot_scale +=
                    std::abs((long double)x[i])
                    * scale[i];
            }
        }

        // Verify GPU results against CPU results.

        auto check = [&](const Fn& f, bool fused) {

            f();

            CUDA(cudaGetLastError());
            CUDA(cudaDeviceSynchronize());

            CUDA(cudaMemcpy(
                got.data(),
                y.p,
                n * sizeof(double),
                cudaMemcpyDeviceToHost
            ));

            for (int i = 0; i < n; ++i) {

                if (
                    !std::isfinite(got[i]) ||
                    !std::isfinite(ref[i]) ||
                    std::abs(
                        (long double)got[i] - ref[i]
                    ) > 1e-10L * scale[i]
                ) {
                    throw std::runtime_error(
                        "SpMV mismatch at row "
                        + std::to_string(i)
                    );
                }
            }

            if (fused) {

                double d;

                CUDA(cudaMemcpy(
                    &d,
                    dot.p,
                    sizeof(d),
                    cudaMemcpyDeviceToHost
                ));

                if (
                    !std::isfinite(d) ||
                    std::abs(
                        (long double)d - expected_dot
                    ) > 1e-10L * dot_scale
                ) {
                    throw std::runtime_error(
                        "Dot mismatch"
                    );
                }
            }
        };

        // CSV output header.

        std::cout
            << "kernel,lanes,threads,broadcast,"
            << "max_blocks,median_ms,gflops\n"
            << std::setprecision(9);

        // Run correctness checks and benchmark one variant.

        auto run = [&](
            const std::string& name,
            SpmvConfig cfg,
            const Fn& f,
            bool fused = false
        ) {

            check(f, fused);

            if (once) {
                // A single checked launch for sanitizer/profiler use. No timing claim.
                std::cout << name << ',' << cfg.lanes << ',' << cfg.threads << ','
                          << cfg.broadcast << ',' << cfg.max_blocks << ",,\n";
                std::cerr << "PASS single checked launch: " << name << '\n';
                return 0.0;
            }

            double ms = time_ms(f, repeats, warmups);

            double flops =
                2.0 * nz +
                (fused ? 2.0 * n : 0.0);

            double gflops = flops / (ms * 1e6);

            std::cout
                << name << ','
                << cfg.lanes << ','
                << cfg.threads << ','
                << cfg.broadcast << ','
                << cfg.max_blocks << ','
                << ms << ','
                << gflops << '\n';

            return ms;
        };

        if (!selected_kernel.empty()) {
            const bool fused = selected_kernel == "warp_dot" || selected_kernel == "optimized_dot";
            if (fused && n != m) throw std::invalid_argument("Fused dot requires a square matrix");
            Fn f;
            if (selected_kernel == "naive")
                f = [&] { spmv_naive(n,r.p,c.p,a.p,dx.p,y.p); };
            else if (selected_kernel == "warp")
                f = [&] { spmv_warp(n,r.p,c.p,a.p,dx.p,y.p); };
            else if (selected_kernel == "optimized")
                f = [&] { spmv_optimized(n,r.p,c.p,a.p,dx.p,y.p,selected_config); };
            else if (selected_kernel == "warp_dot")
                f = [&] { CUDA(cudaMemsetAsync(dot.p,0,sizeof(double)));
                          spmv_warp_dot(n,r.p,c.p,a.p,dx.p,y.p,dot.p); };
            else if (selected_kernel == "optimized_dot")
                f = [&] { CUDA(cudaMemsetAsync(dot.p,0,sizeof(double)));
                          spmv_optimized_dot(n,r.p,c.p,a.p,dx.p,y.p,dot.p,selected_config); };
            else throw std::invalid_argument("Unknown kernel " + selected_kernel);
            SpmvConfig effective = selected_config;
            if (selected_kernel == "naive") effective = {1,256,false,0};
            else if (selected_kernel == "warp" || selected_kernel == "warp_dot") effective = {32,256,false,0};
            run(selected_kernel, effective, f, fused);
            return 0;
        }

        // Existing naive CUDA baseline.

        run(
            "naive",
            {1, 256, false, 0},
            [&] {
                spmv_naive(
                    n, r.p, c.p, a.p, dx.p, y.p
                );
            }
        );

        // Existing warp-per-row CUDA baseline.

        run(
            "warp",
            {32, 256, false, 0},
            [&] {
                spmv_warp(
                    n, r.p, c.p, a.p, dx.p, y.p
                );
            }
        );

        // Initialize cuSPARSE baseline.

        cusparseHandle_t h;
        cusparseSpMatDescr_t mat;
        cusparseDnVecDescr_t vx, vy;

        SP(cusparseCreate(&h));

        SP(cusparseCreateCsr(
            &mat,
            n,
            m,
            nz,
            r.p,
            c.p,
            a.p,
            CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO,
            CUDA_R_64F
        ));

        SP(cusparseCreateDnVec(
            &vx,
            m,
            dx.p,
            CUDA_R_64F
        ));

        SP(cusparseCreateDnVec(
            &vy,
            n,
            y.p,
            CUDA_R_64F
        ));

        double alpha = 1.0;
        double beta = 0.0;

        size_t bytes = 0;

        SP(cusparseSpMV_bufferSize(
            h,
            CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha,
            mat,
            vx,
            &beta,
            vy,
            CUDA_R_64F,
            CUSPARSE_SPMV_CSR_ALG1,
            &bytes
        ));

        Buffer<char> work(bytes);

        // Benchmark cuSPARSE.

        run(
            "cusparse",
            {0, 0, false, 0},
            [&] {
                SP(cusparseSpMV(
                    h,
                    CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha,
                    mat,
                    vx,
                    &beta,
                    vy,
                    CUDA_R_64F,
                    CUSPARSE_SPMV_CSR_ALG1,
                    work.p
                ));
            }
        );

        SP(cusparseDestroyDnVec(vx));
        SP(cusparseDestroyDnVec(vy));
        SP(cusparseDestroySpMat(mat));
        SP(cusparseDestroy(h));

        // Track the fastest configurations.

        SpmvConfig best;
        SpmvConfig best_fused;

        double fastest = INFINITY;
        double fastest_fused = INFINITY;

        // Sweep all optimization parameters.

        for (int lanes : {2, 4, 8, 16, 32}) {

            for (int threads : {128, 256, 512}) {

                for (bool broadcast : {false, true}) {

                    for (int cap : {
                        0,
                        prop.multiProcessorCount * 4
                    }) {

                        SpmvConfig cfg {
                            lanes,
                            threads,
                            broadcast,
                            cap
                        };

                        // Standalone optimized SpMV.

                        double ms = run(
                            "optimized",
                            cfg,
                            [&] {
                                spmv_optimized(
                                    n,
                                    r.p,
                                    c.p,
                                    a.p,
                                    dx.p,
                                    y.p,
                                    cfg
                                );
                            }
                        );

                        if (ms < fastest) {
                            fastest = ms;
                            best = cfg;
                        }

                        // Fused SpMV + dot product.
                        // Only applicable to square matrices.

                        if (n == m) {

                            double fm = run(
                                "optimized_dot",
                                cfg,
                                [&] {

                                    CUDA(cudaMemsetAsync(
                                        dot.p,
                                        0,
                                        sizeof(double)
                                    ));

                                    spmv_optimized_dot(
                                        n,
                                        r.p,
                                        c.p,
                                        a.p,
                                        dx.p,
                                        y.p,
                                        dot.p,
                                        cfg
                                    );
                                },
                                true
                            );

                            if (fm < fastest_fused) {
                                fastest_fused = fm;
                                best_fused = cfg;
                            }
                        }
                    }
                }
            }
        }

        // Existing fused warp-per-row baseline.

        if (n == m) {

            run(
                "warp_dot",
                {32, 256, false, 0},
                [&] {

                    CUDA(cudaMemsetAsync(
                        dot.p,
                        0,
                        sizeof(double)
                    ));

                    spmv_warp_dot(
                        n,
                        r.p,
                        c.p,
                        a.p,
                        dx.p,
                        y.p,
                        dot.p
                    );
                },
                true
            );
        }

        // Retest selected configurations.

        run(
            "selected",
            best,
            [&] {
                spmv_optimized(
                    n,
                    r.p,
                    c.p,
                    a.p,
                    dx.p,
                    y.p,
                    best
                );
            }
        );

        if (n == m) {

            run(
                "selected_dot",
                best_fused,
                [&] {

                    CUDA(cudaMemsetAsync(
                        dot.p,
                        0,
                        sizeof(double)
                    ));

                    spmv_optimized_dot(
                        n,
                        r.p,
                        c.p,
                        a.p,
                        dx.p,
                        y.p,
                        dot.p,
                        best_fused
                    );
                },
                true
            );
        }

        return 0;

    } catch (const std::exception& e) {

        std::cerr << e.what() << '\n';

        return 1;
    }
}
