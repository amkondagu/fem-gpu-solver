// Targeted CPU experiment: separate supplied SpMV time from other solver work.
#include "solver.cpp"
#include "spmv.h"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("Usage: profile_cpu INPUT.mtx OUTPUT.csv");
        const CSR a = convert_COO_CSR(read_mtx(argv[1]));
        fem::Vector b(a.numRows, 1.0);
        const auto inverse = fem::build_jacobi_inverse(a);
        std::ofstream out(argv[2]);
        if (!out) throw std::runtime_error("Cannot open output");
        out << std::setprecision(17)
            << "matrix,threads,repeat,iterations,relative_residual,status,total_ms,spmv_ms,other_ms\n";
        omp_set_dynamic(0);
        for (int threads : {1, 4, 16, 32}) {
            for (int repeat = -1; repeat < 3; ++repeat) {
                double spmv_ms = 0;
                auto multiply = [&](const CSR& m, const fem::Vector& x, fem::Vector& y) {
                    const auto start = std::chrono::steady_clock::now();
                    if (threads == 1) spmv_serial(m, x, y);
                    else spmv_openmp(m, x, y, threads, SpmvSchedule::Static);
                    spmv_ms += std::chrono::duration<double,std::milli>(
                        std::chrono::steady_clock::now() - start).count();
                };
                const auto start = std::chrono::steady_clock::now();
                auto result = fem::jacobi_pcg(a, b, multiply, inverse, {}, spmv_serial);
                const double total = std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                if (result.status != "converged") throw std::runtime_error(result.status);
                if (repeat >= 0)
                    out << '"' << argv[1] << "\"," << threads << ',' << repeat << ','
                        << result.iterations << ',' << result.relative_residual << ',' << result.status
                        << ',' << total << ',' << spmv_ms << ',' << std::max(0.0,total-spmv_ms) << '\n';
            }
        }
        std::cout << "CPU phase experiment passed; other_ms includes vectors, reductions and serial verification.\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
