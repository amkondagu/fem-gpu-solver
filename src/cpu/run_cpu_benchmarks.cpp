// benchmark.cpp already includes solver.cpp. Compile both through this file.
#include "benchmark.cpp"
#include "rcm.h"
#include "spmv.h"

#include <filesystem>
#include <omp.h>

namespace {

fem::BackendCase openmp_case(const char* label, int threads, SpmvSchedule schedule) {
    return {"openmp_pcg", label, threads,
            [threads, schedule](const CSR& matrix, const fem::Vector& x, fem::Vector& y) {
                spmv_openmp(matrix, x, y, threads, schedule);
            }};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " INPUT.mtx OUTPUT.csv [--solver cg|jacobi_pcg|jacobi_pcg_refined] "
                     "[--max-iterations N] [--repeats N] [--warmups N] [--rtol R] "
                     "[--rhs ones|known] [--threads 1,2,4,8,16,32,64] [--serial-only] [--parallel-only] [--static-only] [--ordering both|original]\n";
        return 1;
    }

    try {
        fem::BenchmarkOptions options;
        options.repeats = 5;
        options.warmups = 1;
        bool serial_only = false;
        bool static_only = false;
        std::string rhs_kind = "ones";
        std::string ordering = "both";
        std::string thread_list = "1,2,4,8,16,32,64";
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--parallel-only") { options.include_serial = false; continue; }
            if (flag == "--serial-only") { serial_only = true; continue; }
            if (flag == "--static-only") { static_only = true; continue; }
            if (i + 1 == argc) throw std::invalid_argument("Missing value for " + flag);
            const std::string value = argv[++i];
            std::size_t consumed = 0;
            auto integer = [&] {
                const int result = std::stoi(value, &consumed);
                if (consumed != value.size()) throw std::invalid_argument("Invalid integer: " + value);
                return result;
            };
            if (flag == "--ordering") ordering = value;
            else if (flag == "--threads") thread_list = value;
            else if (flag == "--solver") options.method = value;
            else if (flag == "--max-iterations") options.solver.max_iterations = integer();
            else if (flag == "--repeats") options.repeats = integer();
            else if (flag == "--warmups") options.warmups = integer();
            else if (flag == "--rhs") rhs_kind = value;
            else if (flag == "--rtol") {
                options.solver.rtol = std::stod(value, &consumed);
                if (consumed != value.size()) throw std::invalid_argument("Invalid tolerance");
            } else throw std::invalid_argument("Unknown option: " + flag);
        }
        if ((options.method != "cg" && options.method != "jacobi_pcg" && options.method != "jacobi_pcg_refined") ||
            options.solver.max_iterations < 0 || options.repeats < 1 || options.warmups < 0 ||
            !std::isfinite(options.solver.rtol) || options.solver.rtol < 0 ||
            (rhs_kind != "ones" && rhs_kind != "known") || (ordering != "both" && ordering != "original"))
            throw std::invalid_argument("Invalid solver, run settings or RHS mode");
        options.rhs_label = rhs_kind;
        std::cout << "Compiler: " << __VERSION__ << "; OpenMP: " << _OPENMP
                  << "; available processors: " << omp_get_num_procs() << '\n';
        const CSR original = convert_COO_CSR(read_mtx(argv[1]));
        const auto start = std::chrono::steady_clock::now();
        std::vector<int> permutation;
        CSR reordered{};
        if (ordering == "both") {
            permutation = compute_rcm(original);
            reordered = apply_rcm(original, permutation);
        }
        const double rcm_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();

        fem::Vector rhs(original.numRows, 1.0);
        if (rhs_kind == "known") {
            fem::Vector known_solution(original.numRows);
            for (std::size_t i = 0; i < known_solution.size(); ++i)
                known_solution[i] = 1.0 + static_cast<double>(i % 7) / 7.0;
            spmv_serial(original, known_solution, rhs);
        }
        std::vector<fem::BackendCase> cases;
        std::istringstream thread_stream(thread_list);
        std::string thread_token;
        while (std::getline(thread_stream, thread_token, ',')) {
            std::size_t consumed = 0;
            const int threads = std::stoi(thread_token, &consumed);
            if (consumed != thread_token.size() || threads < 1)
                throw std::invalid_argument("Invalid --threads list");
            cases.push_back(openmp_case("static", threads, SpmvSchedule::Static));
        }
        if (cases.empty()) throw std::invalid_argument("Empty --threads list");
        if (serial_only) cases.clear();
        (void)static_only;  // Retained CLI compatibility; full PCG uses static scheduling.
        omp_set_dynamic(0);

        const auto matrix_name = std::filesystem::path(argv[1]).stem().string();
        std::cout << matrix_name << " / " << options.method << " / rhs=" << rhs_kind
                  << " (" << original.numRows << " rows, "
                  << original.vals.size() << " nonzeros)\n"
                  << "RCM bandwidth: " << matrix_bandwidth(original) << " -> "
                  << (ordering == "both" ? matrix_bandwidth(reordered) : matrix_bandwidth(original)) << "; preprocessing: " << rcm_ms
                  << " ms\n" << std::flush;
        const bool correct = fem::run_benchmark(matrix_name, original, rhs, spmv_serial,
                                                cases, argv[2], options, ordering == "both" ? &reordered : nullptr,
                                                permutation, ordering == "both" ? rcm_ms : -1.0);
        std::cout << (correct ? "All checks passed; wrote " : "Some checks failed; wrote ")
                  << argv[2] << '\n';
        return correct ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
