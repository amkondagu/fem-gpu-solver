// Include the solver directly to keep this deliverable to three code files.
// Compile benchmark.cpp once; do not also link a separate solver.cpp object.
#include "solver.cpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace fem {

struct BackendCase {
    std::string name;
    std::string schedule = "none";
    int threads = 1;
    Spmv multiply;
};

struct BenchmarkOptions {
    int repeats = 3;
    int warmups = 1;
    bool include_serial = true;
    CgOptions solver;
    std::string method = "jacobi_pcg";
    std::string rhs_label = "unspecified";
};

namespace {
using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string csv_quote(const std::string& text) {
    std::string result = "\"";
    for (char c : text) { result += c; if (c == '"') result += '"'; }
    return result + '"';
}
}  // namespace

// Matrices, serial/OpenMP kernels and the reordered matrix come from teammates.
// Each callback must already use the thread count/schedule supplied in its label.
// new_to_old[i] identifies the original index stored at reordered index i.
// reordering_ms is the caller's measured generation + CSR application cost;
// -1 means unknown. This function does not read or reorder a CSR matrix.
bool run_benchmark(const std::string& matrix_name, const CSR& original,
                   const Vector& rhs, const Spmv& serial_multiply,
                   const std::vector<BackendCase>& backends,
                   const std::string& csv_path,
                   const BenchmarkOptions& options = {},
                   const CSR* reordered = nullptr,
                   const std::vector<int>& new_to_old = {},
                   double reordering_ms = -1.0) {
    if (!serial_multiply || options.repeats < 1 || options.warmups < 0 ||
        (options.method != "cg" && options.method != "jacobi_pcg" && options.method != "jacobi_pcg_refined") ||
        !std::isfinite(reordering_ms) || (reordering_ms < 0 && reordering_ms != -1.0) ||
        original.numRows != original.numCols ||
        rhs.size() != static_cast<std::size_t>(original.numRows))
        throw std::invalid_argument("Invalid benchmark input, callback, repeats or warmups");
    std::vector<BackendCase> cases;
    if (options.include_serial) cases.push_back({"serial", "none", 1, serial_multiply});
    for (const auto& backend : backends) {
        if (!backend.multiply || backend.name.empty() || backend.name == "serial" || backend.threads < 1)
            throw std::invalid_argument("Additional backend needs a non-serial name, callback and positive threads");
        cases.push_back(backend);
    }

    if (cases.empty()) throw std::invalid_argument("No benchmark backends selected");
    Vector permuted_rhs;
    double rhs_permutation_ms = 0;
    if (reordered) {
        if (reordered->numRows != original.numRows || reordered->numCols != original.numCols ||
            new_to_old.size() != rhs.size())
            throw std::invalid_argument("Reordered matrix/permutation dimensions do not match");
        std::vector<bool> seen(rhs.size());
        for (int index : new_to_old) {
            if (index < 0 || index >= original.numRows || seen[index])
                throw std::invalid_argument("new_to_old must be a zero-based permutation");
            seen[index] = true;
        }
        const auto start = Clock::now();
        permuted_rhs.resize(rhs.size());
        for (std::size_t i = 0; i < rhs.size(); ++i) permuted_rhs[i] = rhs[new_to_old[i]];
        rhs_permutation_ms = milliseconds(start);
    } else if (!new_to_old.empty() || reordering_ms != -1.0) {
        throw std::invalid_argument("Permutation/cost requires a reordered matrix");
    }

    std::ofstream csv(csv_path);
    if (!csv) throw std::runtime_error("Cannot create benchmark CSV: " + csv_path);
    csv << std::setprecision(17)
        << "matrix,n,nnz,ordering,backend,schedule,threads,repeat,solve_ms,iterations,"
           "relative_residual,status,correct,reordering_ms,rhs_permutation_ms,rtol,atol,max_iterations,"
           "solver,rhs,preconditioner_setup_ms,verification_ms,verified_solve_ms,solve_plus_setup_ms,accounted_total_ms,"
           "solution_precision,refinement_steps,residual_precision\n";
    const double rhs_norm = vector_norm(rhs);
    const double threshold = std::max(options.solver.atol, options.solver.rtol * rhs_norm);
    auto solver_options = options.solver;
    solver_options.record_history = false;
    bool all_correct = true;

    for (int ordering = 0; ordering < (reordered ? 2 : 1); ++ordering) {
        const CSR& matrix = ordering ? *reordered : original;
        const Vector& b = ordering ? permuted_rhs : rhs;
        const auto setup_start = Clock::now();
        const Vector inverse_diagonal = options.method == "cg"
            ? Vector(static_cast<std::size_t>(matrix.numRows), 1.0) : build_jacobi_inverse(matrix);
        const double setup_ms = milliseconds(setup_start);
        for (const auto& backend : cases) {
            auto backend_options = solver_options;
            if (backend.name == "openmp_pcg") backend_options.threads = backend.threads;
            auto solve = [&] {
                return options.method == "jacobi_pcg_refined"
                    ? refined_jacobi_pcg(matrix, b, backend.multiply, inverse_diagonal, backend_options, serial_multiply)
                    : jacobi_pcg(matrix, b, backend.multiply, inverse_diagonal, backend_options, serial_multiply);
            };
            bool warmups_correct = true;
            for (int warmup = 0; warmup < options.warmups; ++warmup) {
                auto result = solve();
                warmups_correct = warmups_correct && result.status == "converged";
                all_correct = all_correct && result.status == "converged";
            }
            for (int repeat = 0; repeat < options.repeats; ++repeat) {
                const auto start = Clock::now();
                const auto result = solve();
                const double solve_ms = milliseconds(start);

                const auto verification_start = Clock::now();
                // Restore the solution, then check against the ORIGINAL system.
                double residual = std::numeric_limits<double>::infinity();
                if (!result.x_extended.empty()) {
                    ExtendedVector restored = result.x_extended;
                    if (ordering)
                        for (std::size_t i = 0; i < rhs.size(); ++i)
                            restored[new_to_old[i]] = result.x_extended[i];
                    if (std::all_of(restored.begin(), restored.end(), [](long double v) { return std::isfinite(v); }))
                        residual = static_cast<double>(true_residual_norm_extended(original, rhs, restored));
                } else {
                    Vector restored = result.x;
                    if (ordering)
                        for (std::size_t i = 0; i < rhs.size(); ++i) restored[new_to_old[i]] = result.x[i];
                    if (std::all_of(restored.begin(), restored.end(), [](double v) { return std::isfinite(v); })) {
                        try { residual = true_residual_norm(original, rhs, restored, serial_multiply); }
                        catch (const std::runtime_error&) { /* Preserve a failed verification row. */ }
                    }
                }
                const bool correct = warmups_correct && result.status == "converged" &&
                    std::isfinite(residual) && residual <= threshold;
                const double verification_ms = milliseconds(verification_start);
                all_correct = all_correct && correct;
                csv << csv_quote(matrix_name) << ',' << original.numRows << ',' << original.vals.size() << ','
                    << (ordering ? "reordered" : "original") << ',' << csv_quote(backend.name) << ','
                    << csv_quote(backend.schedule) << ',' << backend.threads << ',' << repeat << ','
                    << solve_ms << ',' << result.iterations << ',' << (rhs_norm ? residual / rhs_norm : residual)
                    << ',' << result.status << ',' << correct << ',';
                if (!ordering) csv << 0;
                else if (reordering_ms >= 0) csv << reordering_ms;
                csv << ',' << (ordering ? rhs_permutation_ms : 0) << ',' << solver_options.rtol << ','
                    << solver_options.atol << ',' << solver_options.max_iterations << ',' << options.method
                    << ',' << csv_quote(options.rhs_label)
                    << ',' << setup_ms << ',' << verification_ms << ',' << solve_ms + verification_ms
                    << ',' << solve_ms + setup_ms << ',';
                if (!ordering || reordering_ms >= 0)
                    csv << solve_ms + setup_ms + verification_ms +
                        (ordering ? reordering_ms + rhs_permutation_ms : 0.0);
                csv << ',' << (result.x_extended.empty() ? "fp64" : "extended") << ',' << result.refinement_steps
                    << ',' << (result.x_extended.empty() ? "fp64_spmv" : "compensated_long_double") << '\n';
            }
        }
    }
    csv.flush();
    if (!csv) throw std::runtime_error("Failed writing benchmark CSV");
    return all_correct;
}

}  // namespace fem

#ifdef FEM_DEMO
// A fixed two-by-two teaching example, not a general CSR SpMV implementation.
int main(int argc, char** argv) {
    try {
        const CSR matrix{2, 2, {0, 2, 4}, {0, 1, 0, 1}, {4, 1, 1, 3}};
        const fem::Spmv multiply = [](const CSR&, const fem::Vector& x, fem::Vector& y) {
            y = {4 * x[0] + x[1], x[0] + 3 * x[1]};
        };
        const std::string output = argc > 1 ? argv[1] : "/tmp/fem_demo.csv";
        const bool correct = fem::run_benchmark("two_by_two", matrix, {1, 2}, multiply, {}, output);
        const auto inverse_diagonal = fem::build_jacobi_inverse(matrix);
        const auto solution = fem::jacobi_pcg(matrix, {1, 2}, multiply, inverse_diagonal);
        std::cout << "x = [" << solution.x[0] << ", " << solution.x[1] << "]  iterations = "
                  << solution.iterations << "  relative residual = " << solution.relative_residual << '\n';
        std::cout << (correct ? "Checks passed; wrote " : "Checks failed; wrote ") << output << '\n';
        return correct ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
#endif
