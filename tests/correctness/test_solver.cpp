#include "../../src/cpu/solver.cpp"
#include "spmv.h"
#include "rcm.h"
#include <filesystem>
#include <fstream>
#include <iostream>

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
CSR laplacian(int side) {
    COO coo{};
    coo.numRows = coo.numCols = side * side;
    for (int r = 0; r < side; ++r) for (int c = 0; c < side; ++c) {
        const int i = r * side + c;
        auto add = [&](int j, double v) { coo.rows.push_back(i); coo.cols.push_back(j); coo.vals.push_back(v); };
        add(i, 4);
        if (r) add(i - side, -1);
        if (r + 1 < side) add(i + side, -1);
        if (c) add(i - 1, -1);
        if (c + 1 < side) add(i + 1, -1);
    }
    return convert_COO_CSR(coo);
}
int main() {
    try {
        const fem::Spmv multiply = spmv_serial;
        // Both exact two-by-two and sparse, uneven-row workloads; compare the
        // original system residual and known solution, not bitwise reductions.
        for (const CSR& a : {CSR{2, 2, {0,2,4}, {0,1,0,1}, {4,1,1,3}}, laplacian(17)}) {
            fem::Vector expected(a.numRows), b;
            for (int i = 0; i < a.numRows; ++i) expected[i] = 1 + (i % 7) / 7.0;
            multiply(a, expected, b);
            const auto inverse = fem::build_jacobi_inverse(a);
            const auto reference = fem::jacobi_pcg(a, b, multiply, inverse);
            require(reference.status == "converged", "Serial reference failed");
            for (int threads : {1, 2, 4}) {
                fem::CgOptions options;
                options.threads = threads;
                options.record_history = true;
                auto result = fem::jacobi_pcg(a, b, multiply, inverse, options, multiply);
                require(result.status == "converged", "Parallel PCG failed");
                require(result.relative_residual <= options.rtol, "Residual certification failed");
                require(std::abs(result.iterations - reference.iterations) <= 2, "Iteration count regressed");
                fem::Vector error(a.numRows);
                for (int i = 0; i < a.numRows; ++i) error[i] = result.x[i] - expected[i];
                require(fem::vector_norm(error) / fem::vector_norm(expected) < 1e-6, "Known solution mismatch");
                auto done = fem::jacobi_pcg(a, b, multiply, inverse, options, multiply, result.x);
                require(done.status == "converged" && done.iterations == 0, "Initial guess handling failed");
                auto zero = fem::jacobi_pcg(a, fem::Vector(a.numRows, 0), multiply, inverse, options);
                require(zero.status == "converged" && zero.iterations == 0, "Zero RHS failed");
                options.max_iterations = 0;
                auto limited = fem::jacobi_pcg(a, b, multiply, inverse, options);
                require(limited.status == "max_iterations" && limited.iterations == 0, "Budget handling failed");
                options.max_iterations = 50000;
                auto refined = fem::refined_jacobi_pcg(a, b, multiply, inverse, options, multiply);
                require(refined.status == "converged" && refined.relative_residual <= options.rtol, "Refinement failed");
                const auto permutation = compute_rcm(a);
                const auto reordered = apply_rcm(a, permutation);
                fem::Vector pb(b.size());
                for (std::size_t i = 0; i < b.size(); ++i) pb[i] = b[permutation[i]];
                result = fem::jacobi_pcg(reordered, pb, multiply, fem::build_jacobi_inverse(reordered), options);
                fem::Vector restored(b.size());
                for (std::size_t i = 0; i < b.size(); ++i) restored[permutation[i]] = result.x[i];
                require(fem::true_residual_norm(a, b, restored, multiply) <= options.rtol * fem::vector_norm(b), "RCM residual failed");
            }
        }
        fem::CgOptions options;
        options.threads = 4;
        const CSR indefinite{2,2,{0,1,2},{0,1},{-1,1}};
        auto negative = fem::conjugate_gradient(indefinite, {1,0}, multiply, options);
        require(negative.status == "nonpositive_curvature", "Indefinite system was not rejected");
        bool rejected = false;
        try { fem::build_jacobi_inverse(indefinite); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Negative Jacobi diagonal accepted");
        // Matrix Market triangle expansion, duplicate coordinates, bad indices,
        // unsupported formats, and truncated input are independent reader checks.
        auto path = std::filesystem::temp_directory_path() / "fem-reader-test.mtx";
        auto write = [&](const char* text) { std::ofstream f(path); f << text; };
        write("%%MatrixMarket matrix coordinate real symmetric\n% comment\n2 2 3\n1 1 4\n2 1 1\n2 2 3\n");
        auto matrix = convert_COO_CSR(read_mtx(path.string()));
        fem::Vector y;
        multiply(matrix, {1,2}, y);
        require(y == fem::Vector({6,7}), "Symmetric reader/CSR mismatch");
        for (const char* text : {
            "%%MatrixMarket matrix coordinate real general\n2 2 1\n0 1 1\n",
            "%%MatrixMarket matrix coordinate real general\n2 2 2\n1 1 1\n",
            "%%MatrixMarket matrix array real general\n2 2\n1\n2\n3\n4\n"}) {
            write(text); rejected = false;
            try { read_mtx(path.string()); } catch (const std::exception&) { rejected = true; }
            require(rejected, "Malformed Matrix Market input accepted");
        }
        std::filesystem::remove(path);
        std::cout << "Solver, serial/OpenMP, refinement, reader/CSR and RCM checks passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
