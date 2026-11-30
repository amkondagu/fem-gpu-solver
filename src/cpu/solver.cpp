// Included by benchmark.cpp to keep the deliverable to three source files.
// The caller supplies a validated SPD matrix and the team's SpMV operation.
#ifndef FEM_SOLVER_CPP_INCLUDED
#define FEM_SOLVER_CPP_INCLUDED

#include "read_mtx.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fem {
using Vector = std::vector<double>;
using ExtendedVector = std::vector<long double>;
using Spmv = std::function<void(const CSR&, const Vector&, Vector&)>;

struct CgOptions {
    int max_iterations = 50000;
    double rtol = 1e-8;
    double atol = 0.0;
    bool record_history = false;
    int threads = 0;  // 0: callback baseline; >0: persistent OpenMP CSR PCG.
};

struct CgResult {
    Vector x;
    // Refined solves return this authoritative solution. Rounding it to x can
    // lose the requested residual accuracy on ill-conditioned systems.
    ExtendedVector x_extended;
    int refinement_steps = 0;
    int iterations = 0;
    double residual_norm = 0.0;
    double relative_residual = 0.0;
    std::string status;
    std::vector<double> residual_history;
};

namespace detail {
bool finite_vector(const Vector& values) {
    return std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
}

template<class Scalar>
long double norm(const std::vector<Scalar>& values) {
    // Scale before squaring so large/small finite vectors do not overflow/underflow.
    long double scale = 0, sum = 1;
    for (Scalar value : values) {
        const long double magnitude = std::abs(static_cast<long double>(value));
        if (!std::isfinite(magnitude)) return magnitude;
        if (magnitude == 0) continue;
        if (magnitude > scale) {
            const long double ratio = scale / magnitude;
            sum = 1 + sum * ratio * ratio;
            scale = magnitude;
        } else {
            const long double ratio = magnitude / scale;
            sum += ratio * ratio;
        }
    }
    return scale == 0 ? 0 : scale * std::sqrt(sum);
}

long double normalized_dot(const Vector& a, const Vector& b,
                           long double a_norm, long double b_norm) {
    long double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += (a[i] / a_norm) * (b[i] / b_norm);
    return sum;
}

long double dot(const Vector& a, const Vector& b) {
    long double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += static_cast<long double>(a[i]) * b[i];
    return sum;
}

void check_vectors(const CSR& a, const Vector& b, const Vector& x) {
    if (a.numRows < 0 || a.numCols < 0 || b.size() != static_cast<std::size_t>(a.numRows) ||
        x.size() != static_cast<std::size_t>(a.numCols) || !finite_vector(b) || !finite_vector(x))
        throw std::invalid_argument("Invalid vector dimensions or nonfinite vector values");
}

bool residual(const CSR& a, const Vector& b, const Vector& x, const Spmv& multiply, Vector& r) {
    if (!finite_vector(x)) return false;
    Vector ax;
    multiply(a, x, ax);
    if (ax.size() != b.size() || !finite_vector(ax)) return false;
    r.resize(b.size());
    for (std::size_t i = 0; i < b.size(); ++i)
        r[i] = static_cast<double>(static_cast<long double>(b[i]) - ax[i]);
    return finite_vector(r);
}

void apply_jacobi(const Vector& inverse_diagonal, const Vector& r, Vector& z) {
    z.resize(r.size());
    for (std::size_t i = 0; i < r.size(); ++i) z[i] = inverse_diagonal[i] * r[i];
}
}  // namespace detail

double vector_norm(const Vector& values) { return static_cast<double>(detail::norm(values)); }

long double extended_vector_norm(const ExtendedVector& values) { return detail::norm(values); }

// Independent residual certification, with compensated extended accumulation.
// This checks the original CSR system; it is not an SpMV performance backend.
ExtendedVector extended_residual(const CSR& a, const Vector& b, const ExtendedVector& x) {
    if (a.numRows < 0 || a.numCols < 0 || b.size() != static_cast<std::size_t>(a.numRows) ||
        x.size() != static_cast<std::size_t>(a.numCols))
        throw std::invalid_argument("Invalid dimensions for extended residual");
    ExtendedVector r(b.size());
    for (int row = 0; row < a.numRows; ++row) {
        long double sum = 0, correction = 0;
        for (int k = a.rowIdx[row]; k < a.rowIdx[row + 1]; ++k) {
            const long double term = static_cast<long double>(a.vals[k]) * x[a.colIdx[k]];
            const long double next = sum + term;
            correction += std::abs(sum) >= std::abs(term)
                ? (sum - next) + term : (term - next) + sum;
            sum = next;
        }
        r[static_cast<std::size_t>(row)] = static_cast<long double>(b[row]) - (sum + correction);
    }
    return r;
}

long double true_residual_norm_extended(const CSR& a, const Vector& b, const ExtendedVector& x) {
    return extended_vector_norm(extended_residual(a, b, x));
}

double true_residual_norm(const CSR& a, const Vector& b, const Vector& x, const Spmv& multiply) {
    detail::check_vectors(a, b, x);
    if (!multiply) throw std::invalid_argument("A supplied SpMV operation is required");
    Vector r;
    if (!detail::residual(a, b, x, multiply, r))
        throw std::runtime_error("SpMV returned an invalid vector while checking the residual");
    return vector_norm(r);
}

Vector build_jacobi_inverse(const CSR& a) {
    if (a.numRows != a.numCols || a.numRows < 0)
        throw std::invalid_argument("Jacobi preconditioning requires a square matrix");
    Vector inverse_diagonal(static_cast<std::size_t>(a.numRows));
    for (int row = 0; row < a.numRows; ++row) {
        long double diagonal = 0;
        for (int k = a.rowIdx[row]; k < a.rowIdx[row + 1]; ++k)
            if (a.colIdx[k] == row) diagonal += a.vals[k];
        if (!std::isfinite(diagonal) || diagonal <= 0)
            throw std::invalid_argument("Jacobi-PCG requires a finite positive diagonal");
        inverse_diagonal[static_cast<std::size_t>(row)] = static_cast<double>(1 / diagonal);
    }
    return inverse_diagonal;
}

#ifdef _OPENMP
CgResult jacobi_pcg_openmp(const CSR&, const Vector&, const Spmv&, const Vector&,
                         const CgOptions&, const Vector&);
#endif

CgResult jacobi_pcg(const CSR& a, const Vector& b, const Spmv& multiply,
                    const Vector& inverse_diagonal, const CgOptions& options = {},
                    const Spmv& verify_multiply = {}, const Vector& initial_guess = {}) {
    if (a.numRows != a.numCols || a.numRows < 0 || !multiply || options.max_iterations < 0 || options.threads < 0 ||
        !std::isfinite(options.rtol) || options.rtol < 0 ||
        !std::isfinite(options.atol) || options.atol < 0 ||
        inverse_diagonal.size() != static_cast<std::size_t>(a.numRows) ||
        !detail::finite_vector(inverse_diagonal) ||
        std::any_of(inverse_diagonal.begin(), inverse_diagonal.end(), [](double v) { return v <= 0; }))
        throw std::invalid_argument("Jacobi-PCG needs a square SPD matrix, inverse diagonal, SpMV callback and valid tolerances");
#ifdef _OPENMP
    if (options.threads > 0)
        return jacobi_pcg_openmp(a, b, verify_multiply ? verify_multiply : multiply,
                                inverse_diagonal, options, initial_guess);
#else
    if (options.threads > 0) throw std::invalid_argument("OpenMP build required");
#endif
    CgResult result;
    result.x = initial_guess.empty() ? Vector(static_cast<std::size_t>(a.numCols), 0) : initial_guess;
    detail::check_vectors(a, b, result.x);
    const Spmv& verify = verify_multiply ? verify_multiply : multiply;
    const long double b_norm = detail::norm(b);
    const long double tolerance = std::max(static_cast<long double>(options.atol), options.rtol * b_norm);

    // Every exit recomputes b-A*x through the supplied verification operation.
    auto finish = [&](const char* status) {
        Vector actual;
        const long double actual_norm = detail::residual(a, b, result.x, verify, actual)
            ? detail::norm(actual) : std::numeric_limits<long double>::infinity();
        result.residual_norm = static_cast<double>(actual_norm);
        result.relative_residual = static_cast<double>(b_norm > 0 ? actual_norm / b_norm : actual_norm);
        result.status = std::isfinite(actual_norm) && actual_norm <= tolerance ? "converged" :
            (std::string(status) == "converged" ? "numerical_failure" : status);
        if (options.record_history) {
            if (result.residual_history.empty()) result.residual_history.push_back(result.residual_norm);
            else result.residual_history.back() = result.residual_norm;
        }
        return std::move(result);
    };

    // Start with r=b-A*x, z=M^{-1}r and p=z; x defaults to zero.
    Vector r;
    if (!detail::residual(a, b, result.x, verify, r)) return finish("numerical_failure");
    long double r_norm = detail::norm(r);
    if (options.record_history) result.residual_history.push_back(static_cast<double>(r_norm));
    if (!std::isfinite(r_norm)) return finish("numerical_failure");
    if (r_norm <= tolerance) return finish("converged");
    Vector z, p, ap;
    detail::apply_jacobi(inverse_diagonal, r, z);
    if (!detail::finite_vector(z)) return finish("numerical_failure");
    long double rho = detail::dot(r, z);
    if (!std::isfinite(rho) || rho <= 0) return finish("numerical_failure");
    p = z;

    for (int iteration = 0; iteration < options.max_iterations; ++iteration) {
        multiply(a, p, ap);
        if (ap.size() != p.size() || !detail::finite_vector(ap)) return finish("numerical_failure");
        const long double p_ap = detail::dot(p, ap);
        if (!std::isfinite(p_ap)) return finish("numerical_failure");
        if (p_ap <= 0) return finish("nonpositive_curvature");

        const long double alpha = rho / p_ap;
        if (!std::isfinite(alpha)) return finish("numerical_failure");
        for (std::size_t i = 0; i < r.size(); ++i) {
            result.x[i] = static_cast<double>(result.x[i] + alpha * p[i]);
            r[i] = static_cast<double>(r[i] - alpha * ap[i]);
        }
        result.iterations = iteration + 1;
        r_norm = detail::norm(r);
        if (options.record_history) result.residual_history.push_back(static_cast<double>(r_norm));
        if (!detail::finite_vector(result.x) || !std::isfinite(r_norm)) return finish("numerical_failure");

        if (r_norm <= tolerance) {
            Vector actual;
            if (!detail::residual(a, b, result.x, verify, actual)) return finish("numerical_failure");
            const long double actual_norm = detail::norm(actual);
            if (!std::isfinite(actual_norm)) return finish("numerical_failure");
            if (actual_norm <= tolerance) return finish("converged");
            // Roundoff drift: restart from the true residual within the same budget.
            r = std::move(actual);
            r_norm = actual_norm;
            detail::apply_jacobi(inverse_diagonal, r, z);
            if (!detail::finite_vector(z)) return finish("numerical_failure");
            rho = detail::dot(r, z);
            if (!std::isfinite(rho) || rho <= 0) return finish("numerical_failure");
            p = z;
            if (options.record_history) result.residual_history.back() = static_cast<double>(r_norm);
            continue;
        }

        detail::apply_jacobi(inverse_diagonal, r, z);
        if (!detail::finite_vector(z)) return finish("numerical_failure");
        const long double rho_new = detail::dot(r, z);
        if (!std::isfinite(rho_new) || rho_new <= 0) return finish("numerical_failure");
        const long double beta = rho_new / rho;
        if (!std::isfinite(beta)) return finish("numerical_failure");
        for (std::size_t i = 0; i < p.size(); ++i) p[i] = static_cast<double>(z[i] + beta * p[i]);
        if (!detail::finite_vector(p)) return finish("numerical_failure");
        rho = rho_new;
    }
    return finish("max_iterations");
}

// Identity preconditioning gives standard CG without duplicating the iteration loop.
CgResult conjugate_gradient(const CSR& a, const Vector& b, const Spmv& multiply,
                            const CgOptions& options = {}, const Spmv& verify_multiply = {},
                            const Vector& initial_guess = {}) {
    if (a.numRows < 0) throw std::invalid_argument("Invalid matrix dimension");
    return jacobi_pcg(a, b, multiply, Vector(static_cast<std::size_t>(a.numRows), 1.0),
                      options, verify_multiply, initial_guess);
}

// Mixed-precision iterative refinement: retain x and form b-A*x in extended
// precision, while reusing ordinary FP64 Jacobi-PCG for normalized corrections.
// The outer test always uses the original requested tolerance and matrix.
CgResult refined_jacobi_pcg(const CSR& a, const Vector& b, const Spmv& multiply,
                           const Vector& inverse_diagonal, const CgOptions& options = {},
                           const Spmv& verify_multiply = {}, const Vector& initial_guess = {}) {
    if (std::numeric_limits<long double>::digits <= std::numeric_limits<double>::digits)
        throw std::runtime_error("Refined PCG requires long double wider than double");
    if (a.numRows < 0 || a.numRows != a.numCols || !multiply || options.max_iterations < 0 ||
        !std::isfinite(options.rtol) || options.rtol < 0 || !std::isfinite(options.atol) || options.atol < 0 ||
        inverse_diagonal.size() != static_cast<std::size_t>(a.numRows) ||
        !detail::finite_vector(inverse_diagonal) ||
        std::any_of(inverse_diagonal.begin(), inverse_diagonal.end(), [](double v) { return v <= 0; }))
        throw std::invalid_argument("Invalid refined-PCG input or options");
    CgResult result;
    result.x = initial_guess.empty() ? Vector(static_cast<std::size_t>(a.numCols), 0) : initial_guess;
    detail::check_vectors(a, b, result.x);
    result.x_extended.assign(result.x.begin(), result.x.end());
    const long double b_norm = detail::norm(b);
    const long double tolerance = std::max(static_cast<long double>(options.atol), options.rtol * b_norm);
    auto finish = [&](const char* status) {
        const long double actual = true_residual_norm_extended(a, b, result.x_extended);
        result.residual_norm = static_cast<double>(actual);
        result.relative_residual = static_cast<double>(b_norm > 0 ? actual / b_norm : actual);
        result.status = std::isfinite(actual) && actual <= tolerance ? "converged" : status;
        for (std::size_t i = 0; i < result.x.size(); ++i)
            result.x[i] = static_cast<double>(result.x_extended[i]);
        return result;
    };
    constexpr int max_refinements = 12;
    for (int outer = 0; outer <= max_refinements; ++outer) {
        const ExtendedVector r = extended_residual(a, b, result.x_extended);
        const long double r_norm = detail::norm(r);
        if (options.record_history) result.residual_history.push_back(static_cast<double>(r_norm));
        if (!std::isfinite(r_norm)) return finish("numerical_failure");
        if (r_norm <= tolerance) return finish("converged");
        if (result.iterations >= options.max_iterations) return finish("max_iterations");
        if (outer == max_refinements) return finish("precision_limit");
        Vector normalized_rhs(r.size());
        for (std::size_t i = 0; i < r.size(); ++i)
            normalized_rhs[i] = static_cast<double>(r[i] / r_norm);
        CgOptions inner_options;
        inner_options.max_iterations = options.max_iterations - result.iterations;
        inner_options.rtol = 0.0;
        inner_options.atol = 1e-2;
        const auto inner = jacobi_pcg(a, normalized_rhs, multiply, inverse_diagonal,
                                      inner_options, verify_multiply);
        result.iterations += inner.iterations;
        if (inner.status != "converged" && inner.status != "max_iterations")
            return finish(inner.status.c_str());
        for (std::size_t i = 0; i < result.x_extended.size(); ++i)
            result.x_extended[i] += r_norm * static_cast<long double>(inner.x[i]);
        ++result.refinement_steps;
    }
    return finish("precision_limit");
}
}  // namespace fem
#include "solver_openmp.cpp"
#endif
