// Persistent OpenMP Jacobi-PCG. Included after the shared solver helpers.
#ifndef FEM_SOLVER_OPENMP_CPP_INCLUDED
#define FEM_SOLVER_OPENMP_CPP_INCLUDED
#ifdef _OPENMP
#include <omp.h>

namespace fem {
// Input validation is performed by jacobi_pcg before dispatching here.
CgResult jacobi_pcg_openmp(const CSR& a, const Vector& b, const Spmv& verify,
                         const Vector& inverse_diagonal, const CgOptions& options,
                         const Vector& initial_guess) {
    CgResult result;
    const int n = a.numRows;
    result.x = initial_guess.empty() ? Vector(n, 0.0) : initial_guess;
    detail::check_vectors(a, b, result.x);
    const long double b_norm = detail::norm(b);
    const long double tolerance = std::max(static_cast<long double>(options.atol), options.rtol * b_norm);
    Vector r, z(n), p(n), ap(n);
    const char* status = "max_iterations";
    bool stop = false, restart = false;
    long double rho = 0, rho_new = 0, p_ap = 0, alpha = 0, beta = 0;
    long double scale = 0, squares = 0;
    int bad = 0;
    if (!detail::residual(a, b, result.x, verify, r)) {
        status = "numerical_failure";
        stop = true;
        r.resize(n);
    }
    const long double initial_norm = detail::norm(r);
    if (options.record_history) result.residual_history.push_back(static_cast<double>(initial_norm));
    if (!std::isfinite(initial_norm)) { status = "numerical_failure"; stop = true; }
    else if (!stop && initial_norm <= tolerance) { status = "converged"; stop = true; }

    #pragma omp parallel num_threads(options.threads)
    {
        #pragma omp for schedule(static) reduction(+:rho) reduction(|:bad)
        for (int i = 0; i < n; ++i) {
            z[i] = inverse_diagonal[i] * r[i];
            p[i] = z[i];
            rho += static_cast<long double>(r[i]) * z[i];
            bad |= !std::isfinite(z[i]);
        }
        #pragma omp single
        {
            if (!stop && (bad || !std::isfinite(rho) || rho <= 0)) {
                status = "numerical_failure"; stop = true;
            }
        }
        for (int iteration = 0; iteration < options.max_iterations; ++iteration) {
            if (stop) break;
            #pragma omp single
            { p_ap = 0; bad = 0; scale = 0; squares = 0; rho_new = 0; restart = false; }
            #pragma omp for schedule(static) reduction(+:p_ap) reduction(|:bad)
            for (int row = 0; row < n; ++row) {
                double sum = 0;
                for (int k = a.rowIdx[row]; k < a.rowIdx[row + 1]; ++k)
                    sum += a.vals[k] * p[a.colIdx[k]];
                ap[row] = sum;
                p_ap += static_cast<long double>(p[row]) * sum;
                bad |= !std::isfinite(sum);
            }
            #pragma omp single
            {
                if (bad || !std::isfinite(p_ap)) { status = "numerical_failure"; stop = true; }
                else if (p_ap <= 0) { status = "nonpositive_curvature"; stop = true; }
                else {
                    alpha = rho / p_ap;
                    if (!std::isfinite(alpha)) { status = "numerical_failure"; stop = true; }
                }
            }
            if (stop) break;
            #pragma omp for schedule(static) reduction(max:scale) reduction(|:bad)
            for (int i = 0; i < n; ++i) {
                result.x[i] = static_cast<double>(result.x[i] + alpha * p[i]);
                r[i] = static_cast<double>(r[i] - alpha * ap[i]);
                scale = std::max(scale, std::abs(static_cast<long double>(r[i])));
                bad |= !std::isfinite(result.x[i]) || !std::isfinite(r[i]);
            }
            // Two-pass scaled norm retains overflow/underflow protection.
            #pragma omp for schedule(static) reduction(+:squares,rho_new) reduction(|:bad)
            for (int i = 0; i < n; ++i) {
                const long double value = scale > 0 ? r[i] / scale : 0;
                squares += value * value;
                z[i] = inverse_diagonal[i] * r[i];
                rho_new += static_cast<long double>(r[i]) * z[i];
                bad |= !std::isfinite(z[i]);
            }
            #pragma omp single
            {
                result.iterations = iteration + 1;
                const long double r_norm = scale * std::sqrt(squares);
                if (options.record_history) result.residual_history.push_back(static_cast<double>(r_norm));
                if (bad || !std::isfinite(r_norm)) { status = "numerical_failure"; stop = true; }
                else if (r_norm <= tolerance) {
                    Vector actual;
                    if (!detail::residual(a, b, result.x, verify, actual)) {
                        status = "numerical_failure"; stop = true;
                    } else {
                        const long double actual_norm = detail::norm(actual);
                        if (!std::isfinite(actual_norm)) { status = "numerical_failure"; stop = true; }
                        else if (actual_norm <= tolerance) { status = "converged"; stop = true; }
                        else {
                            r = std::move(actual); restart = true; rho_new = 0; bad = 0;
                            if (options.record_history) result.residual_history.back() = static_cast<double>(actual_norm);
                        }
                    }
                }
            }
            if (stop) break;
            if (restart) {
                #pragma omp for schedule(static) reduction(+:rho_new) reduction(|:bad)
                for (int i = 0; i < n; ++i) {
                    z[i] = inverse_diagonal[i] * r[i];
                    p[i] = z[i];
                    rho_new += static_cast<long double>(r[i]) * z[i];
                    bad |= !std::isfinite(z[i]);
                }
            }
            #pragma omp single
            {
                if (bad || !std::isfinite(rho_new) || rho_new <= 0) { status = "numerical_failure"; stop = true; }
                else {
                    beta = rho_new / rho;
                    if (!std::isfinite(beta)) { status = "numerical_failure"; stop = true; }
                    rho = rho_new;
                }
            }
            if (stop) break;
            if (!restart) {
                #pragma omp for schedule(static) reduction(|:bad)
                for (int i = 0; i < n; ++i) {
                    p[i] = static_cast<double>(z[i] + beta * p[i]);
                    bad |= !std::isfinite(p[i]);
                }
            }
            #pragma omp single
            { if (bad) { status = "numerical_failure"; stop = true; } }
        }
    }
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
    return result;
}
}  // namespace fem
#endif
#endif
