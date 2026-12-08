#include "rcm.h"
#include "read_mtx.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    return x[x.size() / 2];
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: benchmark_rcm matrix.mtx\n";
        return 1;
    }

    CSR A = convert_COO_CSR(read_mtx(argv[1]));

    const int original_bw = matrix_bandwidth(A);

    constexpr int WARMUPS = 1;
    constexpr int REPEATS = 5;

    std::vector<double> compute, apply, total;
    int reordered_bw = -1;

    for (int r = 0; r < WARMUPS + REPEATS; ++r) {
        auto t0 = Clock::now();
        auto permutation = compute_rcm(A);
        auto t1 = Clock::now();
        CSR B = apply_rcm(A, permutation);
        auto t2 = Clock::now();

        if (r >= WARMUPS) {
            compute.push_back(ms(t0, t1));
            apply.push_back(ms(t1, t2));
            total.push_back(ms(t0, t2));
        }

        if (r == WARMUPS + REPEATS - 1)
            reordered_bw = matrix_bandwidth(B);
    }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Rows: " << A.numRows << '\n';
    std::cout << "NNZ: " << A.vals.size() << '\n';
    std::cout << "Compute RCM: " << median(compute) << " ms\n";
    std::cout << "Apply RCM: " << median(apply) << " ms\n";
    std::cout << "Total RCM: " << median(total) << " ms\n";
    std::cout << "Original bandwidth: " << original_bw << '\n';
    std::cout << "Reordered bandwidth: " << reordered_bw << '\n';
}
