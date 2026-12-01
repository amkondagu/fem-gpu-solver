
#include "rcm.h"
#include "read_mtx.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>

using Clock = std::chrono::steady_clock;

double elapsed_ms(
    Clock::time_point start,
    Clock::time_point end
) {
    return std::chrono::duration<double, std::milli>(
        end - start
    ).count();
}

double median(std::vector<double> times) {
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: benchmark_rcm matrix.mtx\n";
        return 1;
    }

    CSR A = convert_COO_CSR(read_mtx(argv[1]));

    int original_bandwidth = matrix_bandwidth(A);

    constexpr int WARMUP = 3;
    constexpr int REPEATS = 11;

    std::vector<double> compute_times;
    std::vector<double> apply_times;
    std::vector<double> total_times;

    int reordered_bandwidth = 0;

    for (int i = 0; i < WARMUP + REPEATS; ++i) {

        auto start = Clock::now();

        auto permutation = compute_rcm(A);

        auto middle = Clock::now();

        CSR B = apply_rcm(A, permutation);

        auto end = Clock::now();

        if (i >= WARMUP) {
            compute_times.push_back(
                elapsed_ms(start, middle)
            );

            apply_times.push_back(
                elapsed_ms(middle, end)
            );

            total_times.push_back(
                elapsed_ms(start, end)
            );
        }

        if (i == WARMUP + REPEATS - 1) {
            reordered_bandwidth = matrix_bandwidth(B);
        }
    }

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "Matrix: " << argv[1] << '\n';
    std::cout << "Rows: " << A.numRows << '\n';
    std::cout << "NNZ: " << A.vals.size() << '\n';

    std::cout << "Compute RCM: "
              << median(compute_times) << " ms\n";

    std::cout << "Apply RCM: "
              << median(apply_times) << " ms\n";

    std::cout << "Total RCM: "
              << median(total_times) << " ms\n";

    std::cout << "Original bandwidth: "
              << original_bandwidth << '\n';

    std::cout << "Reordered bandwidth: "
              << reordered_bandwidth << '\n';

    return 0;
}
