#include "read_mtx.h"
#include "rcm.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>

void save_pattern(const CSR& A, const std::string& path) {
    const int S = 1200;
    std::vector<uint64_t> pixels(S * S, 0);

    for (int i = 0; i < A.numRows; ++i) {
        int y = (int64_t(i) * S) / A.numRows;

        for (int k = A.rowIdx[i]; k < A.rowIdx[i+1]; ++k) {
            if (A.vals[k] == 0.0) continue;

            int x = (int64_t(A.colIdx[k]) * S) / A.numCols;
            pixels[y * S + x]++;
        }
    }

    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write " + path);

    for (int y = 0; y < S; ++y) {
        for (int x = 0; x < S; ++x) {
            if (x) out << ",";
            out << pixels[y * S + x];
        }
        out << "\n";
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return 1;

    std::cout << "Reading matrix" << std::endl;
    CSR A = convert_COO_CSR(read_mtx(argv[1]));

    std::string prefix = argv[2];

    std::cout << "Saving original pattern" << std::endl;
    save_pattern(A, prefix + "_original.csv");

    std::cout << "Computing RCM" << std::endl;
    auto p = compute_rcm(A);

    std::cout << "Applying RCM" << std::endl;
    CSR B = apply_rcm(A, p);

    std::cout << "Saving reordered pattern" << std::endl;
    save_pattern(B, prefix + "_reordered.csv");

    std::cout << "Original bandwidth: "
              << matrix_bandwidth(A) << std::endl;

    std::cout << "Reordered bandwidth: "
              << matrix_bandwidth(B) << std::endl;
}
