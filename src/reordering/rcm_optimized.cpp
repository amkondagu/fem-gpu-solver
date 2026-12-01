
#include "rcm.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

void validate_csr(const CSR& A) {
    if (A.numRows < 0 || A.numCols < 0) {
        throw std::invalid_argument("Negative matrix dimensions");
    }

    if (A.rowIdx.size() != static_cast<size_t>(A.numRows) + 1) {
        throw std::invalid_argument("Invalid CSR rowIdx size");
    }

    if (A.colIdx.size() != A.vals.size()) {
        throw std::invalid_argument("CSR array sizes differ");
    }

    if (A.vals.size() >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("CSR exceeds 32-bit index capacity");
    }

    if (A.rowIdx.front() != 0 ||
        A.rowIdx.back() != static_cast<int>(A.vals.size())) {
        throw std::invalid_argument("Invalid CSR row offsets");
    }

    for (int i = 0; i < A.numRows; ++i) {
        if (A.rowIdx[i] < 0 ||
            A.rowIdx[i] > A.rowIdx[i + 1]) {
            throw std::invalid_argument("Invalid CSR row ordering");
        }
    }

    for (int col : A.colIdx) {
        if (col < 0 || col >= A.numCols) {
            throw std::invalid_argument("Invalid CSR column index");
        }
    }
}

std::vector<int> inverse_permutation(
    const std::vector<int>& permutation,
    int n
) {
    if (permutation.size() != static_cast<size_t>(n)) {
        throw std::invalid_argument("Wrong permutation size");
    }

    std::vector<int> inverse(n, -1);

    for (int i = 0; i < n; ++i) {
        int oldIndex = permutation[i];

        if (oldIndex < 0 || oldIndex >= n ||
            inverse[oldIndex] != -1) {
            throw std::invalid_argument("Invalid permutation");
        }

        inverse[oldIndex] = i;
    }

    return inverse;
}

// Contiguous adjacency representation.
struct Graph {
    std::vector<size_t> offsets;
    std::vector<int> neighbors;
    std::vector<int> degree;
};

Graph build_graph(const CSR& A) {
    const int n = A.numRows;

    Graph G;

    G.offsets.resize(static_cast<size_t>(n) + 1, 0);
    G.degree.resize(n, 0);

    // Count adjacency entries.
    for (int i = 0; i < n; ++i) {
        for (int k = A.rowIdx[i];
             k < A.rowIdx[i + 1]; ++k) {

            int j = A.colIdx[k];

            if (i == j || A.vals[k] == 0.0) {
                continue;
            }

            ++G.offsets[i + 1];
            ++G.offsets[j + 1];
        }
    }

    // Prefix sum to determine adjacency offsets.
    for (int i = 0; i < n; ++i) {
        G.offsets[i + 1] += G.offsets[i];
    }

    G.neighbors.resize(G.offsets.back());

    std::vector<size_t> cursor = G.offsets;

    // Fill contiguous adjacency storage.
    for (int i = 0; i < n; ++i) {
        for (int k = A.rowIdx[i];
             k < A.rowIdx[i + 1]; ++k) {

            int j = A.colIdx[k];

            if (i == j || A.vals[k] == 0.0) {
                continue;
            }

            G.neighbors[cursor[i]++] = j;
            G.neighbors[cursor[j]++] = i;
        }
    }

    // Remove duplicate edges and compact storage.
    size_t write = 0;

    for (int i = 0; i < n; ++i) {
        size_t begin = G.offsets[i];
        size_t end = G.offsets[i + 1];

        auto first = G.neighbors.begin() + begin;
        auto last = G.neighbors.begin() + end;

        std::sort(first, last);

        auto unique_end = std::unique(first, last);

        size_t count = unique_end - first;

        G.offsets[i] = write;
        G.degree[i] = static_cast<int>(count);

        for (size_t j = 0; j < count; ++j) {
            G.neighbors[write++] = G.neighbors[begin + j];
        }
    }

    G.offsets[n] = write;
    G.neighbors.resize(write);

    // Sort adjacency lists by increasing vertex degree.
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 100000)
    #endif
    for (int i = 0; i < n; ++i) {
        auto first = G.neighbors.begin() + G.offsets[i];
        auto last = G.neighbors.begin() + G.offsets[i + 1];

        std::sort(
            first,
            last,
            [&](int a, int b) {
                if (G.degree[a] != G.degree[b]) {
                    return G.degree[a] < G.degree[b];
                }

                return a < b;
            }
        );
    }

    return G;
}

} // namespace

// -----------------------------------------------------
// Compute Reverse Cuthill-McKee ordering
// -----------------------------------------------------

std::vector<int> compute_rcm(const CSR& A) {
    validate_csr(A);

    if (A.numRows != A.numCols) {
        throw std::invalid_argument(
            "RCM requires a square matrix"
        );
    }

    const int n = A.numRows;

    if (n == 0) {
        return {};
    }

    Graph G = build_graph(A);

    // Presort vertices by degree to avoid repeatedly
    // scanning the entire graph for starting vertices.
    std::vector<int> vertices(n);

    std::iota(vertices.begin(), vertices.end(), 0);

    std::sort(
        vertices.begin(),
        vertices.end(),
        [&](int a, int b) {
            if (G.degree[a] != G.degree[b]) {
                return G.degree[a] < G.degree[b];
            }

            return a < b;
        }
    );

    std::vector<unsigned char> visited(n, 0);

    // The ordering vector also serves as the BFS queue.
    std::vector<int> order;
    order.reserve(n);

    size_t head = 0;

    for (int start : vertices) {
        if (visited[start]) {
            continue;
        }

        visited[start] = 1;
        order.push_back(start);

        // Process the current connected component.
        while (head < order.size()) {
            int u = order[head++];

            for (size_t k = G.offsets[u];
                 k < G.offsets[u + 1]; ++k) {

                int v = G.neighbors[k];

                if (!visited[v]) {
                    visited[v] = 1;
                    order.push_back(v);
                }
            }
        }
    }

    // Reverse the Cuthill-McKee ordering.
    std::reverse(order.begin(), order.end());

    return order;
}

// -----------------------------------------------------
// Apply RCM permutation to CSR matrix
// -----------------------------------------------------

CSR apply_rcm(
    const CSR& A,
    const std::vector<int>& permutation
) {
    validate_csr(A);

    if (A.numRows != A.numCols) {
        throw std::invalid_argument("Matrix must be square");
    }

    const int n = A.numRows;

    std::vector<int> old_to_new =
        inverse_permutation(permutation, n);

    CSR B;

    B.numRows = n;
    B.numCols = n;

    // Preallocate all output arrays.
    B.rowIdx.resize(static_cast<size_t>(n) + 1, 0);
    B.colIdx.resize(A.colIdx.size());
    B.vals.resize(A.vals.size());

    // Calculate reordered row lengths.
    for (int newRow = 0; newRow < n; ++newRow) {
        int oldRow = permutation[newRow];

        B.rowIdx[newRow + 1] =
            A.rowIdx[oldRow + 1] -
            A.rowIdx[oldRow];
    }

    // Prefix sum to determine output offsets.
    for (int i = 0; i < n; ++i) {
        B.rowIdx[i + 1] += B.rowIdx[i];
    }

    // Reconstruct rows in parallel.
    // Each thread writes to a separate output region.
    #ifdef _OPENMP
    #pragma omp parallel if(n >= 100000)
    #endif
    {
        // Reuse one temporary buffer per thread.
        std::vector<std::pair<int, double>> entries;

        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (int newRow = 0; newRow < n; ++newRow) {
            int oldRow = permutation[newRow];

            int start = A.rowIdx[oldRow];
            int end = A.rowIdx[oldRow + 1];

            entries.clear();
            entries.reserve(static_cast<size_t>(end - start));

            // Map old column indices to new indices.
            for (int k = start; k < end; ++k) {
                int oldCol = A.colIdx[k];
                int newCol = old_to_new[oldCol];

                entries.emplace_back(newCol, A.vals[k]);
            }

            // Maintain sorted CSR columns.
            std::sort(
                entries.begin(),
                entries.end(),
                [](const auto& a, const auto& b) {
                    return a.first < b.first;
                }
            );

            // Write directly into preallocated storage.
            int output = B.rowIdx[newRow];

            for (const auto& entry : entries) {
                B.colIdx[output] = entry.first;
                B.vals[output] = entry.second;
                ++output;
            }
        }
    }

    return B;
}

// -----------------------------------------------------
// Permute vector into RCM ordering
// -----------------------------------------------------

std::vector<double> permute_vector(
    const std::vector<double>& original,
    const std::vector<int>& permutation
) {
    if (original.size() >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Vector exceeds index capacity");
    }

    const int n = static_cast<int>(original.size());

    inverse_permutation(permutation, n);

    std::vector<double> result(n);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 100000)
    #endif
    for (int i = 0; i < n; ++i) {
        result[i] = original[permutation[i]];
    }

    return result;
}

// -----------------------------------------------------
// Restore original vector ordering
// -----------------------------------------------------

std::vector<double> unpermute_vector(
    const std::vector<double>& reordered,
    const std::vector<int>& permutation
) {
    if (reordered.size() >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Vector exceeds index capacity");
    }

    const int n = static_cast<int>(reordered.size());

    inverse_permutation(permutation, n);

    std::vector<double> result(n);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 100000)
    #endif
    for (int i = 0; i < n; ++i) {
        result[permutation[i]] = reordered[i];
    }

    return result;
}

// -----------------------------------------------------
// Calculate matrix bandwidth
// -----------------------------------------------------

int matrix_bandwidth(const CSR& A) {
    validate_csr(A);

    int bandwidth = 0;

    #ifdef _OPENMP
    #pragma omp parallel for reduction(max:bandwidth) schedule(static) if(A.numRows >= 100000)
    #endif
    for (int i = 0; i < A.numRows; ++i) {
        for (int k = A.rowIdx[i];
             k < A.rowIdx[i + 1]; ++k) {

            if (A.vals[k] == 0.0) {
                continue;
            }

            int distance = i - A.colIdx[k];

            if (distance < 0) {
                distance = -distance;
            }

            bandwidth = std::max(bandwidth, distance);
        }
    }

    return bandwidth;
}
