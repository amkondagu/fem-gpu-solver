#include "read_mtx.h"
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

COO read_mtx(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open matrix: " + path);
    std::string line, banner, object, format, field, symmetry;
    std::getline(input, line);
    std::istringstream header(line);
    header >> banner >> object >> format >> field >> symmetry;
    if (banner != "%%MatrixMarket" || object != "matrix" || format != "coordinate" ||
        (field != "real" && field != "integer" && field != "pattern") ||
        (symmetry != "general" && symmetry != "symmetric"))
        throw std::runtime_error("Unsupported Matrix Market header: " + path);
    auto next_line = [&]() {
        while (std::getline(input, line)) {
            const auto first = line.find_first_not_of(" \t\r");
            if (first != std::string::npos && line[first] != '%') return true;
        }
        return false;
    };
    COO coo{};
    long long rows, cols, entries;
    if (!next_line()) throw std::runtime_error("Missing matrix dimensions");
    std::istringstream dimensions(line);
    if (!(dimensions >> rows >> cols >> entries) || rows <= 0 || cols <= 0 || entries < 0 ||
        rows > std::numeric_limits<int>::max() || cols > std::numeric_limits<int>::max() ||
        entries > std::numeric_limits<int>::max() || (symmetry == "symmetric" && rows != cols))
        throw std::runtime_error("Invalid matrix dimensions");
    coo.numRows = static_cast<int>(rows); coo.numCols = static_cast<int>(cols);
    for (long long k = 0; k < entries; ++k) {
        if (!next_line()) throw std::runtime_error("Truncated matrix entries");
        std::istringstream entry(line);
        long long row, col;
        double value = 1;
        if (!(entry >> row >> col) || (field != "pattern" && !(entry >> value)) ||
            row < 1 || row > rows || col < 1 || col > cols || !std::isfinite(value))
            throw std::runtime_error("Invalid matrix entry");
        coo.rows.push_back(static_cast<int>(row - 1));
        coo.cols.push_back(static_cast<int>(col - 1));
        coo.vals.push_back(value);
        if (symmetry == "symmetric" && row != col) {
            coo.rows.push_back(static_cast<int>(col - 1));
            coo.cols.push_back(static_cast<int>(row - 1));
            coo.vals.push_back(value);
        }
        if (coo.vals.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("CSR exceeds 32-bit entry limit");
    }
    if (next_line()) throw std::runtime_error("Extra matrix entries");
    return coo;
}

CSR convert_COO_CSR(const COO& coo) {
    if (coo.numRows < 0 || coo.numCols < 0 || coo.rows.size() != coo.cols.size() ||
        coo.rows.size() != coo.vals.size() || coo.vals.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Invalid COO dimensions or lengths");
    CSR csr{};
    csr.numRows = coo.numRows; csr.numCols = coo.numCols;
    csr.rowIdx.assign(static_cast<std::size_t>(coo.numRows) + 1, 0);
    for (std::size_t k = 0; k < coo.rows.size(); ++k) {
        if (coo.rows[k] < 0 || coo.rows[k] >= coo.numRows || coo.cols[k] < 0 ||
            coo.cols[k] >= coo.numCols || !std::isfinite(coo.vals[k]))
            throw std::invalid_argument("Invalid COO coordinate/value");
        ++csr.rowIdx[coo.rows[k] + 1];
    }
    for (int row = 0; row < coo.numRows; ++row) csr.rowIdx[row + 1] += csr.rowIdx[row];
    auto cursor = csr.rowIdx;
    csr.colIdx.resize(coo.vals.size()); csr.vals.resize(coo.vals.size());
    for (std::size_t k = 0; k < coo.rows.size(); ++k) {
        const int position = cursor[coo.rows[k]]++;
        csr.colIdx[position] = coo.cols[k]; csr.vals[position] = coo.vals[k];
    }
    return csr;
}
