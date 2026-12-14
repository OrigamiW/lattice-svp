#include <charconv>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fplll/fplll.h>
#include <gmp.h>

using Matrix = fplll::ZZ_mat<mpz_t>;

static void read_matrix(const std::string& path, Matrix& basis) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open " + path);

    std::vector<std::vector<std::string>> rows;
    for (std::string line; std::getline(input, line);) {
        std::istringstream fields(line);
        std::vector<std::string> row;
        for (std::string value; fields >> value;) row.push_back(value);
        if (row.empty()) continue;
        if (!rows.empty() && row.size() != rows.front().size())
            throw std::runtime_error("matrix rows have different lengths");
        rows.push_back(std::move(row));
    }
    if (input.bad()) throw std::runtime_error("cannot read " + path);
    if (rows.empty()) throw std::runtime_error("empty matrix");

    basis.resize(rows.size(), rows.front().size());
    for (int i = 0; i < basis.get_rows(); ++i) {
        for (int j = 0; j < basis.get_cols(); ++j) {
            const auto& value = rows[i][j];
            const auto start = value[0] == '-' || value[0] == '+' ? 1u : 0u;
            if (value.find_first_not_of("0123456789", start) != std::string::npos ||
                mpz_set_str(basis[i][j].get_data(), value.c_str() + (value[0] == '+'), 10) != 0)
                throw std::runtime_error("invalid integer at row " + std::to_string(i + 1) +
                                         ", column " + std::to_string(j + 1));
        }
    }
}

static void write_matrix(const std::string& path, const Matrix& basis) {
    std::ofstream output(path);
    if (!output) throw std::runtime_error("cannot open " + path);
    for (int i = 0; i < basis.get_rows(); ++i) {
        for (int j = 0; j < basis.get_cols(); ++j) {
            if (j) output << ' ';
            output << basis[i][j];
        }
        output << '\n';
    }
    output.close();
    if (!output) throw std::runtime_error("cannot write " + path);
}

int main(int argc, char* argv[]) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " INPUT OUTPUT BETA\n";
        return 2;
    }

    const std::string_view arg(argv[3]);
    int beta = 0;
    const auto end = arg.data() + arg.size();
    const auto result = std::from_chars(arg.data(), end, beta);
    if (result.ec != std::errc{} || result.ptr != end || beta < 2) {
        std::cerr << "BETA must be an integer of at least 2\n";
        return 2;
    }

    try {
        Matrix basis;
        read_matrix(argv[1], basis);
        if (beta > basis.get_rows())
            throw std::runtime_error("BETA exceeds the number of basis vectors");

        const int status = beta == 2 ? fplll::lll_reduction(basis, 0.99)
                                     : fplll::bkz_reduction(basis, beta, fplll::BKZ_DEFAULT);
        if (status != fplll::RED_SUCCESS)
            throw std::runtime_error("fplll reduction failed with status " + std::to_string(status));

        write_matrix(argv[2], basis);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
