#include <iostream>
#include <fstream>
#include <stdexcept>
#include <string>

// fplll
#include <fplll/fplll.h>

// 整数矩阵类型
using MyMatrix = fplll::ZZ_mat<mpz_t>;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>\n";
        return 1;
    }
    std::string input_filename = argv[1];
    std::string output_filename = argv[2];

    try {
        // 1) 读取输入矩阵（方括号格式，fplll 支持 >> 解析）
        std::ifstream in_file(input_filename);
        if (!in_file.is_open()) {
            throw std::runtime_error("Error: Cannot open input file " + input_filename);
        }
        MyMatrix B;
        in_file >> B;
        in_file.close();

        std::cout << "Successfully read a " << B.get_rows() << "x" << B.get_cols()
                  << " matrix from " << input_filename << "\n";

        // 2) LLL 规约（就地修改）
        std::cout << "Performing LLL reduction...\n";
        int ret = fplll::lll_reduction(B, 0.99); // 与原来一致
        if (ret != 0) {
            throw std::runtime_error("fplll::lll_reduction failed with non-zero status.");
        }
        std::cout << "LLL reduction completed.\n";

        // 3) 以「方括号 + 十进制整数字面量」写回（不再用 scientific、不再 get_d）
        std::ofstream out_file(output_filename);
        if (!out_file.is_open()) {
            throw std::runtime_error("Error: Cannot open output file " + output_filename);
        }

        out_file << "[\n";
        for (int i = 0; i < B.get_rows(); ++i) {
            out_file << "[";
            for (int j = 0; j < B.get_cols(); ++j) {
                // 直接输出整数元素；operator<< 对 Z_NR<mpz_t> 会写十进制整数字符串
                out_file << B[i][j];
                if (j + 1 < B.get_cols()) out_file << " ";
            }
            out_file << "]\n";
        }
        out_file << "]\n";
        out_file.close();

        std::cout << "Reduced basis written to " << output_filename << "\n";
    } catch (const std::exception& e) {
        std::cerr << "An error occurred: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
