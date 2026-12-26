#include "Support.hpp"
#include <random>

// Differential coverage for physical slot reuse, repeated roots, exceptional
// input values, unaligned columns, vector boundaries and all eight tail sizes.
int main() {
    using namespace molang;
    std::mt19937 rng(2651);
    size_t executed = 0;
    const auto x = Intern("x");
    const auto y = Intern("y");
    Scope scope;
    const char* terms[] = {"v.x", "v.y", "0.25", "1", "0", "2.5"};
    const char* signs[] = {"+", "-", "*"};
    for (unsigned trial = 0; trial < 256; ++trial) {
        std::vector<ExprPtr> roots;
        const size_t count = 1 + trial % 5;
        for (size_t j = 0; j < count; ++j) {
            std::string text = terms[rng() % 2];
            const size_t depth = 1 + rng() % 9;
            for (size_t d = 0; d < depth; ++d) {
                std::string other = terms[rng() % 6];
                if (rng() & 1) text.swap(other);
                text = "(" + text + signs[rng() % 3] + other + ")";
            }
            roots.push_back(Expr::Parse(text));
        }
        if (trial % 3 == 0) roots.push_back(roots[0]);
        auto program = FloatProgram::Compile(roots);
        if (!program) return 1;
        executed += program->PrepareNative();
        const size_t n = trial % 144 + 1;
        std::vector<float> a(n), b(n);
        for (size_t j = 0; j < n; ++j) {
            a[j] = std::bit_cast<float>(static_cast<uint32_t>(rng()));
            b[j] = std::bit_cast<float>(static_cast<uint32_t>(rng()));
        }
        std::vector<const float*> in;
        std::vector<float*> out;
        for (const auto& field : program->Inputs()) in.push_back(field.id == x ? a.data() : b.data());
        std::vector<std::vector<float>> data(roots.size(), std::vector<float>(n + 2, 888));
        for (auto& column : data) out.push_back(column.data() + 1);
        if (!program->Run(n, in, out)) return 2;
        for (size_t j = 0; j < n; ++j) {
            scope.variables.SetNumber(x, a[j]);
            scope.variables.SetNumber(y, b[j]);
            for (size_t k = 0; k < roots.size(); ++k) {
                const float expected = static_cast<float>(roots[k]->NumberInterpreted(scope));
                if (std::bit_cast<uint32_t>(expected) != std::bit_cast<uint32_t>(out[k][j])) {
                    std::fprintf(stderr, "Trial %u lane %zu %s\n", trial, j, roots[k]->Canonical().c_str());
                    return 3;
                }
            }
        }
        for (const auto& column : data)
            if (column.front() != 888 || column.back() != 888) return 4;
    }
    std::printf("%zu of 256 graphs prepared native code\n", executed);
}
