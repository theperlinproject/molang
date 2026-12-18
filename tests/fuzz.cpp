// Untrusted-input robustness: random token soup and byte strings must never
// crash, hang or allocate without bound. Also usable as a libFuzzer target
// with -DMOLANG_LIBFUZZER.
#include "Support.hpp"

#include <random>

namespace {
    void Run(std::string_view text) {
        auto expr = molang::Expr::Parse(text);
        test::Host host;
        molang::Scope s;
        s.host = &host;
        s.arrays["array.a"] = {molang::Value::Num(1)};
        expr->Number(s);
        expr->Eval(s);
        if (const auto* sig = expr->Batch()) {
            std::vector<double> col(9, 1.5), out(9);
            std::vector<const double*> in(sig->inputs.size(), col.data());
            std::vector<std::vector<double>> o(sig->outputs.size(), std::vector<double>(9));
            std::vector<double*> outs;
            for (auto& v : o)
                outs.push_back(v.data());
            molang::BatchColumns c;
            c.count = 9;
            c.inputs = in;
            c.outputs = outs;
            expr->EvaluateColumns(c, out, molang::Backend::SIMD);
            expr->EvaluateColumns(c, out, molang::Backend::JIT);
            expr->EvaluateColumns(c, out, molang::Backend::Scalar);
        }
    }
}

#ifdef MOLANG_LIBFUZZER
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    Run(std::string_view(reinterpret_cast<const char*>(data), size));
    return 0;
}
#else
int main(int argc, char** argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 30000;
    std::mt19937_64 rng(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 7);
    const char* tokens[] = {"v.a", "t.b", "q.x", "q.list", "q.entity", "c.slot", "math.sin", "math.random",
                            "math.clamp", "loop", "for_each", "break", "continue", "return", "(", ")", "{", "}", "[",
                            "]", ",", ";", "?", ":", "??", "+", "-", "*", "/", "!", "<", "<=", "==", "!=", "&&",
                            "||", "=", "->", "1", "0", "1024", "'s'", "array.a", "geometry.x", "this", ".5", "v.a.b",
                            "math.die_roll", "math.ease_in_out_bounce", "query.test"};
    for (int i = 0; i < iterations; ++i) {
        std::string text;
        if (i % 4 == 0) {
            const size_t n = rng() % 64;
            for (size_t j = 0; j < n; ++j)
                text.push_back(static_cast<char>(rng() % 256));
        } else {
            const size_t n = 1 + rng() % 40;
            for (size_t j = 0; j < n; ++j) {
                text += tokens[rng() % std::size(tokens)];
                text.push_back(' ');
            }
        }
        Run(text);
    }
    // Pathological shapes.
    Run(std::string(100000, '('));
    Run(std::string(60000, '-') + "1");
    Run("loop(1024,{loop(1024,{loop(1024,{v.x=v.x+1;});});});");
    std::string chain = "1";
    for (int i = 0; i < 4000; ++i)
        chain += "+v.a";
    Run(chain);
    if (molang::Expr::Parse(chain)->Ok())
        test::Fail("over-deep chain must be rejected rather than recursed");
    std::string ok = "1";
    for (int i = 0; i < 200; ++i)
        ok += "+v.a";
    if (!molang::Expr::Parse(ok)->Ok())
        test::Fail("ordinary long sums must still parse");
    return test::Finish("fuzz");
}
#endif
