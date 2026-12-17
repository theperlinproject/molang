// Randomised differential testing: random programs and adversarial inputs are
// evaluated by every backend and the results compared bit for bit (NaN payloads
// excepted). Usage: molang-differential [programs] [seed]
#include "Support.hpp"

#include <limits>
#include <random>

using namespace test;
using molang::Value;

namespace {
    std::mt19937_64 rng;

    int Pick(int n) {
        return static_cast<int>(rng() % static_cast<uint64_t>(n));
    }

    const char* kVars[] = {"v.a", "v.b", "v.c", "v.d", "v.e"};
    const char* kUnary[] = {"abs", "floor", "ceil", "round", "trunc", "sqrt", "sign", "hermite_blend", "sin",
                            "cos", "asin", "acos", "atan", "exp", "ln", "min_angle", "sinh", "cosh", "tanh"};
    const char* kBinary[] = {"copy_sign", "min", "max", "atan2", "pow", "mod"};
    const char* kTernary[] = {"clamp", "lerp", "inverse_lerp", "lerprotate", "ease_in_quad", "ease_out_cubic",
                              "ease_in_out_sine", "ease_in_out_bounce", "ease_out_elastic", "ease_in_back"};
    const char* kOps[] = {"+", "-", "*", "/", "<", ">", "<=", ">=", "==", "!=", "&&", "||"};
    const char* kConstants[] = {"0", "1", "2.5", "0.1", "1000", "0.001", "360", "180", "90", "0.5", "3", "7"};

    std::string Expr(int depth);

    std::string Leaf() {
        switch (Pick(6)) {
        case 0:
        case 1:
            return kConstants[Pick(std::size(kConstants))];
        case 2:
        case 3:
            return kVars[Pick(std::size(kVars))];
        case 4:
            return Pick(2) ? "q.x" : "q.y";
        default:
            return Pick(3) ? "q.test(" + std::string(kConstants[Pick(std::size(kConstants))]) + ")" : "this";
        }
    }

    std::string Expr(int depth) {
        if (depth <= 0 || Pick(5) == 0)
            return Leaf();
        switch (Pick(10)) {
        case 0:
            return "-" + Expr(depth - 1);
        case 1:
            return "!" + Expr(depth - 1);
        case 2:
        case 3:
        case 4:
            return "(" + Expr(depth - 1) + " " + kOps[Pick(std::size(kOps))] + " " + Expr(depth - 1) + ")";
        case 5:
            return "math." + std::string(kUnary[Pick(std::size(kUnary))]) + "(" + Expr(depth - 1) + ")";
        case 6:
            return "math." + std::string(kBinary[Pick(std::size(kBinary))]) + "(" + Expr(depth - 1) + ", " +
                   Expr(depth - 1) + ")";
        case 7:
            return "math." + std::string(kTernary[Pick(std::size(kTernary))]) + "(" + Expr(depth - 1) + ", " +
                   Expr(depth - 1) + ", " + Expr(depth - 1) + ")";
        case 8:
            return "(" + Expr(depth - 1) + " ? " + Expr(depth - 1) + " : " + Expr(depth - 1) + ")";
        default:
            return Pick(2) ? "(" + Expr(depth - 1) + " ? " + Expr(depth - 1) + ")"
                           : "(" + std::string(kVars[Pick(std::size(kVars))]) + " ?? " + Expr(depth - 1) + ")";
        }
    }

    std::string Program() {
        if (Pick(3))
            return Expr(1 + Pick(4));
        std::string p;
        const int statements = 1 + Pick(4);
        for (int i = 0; i < statements; ++i) {
            switch (Pick(5)) {
            case 0:
                p += "t.t" + std::to_string(Pick(2)) + " = " + Expr(2) + "; ";
                break;
            case 1:
                p += std::string(kVars[Pick(std::size(kVars))]) + " = " + Expr(2) + "; ";
                break;
            case 2:
                p += "loop(" + std::to_string(Pick(4)) + ", { t.t0 = t.t0 + " + Expr(1) + "; }); ";
                break;
            case 3:
                p += "(" + Expr(1) + ") ? { v.c = " + Expr(1) + "; }; ";
                break;
            default:
                p += "v.e = t.t" + std::to_string(Pick(2)) + " * 2; ";
                break;
            }
        }
        return p + "return " + Expr(2) + " + t.t0;";
    }

    double Input() {
        constexpr double inf = std::numeric_limits<double>::infinity();
        static const double special[] = {0.0,  -0.0, 1.0,   -1.0,   0.5,    2.0,    1e300,    -1e300, inf,
                                         -inf, NAN,  5e-324, 90.0, 180.0, 360.0, -270.0, 0.49999999999999994, 2.5};
        if (Pick(3) == 0)
            return special[Pick(std::size(special))];
        return std::uniform_real_distribution<double>(-1000, 1000)(rng) * (Pick(2) ? 1 : 0.001);
    }

    struct Lane {
        double vars[5];
        bool present[5];
        double x, y, self;
    };

    void Prepare(molang::Scope& s, const Lane& l) {
        for (int i = 0; i < 5; ++i)
            if (l.present[i])
                s.variables[kVars[i] + 2] = Value::Num(l.vars[i]);
        s.thisValue = l.self;
    }

    double QueryValue(const molang::BatchInput& in, const Lane& l) {
        const std::string& name = molang::SymbolName(in.id);
        if (name == "x")
            return l.x;
        if (name == "y")
            return l.y;
        if (name == "test")
            return 17 + (in.args.empty() ? 0 : in.args[0]);
        return 0;
    }
}

int main(int argc, char** argv) {
    const int programs = argc > 1 ? std::atoi(argv[1]) : 4000;
    rng.seed(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 20261217);
    constexpr size_t lanes = 37;
    molang::EnableStatistics(true);
    auto gpu = molang::gpu::CreateOpenCLDevice(true);
    std::printf("simd kernels:");
    for (const auto& k : molang::diagnostics::SimdKernels())
        std::printf(" %s", k.c_str());
    std::printf("; selected %s; gpu %s\n", molang::SelectedSimd(), gpu ? gpu->Name() : "none");
    size_t batchable = 0, kernels = 0, jitted = 0, gpuRuns = 0, bailouts = 0;
    for (int p = 0; p < programs && failures < 20; ++p) {
        const std::string text = Program();
        auto expr = molang::Expr::Parse(text);
        if (!expr->Ok()) {
            Fail("generated program did not parse: " + text + " (" + expr->Error() + ")");
            continue;
        }
        std::vector<Lane> data(lanes);
        for (auto& l : data) {
            for (int i = 0; i < 5; ++i) {
                l.vars[i] = Input();
                l.present[i] = Pick(8) != 0;
            }
            l.x = Input();
            l.y = Input();
            l.self = Input();
        }
        std::vector<double> reference(lanes);
        std::vector<molang::Scope> refScopes(lanes);
        std::vector<Host> hosts(lanes);
        for (size_t k = 0; k < lanes; ++k) {
            hosts[k].x = data[k].x;
            hosts[k].y = data[k].y;
            molang::Scope& r = refScopes[k];
            r.host = &hosts[k];
            Prepare(r, data[k]);
            reference[k] = expr->NumberInterpreted(r);
            molang::Scope v;
            v.host = &hosts[k];
            Prepare(v, data[k]);
            const auto before = molang::GetStatistics().fallbacks;
            const double vm = expr->Number(v);
            bailouts += molang::GetStatistics().fallbacks - before;
            if (!Same(vm, reference[k]))
                Fail("VM differs: " + text + " lane " + std::to_string(k) + ": " + std::to_string(vm) + " vs " +
                     std::to_string(reference[k]));
            for (auto it = r.variables.begin(); it != r.variables.end(); ++it) {
                const Value* got = v.variables.Find(it.id());
                if (!got || !Same(got->n, (*it).second.n))
                    Fail("VM variable " + molang::SymbolName(it.id()) + " differs: " + text);
            }
        }
        const auto* sig = expr->Batch();
        if (!sig)
            continue;
        ++batchable;
        // Columns in signature order.
        std::vector<std::vector<double>> in(sig->inputs.size(), std::vector<double>(lanes));
        std::vector<const double*> inPtr;
        for (size_t i = 0; i < sig->inputs.size(); ++i) {
            const auto& input = sig->inputs[i];
            for (size_t k = 0; k < lanes; ++k) {
                double v = 0;
                switch (input.kind) {
                case molang::BatchInput::Kind::Variable:
                    for (int j = 0; j < 5; ++j)
                        if (molang::SymbolName(input.id) == kVars[j] + 2 && data[k].present[j])
                            v = data[k].vars[j];
                    break;
                case molang::BatchInput::Kind::Query:
                    v = QueryValue(input, data[k]);
                    break;
                case molang::BatchInput::Kind::This:
                    v = data[k].self;
                    break;
                default:
                    break;
                }
                in[i][k] = v;
            }
            inPtr.push_back(in[i].data());
        }
        // Expected outputs: the reference scope's final value, else the input value.
        std::vector<std::vector<double>> expectedOut(sig->outputs.size(), std::vector<double>(lanes));
        for (size_t o = 0; o < sig->outputs.size(); ++o)
            for (size_t k = 0; k < lanes; ++k) {
                const Value* v = refScopes[k].variables.Find(sig->outputs[o]);
                expectedOut[o][k] = v ? v->n : 0;
            }
        auto check = [&](const char* name, auto&& run) {
            std::vector<std::vector<double>> out(sig->outputs.size(), std::vector<double>(lanes, -7));
            std::vector<double*> outPtr;
            for (auto& o : out)
                outPtr.push_back(o.data());
            molang::BatchColumns cols;
            cols.count = lanes;
            cols.inputs = inPtr;
            cols.outputs = outPtr;
            std::vector<double> result(lanes, 12345);
            if (!run(cols, result))
                return false;
            for (size_t k = 0; k < lanes; ++k) {
                if (!Same(result[k], reference[k]))
                    Fail(std::string(name) + " differs: " + text + " lane " + std::to_string(k) + ": " +
                         std::to_string(result[k]) + " vs " + std::to_string(reference[k]));
                for (size_t o = 0; o < out.size(); ++o)
                    if (!Same(out[o][k], expectedOut[o][k]))
                        Fail(std::string(name) + " output differs: " + text);
            }
            return true;
        };
        using molang::Backend;
        check("bytecode-batch", [&](auto& c, auto& r) { return expr->EvaluateColumns(c, r, Backend::Bytecode); });
        check("scalar-batch", [&](auto& c, auto& r) { return expr->EvaluateColumns(c, r, Backend::Scalar); });
        check("automatic", [&](auto& c, auto& r) { return expr->EvaluateColumns(c, r, Backend::Automatic); });
        bool any = false;
        for (const auto& k : molang::diagnostics::SimdKernels())
            any |= check(k.c_str(), [&](auto& c, auto& r) { return molang::diagnostics::RunSimdKernel(*expr, k, c, r); });
        kernels += any;
        jitted += check("jit", [&](auto& c, auto& r) { return expr->EvaluateColumns(c, r, Backend::JIT); });
        if (gpu)
            gpuRuns += check("opencl", [&](auto& c, auto& r) { return gpu->Dispatch(*expr, c, r); });
    }
    std::printf("%d programs, %zu batchable, %zu SIMD kernels, %zu JIT, %zu OpenCL, %zu VM fallbacks\n", programs,
                batchable, kernels, jitted, gpuRuns, bailouts);
    return Finish("differential");
}
