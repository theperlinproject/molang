#include "Support.hpp"
#include <limits>
using namespace molang;
using test::Fail;

int main() {
    std::vector<ExprPtr> expressions;
    for (auto source : {"v.x * 2 + 1", "math.clamp(v.x * 2 + 1, 0, 1)", "v.x * 2 + 1", "v.x / v.y",
                        "math.hermite_blend(v.x)", "math.lerp(v.x,v.y,v.y)", "v.x + v.x", "v.y * v.x - v.y",
                        "v.x > v.y ? v.y : v.x", "math.sin(v.x)", "math.ease_in_quad(v.x,v.y,v.x)", "v.x/3",
                        "2-v.y", "math.min(v.x,v.y)", "math.max(v.x,v.y)", "v.x", "4"}) {
        expressions.push_back(Expr::Parse(source));
    }
    auto graph = FloatProgram::Compile(expressions);
    auto shared = FloatProgram::Compile(std::span(expressions).first(3));
    if (!graph || !shared || shared->Operations() != 3 || graph->Inputs().size() != 2 ||
        graph->Outputs() != expressions.size()) {
        Fail("fused shape");
        return test::Finish("float_program");
    }
    for (auto source : {"v.x=2;return v.x;", "math.random(0,1)", "q.a == 'test'", "bad("}) {
        ExprPtr invalid[] = {Expr::Parse(source)};
        if (FloatProgram::Compile(invalid))
            Fail(source);
    }
    Scope scope;
    scope.variables["typed"] = Value::Str("ok");
    for (auto text : {"0", "1", "'hello'", "''", "v.typed", "v.absent", "v.typed == 'ok'", "v.absent ?? 1"}) {
        auto expr = Expr::Parse(text);
        if (!expr->Ok() || expr->Test(scope) != expr->EvalReference(scope).Truthy())
            Fail(text);
    }
    const auto x = Intern("x"), y = Intern("y");
    for (size_t n : {1, 7, 31, 32, 33, 127, 128, 129, 513, 4097}) {
        std::vector<float> a(n), b(n);
        for (size_t j = 0; j < n; ++j) {
            a[j] = (int(j % 17) - 8) * .375f;
            b[j] = (int(j % 13) - 5) * .125f;
        }
        if (n > 32) {
            a[0] = -0.f;
            a[1] = std::numeric_limits<float>::max();
            a[2] = std::numeric_limits<float>::infinity();
            b[0] = 0;
            b[1] = 1.e-8f;
            b[2] = -0.f;
        }
        std::vector<std::vector<float>> results(expressions.size(), std::vector<float>(n + 1, 999.f));
        const float* reads[] = {a.data(), b.data()};
        std::vector<float*> writes;
        for (auto& r : results)
            writes.push_back(r.data());
        if (!graph->Run(n, reads, writes))
            Fail("run");
        for (size_t i = 0; i < expressions.size(); ++i) {
            for (size_t j = 0; j < n; ++j) {
                scope.variables.SetNumber(x, a[j]);
                scope.variables.SetNumber(y, b[j]);
                float expected = static_cast<float>(expressions[i]->NumberInterpreted(scope));
                if (std::bit_cast<uint32_t>(expected) != std::bit_cast<uint32_t>(results[i][j])) {
                    Fail(expressions[i]->Canonical());
                    break;
                }
            }
            if (results[i][n] != 999.f)
                Fail("tail overrun");
        }
        writes.back() = nullptr;
        if (graph->Run(n, reads, writes))
            Fail("null output");
    }
    for (auto sources : {std::vector<const char*>{"v.x * 2 + 1"},
                         std::vector<const char*>{"v.x * v.y + 1", "2-v.y", "v.x-v.y", "v.x", "4"}}) {
        std::vector<ExprPtr> channels;
        for (auto text : sources) channels.push_back(Expr::Parse(text));
        auto executable = FloatProgram::Compile(channels);
        if (!executable) return 1;
        const bool native = executable->PrepareNative();
        std::printf("float native %d channels %zu\n", native, channels.size());
        float a[137]{}, b[137]{};
        for (int j = 0; j < 137; ++j) { a[j] = float(j - 70); b[j] = j * .375f; }
        a[0] = -0.f;
        a[1] = std::numeric_limits<float>::max();
        b[1] = 3;
        a[2] = std::numeric_limits<float>::infinity();
        b[3] = std::numeric_limits<float>::quiet_NaN();
        std::vector<const float*> reads;
        for (const auto& input : executable->Inputs()) reads.push_back(input.id == x ? a : b);
        std::vector<std::vector<float>> out(channels.size(), std::vector<float>(138, 666));
        std::vector<float*> writes;
        for (auto& o : out) writes.push_back(o.data());
        if (!executable->Run(137, reads, writes)) return 1;
        for (size_t i = 0; i < channels.size(); ++i) {
            for (int j = 0; j < 137; ++j) {
                scope.variables.SetNumber(x, a[j]);
                scope.variables.SetNumber(y, b[j]);
                float expected = static_cast<float>(channels[i]->NumberInterpreted(scope));
                if (std::bit_cast<uint32_t>(expected) != std::bit_cast<uint32_t>(out[i][j]))
                    Fail("native float differential");
            }
            if (out[i].back() != 666) Fail("native float tail");
        }
    }
    auto linear = gpu::CompileUnitLinear(*expressions[0]);
    if (!linear || linear->input != x || linear->multiplier != 2 || linear->bias != 1 ||
        gpu::CompileUnitLinear(*Expr::Parse("(v.x + 1)*2")) ||
        gpu::CompileUnitLinear(*Expr::Parse("v.x * v.x")))
        Fail("affine order");
    return test::Finish("float_program");
}
