#include <array>
#include "Support.hpp"
#include <chrono>
#include <cstdlib>
#include <fstream>

using namespace molang;
using namespace molang::gpu;
using test::Fail;

int main(int argc, char** argv) {
    const bool files = argc > 1;
    const bool validate = files && std::string_view(argv[1]) == "--validate-glsl";
    const ExprPtr channels[] = {
        Expr::Parse("v.age * 2 + 1"),
        Expr::Parse("math.clamp(v.age * 2 + 1, 0, 1)"),
        Expr::Parse("math.sin(v.phase * 180) * (v.age * 2 + 1)"),
        Expr::Parse("v.age / v.phase"),
        Expr::Parse("math.copy_sign(math.round(v.age), v.phase)"),
        Expr::Constant(.25)
    };
    if (OpenCLCompiled() || CreateOpenCLDevice() || !EmitKernel(*channels[0], Language::GLSL).empty())
        Fail("legacy compute backend active");
    if (*CompileDraw(channels, Language::GLSL)) Fail("strict mode accepted native trig");
    for (auto text : {"v.x=1;return v.x;", "math.random(0,1)", "q.name == 'x'", "1 +"}) {
        ExprPtr bad[] = {channels[0], Expr::Parse(text)};
        auto p = CompileDraw(bad, Language::GLSL, true);
        if (*p || p->error.empty() || !p->source.empty()) Fail("invalid draw fallback");
    }
    for (auto lang : {Language::GLSL, Language::HLSL}) {
        ExprPtr repeated[] = {channels[0], channels[1], channels[0]};
        auto shared = CompileDraw(repeated, lang, true);
        if (!*shared || shared->outputs != 3 || shared->operations != 3 ||
            !shared->source.contains("o2 = m1;")) Fail("repeated draw roots");
        const bool glsl = lang == Language::GLSL;
        auto p = CompileDraw(channels, lang, true);
        if (!*p || p != CompileDraw(channels, lang, true) || p->inputs.size() != 2 ||
            p->outputs != 6 || p->source.contains("numthreads") || p->source.contains("gl_Global") ||
            p->source.contains("buffer") || p->source.contains("register(") || p->source.contains("double")) {
            Fail("draw function " + p->error);
            continue;
        }
        if (SymbolName(p->inputs[0].id) != "age" || SymbolName(p->inputs[1].id) != "phase")
            Fail("unstable shader input order");
        auto pair = CompileDraw(std::span(channels).first(2), lang);
        if (pair->operations != 3 || pair->inputs.size() != 1) Fail("shared subexpression was duplicated");
        const std::string call = "float a,b,c,d,e,f; molangEval(channels.x,channels.y,a,b,c,d,e,f);";
        std::string src = glsl ? "#version 450\n" : "";
        src += p->source;
        src += glsl ? "layout(location=0) in vec2 channels; layout(location=0) out vec4 color; void main() {" + call +
                       "color=vec4(a,b,c,d); gl_Position=vec4(e,f,0.0,1.0); gl_PointSize=1.0;}\n"
                    : "float4 main(float2 channels:TEXCOORD0, out float4 color:TEXCOORD0):SV_Position {" + call +
                       "color=float4(a,b,c,d);return float4(e,f,0.0,1.0);}\n";
        if (files) {
            const std::string path = glsl ? "draw.vert" : "draw.vert.hlsl";
            std::ofstream(path) << src;
            if (validate) {
                const std::string cmd = std::string("glslangValidator -V -S vert -e main ") +
                    (glsl ? "" : "-D ") + path + " -o " + path + ".spv";
                if (std::system(cmd.c_str())) Fail("failed shader validation " + path);
            }
        }
        const auto start = std::chrono::steady_clock::now();
        for (size_t k = 0; k < 100000; ++k)
            if (CompileDraw(channels, lang, true) != p) Fail("cache miss");
        const auto ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
        std::printf("%s %zu operations, %.1f ns per cache hit\n", glsl ? "GLSL" : "HLSL", p->operations, ns/100000);
    }
    // Extracted math names and argument counts from the supplied operator table.
    std::vector<ExprPtr> functions;
    Scope scope;
    scope.variables["x"] = Value::Num(.25);
    scope.variables["y"] = Value::Num(.5);
    for (const auto& [name, argcExpected] : std::initializer_list<std::pair<std::string_view, int>>{
        {"math.abs", 1},
        {"math.acos", 1},
        {"math.asin", 1},
        {"math.atan", 1},
        {"math.atan2", 2},
        {"math.ceil", 1},
        {"math.clamp", 3},
        {"math.copy_sign", 2},
        {"math.cos", 1},
        {"math.die_roll", 3},
        {"math.die_roll_integer", 3},
        {"math.exp", 1},
        {"math.floor", 1},
        {"math.hermite_blend", 1},
        {"math.lerp", 3},
        {"math.lerprotate", 3},
        {"math.ln", 1},
        {"math.max", 2},
        {"math.min", 2},
        {"math.min_angle", 1},
        {"math.mod", 2},
        {"math.pow", 2},
        {"math.random", 2},
        {"math.random_integer", 2},
        {"math.round", 1},
        {"math.sin", 1},
        {"math.sign", 1},
        {"math.sqrt", 1},
        {"math.trunc", 1},
        {"math.pi", 0},
        {"math.inverse_lerp", 3},
        {"math.ease_in_quad", 3},
        {"math.ease_out_quad", 3},
        {"math.ease_in_out_quad", 3},
        {"math.ease_in_cubic", 3},
        {"math.ease_out_cubic", 3},
        {"math.ease_in_out_cubic", 3},
        {"math.ease_in_quart", 3},
        {"math.ease_out_quart", 3},
        {"math.ease_in_out_quart", 3},
        {"math.ease_in_quint", 3},
        {"math.ease_out_quint", 3},
        {"math.ease_in_out_quint", 3},
        {"math.ease_in_sine", 3},
        {"math.ease_out_sine", 3},
        {"math.ease_in_out_sine", 3},
        {"math.ease_in_expo", 3},
        {"math.ease_out_expo", 3},
        {"math.ease_in_out_expo", 3},
        {"math.ease_in_circ", 3},
        {"math.ease_out_circ", 3},
        {"math.ease_in_out_circ", 3},
        {"math.ease_in_bounce", 3},
        {"math.ease_out_bounce", 3},
        {"math.ease_in_out_bounce", 3},
        {"math.ease_in_back", 3},
        {"math.ease_out_back", 3},
        {"math.ease_in_out_back", 3},
        {"math.ease_in_elastic", 3},
        {"math.ease_out_elastic", 3},
        {"math.ease_in_out_elastic", 3},
    }) {
        std::string text(name);
        text += std::array{"", "(v.x)", "(v.x,v.y)", "(v.x,v.y,v.x)"}[argcExpected];
        auto expr = Expr::Parse(text);
        if (!expr->Ok()) Fail(text);
        if (!name.starts_with("math.random") && !name.starts_with("math.die_roll"))
            functions.push_back(expr);
    }
    for (auto lang : {Language::GLSL, Language::HLSL}) {
        const bool glsl = lang == Language::GLSL;
        auto p = CompileDraw(functions, lang, true);
        if (!*p || p->inputs.size() != 2 || p->outputs != functions.size()) {
            Fail("math draw " + p->error);
            continue;
        }
        if (!files) continue;
        std::string src = glsl ? "#version 450\n" : "";
        src += p->source;
        src += glsl ? "layout(location=0) in vec2 channels; layout(location=0) out vec4 color; void main() {\n"
                    : "float4 main(float2 channels:TEXCOORD0, out float4 color:TEXCOORD0):SV_Position {\n";
        std::string args, checks;
        for (size_t i = 0; i < functions.size(); ++i) {
            auto temp = "value" + std::to_string(i);
            src += "float " + temp + ";\n";
            args += ", " + temp;
            auto cpu = functions[i]->Number(scope);
            checks += "if (!(abs(" + temp + " - (" + std::to_string(cpu) + ")) < 0.0002)) bad = 1.0;\n";
        }
        src += "molangEval(channels.x,channels.y" + args + ");\nfloat bad = 0.0;\n" + checks;
        src += glsl ? "color=vec4(1.5,1.0,1.5,0.5+bad);gl_Position=vec4(0,0,0,1);gl_PointSize=1.0;}\n"
                    : "color=float4(1.5,1.0,1.5,0.5+bad);return float4(0,0,0,1);}\n";
        const std::string path = glsl ? "math.vert" : "math.vert.hlsl";
        std::ofstream(path) << src;
        if (validate) {
            const auto cmd = std::string("glslangValidator -V -S vert -e main ") +
                             (glsl ? "" : "-D ") + path + " -o " + path + ".spv";
            if (std::system(cmd.c_str())) Fail("failed shader validation " + path);
        }
    }
    return test::Finish("shaders");
}
