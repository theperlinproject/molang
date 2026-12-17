// Kernel emission: eligibility rules per language, and (with --validate-glsl)
// compilation of every emitted GLSL kernel to SPIR-V with glslangValidator.
#include "Support.hpp"

#include <cstring>
#include <fstream>

using namespace test;
using molang::gpu::Language;

int main(int argc, char** argv) {
    const bool validate = argc > 1 && !std::strcmp(argv[1], "--validate-glsl");
    const char* exact[] = {"v.a * 2 + v.b",
                           "v.a > v.b ? v.a - 1 : math.clamp(v.b, 0, 1)",
                           "math.floor(v.a) + math.ceil(v.b) + math.round(v.c) + math.trunc(v.a)",
                           "math.lerp(v.a, v.b, 0.25) + math.hermite_blend(v.c) + math.abs(v.a)",
                           "v.a && v.b || !v.c",
                           "math.min(v.a, v.b) * math.max(v.c, -1) + math.sign(v.a) + math.copy_sign(2, v.b)",
                           "q.x * 3 + this"};
    for (const char* text : exact) {
        auto e = molang::Expr::Parse(text);
        if (EmitKernel(*e, Language::OpenCL).empty() || EmitKernel(*e, Language::GLSL).empty())
            Fail(std::string("expected GPU kernel for ") + text);
    }
    // Division and square root are only exact in OpenCL; library math never runs on the GPU.
    auto div = molang::Expr::Parse("v.a / v.b + math.sqrt(v.c)");
    if (EmitKernel(*div, Language::OpenCL).empty() || !EmitKernel(*div, Language::GLSL).empty() ||
        !EmitKernel(*div, Language::HLSL).empty())
        Fail("division eligibility");
    for (const char* text : {"math.sin(v.a)", "math.random(0, 1)", "math.pow(v.a, 2)", "t.s = 0; loop(2, {t.s = t.s + 1;}); return t.s;"})
        if (!EmitKernel(*molang::Expr::Parse(text), Language::OpenCL).empty())
            Fail(std::string("must stay on the CPU: ") + text);
    if (EmitKernel(*molang::Expr::Parse("math.floor(v.a)"), Language::HLSL).size())
        Fail("HLSL has no double rounding");
    if (EmitKernel(*molang::Expr::Parse("math.min(v.a, v.b) * 2"), Language::HLSL).empty())
        Fail("HLSL kernel expected");
    if (validate) {
        int index = 0;
        for (const char* text : exact) {
            const std::string glsl = EmitKernel(*molang::Expr::Parse(text), Language::GLSL);
            const std::string path = "molang-kernel-" + std::to_string(index++) + ".comp";
            std::ofstream(path) << glsl;
            const std::string cmd = "glslangValidator -V --target-env vulkan1.1 -o " + path + ".spv " + path;
            if (std::system(cmd.c_str()) != 0)
                Fail("glslangValidator rejected kernel for " + std::string(text) + ":\n" + glsl);
        }
    }
    return Finish("shaders");
}
