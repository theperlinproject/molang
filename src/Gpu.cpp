#include "molang/gpu.hpp"
#include "Bytecode.hpp"
#include "DrawMath.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <list>
#include <mutex>
#include <unordered_map>

namespace molang::gpu {
    namespace {
        using detail::Op;
        using detail::Insn;
        using detail::KernelProgram;

        // Use bit literals for signed zero, subnormals and locale independence.
        struct Builder {
            bool glsl, native;
            bool useEase = false, useAngle = false;
            DrawProgram program;
            std::unordered_map<std::string, std::string> common;
            std::string body;
            std::vector<std::string> results;

            Builder(Language lang, bool allow) : glsl(lang == Language::GLSL), native(allow) {}

            std::string bits(const std::string& x) const {
                return (glsl ? "floatBitsToUint(" : "asuint(") + x + ")";
            }
            std::string number(const std::string& x) const {
                return (glsl ? "uintBitsToFloat(" : "asfloat(") + x + ")";
            }
            std::string literal(double value) const {
                return number(std::to_string(std::bit_cast<uint32_t>(static_cast<float>(value))) + "u");
            }

            std::string input(const BatchInput& in) {
                auto& inputs = program.inputs;
                size_t index = 0;
                for (; index < inputs.size(); ++index) {
                    const auto& prior = inputs[index];
                    if (prior.kind != in.kind || prior.id != in.id || prior.args.size() != in.args.size())
                        continue;
                    if (std::equal(prior.args.begin(), prior.args.end(), in.args.begin(), [](double x, double y) {
                        return std::bit_cast<uint64_t>(x) == std::bit_cast<uint64_t>(y);
                    })) break;
                }
                if (index == inputs.size())
                    inputs.push_back(in);
                return "p" + std::to_string(index);
            }

            std::string instruction(const Insn& i, const KernelProgram& k, const std::vector<std::string>& names) {
                const auto& a = names[i.a];
                const auto n = detail::OperandCount(i.op);
                const auto& b = n >= 2 ? names[i.b] : a;
                const auto& c = n >= 3 ? names[i.c] : a;
                const auto imm = [&] { return literal(k.immediates[i.b]); };
                const auto boolean = [](std::string x) { return "(" + x + " ? 1.0 : 0.0)"; };
                const auto divide = [&](const std::string& y) {
                    return "(abs(" + y + ") < 1.1920928955078125e-7 ? 0.0 : " + a + " / " + y + ")";
                };
                switch (i.op) {
                case Op::Neg: return "-" + a;
                case Op::Not: return boolean(a + " == 0.0");
                case Op::Bool: return boolean(a + " != 0.0");
                case Op::Add: return a + " + " + b;
                case Op::Sub: return a + " - " + b;
                case Op::Mul: return a + " * " + b;
                case Op::AddK: return a + " + " + imm();
                case Op::MulK: return a + " * " + imm();
                case Op::KSub: return imm() + " - " + a;
                case Op::Lt: return boolean(a + " < " + b);
                case Op::Gt: return boolean(a + " > " + b);
                case Op::Le: return boolean(a + " <= " + b);
                case Op::Ge: return boolean(a + " >= " + b);
                case Op::Eq: return boolean(a + " == " + b);
                case Op::Ne: return boolean(a + " != " + b);
                case Op::And: return boolean(a + " != 0.0 && " + b + " != 0.0");
                case Op::Or: return boolean(a + " != 0.0 || " + b + " != 0.0");
                case Op::Select: return a + " != 0.0 ? " + b + " : " + c;
                case Op::Abs: return "abs(" + a + ")";
                case Op::Sign: return "sign(" + a + ")";
                case Op::Floor: return "floor(" + a + ")";
                case Op::Ceil: return "ceil(" + a + ")";
                case Op::Trunc: return "trunc(" + a + ")";
                case Op::CopySign: return number("(" + bits(a) + " & 2147483647u) | (" + bits(b) + " & 2147483648u)");
                case Op::Min: return b + " < " + a + " ? " + b + " : " + a;
                case Op::Max: return a + " < " + b + " ? " + b + " : " + a;
                case Op::Clamp: {
                    const auto t = "(" + a + " < " + b + " ? " + b + " : " + a + ")";
                    return c + " < " + t + " ? " + c + " : " + t;
                }
                case Op::Lerp: return a + " + (" + b + " - " + a + ") * " + c;
                case Op::Hermite: return "3.0 * " + a + " * " + a + " - (" + a + " + " + a + ") * " + a + " * " + a;
                case Op::Round: {
                    const auto t = "trunc(" + a + ")";
                    return "abs(" + a + " - " + t + ") >= 0.5 ? " + t + " + sign(" + a + ") : " + t;
                }
                default: break;
                }
                if (!native) return {};
                switch (i.op) {
                case Op::Div: return divide(b);
                case Op::DivK: return divide(imm());
                case Op::InverseLerp: return a + " == " + b + " ? 0.0 : (" + c + " - " + a + ") / (" + b + " - " + a + ")";
                case Op::Sqrt: return "sqrt(max(0.0, " + a + "))";
                case Op::Ease:
                    useEase = true;
                    return "molangEase(" + std::to_string(i.aux / 3) + ", " + std::to_string(i.aux % 3) +
                           ", " + a + ", " + b + ", " + c + ")";
                case Op::MinAngle:
                    useAngle = true;
                    return "molangAngle(" + a + ")";
                case Op::LerpRotate:
                    useAngle = true;
                    return a + " + molangAngle(" + b + " - " + a + ") * " + c;
                case Op::Mod:
                    return b + " == 0.0 ? 0.0 : " + (glsl ? "sign(" + a + ") * mod(abs(" + a + "), abs(" + b + "))"
                                                          : "fmod(" + a + ", " + b + ")");
                case Op::Asin: case Op::Acos: {
                    // Native asin/acos can lose several thousandths of a degree.
                    // Use the two-argument atan with explicit endpoint handling.
                    const auto x = "clamp(" + a + ", -1.0, 1.0)";
                    const auto y = "sqrt(max(0.0, (1.0 - " + x + ") * (1.0 + " + x + ")))";
                    const auto angle = "abs(" + a + ") >= 1.0 ? sign(" + a + ") * 90.0 : " +
                                       (glsl ? "atan(" : "atan2(") + x + ", " + y + ") * 57.2957763671875";
                    return "abs(" + a + ") > 1.0005 ? 0.0 : " + (i.op == Op::Asin ? "(" : "90.0 - (") +
                           angle + ")";
                }
                case Op::Sin: return "sin(" + a + " * 0.01745329238474369)";
                case Op::Cos: return "cos(" + a + " * 0.01745329238474369)";
                case Op::Atan: return "atan(" + a + ") * 57.2957763671875";
                case Op::Atan2:
                    return b + " == 0.0 ? sign(" + a + ") * 90.0 : " + (glsl ? "atan(" : "atan2(") +
                           a + ", " + b + ") * 57.2957763671875";
                case Op::Exp: return "exp(" + a + ")";
                case Op::Ln: return a + " > 0.0 ? log(" + a + ") : 0.0";
                case Op::Pow:
                    if (b == literal(2)) return a + " * " + a;
                    return "(" + b + " == 0.0 ? 1.0 : (" + a + " == 0.0 || (" + a + " < 0.0 && trunc(" +
                           b + ") != " + b + ")) ? 0.0 : pow(abs(" + a + "), " + b + ") * ((" + a +
                           " < 0.0 && trunc(" + b + " * 0.5) != " + b + " * 0.5) ? -1.0 : 1.0))";
                default: return {};
                }
            }

            bool append(const Expr& expr) {
                if (!expr.Ok() || !expr.Impl().options.bedrockNumbers) return false;
                if (expr.IsConstant()) {
                    results.push_back(literal(expr.ConstantValue()));
                    return true;
                }
                const auto* plan = expr.Impl().Batch();
                if (!plan || !plan->kernel || !plan->signature.outputs.empty() || expr.GetTraits().loops)
                    return false;
                const auto& k = *plan->kernel;
                std::vector<std::string> names(k.Slots());
                size_t slot = 0;
                for (const auto& in : plan->signature.inputs) names[slot++] = input(in);
                for (double value : k.constants) names[slot++] = literal(value);
                for (const auto& i : k.code) {
                    auto rhs = instruction(i, k, names);
                    if (rhs.empty()) {
                        program.error = std::string("unsupported draw operation ") + detail::OpName(i.op);
                        return false;
                    }
                    auto [it, fresh] = common.try_emplace(std::move(rhs));
                    if (fresh) {
                        auto& dst = it->second;
                        dst = "m" + std::to_string(common.size() - 1);
                        body += "    precise float " + dst + " = " + it->first + ";\n";
                        if (i.op == Op::Add || i.op == Op::Sub || i.op == Op::Mul || i.op == Op::Div ||
                            i.op == Op::AddK || i.op == Op::MulK || i.op == Op::DivK || i.op == Op::KSub ||
                            i.op >= Op::Lerp)
                            body += "    " + dst + " = molangFinite(" + dst + ");\n";
                    }
                    names[i.d] = it->second;
                }
                results.push_back(names[k.result]);
                return true;
            }

            DrawProgram build(std::span<const ExprPtr> channels) {
                results.reserve(channels.size());
                body.reserve(std::min<size_t>(channels.size(), 128) * 96);
                std::unordered_map<const Expr*, size_t> roots;
                for (const auto& channel : channels) {
                    if (channels.size() > 1) {
                        auto [it, fresh] = roots.try_emplace(channel.get(), results.size());
                        if (!fresh) {
                            results.push_back(results[it->second]);
                            continue;
                        }
                    }
                    if (!channel || !append(*channel)) {
                        const auto error = program.error.empty() ? "requires CPU evaluation" : program.error;
                        DrawProgram failure;
                        failure.error = "channel " + std::to_string(results.size()) + " " + error;
                        return failure;
                    }
                }
                auto& s = program.source;
                s.reserve(body.size() + results.size() * 48 + program.inputs.size() * 64 +
                          (useEase ? sizeof(detail_draw::easing) : 0) + 384);
                if (useEase) s += detail_draw::easing;
                if (useAngle) {
                    s += "float molangAngle(float x) { precise float r = ";
                    s += glsl ? "mod(x + 180.0, 360.0);" : "fmod(x + 180.0, 360.0);";
                    s += " return (r < 0.0 ? r + 360.0 : r) - 180.0; }\n";
                }
                s += "float molangFinite(float x) { return (" + bits("x") +
                    " & 2139095040u) == 2139095040u ? 0.0 : x; }\nvoid molangEval(";
                for (size_t j = 0; j < program.inputs.size(); ++j)
                    s += "float i" + std::to_string(j) + ", ";
                for (size_t j = 0; j < results.size(); ++j)
                    s += std::string(j ? ", " : "") + "out float o" + std::to_string(j);
                s += ") {\n";
                for (size_t j = 0; j < program.inputs.size(); ++j) {
                    const auto num = std::to_string(j);
                    s += "    float p" + num + " = molangFinite(i" + num + ");\n";
                }
                s += body;
                for (size_t j = 0; j < results.size(); ++j)
                    s += "    o" + std::to_string(j) + " = " + results[j] + ";\n";
                s += "}\n";
                program.outputs = results.size();
                program.operations = common.size();
                return std::move(program);
            }
        };
    }

    std::shared_ptr<const DrawProgram> CompileDraw(std::span<const ExprPtr> channels, Language lang, bool native) {
        if (channels.empty() || (lang != Language::GLSL && lang != Language::HLSL)) {
            auto error = std::make_shared<DrawProgram>();
            error->error = "expected channels and a graphics shading language";
            return error;
        }
        struct Entry {
            Language language;
            bool native;
            std::vector<ExprPtr> channels;
            std::shared_ptr<const DrawProgram> program;
        };
        thread_local std::list<Entry> cache;
        for (auto it = cache.begin(); it != cache.end(); ++it) {
            if (lang == it->language && native == it->native && std::ranges::equal(channels, it->channels)) {
                cache.splice(cache.begin(), cache, it);
                return cache.front().program;
            }
        }
        auto program = std::make_shared<const DrawProgram>(Builder(lang, native).build(channels));
        if (program->source.size() <= 262144 && channels.size() <= 128) {
            cache.push_front({lang, native, {channels.begin(), channels.end()}, program});
            if (cache.size() > 16) cache.pop_back();
        }
        return program;
    }

    std::optional<LinearChannel> CompileUnitLinear(const Expr& expr) {
        if (!expr.Ok() || !expr.Impl().options.bedrockNumbers || expr.GetTraits().random ||
            expr.GetTraits().writesVariables || expr.GetTraits().loops)
            return {};
        const auto* plan = expr.Impl().Batch();
        if (!plan || !plan->kernel || !plan->signature.outputs.empty() || plan->signature.inputs.size() != 1)
            return {};
        const auto& input = plan->signature.inputs.front();
        if (input.kind != BatchInput::Kind::Variable)
            return {};
        const auto& k = *plan->kernel;
        LinearChannel channel{input.id};
        uint16_t slot = 0;
        bool multiplied = false, added = false;
        for (const auto& i : k.code) {
            if (i.a != slot || added)
                return {};
            if (i.op == Op::MulK && !multiplied) {
                channel.multiplier = static_cast<float>(k.immediates[i.b]);
                multiplied = true;
            } else if (i.op == Op::AddK) {
                channel.bias = static_cast<float>(k.immediates[i.b]);
                added = true;
            } else {
                return {};
            }
            slot = i.d;
        }
        if (slot != k.result || !std::isfinite(std::abs(channel.multiplier) + std::abs(channel.bias)))
            return {};
        return channel;
    }

    Device::~Device() = default;
    Device::Pending::~Pending() = default;

    namespace {
        class Completed final : public Device::Pending {
        public:
            explicit Completed(bool ok) : ok(ok) {}
            bool Wait() override {
                return ok;
            }

        private:
            bool ok;
        };

        std::mutex defaultMutex;
        std::shared_ptr<Device> defaultDevice;
    }

    std::unique_ptr<Device::Pending> Device::Submit(const Expr& expr, const BatchColumns& columns,
                                                    std::span<double> result) {
        return std::make_unique<Completed>(Dispatch(expr, columns, result));
    }

    void SetDefaultDevice(std::shared_ptr<Device> device) {
        std::lock_guard lock(defaultMutex);
        defaultDevice = std::move(device);
    }

    std::shared_ptr<Device> DefaultDevice() {
        std::lock_guard lock(defaultMutex);
        return defaultDevice;
    }

    bool OpenCLCompiled() { return false; }
    std::shared_ptr<Device> CreateOpenCLDevice(bool) { return {}; }
    std::string EmitKernel(const Expr&, Language) { return {}; }
}
