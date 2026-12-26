#include <bit>
#include <tuple>
#include "Bytecode.hpp"
#include "BedrockMath.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace molang::detail {
    using FloatFn = size_t(Op,float*,const float*,const float*,const float*,float,size_t);
    extern FloatFn FloatSse2, FloatAvx, FloatAvx512, FloatNeon;

    static FloatFn* FloatBackend() {
        const char* name = std::getenv("MOLANG_SIMD");
        const std::string_view requested = name ? name : "";
        if (requested == "scalar")
            return nullptr;
#if defined(__x86_64__) || defined(_M_X64)
        if (HostCpu().avx512f && (requested.empty() || requested == "avx512"))
            return FloatAvx512;
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (HostCpu().avx && requested != "sse2" && requested != "sse4.1")
            return FloatAvx;
        if (HostCpu().sse2) return FloatSse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
        return FloatNeon;
#endif
        return nullptr;
    }

    void RunTileScalar(const Insn*, size_t, const double*, double* const*, size_t);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define MOLANG_HAS_X86_KERNELS 1
    void RunTileSse2(const Insn*, size_t, const double*, double* const*, size_t);
    void RunTileSse41(const Insn*, size_t, const double*, double* const*, size_t);
    void RunTileAvx(const Insn*, size_t, const double*, double* const*, size_t);
#endif
#if defined(__x86_64__) || defined(_M_X64)
#define MOLANG_HAS_AVX512_KERNEL 1
    void RunTileAvx512(const Insn*, size_t, const double*, double* const*, size_t);
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#define MOLANG_HAS_NEON_KERNEL 1
    void RunTileNeon(const Insn*, size_t, const double*, double* const*, size_t);
#endif
#if defined(__wasm_simd128__)
#define MOLANG_HAS_WASM_KERNEL 1
    void RunTileWasm(const Insn*, size_t, const double*, double* const*, size_t);
#endif

    void KernelTrig(Op op, const double* input, double* output, size_t n) {
        if (op == Op::Sin) {
            for (size_t j = 0; j < n; ++j)
                output[j] = math::Sin(input[j]);
        } else {
            for (size_t j = 0; j < n; ++j)
                output[j] = math::Cos(input[j]);
        }
    }

    double KernelScalar(Op op, uint8_t aux, double a, double b, double c) {
        using namespace math;
        switch (op) {
        case Op::Floor:
            return std::floor(a);
        case Op::Ceil:
            return std::ceil(a);
        case Op::Trunc:
            return std::trunc(a);
        case Op::Round:
            return Round(a);
        case Op::Sin:
            return Sin(a);
        case Op::Cos:
            return Cos(a);
        case Op::Asin:
            return Asin(a);
        case Op::Acos:
            return Acos(a);
        case Op::Atan:
            return Atan(a);
        case Op::Atan2:
            return Atan2(a, b);
        case Op::Exp:
            return std::exp(a);
        case Op::Ln:
            return std::log(a);
        case Op::Pow:
            return std::pow(a, b);
        case Op::Mod:
            return Mod(a, b);
        case Op::LerpRotate:
            return LerpRotate(a, b, c);
        case Op::MinAngle:
            return MinAngle(a);
        case Op::Sinh:
            return std::sinh(a);
        case Op::Cosh:
            return std::cosh(a);
        case Op::Tanh:
            return std::tanh(a);
        case Op::Ease:
            return Ease(aux, a, b, c);
        default:
            return 0;
        }
    }

    namespace {
        using TileFn = void (*)(const Insn*, size_t, const double*, double* const*, size_t);

        struct Candidate {
            const char* name;
            TileFn fn;
        };

        std::vector<Candidate> Available() {
            std::vector<Candidate> list{{"scalar", RunTileScalar}};
            const CpuFeatures& cpu = HostCpu();
            (void)cpu;
#ifdef MOLANG_HAS_X86_KERNELS
            if (cpu.sse2)
                list.push_back({"sse2", RunTileSse2});
            if (cpu.sse41)
                list.push_back({"sse4.1", RunTileSse41});
            if (cpu.avx)
                list.push_back({"avx", RunTileAvx});
#endif
#ifdef MOLANG_HAS_AVX512_KERNEL
            if (cpu.avx512f)
                list.push_back({"avx512", RunTileAvx512});
#endif
#ifdef MOLANG_HAS_NEON_KERNEL
            list.push_back({"neon", RunTileNeon});
#endif
#ifdef MOLANG_HAS_WASM_KERNEL
            list.push_back({"wasm-simd128", RunTileWasm});
#endif
            return list;
        }

        struct Scratch {
            std::vector<double> storage;
            std::vector<double*> slots;
            double* Aligned(size_t doubles) {
                if (storage.size() < doubles + 8)
                    storage.resize(doubles + 8);
                auto p = reinterpret_cast<uintptr_t>(storage.data());
                p = (p + 63) & ~uintptr_t{63};
                return reinterpret_cast<double*>(p);
            }
        };

        thread_local Scratch scratch;

        constexpr size_t kPad = 8; // widest vector, in lanes

        size_t TileSize(const KernelProgram& k) {
            const size_t buffers = std::max<size_t>(1, k.constants.size() + k.scratch);
            size_t tile = 32768 / (8 * buffers);
            tile = std::clamp<size_t>(tile, 64, 512);
            return tile & ~(kPad - 1);
        }

        void Execute(TileFn fn, const KernelProgram& k, const BatchColumns& columns, std::span<double> result,
                     size_t begin, size_t end) {
            const size_t tile = std::min(TileSize(k), (end - begin + kPad - 1) & ~(kPad - 1));
            const size_t constants = k.constants.size();
            const size_t buffers = constants + k.scratch;
            const bool copyInputs = k.narrow || (end - begin) % kPad != 0;
            double* base = scratch.Aligned((buffers + (copyInputs ? k.inputs : 0)) * tile);
            auto& slots = scratch.slots;
            slots.resize(k.Slots());
            for (size_t c = 0; c < constants; ++c) {
                double* p = base + c * tile;
                std::fill(p, p + tile, k.constants[c]);
                slots[k.inputs + c] = p;
            }
            for (size_t s = 0; s < k.scratch; ++s)
                slots[k.inputs + constants + s] = base + (constants + s) * tile;
            double* tailInputs = base + buffers * tile;
            for (size_t at = begin; at < end; at += tile) {
                const size_t n = std::min(tile, end - at);
                size_t width = n;
                if (!k.narrow && n % kPad == 0) {
                    for (size_t i = 0; i < k.inputs; ++i)
                        slots[i] = const_cast<double*>(columns.inputs[i]) + at;
                } else {
                    // Partial tile: copy inputs into padded buffers rather than
                    // reading past the caller's columns.
                    width = (n + kPad - 1) & ~(kPad - 1);
                    for (size_t i = 0; i < k.inputs; ++i) {
                        double* p = tailInputs + i * tile;
                        if (k.narrow) {
                            for (size_t j = 0; j < n; ++j)
                                p[j] = math::Binary32(columns.inputs[i][at + j]);
                        } else {
                            std::memcpy(p, columns.inputs[i] + at, n * sizeof(double));
                        }
                        std::fill(p + n, p + width, 0.0);
                        slots[i] = p;
                    }
                }
                if (k.narrow) {
                    // Each instruction must round before any consumer reads its slot.
                    for (const auto& insn : k.code) {
                        auto* dst = slots[insn.d];
                        const auto* x = slots[insn.a];
                        if (insn.op == Op::Div || insn.op == Op::DivK) {
                            const auto* y = insn.op == Op::Div ? slots[insn.b] : nullptr;
                            for (size_t j = 0; j < width; ++j)
                                dst[j] = bedrock::Finite(bedrock::Divide(x[j], y ? y[j] : k.immediates[insn.b]));
                        } else if (insn.op >= Op::Lerp) {
                            const int arity = bedrock::Arity(insn.op);
                            const auto* y = arity > 1 ? slots[insn.b] : x;
                            const auto* z = arity > 2 ? slots[insn.c] : x;
                            for (size_t j = 0; j < width; ++j)
                                dst[j] = bedrock::Finite(bedrock::Eval(insn.op, insn.aux, x[j], y[j], z[j]));
                        } else {
                            fn(&insn, 1, k.immediates.data(), slots.data(), width);
                            for (size_t j = 0; j < width; ++j)
                                dst[j] = math::Binary32(dst[j]);
                        }
                    }
                } else {
                    fn(k.code.data(), k.code.size(), k.immediates.data(), slots.data(), width);
                }
                std::memmove(result.data() + at, slots[k.result], n * sizeof(double));
                for (size_t o = 0; o < k.outputs.size(); ++o)
                    std::memmove(columns.outputs[o] + at, slots[k.outputs[o]], n * sizeof(double));
            }
        }

        // Keep narrow intermediates in float slots and narrow each input just
        // once per tile. No padding or speculative reads across lane boundaries.
        template<class Columns, class Results>
        void ExecuteFloat(const KernelProgram& k, const Columns& columns, Results result, size_t begin = 0) {
            constexpr size_t tile = 128;
            static auto* const backend = FloatBackend();
            thread_local std::vector<float> values;
            const size_t required = static_cast<size_t>(k.Slots()) * tile;
            if (values.size() < required)
                values.resize(required);
            const auto slot = [&](size_t index) { return values.data() + index * tile; };
            for (size_t i = 0; i < k.constants.size(); ++i)
                std::fill_n(slot(k.inputs + i), std::min(tile, columns.count - begin), static_cast<float>(k.constants[i]));
            for (size_t base = begin; base < columns.count; base += tile) {
                const auto count = std::min(tile, columns.count - base);
                for (size_t i = 0; i < k.inputs; ++i) {
                    auto* dst = slot(i);
                    const auto* src = columns.inputs[i] + base;
                    for (size_t j = 0; j < count; ++j)
                        dst[j] = bedrock::Finite(static_cast<float>(src[j]));
                }
                for (const auto& insn : k.code) {
                    const float* a = slot(insn.a);
                    const bool immediate = insn.op >= Op::AddK && insn.op <= Op::DivK;
                    const auto* b = immediate ? a : slot(insn.b);
                    const auto* c = slot(insn.c);
                    const float literal = immediate ? static_cast<float>(k.immediates[insn.b]) : 0;
                    auto* dst = slot(insn.d);
                    const size_t start = backend && count >= 32 ? backend(insn.op, dst, a, b, c, literal, count) : 0;
                    if (start == count)
                        continue;
                    auto apply = [&](auto operation) {
                        for (size_t j = start; j < count; ++j)
                            dst[j] = bedrock::Finite(operation(j));
                    };
#define MOLANG_COLUMN(code, expr) case Op::code: apply([&](size_t j) -> float { return (expr); }); break
                    switch (insn.op) {
                    MOLANG_COLUMN(Neg, -a[j]);
                    MOLANG_COLUMN(Not, a[j] == 0);
                    MOLANG_COLUMN(Bool, a[j] != 0);
                    MOLANG_COLUMN(Add, a[j] + b[j]);
                    MOLANG_COLUMN(Sub, a[j] - b[j]);
                    MOLANG_COLUMN(Mul, a[j] * b[j]);
                    MOLANG_COLUMN(Div, bedrock::Divide(a[j], b[j]));
                    MOLANG_COLUMN(AddK, a[j] + literal);
                    MOLANG_COLUMN(MulK, a[j] * literal);
                    MOLANG_COLUMN(KSub, literal - a[j]);
                    MOLANG_COLUMN(DivK, bedrock::Divide(a[j], literal));
                    MOLANG_COLUMN(Lt, a[j] < b[j]);
                    MOLANG_COLUMN(Gt, a[j] > b[j]);
                    MOLANG_COLUMN(Le, a[j] <= b[j]);
                    MOLANG_COLUMN(Ge, a[j] >= b[j]);
                    MOLANG_COLUMN(Eq, a[j] == b[j]);
                    MOLANG_COLUMN(Ne, a[j] != b[j]);
                    MOLANG_COLUMN(And, a[j] != 0 && b[j] != 0);
                    MOLANG_COLUMN(Or, a[j] != 0 || b[j] != 0);
                    MOLANG_COLUMN(Select, a[j] != 0 ? b[j] : c[j]);
                    MOLANG_COLUMN(Abs, std::abs(a[j]));
                    MOLANG_COLUMN(Min, std::min(a[j], b[j]));
                    MOLANG_COLUMN(Max, std::max(a[j], b[j]));
                    MOLANG_COLUMN(Clamp, std::min(std::max(a[j], b[j]), c[j]));
                    MOLANG_COLUMN(Lerp, bedrock::Lerp(a[j], b[j], c[j]));
                    MOLANG_COLUMN(Hermite, 3.f * a[j] * a[j] - (a[j] + a[j]) * a[j] * a[j]);
                    default:
                        apply([&](size_t j) { return bedrock::Eval(insn.op, insn.aux, a[j], b[j], c[j]); });
                        break;
                    }
#undef MOLANG_COLUMN
                }
                if constexpr (std::is_same_v<Results, std::span<double>>) {
                    std::copy_n(slot(k.result), count, result.data() + base);
                } else {
                    for (size_t i = 0; i < k.outputs.size(); ++i)
                        std::copy_n(slot(k.outputs[i]), count, result[i] + base);
                }
            }
        }

        // Times each available kernel on a representative workload and
        // keeps the fastest; wider vectors are not assumed to be faster.
        Candidate Calibrate() {
            const auto list = Available();
            if (const char* forced = std::getenv("MOLANG_SIMD")) {
                for (const auto& c : list)
                    if (std::string_view(forced) == c.name)
                        return c;
            }
            if (list.size() == 1)
                return list[0];
            auto compiled = Compile("(v.a * 2.5 + v.b * v.c - math.abs(v.a - v.c)) > 0.5 ? "
                                    "math.clamp(v.a, -1, 1) * q.x : math.floor(v.b) + v.c / (v.a + 3)",
                                    CompileOptions{.bedrockNumbers = false});
            const KernelProgram& k = *compiled->Batch()->kernel;
            constexpr size_t lanes = 2048;
            std::vector<std::vector<double>> data(k.inputs, std::vector<double>(lanes));
            std::vector<const double*> inputs;
            for (size_t i = 0; i < data.size(); ++i) {
                for (size_t j = 0; j < lanes; ++j)
                    data[i][j] = static_cast<double>((j * 7 + i * 13) % 97) / 9.0 - 5.0;
                inputs.push_back(data[i].data());
            }
            std::vector<double> out(lanes);
            BatchColumns cols;
            cols.count = lanes;
            cols.inputs = inputs;
            Candidate best = list[0];
            double bestTime = 1e300;
            for (const auto& c : list) {
                double fastest = 1e300;
                for (int rep = 0; rep < 5; ++rep) {
                    const auto start = std::chrono::steady_clock::now();
                    Execute(c.fn, k, cols, out, 0, lanes);
                    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                    fastest = std::min(fastest, t);
                }
                // Require a clear win before preferring a wider kernel, to
                // avoid frequency licence penalties for marginal gains.
                if (fastest < bestTime * 0.95) {
                    bestTime = fastest;
                    best = c;
                }
            }
            return best;
        }

        const Candidate& Selected() {
            static const Candidate selected = Calibrate();
            return selected;
        }
    }

    bool RunKernel(const KernelProgram& k, const BatchColumns& columns, std::span<double> result) {
        if (k.narrow && k.outputs.empty())
            ExecuteFloat(k, columns, result);
        else
            Execute(Selected().fn, k, columns, result, 0, columns.count);
        return true;
    }

    void RunKernelScalar(const KernelProgram& k, const BatchColumns& columns, std::span<double> result,
                         size_t begin, size_t end) {
        Execute(RunTileScalar, k, columns, result, begin, end);
    }

    // Exposed for tests and benchmarks: run with a named kernel.
    bool RunKernelNamed(std::string_view name, const KernelProgram& k, const BatchColumns& columns,
                        std::span<double> result) {
        for (const auto& c : Available())
            if (name == c.name) {
                Execute(c.fn, k, columns, result, 0, columns.count);
                return true;
            }
        return false;
    }

    std::vector<std::string> AvailableKernels() {
        std::vector<std::string> names;
        for (const auto& c : Available())
            names.emplace_back(c.name);
        return names;
    }
}

namespace molang {
    const char* SelectedSimd() {
        return detail::Selected().name;
    }

    namespace diagnostics {
        std::vector<std::string> SimdKernels() {
            return detail::AvailableKernels();
        }

        bool RunSimdKernel(const Expr& expr, std::string_view kernel, const BatchColumns& columns,
                           std::span<double> result) {
            const auto* plan = expr.Impl().Batch();
            if (!plan || !plan->kernel || result.size() < columns.count ||
                columns.inputs.size() < plan->signature.inputs.size() ||
                columns.outputs.size() < plan->signature.outputs.size())
                return false;
            return detail::RunKernelNamed(kernel, *plan->kernel, columns, result);
        }
    }
}

namespace molang {
    struct FloatProgram::Data {
        std::vector<BatchInput> inputs;
        detail::KernelProgram graph;
        mutable std::once_flag once;
        mutable std::shared_ptr<detail::JitCode> native;
        mutable std::atomic<bool> ready{false};
    };

    std::span<const BatchInput> FloatProgram::Inputs() const { return data->inputs; }
    size_t FloatProgram::Outputs() const { return data->graph.outputs.size(); }
    size_t FloatProgram::Operations() const { return data->graph.code.size(); }

    std::shared_ptr<const FloatProgram> FloatProgram::Compile(std::span<const ExprPtr> channels) {
        using namespace detail;
        if (channels.empty() || channels.size() > 256)
            return {};
        auto d = std::make_shared<Data>();
        auto& k = d->graph;
        k.narrow = true;
        // Number snapshot fields and literals first. Keep +0 and -0 distinct.
        std::map<uint64_t, uint16_t> literals;
        auto literal = [&](double x) {
            auto [it, added] = literals.try_emplace(std::bit_cast<uint64_t>(x), k.constants.size());
            if (added)
                k.constants.push_back(x);
            return it->second;
        };
        auto input = [&](const BatchInput& x) {
            auto& fields = d->inputs;
            for (size_t j = 0; j < fields.size(); ++j) {
                const auto& y = fields[j];
                if (x.id == y.id && x.kind == y.kind && x.args.size() == y.args.size() &&
                    (x.args.empty() || !std::memcmp(x.args.data(), y.args.data(), x.args.size() * sizeof(double))))
                    return static_cast<uint16_t>(j);
            }
            fields.push_back(x);
            return static_cast<uint16_t>(fields.size() - 1);
        };
        size_t limit = 0;
        for (const auto& e : channels) {
            if (!e || !e->Ok() || !e->Impl().options.bedrockNumbers || e->GetTraits().random ||
                e->GetTraits().writesVariables || e->GetTraits().loops)
                return {};
            if (e->IsConstant()) {
                literal(e->ConstantValue());
                continue;
            }
            auto* p = e->Impl().Batch();
            if (!p || !p->kernel || !p->signature.outputs.empty())
                return {};
            const auto& src = *p->kernel;
            limit += src.inputs + src.constants.size() + src.code.size();
            if (limit > 16384)
                return {};
            for (const auto& x : p->signature.inputs)
                input(x);
            for (double x : src.constants)
                literal(x);
        }
        k.inputs = static_cast<uint16_t>(d->inputs.size());
        // Convert physical slots back into value IDs before merging. A source
        // register may be overwritten by the very instruction consuming it.
        using Key = std::tuple<Op, uint8_t, uint16_t, uint16_t, uint16_t, uint64_t>;
        std::map<Key, uint16_t> common;
        for (const auto& e : channels) {
            if (e->IsConstant()) {
                k.outputs.push_back(k.inputs + literal(e->ConstantValue()));
                continue;
            }
            const auto& p = *e->Impl().Batch();
            const auto& src = *p.kernel;
            std::vector<uint16_t> ids(src.Slots());
            size_t index = 0;
            for (const auto& field : p.signature.inputs)
                ids[index++] = input(field);
            for (double x : src.constants)
                ids[index++] = k.inputs + literal(x);
            for (auto insn : src.code) {
                if (!IsPureArith(insn.op) || insn.op == Op::MulAdd)
                    return {};
                auto dest = insn.d;
                int n = OperandCount(insn.op);
                bool imm = insn.op >= Op::AddK && insn.op <= Op::DivK;
                double value = imm ? src.immediates[insn.b] : 0;
                insn.a = ids[insn.a];
                insn.b = n >= 2 ? ids[insn.b] : 0;
                insn.c = n >= 3 ? ids[insn.c] : 0;
                Key key{insn.op, insn.aux, insn.a, insn.b, insn.c, std::bit_cast<uint64_t>(value)};
                auto [it, added] = common.try_emplace(key, k.Slots());
                ids[dest] = it->second;
                if (!added)
                    continue;
                if (imm) {
                    insn.b = static_cast<uint16_t>(k.immediates.size());
                    k.immediates.push_back(value);
                }
                insn.d = it->second;
                ++k.scratch;
                k.code.push_back(insn);
            }
            k.outputs.push_back(ids[src.result]);
        }
        // Reuse slots at their final read. Channel roots live until tile writeback.
        const size_t base = k.inputs + k.constants.size();
        std::vector<size_t> last(k.Slots());
        for (size_t pc = 0; pc < k.code.size(); ++pc) {
            const auto& i = k.code[pc];
            last[i.a] = pc;
            if (OperandCount(i.op) >= 2) last[i.b] = pc;
            if (OperandCount(i.op) >= 3) last[i.c] = pc;
        }
        for (auto root : k.outputs)
            last[root] = k.code.size();
        std::vector<uint16_t> slots(k.Slots()), vacant;
        k.scratch = 0;
        for (size_t pc = 0; pc < k.code.size(); ++pc) {
            auto& i = k.code[pc];
            auto remap = [&](uint16_t id) {
                if (id < base) return id;
                if (last[id] == pc) {
                    vacant.push_back(slots[id]);
                    last[id] = k.code.size();
                }
                return slots[id];
            };
            i.a = remap(i.a);
            if (OperandCount(i.op) >= 2) i.b = remap(i.b);
            if (OperandCount(i.op) >= 3) i.c = remap(i.c);
            if (vacant.empty()) vacant.push_back(static_cast<uint16_t>(base + k.scratch++));
            slots[i.d] = vacant.back();
            i.d = vacant.back();
            vacant.pop_back();
        }
        for (auto& root : k.outputs)
            if (root >= base) root = slots[root];
        return std::shared_ptr<const FloatProgram>(new FloatProgram(std::move(d)));
    }

    bool FloatProgram::PrepareNative() const {
        std::call_once(data->once, [&] {
            data->native = detail::CompileJit(data->graph);
            data->ready.store(bool(data->native), std::memory_order_release);
        });
        return data->ready.load(std::memory_order_acquire);
    }

    bool FloatProgram::Run(size_t count, std::span<const float* const> inputs, std::span<float* const> outputs) const {
        if (inputs.size() != data->inputs.size() || outputs.size() != Outputs())
            return false;
        if (!count)
            return true;
        if (std::ranges::find(inputs, nullptr) != inputs.end() || std::ranges::find(outputs, nullptr) != outputs.end())
            return false;
        struct Columns {
            size_t count;
            std::span<const float* const> inputs;
        };
        size_t begin = 0;
        if (count >= 8 && data->ready.load(std::memory_order_acquire)) {
            begin = count & ~size_t{7};
            detail::RunFloatJit(*data->native, inputs.data(), outputs.data(), begin);
        }
        if (begin < count)
            detail::ExecuteFloat(data->graph, Columns{count, inputs}, outputs, begin);
        return true;
    }
}
