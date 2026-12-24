#include "Bytecode.hpp"
#include "MathOps.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace molang::detail {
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
            std::vector<double> tail;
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
            double* base = scratch.Aligned(buffers * tile + k.inputs * tile);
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
                if (n % kPad == 0) {
                    for (size_t i = 0; i < k.inputs; ++i)
                        slots[i] = const_cast<double*>(columns.inputs[i]) + at;
                } else {
                    // Partial tile: copy inputs into padded buffers rather than
                    // reading past the caller's columns.
                    width = (n + kPad - 1) & ~(kPad - 1);
                    for (size_t i = 0; i < k.inputs; ++i) {
                        double* p = tailInputs + i * tile;
                        std::memcpy(p, columns.inputs[i] + at, n * sizeof(double));
                        std::fill(p + n, p + width, 0.0);
                        slots[i] = p;
                    }
                }
                fn(k.code.data(), k.code.size(), k.immediates.data(), slots.data(), width);
                std::memmove(result.data() + at, slots[k.result], n * sizeof(double));
                for (size_t o = 0; o < k.outputs.size(); ++o)
                    std::memmove(columns.outputs[o] + at, slots[k.outputs[o]], n * sizeof(double));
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
                                    CompileOptions{});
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
            if (!plan || !plan->kernel || result.size() < columns.count)
                return false;
            return detail::RunKernelNamed(kernel, *plan->kernel, columns, result);
        }
    }
}
