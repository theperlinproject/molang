#pragma once
// Tile kernel shared by every SIMD instruction set. Each instruction-set
// translation unit includes this header inside an anonymous namespace and
// instantiates RunTile with its vector type, so code compiled with wider
// instruction sets never leaks into baseline code through inline functions.
// The kernel touches only raw pointers and out-of-line helpers. It must not
// include headers with inline functions or templates (the library headers, the
// standard library): an instantiation compiled with AVX-512 here can be the copy
// the linker keeps for the whole program, which then crashes on older CPUs.
#include <cstddef>
#include "../OpCodes.hpp"

namespace molang::detail {
    // Scalar fallback for operations without a vector form; defined in Batch.cpp.
    double KernelScalar(Op op, uint8_t aux, double a, double b, double c);
    void KernelTrig(Op op, const double* input, double* output, size_t n);
    int OperandCount(Op op);
}

namespace {
    using molang::detail::Insn;
    using molang::detail::Op;

    template <class V> void RunTileImpl(const Insn* code, size_t count, const double* imm, double* const* slot,
                                        size_t n) {
        using T = typename V::T;
        constexpr size_t W = V::W;
        const T zero = V::zero();
        const T one = V::set1(1.0);
        const T sign = V::set1(-0.0);
        for (size_t pc = 0; pc < count; ++pc) {
            const Insn& in = code[pc];
            double* d = slot[in.d];
            const double* a = slot[in.a];
            const int arity = molang::detail::OperandCount(in.op);
            const double* b = arity >= 2 ? slot[in.b] : a;
            const double* c = arity >= 3 ? slot[in.c] : a;
#define MOLANG_LOOP(expr)                                                                                          \
    for (size_t j = 0; j < n; j += W) {                                                                            \
        const T x = V::load(a + j);                                                                                \
        (void)x;                                                                                                   \
        V::store(d + j, (expr));                                                                                   \
    }                                                                                                              \
    break
#define MOLANG_LOOP2(expr)                                                                                         \
    for (size_t j = 0; j < n; j += W) {                                                                            \
        const T x = V::load(a + j);                                                                                \
        const T y = V::load(b + j);                                                                                \
        V::store(d + j, (expr));                                                                                   \
    }                                                                                                              \
    break
#define MOLANG_LOOP3(expr)                                                                                         \
    for (size_t j = 0; j < n; j += W) {                                                                            \
        const T x = V::load(a + j);                                                                                \
        const T y = V::load(b + j);                                                                                \
        const T z = V::load(c + j);                                                                                \
        V::store(d + j, (expr));                                                                                   \
    }                                                                                                              \
    break
            switch (in.op) {
            case Op::Sin:
            case Op::Cos:
                molang::detail::KernelTrig(in.op, a, d, n);
                break;
            case Op::Neg:
                MOLANG_LOOP(V::bxor(x, sign));
            case Op::Not:
                MOLANG_LOOP(V::one_if(V::eq(x, zero), one));
            case Op::Bool:
                MOLANG_LOOP(V::one_if(V::neq(x, zero), one));
            case Op::Add:
                MOLANG_LOOP2(V::add(x, y));
            case Op::Sub:
                MOLANG_LOOP2(V::sub(x, y));
            case Op::Mul:
                MOLANG_LOOP2(V::mul(x, y));
            case Op::Div:
                MOLANG_LOOP2(V::zero_if(V::eq(y, zero), V::div(x, V::select(V::eq(y, zero), one, y))));
            case Op::AddK: {
                const T k = V::set1(imm[in.b]);
                MOLANG_LOOP(V::add(x, k));
            }
            case Op::MulK: {
                const T k = V::set1(imm[in.b]);
                MOLANG_LOOP(V::mul(x, k));
            }
            case Op::KSub: {
                const T k = V::set1(imm[in.b]);
                MOLANG_LOOP(V::sub(k, x));
            }
            case Op::DivK: {
                const T k = V::set1(imm[in.b]);
                MOLANG_LOOP(V::div(x, k));
            }
            case Op::MulAdd:
                MOLANG_LOOP3(V::add(V::mul(x, y), z));
            case Op::Lt:
                MOLANG_LOOP2(V::one_if(V::lt(x, y), one));
            case Op::Gt:
                MOLANG_LOOP2(V::one_if(V::lt(y, x), one));
            case Op::Le:
                MOLANG_LOOP2(V::one_if(V::le(x, y), one));
            case Op::Ge:
                MOLANG_LOOP2(V::one_if(V::le(y, x), one));
            case Op::Eq:
                MOLANG_LOOP2(V::one_if(V::eq(x, y), one));
            case Op::Ne:
                MOLANG_LOOP2(V::one_if(V::neq(x, y), one));
            case Op::And:
                MOLANG_LOOP2(V::one_if(V::mand(V::neq(x, zero), V::neq(y, zero)), one));
            case Op::Or:
                MOLANG_LOOP2(V::one_if(V::mor(V::neq(x, zero), V::neq(y, zero)), one));
            case Op::Select:
                MOLANG_LOOP3(V::select(V::neq(x, zero), y, z));
            case Op::Abs:
                MOLANG_LOOP(V::bandnot(sign, x));
            case Op::Sqrt:
                // std::sqrt(std::max(0.0, x)): max returns 0 for NaN and negatives.
                MOLANG_LOOP(V::sqrt(V::vmax(x, zero)));
            case Op::Sign:
                MOLANG_LOOP(V::sub(V::one_if(V::lt(zero, x), one), V::one_if(V::lt(x, zero), one)));
            case Op::CopySign:
                MOLANG_LOOP2(V::bor(V::bandnot(sign, x), V::band(sign, y)));
            case Op::Min:
                // std::min(a, b) == (b < a ? b : a)
                MOLANG_LOOP2(V::vmin(y, x));
            case Op::Max:
                // std::max(a, b) == (a < b ? b : a)
                MOLANG_LOOP2(V::vmax(y, x));
            case Op::Clamp:
                MOLANG_LOOP3(V::vmin(z, V::vmax(y, x)));
            case Op::Lerp:
                MOLANG_LOOP3(V::add(x, V::mul(V::sub(y, x), z)));
            case Op::InverseLerp:
                MOLANG_LOOP3(V::zero_if(V::eq(y, x), V::div(V::sub(z, x), V::sub(y, x))));
            case Op::Hermite: {
                const T three = V::set1(3.0), two = V::set1(2.0);
                MOLANG_LOOP(V::sub(V::mul(V::mul(three, x), x), V::mul(V::mul(V::mul(two, x), x), x)));
            }
            case Op::Floor:
                if constexpr (V::kRound) {
                    MOLANG_LOOP(V::floor(x));
                }
                [[fallthrough]];
            case Op::Ceil:
                if constexpr (V::kRound) {
                    if (in.op == Op::Ceil) {
                        MOLANG_LOOP(V::ceil(x));
                    }
                }
                [[fallthrough]];
            case Op::Trunc:
                if constexpr (V::kRound) {
                    if (in.op == Op::Trunc) {
                        MOLANG_LOOP(V::trunc(x));
                    }
                }
                [[fallthrough]];
            case Op::Round:
                if constexpr (V::kRound) {
                    if (in.op == Op::Round) {
                        // std::round: half away from zero, exact for every double.
                        const T half = V::set1(0.49999999999999994);
                        MOLANG_LOOP(V::trunc(V::add(x, V::bor(half, V::band(sign, x)))));
                    }
                }
                [[fallthrough]];
            default:
                for (size_t j = 0; j < n; ++j)
                    d[j] = molang::detail::KernelScalar(in.op, in.aux, a[j], b[j], c[j]);
                break;
            }
#undef MOLANG_LOOP
#undef MOLANG_LOOP2
#undef MOLANG_LOOP3
        }
    }
}
