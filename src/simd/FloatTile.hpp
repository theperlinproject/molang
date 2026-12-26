#pragma once
#include "../OpCodes.hpp"
#include <cstddef>
#include <limits>

namespace molang::detail {
// V lives in the ISA-specific translation unit. Never perform speculative
// loads past the final active lane or contract multiply and add.
template <class V>
static size_t FloatPrefix(Op op, float* dst, const float* a, const float* b, const float* c, float k,
                          size_t n) {
    const size_t end = n - n % V::width;
    const auto eval = [&](auto fn) {
        for (size_t j = 0; j < end; j += V::width) {
            auto x = V::load(a + j);
            auto y = V::load(b + j);
            V::store(dst + j, V::finite(fn(x, y, j)));
        }
        return end;
    };
    const auto imm = V::splat(k);
    switch (op) {
    case Op::Add:
        return eval([](auto x, auto y, size_t) {
            return V::add(x, y);
        });
    case Op::Sub:
        return eval([](auto x, auto y, size_t) {
            return V::sub(x, y);
        });
    case Op::Mul:
        return eval([](auto x, auto y, size_t) {
            return V::mul(x, y);
        });
    case Op::Div:
        return eval([](auto x, auto y, size_t) {
            return V::divide(x, y);
        });
    case Op::MulK:
        return eval([&](auto x, auto, size_t) {
            return V::mul(x, imm);
        });
    case Op::AddK:
        return eval([&](auto x, auto, size_t) {
            return V::add(x, imm);
        });
    case Op::KSub:
        return eval([&](auto x, auto, size_t) {
            return V::sub(imm, x);
        });
    case Op::DivK:
        return eval([&](auto x, auto, size_t) {
            return V::divide(x, imm);
        });
    case Op::Min:
        return eval([](auto x, auto y, size_t) {
            return V::low(x, y);
        });
    case Op::Max:
        return eval([](auto x, auto y, size_t) {
            return V::high(x, y);
        });
    case Op::Clamp:
        return eval([&](auto x, auto y, size_t j) {
            return V::low(V::high(x, y), V::load(c + j));
        });
    case Op::Lerp:
        return eval([&](auto x, auto y, size_t j) {
            return V::add(x, V::mul(V::sub(y, x), V::load(c + j)));
        });
    case Op::Hermite:
        return eval([](auto x, auto, size_t) {
            return V::sub(V::mul(V::mul(V::splat(3), x), x), V::mul(V::mul(V::add(x, x), x), x));
        });
    default:
        return 0;
    }
}
}
