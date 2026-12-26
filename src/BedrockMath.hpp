#pragma once

#include "Ast.hpp"
#include "MathOps.hpp"
#include "OpCodes.hpp"

namespace molang::detail::bedrock {
    inline float Finite(float n) {
        return std::isfinite(n) ? n : 0.f;
    }

    inline float Divide(float a, float b) {
        return std::abs(b) < std::numeric_limits<float>::epsilon() ? 0.f : a / b;
    }

    inline float Angle(float degrees) {
        float wrapped = std::fmod(degrees + 180.f, 360.f);
        if (wrapped < 0)
            wrapped += 360.f;
        return wrapped - 180.f;
    }

    inline float Lerp(float a, float b, float t) {
        return a + (b - a) * t;
    }

    // Easing uses a 16-bit turn index. Ordinary math.sin and math.cos
    // take an unquantized angle. Generate the table from the sine function.
    inline float Wave(float radians, bool cosine = false) {
        static const auto table = [] {
            std::array<float, 65536> values;
            for (size_t i = 0; i < values.size(); ++i)
                values[i] = static_cast<float>(std::sin(i * (2 * math::kPi / 65536)));
            return values;
        }();
        const float phase = radians * 10430.3779296875f + (cosine ? 16384.f : 0.f);
        const int index = std::abs(phase) < 2147483648.f ? static_cast<int>(phase) : 0;
        return table[static_cast<uint16_t>(index)];
    }

    inline float Bounce(float x) {
        if (x < 1.f / 2.75f)
            return 7.5625f * x * x;
        if (x < 2.f / 2.75f) {
            x -= 1.5f / 2.75f;
            return 7.5625f * x * x + .75f;
        }
        if (x < 2.5f / 2.75f) {
            x -= 2.25f / 2.75f;
            return 7.5625f * x * x + .9375f;
        }
        x -= 2.625f / 2.75f;
        return 7.5625f * x * x + .984375f;
    }

    inline float Ease(uint8_t id, float a, float b, float t) {
        constexpr float pi = static_cast<float>(math::kPi);
        const int mode = id % 3;
        const float d = b - a;
        const bool half = mode == 2;
        const float u = half ? t + t : t;
        const bool out = mode == 1 || (half && u >= 1.f);
        const float scale = half ? d * .5f : d;
        const float x = out ? u - (half ? 2.f : 1.f) : u;
        switch (static_cast<EaseCurve>(id / 3)) {
        case EaseCurve::Quad:
            if (!out) return a + scale * x * x;
            if (!half) return a - d * t * (t - 2.f);
            return a - scale * ((u - 1.f) * (u - 3.f) - 1.f);
        case EaseCurve::Cubic:
            return out ? a + scale * (x * x * x + (half ? 2.f : 1.f)) : a + scale * x * x * x;
        case EaseCurve::Quart:
            return out ? a - scale * (x * x * x * x - (half ? 2.f : 1.f)) : a + scale * x * x * x * x;
        case EaseCurve::Quint:
            return out ? a + scale * (x * x * x * x * x + (half ? 2.f : 1.f)) : a + scale * x * x * x * x * x;
        case EaseCurve::Sine:
            if (half) return a - scale * (Wave(t * pi, true) - 1.f);
            if (out) return a + d * Wave(t * (pi / 2));
            return a + (d - d * Wave(t * (pi / 2), true));
        case EaseCurve::Expo:
            return out ? a + scale * ((half ? 2.f : 1.f) - std::exp2(-10.f * (half ? u - 1.f : t)))
                       : a + scale * std::exp2(10.f * (u - 1.f));
        case EaseCurve::Circ: {
            const float y = std::sqrt(1.f - x * x);
            return out ? a + scale * (y + (half ? 1.f : 0.f)) : a - scale * (y - 1.f);
        }
        case EaseCurve::Back: {
            const float s = half ? 2.59490943f : 1.70158f;
            return out ? a + scale * (x * x * ((s + 1) * x + s) + (half ? 2.f : 1.f))
                       : a + scale * x * x * ((s + 1) * x - s);
        }
        case EaseCurve::Elastic: {
            if (t == 0) return a;
            if (t == 1) return a + d;
            const float z = mode == 1 ? t : u - 1.f;
            const float wave = Wave((z - .075f) * (2.f * pi) / .3f);
            const float delta = d * std::exp2((out ? -10.f : 10.f) * z) * wave;
            return out ? a + (d + (half ? .5f * delta : delta)) : a - (half ? .5f * delta : delta);
        }
        case EaseCurve::Bounce:
            return out ? a + scale * Bounce(half ? u - 1.f : t) + (half ? scale : 0.f)
                       : a + (scale - scale * Bounce(1.f - u));
        default:
            return 0;
        }
    }

    inline float Eval(Op op, uint8_t aux, float a, float b, float c, Random* rng = nullptr) {
        constexpr float radians = .01745329238474369f, degrees = 57.2957763671875f;
        switch (op) {
        case Op::Abs: return std::fabs(a);
        case Op::Acos: return std::acos(std::abs(a) <= 1.0005f ? std::clamp(a, -1.f, 1.f) : a) * degrees;
        case Op::Asin: return std::asin(std::abs(a) <= 1.0005f ? std::clamp(a, -1.f, 1.f) : a) * degrees;
        case Op::Atan: return std::atan(a) * degrees;
        case Op::Atan2: return std::atan2(a, b) * degrees;
        case Op::Ceil: return std::ceil(a);
        case Op::Clamp: return std::min(std::max(a, b), c);
        case Op::CopySign: return std::copysign(a, b);
        case Op::Cos: return std::cos(a * radians);
        case Op::Cosh: return std::cosh(a);
        case Op::Exp: return std::exp(a);
        case Op::Floor: return std::floor(a);
        case Op::Hermite: return 3.f * a * a - (a + a) * a * a;
        case Op::InverseLerp: return a == b ? 0.f : (c - a) / (b - a);
        case Op::Lerp: return Lerp(a, b, c);
        case Op::LerpRotate: return a + Angle(b - a) * c;
        case Op::Ln: return std::log(a);
        case Op::Max: return std::max(a, b);
        case Op::Min: return std::min(a, b);
        case Op::MinAngle: return Angle(a);
        case Op::Mod: return b == 0 ? 0.f : std::fmod(a, b);
        case Op::Pow: return std::pow(a, b);
        case Op::Round: return std::round(a);
        case Op::Sign: return a > 0 ? 1.f : a < 0 ? -1.f : 0.f;
        case Op::Sin: return std::sin(a * radians);
        case Op::Sinh: return std::sinh(a);
        case Op::Sqrt: return std::sqrt(std::max(0.f, a));
        case Op::Tanh: return std::tanh(a);
        case Op::Trunc: return std::trunc(a);
        case Op::Ease: return Ease(aux, a, b, c);
        case Op::Random: return Lerp(a, b, static_cast<float>(rng->Next() >> 40) * 0x1p-24f);
        case Op::RandomInteger: return static_cast<float>(math::RandomInteger(*rng, a, b));
        case Op::DieRoll:
        case Op::DieRollInteger: {
            const auto count = std::clamp<int64_t>(math::ToInt(a), 0, math::kMaxDice);
            float sum = 0;
            for (int64_t j = 0; j < count; ++j)
                sum += op == Op::DieRoll ? Lerp(b, c, static_cast<float>(rng->Next() >> 40) * 0x1p-24f)
                                         : static_cast<float>(math::RandomInteger(*rng, b, c));
            return sum;
        }
        default: return 0;
        }
    }

    // Only used for math operations. Avoid a cross-unit call per instruction.
    constexpr int Arity(Op op) {
        switch (op) {
        case Op::Clamp: case Op::Lerp: case Op::InverseLerp: case Op::LerpRotate:
        case Op::Ease: case Op::DieRoll: case Op::DieRollInteger:
            return 3;
        case Op::CopySign: case Op::Min: case Op::Max: case Op::Atan2: case Op::Pow:
        case Op::Mod: case Op::Random: case Op::RandomInteger:
            return 2;
        default:
            return 1;
        }
    }

    struct Function {
        Op op;
        uint8_t arity;
    };

    constexpr Function Describe(MathFn fn) {
        switch (fn) {
        case MathFn::Abs: return {Op::Abs, 1};
        case MathFn::Acos: return {Op::Acos, 1};
        case MathFn::Asin: return {Op::Asin, 1};
        case MathFn::Atan: return {Op::Atan, 1};
        case MathFn::Atan2: return {Op::Atan2, 2};
        case MathFn::Ceil: return {Op::Ceil, 1};
        case MathFn::Clamp: return {Op::Clamp, 3};
        case MathFn::CopySign: return {Op::CopySign, 2};
        case MathFn::Cos: return {Op::Cos, 1};
        case MathFn::Cosh: return {Op::Cosh, 1};
        case MathFn::DieRoll: return {Op::DieRoll, 3};
        case MathFn::DieRollInteger: return {Op::DieRollInteger, 3};
        case MathFn::Exp: return {Op::Exp, 1};
        case MathFn::Floor: return {Op::Floor, 1};
        case MathFn::HermiteBlend: return {Op::Hermite, 1};
        case MathFn::InverseLerp: return {Op::InverseLerp, 3};
        case MathFn::Lerp: return {Op::Lerp, 3};
        case MathFn::LerpRotate: return {Op::LerpRotate, 3};
        case MathFn::Ln: return {Op::Ln, 1};
        case MathFn::Max: return {Op::Max, 2};
        case MathFn::Min: return {Op::Min, 2};
        case MathFn::MinAngle: return {Op::MinAngle, 1};
        case MathFn::Mod: return {Op::Mod, 2};
        case MathFn::Pow: return {Op::Pow, 2};
        case MathFn::Random: return {Op::Random, 2};
        case MathFn::RandomInteger: return {Op::RandomInteger, 2};
        case MathFn::Round: return {Op::Round, 1};
        case MathFn::Sign: return {Op::Sign, 1};
        case MathFn::Sin: return {Op::Sin, 1};
        case MathFn::Sinh: return {Op::Sinh, 1};
        case MathFn::Sqrt: return {Op::Sqrt, 1};
        case MathFn::Tanh: return {Op::Tanh, 1};
        case MathFn::Trunc: return {Op::Trunc, 1};
        case MathFn::Ease: return {Op::Ease, 3};
        default: return {Op::Count, 0};
        }
    }
}
