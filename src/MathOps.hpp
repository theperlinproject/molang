#pragma once
// Scalar semantics shared by the interpreter, the VM, constant folding, the
// SIMD kernels' scalar lanes and the JIT helpers, so every backend produces
// bit-identical results.
#include "molang/molang.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace molang::detail::math {
    inline double Binary32(double value) {
        const float rounded = static_cast<float>(value);
        return std::isfinite(rounded) ? static_cast<double>(rounded) : 0.0;
    }

    inline constexpr double kPi = 3.14159265358979323846;
    inline constexpr double kDeg = kPi / 180.0;

    // C-style conversion that tolerates NaN and out-of-range values.
    inline int64_t ToInt(double v) {
        if (!(v == v))
            return 0;
        if (v >= 9.2e18)
            return INT64_MAX;
        if (v <= -9.2e18)
            return INT64_MIN;
        return static_cast<int64_t>(v);
    }

    inline double Div(double a, double b) {
        return b != 0 ? a / b : 0.0;
    }
    inline double Mod(double a, double b) {
        return b != 0 ? std::fmod(a, b) : 0.0;
    }
    inline double Sin(double x) {
        return std::sin(x * kDeg);
    }
    inline double Cos(double x) {
        return std::cos(x * kDeg);
    }
    inline double Asin(double x) {
        return std::asin(x) / kDeg;
    }
    inline double Acos(double x) {
        return std::acos(x) / kDeg;
    }
    inline double Atan(double x) {
        return std::atan(x) / kDeg;
    }
    inline double Atan2(double y, double x) {
        return std::atan2(y, x) / kDeg;
    }
    inline double Sqrt(double x) {
        return std::sqrt(std::max(0.0, x));
    }
    inline double Min(double a, double b) {
        return std::min(a, b);
    }
    inline double Max(double a, double b) {
        return std::max(a, b);
    }
    inline double Clamp(double v, double lo, double hi) {
        return std::min(std::max(v, lo), hi);
    }
    inline double Lerp(double a, double b, double t) {
        return a + (b - a) * t;
    }
    inline double LerpRotate(double a, double b, double t) {
        double d = std::fmod(b - a, 360.0);
        if (d > 180)
            d -= 360;
        if (d < -180)
            d += 360;
        return a + d * t;
    }
    inline double MinAngle(double v) {
        v = std::fmod(v, 360.0);
        if (v >= 180)
            v -= 360;
        if (v < -180)
            v += 360;
        return v;
    }
    inline double Sign(double x) {
        return x > 0 ? 1.0 : x < 0 ? -1.0 : 0.0;
    }
    inline double CopySign(double a, double b) {
        return std::copysign(std::fabs(a), b);
    }
    inline double InverseLerp(double a, double b, double v) {
        return b == a ? 0.0 : (v - a) / (b - a);
    }
    inline double Hermite(double t) {
        return 3 * t * t - 2 * t * t * t;
    }
    inline double Round(double x) {
        return std::round(x);
    }

    inline double EaseIn(int curve, double x) {
        switch (curve) {
        case 0:
            return x * x;
        case 1:
            return x * x * x;
        case 2:
            return x * x * x * x;
        case 3:
            return x * x * x * x * x;
        case 4:
            return 1 - std::cos(x * kPi / 2);
        case 5:
            return x == 0 ? 0.0 : std::pow(2.0, 10 * x - 10);
        case 6:
            return 1 - std::sqrt(1 - x * x);
        case 7:
            return 2.70158 * x * x * x - 1.70158 * x * x;
        case 8:
            return x == 0 || x == 1 ? x : -std::pow(2.0, 10 * x - 10) * std::sin((x * 10 - 10.75) * (2 * kPi / 3));
        case 9: {
            const double y = 1 - x;
            double r;
            if (y < 1 / 2.75)
                r = 7.5625 * y * y;
            else if (y < 2 / 2.75) {
                const double z = y - 1.5 / 2.75;
                r = 7.5625 * z * z + 0.75;
            } else if (y < 2.5 / 2.75) {
                const double z = y - 2.25 / 2.75;
                r = 7.5625 * z * z + 0.9375;
            } else {
                const double z = y - 2.625 / 2.75;
                r = 7.5625 * z * z + 0.984375;
            }
            return 1 - r;
        }
        default:
            return x;
        }
    }

    // The in-out back curve overshoots further than the one-sided curves.
    inline double EaseInOutHalf(int curve, double x) {
        constexpr double overshoot = 1.70158 * 1.525;
        return curve == 7 ? x * x * ((overshoot + 1) * x - overshoot) : EaseIn(curve, x);
    }

    inline double Ease(int id, double a, double b, double t) {
        t = std::clamp(t, 0.0, 1.0);
        const int curve = id / 3, mode = id % 3;
        double w;
        if (mode == 0)
            w = EaseIn(curve, t);
        else if (mode == 1)
            w = 1 - EaseIn(curve, 1 - t);
        else
            w = t < 0.5 ? EaseInOutHalf(curve, t * 2) / 2 : 1 - EaseInOutHalf(curve, (1 - t) * 2) / 2;
        return a + (b - a) * w;
    }

    inline double RandomRange(Random& r, double lo, double hi) {
        return lo + (hi - lo) * r.Unit();
    }

    inline double RandomInteger(Random& r, double a, double b) {
        const int64_t lo = ToInt(a);
        const int64_t hi = std::max(lo, ToInt(std::max(a, b)));
        const double span = static_cast<double>(hi) - static_cast<double>(lo) + 1.0;
        const int64_t pick = lo + ToInt(std::floor(r.Unit() * span));
        return static_cast<double>(std::min(pick, hi));
    }

    // Bounded to keep untrusted packs from stalling a frame.
    inline constexpr int64_t kMaxDice = 1024;

    inline double DieRoll(Random& r, double n, double lo, double hi) {
        const int64_t count = std::clamp<int64_t>(ToInt(n), 0, kMaxDice);
        double sum = 0;
        for (int64_t i = 0; i < count; ++i)
            sum += RandomRange(r, lo, hi);
        return sum;
    }

    inline double DieRollInteger(Random& r, double n, double lo, double hi) {
        const int64_t count = std::clamp<int64_t>(ToInt(n), 0, kMaxDice);
        double sum = 0;
        for (int64_t i = 0; i < count; ++i)
            sum += RandomInteger(r, lo, hi);
        return sum;
    }
}
