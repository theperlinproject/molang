#include <cmath>
#include <cstring>

#include "Kernel.hpp"

namespace {
    // One lane at a time with the same lane semantics as the vector kernels.
    struct Scalar {
        using T = double;
        using M = bool;
        static constexpr size_t W = 1;
        static constexpr bool kRound = false;
        static T load(const double* p) { return *p; }
        static void store(double* p, T v) { *p = v; }
        static T set1(double v) { return v; }
        static T zero() { return 0.0; }
        static T add(T a, T b) { return a + b; }
        static T sub(T a, T b) { return a - b; }
        static T mul(T a, T b) { return a * b; }
        static T div(T a, T b) { return a / b; }
        static T vmin(T a, T b) { return a < b ? a : b; }
        static T vmax(T a, T b) { return a > b ? a : b; }
        static T sqrt(T a) { return ::sqrt(a); }
        static T band(T a, T b) { return bits(a, b, 0); }
        static T bandnot(T a, T b) { return bits(a, b, 1); }
        static T bor(T a, T b) { return bits(a, b, 2); }
        static T bxor(T a, T b) { return bits(a, b, 3); }
        static M lt(T a, T b) { return a < b; }
        static M le(T a, T b) { return a <= b; }
        static M eq(T a, T b) { return a == b; }
        static M neq(T a, T b) { return a != b; }
        static M mand(M a, M b) { return a && b; }
        static M mor(M a, M b) { return a || b; }
        static T one_if(M m, T one) { return m ? one : 0.0; }
        static T zero_if(M m, T x) { return m ? 0.0 : x; }
        static T select(M m, T t, T f) { return m ? t : f; }
        static T floor(T a) { return a; }
        static T ceil(T a) { return a; }
        static T trunc(T a) { return a; }

        static T bits(T a, T b, int op) {
            unsigned long long x, y;
            std::memcpy(&x, &a, 8);
            std::memcpy(&y, &b, 8);
            unsigned long long r = op == 0 ? (x & y) : op == 1 ? (~x & y) : op == 2 ? (x | y) : (x ^ y);
            T out;
            std::memcpy(&out, &r, 8);
            return out;
        }
    };
}

namespace molang::detail {
    void RunTileScalar(const Insn* code, size_t count, const double* imm, double* const* slots, size_t n) {
        RunTileImpl<Scalar>(code, count, imm, slots, n);
    }
}
