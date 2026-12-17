#if defined(__wasm_simd128__)
#include <wasm_simd128.h>

#include "Kernel.hpp"

namespace {
    struct Wasm {
        using T = v128_t;
        using M = v128_t;
        static constexpr size_t W = 2;
        static constexpr bool kRound = true;
        static T load(const double* p) { return wasm_v128_load(p); }
        static void store(double* p, T v) { wasm_v128_store(p, v); }
        static T set1(double v) { return wasm_f64x2_splat(v); }
        static T zero() { return wasm_f64x2_splat(0.0); }
        static T add(T a, T b) { return wasm_f64x2_add(a, b); }
        static T sub(T a, T b) { return wasm_f64x2_sub(a, b); }
        static T mul(T a, T b) { return wasm_f64x2_mul(a, b); }
        static T div(T a, T b) { return wasm_f64x2_div(a, b); }
        // pmin(b, a) == (a < b ? a : b), matching the x86 operand order.
        static T vmin(T a, T b) { return wasm_f64x2_pmin(b, a); }
        static T vmax(T a, T b) { return wasm_f64x2_pmax(b, a); }
        static T sqrt(T a) { return wasm_f64x2_sqrt(a); }
        static T band(T a, T b) { return wasm_v128_and(a, b); }
        static T bandnot(T a, T b) { return wasm_v128_andnot(b, a); }
        static T bor(T a, T b) { return wasm_v128_or(a, b); }
        static T bxor(T a, T b) { return wasm_v128_xor(a, b); }
        static M lt(T a, T b) { return wasm_f64x2_lt(a, b); }
        static M le(T a, T b) { return wasm_f64x2_le(a, b); }
        static M eq(T a, T b) { return wasm_f64x2_eq(a, b); }
        static M neq(T a, T b) { return wasm_f64x2_ne(a, b); }
        static M mand(M a, M b) { return wasm_v128_and(a, b); }
        static M mor(M a, M b) { return wasm_v128_or(a, b); }
        static T one_if(M m, T one) { return wasm_v128_and(m, one); }
        static T zero_if(M m, T x) { return wasm_v128_andnot(x, m); }
        static T select(M m, T t, T f) { return wasm_v128_bitselect(t, f, m); }
        static T floor(T a) { return wasm_f64x2_floor(a); }
        static T ceil(T a) { return wasm_f64x2_ceil(a); }
        static T trunc(T a) { return wasm_f64x2_trunc(a); }
    };
}

namespace molang::detail {
    void RunTileWasm(const Insn* code, size_t count, const double* imm, double* const* slots, size_t n) {
        RunTileImpl<Wasm>(code, count, imm, slots, n);
    }
}
#endif
