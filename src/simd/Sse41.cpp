#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <smmintrin.h>

#include "Kernel.hpp"

namespace {
    struct Sse41 {
        using T = __m128d;
        using M = __m128d;
        static constexpr size_t W = 2;
        static constexpr bool kRound = true;
        static T load(const double* p) { return _mm_loadu_pd(p); }
        static void store(double* p, T v) { _mm_storeu_pd(p, v); }
        static T set1(double v) { return _mm_set1_pd(v); }
        static T zero() { return _mm_setzero_pd(); }
        static T add(T a, T b) { return _mm_add_pd(a, b); }
        static T sub(T a, T b) { return _mm_sub_pd(a, b); }
        static T mul(T a, T b) { return _mm_mul_pd(a, b); }
        static T div(T a, T b) { return _mm_div_pd(a, b); }
        static T vmin(T a, T b) { return _mm_min_pd(a, b); }
        static T vmax(T a, T b) { return _mm_max_pd(a, b); }
        static T sqrt(T a) { return _mm_sqrt_pd(a); }
        static T band(T a, T b) { return _mm_and_pd(a, b); }
        static T bandnot(T a, T b) { return _mm_andnot_pd(a, b); }
        static T bor(T a, T b) { return _mm_or_pd(a, b); }
        static T bxor(T a, T b) { return _mm_xor_pd(a, b); }
        static M lt(T a, T b) { return _mm_cmplt_pd(a, b); }
        static M le(T a, T b) { return _mm_cmple_pd(a, b); }
        static M eq(T a, T b) { return _mm_cmpeq_pd(a, b); }
        static M neq(T a, T b) { return _mm_cmpneq_pd(a, b); }
        static M mand(M a, M b) { return _mm_and_pd(a, b); }
        static M mor(M a, M b) { return _mm_or_pd(a, b); }
        static T one_if(M m, T one) { return _mm_and_pd(m, one); }
        static T zero_if(M m, T x) { return _mm_andnot_pd(m, x); }
        static T select(M m, T t, T f) { return _mm_blendv_pd(f, t, m); }
        static T floor(T a) { return _mm_round_pd(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }
        static T ceil(T a) { return _mm_round_pd(a, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC); }
        static T trunc(T a) { return _mm_round_pd(a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC); }
    };
}

namespace molang::detail {
    void RunTileSse41(const Insn* code, size_t count, const double* imm, double* const* slots, size_t n) {
        RunTileImpl<Sse41>(code, count, imm, slots, n);
    }
}
#endif
