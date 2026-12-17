#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>

#include "Kernel.hpp"

namespace {
    struct Avx {
        using T = __m256d;
        using M = __m256d;
        static constexpr size_t W = 4;
        static constexpr bool kRound = true;
        static T load(const double* p) { return _mm256_loadu_pd(p); }
        static void store(double* p, T v) { _mm256_storeu_pd(p, v); }
        static T set1(double v) { return _mm256_set1_pd(v); }
        static T zero() { return _mm256_setzero_pd(); }
        static T add(T a, T b) { return _mm256_add_pd(a, b); }
        static T sub(T a, T b) { return _mm256_sub_pd(a, b); }
        static T mul(T a, T b) { return _mm256_mul_pd(a, b); }
        static T div(T a, T b) { return _mm256_div_pd(a, b); }
        static T vmin(T a, T b) { return _mm256_min_pd(a, b); }
        static T vmax(T a, T b) { return _mm256_max_pd(a, b); }
        static T sqrt(T a) { return _mm256_sqrt_pd(a); }
        static T band(T a, T b) { return _mm256_and_pd(a, b); }
        static T bandnot(T a, T b) { return _mm256_andnot_pd(a, b); }
        static T bor(T a, T b) { return _mm256_or_pd(a, b); }
        static T bxor(T a, T b) { return _mm256_xor_pd(a, b); }
        static M lt(T a, T b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
        static M le(T a, T b) { return _mm256_cmp_pd(a, b, _CMP_LE_OQ); }
        static M eq(T a, T b) { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
        static M neq(T a, T b) { return _mm256_cmp_pd(a, b, _CMP_NEQ_UQ); }
        static M mand(M a, M b) { return _mm256_and_pd(a, b); }
        static M mor(M a, M b) { return _mm256_or_pd(a, b); }
        static T one_if(M m, T one) { return _mm256_and_pd(m, one); }
        static T zero_if(M m, T x) { return _mm256_andnot_pd(m, x); }
        static T select(M m, T t, T f) { return _mm256_blendv_pd(f, t, m); }
        static T floor(T a) { return _mm256_round_pd(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }
        static T ceil(T a) { return _mm256_round_pd(a, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC); }
        static T trunc(T a) { return _mm256_round_pd(a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC); }
    };
}

namespace molang::detail {
    void RunTileAvx(const Insn* code, size_t count, const double* imm, double* const* slots, size_t n) {
        RunTileImpl<Avx>(code, count, imm, slots, n);
        _mm256_zeroupper();
    }
}
#endif
