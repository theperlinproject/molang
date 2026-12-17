#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#include "Kernel.hpp"

namespace {
    struct Avx512 {
        using T = __m512d;
        using M = __mmask8;
        static constexpr size_t W = 8;
        static constexpr bool kRound = true;
        static T load(const double* p) { return _mm512_loadu_pd(p); }
        static void store(double* p, T v) { _mm512_storeu_pd(p, v); }
        static T set1(double v) { return _mm512_set1_pd(v); }
        static T zero() { return _mm512_setzero_pd(); }
        static T add(T a, T b) { return _mm512_add_pd(a, b); }
        static T sub(T a, T b) { return _mm512_sub_pd(a, b); }
        static T mul(T a, T b) { return _mm512_mul_pd(a, b); }
        static T div(T a, T b) { return _mm512_div_pd(a, b); }
        static T vmin(T a, T b) { return _mm512_min_pd(a, b); }
        static T vmax(T a, T b) { return _mm512_max_pd(a, b); }
        static T sqrt(T a) { return _mm512_sqrt_pd(a); }
        // AVX-512F has no floating-point logic; use the integer forms.
        static T band(T a, T b) {
            return _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(a), _mm512_castpd_si512(b)));
        }
        static T bandnot(T a, T b) {
            return _mm512_castsi512_pd(_mm512_andnot_epi64(_mm512_castpd_si512(a), _mm512_castpd_si512(b)));
        }
        static T bor(T a, T b) {
            return _mm512_castsi512_pd(_mm512_or_epi64(_mm512_castpd_si512(a), _mm512_castpd_si512(b)));
        }
        static T bxor(T a, T b) {
            return _mm512_castsi512_pd(_mm512_xor_epi64(_mm512_castpd_si512(a), _mm512_castpd_si512(b)));
        }
        static M lt(T a, T b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
        static M le(T a, T b) { return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ); }
        static M eq(T a, T b) { return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ); }
        static M neq(T a, T b) { return _mm512_cmp_pd_mask(a, b, _CMP_NEQ_UQ); }
        static M mand(M a, M b) { return static_cast<M>(a & b); }
        static M mor(M a, M b) { return static_cast<M>(a | b); }
        static T one_if(M m, T one) { return _mm512_maskz_mov_pd(m, one); }
        static T zero_if(M m, T x) { return _mm512_maskz_mov_pd(static_cast<M>(~m), x); }
        static T select(M m, T t, T f) { return _mm512_mask_blend_pd(m, f, t); }
        static T floor(T a) { return _mm512_roundscale_pd(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }
        static T ceil(T a) { return _mm512_roundscale_pd(a, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC); }
        static T trunc(T a) { return _mm512_roundscale_pd(a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC); }
    };
}

namespace molang::detail {
    void RunTileAvx512(const Insn* code, size_t count, const double* imm, double* const* slots, size_t n) {
        RunTileImpl<Avx512>(code, count, imm, slots, n);
        _mm256_zeroupper();
    }
}
#endif
