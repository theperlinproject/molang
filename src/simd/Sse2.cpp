#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <emmintrin.h>

#include "Kernel.hpp"

namespace {
    struct Sse2 {
        using T = __m128d;
        using M = __m128d;
        static constexpr size_t W = 2;
        static constexpr bool kRound = false;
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
        static T select(M m, T t, T f) { return _mm_or_pd(_mm_and_pd(m, t), _mm_andnot_pd(m, f)); }
        static T floor(T a) { return a; }
        static T ceil(T a) { return a; }
        static T trunc(T a) { return a; }
    };
}

namespace molang::detail {
    void RunTileSse2(const Insn* code, size_t count, const double* imm, double* const* slots, size_t n) {
        RunTileImpl<Sse2>(code, count, imm, slots, n);
    }
}
#include "FloatTile.hpp"
namespace {
    struct FloatOps {
        using T = __m128;
        static constexpr size_t width = 4;
        static T load(const float* p) { return _mm_loadu_ps(p); }
        static void store(float* p,T x) { _mm_storeu_ps(p,x); }
        static T splat(float k) { return _mm_set1_ps(k); }
        static T add(T x,T y) { return _mm_add_ps(x,y); }
        static T sub(T x,T y) { return _mm_sub_ps(x,y); }
        static T mul(T x,T y) { return _mm_mul_ps(x,y); }
        static T low(T x,T y) { return _mm_min_ps(y,x); }
        static T high(T x,T y) { return _mm_max_ps(y,x); }
        static T finite(T x) {
            auto mag = _mm_andnot_ps(splat(-0.f),x);
            return _mm_and_ps(x,_mm_cmple_ps(mag,splat(std::numeric_limits<float>::max())));
        }
        static T divide(T x,T y) {
            auto mag = _mm_andnot_ps(splat(-0.f),y);
            auto ok = _mm_cmpge_ps(mag,splat(std::numeric_limits<float>::epsilon()));
            auto divisor = _mm_or_ps(_mm_and_ps(ok,y),_mm_andnot_ps(ok,splat(1)));
            return _mm_and_ps(ok,_mm_div_ps(x,divisor));
        }
    };
}
namespace molang::detail {
    size_t FloatSse2(Op op,float* dst,const float* a,const float* b,const float* c,float k,size_t n) {
        return FloatPrefix<FloatOps>(op,dst,a,b,c,k,n);
    }
}
#endif
