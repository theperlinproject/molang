#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

#include "Kernel.hpp"

namespace {
    struct Neon {
        using T = float64x2_t;
        using M = uint64x2_t;
        static constexpr size_t W = 2;
        static constexpr bool kRound = true;
        static T load(const double* p) { return vld1q_f64(p); }
        static void store(double* p, T v) { vst1q_f64(p, v); }
        static T set1(double v) { return vdupq_n_f64(v); }
        static T zero() { return vdupq_n_f64(0.0); }
        static T add(T a, T b) { return vaddq_f64(a, b); }
        static T sub(T a, T b) { return vsubq_f64(a, b); }
        static T mul(T a, T b) { return vmulq_f64(a, b); }
        static T div(T a, T b) { return vdivq_f64(a, b); }
        // x86 min/max semantics (second operand on NaN), not IEEE minNum.
        static T vmin(T a, T b) { return vbslq_f64(vcltq_f64(a, b), a, b); }
        static T vmax(T a, T b) { return vbslq_f64(vcgtq_f64(a, b), a, b); }
        static T sqrt(T a) { return vsqrtq_f64(a); }
        static T band(T a, T b) {
            return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
        }
        static T bandnot(T a, T b) {
            return vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(b), vreinterpretq_u64_f64(a)));
        }
        static T bor(T a, T b) {
            return vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
        }
        static T bxor(T a, T b) {
            return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
        }
        static M lt(T a, T b) { return vcltq_f64(a, b); }
        static M le(T a, T b) { return vcleq_f64(a, b); }
        static M eq(T a, T b) { return vceqq_f64(a, b); }
        static M neq(T a, T b) {
            return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a, b))));
        }
        static M mand(M a, M b) { return vandq_u64(a, b); }
        static M mor(M a, M b) { return vorrq_u64(a, b); }
        static T one_if(M m, T one) { return vreinterpretq_f64_u64(vandq_u64(m, vreinterpretq_u64_f64(one))); }
        static T zero_if(M m, T x) { return vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(x), m)); }
        static T select(M m, T t, T f) { return vbslq_f64(m, t, f); }
        static T floor(T a) { return vrndmq_f64(a); }
        static T ceil(T a) { return vrndpq_f64(a); }
        static T trunc(T a) { return vrndq_f64(a); }
    };
}

namespace molang::detail {
    void RunTileNeon(const Insn* code, size_t count, const double* imm, double* const* slots, size_t n) {
        RunTileImpl<Neon>(code, count, imm, slots, n);
    }
}
#include "FloatTile.hpp"
namespace {
    struct FloatOps {
        using T = float32x4_t;
        static constexpr size_t width = 4;
        static T load(const float* p) { return vld1q_f32(p); }
        static void store(float* p,T x) { vst1q_f32(p,x); }
        static T splat(float k) { return vdupq_n_f32(k); }
        static T add(T x,T y) { return vaddq_f32(x,y); }
        static T sub(T x,T y) { return vsubq_f32(x,y); }
        static T mul(T x,T y) { return vmulq_f32(x,y); }
        static T low(T x,T y) { return vbslq_f32(vcltq_f32(y,x),y,x); }
        static T high(T x,T y) { return vbslq_f32(vcltq_f32(x,y),y,x); }
        static T finite(T x) { return vbslq_f32(vcleq_f32(vabsq_f32(x),splat(std::numeric_limits<float>::max())),x,splat(0)); }
        static T divide(T x,T y) {
            auto ok = vcgeq_f32(vabsq_f32(y),splat(std::numeric_limits<float>::epsilon()));
            return vbslq_f32(ok,vdivq_f32(x,vbslq_f32(ok,y,splat(1))),splat(0));
        }
    };
}
namespace molang::detail {
    size_t FloatNeon(Op op,float* dst,const float* a,const float* b,const float* c,float k,size_t n) {
        return FloatPrefix<FloatOps>(op,dst,a,b,c,k,n);
    }
}
#endif
