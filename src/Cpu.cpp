#include "molang/molang.hpp"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#include <immintrin.h>
#define MOLANG_X86 1
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#define MOLANG_X86 1
#endif
#if defined(__linux__) && (defined(__aarch64__))
#include <sys/auxv.h>
#endif

namespace molang {
    namespace {
#ifdef MOLANG_X86
        void Cpuid(int leaf, int sub, int out[4]) {
#ifdef _MSC_VER
            __cpuidex(out, leaf, sub);
#else
            unsigned a, b, c, d;
            __cpuid_count(leaf, sub, a, b, c, d);
            out[0] = static_cast<int>(a);
            out[1] = static_cast<int>(b);
            out[2] = static_cast<int>(c);
            out[3] = static_cast<int>(d);
#endif
        }

        unsigned long long Xgetbv() {
#ifdef _MSC_VER
            return _xgetbv(0);
#else
            unsigned eax, edx;
            __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
            return (static_cast<unsigned long long>(edx) << 32) | eax;
#endif
        }
#endif

        CpuFeatures Detect() {
            CpuFeatures f;
#ifdef MOLANG_X86
            int r[4];
            Cpuid(0, 0, r);
            const int maxLeaf = r[0];
            Cpuid(1, 0, r);
            f.sse2 = (r[3] >> 26) & 1;
            f.sse41 = (r[2] >> 19) & 1;
            const bool osxsave = (r[2] >> 27) & 1;
            const bool avxCpu = (r[2] >> 28) & 1;
            // The OS must save the extended register state, or the
            // instructions fault even when the processor supports them.
            const unsigned long long xcr0 = osxsave ? Xgetbv() : 0;
            const bool ymm = (xcr0 & 0x6) == 0x6;
            const bool zmm = (xcr0 & 0xE6) == 0xE6;
            f.avx = avxCpu && ymm;
            if (maxLeaf >= 7) {
                Cpuid(7, 0, r);
                f.avx2 = f.avx && ((r[1] >> 5) & 1);
                f.avx512f = zmm && ((r[1] >> 16) & 1);
            }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
            f.neon = true;
#if defined(__linux__) && defined(HWCAP_SVE)
            f.sve = (getauxval(AT_HWCAP) & HWCAP_SVE) != 0;
#endif
#endif
#if defined(__wasm_simd128__)
            f.wasmSimd = true;
#endif
            return f;
        }
    }

    const CpuFeatures& HostCpu() {
        static const CpuFeatures features = Detect();
        return features;
    }
}
