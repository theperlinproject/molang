#pragma once
#include "molang/molang.hpp"

#include <memory>
#include <span>
#include <string>

namespace molang::gpu {
    enum class Language : uint8_t { OpenCL, GLSL, HLSL };

    // Compute kernel source for an expression's batch program, or an empty
    // string when the expression cannot run on the GPU with results identical
    // to the CPU backends. Transcendental functions and random numbers always
    // stay on the CPU. GLSL and HLSL additionally exclude operations whose
    // double precision is not guaranteed to be correctly rounded (division and
    // square root) or is unavailable (rounding in HLSL).
    //
    // Buffer layout, for N lanes padded to `stride`:
    //   binding 0 (read):  input i of lane k at [i * stride + k]
    //   binding 1 (write): result at [k], output o at [(o + 1) * stride + k]
    //   push constant / argument: uint count, uint stride
    // Entry point "molang_eval"; local size 64.
    MOLANG_API std::string EmitKernel(const Expr& expr, Language language);

    class MOLANG_API Device {
    public:
        virtual ~Device();
        virtual const char* Name() const = 0;
        // True for CPU emulations (e.g. PoCL); never selected automatically.
        virtual bool Software() const = 0;
        // Synchronous dispatch. Returns false without writing output when the
        // expression is ineligible or the device failed; callers then use the CPU.
        virtual bool Dispatch(const Expr& expr, const BatchColumns& columns, std::span<double> result) = 0;

        class Pending {
        public:
            virtual ~Pending();
            // Blocks until results and outputs are written; false on failure.
            virtual bool Wait() = 0;
        };
        // Asynchronous dispatch. Input columns may be reused once Submit
        // returns; result and output memory must stay valid until Wait.
        virtual std::unique_ptr<Pending> Submit(const Expr& expr, const BatchColumns& columns,
                                                std::span<double> result);
    };

    // Whether the OpenCL loader was compiled for this platform. OpenCL itself
    // is loaded at run time, so no SDK or driver is needed to build or run.
    MOLANG_API bool OpenCLCompiled();
    // Opens the first OpenCL device with double precision. Software devices
    // are only returned when allowed (for correctness testing).
    MOLANG_API std::shared_ptr<Device> CreateOpenCLDevice(bool allowSoftware = false);

    // Device used by Backend::GPU and considered by Backend::Automatic. Hosts
    // that already own a graphics device can install their own implementation.
    MOLANG_API void SetDefaultDevice(std::shared_ptr<Device> device);
    MOLANG_API std::shared_ptr<Device> DefaultDevice();
}
