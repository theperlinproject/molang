#pragma once
#include "molang/molang.hpp"

#include <memory>
#include <span>
#include <string>

namespace molang::gpu {
    enum class Language : uint8_t { OpenCL, GLSL, HLSL };

    // A function to be linked into an existing graphics stage. All parameters
    // are scalars, in signature order, followed by one out float per channel.
    struct DrawProgram {
        std::vector<BatchInput> inputs;
        std::string source;
        std::string error;
        size_t outputs = 0;
        size_t operations = 0;
        explicit operator bool() const { return !source.empty(); }
    };

    // Compile once per material variant. Repeated requests for the same
    // expression handles share the immutable generated program.
    MOLANG_API std::shared_ptr<const DrawProgram> CompileDraw(
        std::span<const ExprPtr> channels, Language language, bool allowNativeMath = false);

    // A fixed vertex variant consumes one normalized input, a multiplier and
    // a bias. Only accept bytecode matching that order, without reassociation.
    struct LinearChannel {
        Symbol input = NoSymbol;
        float multiplier = 1, bias = 0;
    };
    MOLANG_API std::optional<LinearChannel> CompileUnitLinear(const Expr& expr);

    // Compatibility surface only. The library emits no compute kernels.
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

    // Retired loader. These return false and nullptr.
    MOLANG_API bool OpenCLCompiled();
    MOLANG_API std::shared_ptr<Device> CreateOpenCLDevice(bool allowSoftware = false);

    // An explicit host-owned device may still be stored for legacy callers.
    MOLANG_API void SetDefaultDevice(std::shared_ptr<Device> device);
    MOLANG_API std::shared_ptr<Device> DefaultDevice();
}
