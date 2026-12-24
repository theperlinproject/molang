#include "molang/gpu.hpp"

#include "Bytecode.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>

#if defined(MOLANG_NO_OPENCL)
#elif defined(_WIN32) && !(defined(WINAPI_FAMILY) && WINAPI_FAMILY == WINAPI_FAMILY_APP)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define MOLANG_OPENCL_LOADER 1
#elif (defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) ||                \
       defined(__NetBSD__) || defined(__ANDROID__)) &&                                                             \
    !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#define MOLANG_OPENCL_LOADER 1
#endif

namespace molang::gpu {
    using detail::Insn;
    using detail::KernelProgram;
    using detail::Op;

    namespace {
        // ---------------------------------------------------------------
        // Kernel emission

        std::string Literal(double v, Language lang) {
            char buffer[64];
            if (lang == Language::OpenCL)
                std::snprintf(buffer, sizeof buffer, "(%a)", v);
            else
                std::snprintf(buffer, sizeof buffer, "(%.17e%s)", v, lang == Language::GLSL ? "lf" : "L");
            return buffer;
        }

        bool Supported(Op op, Language lang) {
            if (detail::IsCallOp(op) || detail::IsRandomOp(op))
                return false;
            if (lang == Language::OpenCL)
                return true;
            // Vulkan and D3D only guarantee correctly rounded double add,
            // subtract and multiply.
            switch (op) {
            case Op::Div:
            case Op::DivK:
            case Op::InverseLerp:
            case Op::Sqrt:
                return false;
            case Op::Floor:
            case Op::Ceil:
            case Op::Trunc:
            case Op::Round:
            case Op::CopySign:
                return lang == Language::GLSL;
            default:
                return true;
            }
        }

        class Emitter {
        public:
            Emitter(const KernelProgram& k, Language lang) : k(k), lang(lang) {}

            bool Run(std::string& out) {
                for (double c : k.constants)
                    if (!std::isfinite(c))
                        return false;
                for (double c : k.immediates)
                    if (!std::isfinite(c))
                        return false;
                for (const Insn& i : k.code)
                    if (!Supported(i.op, lang))
                        return false;
                std::string body;
                for (const Insn& i : k.code)
                    body += "    " + Slot(i.d) + " = " + Expression(i) + ";\n";
                const std::string result = Slot(k.result);
                body += "    " + Out("0") + " = " + result + ";\n";
                for (size_t o = 0; o < k.outputs.size(); ++o)
                    body += "    " + Out("(" + std::to_string(o + 1) + "u * stride + k") + " = " + Slot(k.outputs[o]) + ";\n";
                std::string decl;
                if (k.scratch) {
                    decl = lang == Language::OpenCL ? "    double " : "    precise double ";
                    for (uint16_t s = 0; s < k.scratch; ++s)
                        decl += (s ? ", s" : "s") + std::to_string(s);
                    decl += ";\n";
                }
                switch (lang) {
                case Language::OpenCL:
                    out = "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n"
                          "__kernel void molang_eval(__global const double* in, __global double* out, uint count, "
                          "uint stride) {\n    size_t k = get_global_id(0);\n    if (k >= count) return;\n" +
                          decl + body + "}\n";
                    break;
                case Language::GLSL:
                    out = "#version 450\n#extension GL_ARB_gpu_shader_fp64 : enable\n"
                          "layout(local_size_x = 64) in;\n"
                          "layout(std430, binding = 0) readonly buffer Inputs { double in_[]; };\n"
                          "layout(std430, binding = 1) writeonly buffer Outputs { double out_[]; };\n"
                          "layout(push_constant) uniform Params { uint count; uint stride; };\n"
                          "void main() {\n    uint k = gl_GlobalInvocationID.x;\n    if (k >= count) return;\n" +
                          decl + body + "}\n";
                    break;
                case Language::HLSL:
                    out = "StructuredBuffer<double> in_ : register(t0);\nRWStructuredBuffer<double> out_ : register(u1);\n"
                          "cbuffer Params : register(b0) { uint count; uint stride; };\n"
                          "[numthreads(64, 1, 1)] void molang_eval(uint3 id : SV_DispatchThreadID) {\n"
                          "    uint k = id.x;\n    if (k >= count) return;\n" +
                          decl + body + "}\n";
                    break;
                }
                return true;
            }

        private:
            std::string Out(const std::string& index) const {
                const std::string name = lang == Language::OpenCL ? "out" : "out_";
                return index == "0" ? name + "[k]" : name + "[" + index + "]";
            }

            std::string Slot(uint16_t s) const {
                if (s < k.inputs)
                    return std::string(lang == Language::OpenCL ? "in" : "in_") + "[" + std::to_string(s) +
                           "u * stride + k]";
                if (s < k.inputs + k.constants.size())
                    return Literal(k.constants[s - k.inputs], lang);
                return "s" + std::to_string(s - k.inputs - k.constants.size());
            }

            std::string D(double v) const {
                return Literal(v, lang);
            }

            std::string Bool(const std::string& cond) const {
                return "((" + cond + ") ? " + D(1) + " : " + D(0) + ")";
            }

            std::string Expression(const Insn& i) const {
                const std::string a = Slot(i.a);
                const int n = detail::OperandCount(i.op);
                const std::string b = n >= 2 ? Slot(i.b) : "";
                const std::string c = n >= 3 ? Slot(i.c) : "";
                const std::string zero = D(0), one = D(1);
                const auto imm = [&] { return D(k.immediates[i.b]); };
                switch (i.op) {
                case Op::Neg:
                    return "(-" + a + ")";
                case Op::Not:
                    return Bool(a + " == " + zero);
                case Op::Bool:
                    return Bool(a + " != " + zero);
                case Op::Add:
                    return "(" + a + " + " + b + ")";
                case Op::Sub:
                    return "(" + a + " - " + b + ")";
                case Op::Mul:
                    return "(" + a + " * " + b + ")";
                case Op::Div:
                    return "((" + b + " != " + zero + ") ? " + a + " / " + b + " : " + zero + ")";
                case Op::AddK:
                    return "(" + a + " + " + imm() + ")";
                case Op::MulK:
                    return "(" + a + " * " + imm() + ")";
                case Op::KSub:
                    return "(" + imm() + " - " + a + ")";
                case Op::DivK:
                    return "(" + a + " / " + imm() + ")";
                case Op::MulAdd:
                    // Statement-level temporaries are not needed: contraction is disabled.
                    return "((" + a + " * " + b + ") + " + c + ")";
                case Op::Lt:
                    return Bool(a + " < " + b);
                case Op::Gt:
                    return Bool(a + " > " + b);
                case Op::Le:
                    return Bool(a + " <= " + b);
                case Op::Ge:
                    return Bool(a + " >= " + b);
                case Op::Eq:
                    return Bool(a + " == " + b);
                case Op::Ne:
                    return Bool(a + " != " + b);
                case Op::And:
                    return Bool("(" + a + " != " + zero + ") && (" + b + " != " + zero + ")");
                case Op::Or:
                    return Bool("(" + a + " != " + zero + ") || (" + b + " != " + zero + ")");
                case Op::Select:
                    return "((" + a + " != " + zero + ") ? " + b + " : " + c + ")";
                case Op::Abs:
                    if (lang == Language::HLSL)
                        return "((" + a + " == " + zero + ") ? " + zero + " : ((" + a + " < " + zero + ") ? -" + a +
                               " : " + a + "))";
                    return lang == Language::OpenCL ? "fabs(" + a + ")" : "abs(" + a + ")";
                case Op::Floor:
                    return "floor(" + a + ")";
                case Op::Ceil:
                    return "ceil(" + a + ")";
                case Op::Trunc:
                    return "trunc(" + a + ")";
                case Op::Round: {
                    const std::string half = D(0.49999999999999994);
                    if (lang == Language::OpenCL)
                        return "trunc(" + a + " + copysign(" + half + ", " + a + "))";
                    // copysign(half, a) through the sign bit, exact for -0 and NaN.
                    return "trunc(" + a + " + (((unpackDouble2x32(" + a + ").y & 0x80000000u) != 0u) ? -" + half +
                           " : " + half + "))";
                }
                case Op::Sqrt:
                    return "sqrt((" + zero + " < " + a + ") ? " + a + " : " + zero + ")";
                case Op::Sign:
                    return "((" + a + " > " + zero + ") ? " + one + " : ((" + a + " < " + zero + ") ? " + D(-1) +
                           " : " + zero + "))";
                case Op::CopySign:
                    if (lang == Language::OpenCL)
                        return "copysign(fabs(" + a + "), " + b + ")";
                    return "packDouble2x32(uvec2(unpackDouble2x32(" + a + ").x, (unpackDouble2x32(" + a +
                           ").y & 0x7fffffffu) | (unpackDouble2x32(" + b + ").y & 0x80000000u)))";
                case Op::Min:
                    return "((" + b + " < " + a + ") ? " + b + " : " + a + ")";
                case Op::Max:
                    return "((" + a + " < " + b + ") ? " + b + " : " + a + ")";
                case Op::Clamp: {
                    const std::string t = "((" + a + " < " + b + ") ? " + b + " : " + a + ")";
                    return "((" + c + " < " + t + ") ? " + c + " : " + t + ")";
                }
                case Op::Lerp:
                    return "(" + a + " + ((" + b + " - " + a + ") * " + c + "))";
                case Op::InverseLerp:
                    return "((" + b + " == " + a + ") ? " + zero + " : ((" + c + " - " + a + ") / (" + b + " - " + a +
                           ")))";
                case Op::Hermite:
                    return "(((" + D(3) + " * " + a + ") * " + a + ") - (((" + D(2) + " * " + a + ") * " + a + ") * " +
                           a + "))";
                default:
                    return zero;
                }
            }

            const KernelProgram& k;
            Language lang;
        };
    }

    std::string EmitKernel(const Expr& expr, Language language) {
        const auto* plan = expr.Impl().Batch();
        if (!plan || !plan->gpuEligible)
            return {};
        std::string out;
        if (!Emitter(*plan->kernel, language).Run(out))
            return {};
        return out;
    }

    Device::~Device() = default;
    Device::Pending::~Pending() = default;

    namespace {
        class Completed final : public Device::Pending {
        public:
            explicit Completed(bool ok) : ok(ok) {}
            bool Wait() override {
                return ok;
            }

        private:
            bool ok;
        };

        std::mutex defaultMutex;
        std::shared_ptr<Device> defaultDevice;
    }

    std::unique_ptr<Device::Pending> Device::Submit(const Expr& expr, const BatchColumns& columns,
                                                    std::span<double> result) {
        return std::make_unique<Completed>(Dispatch(expr, columns, result));
    }

    void SetDefaultDevice(std::shared_ptr<Device> device) {
        std::lock_guard lock(defaultMutex);
        defaultDevice = std::move(device);
    }

    std::shared_ptr<Device> DefaultDevice() {
        std::lock_guard lock(defaultMutex);
        return defaultDevice;
    }

#ifdef MOLANG_OPENCL_LOADER
    namespace {
        // Minimal OpenCL 1.2 ABI, resolved at run time.
        using cl_int = int32_t;
        using cl_uint = uint32_t;
        using cl_ulong = uint64_t;
        using cl_bitfield = cl_ulong;
        using cl_platform_id = struct _cl_platform_id*;
        using cl_device_id = struct _cl_device_id*;
        using cl_context = struct _cl_context*;
        using cl_command_queue = struct _cl_command_queue*;
        using cl_mem = struct _cl_mem*;
        using cl_program = struct _cl_program*;
        using cl_kernel = struct _cl_kernel*;
        using cl_event = struct _cl_event*;

        constexpr cl_bitfield CL_DEVICE_TYPE_CPU = 1 << 1, CL_DEVICE_TYPE_GPU = 1 << 2,
                              CL_DEVICE_TYPE_ACCELERATOR = 1 << 3;
        constexpr cl_uint CL_DEVICE_NAME = 0x102B, CL_DEVICE_DOUBLE_FP_CONFIG = 0x1032;
        constexpr cl_bitfield CL_MEM_WRITE_ONLY = 1 << 1, CL_MEM_READ_ONLY = 1 << 2;

        struct Api {
            cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
            cl_int (*GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*);
            cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*);
            cl_context (*CreateContext)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
            cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int*);
            cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
            cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
            cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
            cl_kernel (*CreateKernel)(cl_program, const char*, cl_int*);
            cl_mem (*CreateBuffer)(cl_context, cl_bitfield, size_t, void*, cl_int*);
            cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
            cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint,
                                         const cl_event*, cl_event*);
            cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint,
                                        const cl_event*, cl_event*);
            cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*,
                                           const size_t*, cl_uint, const cl_event*, cl_event*);
            cl_int (*Flush)(cl_command_queue);
            cl_int (*WaitForEvents)(cl_uint, const cl_event*);
            cl_int (*ReleaseEvent)(cl_event);
            cl_int (*Finish)(cl_command_queue);
            cl_int (*ReleaseMemObject)(cl_mem);
            cl_int (*ReleaseKernel)(cl_kernel);
            cl_int (*ReleaseProgram)(cl_program);
            cl_int (*ReleaseCommandQueue)(cl_command_queue);
            cl_int (*ReleaseContext)(cl_context);
        };

        void* OpenLibrary() {
#ifdef _WIN32
            return reinterpret_cast<void*>(LoadLibraryA("OpenCL.dll"));
#elif defined(__APPLE__)
            return dlopen("/System/Library/Frameworks/OpenCL.framework/OpenCL", RTLD_NOW | RTLD_LOCAL);
#else
            void* h = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
            return h ? h : dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
#endif
        }

        void* Symbol(void* lib, const char* name) {
#ifdef _WIN32
            return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
#else
            return dlsym(lib, name);
#endif
        }

        const Api* LoadApi() {
            static const Api* api = []() -> const Api* {
                void* lib = OpenLibrary();
                if (!lib)
                    return nullptr;
                static Api a;
                bool ok = true;
                const auto get = [&](auto& fn, const char* name) {
                    void* p = Symbol(lib, name);
                    ok &= p != nullptr;
                    fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
                };
                get(a.GetPlatformIDs, "clGetPlatformIDs");
                get(a.GetDeviceIDs, "clGetDeviceIDs");
                get(a.GetDeviceInfo, "clGetDeviceInfo");
                get(a.CreateContext, "clCreateContext");
                get(a.CreateCommandQueue, "clCreateCommandQueue");
                get(a.CreateProgramWithSource, "clCreateProgramWithSource");
                get(a.BuildProgram, "clBuildProgram");
                get(a.GetProgramBuildInfo, "clGetProgramBuildInfo");
                get(a.CreateKernel, "clCreateKernel");
                get(a.CreateBuffer, "clCreateBuffer");
                get(a.SetKernelArg, "clSetKernelArg");
                get(a.EnqueueWriteBuffer, "clEnqueueWriteBuffer");
                get(a.EnqueueReadBuffer, "clEnqueueReadBuffer");
                get(a.EnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
                get(a.Flush, "clFlush");
                get(a.WaitForEvents, "clWaitForEvents");
                get(a.ReleaseEvent, "clReleaseEvent");
                get(a.Finish, "clFinish");
                get(a.ReleaseMemObject, "clReleaseMemObject");
                get(a.ReleaseKernel, "clReleaseKernel");
                get(a.ReleaseProgram, "clReleaseProgram");
                get(a.ReleaseCommandQueue, "clReleaseCommandQueue");
                get(a.ReleaseContext, "clReleaseContext");
                return ok ? &a : nullptr;
            }();
            return api;
        }

        class OpenCLDevice final : public Device {
        public:
            OpenCLDevice(const Api& api, cl_context context, cl_command_queue queue, cl_device_id device,
                         std::string name, bool software)
                : api(api), context(context), queue(queue), device(device), name(std::move(name)),
                  software(software) {}

            ~OpenCLDevice() override {
                std::lock_guard lock(mutex);
                api.Finish(queue);
                for (auto& f : frames)
                    f.Release(api);
                for (auto& [key, entry] : programs) {
                    (void)key;
                    api.ReleaseKernel(entry.kernel);
                    api.ReleaseProgram(entry.program);
                }
                api.ReleaseCommandQueue(queue);
                api.ReleaseContext(context);
            }

            const char* Name() const override {
                return name.c_str();
            }
            bool Software() const override {
                return software;
            }

            bool Dispatch(const Expr& expr, const BatchColumns& columns, std::span<double> result) override {
                auto pending = Submit(expr, columns, result);
                return pending && pending->Wait();
            }

            std::unique_ptr<Pending> Submit(const Expr& expr, const BatchColumns& columns,
                                            std::span<double> result) override;

            class Ticket;
            // Pooled staging and device buffers; three frames let the host
            // fill the next batch while earlier ones execute.
            struct Frame {
                cl_mem in = nullptr, out = nullptr;
                size_t inBytes = 0, outBytes = 0;
                std::vector<double> staging, readback;
                cl_event done = nullptr;
                class Ticket* owner = nullptr;
                void Release(const Api& cl) {
                    if (done)
                        cl.ReleaseEvent(done);
                    if (in)
                        cl.ReleaseMemObject(in);
                    if (out)
                        cl.ReleaseMemObject(out);
                    done = nullptr;
                    in = out = nullptr;
                }
            };

            struct Program {
                cl_program program = nullptr;
                cl_kernel kernel = nullptr;
                std::string canonical;
                std::list<uint64_t>::iterator lru;
            };

            const Api& api;
            cl_context context;
            cl_command_queue queue;
            cl_device_id device;
            std::string name;
            bool software;
            std::mutex mutex;
            Frame frames[3];
            size_t nextFrame = 0;
            std::unordered_map<uint64_t, Program> programs;
            std::list<uint64_t> lru;
            static constexpr size_t kMaxPrograms = 256;

            cl_kernel KernelFor(const Expr& expr) {
                const auto& c = expr.Impl();
                const auto it = programs.find(c.hash);
                if (it != programs.end() && it->second.canonical == c.canonical) {
                    lru.splice(lru.begin(), lru, it->second.lru);
                    return it->second.kernel;
                }
                const std::string source = EmitKernel(expr, Language::OpenCL);
                if (source.empty())
                    return nullptr;
                cl_int err = 0;
                const char* text = source.c_str();
                cl_program program = api.CreateProgramWithSource(context, 1, &text, nullptr, &err);
                if (err != 0 || !program)
                    return nullptr;
                // Strict IEEE: no fast-math or mad options.
                if (api.BuildProgram(program, 1, &device, "", nullptr, nullptr) != 0) {
                    api.ReleaseProgram(program);
                    return nullptr;
                }
                cl_kernel kernel = api.CreateKernel(program, "molang_eval", &err);
                if (err != 0 || !kernel) {
                    api.ReleaseProgram(program);
                    return nullptr;
                }
                if (it != programs.end()) {
                    api.ReleaseKernel(it->second.kernel);
                    api.ReleaseProgram(it->second.program);
                    lru.erase(it->second.lru);
                    programs.erase(it);
                }
                while (programs.size() >= kMaxPrograms) {
                    const uint64_t victim = lru.back();
                    lru.pop_back();
                    auto& v = programs[victim];
                    api.ReleaseKernel(v.kernel);
                    api.ReleaseProgram(v.program);
                    programs.erase(victim);
                }
                lru.push_front(c.hash);
                programs[c.hash] = {program, kernel, c.canonical, lru.begin()};
                return kernel;
            }
        };

        class OpenCLDevice::Ticket final : public Device::Pending {
        public:
            Ticket(OpenCLDevice& dev, Frame& frame, size_t count, size_t stride, std::span<double> result,
                   std::vector<double*> outputs)
                : dev(dev), frame(frame), count(count), stride(stride), result(result), outputs(std::move(outputs)) {
                frame.owner = this;
            }
            ~Ticket() override {
                Wait();
            }
            bool Wait() override {
                std::lock_guard lock(dev.mutex);
                return CompleteLocked();
            }
            // Delivers results; called with the device mutex held, also when
            // the frame ring wraps onto this ticket's frame.
            bool CompleteLocked() {
                if (waited)
                    return ok;
                waited = true;
                frame.owner = nullptr;
                ok = frame.done && dev.api.WaitForEvents(1, &frame.done) == 0;
                if (frame.done) {
                    dev.api.ReleaseEvent(frame.done);
                    frame.done = nullptr;
                }
                if (ok) {
                    std::memcpy(result.data(), frame.readback.data(), count * sizeof(double));
                    for (size_t o = 0; o < outputs.size(); ++o)
                        std::memcpy(outputs[o], frame.readback.data() + (o + 1) * stride, count * sizeof(double));
                }
                return ok;
            }

        private:
            OpenCLDevice& dev;
            Frame& frame;
            size_t count, stride;
            std::span<double> result;
            std::vector<double*> outputs;
            bool waited = false;
            bool ok = false;
        };

        std::unique_ptr<Device::Pending> OpenCLDevice::Submit(const Expr& expr, const BatchColumns& columns,
                                                               std::span<double> result) {
            const auto* plan = expr.Impl().Batch();
            if (!plan || !plan->gpuEligible || columns.count == 0 || columns.count > 0x7fffffff ||
                result.size() < columns.count)
                return nullptr;
            const size_t count = columns.count;
            const size_t stride = (count + 63) & ~size_t{63};
            const size_t inputs = plan->kernel->inputs;
            const size_t outputs = 1 + plan->kernel->outputs.size();
            std::unique_lock lock(mutex);
            cl_kernel kernel = KernelFor(expr);
            if (!kernel)
                return nullptr;
            Frame& frame = frames[nextFrame];
            nextFrame = (nextFrame + 1) % 3;
            if (frame.owner)
                frame.owner->CompleteLocked(); // the ring wrapped onto an unfinished frame
            const size_t inBytes = std::max<size_t>(1, inputs) * stride * sizeof(double);
            const size_t outBytes = outputs * stride * sizeof(double);
            cl_int err = 0;
            if (frame.inBytes < inBytes) {
                if (frame.in)
                    api.ReleaseMemObject(frame.in);
                frame.in = api.CreateBuffer(context, CL_MEM_READ_ONLY, inBytes, nullptr, &err);
                frame.inBytes = frame.in ? inBytes : 0;
            }
            if (frame.outBytes < outBytes) {
                if (frame.out)
                    api.ReleaseMemObject(frame.out);
                frame.out = api.CreateBuffer(context, CL_MEM_WRITE_ONLY, outBytes, nullptr, &err);
                frame.outBytes = frame.out ? outBytes : 0;
            }
            if (!frame.in || !frame.out)
                return nullptr;
            frame.staging.resize(inBytes / sizeof(double));
            for (size_t i = 0; i < inputs; ++i)
                std::memcpy(frame.staging.data() + i * stride, columns.inputs[i], count * sizeof(double));
            frame.readback.resize(outBytes / sizeof(double));
            const cl_uint n = static_cast<cl_uint>(count), s = static_cast<cl_uint>(stride);
            bool ok = api.EnqueueWriteBuffer(queue, frame.in, 0, 0, inBytes, frame.staging.data(), 0, nullptr,
                                             nullptr) == 0;
            ok = ok && api.SetKernelArg(kernel, 0, sizeof(cl_mem), &frame.in) == 0;
            ok = ok && api.SetKernelArg(kernel, 1, sizeof(cl_mem), &frame.out) == 0;
            ok = ok && api.SetKernelArg(kernel, 2, sizeof(cl_uint), &n) == 0;
            ok = ok && api.SetKernelArg(kernel, 3, sizeof(cl_uint), &s) == 0;
            const size_t global = stride, local = 64;
            ok = ok && api.EnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr) == 0;
            ok = ok && api.EnqueueReadBuffer(queue, frame.out, 0, 0, outBytes, frame.readback.data(), 0, nullptr,
                                             &frame.done) == 0;
            if (!ok) {
                api.Finish(queue);
                if (frame.done) {
                    api.ReleaseEvent(frame.done);
                    frame.done = nullptr;
                }
                return nullptr;
            }
            api.Flush(queue);
            std::vector<double*> outs(columns.outputs.begin(), columns.outputs.end());
            return std::make_unique<Ticket>(*this, frame, count, stride, result.first(count), std::move(outs));
        }
    }

    bool OpenCLCompiled() {
        return true;
    }

    std::shared_ptr<Device> CreateOpenCLDevice(bool allowSoftware) {
        const Api* api = LoadApi();
        if (!api)
            return nullptr;
        cl_platform_id platforms[16];
        cl_uint platformCount = 0;
        if (api->GetPlatformIDs(16, platforms, &platformCount) != 0)
            return nullptr;
        for (int pass = 0; pass < 2; ++pass) {
            const cl_bitfield type = pass == 0 ? (CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR) : CL_DEVICE_TYPE_CPU;
            if (pass == 1 && !allowSoftware)
                break;
            for (cl_uint p = 0; p < std::min<cl_uint>(platformCount, 16); ++p) {
                cl_device_id devices[16];
                cl_uint deviceCount = 0;
                if (api->GetDeviceIDs(platforms[p], type, 16, devices, &deviceCount) != 0)
                    continue;
                for (cl_uint d = 0; d < std::min<cl_uint>(deviceCount, 16); ++d) {
                    cl_ulong fp64 = 0;
                    if (api->GetDeviceInfo(devices[d], CL_DEVICE_DOUBLE_FP_CONFIG, sizeof fp64, &fp64, nullptr) != 0 ||
                        fp64 == 0)
                        continue;
                    char deviceName[256] = {};
                    api->GetDeviceInfo(devices[d], CL_DEVICE_NAME, sizeof deviceName - 1, deviceName, nullptr);
                    cl_int err = 0;
                    cl_context context = api->CreateContext(nullptr, 1, &devices[d], nullptr, nullptr, &err);
                    if (err != 0 || !context)
                        continue;
                    cl_command_queue queue = api->CreateCommandQueue(context, devices[d], 0, &err);
                    if (err != 0 || !queue) {
                        api->ReleaseContext(context);
                        continue;
                    }
                    return std::make_shared<OpenCLDevice>(*api, context, queue, devices[d],
                                                          std::string("OpenCL: ") + deviceName, pass == 1);
                }
            }
        }
        return nullptr;
    }
#else
    bool OpenCLCompiled() {
        return false;
    }
    std::shared_ptr<Device> CreateOpenCLDevice(bool) {
        return nullptr;
    }
#endif
}
