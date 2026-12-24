#include "molang/gpu.hpp"

#include "Bytecode.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <list>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace molang {
    namespace detail {
        std::atomic<bool> statsEnabled{false};
        namespace {
            struct Counters {
                std::atomic<uint64_t> evaluations{0}, referenceEvaluations{0}, bytecodeEvaluations{0}, batchCalls{0},
                    batchLanes{0}, scalarLanes{0}, simdLanes{0}, jitLanes{0}, gpuLanes{0}, fallbacks{0},
                    compilations{0}, jitCompilations{0}, compileNanoseconds{0}, batchNanoseconds{0};
            };
            Counters counters;

            std::atomic<uint64_t>& Counter(uint64_t Statistics::* field) {
                if (field == &Statistics::evaluations)
                    return counters.evaluations;
                if (field == &Statistics::referenceEvaluations)
                    return counters.referenceEvaluations;
                if (field == &Statistics::bytecodeEvaluations)
                    return counters.bytecodeEvaluations;
                if (field == &Statistics::batchCalls)
                    return counters.batchCalls;
                if (field == &Statistics::batchLanes)
                    return counters.batchLanes;
                if (field == &Statistics::scalarLanes)
                    return counters.scalarLanes;
                if (field == &Statistics::simdLanes)
                    return counters.simdLanes;
                if (field == &Statistics::jitLanes)
                    return counters.jitLanes;
                if (field == &Statistics::gpuLanes)
                    return counters.gpuLanes;
                if (field == &Statistics::fallbacks)
                    return counters.fallbacks;
                if (field == &Statistics::compilations)
                    return counters.compilations;
                if (field == &Statistics::jitCompilations)
                    return counters.jitCompilations;
                if (field == &Statistics::compileNanoseconds)
                    return counters.compileNanoseconds;
                return counters.batchNanoseconds;
            }
        }

        void CountStatSlow(uint64_t Statistics::* field, uint64_t amount) {
            Counter(field).fetch_add(amount, std::memory_order_relaxed);
        }
    }

    void EnableStatistics(bool enabled) {
        detail::statsEnabled.store(enabled, std::memory_order_relaxed);
    }

    Statistics GetStatistics() {
        Statistics s;
        auto& c = detail::counters;
        s.evaluations = c.evaluations;
        s.referenceEvaluations = c.referenceEvaluations;
        s.bytecodeEvaluations = c.bytecodeEvaluations;
        s.batchCalls = c.batchCalls;
        s.batchLanes = c.batchLanes;
        s.scalarLanes = c.scalarLanes;
        s.simdLanes = c.simdLanes;
        s.jitLanes = c.jitLanes;
        s.gpuLanes = c.gpuLanes;
        s.fallbacks = c.fallbacks;
        s.compilations = c.compilations;
        s.jitCompilations = c.jitCompilations;
        s.compileNanoseconds = c.compileNanoseconds;
        s.batchNanoseconds = c.batchNanoseconds;
        return s;
    }

    void ResetStatistics() {
        auto& c = detail::counters;
        for (auto* a : {&c.evaluations, &c.referenceEvaluations, &c.bytecodeEvaluations, &c.batchCalls,
                        &c.batchLanes, &c.scalarLanes, &c.simdLanes, &c.jitLanes, &c.gpuLanes, &c.fallbacks,
                        &c.compilations, &c.jitCompilations, &c.compileNanoseconds, &c.batchNanoseconds})
            a->store(0, std::memory_order_relaxed);
    }

    const char* BackendName(Backend backend) {
        switch (backend) {
        case Backend::Automatic:
            return "automatic";
        case Backend::Reference:
            return "reference";
        case Backend::Bytecode:
            return "bytecode";
        case Backend::Scalar:
            return "scalar";
        case Backend::SIMD:
            return "simd";
        case Backend::JIT:
            return "jit";
        case Backend::GPU:
            return "gpu";
        }
        return "unknown";
    }

    using detail::CountStat;

    Expr::Expr(std::shared_ptr<const detail::Compiled> compiled) : impl(std::move(compiled)) {}

    std::shared_ptr<Expr> Expr::Parse(std::string_view text, const CompileOptions& options) {
        return ExpressionCache::Default().Get(text, options);
    }

    std::shared_ptr<Expr> Expr::Constant(double v) {
        // Packs repeat few numbers very often.
        constexpr size_t kMaxNumbers = 1 << 16;
        static std::mutex mutex;
        static std::unordered_map<uint64_t, ExprPtr> numbers;
        const uint64_t bits = std::bit_cast<uint64_t>(v);
        {
            std::lock_guard lock(mutex);
            if (const auto it = numbers.find(bits); it != numbers.end())
                return it->second;
        }
        ExprPtr made;
        char buffer[40];
        std::snprintf(buffer, sizeof buffer, "%.17g", v);
        if (std::isfinite(v) && !std::strpbrk(buffer, "eE")) {
            made = Parse(buffer);
        } else {
            auto c = detail::Compile("0", CompileOptions{});
            c->constantValue = v;
            auto& node = c->ast.nodes[c->ast.Kid(c->ast[c->ast.root], 0)];
            node.number = v;
            made = std::make_shared<Expr>(std::move(c));
        }
        std::lock_guard lock(mutex);
        if (numbers.size() >= kMaxNumbers)
            numbers.clear();
        return numbers.try_emplace(bits, std::move(made)).first->second;
    }

    bool Expr::Ok() const {
        return impl->ok;
    }
    const std::string& Expr::Error() const {
        return impl->error;
    }
    bool Expr::IsConstant() const {
        return impl->constant;
    }
    double Expr::ConstantValue() const {
        return impl->constantValue;
    }
    const Traits& Expr::GetTraits() const {
        return impl->traits;
    }
    uint64_t Expr::Hash() const {
        return impl->hash;
    }
    const std::string& Expr::Canonical() const {
        return impl->canonical;
    }
    bool Expr::HasBytecode() const {
        return impl->scalar != nullptr;
    }
    const BatchSignature* Expr::Batch() const {
        const auto* plan = impl->Batch();
        return plan ? &plan->signature : nullptr;
    }

    bool Expr::HasJit() const {
        const auto* plan = impl->Batch();
        if (!plan || !plan->kernel || impl->traits.loops || !detail::JitAvailable())
            return false;
        std::call_once(plan->jitOnce, [&] {
            plan->jit = detail::CompileJit(*plan->kernel);
            if (plan->jit)
                CountStat(&Statistics::jitCompilations, 1);
            plan->jitReady.store(true, std::memory_order_release);
        });
        return plan->jit != nullptr;
    }

    Value Expr::EvalReference(Scope& scope) const {
        CountStat(&Statistics::referenceEvaluations, 1);
        return detail::Interpret(*impl, scope);
    }

    double Expr::NumberInterpreted(Scope& scope) const {
        return EvalReference(scope).n;
    }

    double Expr::Number(Scope& scope) const {
        const auto& c = *impl;
        CountStat(&Statistics::evaluations, 1);
        if (c.constant)
            return c.constantValue;
        if (c.scalar) {
            double result;
            if (detail::RunScalar(*c.scalar, scope, result) == detail::Status::Ok) {
                CountStat(&Statistics::bytecodeEvaluations, 1);
                return result;
            }
            CountStat(&Statistics::fallbacks, 1);
        }
        return EvalReference(scope).n;
    }

    Value Expr::Eval(Scope& scope) const {
        const auto& c = *impl;
        if (c.constant) {
            CountStat(&Statistics::evaluations, 1);
            return Value::Num(c.constantValue);
        }
        if (c.scalar) {
            CountStat(&Statistics::evaluations, 1);
            double result;
            if (detail::RunScalar(*c.scalar, scope, result) == detail::Status::Ok) {
                CountStat(&Statistics::bytecodeEvaluations, 1);
                return Value::Num(result);
            }
            CountStat(&Statistics::fallbacks, 1);
        }
        if (c.literal)
            return *c.literal;
        return EvalReference(scope);
    }

    std::string Expr::Disassemble() const {
        std::ostringstream out;
        const auto dump = [&](const char* title, const detail::Program& p) {
            out << title << " (" << p.registers << " registers)\n";
            for (size_t pc = 0; pc < p.code.size(); ++pc) {
                const auto& i = p.code[pc];
                out << "  " << pc << ": " << detail::OpName(i.op) << " r" << i.d << ", " << i.a << ", " << i.b
                    << ", " << i.c;
                if (i.op == detail::Op::Const)
                    out << "  ; " << p.constants[i.a];
                out << '\n';
            }
        };
        if (impl->scalar)
            dump("scalar", *impl->scalar);
        const auto* plan = impl->Batch();
        if (plan && plan->program)
            dump("batch", *plan->program);
        if (plan && plan->kernel) {
            const auto& k = *plan->kernel;
            out << "kernel (" << k.inputs << " inputs, " << k.constants.size() << " constants, " << k.scratch
                << " scratch)\n";
            for (const auto& i : k.code)
                out << "  " << detail::OpName(i.op) << " s" << i.d << ", s" << i.a << ", s" << i.b << ", s" << i.c
                    << '\n';
            out << "  result s" << k.result << '\n';
        }
        return out.str();
    }

    namespace {
        // Lane counts below which adaptive choices are not worth measuring.
        constexpr size_t kJitMinLanes = 64;
        constexpr uint64_t kJitHotLanes = 8192;
        constexpr size_t kGpuMinLanes = 16384;

        double NsPerLane(std::chrono::steady_clock::time_point start, size_t lanes) {
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
            return ns / static_cast<double>(std::max<size_t>(lanes, 1));
        }

        void Record(std::atomic<uint32_t>& slot, double nsPerLane) {
            const auto scaled = static_cast<uint32_t>(std::min(nsPerLane * 1000.0, 4e9));
            const uint32_t old = slot.load(std::memory_order_relaxed);
            slot.store(old == 0 ? scaled : (old * 3 + scaled) / 4, std::memory_order_relaxed);
        }
    }

    bool Expr::EvaluateColumns(const BatchColumns& columns, std::span<double> result, Backend backend) const {
        const auto* plan = impl->Batch();
        if (!plan || result.size() < columns.count || columns.inputs.size() < plan->signature.inputs.size() ||
            columns.outputs.size() < plan->signature.outputs.size())
            return false;
        const auto& c = *plan;
        const size_t n = columns.count;
        if (n == 0)
            return true;
        const bool stats = detail::StatisticsEnabled();
        const auto start = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        CountStat(&Statistics::batchCalls, 1);
        CountStat(&Statistics::batchLanes, n);
        const auto done = [&](uint64_t Statistics::* field) {
            CountStat(field, n);
            if (stats)
                CountStat(&Statistics::batchNanoseconds,
                          static_cast<uint64_t>(
                              std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count()));
            return true;
        };

        if (impl->constant && backend != Backend::Reference && backend != Backend::GPU) {
            std::fill_n(result.begin(), n, impl->constantValue);
            return done(&Statistics::scalarLanes);
        }
        switch (backend) {
        case Backend::Reference:
            return false;
        case Backend::Bytecode:
        case Backend::Scalar:
            if (backend == Backend::Scalar && c.kernel) {
                detail::RunKernelScalar(*c.kernel, columns, result, 0, n);
                return done(&Statistics::scalarLanes);
            }
            detail::RunBatchScalar(*c.program, columns, result, 0, n);
            return done(&Statistics::scalarLanes);
        case Backend::SIMD:
            if (!c.kernel)
                return false;
            detail::RunKernel(*c.kernel, columns, result);
            return done(&Statistics::simdLanes);
        case Backend::JIT:
            if (!HasJit())
                return false;
            detail::RunJit(*c.jit, *c.kernel, columns, result);
            return done(&Statistics::jitLanes);
        case Backend::GPU: {
            auto device = gpu::DefaultDevice();
            if (!device || !device->Dispatch(*this, columns, result))
                return false;
            return done(&Statistics::gpuLanes);
        }
        case Backend::Automatic:
            break;
        }

        if (!c.kernel) {
            detail::RunBatchScalar(*c.program, columns, result, 0, n);
            return done(&Statistics::scalarLanes);
        }
        // GPU: only for large batches on hardware devices, and only while it is
        // measured to beat the CPU path including transfer and dispatch.
        if (c.gpuEligible && n >= kGpuMinLanes) {
            auto device = gpu::DefaultDevice();
            if (device && !device->Software()) {
                const uint32_t gpu = c.gpuNsPerLaneX1000.load(std::memory_order_relaxed);
                const uint32_t cpu = c.cpuNsPerLaneX1000.load(std::memory_order_relaxed);
                if (cpu != 0 && (gpu == 0 || gpu < cpu)) {
                    const auto t = std::chrono::steady_clock::now();
                    if (device->Dispatch(*this, columns, result)) {
                        Record(c.gpuNsPerLaneX1000, NsPerLane(t, n));
                        return done(&Statistics::gpuLanes);
                    }
                    CountStat(&Statistics::fallbacks, 1);
                }
            }
        }
        const uint64_t seen = c.lanes.fetch_add(n, std::memory_order_relaxed) + n;
        const bool measure = c.gpuEligible && n >= kGpuMinLanes;
        // Native code once the expression is hot, and only while it measures
        // faster than the SIMD kernel on this machine.
        const int decision = c.jitDecision.load(std::memory_order_relaxed);
        const bool hot = decision >= 0 && n >= kJitMinLanes &&
                         (c.jitReady.load(std::memory_order_acquire) || seen >= kJitHotLanes);
        const bool timed = measure || (hot && decision == 0);
        const auto t = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (hot && HasJit()) {
            const bool trial = decision == 0;
            const uint32_t round = trial ? c.jitTrials.fetch_add(1, std::memory_order_relaxed) : 0;
            if (!trial || round % 2 == 0) {
                detail::RunJit(*c.jit, *c.kernel, columns, result);
                if (trial)
                    Record(c.jitNsX1000, NsPerLane(t, n));
                else if (measure)
                    Record(c.cpuNsPerLaneX1000, NsPerLane(t, n));
                if (trial && round >= 8)
                    c.jitDecision.store(c.jitNsX1000.load() < c.simdNsX1000.load() ? 1 : -1,
                                        std::memory_order_relaxed);
                return done(&Statistics::jitLanes);
            }
            detail::RunKernel(*c.kernel, columns, result);
            Record(c.simdNsX1000, NsPerLane(t, n));
            return done(&Statistics::simdLanes);
        } else if (decision < 0 && !c.jit) {
            c.jitDecision.store(-1, std::memory_order_relaxed);
        }
        detail::RunKernel(*c.kernel, columns, result);
        if (measure)
            Record(c.cpuNsPerLaneX1000, NsPerLane(t, n));
        return done(&Statistics::simdLanes);
    }

    bool Expr::EvaluateBatch(std::span<Scope> scopes, std::span<double> output, Backend backend) const {
        const auto* plan = impl->Batch();
        if (output.size() != scopes.size())
            return false;
        const bool perScope = !plan || !plan->signature.outputs.empty();
        if (perScope || backend == Backend::Reference || backend == Backend::Bytecode) {
            if (backend == Backend::SIMD || backend == Backend::JIT || backend == Backend::GPU ||
                (backend == Backend::Scalar && !plan))
                return false;
            for (size_t i = 0; i < scopes.size(); ++i)
                output[i] = backend == Backend::Reference ? NumberInterpreted(scopes[i]) : Number(scopes[i]);
            return true;
        }
        if (backend == Backend::SIMD && !plan->kernel && !impl->constant)
            return false;
        if (backend == Backend::JIT && !HasJit())
            return false;
        // Gather structure-of-arrays inputs. Lanes whose inputs are not plain
        // numbers are re-evaluated per scope afterwards.
        const size_t n = scopes.size();
        const auto& inputs = plan->signature.inputs;
        thread_local std::vector<double> storage;
        thread_local std::vector<const double*> pointers;
        thread_local std::vector<uint8_t> slow;
        storage.resize(inputs.size() * n);
        pointers.resize(inputs.size());
        slow.assign(n, 0);
        for (size_t i = 0; i < inputs.size(); ++i) {
            double* col = storage.data() + i * n;
            pointers[i] = col;
            const BatchInput& in = inputs[i];
            for (size_t k = 0; k < n; ++k) {
                Scope& s = scopes[k];
                double v = 0;
                switch (in.kind) {
                case BatchInput::Kind::Variable:
                    if (const Value* value = s.FindVariable(in.id)) {
                        if (value->IsNumber())
                            v = value->n;
                        else
                            slow[k] = 1;
                    }
                    break;
                case BatchInput::Kind::Query:
                    if (s.host) {
                        switch (s.host->QueryNumber(in.id, ResolveQuery(SymbolName(in.id)), in.args, v)) {
                        case Host::Status::Missing:
                            v = 0;
                            break;
                        case Host::Status::Number:
                            break;
                        case Host::Status::Other:
                            slow[k] = 1;
                            break;
                        }
                    }
                    break;
                case BatchInput::Kind::Context:
                    if (s.host) {
                        Value out;
                        if (s.host->Context(SymbolName(in.id), out)) {
                            if (out.IsNumber())
                                v = out.n;
                            else
                                slow[k] = 1;
                        }
                    }
                    break;
                case BatchInput::Kind::This:
                    v = s.thisValue;
                    break;
                case BatchInput::Kind::StateTime:
                    v = s.stateTime;
                    break;
                case BatchInput::Kind::KeyFrameLerpTime:
                    v = s.keyFrameLerpTime;
                    break;
                }
                col[k] = v;
            }
        }
        BatchColumns columns;
        columns.count = n;
        columns.inputs = pointers;
        if (!EvaluateColumns(columns, output, backend))
            return false;
        for (size_t k = 0; k < n; ++k)
            if (slow[k])
                output[k] = Number(scopes[k]);
        return true;
    }

    // ---- ExpressionCache

    struct ExpressionCache::State {
        struct Key {
            std::string text;
            CompileOptions options;
        };
        struct KeyView {
            std::string_view text;
            const CompileOptions& options;
        };
        struct Hash {
            using is_transparent = void;
            size_t operator()(const auto& key) const {
                // Options hardly ever differ; equality tells them apart.
                return std::hash<std::string_view>{}(key.text);
            }
        };
        struct Equal {
            using is_transparent = void;
            bool operator()(const auto& a, const auto& b) const {
                return std::string_view(a.text) == b.text && a.options == b.options;
            }
        };
        std::mutex mutex;
        size_t capacity;
        std::list<const Key*> order; // keys of byText, most recent first
        struct Entry {
            ExprPtr expr;
            std::list<const Key*>::iterator position;
        };
        std::unordered_map<Key, Entry, Hash, Equal> byText;
        std::unordered_map<Key, std::weak_ptr<Expr>, Hash, Equal> byCanonical;
        Stats stats;
    };

    ExpressionCache::ExpressionCache(size_t capacity) : state(std::make_unique<State>()) {
        state->capacity = std::max<size_t>(capacity, 1);
    }

    ExpressionCache::~ExpressionCache() = default;

    ExprPtr ExpressionCache::Get(std::string_view text, const CompileOptions& options) {
        const State::KeyView key{text, options};
        {
            std::lock_guard lock(state->mutex);
            const auto it = state->byText.find(key);
            if (it != state->byText.end()) {
                ++state->stats.hits;
                state->order.splice(state->order.begin(), state->order, it->second.position);
                return it->second.expr;
            }
            ++state->stats.misses;
        }
        // Compile outside the lock; identical concurrent misses are merged below.
        const auto start = std::chrono::steady_clock::now();
        auto compiled = detail::Compile(text, options);
        CountStat(&Statistics::compilations, 1);
        CountStat(&Statistics::compileNanoseconds,
                  static_cast<uint64_t>(
                      std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count()));
        std::lock_guard lock(state->mutex);
        const auto existing = state->byText.find(key);
        if (existing != state->byText.end())
            return existing->second.expr;
        auto& canonical = state->byCanonical[State::Key{compiled->canonical, options}];
        ExprPtr expr = canonical.lock(); // identical expression from another source text
        if (!expr) {
            expr = std::make_shared<Expr>(std::move(compiled));
            canonical = expr;
        }
        const auto added = state->byText.try_emplace(State::Key{std::string(text), options}).first;
        state->order.push_front(&added->first);
        added->second = {expr, state->order.begin()};
        while (state->byText.size() > state->capacity) {
            state->byText.erase(state->byText.find(*state->order.back()));
            state->order.pop_back();
            ++state->stats.evictions;
        }
        if (state->byCanonical.size() > state->capacity * 2)
            std::erase_if(state->byCanonical, [](const auto& e) { return e.second.expired(); });
        return expr;
    }

    void ExpressionCache::Clear() {
        std::lock_guard lock(state->mutex);
        state->byText.clear();
        state->order.clear();
        state->byCanonical.clear();
    }

    ExpressionCache::Stats ExpressionCache::GetStats() const {
        std::lock_guard lock(state->mutex);
        Stats s = state->stats;
        s.size = state->byText.size();
        return s;
    }

    ExpressionCache& ExpressionCache::Default() {
        static ExpressionCache cache;
        return cache;
    }

    void InitializeBackends() {
        (void)SelectedSimd();
        (void)HostCpu();
        if (!gpu::DefaultDevice())
            if (auto device = gpu::CreateOpenCLDevice(false))
                gpu::SetDefaultDevice(std::move(device));
    }
}
