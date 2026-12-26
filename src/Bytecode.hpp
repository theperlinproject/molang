#pragma once
#include "Ast.hpp"
#include "OpCodes.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace molang::detail {
    // Register bytecode. Every instruction writes register `d` from registers
    // a, b and c (or a constant/table index where noted).


    inline bool IsCallOp(Op op) {
        return op >= Op::Sin && op <= Op::Ease;
    }
    inline bool IsRandomOp(Op op) {
        return op >= Op::Random && op <= Op::DieRollInteger;
    }
    inline bool IsJump(Op op) {
        return op == Op::Jmp || op == Op::Jz || op == Op::Jnz;
    }
    // Pure numeric operations with operands in registers a, b, c.
    inline bool IsPureArith(Op op) {
        return (op >= Op::Neg && op <= Op::Ease) || op == Op::Move;
    }
    inline Symbol StateTimeSymbol() {
        static const Symbol symbol = Intern("state_time");
        return symbol;
    }
    inline Symbol KeyFrameLerpSymbol() {
        static const Symbol symbol = Intern("key_frame_lerp_time");
        return symbol;
    }

    int OperandCount(Op op);
    const char* OpName(Op op);

    struct QuerySite {
        Symbol id = NoSymbol;
        QueryCode code = QueryCode::Unknown;
        uint8_t argc = 0;
        const Args* literal = nullptr; // arguments with strings, owned by the syntax tree
    };

    inline double ClockValue(const Scope& s, QueryCode code) {
        if (!s.worldTicks)
            return 0;
        if (code == QueryCode::MoonPhase || code == QueryCode::MoonBrightness) {
            const int day = *s.worldTicks / 24000;
            const auto phase = static_cast<unsigned>(*s.worldTicks < 0 ? day - 1 : day) & 7;
            constexpr float brightness[] = {1, .75f, .5f, .25f, 0, .25f, .5f, .75f};
            return code == QueryCode::MoonPhase ? static_cast<double>(phase) : brightness[phase];
        }
        const float ticks = static_cast<float>(*s.worldTicks) + 6000.f;
        if (code == QueryCode::Day)
            return ticks / 24000.f;
        if (code == QueryCode::TimeOfDay)
            return std::fmod(ticks, 24000.f) / 24000.f;
        return 0;
    }

    // Keep direct, VM and gathered query reads on the same cache contract.
    inline Host::Status ReadQuery(Scope& s, Symbol id, QueryCode code, std::span<const double> args, double& value) {
        value = 0;
        if (s.queryValues && args.empty() && s.queryValues->Get(code, value))
            return Host::Status::Number;
        if (!s.host) {
            if (args.empty())
                value = ClockValue(s, code);
            return Host::Status::Missing;
        }
        bool cache = s.cacheQueries && args.empty();
        if (cache) {
            if (const auto* hit = s.queryCache.Find(id)) {
                value = hit->n;
                return hit->IsNumber() ? Host::Status::Number : Host::Status::Other;
            }
            cache = !s.host->Volatile(SymbolName(id));
        }
        const auto status = s.host->QueryNumber(id, code, args, value);
        if (status == Host::Status::Missing)
            value = args.empty() ? ClockValue(s, code) : 0;
        if (cache && status != Host::Status::Other)
            s.queryCache.StoreNumber(id, value);
        return status;
    }

    struct Program {
        std::vector<Insn> code;
        std::vector<double> constants;
        uint16_t registers = 0;
        int maxLoop = 1024;
        int64_t budget = 1 << 20;
        std::vector<Symbol> variables;
        std::vector<Symbol> contexts;
        std::vector<QuerySite> queries;
        struct Output {
            Symbol id;
            uint16_t reg;
            uint16_t flag; // register that is non-zero when written
            uint16_t input = 0; // original column for untouched binary32 outputs
        };
        std::vector<Output> outputs;
        uint16_t inputs = 0;
        bool narrow = false;
        Op direct = Op::Ret; // leaf load or query selecting two constants
        bool jumpFree = false;
        bool calls = false;
        bool random = false;
    };

    // Jump-free batch program lowered for tile execution. Operand slots index
    // [inputs][constants][scratch].
    struct KernelProgram {
        std::vector<Insn> code; // d, a, b, c are slots; Input/Const/Move removed
        uint16_t inputs = 0;
        std::vector<double> constants;
        bool narrow = false;
        uint16_t scratch = 0;
        uint16_t result = 0;
        std::vector<uint16_t> outputs;
        std::vector<double> immediates; // K[] for AddK/MulK/KSub/DivK
        bool calls = false;
        uint16_t Slots() const {
            return static_cast<uint16_t>(inputs + constants.size() + scratch);
        }
    };

    struct JitCode;

    // Compiled when the first batch asks for it.
    struct BatchPlan {
        BatchSignature signature;
        std::unique_ptr<Program> program; // null for constants
        std::unique_ptr<KernelProgram> kernel; // null when the program jumps
        bool ordered = false; // callbacks require scalar ordering for scope batches

        // Adaptive execution state; mutable because compiled expressions are
        // logically immutable and shared between threads.
        mutable std::atomic<uint64_t> lanes{0};
        mutable std::once_flag jitOnce;
        mutable std::shared_ptr<JitCode> jit;
        mutable std::atomic<bool> jitReady{false};
        // Measured JIT versus SIMD kernel cost; the JIT is kept only if faster.
        mutable std::atomic<uint32_t> jitNsX1000{0}, simdNsX1000{0};
        mutable std::atomic<uint32_t> jitTrials{0};
        mutable std::atomic<int> jitDecision{0}; // 0 measuring, 1 JIT, -1 SIMD
    };

    struct Compiled {
        Ast ast;
        bool ok = true;
        std::string error;
        std::string canonical;
        uint64_t hash = 0;
        Traits traits;
        bool constant = false;
        double constantValue = 0;
        std::unique_ptr<const Value> literal; // the whole expression is one string
        CompileOptions options;
        std::unique_ptr<Program> scalar; // null for constants and for the tree interpreter

        // Null when the expression cannot run as a batch.
        const BatchPlan* Batch() const;

        ~Compiled();

    private:
        mutable std::once_flag batchOnce;
        mutable std::unique_ptr<const BatchPlan> batch;
    };

    std::unique_ptr<Compiled> Compile(std::string_view source, const CompileOptions& options);

    // Backends
    enum class Status : uint8_t { Ok, Bailout };
    Status RunScalar(const Program& p, Scope& scope, double& result);
    Value Interpret(const Compiled& c, Scope& scope);
    void RunBatchScalar(const Program& p, const BatchColumns& columns, std::span<double> result, size_t begin,
                        size_t end);
    bool RunKernel(const KernelProgram& k, const BatchColumns& columns, std::span<double> result);
    void RunKernelScalar(const KernelProgram& k, const BatchColumns& columns, std::span<double> result,
                         size_t begin, size_t end);
    std::shared_ptr<JitCode> CompileJit(const KernelProgram& k);
    bool RunJit(const JitCode& code, const KernelProgram& k, const BatchColumns& columns, std::span<double> result);
    bool JitAvailable();
    void RunFloatJit(const JitCode&, const float* const*, float* const*, size_t);

    extern std::atomic<bool> statsEnabled;
    inline bool StatisticsEnabled() {
        return statsEnabled.load(std::memory_order_relaxed);
    }
    void CountStatSlow(uint64_t Statistics::* field, uint64_t amount);
    inline void CountStat(uint64_t Statistics::* field, uint64_t amount) {
        if (StatisticsEnabled())
            CountStatSlow(field, amount);
    }
}
