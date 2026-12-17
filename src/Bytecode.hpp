#pragma once
#include "Ast.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace molang::detail {
    // Register bytecode. Every instruction writes register `d` from registers
    // a, b and c (or a constant/table index where noted).
    enum class Op : uint8_t {
        Const,    // d = K[a]
        Input,    // d = input column a (batch programs)
        Move,     // d = a
        Var,      // d = variable table[a]; bails out if not a number (scalar)
        VarExists,
        Context, // d = context table[a]; bails out if not a number (scalar)
        ContextExists,
        Query,  // d = query site a, arguments in registers b .. b+aux-1 (scalar)
        This,
        StateTime,
        KeyFrameLerpTime,
        Neg,
        Not,
        Bool,
        Add,
        Sub,
        Mul,
        Div,
        AddK,  // d = a + K[b]
        MulK,  // d = a * K[b]
        KSub,  // d = K[b] - a
        DivK,  // d = a / K[b], K[b] != 0
        MulAdd, // d = a * b + c, rounded twice
        Lt,
        Gt,
        Le,
        Ge,
        Eq,
        Ne,
        And,
        Or,
        Select, // d = a != 0 ? b : c
        Abs,
        Floor,
        Ceil,
        Round,
        Trunc,
        Sqrt,
        Sign,
        CopySign,
        Min,
        Max,
        Clamp,
        Lerp,
        InverseLerp,
        Hermite,
        // Operations evaluated through scalar library calls on every backend.
        Sin,
        Cos,
        Asin,
        Acos,
        Atan,
        Atan2,
        Exp,
        Ln,
        Pow,
        Mod,
        LerpRotate,
        MinAngle,
        Sinh,
        Cosh,
        Tanh,
        Ease, // aux = ease id
        Random,
        RandomInteger,
        DieRoll,
        DieRollInteger,
        LoopCount, // d = clamp(trunc(a), 0, maxLoop)
        Tick,      // consume one iteration of the evaluation budget
        Jmp,       // goto a
        Jz,        // if b == 0 goto a
        Jnz,       // if b != 0 goto a
        Ret,       // return a
        Count
    };

    struct Insn {
        Op op;
        uint8_t aux = 0;
        uint16_t d = 0, a = 0, b = 0, c = 0;
    };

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
    int OperandCount(Op op);
    const char* OpName(Op op);

    struct QuerySite {
        Symbol id = NoSymbol;
        QueryCode code = QueryCode::Unknown;
        uint8_t argc = 0;
    };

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
            uint16_t flag; // register that is non-zero when written (scalar); unused for batch
        };
        std::vector<Output> outputs;
        uint16_t inputs = 0;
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

    struct Compiled {
        Ast ast;
        bool ok = true;
        std::string error;
        std::string canonical;
        uint64_t hash = 0;
        Traits traits;
        bool constant = false;
        double constantValue = 0;
        CompileOptions options;
        std::unique_ptr<Program> scalar;
        std::unique_ptr<Program> batch;
        std::unique_ptr<KernelProgram> kernel;
        BatchSignature signature;
        bool hasSignature = false;
        bool gpuEligible = false;

        // Adaptive execution state; mutable because compiled expressions are
        // logically immutable and shared between threads.
        mutable std::atomic<uint64_t> batchLanes{0};
        mutable std::once_flag jitOnce;
        mutable std::shared_ptr<JitCode> jit;
        mutable std::atomic<bool> jitReady{false};
        mutable std::atomic<uint32_t> gpuNsPerLaneX1000{0}, cpuNsPerLaneX1000{0};
        // Measured JIT versus SIMD kernel cost; the JIT is kept only if faster.
        mutable std::atomic<uint32_t> jitNsX1000{0}, simdNsX1000{0};
        mutable std::atomic<uint32_t> jitTrials{0};
        mutable std::atomic<int> jitDecision{0}; // 0 measuring, 1 JIT, -1 SIMD

        ~Compiled();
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
