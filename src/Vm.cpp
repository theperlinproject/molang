#include "Bytecode.hpp"
#include "MathOps.hpp"

#include <algorithm>
#include <array>
#include <vector>

namespace molang::detail {
    namespace {
        constexpr size_t kStackRegisters = 64;

        struct ScalarEnv {
            Scope& s;
            const Program& p;
            Random random;
            int64_t budget;
            bool bailout = false;
        };

        // Out-of-line path for library math and random numbers, shared by the
        // scalar VM and the scalar batch runner; common operations are inline.
#if defined(__GNUC__) || defined(__clang__)
        __attribute__((noinline))
#elif defined(_MSC_VER)
        __declspec(noinline)
#endif
        double Arith(const Insn& i, const double* r, const double* K, Random* random) {
            using namespace math;
            const double a = r[i.a];
            switch (i.op) {
            case Op::Move:
                return a;
            case Op::Neg:
                return -a;
            case Op::Not:
                return a != 0 ? 0.0 : 1.0;
            case Op::Bool:
                return a != 0 ? 1.0 : 0.0;
            case Op::Add:
                return a + r[i.b];
            case Op::Sub:
                return a - r[i.b];
            case Op::Mul:
                return a * r[i.b];
            case Op::Div:
                return Div(a, r[i.b]);
            case Op::AddK:
                return a + K[i.b];
            case Op::MulK:
                return a * K[i.b];
            case Op::KSub:
                return K[i.b] - a;
            case Op::DivK:
                return a / K[i.b];
            case Op::MulAdd: {
                const double m = a * r[i.b];
                return m + r[i.c];
            }
            case Op::Lt:
                return a < r[i.b] ? 1.0 : 0.0;
            case Op::Gt:
                return a > r[i.b] ? 1.0 : 0.0;
            case Op::Le:
                return a <= r[i.b] ? 1.0 : 0.0;
            case Op::Ge:
                return a >= r[i.b] ? 1.0 : 0.0;
            case Op::Eq:
                return a == r[i.b] ? 1.0 : 0.0;
            case Op::Ne:
                return a != r[i.b] ? 1.0 : 0.0;
            case Op::And:
                return a != 0 && r[i.b] != 0 ? 1.0 : 0.0;
            case Op::Or:
                return a != 0 || r[i.b] != 0 ? 1.0 : 0.0;
            case Op::Select:
                return a != 0 ? r[i.b] : r[i.c];
            case Op::Abs:
                return std::fabs(a);
            case Op::Floor:
                return std::floor(a);
            case Op::Ceil:
                return std::ceil(a);
            case Op::Round:
                return Round(a);
            case Op::Trunc:
                return std::trunc(a);
            case Op::Sqrt:
                return Sqrt(a);
            case Op::Sign:
                return Sign(a);
            case Op::CopySign:
                return CopySign(a, r[i.b]);
            case Op::Min:
                return Min(a, r[i.b]);
            case Op::Max:
                return Max(a, r[i.b]);
            case Op::Clamp:
                return Clamp(a, r[i.b], r[i.c]);
            case Op::Lerp:
                return Lerp(a, r[i.b], r[i.c]);
            case Op::InverseLerp:
                return InverseLerp(a, r[i.b], r[i.c]);
            case Op::Hermite:
                return Hermite(a);
            case Op::Sin:
                return Sin(a);
            case Op::Cos:
                return Cos(a);
            case Op::Asin:
                return Asin(a);
            case Op::Acos:
                return Acos(a);
            case Op::Atan:
                return Atan(a);
            case Op::Atan2:
                return Atan2(a, r[i.b]);
            case Op::Exp:
                return std::exp(a);
            case Op::Ln:
                return std::log(a);
            case Op::Pow:
                return std::pow(a, r[i.b]);
            case Op::Mod:
                return Mod(a, r[i.b]);
            case Op::LerpRotate:
                return LerpRotate(a, r[i.b], r[i.c]);
            case Op::MinAngle:
                return MinAngle(a);
            case Op::Sinh:
                return std::sinh(a);
            case Op::Cosh:
                return std::cosh(a);
            case Op::Tanh:
                return std::tanh(a);
            case Op::Ease:
                return Ease(i.aux, a, r[i.b], r[i.c]);
            case Op::Random:
                return RandomRange(*random, a, r[i.b]);
            case Op::RandomInteger:
                return RandomInteger(*random, a, r[i.b]);
            case Op::DieRoll:
                return DieRoll(*random, a, r[i.b], r[i.c]);
            case Op::DieRollInteger:
                return DieRollInteger(*random, a, r[i.b], r[i.c]);
            default:
                return 0;
            }
        }

// Inline operations common to every interpreter loop.
#define MOLANG_FAST_OPS(r, K)                                                                                      \
    case Op::Move:                                                                                                 \
        r[i.d] = r[i.a];                                                                                           \
        break;                                                                                                     \
    case Op::Neg:                                                                                                  \
        r[i.d] = -r[i.a];                                                                                          \
        break;                                                                                                     \
    case Op::Not:                                                                                                  \
        r[i.d] = r[i.a] != 0 ? 0.0 : 1.0;                                                                          \
        break;                                                                                                     \
    case Op::Bool:                                                                                                 \
        r[i.d] = r[i.a] != 0 ? 1.0 : 0.0;                                                                          \
        break;                                                                                                     \
    case Op::Add:                                                                                                  \
        r[i.d] = r[i.a] + r[i.b];                                                                                  \
        break;                                                                                                     \
    case Op::Sub:                                                                                                  \
        r[i.d] = r[i.a] - r[i.b];                                                                                  \
        break;                                                                                                     \
    case Op::Mul:                                                                                                  \
        r[i.d] = r[i.a] * r[i.b];                                                                                  \
        break;                                                                                                     \
    case Op::Div:                                                                                                  \
        r[i.d] = r[i.b] != 0 ? r[i.a] / r[i.b] : 0.0;                                                              \
        break;                                                                                                     \
    case Op::AddK:                                                                                                 \
        r[i.d] = r[i.a] + K[i.b];                                                                                  \
        break;                                                                                                     \
    case Op::MulK:                                                                                                 \
        r[i.d] = r[i.a] * K[i.b];                                                                                  \
        break;                                                                                                     \
    case Op::KSub:                                                                                                 \
        r[i.d] = K[i.b] - r[i.a];                                                                                  \
        break;                                                                                                     \
    case Op::DivK:                                                                                                 \
        r[i.d] = r[i.a] / K[i.b];                                                                                  \
        break;                                                                                                     \
    case Op::MulAdd: {                                                                                             \
        const double m = r[i.a] * r[i.b];                                                                          \
        r[i.d] = m + r[i.c];                                                                                       \
        break;                                                                                                     \
    }                                                                                                              \
    case Op::Lt:                                                                                                   \
        r[i.d] = r[i.a] < r[i.b] ? 1.0 : 0.0;                                                                      \
        break;                                                                                                     \
    case Op::Gt:                                                                                                   \
        r[i.d] = r[i.a] > r[i.b] ? 1.0 : 0.0;                                                                      \
        break;                                                                                                     \
    case Op::Le:                                                                                                   \
        r[i.d] = r[i.a] <= r[i.b] ? 1.0 : 0.0;                                                                     \
        break;                                                                                                     \
    case Op::Ge:                                                                                                   \
        r[i.d] = r[i.a] >= r[i.b] ? 1.0 : 0.0;                                                                     \
        break;                                                                                                     \
    case Op::Eq:                                                                                                   \
        r[i.d] = r[i.a] == r[i.b] ? 1.0 : 0.0;                                                                     \
        break;                                                                                                     \
    case Op::Ne:                                                                                                   \
        r[i.d] = r[i.a] != r[i.b] ? 1.0 : 0.0;                                                                     \
        break;                                                                                                     \
    case Op::And:                                                                                                  \
        r[i.d] = r[i.a] != 0 && r[i.b] != 0 ? 1.0 : 0.0;                                                           \
        break;                                                                                                     \
    case Op::Or:                                                                                                   \
        r[i.d] = r[i.a] != 0 || r[i.b] != 0 ? 1.0 : 0.0;                                                           \
        break;                                                                                                     \
    case Op::Select:                                                                                               \
        r[i.d] = r[i.a] != 0 ? r[i.b] : r[i.c];                                                                    \
        break;                                                                                                     \
    case Op::Abs:                                                                                                  \
        r[i.d] = std::fabs(r[i.a]);                                                                                \
        break;                                                                                                     \
    case Op::Min:                                                                                                  \
        r[i.d] = std::min(r[i.a], r[i.b]);                                                                         \
        break;                                                                                                     \
    case Op::Max:                                                                                                  \
        r[i.d] = std::max(r[i.a], r[i.b]);                                                                         \
        break;                                                                                                     \
    case Op::Clamp:                                                                                                \
        r[i.d] = std::min(std::max(r[i.a], r[i.b]), r[i.c]);                                                       \
        break;                                                                                                     \
    case Op::Lerp:                                                                                                 \
        r[i.d] = r[i.a] + (r[i.b] - r[i.a]) * r[i.c];                                                              \
        break;

        double LoopCount(double v, int maxLoop) {
            return static_cast<double>(std::clamp<int64_t>(math::ToInt(v), 0, maxLoop));
        }

        Status Execute(const Program& p, Scope& s, double* r, double& result) {
            const double* K = p.constants.data();
            const Insn* code = p.code.data();
            Random random;
            if (p.random)
                random = s.random;
            int64_t budget = p.budget;
            size_t pc = 0;
            while (true) {
                const Insn& i = code[pc++];
                switch (i.op) {
                case Op::Const:
                    r[i.d] = K[i.a];
                    break;
                case Op::Var: {
                    const Value* v = s.FindVariable(p.variables[i.a]);
                    if (!v) {
                        r[i.d] = 0;
                    } else if (v->IsNumber()) {
                        r[i.d] = v->n;
                    } else {
                        return Status::Bailout;
                    }
                    break;
                }
                case Op::VarExists:
                    r[i.d] = s.FindVariable(p.variables[i.a]) ? 1.0 : 0.0;
                    break;
                case Op::Context:
                case Op::ContextExists: {
                    Value out;
                    const bool found = s.host && s.host->Context(SymbolName(p.contexts[i.a]), out);
                    if (i.op == Op::ContextExists) {
                        r[i.d] = found ? 1.0 : 0.0;
                        break;
                    }
                    if (found && !out.IsNumber())
                        return Status::Bailout;
                    r[i.d] = found ? out.n : 0.0;
                    break;
                }
                case Op::Query: {
                    const QuerySite& q = p.queries[i.a];
                    if (!s.host) {
                        r[i.d] = 0;
                        break;
                    }
                    const bool cache = s.cacheQueries && q.argc == 0 && !s.host->Volatile(SymbolName(q.id));
                    if (cache)
                        if (const Value* v = s.queryCache.Find(q.id)) {
                            if (!v->IsNumber())
                                return Status::Bailout;
                            r[i.d] = v->n;
                            break;
                        }
                    if (q.literal) {
                        Value out;
                        if (!s.host->QueryById(q.id, q.code, *q.literal, out)) {
                            r[i.d] = 0;
                            break;
                        }
                        if (!out.IsNumber())
                            return Status::Bailout;
                        r[i.d] = out.n;
                        break;
                    }
                    double out = 0;
                    switch (s.host->QueryNumber(q.id, q.code, std::span<const double>(r + i.b, q.argc), out)) {
                    case Host::Status::Missing:
                        out = 0;
                        [[fallthrough]];
                    case Host::Status::Number:
                        if (cache)
                            s.queryCache.Store(q.id, Value::Num(out));
                        r[i.d] = out;
                        break;
                    case Host::Status::Other:
                        return Status::Bailout;
                    }
                    break;
                }
                case Op::This:
                    r[i.d] = s.thisValue;
                    break;
                case Op::StateTime:
                    r[i.d] = s.stateTime;
                    break;
                case Op::KeyFrameLerpTime:
                    r[i.d] = s.keyFrameLerpTime;
                    break;
                case Op::LoopCount:
                    r[i.d] = LoopCount(r[i.a], p.maxLoop);
                    break;
                case Op::Tick:
                    if (--budget < 0) {
                        result = 0;
                        goto commit;
                    }
                    break;
                case Op::Jmp:
                    pc = i.a;
                    break;
                case Op::Jz:
                    if (r[i.b] == 0)
                        pc = i.a;
                    break;
                case Op::Jnz:
                    if (r[i.b] != 0)
                        pc = i.a;
                    break;
                case Op::Ret:
                    result = r[i.a];
                    goto commit;
                case Op::Input:
                    r[i.d] = 0;
                    break;
                    MOLANG_FAST_OPS(r, K)
                default:
                    r[i.d] = Arith(i, r, K, &random);
                    break;
                }
            }
        commit:
            for (const auto& o : p.outputs)
                if (r[o.flag] != 0)
                    s.variables.SetNumber(o.id, r[o.reg]);
            if (p.random)
                s.random = random;
            return Status::Ok;
        }
    }

    Status RunScalar(const Program& p, Scope& scope, double& result) {
        if (p.registers <= kStackRegisters) {
            std::array<double, kStackRegisters> r;
            return Execute(p, scope, r.data(), result);
        }
        std::vector<double> r(p.registers);
        return Execute(p, scope, r.data(), result);
    }

    void RunBatchScalar(const Program& p, const BatchColumns& columns, std::span<double> result, size_t begin,
                        size_t end) {
        thread_local std::vector<double> storage;
        if (storage.size() < p.registers)
            storage.resize(p.registers);
        double* r = storage.data();
        const double* K = p.constants.data();
        const Insn* code = p.code.data();
        for (size_t lane = begin; lane < end; ++lane) {
            int64_t budget = p.budget;
            size_t pc = 0;
            double value = 0;
            while (true) {
                const Insn& i = code[pc++];
                switch (i.op) {
                case Op::Const:
                    r[i.d] = K[i.a];
                    continue;
                case Op::Input:
                    r[i.d] = columns.inputs[i.a][lane];
                    continue;
                case Op::LoopCount:
                    r[i.d] = LoopCount(r[i.a], p.maxLoop);
                    continue;
                case Op::Tick:
                    if (--budget < 0) {
                        value = 0;
                        goto done;
                    }
                    continue;
                case Op::Jmp:
                    pc = i.a;
                    continue;
                case Op::Jz:
                    if (r[i.b] == 0)
                        pc = i.a;
                    continue;
                case Op::Jnz:
                    if (r[i.b] != 0)
                        pc = i.a;
                    continue;
                case Op::Ret:
                    value = r[i.a];
                    goto done;
                    MOLANG_FAST_OPS(r, K)
                default:
                    r[i.d] = Arith(i, r, K, nullptr);
                    break;
                }
                continue;
            done:
                break;
            }
            result[lane] = value;
            for (size_t o = 0; o < p.outputs.size(); ++o)
                columns.outputs[o][lane] = r[p.outputs[o].reg];
        }
    }
}
