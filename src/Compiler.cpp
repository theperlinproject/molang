#include "Bytecode.hpp"
#include "BedrockMath.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <unordered_map>

namespace molang::detail {
    namespace {
        // ---------------------------------------------------------------
        // Constant evaluation of math functions (shared with folding).
        bool MathIsRandom(MathFn fn) {
            return fn == MathFn::Random || fn == MathFn::RandomInteger || fn == MathFn::DieRoll ||
                   fn == MathFn::DieRollInteger;
        }

        double EvalMath(MathFn fn, uint8_t ease, const double* a) {
            using namespace math;
            switch (fn) {
            case MathFn::Abs:
                return std::fabs(a[0]);
            case MathFn::Acos:
                return Acos(a[0]);
            case MathFn::Asin:
                return Asin(a[0]);
            case MathFn::Atan:
                return Atan(a[0]);
            case MathFn::Atan2:
                return Atan2(a[0], a[1]);
            case MathFn::Ceil:
                return std::ceil(a[0]);
            case MathFn::Clamp:
                return Clamp(a[0], a[1], a[2]);
            case MathFn::CopySign:
                return CopySign(a[0], a[1]);
            case MathFn::Cos:
                return Cos(a[0]);
            case MathFn::Cosh:
                return std::cosh(a[0]);
            case MathFn::Exp:
                return std::exp(a[0]);
            case MathFn::Floor:
                return std::floor(a[0]);
            case MathFn::HermiteBlend:
                return Hermite(a[0]);
            case MathFn::InverseLerp:
                return InverseLerp(a[0], a[1], a[2]);
            case MathFn::Lerp:
                return Lerp(a[0], a[1], a[2]);
            case MathFn::LerpRotate:
                return LerpRotate(a[0], a[1], a[2]);
            case MathFn::Ln:
                return std::log(a[0]);
            case MathFn::Max:
                return Max(a[0], a[1]);
            case MathFn::Min:
                return Min(a[0], a[1]);
            case MathFn::MinAngle:
                return MinAngle(a[0]);
            case MathFn::Mod:
                return Mod(a[0], a[1]);
            case MathFn::Pi:
                return kPi;
            case MathFn::Pow:
                return std::pow(a[0], a[1]);
            case MathFn::Round:
                return Round(a[0]);
            case MathFn::Sign:
                return Sign(a[0]);
            case MathFn::Sin:
                return Sin(a[0]);
            case MathFn::Sinh:
                return std::sinh(a[0]);
            case MathFn::Sqrt:
                return Sqrt(a[0]);
            case MathFn::Tanh:
                return std::tanh(a[0]);
            case MathFn::Trunc:
                return std::trunc(a[0]);
            case MathFn::Ease:
                return Ease(ease, a[0], a[1], a[2]);
            default:
                return 0;
            }
        }

        double EvalBinary(BinaryOp op, double l, double r, bool narrow) {
            switch (op) {
            case BinaryOp::Add:
                return l + r;
            case BinaryOp::Sub:
                return l - r;
            case BinaryOp::Mul:
                return l * r;
            case BinaryOp::Div:
                return narrow ? bedrock::Divide(l, r) : math::Div(l, r);
            case BinaryOp::Lt:
                return l < r ? 1.0 : 0.0;
            case BinaryOp::Gt:
                return l > r ? 1.0 : 0.0;
            case BinaryOp::Le:
                return l <= r ? 1.0 : 0.0;
            case BinaryOp::Ge:
                return l >= r ? 1.0 : 0.0;
            case BinaryOp::Eq:
                return l == r ? 1.0 : 0.0;
            case BinaryOp::Ne:
                return l != r ? 1.0 : 0.0;
            }
            return 0;
        }

        // ---------------------------------------------------------------
        // AST analysis and folding

        class Analyzer {
        public:
            Analyzer(Ast& ast, bool narrow) : ast(ast), narrow(narrow) {}

            bool Effects(NodeId id) const {
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Assign:
                case NodeKind::Return:
                case NodeKind::Break:
                case NodeKind::Continue:
                case NodeKind::Query:
                case NodeKind::Context:
                case NodeKind::Arrow:
                case NodeKind::ForEach:
                    return true;
                case NodeKind::Math:
                    if (MathIsRandom(static_cast<MathFn>(n.op)))
                        return true;
                    break;
                default:
                    break;
                }
                for (uint32_t i = 0; i < n.count; ++i)
                    if (Effects(ast.Kid(n, i)))
                        return true;
                return false;
            }

            static bool Terminates(const Node& n) {
                return n.kind == NodeKind::Return || n.kind == NodeKind::Break || n.kind == NodeKind::Continue;
            }

            void Replace(NodeId id, NodeId with) {
                if (id != with)
                    ast.nodes[id] = ast.nodes[with];
            }

            void MakeNumber(NodeId id, double v) {
                Node n;
                n.kind = NodeKind::Number;
                n.number = narrow ? math::Binary32(v) : v;
                ast.nodes[id] = n;
            }

            void Fold(NodeId id, bool valueUsed) {
                Node n = ast[id];
                const bool loop = n.kind == NodeKind::Loop || n.kind == NodeKind::ForEach;
                loopDepth += loop;
                const bool childrenValued = n.kind != NodeKind::Block || valueUsed;
                for (uint32_t i = 0; i < n.count; ++i) {
                    // Statements inside blocks do not produce values; neither do loop bodies.
                    bool used = true;
                    if (n.kind == NodeKind::Block)
                        used = childrenValued && n.count == 1 && !ast.complex;
                    if ((n.kind == NodeKind::Loop && i == 1) || (n.kind == NodeKind::ForEach && i == 2))
                        used = false;
                    Fold(ast.Kid(n, i), used);
                }
                loopDepth -= loop;
                n = ast[id];
                const auto num = [&](uint32_t i) -> const Node& { return ast[ast.Kid(n, i)]; };
                const auto isNum = [&](uint32_t i) { return i < n.count && num(i).kind == NodeKind::Number; };
                switch (n.kind) {
                case NodeKind::Binary:
                    if (isNum(0) && isNum(1))
                        MakeNumber(id, EvalBinary(static_cast<BinaryOp>(n.op), num(0).number, num(1).number, narrow));
                    break;
                case NodeKind::Unary:
                    if (isNum(0)) {
                        const double v = num(0).number;
                        MakeNumber(id, static_cast<UnaryOp>(n.op) == UnaryOp::Neg ? -v : (v != 0 ? 0.0 : 1.0));
                    }
                    break;
                case NodeKind::Math: {
                    const auto fn = static_cast<MathFn>(n.op);
                    if (MathIsRandom(fn))
                        break;
                    double args[4] = {0, 0, 0, 0};
                    bool all = true;
                    for (uint32_t i = 0; i < n.count; ++i) {
                        if (!isNum(i)) {
                            all = false;
                            break;
                        }
                        if (i < 4)
                            args[i] = num(i).number;
                    }
                    if (all)
                        MakeNumber(id, narrow ? bedrock::Eval(bedrock::Describe(fn).op, n.aux, args[0], args[1], args[2])
                                              : EvalMath(fn, n.aux, args));
                    break;
                }
                case NodeKind::And:
                    if (isNum(0) && num(0).number == 0)
                        MakeNumber(id, 0);
                    else if (isNum(0) && isNum(1))
                        MakeNumber(id, num(1).number != 0 ? 1.0 : 0.0);
                    break;
                case NodeKind::Or:
                    if (isNum(0) && num(0).number != 0)
                        MakeNumber(id, 1);
                    else if (isNum(0) && isNum(1))
                        MakeNumber(id, num(1).number != 0 ? 1.0 : 0.0);
                    break;
                case NodeKind::Ternary:
                    if (isNum(0))
                        Replace(id, ast.Kid(n, num(0).number != 0 ? 1 : 2));
                    break;
                case NodeKind::Conditional:
                    if (isNum(0)) {
                        if (num(0).number != 0)
                            Replace(id, ast.Kid(n, 1));
                        else
                            MakeNumber(id, 0);
                    }
                    break;
                case NodeKind::Coalesce:
                    if (isNum(0) || num(0).kind == NodeKind::String)
                        Replace(id, ast.Kid(n, 0));
                    break;
                case NodeKind::Loop:
                    if (isNum(0) && math::ToInt(num(0).number) <= 0)
                        MakeNumber(id, 0);
                    break;
                case NodeKind::Block: {
                    std::vector<NodeId> kept;
                    bool changed = false;
                    for (uint32_t i = 0; i < n.count; ++i) {
                        const NodeId k = ast.Kid(n, i);
                        const bool keepValue = valueUsed && n.count == 1 && !ast.complex;
                        if (!keepValue && !Effects(k) && ast[k].kind != NodeKind::Loop) {
                            changed = true;
                            continue;
                        }
                        kept.push_back(k);
                        // break and continue outside a loop have no effect.
                        if (ast[k].kind == NodeKind::Return || (loopDepth > 0 && Terminates(ast[k]))) {
                            changed |= i + 1 < n.count;
                            break;
                        }
                    }
                    if (changed) {
                        Node b = n;
                        b.first = static_cast<uint32_t>(ast.kids.size());
                        b.count = static_cast<uint32_t>(kept.size());
                        ast.kids.insert(ast.kids.end(), kept.begin(), kept.end());
                        ast.nodes[id] = b;
                    }
                    break;
                }
                default:
                    break;
                }
            }

            void Collect(NodeId id, Traits& t) const {
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Variable:
                    t.readsVariables = true;
                    break;
                case NodeKind::Query:
                    t.readsQueries = true;
                    if (n.symbol == StateTimeSymbol() || n.symbol == KeyFrameLerpSymbol())
                        t.readsAnimationState = true;
                    break;
                case NodeKind::Context:
                    t.readsContext = true;
                    break;
                case NodeKind::This:
                    t.readsAnimationState = true;
                    break;
                case NodeKind::String:
                case NodeKind::Resource:
                    t.strings = true;
                    break;
                case NodeKind::ArrayIndex:
                    t.readsArrays = true;
                    break;
                case NodeKind::Arrow:
                case NodeKind::ForEach:
                    t.entityAccess = true;
                    break;
                case NodeKind::Loop:
                    t.loops = true;
                    break;
                case NodeKind::Math:
                    if (MathIsRandom(static_cast<MathFn>(n.op)))
                        t.random = true;
                    break;
                case NodeKind::Assign: {
                    NodeId target = ast.Kid(n, 0);
                    while (ast[target].kind == NodeKind::Member)
                        target = ast.Kid(ast[target], 0);
                    if (ast[target].kind == NodeKind::Variable || ast[target].kind == NodeKind::Arrow)
                        t.writesVariables = true;
                    break;
                }
                default:
                    break;
                }
                if (n.kind == NodeKind::ForEach)
                    t.loops = true;
                for (uint32_t i = 0; i < n.count; ++i)
                    Collect(ast.Kid(n, i), t);
            }

        private:
            Ast& ast;
            bool narrow;
            int loopDepth = 0;
        };

        // ---------------------------------------------------------------
        // Bytecode emission

        constexpr uint16_t kNone = 0xffff;

        struct Operand {
            uint16_t reg = kNone;
            bool owned = false;
            bool isConst = false;
            double value = 0;
        };

        class Emitter {
        public:
            Emitter(const Ast& ast, Program& p, bool batch, const CompileOptions& options, BatchSignature* signature)
                : ast(ast), p(p), batch(batch), signature(signature) {
                p.maxLoop = std::max(0, options.maxLoopIterations);
                p.budget = options.maxTotalIterations;
                p.narrow = options.bedrockNumbers;
            }

            bool Run() {
                Prepass(ast.root, false);
                if (failed)
                    return false;
                retReg = NewReg();
                Entry();
                const Node& root = ast[ast.root];
                const bool simpleValue = !ast.complex && root.count == 1 && ValueNode(ast.Kid(root, 0));
                if (simpleValue) {
                    const auto value = Emit(ast.Kid(root, 0));
                    // A nested return jumps to the common result register.
                    if (returns.empty() && !value.isConst)
                        retReg = value.reg;
                    else
                        Store(retReg, value);
                } else {
                    bool terminalReturn = false;
                    for (uint32_t i = 0; i < root.count && !failed; ++i) {
                        const NodeId id = ast.Kid(root, i);
                        // Fall through to Ret without an unreachable implicit zero.
                        if (i + 1 == root.count && ast[id].kind == NodeKind::Return) {
                            Store(retReg, Emit(ast.Kid(ast[id], 0)));
                            terminalReturn = true;
                        } else {
                            Statement(id);
                        }
                    }
                    if (!terminalReturn)
                        EmitConst(retReg, 0);
                }
                const uint16_t exit = Here();
                for (const size_t j : returns)
                    p.code[j].a = exit;
                Insn ret{Op::Ret};
                ret.a = retReg;
                p.code.push_back(ret);
                if (failed || nextReg >= kNone - 1)
                    return false;
                p.registers = nextReg;
                for (const auto& [sym, v] : vars)
                    if (v.written)
                        p.outputs.push_back({sym, v.reg, v.flag, v.input});
                return true;
            }

        private:
            bool ValueNode(NodeId id) const {
                switch (ast[id].kind) {
                case NodeKind::Assign:
                case NodeKind::Return:
                case NodeKind::Loop:
                case NodeKind::ForEach:
                case NodeKind::Break:
                case NodeKind::Continue:
                    return false;
                default:
                    return true;
                }
            }

            struct VarInfo {
                uint16_t reg = kNone;
                uint16_t exists = kNone;
                uint16_t flag = kNone;
                uint16_t input = 0;
                bool read = false;
                bool written = false;
                bool coalesced = false;
            };

            uint16_t NewReg() {
                if (!freeRegs.empty()) {
                    const uint16_t r = freeRegs.back();
                    freeRegs.pop_back();
                    return r;
                }
                if (nextReg >= kNone - 2) {
                    failed = true;
                    return 0;
                }
                return nextReg++;
            }

            void Free(const Operand& o) {
                if (o.owned && o.reg != kNone)
                    freeRegs.push_back(o.reg);
            }

            uint16_t Konst(double v) {
                for (size_t i = 0; i < p.constants.size(); ++i)
                    if (std::memcmp(&p.constants[i], &v, sizeof v) == 0)
                        return static_cast<uint16_t>(i);
                if (p.constants.size() >= kNone - 1) {
                    failed = true;
                    return 0;
                }
                p.constants.push_back(v);
                return static_cast<uint16_t>(p.constants.size() - 1);
            }

            uint16_t Here() const {
                return static_cast<uint16_t>(p.code.size());
            }

            void Push(Op op, uint16_t d, uint16_t a = 0, uint16_t b = 0, uint16_t c = 0, uint8_t aux = 0) {
                if (p.code.size() >= kNone - 1) {
                    failed = true;
                    return;
                }
                Insn i{op};
                i.d = d;
                i.a = a;
                i.b = b;
                i.c = c;
                i.aux = aux;
                p.code.push_back(i);
            }

            void EmitConst(uint16_t d, double v) {
                Push(Op::Const, d, Konst(v));
            }

            uint16_t Reg(Operand& o) {
                if (o.isConst) {
                    const uint16_t r = NewReg();
                    EmitConst(r, o.value);
                    o = {r, true, false, 0};
                }
                return o.reg;
            }

            // Writes o into register d, retargeting the instruction that produced o when possible.
            void Store(uint16_t d, Operand o) {
                if (o.isConst) {
                    EmitConst(d, o.value);
                    return;
                }
                if (o.owned && !p.code.empty() && p.code.back().d == o.reg && !IsJump(p.code.back().op) &&
                    p.code.back().op != Op::Ret && Here() > lastLabel) {
                    p.code.back().d = d;
                    Free(o);
                    return;
                }
                if (o.reg != d)
                    Push(Op::Move, d, o.reg);
                Free(o);
            }

            uint16_t Label() {
                lastLabel = Here();
                return lastLabel;
            }

            int SignatureInput(BatchInput::Kind kind, Symbol id, std::vector<double> args = {}) {
                for (size_t i = 0; i < signature->inputs.size(); ++i) {
                    const auto& in = signature->inputs[i];
                    if (in.kind == kind && in.id == id && in.args == args)
                        return static_cast<int>(i);
                }
                const auto code = kind == BatchInput::Kind::Query ? ResolveQuery(SymbolName(id)) : QueryCode::Unknown;
                signature->inputs.push_back({kind, id, std::move(args), code});
                return static_cast<int>(signature->inputs.size() - 1);
            }

            // Whether a query only takes literals and one of them is a string.
            bool TextArgs(const Node& n) const {
                return n.literalArgs && std::ranges::any_of(ast.literalArgs[n.literalArgs - 1], &Value::isString);
            }

            void Prepass(NodeId id, bool coalesceLhs) {
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Loop:
                    ++loopCount;
                    break;
                case NodeKind::String:
                case NodeKind::Resource:
                case NodeKind::ArrayIndex:
                case NodeKind::Member:
                case NodeKind::Arrow:
                case NodeKind::ForEach:
                    failed = true;
                    return;
                case NodeKind::Variable: {
                    auto& v = vars[n.symbol];
                    v.read = true;
                    if (coalesceLhs) {
                        v.coalesced = true;
                        if (batch)
                            failed = true;
                    }
                    break;
                }
                case NodeKind::Temp:
                    temps[n.symbol];
                    if (coalesceLhs) {
                        temps[n.symbol].coalesced = true;
                        if (batch)
                            failed = true;
                    }
                    break;
                case NodeKind::Context:
                    if (coalesceLhs && batch)
                        failed = true;
                    break;
                case NodeKind::Math:
                    if (batch && MathIsRandom(static_cast<MathFn>(n.op)))
                        failed = true;
                    break;
                case NodeKind::Query:
                    if (Builtin(n.query)) {
                        failed = true;
                        return;
                    }
                    if (!batch && TextArgs(n))
                        return;
                    if (batch)
                        for (uint32_t i = 0; i < n.count; ++i)
                            if (ast[ast.Kid(n, i)].kind != NodeKind::Number)
                                failed = true;
                    break;
                case NodeKind::Assign: {
                    const Node& target = ast[ast.Kid(n, 0)];
                    if (target.kind == NodeKind::Variable) {
                        auto& v = vars[target.symbol];
                        v.written = true;
                        if (batch)
                            v.read = true;
                    } else if (target.kind == NodeKind::Temp) {
                        temps[target.symbol];
                    } else {
                        failed = true;
                        return;
                    }
                    Prepass(ast.Kid(n, 1), false);
                    return;
                }
                case NodeKind::Coalesce:
                    Prepass(ast.Kid(n, 0), true);
                    Prepass(ast.Kid(n, 1), false);
                    return;
                default:
                    break;
                }
                for (uint32_t i = 0; i < n.count; ++i)
                    Prepass(ast.Kid(n, i), false);
            }

            void Entry() {
                for (auto& [sym, v] : vars) {
                    v.reg = NewReg();
                    if (batch) {
                        v.input = static_cast<uint16_t>(SignatureInput(BatchInput::Kind::Variable, sym));
                        Push(Op::Input, v.reg, v.input);
                        if (p.narrow && v.written) {
                            v.flag = NewReg();
                            EmitConst(v.flag, 0);
                        }
                        continue;
                    }
                    const uint16_t index = VariableIndex(sym);
                    if (v.read)
                        Push(Op::Var, v.reg, index);
                    else
                        EmitConst(v.reg, 0);
                    if (v.coalesced) {
                        v.exists = NewReg();
                        Push(Op::VarExists, v.exists, index);
                    }
                    if (v.written) {
                        v.flag = NewReg();
                        EmitConst(v.flag, 0);
                    }
                }
                for (auto& [sym, t] : temps) {
                    (void)sym;
                    t.reg = NewReg();
                    EmitConst(t.reg, 0);
                    if (t.coalesced) {
                        t.exists = NewReg();
                        EmitConst(t.exists, 0);
                    }
                }
            }

            uint16_t VariableIndex(Symbol s) {
                for (size_t i = 0; i < p.variables.size(); ++i)
                    if (p.variables[i] == s)
                        return static_cast<uint16_t>(i);
                p.variables.push_back(s);
                return static_cast<uint16_t>(p.variables.size() - 1);
            }

            uint16_t ContextIndex(Symbol s) {
                for (size_t i = 0; i < p.contexts.size(); ++i)
                    if (p.contexts[i] == s)
                        return static_cast<uint16_t>(i);
                p.contexts.push_back(s);
                return static_cast<uint16_t>(p.contexts.size() - 1);
            }

            VarInfo& Temp(Symbol s) {
                return temps[s];
            }

            // Whether evaluating node may change registers already holding values.
            bool Assigns(NodeId id) const {
                const Node& n = ast[id];
                if (n.kind == NodeKind::Assign || n.kind == NodeKind::Loop || n.kind == NodeKind::Return)
                    return true;
                for (uint32_t i = 0; i < n.count; ++i)
                    if (Assigns(ast.Kid(n, i)))
                        return true;
                return false;
            }

            // Side-effect free in this mode: may be evaluated speculatively.
            bool Speculatable(NodeId id) const {
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Assign:
                case NodeKind::Return:
                case NodeKind::Break:
                case NodeKind::Continue:
                case NodeKind::Loop:
                case NodeKind::ForEach:
                case NodeKind::Block:
                    return false;
                case NodeKind::Query:
                case NodeKind::Context:
                    if (!batch)
                        return false;
                    break;
                case NodeKind::Math:
                    if (MathIsRandom(static_cast<MathFn>(n.op)))
                        return false;
                    break;
                default:
                    break;
                }
                for (uint32_t i = 0; i < n.count; ++i)
                    if (!Speculatable(ast.Kid(n, i)))
                        return false;
                return true;
            }

            size_t Size(NodeId id) const {
                const Node& n = ast[id];
                size_t s = 1;
                for (uint32_t i = 0; i < n.count; ++i)
                    s += Size(ast.Kid(n, i));
                return s;
            }

            bool SelectOk(NodeId a, NodeId b) const {
                if (!Speculatable(a) || (b != NoNode && !Speculatable(b)))
                    return false;
                // Scalar code only speculates small branches; batch code always if-converts.
                return batch || Size(a) + (b == NoNode ? 0 : Size(b)) <= 12;
            }

            Operand Owned(uint16_t r) {
                return {r, true, false, 0};
            }

            Operand Protect(Operand o, NodeId later) {
                if (!o.owned && !o.isConst && Assigns(later)) {
                    const uint16_t r = NewReg();
                    Push(Op::Move, r, o.reg);
                    return Owned(r);
                }
                return o;
            }

            Operand Emit(NodeId id) {
                if (failed)
                    return {0, false, true, 0};
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Number:
                    return {kNone, false, true, n.number};
                case NodeKind::Variable:
                    return {vars[n.symbol].reg, false, false, 0};
                case NodeKind::Temp:
                    return {Temp(n.symbol).reg, false, false, 0};
                case NodeKind::Context: {
                    const uint16_t r = NewReg();
                    if (n.symbol == StateTimeSymbol())
                        Push(batch ? Op::Input : Op::StateTime, r,
                             batch ? static_cast<uint16_t>(SignatureInput(BatchInput::Kind::StateTime, NoSymbol))
                                   : uint16_t{0});
                    else if (batch)
                        Push(Op::Input, r, static_cast<uint16_t>(SignatureInput(BatchInput::Kind::Context, n.symbol)));
                    else
                        Push(Op::Context, r, ContextIndex(n.symbol));
                    return Owned(r);
                }
                case NodeKind::This: {
                    const uint16_t r = NewReg();
                    if (batch)
                        Push(Op::Input, r, static_cast<uint16_t>(SignatureInput(BatchInput::Kind::This, NoSymbol)));
                    else
                        Push(Op::This, r);
                    return Owned(r);
                }
                case NodeKind::Query:
                    return EmitQuery(n);
                case NodeKind::Unknown:
                    return {kNone, false, true, 0};
                case NodeKind::Unary: {
                    Operand v = Emit(ast.Kid(n, 0));
                    const uint16_t x = Reg(v);
                    Free(v);
                    const uint16_t r = NewReg();
                    Push(static_cast<UnaryOp>(n.op) == UnaryOp::Neg ? Op::Neg : Op::Not, r, x);
                    return Owned(r);
                }
                case NodeKind::Binary:
                    return EmitBinary(n);
                case NodeKind::Math:
                    return EmitMath(n);
                case NodeKind::And:
                case NodeKind::Or:
                    return EmitLogical(n);
                case NodeKind::Ternary:
                case NodeKind::Conditional:
                    return EmitConditional(n);
                case NodeKind::Coalesce:
                    return EmitCoalesce(n);
                case NodeKind::Block: {
                    for (uint32_t i = 0; i < n.count && !failed; ++i)
                        Statement(ast.Kid(n, i));
                    return {kNone, false, true, 0};
                }
                case NodeKind::Assign:
                case NodeKind::Return:
                case NodeKind::Loop:
                case NodeKind::Break:
                case NodeKind::Continue:
                    Statement(id);
                    return {kNone, false, true, 0};
                default:
                    failed = true;
                    return {kNone, false, true, 0};
                }
            }

            Operand EmitQuery(const Node& n) {
                const uint16_t r = NewReg();
                if (n.symbol == StateTimeSymbol() && n.count == 0) {
                    if (batch)
                        Push(Op::Input, r, static_cast<uint16_t>(SignatureInput(BatchInput::Kind::StateTime, NoSymbol)));
                    else
                        Push(Op::StateTime, r);
                    return Owned(r);
                }
                if (n.symbol == KeyFrameLerpSymbol() && n.count == 0) {
                    if (batch)
                        Push(Op::Input, r,
                             static_cast<uint16_t>(SignatureInput(BatchInput::Kind::KeyFrameLerpTime, NoSymbol)));
                    else
                        Push(Op::KeyFrameLerpTime, r);
                    return Owned(r);
                }
                if (batch) {
                    std::vector<double> args;
                    for (uint32_t i = 0; i < n.count; ++i)
                        args.push_back(ast[ast.Kid(n, i)].number);
                    Push(Op::Input, r, static_cast<uint16_t>(SignatureInput(BatchInput::Kind::Query, n.symbol, args)));
                    return Owned(r);
                }
                if (n.count > 32) {
                    failed = true;
                    return Owned(r);
                }
                if (TextArgs(n)) {
                    Push(Op::Query, r, static_cast<uint16_t>(p.queries.size()));
                    p.queries.push_back({n.symbol, n.query, static_cast<uint8_t>(n.count),
                                         &ast.literalArgs[n.literalArgs - 1]});
                    return Owned(r);
                }
                // Arguments occupy consecutive fresh registers.
                std::vector<Operand> args;
                for (uint32_t i = 0; i < n.count; ++i)
                    args.push_back(Emit(ast.Kid(n, i)));
                const uint16_t base = nextReg;
                for (uint32_t i = 0; i < n.count; ++i) {
                    if (nextReg >= kNone - 2) {
                        failed = true;
                        return Owned(r);
                    }
                    const uint16_t slot = nextReg++;
                    Store(slot, args[i]);
                }
                Push(Op::Query, r, static_cast<uint16_t>(p.queries.size()), base, 0, static_cast<uint8_t>(n.count));
                p.queries.push_back({n.symbol, n.query, static_cast<uint8_t>(n.count), nullptr});
                return Owned(r);
            }

            Operand EmitBinary(const Node& n) {
                const auto op = static_cast<BinaryOp>(n.op);
                const NodeId ln = ast.Kid(n, 0), rn = ast.Kid(n, 1);
                Operand l = Protect(Emit(ln), rn);
                Operand r = Emit(rn);
                const uint16_t d = NewReg();
                // Superinstructions with an immediate operand.
                if (r.isConst && !l.isConst) {
                    switch (op) {
                    case BinaryOp::Add:
                        Push(Op::AddK, d, l.reg, Konst(r.value));
                        Free(l);
                        return Owned(d);
                    case BinaryOp::Sub:
                        Push(Op::AddK, d, l.reg, Konst(-r.value));
                        Free(l);
                        return Owned(d);
                    case BinaryOp::Mul:
                        Push(Op::MulK, d, l.reg, Konst(r.value));
                        Free(l);
                        return Owned(d);
                    case BinaryOp::Div:
                        if (r.value != 0) {
                            Push(Op::DivK, d, l.reg, Konst(r.value));
                            Free(l);
                            return Owned(d);
                        }
                        break;
                    default:
                        break;
                    }
                }
                if (l.isConst && !r.isConst) {
                    switch (op) {
                    case BinaryOp::Add:
                        Push(Op::AddK, d, r.reg, Konst(l.value));
                        Free(r);
                        return Owned(d);
                    case BinaryOp::Mul:
                        Push(Op::MulK, d, r.reg, Konst(l.value));
                        Free(r);
                        return Owned(d);
                    case BinaryOp::Sub:
                        Push(Op::KSub, d, r.reg, Konst(l.value));
                        Free(r);
                        return Owned(d);
                    default:
                        break;
                    }
                }
                const uint16_t a = Reg(l), b = Reg(r);
                Op o = Op::Add;
                switch (op) {
                case BinaryOp::Add:
                    o = Op::Add;
                    break;
                case BinaryOp::Sub:
                    o = Op::Sub;
                    break;
                case BinaryOp::Mul:
                    o = Op::Mul;
                    break;
                case BinaryOp::Div:
                    o = Op::Div;
                    break;
                case BinaryOp::Lt:
                    o = Op::Lt;
                    break;
                case BinaryOp::Gt:
                    o = Op::Gt;
                    break;
                case BinaryOp::Le:
                    o = Op::Le;
                    break;
                case BinaryOp::Ge:
                    o = Op::Ge;
                    break;
                case BinaryOp::Eq:
                    o = Op::Eq;
                    break;
                case BinaryOp::Ne:
                    o = Op::Ne;
                    break;
                }
                // Fuse a*b+c into one instruction with two roundings.
                if (!p.narrow && o == Op::Add && !p.code.empty()) {
                    Insn& last = p.code.back();
                    const bool fresh = Here() > lastLabel;
                    if (fresh && last.op == Op::Mul && l.owned && last.d == a && a != b) {
                        last.op = Op::MulAdd;
                        last.c = b;
                        Free(r);
                        freeRegs.push_back(d);
                        return Owned(a);
                    }
                    if (fresh && last.op == Op::Mul && r.owned && last.d == b && a != b) {
                        last.op = Op::MulAdd;
                        last.c = a;
                        Free(l);
                        freeRegs.push_back(d);
                        return Owned(b);
                    }
                }
                Push(o, d, a, b);
                Free(l);
                Free(r);
                return Owned(d);
            }

            Operand EmitMath(const Node& n) {
                const auto fn = static_cast<MathFn>(n.op);
                std::vector<Operand> args;
                for (uint32_t i = 0; i < n.count; ++i) {
                    Operand a = Emit(ast.Kid(n, i));
                    if (i + 1 < n.count)
                        a = Protect(a, ast.Kid(n, i + 1));
                    args.push_back(a);
                }
                const auto arg = [&](size_t i) -> uint16_t {
                    if (i >= args.size()) {
                        args.push_back({kNone, false, true, 0});
                    }
                    return Reg(args[i]);
                };
                const auto [op, arity] = bedrock::Describe(fn);
                if (op == Op::Count) {
                    failed = true;
                    return {};
                }
                if (MathIsRandom(fn))
                    p.random = true;
                uint16_t regs[3] = {0, 0, 0};
                for (int i = 0; i < arity; ++i)
                    regs[i] = arg(static_cast<size_t>(i));
                for (auto& a : args)
                    Free(a);
                const uint16_t d = NewReg();
                Push(op, d, regs[0], regs[1], regs[2], n.aux);
                return Owned(d);
            }

            Operand EmitLogical(const Node& n) {
                const bool isAnd = n.kind == NodeKind::And;
                const NodeId ln = ast.Kid(n, 0), rn = ast.Kid(n, 1);
                if (SelectOk(rn, NoNode)) {
                    Operand l = Protect(Emit(ln), rn);
                    Operand r = Emit(rn);
                    const uint16_t a = Reg(l), b = Reg(r);
                    Free(l);
                    Free(r);
                    const uint16_t d = NewReg();
                    Push(isAnd ? Op::And : Op::Or, d, a, b);
                    return Owned(d);
                }
                Operand l = Emit(ln);
                const uint16_t a = Reg(l);
                const uint16_t d = NewReg();
                EmitConst(d, isAnd ? 0.0 : 1.0);
                const size_t jump = p.code.size();
                Push(isAnd ? Op::Jz : Op::Jnz, 0, 0, a);
                Free(l);
                Operand r = Emit(rn);
                const uint16_t b = Reg(r);
                Push(Op::Bool, d, b);
                Free(r);
                p.code[jump].a = Label();
                return Owned(d);
            }

            Operand EmitConditional(const Node& n) {
                const NodeId cn = ast.Kid(n, 0), yn = ast.Kid(n, 1);
                const NodeId nn = n.kind == NodeKind::Ternary ? ast.Kid(n, 2) : NoNode;
                if (SelectOk(yn, nn)) {
                    Operand c = Protect(Emit(cn), yn);
                    Operand y = Emit(yn);
                    if (nn != NoNode)
                        y = Protect(y, nn);
                    Operand no = nn == NoNode ? Operand{kNone, false, true, 0} : Emit(nn);
                    const uint16_t a = Reg(c), b = Reg(y), e = Reg(no);
                    Free(c);
                    Free(y);
                    Free(no);
                    const uint16_t d = NewReg();
                    Push(Op::Select, d, a, b, e);
                    return Owned(d);
                }
                Operand c = Emit(cn);
                const uint16_t a = Reg(c);
                const uint16_t d = NewReg();
                const size_t jz = p.code.size();
                Push(Op::Jz, 0, 0, a);
                Free(c);
                Store(d, Emit(yn));
                const size_t jmp = p.code.size();
                Push(Op::Jmp, 0);
                p.code[jz].a = Label();
                if (nn == NoNode)
                    EmitConst(d, 0);
                else
                    Store(d, Emit(nn));
                p.code[jmp].a = Label();
                return Owned(d);
            }

            Operand EmitCoalesce(const Node& n) {
                const NodeId ln = ast.Kid(n, 0), rn = ast.Kid(n, 1);
                const Node& l = ast[ln];
                uint16_t exists = kNone;
                bool ownedExists = false;
                if (l.kind == NodeKind::Variable)
                    exists = vars[l.symbol].exists;
                else if (l.kind == NodeKind::Temp)
                    exists = Temp(l.symbol).exists;
                else if (l.kind == NodeKind::Context) {
                    exists = NewReg();
                    ownedExists = true;
                    Push(Op::ContextExists, exists, ContextIndex(l.symbol));
                } else
                    return Emit(ln);
                Operand value = Protect(Emit(ln), rn);
                if (SelectOk(rn, NoNode)) {
                    Operand r = Emit(rn);
                    const uint16_t v = Reg(value), b = Reg(r);
                    Free(value);
                    Free(r);
                    if (ownedExists)
                        freeRegs.push_back(exists);
                    const uint16_t d = NewReg();
                    Push(Op::Select, d, exists, v, b);
                    return Owned(d);
                }
                const uint16_t d = NewReg();
                Store(d, value);
                const size_t jnz = p.code.size();
                Push(Op::Jnz, 0, 0, exists);
                Store(d, Emit(rn));
                p.code[jnz].a = Label();
                if (ownedExists)
                    freeRegs.push_back(exists);
                return Owned(d);
            }

            struct LoopFrame {
                std::vector<size_t> breaks, continues;
            };

            // Only a single loop can consume the whole budget independently.
            // Copy straight-line instructions in order, preserving every rounding step.
            bool Unroll(const Node& count, size_t start, size_t body) {
                if (loopCount != 1 || count.kind != NodeKind::Number)
                    return false;
                const auto n = std::clamp<int64_t>(math::ToInt(count.number), 0, p.maxLoop);
                if (n <= 0 || n > p.budget || n > 16)
                    return false;
                const size_t expanded = (p.code.size() - body) * static_cast<size_t>(n);
                if (expanded > 64 || start + expanded >= kNone - 1)
                    return false;
                for (size_t pc = body; pc < p.code.size(); ++pc)
                    if (IsJump(p.code[pc].op))
                        return false;
                const std::vector<Insn> block(p.code.begin() + body, p.code.end());
                p.code.resize(start);
                p.code.reserve(start + expanded);
                for (int64_t j = 0; j < n; ++j)
                    p.code.insert(p.code.end(), block.begin(), block.end());
                Label();
                return true;
            }

            void Statement(NodeId id) {
                if (failed)
                    return;
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Assign: {
                    const Node& target = ast[ast.Kid(n, 0)];
                    Operand v = Emit(ast.Kid(n, 1));
                    if (target.kind == NodeKind::Variable) {
                        auto& var = vars[target.symbol];
                        Store(var.reg, v);
                        if (var.flag != kNone)
                            EmitConst(var.flag, 1);
                        if (var.exists != kNone)
                            EmitConst(var.exists, 1);
                    } else {
                        auto& t = Temp(target.symbol);
                        Store(t.reg, v);
                        if (t.exists != kNone)
                            EmitConst(t.exists, 1);
                    }
                    return;
                }
                case NodeKind::Return: {
                    Store(retReg, Emit(ast.Kid(n, 0)));
                    returns.push_back(p.code.size());
                    Push(Op::Jmp, 0);
                    return;
                }
                case NodeKind::Break:
                case NodeKind::Continue:
                    if (loops.empty())
                        return; // outside a loop: no effect
                    (n.kind == NodeKind::Break ? loops.back().breaks : loops.back().continues).push_back(p.code.size());
                    Push(Op::Jmp, 0);
                    return;
                case NodeKind::Loop: {
                    const size_t start = p.code.size();
                    Operand c = Emit(ast.Kid(n, 0));
                    const uint16_t count = NewReg();
                    Push(Op::LoopCount, count, Reg(c));
                    Free(c);
                    loops.push_back({});
                    const size_t exitJump = p.code.size();
                    Push(Op::Jz, 0, 0, count);
                    const uint16_t top = Label();
                    Push(Op::Tick, 0);
                    const size_t bodyStart = p.code.size();
                    Operand body = Emit(ast.Kid(n, 1));
                    Free(body);
                    if (failed)
                        return;
                    if (Unroll(ast[ast.Kid(n, 0)], start, bodyStart)) {
                        loops.pop_back();
                        freeRegs.push_back(count);
                        return;
                    }
                    const uint16_t next = Label();
                    Push(Op::AddK, count, count, Konst(-1));
                    Push(Op::Jnz, 0, top, count);
                    const uint16_t end = Label();
                    p.code[exitJump].a = end;
                    for (size_t b : loops.back().breaks)
                        p.code[b].a = end;
                    for (size_t c2 : loops.back().continues)
                        p.code[c2].a = next;
                    loops.pop_back();
                    freeRegs.push_back(count);
                    return;
                }
                default: {
                    Operand v = Emit(id);
                    Free(v);
                    return;
                }
                }
            }

            const Ast& ast;
            Program& p;
            bool batch;
            BatchSignature* signature;
            std::map<Symbol, VarInfo> vars;
            std::map<Symbol, VarInfo> temps;
            std::vector<uint16_t> freeRegs;
            std::vector<size_t> returns;
            std::vector<LoopFrame> loops;
            size_t loopCount = 0;
            uint16_t nextReg = 0;
            uint16_t retReg = 0;
            uint16_t lastLabel = 0;
            bool failed = false;
        };

        // ---------------------------------------------------------------
        // Bytecode passes

        // Folds instructions whose operands are known constants, within basic blocks.
        void FoldConstants(Program& p) {
            std::vector<bool> leader(p.code.size() + 1, false);
            for (const auto& i : p.code)
                if (IsJump(i.op))
                    leader[i.a] = true;
            std::vector<int> known(p.registers, -1); // constant index or -1
            const auto value = [&](uint16_t r) { return p.constants[static_cast<size_t>(known[r])]; };
            const auto konst = [&](double v) -> uint16_t {
                for (size_t i = 0; i < p.constants.size(); ++i)
                    if (std::memcmp(&p.constants[i], &v, sizeof v) == 0)
                        return static_cast<uint16_t>(i);
                p.constants.push_back(v);
                return static_cast<uint16_t>(p.constants.size() - 1);
            };
            for (size_t pc = 0; pc < p.code.size(); ++pc) {
                if (leader[pc])
                    std::fill(known.begin(), known.end(), -1);
                Insn& i = p.code[pc];
                if (i.op == Op::Const) {
                    known[i.d] = i.a;
                    continue;
                }
                if (IsJump(i.op) || i.op == Op::Ret || i.op == Op::Tick)
                    continue;
                const int n = OperandCount(i.op);
                bool all = n > 0 && IsPureArith(i.op) && !IsRandomOp(i.op);
                const uint16_t ops[3] = {i.a, i.b, i.c};
                for (int k = 0; k < n && all; ++k)
                    all = known[ops[k]] >= 0;
                if (all) {
                    double a = value(i.a), b = n > 1 ? value(i.b) : 0, c = n > 2 ? value(i.c) : 0;
                    double r = 0;
                    using namespace math;
                    switch (i.op) {
                    case Op::Move:
                        r = a;
                        break;
                    case Op::Neg:
                        r = -a;
                        break;
                    case Op::Not:
                        r = a != 0 ? 0.0 : 1.0;
                        break;
                    case Op::Bool:
                        r = a != 0 ? 1.0 : 0.0;
                        break;
                    case Op::Add:
                        r = a + b;
                        break;
                    case Op::Sub:
                        r = a - b;
                        break;
                    case Op::Mul:
                        r = a * b;
                        break;
                    case Op::Div:
                        r = p.narrow ? bedrock::Divide(a, b) : Div(a, b);
                        break;
                    case Op::AddK:
                        r = a + p.constants[i.b];
                        break;
                    case Op::MulK:
                        r = a * p.constants[i.b];
                        break;
                    case Op::KSub:
                        r = p.constants[i.b] - a;
                        break;
                    case Op::DivK:
                        r = p.narrow ? bedrock::Divide(a, p.constants[i.b]) : a / p.constants[i.b];
                        break;
                    case Op::MulAdd:
                        r = a * b;
                        r = r + c;
                        break;
                    case Op::Lt:
                        r = a < b;
                        break;
                    case Op::Gt:
                        r = a > b;
                        break;
                    case Op::Le:
                        r = a <= b;
                        break;
                    case Op::Ge:
                        r = a >= b;
                        break;
                    case Op::Eq:
                        r = a == b;
                        break;
                    case Op::Ne:
                        r = a != b;
                        break;
                    case Op::And:
                        r = a != 0 && b != 0;
                        break;
                    case Op::Or:
                        r = a != 0 || b != 0;
                        break;
                    case Op::Select:
                        r = a != 0 ? b : c;
                        break;
                    default: {
                        const double args[4] = {a, b, c, 0};
                        MathFn fn = MathFn::Unknown;
                        switch (i.op) {
                        case Op::Abs: fn = MathFn::Abs; break;
                        case Op::Floor: fn = MathFn::Floor; break;
                        case Op::Ceil: fn = MathFn::Ceil; break;
                        case Op::Round: fn = MathFn::Round; break;
                        case Op::Trunc: fn = MathFn::Trunc; break;
                        case Op::Sqrt: fn = MathFn::Sqrt; break;
                        case Op::Sign: fn = MathFn::Sign; break;
                        case Op::CopySign: fn = MathFn::CopySign; break;
                        case Op::Min: fn = MathFn::Min; break;
                        case Op::Max: fn = MathFn::Max; break;
                        case Op::Clamp: fn = MathFn::Clamp; break;
                        case Op::Lerp: fn = MathFn::Lerp; break;
                        case Op::InverseLerp: fn = MathFn::InverseLerp; break;
                        case Op::Hermite: fn = MathFn::HermiteBlend; break;
                        case Op::Sin: fn = MathFn::Sin; break;
                        case Op::Cos: fn = MathFn::Cos; break;
                        case Op::Asin: fn = MathFn::Asin; break;
                        case Op::Acos: fn = MathFn::Acos; break;
                        case Op::Atan: fn = MathFn::Atan; break;
                        case Op::Atan2: fn = MathFn::Atan2; break;
                        case Op::Exp: fn = MathFn::Exp; break;
                        case Op::Ln: fn = MathFn::Ln; break;
                        case Op::Pow: fn = MathFn::Pow; break;
                        case Op::Mod: fn = MathFn::Mod; break;
                        case Op::LerpRotate: fn = MathFn::LerpRotate; break;
                        case Op::MinAngle: fn = MathFn::MinAngle; break;
                        case Op::Sinh: fn = MathFn::Sinh; break;
                        case Op::Cosh: fn = MathFn::Cosh; break;
                        case Op::Tanh: fn = MathFn::Tanh; break;
                        case Op::Ease: fn = MathFn::Ease; break;
                        default: break;
                        }
                        if (fn == MathFn::Unknown) {
                            known[i.d] = -1;
                            continue;
                        }
                        r = p.narrow ? bedrock::Eval(i.op, i.aux, a, b, c) : EvalMath(fn, i.aux, args);
                    }
                    }
                    const uint16_t d = i.d;
                    i = Insn{Op::Const};
                    i.d = d;
                    i.a = konst(p.narrow ? math::Binary32(r) : r);
                    known[d] = i.a;
                    continue;
                }
                if (OperandCount(i.op) >= 0)
                    known[i.d] = -1;
            }
        }

        // Removes jumps to the next instruction.
        void RemoveTrivialJumps(Program& p) {
            for (size_t pc = 0; pc < p.code.size();) {
                if (p.code[pc].op == Op::Jmp && p.code[pc].a == pc + 1) {
                    p.code.erase(p.code.begin() + static_cast<ptrdiff_t>(pc));
                    for (auto& i : p.code)
                        if (IsJump(i.op) && i.a > pc)
                            --i.a;
                    continue;
                }
                ++pc;
            }
        }

        // Drops results that a jump-free program never reads. Host calls and variable reads stay.
        void RemoveDeadCode(Program& p) {
            if (std::ranges::any_of(p.code, [](const Insn& i) { return IsJump(i.op); }))
                return;
            if (p.code.size() > 1) {
                const Insn last = p.code[p.code.size() - 2];
                if (last.op == Op::Move && last.d == p.code.back().a)
                    p.code.back().a = last.a;
            }
            std::vector<bool> live(p.registers, false);
            live[p.code.back().a] = true;
            for (const auto& o : p.outputs)
                live[o.reg] = live[o.flag] = true;
            std::vector<Insn> kept{p.code.back()};
            for (size_t pc = p.code.size() - 1; pc-- > 0;) {
                const Insn& i = p.code[pc];
                if (i.op != Op::Tick) {
                    if (!live[i.d] && (i.op == Op::Const || IsPureArith(i.op)))
                        continue;
                    live[i.d] = false;
                }
                const int n = OperandCount(i.op);
                const uint16_t ops[3] = {i.a, i.b, i.c};
                for (int k = 0; k < n; ++k)
                    live[ops[k]] = true;
                if (i.op == Op::Query)
                    for (int k = 0; k < i.aux; ++k)
                        live[static_cast<size_t>(i.b) + static_cast<size_t>(k)] = true;
                kept.push_back(i);
            }
            std::reverse(kept.begin(), kept.end());
            p.code = std::move(kept);
        }

        // Value numbering, dead-code elimination and register allocation for
        // jump-free batch programs.
        void OptimizeStraightLine(Program& p) {
            // Local value numbering: reuse identical pure computations.
            std::vector<uint32_t> version(p.registers, 0);
            struct Key {
                Op op;
                uint8_t aux;
                uint16_t a, b, c;
                uint32_t va, vb, vc;
                bool operator<(const Key& o) const {
                    return std::tie(op, aux, a, b, c, va, vb, vc) <
                           std::tie(o.op, o.aux, o.a, o.b, o.c, o.va, o.vb, o.vc);
                }
            };
            std::map<Key, std::pair<uint16_t, uint32_t>> seen;
            for (auto& i : p.code) {
                if (i.op == Op::Ret)
                    break;
                const int n = OperandCount(i.op);
                const bool pure = (IsPureArith(i.op) && i.op != Op::Move) || i.op == Op::Const || i.op == Op::Input;
                if (pure) {
                    Key k{i.op, i.aux, i.a, n > 1 || i.op == Op::AddK || i.op == Op::MulK || i.op == Op::KSub ||
                                                 i.op == Op::DivK
                                             ? i.b
                                             : uint16_t{0},
                          n > 2 ? i.c : uint16_t{0}, 0, 0, 0};
                    if (i.op != Op::Const && i.op != Op::Input) {
                        k.va = version[i.a];
                        k.vb = n > 1 ? version[i.b] : 0;
                        k.vc = n > 2 ? version[i.c] : 0;
                    }
                    const auto it = seen.find(k);
                    if (it != seen.end() && version[it->second.first] == it->second.second) {
                        const uint16_t src = it->second.first;
                        const uint16_t d = i.d;
                        i = Insn{Op::Move};
                        i.d = d;
                        i.a = src;
                    }
                    ++version[i.d];
                    if (i.op != Op::Move && i.d != i.a && (n < 2 || i.d != i.b) && (n < 3 || i.d != i.c))
                        seen[k] = {i.d, version[i.d]};
                } else {
                    ++version[i.d];
                }
            }
            // Dead-code elimination by backward liveness.
            std::vector<bool> live(p.registers, false);
            const Insn ret = p.code.back();
            live[ret.a] = true;
            for (const auto& o : p.outputs)
                live[o.reg] = true;
            std::vector<Insn> kept;
            for (size_t pc = p.code.size() - 1; pc-- > 0;) {
                const Insn& i = p.code[pc];
                if (!live[i.d])
                    continue;
                live[i.d] = false;
                const int n = OperandCount(i.op);
                const uint16_t ops[3] = {i.a, i.b, i.c};
                for (int k = 0; k < n; ++k)
                    live[ops[k]] = true;
                kept.push_back(i);
            }
            std::reverse(kept.begin(), kept.end());
            kept.push_back(ret);
            p.code = std::move(kept);
        }

        // Lowers a jump-free batch program to slot form for tile execution.
        std::unique_ptr<KernelProgram> Lower(const Program& p) {
            auto k = std::make_unique<KernelProgram>();
            k->inputs = p.inputs;
            k->narrow = p.narrow;
            // Inputs and constants map to read-only slots; other values get
            // scratch slots by linear scan. A value's lifetime ends at its last
            // use, following moves, so its slot can be reused in place.
            const int end = static_cast<int>(p.code.size());
            std::vector<int> lastUse(p.code.size(), -1);
            std::vector<int> defOf(p.registers, -1);
            for (size_t pc = 0; pc < p.code.size(); ++pc) {
                const Insn& i = p.code[pc];
                const int n = i.op == Op::Ret ? 1 : OperandCount(i.op);
                const uint16_t ops[3] = {i.a, i.b, i.c};
                for (int j = 0; j < n; ++j) {
                    const int def = defOf[ops[j]];
                    if (def >= 0)
                        lastUse[static_cast<size_t>(def)] = i.op == Op::Ret ? end : static_cast<int>(pc);
                }
                if (i.op == Op::Ret)
                    break;
                defOf[i.d] = i.op == Op::Move ? defOf[i.a] : static_cast<int>(pc);
            }
            for (const auto& o : p.outputs)
                if (defOf[o.reg] >= 0)
                    lastUse[static_cast<size_t>(defOf[o.reg])] = end;

            std::vector<double> constants;
            std::vector<uint16_t> constIndex(p.code.size(), 0);
            for (size_t pc = 0; pc < p.code.size(); ++pc) {
                if (p.code[pc].op != Op::Const)
                    continue;
                const double v = p.constants[p.code[pc].a];
                size_t c = 0;
                while (c < constants.size() && std::memcmp(&constants[c], &v, sizeof v) != 0)
                    ++c;
                if (c == constants.size())
                    constants.push_back(v);
                constIndex[pc] = static_cast<uint16_t>(c);
            }
            const uint16_t constBase = p.inputs;
            const uint16_t scratchBase = static_cast<uint16_t>(constBase + constants.size());
            std::vector<uint16_t> current(p.registers, 0);
            std::vector<uint16_t> freeSlots;
            std::vector<std::vector<uint16_t>> releaseAt(p.code.size() + 1);
            uint16_t scratch = 0;
            for (size_t pc = 0; pc < p.code.size(); ++pc) {
                const Insn& i = p.code[pc];
                // Operands dying here free their slots first: every kernel
                // operation is lane-wise, so in-place updates are safe.
                for (uint16_t s2 : releaseAt[pc])
                    freeSlots.push_back(s2);
                if (i.op == Op::Ret) {
                    k->result = current[i.a];
                    break;
                }
                const int n = OperandCount(i.op);
                Insn out = i;
                if (n >= 1)
                    out.a = current[i.a];
                if (n >= 2)
                    out.b = current[i.b];
                if (n >= 3)
                    out.c = current[i.c];
                if (i.op == Op::Input) {
                    current[i.d] = i.a;
                    continue;
                }
                if (i.op == Op::Const) {
                    current[i.d] = static_cast<uint16_t>(constBase + constIndex[pc]);
                    continue;
                }
                if (i.op == Op::Move) {
                    current[i.d] = out.a;
                    continue;
                }
                uint16_t slot;
                if (!freeSlots.empty()) {
                    slot = freeSlots.back();
                    freeSlots.pop_back();
                } else {
                    slot = static_cast<uint16_t>(scratchBase + scratch++);
                }
                out.d = slot;
                if (out.op == Op::AddK || out.op == Op::MulK || out.op == Op::KSub || out.op == Op::DivK) {
                    k->immediates.push_back(p.constants[i.b]);
                    out.b = static_cast<uint16_t>(k->immediates.size() - 1);
                }
                k->code.push_back(out);
                current[i.d] = slot;
                const int last = lastUse[pc];
                if (last >= 0 && last < end)
                    releaseAt[static_cast<size_t>(last)].push_back(slot);
                if (IsCallOp(i.op))
                    k->calls = true;
            }
            k->constants = std::move(constants);
            k->scratch = scratch;
            for (const auto& o : p.outputs)
                k->outputs.push_back(current[o.reg]);
            return k;
        }

        uint64_t Fnv(std::string_view s) {
            uint64_t h = 0xcbf29ce484222325ull;
            for (unsigned char c : s) {
                h ^= c;
                h *= 0x100000001b3ull;
            }
            return h;
        }

        // Expressions stay loaded for as long as their pack.
        template <class... Vectors> void Trim(Vectors&... vectors) {
            (vectors.shrink_to_fit(), ...);
        }

        // Builds the arguments of queries that only take literals once.
        void PrepareLiteralArgs(Ast& ast) {
            for (Node& n : ast.nodes) {
                if (n.kind != NodeKind::Query || !n.count)
                    continue;
                Args args;
                args.reserve(n.count);
                for (uint32_t i = 0; i < n.count; ++i) {
                    const Node& arg = ast[ast.Kid(n, i)];
                    if (arg.kind == NodeKind::Number)
                        args.push_back(Value::Num(arg.number));
                    else if (arg.kind == NodeKind::String || arg.kind == NodeKind::Resource)
                        args.push_back(Value::Str(ast.strings[arg.text]));
                    else
                        break;
                }
                if (args.size() != n.count)
                    continue;
                ast.literalArgs.push_back(std::move(args));
                n.literalArgs = static_cast<uint32_t>(ast.literalArgs.size());
            }
        }
    }

    int OperandCount(Op op) {
        switch (op) {
        case Op::Const:
        case Op::Input:
        case Op::Var:
        case Op::VarExists:
        case Op::Context:
        case Op::ContextExists:
        case Op::Query:
        case Op::This:
        case Op::StateTime:
        case Op::KeyFrameLerpTime:
        case Op::Tick:
        case Op::Jmp:
            return 0;
        case Op::Jz:
        case Op::Jnz:
        case Op::Ret:
            return -1;
        case Op::Move:
        case Op::Neg:
        case Op::Not:
        case Op::Bool:
        case Op::AddK:
        case Op::MulK:
        case Op::KSub:
        case Op::DivK:
        case Op::Abs:
        case Op::Floor:
        case Op::Ceil:
        case Op::Round:
        case Op::Trunc:
        case Op::Sqrt:
        case Op::Sign:
        case Op::Hermite:
        case Op::Sin:
        case Op::Cos:
        case Op::Asin:
        case Op::Acos:
        case Op::Atan:
        case Op::Exp:
        case Op::Ln:
        case Op::MinAngle:
        case Op::Sinh:
        case Op::Cosh:
        case Op::Tanh:
        case Op::LoopCount:
            return 1;
        case Op::Add:
        case Op::Sub:
        case Op::Mul:
        case Op::Div:
        case Op::Lt:
        case Op::Gt:
        case Op::Le:
        case Op::Ge:
        case Op::Eq:
        case Op::Ne:
        case Op::And:
        case Op::Or:
        case Op::CopySign:
        case Op::Min:
        case Op::Max:
        case Op::Atan2:
        case Op::Pow:
        case Op::Mod:
        case Op::Random:
        case Op::RandomInteger:
            return 2;
        case Op::MulAdd:
        case Op::Select:
        case Op::Clamp:
        case Op::Lerp:
        case Op::InverseLerp:
        case Op::LerpRotate:
        case Op::Ease:
        case Op::DieRoll:
        case Op::DieRollInteger:
            return 3;
        default:
            return 0;
        }
    }

    const char* OpName(Op op) {
        static constexpr const char* kNames[] = {
            "const", "input", "move", "var", "var_exists", "context", "context_exists", "query", "this",
            "state_time", "key_frame_lerp_time", "neg", "not", "bool", "add", "sub", "mul", "div", "addk",
            "mulk", "ksub", "divk", "muladd", "lt", "gt", "le", "ge", "eq", "ne", "and", "or", "select", "abs",
            "floor", "ceil", "round", "trunc", "sqrt", "sign", "copy_sign", "min", "max", "clamp", "lerp",
            "inverse_lerp", "hermite", "sin", "cos", "asin", "acos", "atan", "atan2", "exp", "ln", "pow", "mod",
            "lerprotate", "min_angle", "sinh", "cosh", "tanh", "ease", "random", "random_integer", "die_roll",
            "die_roll_integer", "loop_count", "tick", "jmp", "jz", "jnz", "ret"};
        static_assert(std::size(kNames) == static_cast<size_t>(Op::Count));
        return kNames[static_cast<size_t>(op)];
    }

    Compiled::~Compiled() = default;

    const BatchPlan* Compiled::Batch() const {
        std::call_once(batchOnce, [this] {
            auto plan = std::make_unique<BatchPlan>();
            if (!constant) {
                auto program = std::make_unique<Program>();
                if (!scalar || !Emitter(ast, *program, true, options, &plan->signature).Run())
                    return;
                FoldConstants(*program);
                RemoveTrivialJumps(*program);
                program->inputs = static_cast<uint16_t>(plan->signature.inputs.size());
                // Gathering evaluates each distinct input once. A conditional,
                // repeated or looped callback must keep its original call order.
                if (traits.readsQueries || traits.readsContext) {
                    size_t reads = 0;
                    bool branches = false;
                    for (const auto& insn : scalar->code) {
                        if (insn.op == Op::Query || insn.op == Op::Context || insn.op == Op::ContextExists)
                            ++reads;
                        branches |= IsJump(insn.op);
                    }
                    size_t distinct = 0;
                    for (const auto& input : plan->signature.inputs)
                        if (input.kind == BatchInput::Kind::Query || input.kind == BatchInput::Kind::Context)
                            ++distinct;
                    plan->ordered = reads != distinct || (reads && branches);
                }
                program->jumpFree = std::none_of(program->code.begin(), program->code.end(), [](const Insn& i) {
                    return IsJump(i.op) || i.op == Op::Tick;
                });
                for (const auto& o : program->outputs)
                    plan->signature.outputs.push_back(o.id);
                if (program->jumpFree && (!program->narrow || program->outputs.empty())) {
                    OptimizeStraightLine(*program);
                    plan->kernel = Lower(*program);
                }
                plan->program = std::move(program);
            }
            batch = std::move(plan);
        });
        return batch.get();
    }

    std::unique_ptr<Compiled> Compile(std::string_view source, const CompileOptions& options) {
        auto c = std::make_unique<Compiled>();
        c->options = options;
        ParseResult parsed = Parse(source, options);
        c->ok = parsed.ok;
        c->error = std::move(parsed.error);
        c->canonical = std::move(parsed.canonical);
        c->hash = Fnv(c->canonical);
        c->ast = std::move(parsed.ast);
        if (options.bedrockNumbers)
            for (auto& node : c->ast.nodes)
                if (node.kind == NodeKind::Number)
                    node.number = math::Binary32(node.number);
        Analyzer analyzer(c->ast, options.bedrockNumbers);
        analyzer.Fold(c->ast.root, true);
        analyzer.Collect(c->ast.root, c->traits);

        const Node& root = c->ast[c->ast.root];
        if (!c->ast.complex && root.count == 1 && c->ast[c->ast.Kid(root, 0)].kind == NodeKind::Number) {
            c->constant = true;
            c->constantValue = c->ast[c->ast.Kid(root, 0)].number;
        } else if (root.count == 0 || (c->ast.complex && root.count == 1 &&
                                       c->ast[c->ast.Kid(root, 0)].kind == NodeKind::Return &&
                                       c->ast[c->ast.Kid(c->ast[c->ast.Kid(root, 0)], 0)].kind == NodeKind::Number)) {
            c->constant = true;
            c->constantValue = root.count == 0 ? 0.0 : c->ast[c->ast.Kid(c->ast[c->ast.Kid(root, 0)], 0)].number;
        }
        c->traits.constant = c->constant;
        {
            // Root string results come from String nodes reachable as values.
            c->traits.returnsString = c->traits.strings;
        }

        if (!c->constant) {
            PrepareLiteralArgs(c->ast);
            auto scalar = std::make_unique<Program>();
            if (Emitter(c->ast, *scalar, false, options, nullptr).Run()) {
                FoldConstants(*scalar);
                RemoveTrivialJumps(*scalar);
                RemoveDeadCode(*scalar);
                Trim(scalar->code, scalar->constants, scalar->variables, scalar->contexts, scalar->queries,
                     scalar->outputs);
                if (scalar->code.size() == 2 && scalar->code[0].d == scalar->code[1].a &&
                    scalar->code[1].op == Op::Ret && scalar->outputs.empty())
                    scalar->direct = scalar->code[0].op;
                const auto& ops = scalar->code;
                if (ops.size() == 3 && ops[0].op == Op::Const && ops[1].op == Op::Query &&
                    ops[1].aux == 1 && ops[1].b == ops[0].d && ops[2].op == Op::Ret &&
                    ops[2].a == ops[1].d && scalar->outputs.empty())
                    scalar->direct = Op::Input; // a query with one literal numeric argument
                if (ops.size() == 4 && ops[0].op == Op::Query && ops[1].op == Op::Query &&
                    !scalar->queries[ops[0].a].argc && !scalar->queries[ops[1].a].argc &&
                    (ops[2].op == Op::Add || ops[2].op == Op::Sub || ops[2].op == Op::Mul) &&
                    ops[2].a == ops[0].d && ops[2].b == ops[1].d && ops[3].op == Op::Ret &&
                    ops[3].a == ops[2].d && scalar->outputs.empty())
                    scalar->direct = ops[2].op;
                if (ops.size() == 5 && ops[0].op == Op::Query && !scalar->queries[ops[0].a].argc &&
                    ops[1].op == Op::Const && ops[2].op == Op::Const && ops[3].op == Op::Select &&
                    ops[3].a == ops[0].d && ops[3].b == ops[1].d && ops[3].c == ops[2].d &&
                    ops[4].op == Op::Ret && ops[4].a == ops[3].d && scalar->outputs.empty())
                    scalar->direct = Op::Select;
                if (ops.size() == 4 && scalar->narrow && ops[0].op == Op::Const &&
                    ops[1].op == Op::Const && ops[2].op == Op::Random &&
                    ops[0].d != ops[1].d && ops[2].a == ops[0].d && ops[2].b == ops[1].d &&
                    ops[3].op == Op::Ret && ops[3].a == ops[2].d && scalar->outputs.empty())
                    scalar->direct = Op::Random;
                c->scalar = std::move(scalar);
            } else if (!c->ast.complex && root.count == 1) {
                const Node& value = c->ast[c->ast.Kid(root, 0)];
                if (value.kind == NodeKind::String || value.kind == NodeKind::Resource)
                    c->literal = std::make_unique<const Value>(Value::Str(c->ast.strings[value.text]));
            }
        }
        Trim(c->ast.nodes, c->ast.kids, c->ast.strings);
        return c;
    }
}
