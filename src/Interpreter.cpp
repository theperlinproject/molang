#include "Bytecode.hpp"
#include "MathOps.hpp"

#include <algorithm>

namespace molang::detail {
    namespace {
        class Interpreter {
        public:
            Interpreter(const Compiled& c, Scope& s) : ast(c.ast), s(s), budget(c.options.maxTotalIterations) {
                maxLoop = std::max(0, c.options.maxLoopIterations);
                stateTime = Intern("state_time");
                keyFrameLerp = Intern("key_frame_lerp_time");
            }

            Value Run() {
                const Node& root = ast[ast.root];
                if (!ast.complex && root.count == 1 && IsValue(ast.Kid(root, 0))) {
                    Value v = Eval(ast.Kid(root, 0));
                    return aborted ? Value::Num(0) : v;
                }
                for (uint32_t i = 0; i < root.count && !Stopped(); ++i)
                    Exec(ast.Kid(root, i));
                if (aborted || !returned)
                    return Value::Num(0);
                return ret;
            }

        private:
            bool IsValue(NodeId id) const {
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

            bool Stopped() const {
                return returned || broke || continued || aborted;
            }

            Value* FindTemp(Symbol id) {
                for (auto& [k, v] : temps)
                    if (k == id)
                        return &v;
                return nullptr;
            }

            Value& TempRef(Symbol id) {
                if (Value* v = FindTemp(id))
                    return *v;
                temps.emplace_back(id, Value{});
                return temps.back().second;
            }

            bool Tick() {
                if (--budget < 0) {
                    aborted = true;
                    return false;
                }
                return true;
            }

            Value Query(const Node& n, Host* host) {
                if (n.count == 0 && host == s.host) {
                    if (n.symbol == stateTime)
                        return Value::Num(s.stateTime);
                    if (n.symbol == keyFrameLerp)
                        return Value::Num(s.keyFrameLerpTime);
                }
                Args args;
                args.reserve(n.count);
                for (uint32_t i = 0; i < n.count; ++i)
                    args.push_back(Eval(ast.Kid(n, i)));
                if (!host)
                    return Value::Num(0);
                const std::string& name = SymbolName(n.symbol);
                const bool cache = host == s.host && s.cacheQueries && n.count == 0 && !host->Volatile(name);
                if (cache)
                    if (const Value* v = s.queryCache.Find(n.symbol))
                        return *v;
                Value out;
                if (!host->QueryFast(n.query, name, args, out))
                    out = Value::Num(0);
                if (cache)
                    s.queryCache.Store(n.symbol, out);
                return out;
            }

            bool Context(const Node& n, Value& out) {
                if (n.symbol == stateTime) {
                    out = Value::Num(s.stateTime);
                    return true;
                }
                if (!s.host)
                    return false;
                return s.host->Context(SymbolName(n.symbol), out);
            }

            // Resolves a value, reporting whether it exists (for ??).
            bool Resolve(NodeId id, Value& out) {
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Variable:
                    if (const Value* v = s.FindVariable(n.symbol)) {
                        out = *v;
                        return true;
                    }
                    return false;
                case NodeKind::Temp:
                    if (const Value* v = FindTemp(n.symbol)) {
                        out = *v;
                        return true;
                    }
                    return false;
                case NodeKind::Context:
                    return Context(n, out);
                case NodeKind::Member: {
                    Value base;
                    if (!Resolve(ast.Kid(n, 0), base))
                        return false;
                    if (const Value* m = base.Member(n.symbol)) {
                        out = *m;
                        return true;
                    }
                    return false;
                }
                case NodeKind::Arrow: {
                    const Value ref = Eval(ast.Kid(n, 0));
                    if (ref.GetType() != Value::Type::Entity)
                        return false;
                    return ResolveOn(ref.entity, ast.Kid(n, 1), out);
                }
                default:
                    out = Eval(id);
                    return true;
                }
            }

            // Reads a variable path or query on another entity.
            bool ResolveOn(const EntityRef& ref, NodeId id, Value& out) {
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Variable:
                    if (ref.variables)
                        if (const Value* v = ref.variables->Find(n.symbol)) {
                            out = *v;
                            return true;
                        }
                    return false;
                case NodeKind::Member: {
                    Value base;
                    if (!ResolveOn(ref, ast.Kid(n, 0), base))
                        return false;
                    if (const Value* m = base.Member(n.symbol)) {
                        out = *m;
                        return true;
                    }
                    return false;
                }
                case NodeKind::Query:
                    out = Query(n, ref.host);
                    return true;
                default:
                    return false;
                }
            }

            static bool Equal(const Value& l, const Value& r) {
                const auto lt = l.GetType(), rt = r.GetType();
                if (lt != rt)
                    return false;
                switch (lt) {
                case Value::Type::Number:
                    return l.n == r.n;
                case Value::Type::String:
                    return l.s == r.s;
                case Value::Type::Entity:
                    return l.entity.host == r.entity.host && l.entity.id == r.entity.id;
                default:
                    return l.object == r.object;
                }
            }

            static const Value* Element(const std::vector<Value>& values, double index) {
                if (values.empty())
                    return nullptr;
                int64_t i = math::ToInt(index);
                if (i < 0)
                    i = 0;
                return &values[static_cast<size_t>(i % static_cast<int64_t>(values.size()))];
            }

            Value Eval(NodeId id) {
                if (Stopped())
                    return Value::Num(0);
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Number:
                    return Value::Num(n.number);
                case NodeKind::String:
                    return Value::Str(ast.strings[n.text]);
                case NodeKind::Resource:
                    return Value::Str(ast.strings[n.text]);
                case NodeKind::Unknown:
                    return Value::Num(0);
                case NodeKind::Variable: {
                    const Value* v = s.FindVariable(n.symbol);
                    return v ? *v : Value::Num(0);
                }
                case NodeKind::Temp: {
                    const Value* v = FindTemp(n.symbol);
                    return v ? *v : Value::Num(0);
                }
                case NodeKind::Context: {
                    Value out;
                    return Context(n, out) ? out : Value::Num(0);
                }
                case NodeKind::Query:
                    return Query(n, s.host);
                case NodeKind::This:
                    return Value::Num(s.thisValue);
                case NodeKind::Member: {
                    Value out;
                    return Resolve(id, out) ? out : Value::Num(0);
                }
                case NodeKind::Arrow: {
                    Value out;
                    return Resolve(id, out) ? out : Value::Num(0);
                }
                case NodeKind::ArrayIndex: {
                    if (n.count == 1) {
                        const double index = Eval(ast.Kid(n, 0)).n;
                        const auto* values = s.FindArray(SymbolName(n.symbol));
                        const Value* v = values ? Element(*values, index) : nullptr;
                        return v ? *v : Value::Num(0);
                    }
                    const Value base = Eval(ast.Kid(n, 0));
                    const double index = Eval(ast.Kid(n, 1)).n;
                    if (base.object && base.object->array)
                        if (const Value* v = Element(base.object->elements, index))
                            return *v;
                    return Value::Num(0);
                }
                case NodeKind::Unary: {
                    const Value v = Eval(ast.Kid(n, 0));
                    if (static_cast<UnaryOp>(n.op) == UnaryOp::Neg)
                        return Value::Num(-v.n);
                    return Value::Num(v.Truthy() ? 0.0 : 1.0);
                }
                case NodeKind::Binary: {
                    const Value l = Eval(ast.Kid(n, 0));
                    const Value r = Eval(ast.Kid(n, 1));
                    switch (static_cast<BinaryOp>(n.op)) {
                    case BinaryOp::Add:
                        return Value::Num(l.n + r.n);
                    case BinaryOp::Sub:
                        return Value::Num(l.n - r.n);
                    case BinaryOp::Mul:
                        return Value::Num(l.n * r.n);
                    case BinaryOp::Div:
                        return Value::Num(math::Div(l.n, r.n));
                    case BinaryOp::Lt:
                        return Value::Num(l.n < r.n ? 1.0 : 0.0);
                    case BinaryOp::Gt:
                        return Value::Num(l.n > r.n ? 1.0 : 0.0);
                    case BinaryOp::Le:
                        return Value::Num(l.n <= r.n ? 1.0 : 0.0);
                    case BinaryOp::Ge:
                        return Value::Num(l.n >= r.n ? 1.0 : 0.0);
                    case BinaryOp::Eq:
                        return Value::Num(Equal(l, r) ? 1.0 : 0.0);
                    case BinaryOp::Ne:
                        return Value::Num(Equal(l, r) ? 0.0 : 1.0);
                    }
                    return Value::Num(0);
                }
                case NodeKind::And: {
                    if (!Eval(ast.Kid(n, 0)).Truthy())
                        return Value::Num(0);
                    return Value::Num(Eval(ast.Kid(n, 1)).Truthy() ? 1.0 : 0.0);
                }
                case NodeKind::Or: {
                    if (Eval(ast.Kid(n, 0)).Truthy())
                        return Value::Num(1);
                    return Value::Num(Eval(ast.Kid(n, 1)).Truthy() ? 1.0 : 0.0);
                }
                case NodeKind::Ternary:
                    return Eval(ast.Kid(n, 0)).Truthy() ? Eval(ast.Kid(n, 1)) : Eval(ast.Kid(n, 2));
                case NodeKind::Conditional:
                    return Eval(ast.Kid(n, 0)).Truthy() ? Eval(ast.Kid(n, 1)) : Value::Num(0);
                case NodeKind::Coalesce: {
                    Value v;
                    if (Resolve(ast.Kid(n, 0), v))
                        return v;
                    return Eval(ast.Kid(n, 1));
                }
                case NodeKind::Math:
                    return Value::Num(Math(n));
                case NodeKind::Block:
                    for (uint32_t i = 0; i < n.count && !Stopped(); ++i)
                        Exec(ast.Kid(n, i));
                    return Value::Num(0);
                default:
                    Exec(id);
                    return Value::Num(0);
                }
            }

            double Math(const Node& n) {
                double a[4] = {0, 0, 0, 0};
                for (uint32_t i = 0; i < n.count; ++i) {
                    const double v = Eval(ast.Kid(n, i)).n;
                    if (i < 4)
                        a[i] = v;
                }
                using namespace math;
                switch (static_cast<MathFn>(n.op)) {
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
                case MathFn::DieRoll:
                    return DieRoll(s.random, a[0], a[1], a[2]);
                case MathFn::DieRollInteger:
                    return DieRollInteger(s.random, a[0], a[1], a[2]);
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
                case MathFn::Random:
                    return RandomRange(s.random, a[0], a[1]);
                case MathFn::RandomInteger:
                    return RandomInteger(s.random, a[0], a[1]);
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
                    return Ease(n.aux, a[0], a[1], a[2]);
                default:
                    return 0;
                }
            }

            // Assignment target resolution; returns nullptr for read-only targets.
            Value* Target(NodeId id) {
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Variable:
                    return &s.variables.Ref(n.symbol);
                case NodeKind::Temp:
                    return &TempRef(n.symbol);
                case NodeKind::Member: {
                    Value* base = Target(ast.Kid(n, 0));
                    return base ? &base->MemberRef(n.symbol) : nullptr;
                }
                default:
                    return nullptr; // other entities' variables are read-only
                }
            }

            void Exec(NodeId id) {
                if (Stopped())
                    return;
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Assign: {
                    // Copy-on-read: a variable inherited from `parent` is
                    // copied into the scope before a member write.
                    const NodeId target = ast.Kid(n, 0);
                    Value v = Eval(ast.Kid(n, 1));
                    if (Stopped())
                        return;
                    NodeId root = target;
                    while (ast[root].kind == NodeKind::Member)
                        root = ast.Kid(ast[root], 0);
                    if (ast[root].kind == NodeKind::Variable && root != target &&
                        !s.variables.Find(ast[root].symbol))
                        if (const Value* inherited = s.FindVariable(ast[root].symbol))
                            s.variables.Ref(ast[root].symbol) = *inherited;
                    if (Value* dst = Target(target))
                        *dst = std::move(v);
                    return;
                }
                case NodeKind::Return:
                    ret = Eval(ast.Kid(n, 0));
                    if (!aborted)
                        returned = true;
                    return;
                case NodeKind::Break:
                    if (loopDepth)
                        broke = true;
                    return;
                case NodeKind::Continue:
                    if (loopDepth)
                        continued = true;
                    return;
                case NodeKind::Loop: {
                    const int64_t count = std::clamp<int64_t>(math::ToInt(Eval(ast.Kid(n, 0)).n), 0, maxLoop);
                    ++loopDepth;
                    for (int64_t i = 0; i < count && !returned && !aborted; ++i) {
                        if (!Tick())
                            break;
                        Eval(ast.Kid(n, 1));
                        continued = false;
                        if (broke) {
                            broke = false;
                            break;
                        }
                    }
                    --loopDepth;
                    return;
                }
                case NodeKind::ForEach: {
                    const Value collection = Eval(ast.Kid(n, 1));
                    if (!collection.object || !collection.object->array)
                        return;
                    const auto elements = collection.object->elements;
                    ++loopDepth;
                    for (const Value& e : elements) {
                        if (returned || aborted || !Tick())
                            break;
                        if (Value* dst = Target(ast.Kid(n, 0)))
                            *dst = e;
                        Eval(ast.Kid(n, 2));
                        continued = false;
                        if (broke) {
                            broke = false;
                            break;
                        }
                    }
                    --loopDepth;
                    return;
                }
                default:
                    Eval(id);
                    return;
                }
            }

            const Ast& ast;
            Scope& s;
            std::vector<std::pair<Symbol, Value>> temps;
            Value ret;
            int64_t budget;
            int64_t maxLoop;
            int loopDepth = 0;
            bool returned = false, broke = false, continued = false, aborted = false;
            Symbol stateTime, keyFrameLerp;
        };
    }

    Value Interpret(const Compiled& c, Scope& scope) {
        return Interpreter(c, scope).Run();
    }
}
