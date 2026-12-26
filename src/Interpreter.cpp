#include "Bytecode.hpp"
#include "BedrockMath.hpp"

#include <algorithm>
#include <unordered_set>
#include <unordered_map>

namespace molang::detail {
    namespace {
        class Interpreter {
        public:
            Interpreter(const Compiled& c, Scope& s) : ast(c.ast), s(s), budget(c.options.maxTotalIterations), narrow(c.options.bedrockNumbers) {
                maxLoop = std::max(0, c.options.maxLoopIterations);
            }

            Value Run() {
                const Node& root = ast[ast.root];
                if (!ast.complex && root.count == 1 && IsValue(ast.Kid(root, 0))) {
                    Value v = Eval(ast.Kid(root, 0));
                    if (aborted)
                        return Value::Num(0);
                    return v;
                }
                for (uint32_t i = 0; i < root.count && !Stopped(); ++i)
                    Exec(ast.Kid(root, i));
                if (aborted || !returned)
                    return Value::Num(0);
                return std::move(ret);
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

            Value LocalQuery(const Node& n) {
                const auto arg = [&](uint32_t i) { return ast.Kid(n, i); };
                switch (n.query) {
                case QueryCode::All:
                case QueryCode::Any: {
                    if (n.count < 3)
                        return {};
                    const Value key = Eval(arg(0));
                    const bool all = n.query == QueryCode::All;
                    for (uint32_t j = 1; j < n.count; ++j)
                        if (Equal(key, Eval(arg(j))) != all)
                            return Value::Num(!all);
                    return Value::Num(all);
                }
                case QueryCode::InRange: {
                    if (n.count != 3)
                        return {};
                    const auto v = Eval(arg(0)), lo = Eval(arg(1)), hi = Eval(arg(2));
                    return Value::Num(v.IsNumber() && lo.IsNumber() && hi.IsNumber() && lo.n <= v.n && v.n <= hi.n);
                }
                case QueryCode::ApproxEq: {
                    if (n.count < 2)
                        return {};
                    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
                    for (uint32_t j = 0; j < n.count; ++j) {
                        const auto v = Eval(arg(j));
                        if (!v.IsNumber() || !std::isfinite(v.n))
                            return {};
                        lo = std::min(lo, v.n);
                        hi = std::max(hi, v.n);
                    }
                    return Value::Num(static_cast<float>(hi) == static_cast<float>(lo));
                }
                case QueryCode::CountValues: {
                    size_t total = 0;
                    for (uint32_t j = 0; j < n.count; ++j) {
                        const auto v = Eval(arg(j));
                        total += v.GetType() == Value::Type::Array ? v.object->elements.size() : 1;
                    }
                    return Value::Num(static_cast<double>(total));
                }
                case QueryCode::CombineEntities: {
                    std::vector<Value> result;
                    std::unordered_map<Host*, std::unordered_set<uint64_t>> seen;
                    const auto insert = [&](const Value& v) {
                        if (v.GetType() == Value::Type::Entity && seen[v.entity.host].insert(v.entity.id).second)
                            result.push_back(v);
                    };
                    for (uint32_t j = 0; j < n.count; ++j) {
                        const auto v = Eval(arg(j));
                        if (v.GetType() == Value::Type::Array) {
                            for (const auto& item : v.object->elements)
                                insert(item);
                        } else {
                            insert(v);
                        }
                    }
                    return Value::Array(std::move(result));
                }
                default:
                    return {};
                }
            }

            Value Query(const Node& n, Host* host) {
                if (Builtin(n.query))
                    return LocalQuery(n);
                if (n.count == 0 && host == s.host) {
                    if (n.symbol == StateTimeSymbol())
                        return Value::Num(s.stateTime);
                    if (n.symbol == KeyFrameLerpSymbol())
                        return Value::Num(s.keyFrameLerpTime);
                    double channel;
                    if (s.queryValues && s.queryValues->Get(n.query, channel))
                        return Value::Num(channel);
                }
                Args made;
                if (!n.literalArgs) {
                    made.reserve(n.count);
                    for (uint32_t i = 0; i < n.count; ++i)
                        made.push_back(Eval(ast.Kid(n, i)));
                }
                const Args& args = n.literalArgs ? ast.literalArgs[n.literalArgs - 1] : made;
                if (!host)
                    return Value::Num(host == s.host && !n.count ? ClockValue(s, n.query) : 0);
                bool cache = host == s.host && s.cacheQueries && n.count == 0;
                if (cache) {
                    if (const Value* v = s.queryCache.Find(n.symbol))
                        return *v;
                    cache = !host->Volatile(SymbolName(n.symbol));
                }
                Value out;
                if (!host->QueryById(n.symbol, n.query, args, out))
                    out = Value::Num(host == s.host && !n.count ? ClockValue(s, n.query) : 0);
                if (cache)
                    s.queryCache.Store(n.symbol, out);
                return out;
            }

            bool Context(const Node& n, Value& out) {
                if (n.symbol == StateTimeSymbol()) {
                    out = Value::Num(s.stateTime);
                    return true;
                }
                if (!s.host)
                    return false;
                return s.host->Context(SymbolName(n.symbol), out);
            }

            // Whether a node names a variable, a temporary or a member of one.
            bool Stored(NodeId id) const {
                while (ast[id].kind == NodeKind::Member)
                    id = ast.Kid(ast[id], 0);
                return ast[id].kind == NodeKind::Variable || ast[id].kind == NodeKind::Temp;
            }

            // The value of a stored node, or null when it is missing.
            const Value* Find(NodeId id) {
                const Node& n = ast[id];
                if (n.kind == NodeKind::Variable)
                    return s.FindVariable(n.symbol);
                if (n.kind == NodeKind::Temp)
                    return FindTemp(n.symbol);
                const Value* base = Find(ast.Kid(n, 0));
                return base ? base->Member(n.symbol) : nullptr;
            }

            // Resolves a value, reporting whether it exists (for ??).
            bool Resolve(NodeId id, Value& out) {
                if (Stored(id)) {
                    const Value* v = Find(id);
                    if (v)
                        out = *v;
                    return v != nullptr;
                }
                const Node& n = ast[id];
                switch (n.kind) {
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

            // Nodes that always give a number and never a missing value.
            static bool Arithmetic(NodeKind kind) {
                switch (kind) {
                case NodeKind::Number:
                case NodeKind::This:
                case NodeKind::Unary:
                case NodeKind::Binary:
                case NodeKind::And:
                case NodeKind::Or:
                case NodeKind::Math:
                    return true;
                default:
                    return false;
                }
            }

            bool Same(NodeId left, NodeId right) {
                const Node& r = ast[right];
                if (Arithmetic(ast[left].kind) && Arithmetic(r.kind)) {
                    const double l = Number(left);
                    return l == Number(right);
                }
                const bool text = r.kind == NodeKind::String || r.kind == NodeKind::Resource;
                // Nothing on the right may change a value that is read in place on the left.
                const bool fixed = text || r.kind == NodeKind::Number || Stored(right);
                const Value* l = nullptr;
                Value made;
                if (!narrow && fixed && Stored(left)) {
                    l = Find(left);
                } else {
                    made = Eval(left);
                }
                if (!l)
                    l = &made;
                if (text && !Stopped())
                    return l->isString && l->s == ast.strings[r.text];
                if (r.kind == NodeKind::Number && !Stopped())
                    return l->IsNumber() && l->n == r.number;
                return Equal(*l, Eval(right));
            }

            double Compute(const Node& n) {
                const NodeId left = ast.Kid(n, 0), right = ast.Kid(n, 1);
                const auto op = static_cast<BinaryOp>(n.op);
                if (op == BinaryOp::Eq || op == BinaryOp::Ne)
                    return Same(left, right) == (op == BinaryOp::Eq) ? 1.0 : 0.0;
                const double l = Number(left);
                const double r = Number(right);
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
                default:
                    return l >= r ? 1.0 : 0.0;
                }
            }

            // Eval(id).n without building the value.
            double Number(NodeId id) {
                const double v = RawNumber(id);
                return narrow ? math::Binary32(v) : v;
            }

            double RawNumber(NodeId id) {
                if (Stopped())
                    return 0;
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Number:
                    return n.number;
                case NodeKind::This:
                    return s.thisValue;
                case NodeKind::Unary:
                    if (static_cast<UnaryOp>(n.op) == UnaryOp::Neg)
                        return -Number(ast.Kid(n, 0));
                    return Truthy(ast.Kid(n, 0)) ? 0.0 : 1.0;
                case NodeKind::Binary:
                    return Compute(n);
                case NodeKind::And:
                    return Truthy(ast.Kid(n, 0)) && Truthy(ast.Kid(n, 1)) ? 1.0 : 0.0;
                case NodeKind::Or:
                    return Truthy(ast.Kid(n, 0)) || Truthy(ast.Kid(n, 1)) ? 1.0 : 0.0;
                case NodeKind::Math:
                    return Math(n);
                case NodeKind::Ternary:
                    return Number(ast.Kid(n, Truthy(ast.Kid(n, 0)) ? 1 : 2));
                case NodeKind::Conditional:
                    return Truthy(ast.Kid(n, 0)) ? Number(ast.Kid(n, 1)) : 0.0;
                default:
                    if (Stored(id)) {
                        const Value* v = Find(id);
                        return v ? v->n : 0.0;
                    }
                    return Eval(id).n;
                }
            }

            // Eval(id).Truthy() without building the value.
            bool Truthy(NodeId id) {
                if (Stopped())
                    return false;
                const Node& n = ast[id];
                if (Arithmetic(n.kind))
                    return Number(id) != 0;
                if (n.kind == NodeKind::Ternary)
                    return Truthy(ast.Kid(n, Truthy(ast.Kid(n, 0)) ? 1 : 2));
                if (n.kind == NodeKind::Conditional)
                    return Truthy(ast.Kid(n, 0)) && Truthy(ast.Kid(n, 1));
                if (Stored(id)) {
                    const Value* v = Find(id);
                    return v && (narrow && v->IsNumber() ? math::Binary32(v->n) != 0 : v->Truthy());
                }
                return Eval(id).Truthy();
            }

            Value Eval(NodeId id) {
                Value v = RawEval(id);
                if (narrow && v.IsNumber())
                    v.n = math::Binary32(v.n);
                return v;
            }

            Value RawEval(NodeId id) {
                if (Stopped())
                    return Value::Num(0);
                const Node& n = ast[id];
                if (Arithmetic(n.kind))
                    return Value::Num(Number(id));
                switch (n.kind) {
                case NodeKind::String:
                case NodeKind::Resource:
                    return Value::Str(ast.strings[n.text]);
                case NodeKind::Unknown:
                    return Value::Num(0);
                case NodeKind::Context: {
                    Value out;
                    if (!Context(n, out))
                        return Value::Num(0);
                    return out;
                }
                case NodeKind::Query:
                    return Query(n, s.host);
                case NodeKind::Variable:
                case NodeKind::Temp:
                case NodeKind::Member:
                case NodeKind::Arrow: {
                    Value out;
                    if (!Resolve(id, out))
                        return Value::Num(0);
                    return out;
                }
                case NodeKind::ArrayIndex: {
                    if (n.count == 1) {
                        const double index = Number(ast.Kid(n, 0));
                        const auto* values = s.FindArray(SymbolName(n.symbol));
                        const Value* v = values ? Element(*values, index) : nullptr;
                        return v ? *v : Value::Num(0);
                    }
                    const Value base = Eval(ast.Kid(n, 0));
                    const double index = Number(ast.Kid(n, 1));
                    if (base.object && base.object->array)
                        if (const Value* v = Element(base.object->elements, index))
                            return *v;
                    return Value::Num(0);
                }
                case NodeKind::Ternary:
                    return Eval(ast.Kid(n, Truthy(ast.Kid(n, 0)) ? 1 : 2));
                case NodeKind::Conditional:
                    return Truthy(ast.Kid(n, 0)) ? Eval(ast.Kid(n, 1)) : Value::Num(0);
                case NodeKind::Coalesce: {
                    Value v;
                    if (Resolve(ast.Kid(n, 0), v))
                        return v;
                    return Eval(ast.Kid(n, 1));
                }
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
                    const double v = Number(ast.Kid(n, i));
                    if (i < 4)
                        a[i] = v;
                }
                using namespace math;
                if (narrow)
                    return bedrock::Eval(bedrock::Describe(static_cast<MathFn>(n.op)).op, n.aux, a[0], a[1], a[2], &s.random);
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
                    const int64_t count = std::clamp<int64_t>(math::ToInt(Number(ast.Kid(n, 0))), 0, maxLoop);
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
            bool narrow;
            int64_t maxLoop;
            int loopDepth = 0;
            bool returned = false, broke = false, continued = false, aborted = false;
        };
    }

    Value Interpret(const Compiled& c, Scope& scope) {
        return Interpreter(c, scope).Run();
    }
}
