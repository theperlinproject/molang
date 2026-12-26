// Language conformance against the documented Bedrock semantics. Every case
// also runs on the VM, the reference interpreter and the batch backends.
#include "Support.hpp"

#include <limits>
#include <numbers>

using namespace test;
using molang::Value;

namespace {
    void Arithmetic() {
        Expect("1 + 2 * 3", 7);
        Expect("(1 + 2) * 3", 9);
        Expect("10 - 4 - 3", 3);
        Expect("8 / 4 / 2", 1);
        Expect("-2 * 3", -6);
        Expect("- -2", 2);
        Expect("+3", 3);
        Expect("2.5f * 2", 5);
        Expect(".5 + .25", 0.75);
        Expect("1 / 0", 0);
        Expect("0 / 0", 0);
        Expect("-1 / 0", 0);
        Expect("v.x / v.y", 0, [](auto& s) { s.variables["x"] = Value::Num(3); });
        Expect("v.x / v.y", -1.5, [](auto& s) {
            s.variables["x"] = Value::Num(3);
            s.variables["y"] = Value::Num(-2);
        });
    }

    void Logic() {
        Expect("!0", 1);
        Expect("!5", 0);
        Expect("2 < 3", 1);
        Expect("3 <= 3", 1);
        Expect("3 > 3", 0);
        Expect("3 >= 3", 1);
        Expect("1 + 1 == 2", 1);
        Expect("1 != 2", 1);
        // Since 1.18.20: comparison before equality, AND before OR.
        Expect("1 < 2 == 1", 1);
        Expect("1 || 0 && 0", 1);
        Expect("0 && 1 || 1", 1);
        Expect("0 && 0 || 0", 0);
        Expect("2 && 3", 1);
        Expect("0 || 0.5", 1);
        // Since 1.18.10: right-associative ternary.
        Expect("1 ? 2 : 0 ? 3 : 4", 2);
        Expect("0 ? 2 : 0 ? 3 : 4", 4);
        Expect("0 ? 2 : 1 ? 3 : 4", 3);
        Expect("0 ? 5", 0);
        Expect("1 ? 5", 5);
        Expect("true + true", 2);
        Expect("false", 0);
    }

    void ShortCircuit() {
        // The right side must not run (no host call) when the left decides.
        Host host;
        auto count = [&](const std::string& text) {
            host.calls = 0;
            molang::Scope s;
            s.host = &host;
            molang::Expr::Parse(text)->Number(s);
            const int vm = host.calls;
            host.calls = 0;
            molang::Expr::Parse(text)->NumberInterpreted(s);
            if (vm != host.calls)
                Fail("host call count differs for '" + text + "'");
            return vm;
        };
        if (count("0 && q.test(1)") != 0)
            Fail("&& evaluated its right side");
        if (count("1 || q.test(1)") != 0)
            Fail("|| evaluated its right side");
        if (count("1 ? 2 : q.test(1)") != 0)
            Fail("ternary evaluated the untaken branch");
        if (count("q.test(1) + q.test(2)") != 2)
            Fail("queries not evaluated once each");
        Expect("v.b = 0; v.a ? { v.b = 1; }; return v.b;", 0);
        Expect("v.a = 1; v.a ? { v.b = 1; }; return v.b;", 1);
    }

    void Identifiers() {
        auto x3 = [](molang::Scope& s) { s.variables["x"] = Value::Num(3); };
        Expect("V.X", 3, x3);
        Expect("variable.x", 3, x3);
        Expect("Variable.X * 2", 6, x3);
        Expect("Math.Sin(90)", 1);
        Expect("MATH.PI", std::numbers::pi_v<float>);
        Expect("math.pi * 2", 2 * std::numbers::pi_v<float>);
        Expect("v.missing", 0);
        Expect("q.unknown_query", 0);
        Expect("q.unknown_query(1, 2)", 0);
        Expect("math.unknown(1)", 0);
        Expect("foo.bar", 0);
        Expect("q.test(5)", 22);
        Expect("query.test(q.test)", 34);
        Expect("c.slot * 2", 8);
        Expect("context.missing", 0);
        Expect("this * 2", 4, [](auto& s) { s.thisValue = 2; });
        Expect("q.state_time", 1.5, [](auto& s) { s.stateTime = 1.5; });
        Expect("c.state_time", 1.5, [](auto& s) { s.stateTime = 1.5; });
        Expect("q.key_frame_lerp_time", 0.25, [](auto& s) { s.keyFrameLerpTime = 0.25; });
        Expect("v.parent_value + 1", 8, [](auto& s) {
            static molang::VariableTable parent{{"parent_value", Value::Num(7)}};
            s.parent = &parent;
        });
    }

    void Coalesce() {
        Expect("v.missing ?? 5", 5);
        Expect("v.x ?? 5", 3, [](auto& s) { s.variables["x"] = Value::Num(3); });
        Expect("v.x ?? 5", 0, [](auto& s) { s.variables["x"] = Value::Num(0); });
        Expect("t.a ?? 2", 2);
        Expect("t.a = 1; return t.a ?? 2;", 1);
        Expect("v.y = 4; return v.y ?? 9;", 4);
        Expect("c.slot ?? 1", 4);
        Expect("c.missing ?? 3", 3);
        Expect("(v.y ?? 1.2) + 0.3", 1.5);
        Expect("3 ?? 4", 3);
        Expect("v.s.a ?? 6", 6);
    }

    void Statements() {
        Expect("v.a = 2; v.b = v.a * 3; return v.b;", 6);
        Expect("v.a = 2;", 0);
        Expect("1 + 2;", 0);
        Expect("return 5;", 5);
        Expect("return 5", 5);
        Expect("t.x = 2; t.y = t.x * t.x; return t.y + 1;", 5);
        Expect("v.x = v.x + 1; return v.x;", 4, [](auto& s) { s.variables["x"] = Value::Num(3); });
        Expect("return 1; return 2;", 1);
        Expect("{ v.a = 3; }; return v.a;", 3);
        Expect("v.a = 1; { return 9; }; return v.a;", 9);
        // Temporary variables do not survive between evaluations.
        {
            molang::Scope s;
            molang::Expr::Parse("t.p = 7; return 1;")->Number(s);
            if (molang::Expr::Parse("return t.p;")->Number(s) != 0)
                Fail("temp variable leaked between evaluations");
        }
        // Entity variables persist.
        {
            molang::Scope s;
            molang::Expr::Parse("v.p = 7;")->Number(s);
            if (molang::Expr::Parse("v.p")->Number(s) != 7)
                Fail("variable did not persist");
        }
    }

    void Loops() {
        Expect("t.i = 0; loop(10, { t.i = t.i + 1; }); return t.i;", 10);
        Expect("t.i = 0; loop(10, { t.i = t.i + 1; (t.i >= 4) ? { break; }; }); return t.i;", 4);
        Expect("t.s = 0; t.i = 0; loop(10, { t.i = t.i + 1; (math.mod(t.i, 2) == 0) ? { continue; }; "
               "t.s = t.s + t.i; }); return t.s;",
               25);
        Expect("t.i = 0; loop(5000, { t.i = t.i + 1; }); return t.i;", 1024);
        Expect("t.i = 0; loop(-3, { t.i = t.i + 1; }); return t.i;", 0);
        Expect("t.i = 0; loop(2.9, { t.i = t.i + 1; }); return t.i;", 2);
        Expect("t.c = 0; loop(3, { loop(4, { t.c = t.c + 1; }); }); return t.c;", 12);
        Expect("t.c = 0; loop(3, { loop(4, { t.c = t.c + 1; break; }); }); return t.c;", 3);
        Expect("loop(10, { return 7; }); return 1;", 7);
        Expect("v.n = 0; loop(v.count, { v.n = v.n + 2; }); return v.n;", 10,
               [](auto& s) { s.variables["count"] = Value::Num(5); });
        Expect("break; return 3;", 3);
        Expect("t.s = 0; for_each(t.e, q.list, { t.s = t.s + t.e; }); return t.s;", 6);
        Expect("t.s = 0; for_each(t.e, q.list, { t.s = t.s + t.e; (t.e == 2) ? { break; }; }); return t.s;", 3);
        Expect("t.n = 0; for_each(t.e, 5, { t.n = t.n + 1; }); return t.n;", 0);
        // A short constant loop must keep each rounding step and respect both limits.
        Expect("t.s = 0; loop(8, { t.s = t.s + v.a * 0.5; }); return t.s;", 0.40000003576278687,
               [](auto& s) { s.variables["a"] = Value::Num(0.1); });
        for (int budget : {2, 3, 4}) {
            molang::CompileOptions options;
            options.maxLoopIterations = 3;
            options.maxTotalIterations = budget;
            auto e = molang::Expr::Parse("v.n = 0; loop(8, { v.n = v.n + 1; }); return v.n;", options);
            molang::Scope scope;
            const double expected = budget < 3 ? 0 : 3;
            if (e->Number(scope) != expected || scope.variables["n"].n != std::min(budget, 3))
                Fail("constant loop budget or output");
        }
        // The total iteration budget stops runaway nesting.
        Expect("t.c = 0; loop(1024, { loop(1024, { loop(1024, { t.c = t.c + 1; }); }); }); return t.c;", 0);
    }

    void Structures() {
        Expect("v.pos.x = 1; v.pos.y = 2; return v.pos.x + v.pos.y;", 3);
        Expect("v.a.b.c = 4; return v.a.b.c;", 4);
        Expect("v.p.x = 1; v.q = v.p; v.q.x = 5; return v.p.x;", 1);
        Expect("v.p.x = 1; v.q = v.p; v.q.x = 5; return v.q.x;", 5);
        Expect("v.p.missing", 0);
        Expect("t.s.x = 2; return t.s.x * 3;", 6);
        Expect("v.ref = q.entity; return v.ref->v.hp;", 20);
        Expect("return q.entity->v.hp;", 20);
        Expect("return q.entity->q.health;", 5);
        Expect("return q.entity->v.missing ?? 11;", 11);
        Expect("v.notref->v.hp", 0);
        Expect("v.e = q.entity; return v.e == v.e;", 1);
    }

    void Strings() {
        Expect("'abc' == 'abc'", 1);
        Expect("'abc' != 'ABC'", 1);
        Expect("'abc' == 'ABC'", 0);
        Expect("q.name == 'steve'", 1);
        Expect("'1' == 1", 0);
        Expect("'' ? 1 : 2", 2);
        Expect("'a' ? 1 : 2", 1);
        ExpectString("'hello'", "hello");
        ExpectString("Geometry.default", "geometry.default");
        ExpectString("1 ? 'a' : 'b'", "a");
        ExpectString("c.label", "main_hand");
        Expect("v.name = 'x'; return v.name == 'x';", 1);
        Expect("q.test('x') + 1", 18);
        Expect("v.a = q.test('x', 2); v.b = v.a; v.a = 3; return v.a + v.b;", 20);
        ExpectString("q.name('x')", "steve");
        Expect("v.a = q.name('x'); return v.a == 'steve';", 1);
        // VM falls back to the interpreter for string-valued variables.
        Expect("v.s + 1", 1, [](auto& s) { s.variables["s"] = Value::Str("a"); });
        Expect("v.s == v.t", 0, [](auto& s) {
            s.variables["s"] = Value::Str("a");
            s.variables["t"] = Value::Str("b");
        });
        Expect("v.s == v.t", 1, [](auto& s) {
            s.variables["s"] = Value::Str("a");
            s.variables["t"] = Value::Str("a");
        });
    }

    void Arrays() {
        auto skins = [](molang::Scope& s) {
            s.arrays["array.skins"] = {Value::Str("a"), Value::Str("b"), Value::Str("c")};
        };
        ExpectString("array.skins[1]", "b", skins);
        ExpectString("Array.Skins[0]", "a", skins);
        ExpectString("array.skins[-1]", "a", skins);
        ExpectString("array.skins[4]", "b", skins);
        ExpectString("array.skins[1.9]", "b", skins);
        ExpectString("array.skins[q.x]", "b", skins);
        Expect("array.missing[0]", 0, skins);
        Expect("t.l = q.list; return t.l[2];", 3);
    }

    void MathFunctions() {
        Expect("math.sin(90)", 1);
        Expect("math.cos(0)", 1);
        Expect("math.abs(-3)", 3);
        Expect("math.floor(-1.5)", -2);
        Expect("math.ceil(-1.5)", -1);
        Expect("math.round(2.5)", 3);
        Expect("math.round(-2.5)", -3);
        Expect("math.round(0.49999999999999994)", 1);
        Expect("math.trunc(-1.7)", -1);
        Expect("math.clamp(5, 0, 3)", 3);
        Expect("math.clamp(-5, 0, 3)", 0);
        Expect("math.lerp(0, 10, 0.25)", 2.5);
        Expect("math.lerprotate(10, 350, 0.5)", 0);
        Expect("math.min_angle(270)", -90);
        Expect("math.min_angle(-180)", -180);
        Expect("math.min_angle(180)", -180);
        Expect("math.sqrt(16)", 4);
        Expect("math.pow(2, 10)", 1024);
        Expect("math.exp(0)", 1);
        Expect("math.ln(1)", 0);
        Expect("math.atan2(1, 1)", 45);
        Expect("math.asin(1)", 90);
        Expect("math.acos(1)", 0);
        Expect("math.atan(1)", 45);
        Expect("math.hermite_blend(0.5)", 0.5);
        Expect("math.inverse_lerp(0, 10, 5)", 0.5);
        Expect("math.inverse_lerp(2, 2, 5)", 0);
        Expect("math.copy_sign(3, -1)", -3);
        Expect("math.sign(-2)", -1);
        Expect("math.sign(0)", 0);
        Expect("math.min(2, 3)", 2);
        Expect("math.max(2, 3)", 3);
        Expect("math.mod(5, 0)", 0);
        Expect("math.mod(-7, 3)", -1);
        Expect("math.ease_in_quad(0, 10, 0.5)", 2.5);
        Expect("math.ease_out_quad(0, 10, 0.5)", 7.5);
        Expect("math.ease_in_out_cubic(0, 1, 0.5)", 0.5);
        Expect("math.ease_in_back(0, 1, 0)", 0);
        Expect("math.ease_out_bounce(0, 1, 1)", 1);
        Expect("math.ease_in_elastic(0, 1, 1)", 1);
        constexpr float overshoot = 2.59490943f;
        constexpr float half = 0.25f * ((overshoot + 1) * 0.5f - overshoot) / 2;
        Expect("math.ease_in_out_back(0, 1, 0.25)", half);
        Expect("math.ease_in_out_back(0, 1, 0.75)", 1 - half);
        Expect("math.ease_in_out_back(0, 1, v.t)", half, [](auto& s) { s.variables["t"] = Value::Num(0.25); });
        Expect("math.ease_in_out_back(0, 1, v.t)", 1 - half, [](auto& s) { s.variables["t"] = Value::Num(0.75); });
        Expect("math.sinh(0) + math.cosh(0) + math.tanh(0)", 1);
        Expect("math.sin(v.a) * 2", 1.0,
               [](auto& s) { s.variables["a"] = Value::Num(30); });
    }

    void FloatingPoint() {
        // Keep the original nonfinite/denormal suite for the explicit double mode.
        const auto Expect = [](const std::string& source, double want, const Setup& setup = {}) {
            auto expr = molang::Expr::Parse(source, {.bedrockNumbers = false});
            molang::Scope s;
            if (setup) setup(s);
            if (!Same(expr->Number(s), want) || !Same(expr->NumberInterpreted(s), want))
                Fail("double precision " + source);
        };
        Expect("0 * -1", -0.0);
        Expect("-0 == 0", 1);
        Expect("math.sqrt(-1)", 0);
        Expect("math.ln(0)", -std::numeric_limits<double>::infinity());
        Expect("math.ln(-1) == math.ln(-1)", 0);
        Expect("math.ln(-1) != math.ln(-1)", 1);
        Expect("math.ln(-1) ? 1 : 2", 1);
        Expect("!math.ln(-1)", 0);
        Expect("math.exp(1000) > 99999", 1);
        Expect("math.exp(1000) - math.exp(1000) == 0", 0);
        Expect("math.min(math.ln(-1), 1) == 1", 0);
        Expect("math.max(1, math.ln(-1)) == 1", 1);
        Expect("math.floor(-0.5)", -1);
        Expect("math.ceil(-0.5)", -0.0);
        Expect("math.round(-0.3)", -0.0);
        Expect("math.abs(0 * -1)", 0);
        Expect("1 / v.tiny", 0, [](auto& s) { s.variables["tiny"] = Value::Num(0.0); });
        Expect("v.d * 2", 1e-323, [](auto& s) { s.variables["d"] = Value::Num(5e-324); });
        Expect("v.d * 0.5", 0, [](auto& s) { s.variables["d"] = Value::Num(5e-324); });
    }

    void Random() {
        molang::Scope a, b, c;
        a.random.Seed(1);
        b.random.Seed(1);
        c.random.Seed(2);
        auto e = molang::Expr::Parse("math.random(0, 100)");
        const double x = e->Number(a), y = e->Number(b), z = e->Number(c);
        if (x != y)
            Fail("equal seeds gave different random values");
        if (x == z)
            Fail("different seeds gave equal random values");
        // Interpreter and VM consume the same sequence.
        molang::Scope d, f;
        d.random.Seed(9);
        f.random.Seed(9);
        auto dice = molang::Expr::Parse("math.die_roll(3, 1, 6) + math.random_integer(1, 6) * 100");
        for (int i = 0; i < 100; ++i)
            if (dice->Number(d) != dice->NumberInterpreted(f))
                Fail("random sequence differs between VM and interpreter");
        molang::Scope r;
        for (int i = 0; i < 2000; ++i) {
            const double v = molang::Expr::Parse("math.random_integer(2, 5)")->Number(r);
            if (v < 2 || v > 5 || v != std::floor(v))
                Fail("random_integer out of range");
            const double u = molang::Expr::Parse("math.random(-1, 1)")->Number(r);
            if (u < -1 || u > 1)
                Fail("random out of range");
            const double k = molang::Expr::Parse("math.die_roll_integer(3, 1, 2)")->Number(r);
            if (k < 3 || k > 6 || k != std::floor(k))
                Fail("die_roll_integer out of range");
        }
    }

    void Caching() {
        Host host;
        molang::Scope s;
        s.host = &host;
        s.cacheQueries = true;
        auto e = molang::Expr::Parse("q.x + q.x");
        e->Number(s);
        e->Number(s);
        if (host.calls != 1)
            Fail("non-volatile query not cached: " + std::to_string(host.calls) + " calls");
        host.calls = 0;
        auto v = molang::Expr::Parse("q.anim_time");
        v->Number(s);
        v->Number(s);
        if (host.calls != 2)
            Fail("volatile query was cached");
        // Identical source text compiles once and is shared.
        if (molang::Expr::Parse("v.a+1") != molang::Expr::Parse("v.a+1"))
            Fail("identical expressions were not shared");
        if (molang::Expr::Parse("v.a + 1") != molang::Expr::Parse("variable.A+1"))
            Fail("equivalent expressions were not deduplicated");
        molang::CompileOptions shallow;
        shallow.maxDepth = 2;
        if (molang::Expr::Parse("((((v.a))))", shallow)->Ok() || !molang::Expr::Parse("((((v.a))))")->Ok())
            Fail("expressions with other options were shared");
        for (double number : {1.0, -0.0, 1e-7, 1e300, 0.1}) {
            auto single = molang::Expr::Constant(number);
            const float expected = static_cast<float>(number);
            if (!Same(single->Number(s), std::isfinite(expected) ? expected : 0.f))
                Fail("default constant " + std::to_string(number));
            auto constant = molang::Expr::Constant(number, {.bedrockNumbers = false});
            if (!constant->IsConstant() || !Same(constant->Number(s), number) || !Same(constant->Eval(s).n, number))
                Fail("wrong constant for " + std::to_string(number));
            if (constant != molang::Expr::Constant(number, {.bedrockNumbers = false}))
                Fail("equal constants were not shared");
        }
    }

    // A host that resolves query names once sees the arguments of the text.
    void QueriesById() {
        struct ById final : molang::Host {
            molang::Symbol known = molang::Intern("length");
            bool QueryById(molang::Symbol id, molang::QueryCode, const molang::Args& args, Value& out) override {
                if (id != known)
                    return false;
                out = Value::Num(0);
                for (const Value& arg : args)
                    out.n += arg.isString ? static_cast<double>(arg.s.size()) : arg.n;
                return true;
            }
        } host;
        for (const auto& [text, expected] : {std::pair{"q.length", 0.0},
                                             {"q.length(2, 3)", 5.0},
                                             {"q.length('four', 3)", 7.0},
                                             {"q.length('four') == 4 ? 'yes' : 'no'", 0.0},
                                             {"q.other('four') + 1", 1.0}}) {
            molang::Scope s;
            s.host = &host;
            auto e = molang::Expr::Parse(text);
            if (!Same(e->Number(s), expected) || !Same(e->NumberInterpreted(s), expected))
                Fail(std::string("query by symbol differs for '") + text + "'");
        }
    }

    void Variables() {
        molang::VariableTable table;
        std::vector<molang::Symbol> names;
        std::vector<double> numbers;
        for (int i = 0; i < 20; ++i) {
            names.push_back(molang::Intern("assigned_" + std::to_string(i)));
            numbers.push_back(i * 0.5);
        }
        table["old"] = Value::Num(1);
        table["text"] = Value::Str("a");
        table["structure"].MemberRef(names[0]) = Value::Num(2);
        for (const size_t count : {size_t{3}, names.size(), size_t{16}, size_t{0}, size_t{5}}) {
            table.AssignNumbers(std::span(names).first(count), std::span(numbers).first(count));
            if (table.size() != count || table.contains("old") || table.contains("text"))
                Fail("assigned numbers kept old names");
            for (size_t i = 0; i < names.size(); ++i) {
                const Value* v = table.Find(names[i]);
                if ((v != nullptr) != (i < count) || (v && (!v->IsNumber() || v->n != numbers[i])))
                    Fail("assigned number " + std::to_string(i) + " of " + std::to_string(count));
            }
            table["text"] = Value::Str("a");
        }
    }

    void Invalid() {
        ExpectInvalid("1 +");
        ExpectInvalid("(1");
        ExpectInvalid("1 2");
        ExpectInvalid("'unterminated");
        ExpectInvalid("v.");
        ExpectInvalid("v.x = ");
        ExpectInvalid("1 = 2");
        ExpectInvalid("loop(1)");
        ExpectInvalid("#");
        ExpectInvalid(std::string(5000, '(') + "1" + std::string(5000, ')'));
        ExpectInvalid(std::string(70000, '1'));
        Expect("", 0);
        Expect(";;", 0);
    }

    void Traits() {
        auto t = molang::Expr::Parse("v.a = q.x; return math.random(0, 1);")->GetTraits();
        if (!t.writesVariables || !t.readsQueries || !t.random || t.constant)
            Fail("traits misclassified");
        if (!molang::Expr::Parse("math.sin(90) * 2 + 1")->IsConstant())
            Fail("constant expression not folded");
        if (molang::Expr::Parse("math.random(0, 1)")->IsConstant())
            Fail("random expression folded");
        if (!molang::Expr::Parse("v.a * 2 + q.b")->Batch())
            Fail("simple expression should be batchable");
        if (molang::Expr::Parse("q.test(v.a)")->Batch())
            Fail("query with dynamic arguments must not be batchable");
    }
}

int main() {
    Arithmetic();
    Logic();
    ShortCircuit();
    Identifiers();
    Coalesce();
    Statements();
    Loops();
    Structures();
    Strings();
    Arrays();
    MathFunctions();
    FloatingPoint();
    Random();
    Caching();
    QueriesById();
    Variables();
    Invalid();
    Traits();
    return Finish("conformance");
}
