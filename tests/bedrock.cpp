#include "Support.hpp"
#include <limits>

using namespace molang;
using test::Fail;

namespace {
    struct Game final : Host {
        int calls = 0;
        bool Volatile(const std::string& name) const override { return name == "tick"; }
        bool Query(const std::string& name, const Args& args, Value& out) override {
            ++calls;
            if (name == "bone_orientation_trs") {
                out = Value::Struct();
                out.MemberRef(Intern("r")).MemberRef(Intern("y")) = Value::Num(19);
            } else if (name == "nested") {
                const double before = args.at(0).n;
                Scope inner;
                inner.host = this;
                auto nested = Expr::Parse("q.test(9)")->Number(inner);
                out = Value::Num(before + args.at(0).n + nested);
            } else if (name == "test") {
                out = args.at(0);
            } else if (name == "tick") {
                out = Value::Num(calls);
            } else {
                out = Value::Num(5);
            }
            return true;
        }
    };
}

int main() {
    for (auto src : {"math.random(-0.9,-0.5)", "math.random(35,10)", "math.random(-300000000000000000000000000000000000000,300000000000000000000000000000000000000)"}) {
        auto expr = Expr::Parse(src);
        if (!expr->Ok()) Fail(src);
        Scope fast, slow;
        fast.random.Seed(42);
        slow.random.Seed(42);
        for (int i = 0; i < 1024; ++i)
            if (expr->Number(fast) != expr->NumberInterpreted(slow)) Fail(src);
        if (fast.random.Next() != slow.random.Next()) Fail("RNG consumption");
    }
#define MOLANG_QUERY(code, name) if (ResolveQuery(name) != QueryCode::code) Fail(name);
#include <molang/QueryList.inc>
#undef MOLANG_QUERY
    if (ResolveQuery("mod_query") != QueryCode::Unknown) Fail("unknown query");
    test::Expect("q.any('X','x','X')", 1);
    test::Expect("q.all('X','x','X')", 0);
    test::Expect("q.all(2,1+1,2,2)", 1);
    test::Expect("q.any(1,1)", 0);
    test::Expect("q.count(q.list, 'text', 7)", 5);
    test::Expect("q.approx_eq(1, 1.0000001)", 0);
    test::Expect("q.approx_eq(1, 1.00000001)", 1);
    test::Expect("16777216 + 1 - 16777216", 0);
    test::Expect("math.lerprotate(0,180,0.5)", -90);
    test::Expect("math.ease_in_expo(0,1,0)", 1.f/1024);
    test::Expect("math.ease_out_expo(0,1,1)", 1.f-1.f/1024);
    test::Expect("math.ease_in_quad(0,1,2)", 4);
    test::Expect("1 / 0.0000001", 0);
    test::Expect("1 / 0.00000011920928955078125", 8388608);
    test::Expect("1 / v.tiny", 0, [](Scope& s) { s.variables["tiny"] = Value::Num(1e-8); });
    test::Expect("math.asin(1.0001)", 90);
    test::Expect("math.acos(-1.0001)", 180);
    test::Expect("math.asin(1.01)", 0);
    test::Expect("math.cos(90)", std::cos(90.f * .01745329238474369f));
    test::Expect("math.ln(-1) == 0", 1);
    test::ExpectInvalid("math.sin()");
    test::ExpectInvalid("math.lerp(1,2)");
    test::ExpectInvalid("math.min(1,2,3)");
    Scope world;
    world.worldTicks = 24000;
    if (Expr::Parse("q.day")->Number(world) != 1.25 ||
        Expr::Parse("q.time_of_day")->Number(world) != .25 ||
        Expr::Parse("q.moon_phase")->Number(world) != 1 ||
        Expr::Parse("q.moon_brightness")->Number(world) != .75)
        Fail("world clock");
    QueryValues snapshot;
    snapshot.Set(QueryCode::Health, 20);
    world.queryValues = &snapshot;
    auto health = Expr::Parse("q.health * 0.5");
    if (health->Number(world) != 10 || health->NumberInterpreted(world) != 10)
        Fail("snapshot");
    snapshot.clear();
    if (health->Number(world) != 0) Fail("stale snapshot");
    test::Expect("q.approx_eq(1, 1, 1.1)", 0);
    test::Expect("q.in_range(5, 2, 5)", 1);
    test::Expect("q.in_range(1, 2, 5)", 0);
    test::Expect("q.count(q.combine_entities(v.a, v.b, v.a, 0))", 2, [](Scope& s) {
        s.variables["a"] = Value::Entity({s.host, nullptr, 1});
        s.variables["b"] = Value::Array({s.variables["a"], Value::Entity({s.host, nullptr, 2})});
    });
    test::Expect("1", 1);
    test::ExpectInvalid("1#");
    test::ExpectInvalid("q.test(0).");
    test::Expect("q.test(0)", 17);
    test::Expect("v.list[0].x", 11, [](Scope& s) {
        auto item = Value::Struct();
        item.MemberRef(Intern("x")) = Value::Num(11);
        s.variables["list"] = Value::Array({item});
    });
    Game game;
    Scope scope;
    scope.host = &game;
    if (Expr::Parse("q.bone_orientation_trs('arm').r.y")->Number(scope) != 19)
        Fail("query result path");
    if (Expr::Parse("q.nested(4)")->Number(scope) != 17) Fail("recursive query");
    CompileOptions opts;
    opts.minEngineVersion = 11740;
    for (auto text : {"1 ? 0 : 1 ? 4 : 5", "1 || 0 && 0", "2 == 1 < 2"}) {
        auto old = Expr::Parse(text, opts);
        auto modern = Expr::Parse(text);
        if (!old->Ok() || old->Number(scope) == modern->Number(scope)) Fail(text);
    }
    opts = {};
    opts.bedrockNumbers = true;
    scope.variables["x"] = Value::Num(16777216);
    for (auto src : {"16777216 + 1 - 16777216", "v.x + 1 - v.x", "math.ln(-1)", "math.pow(10, 50)",
                     "t.a = v.x + 1; return t.a - v.x;", "q.test(v.x+1) - v.x"}) {
        auto e = Expr::Parse(src, opts);
        if (!e->Ok() || e->Number(scope) != 0 || e->NumberInterpreted(scope) != 0)
            Fail(src);
    }
    if (Expr::Parse("v.x + 1 - v.x", {.bedrockNumbers = false})->Number(scope) != 1) Fail("numeric options cache");
    std::vector<Scope> scopes(32, scope);
    std::vector<double> values(scopes.size());
    for (auto& s : scopes) s.cacheQueries = true;
    game.calls = 0;
    auto e = Expr::Parse("q.health * 2");
    for (int i = 0; i < 2; ++i)
        if (!e->EvaluateBatch(scopes, values) || values.back() != 10) Fail("batch query");
    if (game.calls != 32) Fail("batch cache reuse");
    game.calls = 0;
    e = Expr::Parse("q.tick + q.tick");
    if (!e->EvaluateBatch(scopes, values) || values.front() != 3 || game.calls != 64)
        Fail("volatile callback multiplicity");
    game.calls = 0;
    e = Expr::Parse("v.missing && q.tick");
    if (!e->EvaluateBatch(scopes, values) || values.front() != 0 || game.calls)
        Fail("short circuit must skip callbacks");
    e = Expr::Parse("v.x + 1 - v.x", opts);
    if (!e->EvaluateBatch(scopes, values) || values.back() != 0) Fail("binary32 batch");
    return test::Finish("bedrock");
}
