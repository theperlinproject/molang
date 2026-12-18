#pragma once
#include <molang/gpu.hpp>
#include <molang/molang.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace test {
    using molang::Value;

    inline int failures = 0;

    inline bool Same(double a, double b) {
        if (std::isnan(a) && std::isnan(b))
            return true;
        return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b);
    }

    inline void Fail(const std::string& what) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }

    inline int Finish(const char* name) {
        if (failures) {
            std::fprintf(stderr, "%s: %d failure(s)\n", name, failures);
            return 1;
        }
        std::printf("%s: passed\n", name);
        return 0;
    }

    struct Host final : molang::Host {
        int calls = 0;
        double x = 1.5, y = -2.25;
        molang::VariableTable other;
        Host* peer = nullptr;

        bool Query(const std::string& name, const molang::Args& args, Value& out) override {
            ++calls;
            if (name == "test") {
                out = Value::Num(17 + (args.empty() ? 0 : args[0].n));
                return true;
            }
            if (name == "x") {
                out = Value::Num(x);
                return true;
            }
            if (name == "y") {
                out = Value::Num(y);
                return true;
            }
            if (name == "name") {
                out = Value::Str("steve");
                return true;
            }
            if (name == "list") {
                out = Value::Array({Value::Num(1), Value::Num(2), Value::Num(3)});
                return true;
            }
            if (name == "entity") {
                out = Value::Entity({peer ? peer : this, &other, 42});
                return true;
            }
            if (name == "health") {
                out = Value::Num(5);
                return true;
            }
            if (name == "anim_time") {
                out = Value::Num(calls);
                return true;
            }
            return false;
        }

        bool Volatile(const std::string& name) const override {
            return name == "anim_time";
        }

        bool Context(const std::string& name, Value& out) override {
            if (name == "slot") {
                out = Value::Num(4);
                return true;
            }
            if (name == "label") {
                out = Value::Str("main_hand");
                return true;
            }
            return false;
        }
    };

    using Setup = std::function<void(molang::Scope&)>;

    // Evaluates on the VM and the reference interpreter, and on every batch
    // backend when the expression is batchable; all must agree bit for bit.
    inline Value Evaluate(const std::string& text, const Setup& setup = {}, Host* hostOverride = nullptr) {
        auto expr = molang::Expr::Parse(text);
        Host host;
        host.other["hp"] = Value::Num(20);
        Host* h = hostOverride ? hostOverride : &host;
        molang::Scope vmScope, refScope;
        for (molang::Scope* s : {&vmScope, &refScope}) {
            s->host = h;
            if (setup)
                setup(*s);
        }
        const Value vm = expr->Eval(vmScope);
        const Value ref = expr->EvalReference(refScope);
        if (vm.isString != ref.isString || vm.s != ref.s || !Same(vm.n, ref.n))
            Fail("vm/reference mismatch for '" + text + "': " + std::to_string(vm.n) + " vs " + std::to_string(ref.n));
        for (auto it = refScope.variables.begin(); it != refScope.variables.end(); ++it) {
            const Value* v = vmScope.variables.Find(it.id());
            const Value& expect = (*it).second;
            if (!v || !Same(v->n, expect.n) || v->isString != expect.isString)
                Fail("variable '" + molang::SymbolName(it.id()) + "' differs after '" + text + "'");
        }
        if (vmScope.variables.size() != refScope.variables.size())
            Fail("variable count differs after '" + text + "'");
        const auto* signature = expr->Batch();
        if (signature && signature->outputs.empty() && !ref.isString) {
            std::vector<molang::Scope> scopes(5);
            for (auto& s : scopes) {
                s.host = h;
                if (setup)
                    setup(s);
            }
            std::vector<double> out(scopes.size());
            using molang::Backend;
            for (Backend b : {Backend::Automatic, Backend::Scalar, Backend::Bytecode, Backend::SIMD, Backend::JIT}) {
                std::fill(out.begin(), out.end(), 12345.0);
                if (!expr->EvaluateBatch(scopes, out, b))
                    continue;
                for (double v : out)
                    if (!Same(v, ref.n))
                        Fail(std::string("batch backend ") + molang::BackendName(b) + " differs for '" + text +
                             "': " + std::to_string(v) + " vs " + std::to_string(ref.n));
            }
        }
        return ref;
    }

    inline void Expect(const std::string& text, double expected, const Setup& setup = {}) {
        const Value v = Evaluate(text, setup);
        if (v.isString || !Same(v.n, expected))
            Fail("'" + text + "' = " + (v.isString ? "'" + v.s + "'" : std::to_string(v.n)) + ", expected " +
                 std::to_string(expected));
    }

    inline void ExpectString(const std::string& text, const std::string& expected, const Setup& setup = {}) {
        const Value v = Evaluate(text, setup);
        if (!v.isString || v.s != expected)
            Fail("'" + text + "' = '" + v.s + "', expected '" + expected + "'");
    }

    inline void ExpectInvalid(const std::string& text) {
        auto expr = molang::Expr::Parse(text);
        if (expr->Ok())
            Fail("'" + text + "' should not parse");
        molang::Scope s;
        if (expr->Number(s) != 0)
            Fail("invalid '" + text + "' should evaluate to 0");
    }
}
