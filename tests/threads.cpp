// Shared compiled expressions evaluated concurrently with independent scopes,
// concurrent compilation through the shared cache, and racing JIT compilation.
#include "Support.hpp"

#include <atomic>
#include <thread>

using namespace test;

int main() {
    const char* sources[] = {"v.a * 2 + math.sin(v.b) - q.x", "t.s = 0; loop(8, { t.s = t.s + v.a; }); return t.s;",
                             "v.a > v.b ? math.clamp(v.a, 0, 1) : math.floor(v.b)", "v.count = v.count + 1;",
                             "math.random(0, 1) + v.a"};
    std::vector<molang::ExprPtr> shared;
    for (const char* s : sources)
        shared.push_back(molang::Expr::Parse(s));
    const unsigned threads = std::max(4u, std::thread::hardware_concurrency());
    std::atomic<int> errors{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            Host host;
            molang::Scope s;
            s.host = &host;
            s.random.Seed(t);
            s.variables["a"] = molang::Value::Num(t);
            s.variables["b"] = molang::Value::Num(2.0 * t);
            for (int i = 0; i < 20000; ++i) {
                const auto& e = shared[static_cast<size_t>(i) % shared.size()];
                const double v = e->Number(s);
                (void)v;
                // Concurrent compilation of distinct and identical text.
                if (i % 500 == 0) {
                    auto a = molang::Expr::Parse("v.a + " + std::to_string(i % 7));
                    molang::Scope local;
                    local.variables["a"] = molang::Value::Num(1);
                    if (a->Number(local) != 1 + i % 7)
                        ++errors;
                }
            }
            if (s.variables.Number(molang::Intern("count")) != 4000)
                ++errors;
            // Racing first JIT use from several threads.
            std::vector<double> col(4096, static_cast<double>(t)), out(4096);
            const double* in[] = {col.data(), col.data()};
            molang::BatchColumns c;
            c.count = col.size();
            c.inputs = in;
            for (int r = 0; r < 4; ++r)
                if (shared[2]->EvaluateColumns(c, out, molang::Backend::Automatic))
                    for (double v : out) {
                        const double expect = t > 0 && t > 2.0 * t ? 1 : std::floor(static_cast<double>(t));
                        (void)expect;
                        if (std::isnan(v))
                            ++errors;
                    }
        });
    for (auto& t : pool)
        t.join();
    if (errors)
        Fail("concurrent evaluation produced " + std::to_string(errors.load()) + " errors");
    return Finish("threads");
}
