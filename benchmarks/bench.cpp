// Standalone expression benchmarks. Reports nanoseconds per evaluated lane for
// each backend; these are expression-throughput numbers, not game FPS.
// Usage: molang-bench [--json file] [--quick]
#include <molang/gpu.hpp>
#include <molang/molang.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef MOLANG_BENCH_ORIGINAL
double OriginalBench(const std::string& text, const std::vector<std::pair<std::string, std::vector<double>>>& vars,
                     const std::vector<std::pair<std::string, std::vector<double>>>& queries, size_t lanes, int mode,
                     double& checksum);
#endif

namespace {
    using Clock = std::chrono::steady_clock;
    using Columns = std::vector<std::pair<std::string, std::vector<double>>>;

    struct Case {
        const char* name;
        const char* text;
    };

    const Case kCases[] = {
        {"simple", "v.x * 2 + 3"},
        {"complex", "(v.a * v.b + v.c) / (v.d - v.a * 0.5) + v.e * v.e - v.b"},
        {"trig", "math.sin(q.anim_time * 90) * 30 + math.cos(v.a * 45) * 10"},
        {"variables", "v.a + v.b + v.c + v.d + v.e + v.f + v.g + v.h"},
        {"queries", "q.ground_speed * q.modified_move_speed + q.vertical_speed * q.delta_time"},
        {"conditional", "v.a > 0 ? v.b : v.c"},
        {"branchy", "v.a > 0 ? (v.b > 0 ? v.c : -v.c) : (v.d < 0 ? math.abs(v.d) : v.e)"},
        {"stateful", "v.counter = v.counter + 1; return v.counter * 2;"},
        {"animation", "math.cos(q.modified_distance_moved * 38.17) * 80.0 * q.modified_move_speed"},
        {"render_controller", "q.is_baby ? 0.5 : (v.attack_time > 0 && q.is_on_ground ? 1 : 0)"},
        {"particle", "math.clamp(v.particle_age / v.particle_lifetime, 0, 1) * 2 + v.particle_random_1 * 0.2"},
        {"loop", "t.s = 0; loop(8, { t.s = t.s + v.a * 0.5; }); return t.s;"},
    };

    struct Host final : molang::Host {
        const Columns* queries = nullptr;
        size_t lane = 0;
        bool Query(const std::string& name, const molang::Args&, molang::Value& out) override {
            for (const auto& [n, v] : *queries)
                if (n == name) {
                    out = molang::Value::Num(v[lane]);
                    return true;
                }
            return false;
        }
        Status QueryNumber(molang::Symbol id, molang::QueryCode, std::span<const double>, double& out) override {
            const std::string& name = molang::SymbolName(id);
            for (const auto& [n, v] : *queries)
                if (n == name) {
                    out = v[lane];
                    return Status::Number;
                }
            return Status::Missing;
        }
    };

    std::mt19937_64 rng(42);

    std::vector<double> Random(size_t n) {
        std::vector<double> v(n);
        for (auto& x : v)
            x = std::uniform_real_distribution<double>(-10, 10)(rng);
        return v;
    }

    template <class F> double Best(F&& f, int reps, size_t lanes) {
        double best = 1e300;
        for (int r = 0; r < reps; ++r) {
            const auto start = Clock::now();
            f();
            best = std::min(best, std::chrono::duration<double, std::nano>(Clock::now() - start).count());
        }
        return best / static_cast<double>(lanes);
    }

    FILE* json = nullptr;
    bool firstRow = true;

    void Report(const char* bench, const char* backend, size_t lanes, double ns) {
        if (ns < 0)
            return;
        std::printf("%-18s %-14s %8zu lanes %10.2f ns/lane %10.1f M lanes/s\n", bench, backend, lanes, ns, 1e3 / ns);
        if (json) {
            std::fprintf(json, "%s\n  {\"benchmark\": \"%s\", \"backend\": \"%s\", \"lanes\": %zu, \"ns_per_lane\": %.4f}",
                         firstRow ? "" : ",", bench, backend, lanes, ns);
            firstRow = false;
        }
    }

    void RunCase(const Case& c, size_t lanes, int reps, const std::shared_ptr<molang::gpu::Device>& gpu) {
        auto expr = molang::Expr::Parse(c.text);
        Columns vars, queries;
        // Discover inputs by name from the source text.
        const char* names[] = {"x", "a", "b", "c", "d", "e", "f", "g", "h", "counter", "attack_time",
                               "particle_age", "particle_lifetime", "particle_random_1"};
        for (const char* n : names)
            if (std::strstr(c.text, ("v." + std::string(n)).c_str()))
                vars.emplace_back(n, Random(lanes));
        const char* qnames[] = {"anim_time", "ground_speed", "modified_move_speed", "vertical_speed", "delta_time",
                                "modified_distance_moved", "is_baby", "is_on_ground"};
        for (const char* n : qnames)
            if (std::strstr(c.text, ("q." + std::string(n)).c_str()))
                queries.emplace_back(n, Random(lanes));
        double checksum = 0;
        std::vector<Host> hosts(lanes);
        std::vector<molang::Scope> scopes(lanes);
        const auto reset = [&] {
            for (size_t k = 0; k < lanes; ++k) {
                hosts[k].queries = &queries;
                hosts[k].lane = k;
                scopes[k].host = &hosts[k];
                scopes[k].variables.clear();
                for (const auto& [n, v] : vars)
                    scopes[k].variables[n] = molang::Value::Num(v[k]);
            }
        };
        reset();
        std::vector<double> out(lanes);
#ifdef MOLANG_BENCH_ORIGINAL
        Report(c.name, "original-tree", lanes, OriginalBench(c.text, vars, queries, lanes, 0, checksum));
        Report(c.name, "original-vm", lanes, OriginalBench(c.text, vars, queries, lanes, 1, checksum));
        Report(c.name, "original-batch", lanes, OriginalBench(c.text, vars, queries, lanes, 2, checksum));
#endif
        Report(c.name, "reference", lanes, Best([&] {
                   for (size_t k = 0; k < lanes; ++k)
                       out[k] = expr->NumberInterpreted(scopes[k]);
               }, reps, lanes));
        reset();
        Report(c.name, "bytecode-vm", lanes, Best([&] {
                   for (size_t k = 0; k < lanes; ++k)
                       out[k] = expr->Number(scopes[k]);
               }, reps, lanes));
        reset();
        const auto* sig = expr->Batch();
        if (!sig)
            return;
        // Structure-of-arrays columns in signature order.
        std::vector<std::vector<double>> in;
        for (const auto& input : sig->inputs) {
            const Columns& source = input.kind == molang::BatchInput::Kind::Query ? queries : vars;
            const std::string& name = molang::SymbolName(input.id);
            std::vector<double> col(lanes, 0.0);
            for (const auto& [n, v] : source)
                if (n == name)
                    col = v;
            in.push_back(std::move(col));
        }
        std::vector<const double*> inPtr;
        for (auto& v : in)
            inPtr.push_back(v.data());
        std::vector<std::vector<double>> outCols(sig->outputs.size(), std::vector<double>(lanes));
        std::vector<double*> outPtr;
        for (auto& v : outCols)
            outPtr.push_back(v.data());
        molang::BatchColumns cols;
        cols.count = lanes;
        cols.inputs = inPtr;
        cols.outputs = outPtr;
        using molang::Backend;
        Report(c.name, "scalar-batch", lanes, Best([&] { expr->EvaluateColumns(cols, out, Backend::Scalar); }, reps, lanes));
        for (const auto& k : molang::diagnostics::SimdKernels())
            if (k != "scalar" && molang::diagnostics::RunSimdKernel(*expr, k, cols, out))
                Report(c.name, ("simd-" + k).c_str(), lanes,
                       Best([&] { molang::diagnostics::RunSimdKernel(*expr, k, cols, out); }, reps, lanes));
        if (expr->EvaluateColumns(cols, out, Backend::JIT))
            Report(c.name, "jit-avx", lanes, Best([&] { expr->EvaluateColumns(cols, out, Backend::JIT); }, reps, lanes));
        Report(c.name, "automatic", lanes,
               Best([&] { expr->EvaluateColumns(cols, out, Backend::Automatic); }, reps, lanes));
        if (gpu && gpu->Dispatch(*expr, cols, out))
            Report(c.name, gpu->Software() ? "opencl-software" : "opencl-gpu", lanes,
                   Best([&] { gpu->Dispatch(*expr, cols, out); }, std::max(2, reps / 4), lanes));
        for (double v : out)
            checksum += v;
        static volatile double sink;
        sink = checksum;
    }

    void Compilation() {
        std::vector<std::string> sources;
        for (int i = 0; i < 4000; ++i)
            sources.push_back("math.sin(q.anim_time * " + std::to_string(i % 1000) + ") * v.a + v.b * " +
                              std::to_string(i % 37) + (i % 3 ? " - q.ground_speed" : ""));
        molang::ExpressionCache cache;
        const auto start = Clock::now();
        for (const auto& s : sources)
            cache.Get(s);
        const double cold = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        const auto warmStart = Clock::now();
        for (const auto& s : sources)
            cache.Get(s);
        const double warm = std::chrono::duration<double, std::micro>(Clock::now() - warmStart).count();
        const auto stats = cache.GetStats();
        std::printf("compilation: %zu expressions (%zu unique), cold %.2f us/expr, warm %.3f us/expr\n",
                    sources.size(), stats.size, cold / sources.size(), warm / sources.size());
        if (json) {
            std::fprintf(json, ",\n  {\"benchmark\": \"compile\", \"cold_us\": %.3f, \"warm_us\": %.4f}",
                         cold / sources.size(), warm / sources.size());
        }
    }

    void Threads(size_t lanes) {
        auto expr = molang::Expr::Parse("math.clamp(v.a * 0.5 + v.b, -1, 1) * 90 + (v.c > 0 ? v.a : v.b)");
        const auto* sig = expr->Batch();
        std::vector<std::vector<double>> in(sig->inputs.size());
        for (auto& v : in)
            v = Random(lanes);
        std::vector<double> out(lanes);
        const unsigned workers = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned threads : {1u, workers}) {
            const double ns = Best([&] {
                std::vector<std::thread> pool;
                const size_t chunk = (lanes + threads - 1) / threads;
                for (unsigned t = 0; t < threads; ++t)
                    pool.emplace_back([&, t] {
                        const size_t begin = t * chunk, end = std::min(lanes, begin + chunk);
                        std::vector<const double*> p;
                        for (auto& v : in)
                            p.push_back(v.data() + begin);
                        molang::BatchColumns c;
                        c.count = end - begin;
                        c.inputs = p;
                        expr->EvaluateColumns(c, std::span<double>(out.data() + begin, end - begin));
                    });
                for (auto& t : pool)
                    t.join();
            }, 9, lanes);
            Report("threads", (std::to_string(threads) + "-thread").c_str(), lanes, ns);
        }
    }
}

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick"))
            quick = true;
        else if (!std::strcmp(argv[i], "--json") && i + 1 < argc)
            json = std::fopen(argv[++i], "w");
    }
    molang::InitializeBackends();
    auto gpu = molang::gpu::DefaultDevice();
    if (!gpu)
        gpu = molang::gpu::CreateOpenCLDevice(true);
    const auto& cpu = molang::HostCpu();
    std::printf("cpu: sse2=%d sse4.1=%d avx=%d avx2=%d avx512f=%d neon=%d; selected simd: %s; gpu: %s\n", cpu.sse2,
                cpu.sse41, cpu.avx, cpu.avx2, cpu.avx512f, cpu.neon, molang::SelectedSimd(),
                gpu ? gpu->Name() : "none");
    if (json)
        std::fprintf(json, "{\"selected_simd\": \"%s\", \"results\": [", molang::SelectedSimd());
    const std::vector<size_t> sizes = quick ? std::vector<size_t>{1024} : std::vector<size_t>{64, 1024, 65536};
    for (size_t lanes : sizes)
        for (const auto& c : kCases)
            RunCase(c, lanes, quick ? 5 : (lanes > 10000 ? 7 : 31), gpu);
    Compilation();
    Threads(quick ? 65536 : 1 << 20);
    if (json) {
        std::fprintf(json, "\n]}\n");
        std::fclose(json);
    }
}
