// Compare two copies of the same compiled graph, including a scalar tail.
#include <molang/molang.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    using namespace molang;
    ExprPtr roots[] = {Expr::Parse("v.age * 2 + 1"), Expr::Parse("v.age * 2 + 1 - v.phase"),
                       Expr::Parse("v.phase * (v.age * 2 + 1)")};
    auto portable = FloatProgram::Compile(roots);
    auto native = FloatProgram::Compile(roots);
    if (!portable || !native) return 1;
    if (!native->PrepareNative()) {
        std::puts("Native kernel unavailable");
        return 0;
    }
    for (size_t n : {33, 129, 4097}) {
        std::vector<float> a(n), b(n), x(n * 3), y(n * 3);
        for (size_t i = 0; i < n; ++i) {
            a[i] = (i % 120) / 60.f;
            b[i] = (i % 17) / 17.f;
        }
        const float* in[] = {a.data(), b.data()};
        std::vector<double> times[2];
        for (int sample = 0; sample < 105; ++sample) {
            for (int order = 0; order < 2; ++order) {
                int index = order ^ (sample & 1);
                auto* dst = (index ? y : x).data();
                float* out[] = {dst, dst + n, dst + 2 * n};
                const auto& graph = index ? native : portable;
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < 128; ++i)
                    if (!graph->Run(n, in, out)) return 2;
                auto elapsed = std::chrono::steady_clock::now() - start;
                if (sample >= 5)
                    times[index].push_back(std::chrono::duration<double, std::nano>(elapsed).count() / 128);
            }
            if (std::memcmp(x.data(), y.data(), x.size() * sizeof(float))) return 3;
        }
        for (auto& values : times) std::sort(values.begin(), values.end());
        std::printf("%zu lanes, median ns portable %.2f native %.2f, p99 %.2f %.2f\n", n,
                    times[0][49], times[1][49], times[0][98], times[1][98]);
    }
}
