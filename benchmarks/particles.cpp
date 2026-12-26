#include <molang/molang.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

using namespace molang;

// Particle columns backed by separate arrays, following DataParticles.
int main() {
    constexpr size_t n = 4097;
    std::vector<double> age(n), lifetime(n), out(n);
    std::vector<ExprPtr> expressions;
    for (const char* s : {"v.particle_age / v.particle_lifetime * 2",
                          "1 - math.clamp(v.particle_age / v.particle_lifetime,0,1)",
                          "math.lerp(0.5, 2, v.particle_age / v.particle_lifetime)",
                          "math.hermite_blend(v.particle_age / v.particle_lifetime)"}) {
        auto e = Expr::Parse(s, {.bedrockNumbers = true});
        if (!e->Ok() || !e->Batch() || e->Batch()->inputs.size() != 2) return 1;
        expressions.push_back(e);
    }
    std::vector<double> times;
    double sum = 0;
    for (size_t frame = 0; frame < 1050; ++frame) {
        const auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < n; ++i) {
            age[i] = (i + frame) % 1024;
            lifetime[i] = 1024 + (i % 13);
        }
        for (const auto& e : expressions) {
            const double* inputs[2];
            for (size_t j = 0; j < 2; ++j)
                inputs[j] = SymbolName(e->Batch()->inputs[j].id) == "particle_age" ? age.data() : lifetime.data();
            if (!e->EvaluateColumns({n, inputs, {}}, out)) return 2;
            for (auto x : out) sum += x;
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (frame >= 50) times.push_back(std::chrono::duration<double,std::micro>(elapsed).count());
    }
    std::sort(times.begin(), times.end());
    std::printf("columns us/frame median %.2f p99 %.2f checksum %.12g\n",times[500],times[989],sum);
}
