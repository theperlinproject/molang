// Adapter for the previous engine, compiled with its namespace renamed.
#include "molang/molang.hpp"

#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace {
    struct Host : molang::Host {
        const std::vector<std::pair<std::string, std::vector<double>>>* queries = nullptr;
        size_t lane = 0;
        bool Query(const std::string& name, const molang::Args&, molang::Value& out) override {
            for (const auto& [n, v] : *queries)
                if (n == name) {
                    out = molang::Value::Num(v[lane]);
                    return true;
                }
            return false;
        }
        bool Volatile(const std::string&) const override {
            return true;
        }
    };
}

// Returns nanoseconds per evaluation, or a negative value if unsupported.
double OriginalBench(const std::string& text, const std::vector<std::pair<std::string, std::vector<double>>>& vars,
                     const std::vector<std::pair<std::string, std::vector<double>>>& queries, size_t lanes,
                     int mode, double& checksum) {
    auto expr = molang::Expr::Parse(text);
    if (!expr->Ok())
        return -1;
    std::vector<molang::Scope> scopes(lanes);
    std::vector<Host> hosts(lanes);
    for (size_t k = 0; k < lanes; ++k) {
        hosts[k].queries = &queries;
        hosts[k].lane = k;
        scopes[k].host = &hosts[k];
        for (const auto& [n, v] : vars)
            scopes[k].variables[n] = molang::Value::Num(v[k]);
    }
    std::vector<double> out(lanes);
    double best = 1e300;
    for (int rep = 0; rep < 7; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        if (mode == 2) {
            if (!expr->EvaluateBatch(scopes, out))
                return -1;
        } else {
            for (size_t k = 0; k < lanes; ++k)
                out[k] = mode == 0 ? expr->NumberInterpreted(scopes[k]) : expr->Number(scopes[k]);
        }
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
        best = std::min(best, ns / static_cast<double>(lanes));
        for (auto& s : scopes)
            s.variables = {};
        for (size_t k = 0; k < lanes; ++k)
            for (const auto& [n, v] : vars)
                scopes[k].variables[n] = molang::Value::Num(v[k]);
    }
    for (double v : out)
        checksum += v;
    return best;
}
