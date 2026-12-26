#include <molang/molang.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace molang;
namespace {
struct Actor final : Host {
    double time = 0;
    bool numeric = false;
    // A numeric host as used by Perlin's EntityHost. The values come from
    // a deterministic animation clock so both revisions see identical data.
    Status QueryNumber(Symbol symbol, QueryCode code, std::span<const double> args, double& result) override {
        if (!numeric) return Host::QueryNumber(symbol, code, args, result);
        switch (code) {
        case QueryCode::AnimTime: case QueryCode::LifeTime: result = time; break;
        case QueryCode::DeltaTime: result = 1.0/60; break;
        case QueryCode::IsMoving: result = time > 0.25; break;
        case QueryCode::IsOnGround: result = time > 1; break;
        case QueryCode::IsAlive: result = 1; break;
        case QueryCode::ModifiedMoveSpeed: result = .75; break;
        case QueryCode::HeadYRotation: result = 5; break;
        case QueryCode::HeadXRotation: result = -10; break;
        case QueryCode::IsFirstPerson: result = 0; break;
        case QueryCode::Unknown: result = 0; break;
        default: result = time * .25; break;
        }
        return Status::Number;
    }
    bool Volatile(const std::string&) const override { return false; }
    bool Query(const std::string& name, const Args& args, Value& out) override {
        if (name == "anim_time") out = Value::Num(time);
        else if (name == "delta_time") out = Value::Num(1.0 / 60);
        else if (name == "head_y_rotation") out = Value::Num(time + args.at(0).n);
        else if (name == "is_item_name_any") out = Value::Num(args.at(1).s == "demo:tool");
        else if (name == "on_fire_time") out = Value::Num(time);
        else if (name == "is_baby") out = Value::Num(time < 2);
        else if (name == "equipment_count") out = Value::Num(2);
        else if (name == "player_level") out = Value::Num(15);
        else out = Value::Num(time > 1);
        return true;
    }
};
}
int main(int argc, char** argv) {
    const bool client = argc > 1 && std::string_view(argv[1]) == "--client";
    const bool entity = argc > 1 && std::string_view(argv[1]) == "--entity";
    constexpr size_t actors = 512;
    std::vector<Scope> scopes(actors);
    std::vector<Actor> hosts(actors);
    std::vector<double> out(actors);
    const Symbol speed = Intern("speed");
    for (size_t i = 0; i < actors; ++i) {
        auto& s = scopes[i];
        s.host = &hosts[i];
        s.cacheQueries = !entity;
        hosts[i].numeric = entity;
        s.variables.SetNumber(speed, (i % 17) * .05);
    }
    std::vector<ExprPtr> expressions;
    const char* mixed[] = {"q.anim_time + q.delta_time", "q.anim_time", "v.speed", "q.is_on_ground",
                     "q.head_y_rotation(0)", "q.head_y_rotation(1) + q.head_y_rotation(0)",
                     "math.sin(q.anim_time * 90) * v.speed", "q.is_item_name_any('main_hand', 'demo:tool')",
                     "v.blend = math.lerp(v.blend ?? 0, v.speed, 0.1); return v.blend;",
                     "q.is_on_ground && v.speed > 0.1 ? q.head_y_rotation(0) : 0",
                     "math.clamp(q.anim_time * v.speed, 0, 1)", "q.delta_time"};
    // Complete expressions embedded in the supplied 26.51 client. Host values
    // and execution frequencies are synthetic, with equal weight per expression.
    const char* embedded[] = {
        "query.anim_time + query.delta_time",
        "math.hermite_blend(math.clamp((query.is_on_fire ? query.on_fire_time : (((query.on_fire_time < 5.0f) ? (5.0f - query.on_fire_time) : 0.0f))) / 5.0f, 0.0f, 1.0f)) * 0.7",
        "query.last_hit_by_player ? query.variant : 0",
        "query.last_hit_by_player ? 5 : 0",
        "query.last_hit_by_player ? 3 : 0",
        "query.last_hit_by_player ? 20 : 0",
        "query.last_hit_by_player ? 10 : 0",
        "query.last_hit_by_player ? Math.Random(1,4) : 0",
        "!query.is_baby && query.last_hit_by_player ? Math.Random(1,3) : 0",
        "query.last_hit_by_player ? (query.is_baby ? 12 : 5) + (Math.die_roll(query.equipment_count,1,3)) : 0",
        "query.last_hit_by_player ? 5 + (query.equipment_count * Math.Random(1,3)) : 0",
        "query.last_hit_by_player ? 12 + (query.equipment_count * Math.Random(1,3)) : 0",
        "Math.Min(query.player_level * 7, 100)",
        "query.any_animation_finished || (query.is_emoting <= 0.0)",
        "math.lerp(0.3f, 0.15f, math.pow(math.sin((query.on_fire_time / 20.0f) * 360.0f), 2.0f))",
    };
    // The expression set from Perlin's MolangQuery.ExpressionsMatchTheStringPath test.
    const char* perlin[] = {
        "math.sin(query.anim_time * 180) * 30 + query.modified_distance_moved",
        "query.is_moving ? math.cos(query.walk_distance * 38.17) * 80 * query.modified_move_speed : 0",
        "variable.x = query.ground_speed; return variable.x * 2 + query.head_y_rotation;",
        "query.is_on_ground && query.is_alive ? query.body_y_rotation : -query.head_x_rotation",
        "math.clamp(query.vertical_speed, -1, 1) + query.time_of_day + query.yaw_speed + query.frame_alpha",
        "query.life_time - query.delta_time + (query.is_first_person ? 1 : 0) + query.is_baby",
    };
    for (auto src : entity ? std::span<const char*>(perlin) : client ? std::span<const char*>(embedded) : std::span<const char*>(mixed)) {
        auto e = Expr::Parse(src, {.bedrockNumbers = true});
        if (!e->Ok()) return 1;
        expressions.push_back(e);
    }
    for (bool batch : {false, true}) {
        for (size_t i = 0; i < actors; ++i) {
            scopes[i].variables.erase("blend");
            scopes[i].random.Seed(i + 1);
        }
        std::vector<double> times;
        double sum = 0;
        for (int f = -50; f < 1000; ++f) {
            auto start = std::chrono::steady_clock::now();
            for (size_t i = 0; i < actors; ++i) {
                hosts[i].time = (f + static_cast<int>(i % 11)) / 60.0;
                scopes[i].queryCache.clear();
            }
            if (batch) {
                for (auto& e : expressions) {
                    if (!e->EvaluateBatch(scopes, out)) return 2;
                    for (double x : out) sum += x;
                }
            } else {
                for (auto& s : scopes)
                    for (auto& e : expressions) sum += e->Number(s);
            }
            auto elapsed = std::chrono::steady_clock::now() - start;
            if (f >= 0) times.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
        }
        std::sort(times.begin(), times.end());
        std::printf("%s us/frame median %.2f p99 %.2f checksum %.12g\n",
                    batch ? "batch" : "actor", times[500], times[989], sum);
    }
}
