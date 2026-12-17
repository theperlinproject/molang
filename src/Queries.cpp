#include <string_view>
#include "molang/molang.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>

namespace molang {
    bool ItemUseQuery(std::string_view name, const Args& args, Value& out, bool usingItem, bool offhand,
                      float usedTicks, float maxTicks) {
        const auto answer = [&](double value) {
            out = Value::Num(value);
            return true;
        };
        if (name == "is_using_item")
            return answer(usingItem);
        if (name == "main_hand_item_max_duration")
            return answer(offhand ? 0 : maxTicks);
        // 26.70 scales both of these queries by 20, unlike the legacy tick counters
        // and the corrected remaining-time query.
        if (name == "item_max_use_duration")
            return answer(maxTicks * 20.0);
        if (name != "item_in_use_duration" && name != "main_hand_item_use_duration" &&
            name != "item_remaining_use_duration")
            return false;
        if (!usingItem || maxTicks <= 0)
            return answer(0);
        const double used = std::clamp(usedTicks, 0.0f, maxTicks);
        if (name == "item_in_use_duration")
            return answer(used * 20.0);
        const double remaining = maxTicks - used;
        if (name == "main_hand_item_use_duration")
            return answer(offhand ? 0 : remaining);

        const bool slot = !args.empty() && args.front().isString;
        if (slot && args.front().s != (offhand ? "off_hand" : "main_hand"))
            return answer(0);
        const size_t index = slot ? 1 : 0;
        if (args.size() == index)
            return answer(remaining / 20.0);
        if (args.size() != index + 1 || args[index].isString)
            return answer(0);
        return answer(args[index].n * (remaining / maxTicks));
    }

    QueryCode ResolveQuery(std::string_view name) {
        static constexpr std::pair<std::string_view, QueryCode> kCodes[] = {
            {"anim_time", QueryCode::AnimTime},
            {"life_time", QueryCode::LifeTime},
            {"modified_distance_moved", QueryCode::ModifiedDistanceMoved},
            {"walk_distance", QueryCode::WalkDistance},
            {"modified_move_speed", QueryCode::ModifiedMoveSpeed},
            {"ground_speed", QueryCode::GroundSpeed},
            {"vertical_speed", QueryCode::VerticalSpeed},
            {"delta_time", QueryCode::DeltaTime},
            {"frame_alpha", QueryCode::FrameAlpha},
            {"yaw_speed", QueryCode::YawSpeed},
            {"time_of_day", QueryCode::TimeOfDay},
            {"is_on_ground", QueryCode::IsOnGround},
            {"is_alive", QueryCode::IsAlive},
            {"is_moving", QueryCode::IsMoving},
            {"is_first_person", QueryCode::IsFirstPerson},
            {"head_x_rotation", QueryCode::HeadXRotation},
            {"head_y_rotation", QueryCode::HeadYRotation},
            {"body_y_rotation", QueryCode::BodyYRotation},
        };
        for (const auto& [n, code] : kCodes)
            if (n == name)
                return code;
        return QueryCode::Unknown;
    }

}
