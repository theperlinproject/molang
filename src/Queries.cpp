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
        // 26.51 scales both of these queries by 20, unlike the legacy tick counters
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
        // Precompute an open-addressed index without startup allocation.
        static constexpr std::string_view names[] = {
#define MOLANG_QUERY(code, text) text,
#include "molang/QueryList.inc"
#undef MOLANG_QUERY
        };
        static_assert(std::size(names) == static_cast<size_t>(QueryCode::Count));
        constexpr auto bucket = [](std::string_view key) {
            uint32_t hash = 2166136261u;
            for (unsigned char ch : key)
                hash = (hash ^ ch) * 16777619u;
            return hash & 1023u;
        };
        static constexpr auto table = [bucket] {
            std::array<uint16_t, 1024> slots{};
            for (uint16_t i = 0; i < std::size(names); ++i) {
                auto pos = bucket(names[i]);
                while (slots[pos])
                    pos = (pos + 1) & 1023u;
                slots[pos] = i + 1;
            }
            return slots;
        }();
        for (auto pos = bucket(name); table[pos]; pos = (pos + 1) & 1023u) {
            const auto i = table[pos] - 1;
            if (names[i] == name)
                return static_cast<QueryCode>(i);
        }
        return QueryCode::Unknown;
    }
}
