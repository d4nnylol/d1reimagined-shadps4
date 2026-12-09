// SPDX-FileCopyrightText: Copyright 2026 D1 Reimagined contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>
#include <fmt/format.h>

#ifdef _WIN32
#include <windows.h>
#endif

namespace Core::D1Controls {

// The game actions the Controls page edits: the pad outputs a key presses (two for a chord).
struct ControlAction {
    const char* group;
    const char* label;
    std::array<const char*, 2> outputs;
};

inline constexpr std::array ControlActions{
    ControlAction{"Movement", "Move forward", {"axis_left_y_minus", nullptr}},
    ControlAction{"Movement", "Move back", {"axis_left_y_plus", nullptr}},
    ControlAction{"Movement", "Move left", {"axis_left_x_minus", nullptr}},
    ControlAction{"Movement", "Move right", {"axis_left_x_plus", nullptr}},
    ControlAction{"Movement", "Jump / confirm (X)", {"cross", nullptr}},
    ControlAction{"Movement", "Sprint (L3)", {"l3", nullptr}},
    ControlAction{"Movement", "Crouch / back (O)", {"circle", nullptr}},
    ControlAction{"Combat", "Fire (R2)", {"r2", nullptr}},
    ControlAction{"Combat", "Aim (L2)", {"l2", nullptr}},
    ControlAction{"Combat", "Reload / interact (Square)", {"square", nullptr}},
    ControlAction{"Combat", "Melee (R1)", {"r1", nullptr}},
    ControlAction{"Combat", "Grenade (L1)", {"l1", nullptr}},
    ControlAction{"Combat", "Super (L1 + R1)", {"l1", "r1"}},
    ControlAction{"Combat", "Switch weapon (Triangle)", {"triangle", nullptr}},
    ControlAction{"Combat", "Right stick click (R3)", {"r3", nullptr}},
    ControlAction{"Look (keys)", "Look up", {"axis_right_y_minus", nullptr}},
    ControlAction{"Look (keys)", "Look down", {"axis_right_y_plus", nullptr}},
    ControlAction{"Look (keys)", "Look left", {"axis_right_x_minus", nullptr}},
    ControlAction{"Look (keys)", "Look right", {"axis_right_x_plus", nullptr}},
    ControlAction{"Emotes and menus", "Emote up", {"pad_up", nullptr}},
    ControlAction{"Emotes and menus", "Emote down", {"pad_down", nullptr}},
    ControlAction{"Emotes and menus", "Emote left", {"pad_left", nullptr}},
    ControlAction{"Emotes and menus", "Emote right", {"pad_right", nullptr}},
    ControlAction{"Emotes and menus", "Character screen (Options)", {"options", nullptr}},
    ControlAction{"Emotes and menus", "Ghost / Director (Touchpad)", {"touchpad_center", nullptr}},
};
inline constexpr size_t SuperActionIndex = 12;
static_assert(ControlActions[SuperActionIndex].outputs[1] != nullptr);

inline std::string RewriteControlsBlock(
    const std::vector<std::string>& other_lines, size_t insert_at,
    const std::array<std::vector<std::string>, ControlActions.size()>& keys,
    std::string_view block_marker) {
    const auto append_block = [&](std::string& out) {
        out += fmt::format("{}\n", block_marker);
        for (size_t a = 0; a < ControlActions.size(); ++a) {
            for (const auto& key : keys[a]) {
                for (const char* output : ControlActions[a].outputs) {
                    if (output) {
                        out += fmt::format("{} = {}  # {}\n", output, key, ControlActions[a].label);
                    }
                }
            }
        }
        out += '\n';
    };

    std::string text;
    bool emitted = false;
    for (size_t i = 0; i < other_lines.size(); ++i) {
        if (i == insert_at) {
            append_block(text);
            emitted = true;
        }
        text += other_lines[i];
        text += '\n';
    }
    if (!emitted) {
        if (!text.empty() && text.back() != '\n') {
            text += '\n';
        }
        append_block(text);
    }
    return text;
}

inline bool WriteIniAtomic(const std::filesystem::path& path, std::string_view text) {
    std::error_code ec;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    auto tmp = path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            return false;
        }
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        out.flush();
        if (!out) {
            out.close();
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
#ifdef _WIN32
    if (!MoveFileExW(tmp.c_str(), path.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
#else
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
#endif
}

} // namespace Core::D1Controls
