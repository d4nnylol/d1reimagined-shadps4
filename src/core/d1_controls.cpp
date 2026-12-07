// SPDX-FileCopyrightText: Copyright 2026 D1 Reimagined contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <SDL3/SDL_events.h>
#include <fmt/format.h>
#include <imgui.h>

#include "common/elf_info.h"
#include "common/logging/log.h"
#include "core/d1_controls.h"
#include "input/d1_pc_layout.h"
#include "input/input_handler.h"

namespace Core::D1Controls {
namespace {

// The game actions the page edits: the pad outputs a key presses (two for a chord).
struct Action {
    const char* group;
    const char* label;
    std::array<const char*, 2> outputs;
};

constexpr std::array Actions{
    Action{"Movement", "Move forward", {"axis_left_y_minus", nullptr}},
    Action{"Movement", "Move back", {"axis_left_y_plus", nullptr}},
    Action{"Movement", "Move left", {"axis_left_x_minus", nullptr}},
    Action{"Movement", "Move right", {"axis_left_x_plus", nullptr}},
    Action{"Movement", "Jump / confirm (X)", {"cross", nullptr}},
    Action{"Movement", "Sprint (L3)", {"l3", nullptr}},
    Action{"Movement", "Crouch / back (O)", {"circle", nullptr}},
    Action{"Combat", "Fire (R2)", {"r2", nullptr}},
    Action{"Combat", "Aim (L2)", {"l2", nullptr}},
    Action{"Combat", "Reload / interact (Square)", {"square", nullptr}},
    Action{"Combat", "Melee (R1)", {"r1", nullptr}},
    Action{"Combat", "Grenade (L1)", {"l1", nullptr}},
    Action{"Combat", "Super (L1 + R1)", {"l1", "r1"}},
    Action{"Combat", "Switch weapon (Triangle)", {"triangle", nullptr}},
    Action{"Combat", "Right stick click (R3)", {"r3", nullptr}},
    Action{"Look (keys)", "Look up", {"axis_right_y_minus", nullptr}},
    Action{"Look (keys)", "Look down", {"axis_right_y_plus", nullptr}},
    Action{"Look (keys)", "Look left", {"axis_right_x_minus", nullptr}},
    Action{"Look (keys)", "Look right", {"axis_right_x_plus", nullptr}},
    Action{"Emotes and menus", "Emote up", {"pad_up", nullptr}},
    Action{"Emotes and menus", "Emote down", {"pad_down", nullptr}},
    Action{"Emotes and menus", "Emote left", {"pad_left", nullptr}},
    Action{"Emotes and menus", "Emote right", {"pad_right", nullptr}},
    Action{"Emotes and menus", "Character screen (Options)", {"options", nullptr}},
    Action{"Emotes and menus", "Ghost / Director (Touchpad)", {"touchpad_center", nullptr}},
};
constexpr size_t SuperIndex = 12;
static_assert(Actions[SuperIndex].outputs[1] != nullptr);

// The block the page writes in place of the keyboard lines it read.
constexpr std::string_view BlockMarker =
    "# Keyboard and mouse wheel (F10 > Controls rewrites this block)";

std::mutex state_mutex;
bool loaded = false;
std::filesystem::path config_path;
std::vector<std::string> other_lines; ///< every line the page does not edit, kept as written
size_t insert_at = 0;                 ///< where the keyboard block goes among them
std::array<std::vector<std::string>, Actions.size()> keys;
int capture_action = -1; ///< the action waiting for a key
int capture_slot = -1;   ///< the key it replaces (-1: adds one)
bool dirty = false;      ///< edits to write and apply on the event thread
bool restore = false;    ///< write the built-in PC layout on the event thread
std::string notice;
std::chrono::steady_clock::time_point capture_end{};

std::string GameSerial() {
    return std::string(Common::ElfInfo::Instance().GameSerial());
}

bool IsKeyToken(const std::string& token) {
    return token != "unmapped" && Input::string_to_keyboard_key_map.contains(token);
}

/// The ini name of an SDL key (the first of its aliases), empty if the config has none.
std::string TokenOf(SDL_Keycode key) {
    static const std::map<u32, std::string> names = [] {
        std::map<u32, std::string> out;
        for (const auto& [name, code] : Input::string_to_keyboard_key_map) {
            if (name.find("button") == std::string::npos && name.find("mousewheel") != 0) {
                out.emplace(code, name);
            }
        }
        return out;
    }();
    const auto it = names.find(static_cast<u32>(key));
    return it == names.end() ? std::string{} : it->second;
}

std::string Pretty(const std::string& token) {
    static const std::map<std::string, std::string> names{
        {"space", "Space"},
        {"lshift", "L Shift"},
        {"rshift", "R Shift"},
        {"lctrl", "L Ctrl"},
        {"rctrl", "R Ctrl"},
        {"lalt", "L Alt"},
        {"ralt", "R Alt"},
        {"grave", "`"},
        {"tilde", "~"},
        {"minus", "-"},
        {"equals", "="},
        {"lbracket", "["},
        {"rbracket", "]"},
        {"backslash", "\\"},
        {"semicolon", ";"},
        {"apostrophe", "'"},
        {"comma", ","},
        {"period", "."},
        {"slash", "/"},
        {"pgup", "Page Up"},
        {"pgdown", "Page Down"},
        {"capslock", "Caps Lock"},
        {"backspace", "Backspace"},
        {"mousewheelup", "Wheel up"},
        {"mousewheeldown", "Wheel down"},
        {"leftbutton", "Left mouse"},
        {"rightbutton", "Right mouse"},
        {"middlebutton", "Middle mouse"},
        {"sidebuttonback", "Mouse 4"},
        {"sidebuttonforward", "Mouse 5"},
    };
    if (const auto it = names.find(token); it != names.end()) {
        return it->second;
    }
    if (token.size() > 2 && token.starts_with("kp")) {
        return "Num " + token.substr(2);
    }
    std::string out = token;
    out[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(out[0])));
    return out;
}

/// Reads the active config: the single-key lines of the actions above become the page's keys.
void Load() {
    loaded = true;
    config_path = Input::D1ActiveInputConfigFile(GameSerial());
    other_lines.clear();
    for (auto& list : keys) {
        list.clear();
    }
    std::map<std::string, std::vector<std::string>> by_output;
    bool have_block = false;
    std::ifstream in(config_path);
    std::string raw;
    while (std::getline(in, raw)) {
        if (!raw.empty() && raw.back() == '\r') {
            raw.pop_back();
        }
        if (raw == BlockMarker) {
            continue; // written again on save
        }
        std::string line = raw.substr(0, raw.find('#'));
        line.erase(std::remove_if(line.begin(), line.end(),
                                  [](unsigned char c) { return std::isspace(c); }),
                   line.end());
        const size_t eq = line.find('=');
        if (eq != std::string::npos) {
            const std::string output = line.substr(0, eq);
            const std::string input = line.substr(eq + 1);
            const bool ours = std::any_of(Actions.begin(), Actions.end(), [&](const Action& a) {
                return a.outputs[1] == nullptr && output == a.outputs[0];
            });
            if (ours && IsKeyToken(input)) {
                if (!have_block) {
                    insert_at = other_lines.size();
                    have_block = true;
                }
                by_output[output].push_back(input);
                continue;
            }
        }
        other_lines.push_back(raw);
    }
    if (!have_block) {
        // after the file's opening comments
        insert_at = 0;
        while (insert_at < other_lines.size() && other_lines[insert_at].starts_with("#")) {
            ++insert_at;
        }
    }
    // A key on both L1 and R1 is the Super chord.
    auto& l1 = by_output["l1"];
    auto& r1 = by_output["r1"];
    for (auto it = l1.begin(); it != l1.end();) {
        const auto in_r1 = std::find(r1.begin(), r1.end(), *it);
        if (in_r1 != r1.end()) {
            keys[SuperIndex].push_back(*it);
            r1.erase(in_r1);
            it = l1.erase(it);
        } else {
            ++it;
        }
    }
    for (size_t i = 0; i < Actions.size(); ++i) {
        if (Actions[i].outputs[1] == nullptr) {
            keys[i] = by_output[Actions[i].outputs[0]];
        }
    }
}

bool Save() {
    std::string text;
    for (size_t i = 0; i < other_lines.size(); ++i) {
        if (i == insert_at) {
            text += fmt::format("{}\n", BlockMarker);
            for (size_t a = 0; a < Actions.size(); ++a) {
                for (const auto& key : keys[a]) {
                    for (const char* output : Actions[a].outputs) {
                        if (output) {
                            text += fmt::format("{} = {}  # {}\n", output, key, Actions[a].label);
                        }
                    }
                }
            }
            text += "\n";
        }
        text += other_lines[i] + "\n";
    }
    std::ofstream out(config_path);
    out << text;
    return out.good();
}

/// Event thread: write the edits and reload the bindings the input handler uses.
void Apply() {
    bool ok = true;
    if (restore) {
        std::ofstream out(config_path);
        out << Input::D1PcLayout::Text;
        ok = out.good();
    } else {
        ok = Save();
    }
    restore = dirty = false;
    if (!ok) {
        notice = "Could not write " + config_path.string();
        LOG_ERROR(Input, "D1 Controls: could not write {}", config_path.string());
        return;
    }
    Input::ParseInputConfig(GameSerial());
    Load();
    LOG_INFO(Input, "D1 Controls: bindings saved to {} and reloaded", config_path.string());
}

void Bind(const std::string& token) {
    const size_t action = static_cast<size_t>(capture_action);
    for (size_t a = 0; a < Actions.size(); ++a) {
        auto& list = keys[a];
        const auto it = std::find(list.begin(), list.end(), token);
        const int index = static_cast<int>(it - list.begin());
        if (it == list.end() || (a == action && capture_slot == index)) {
            continue;
        }
        list.erase(it);
        if (a == action) {
            // already on this action: moved to the slot being set
            if (capture_slot > index) {
                --capture_slot;
            }
            continue;
        }
        notice = fmt::format("{} was moved from {}.", Pretty(token), Actions[a].label);
    }
    auto& list = keys[action];
    if (capture_slot >= 0 && capture_slot < static_cast<int>(list.size())) {
        list[capture_slot] = token;
    } else if (std::find(list.begin(), list.end(), token) == list.end()) {
        list.push_back(token);
    }
    dirty = true;
    capture_action = capture_slot = -1;
    capture_end = std::chrono::steady_clock::now();
}

bool JustCaptured() {
    // the key that ended a capture also reaches ImGui, which would press the focused key button
    return std::chrono::steady_clock::now() - capture_end < std::chrono::milliseconds(300);
}

} // namespace

void Draw() {
    std::lock_guard lock{state_mutex};
    if (!dirty && !restore && (!loaded || ImGui::IsWindowAppearing())) {
        Load();
    }
    constexpr ImVec4 Gold{0.93f, 0.74f, 0.33f, 1.0f};
    ImGui::TextDisabled("Click a key and press the new one. Esc cancels, right-click removes.");
    const float bottom = ImGui::GetFrameHeightWithSpacing() + ImGui::GetTextLineHeightWithSpacing();
    constexpr ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
                                      ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_PadOuterX;
    if (ImGui::BeginTable("binds", 2, flags, ImVec2(0, -bottom))) {
        ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthFixed, 200.0f);
        ImGui::TableSetupColumn("Keys", ImGuiTableColumnFlags_WidthStretch);
        const char* group = nullptr;
        for (size_t a = 0; a < Actions.size(); ++a) {
            if (!group || std::strcmp(group, Actions[a].group) != 0) {
                group = Actions[a].group;
                ImGui::TableNextRow(ImGuiTableRowFlags_None, 30.0f);
                ImGui::TableSetColumnIndex(0);
                ImGui::Dummy(ImVec2(0, 4));
                ImGui::TextColored(Gold, "%s", group);
            }
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::PushID(static_cast<int>(a));
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(Actions[a].label);
            ImGui::TableSetColumnIndex(1);
            auto& list = keys[a];
            int remove = -1;
            for (size_t k = 0; k < list.size(); ++k) {
                ImGui::PushID(static_cast<int>(k));
                const bool waiting =
                    capture_action == static_cast<int>(a) && capture_slot == static_cast<int>(k);
                if (waiting) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.93f, 0.74f, 0.33f, 0.70f));
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.05f, 0.05f, 0.07f, 1.0f));
                }
                const std::string name = waiting ? "Press a key..." : Pretty(list[k]);
                if (ImGui::Button(
                        name.c_str(),
                        ImVec2(std::max(54.0f, ImGui::CalcTextSize(name.c_str()).x + 20.0f), 0)) &&
                    !JustCaptured()) {
                    capture_action = static_cast<int>(a);
                    capture_slot = static_cast<int>(k);
                    notice.clear();
                }
                if (waiting) {
                    ImGui::PopStyleColor(2);
                }
                if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
                    remove = static_cast<int>(k);
                }
                if (ImGui::IsItemHovered() && !waiting) {
                    ImGui::SetTooltip("Click to change, right-click to remove");
                }
                ImGui::PopID();
                ImGui::SameLine();
            }
            const bool adding = capture_action == static_cast<int>(a) && capture_slot == -1;
            if (adding) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.93f, 0.74f, 0.33f, 0.70f));
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.05f, 0.05f, 0.07f, 1.0f));
            } else {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.6f, 0.62f, 0.68f, 1.0f));
            }
            if (ImGui::Button(adding ? "Press a key..." : "+ Add") && !JustCaptured()) {
                capture_action = static_cast<int>(a);
                capture_slot = -1;
                notice.clear();
            }
            ImGui::PopStyleColor(2);
            if (remove >= 0) {
                list.erase(list.begin() + remove);
                capture_action = capture_slot = -1;
                dirty = true;
            }
            ImGui::PopID();
        }
        // The mouse buttons belong to the D1 mouse layer (not rebindable here).
        static constexpr std::array<std::array<const char*, 2>, 5> Mouse{{
            {"Fire / confirm", "Left mouse"},
            {"Aim / back", "Right mouse"},
            {"Right stick click (R3)", "Middle mouse"},
            {"Reload / interact", "Mouse 4"},
            {"Crouch", "Mouse 5"},
        }};
        ImGui::TableNextRow(ImGuiTableRowFlags_None, 30.0f);
        ImGui::TableSetColumnIndex(0);
        ImGui::Dummy(ImVec2(0, 4));
        ImGui::TextColored(Gold, "Mouse buttons (fixed)");
        for (const auto& [action, button] : Mouse) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(action);
            ImGui::TableSetColumnIndex(1);
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%s", button);
        }
        ImGui::EndTable();
    }
    if (!notice.empty()) {
        ImGui::TextColored(Gold, "%s", notice.c_str());
    } else {
        ImGui::TextDisabled("Saved to %s", config_path.filename().string().c_str());
    }
    if (Input::D1PcLayout::Enabled()) {
        ImGui::SameLine(ImGui::GetContentRegionMax().x - 170.0f);
        if (ImGui::Button("Restore default keys", ImVec2(170, 0))) {
            restore = true;
            capture_action = capture_slot = -1;
            notice = "Default keys restored.";
        }
    }
}

bool ProcessEvent(const SDL_Event& event, bool panel_open) {
    std::lock_guard lock{state_mutex};
    if (dirty || restore) {
        Apply();
    }
    if (!panel_open || capture_action < 0) {
        capture_action = capture_slot = -1;
        return false;
    }
    switch (event.type) {
    case SDL_EVENT_KEY_DOWN: {
        if (event.key.repeat) {
            return true;
        }
        if (event.key.key == SDLK_ESCAPE) {
            capture_action = capture_slot = -1;
            capture_end = std::chrono::steady_clock::now();
            return true;
        }
        if (event.key.key == SDLK_F10) {
            capture_action = capture_slot = -1;
            return false; // closes the panel
        }
        const std::string token = TokenOf(event.key.key);
        if (token.empty() || token == "f8" || token == "f10" || token == "escape") {
            notice = "That key cannot be bound.";
            return true;
        }
        Bind(token);
        Apply();
        return true;
    }
    case SDL_EVENT_KEY_UP:
        return true;
    case SDL_EVENT_MOUSE_WHEEL:
        if (event.wheel.y != 0.0f) {
            Bind(event.wheel.y > 0.0f ? "mousewheelup" : "mousewheeldown");
            Apply();
        }
        return true;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        capture_action = capture_slot = -1; // a click elsewhere cancels
        return false;
    default:
        return false;
    }
}

} // namespace Core::D1Controls
