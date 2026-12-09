// SPDX-FileCopyrightText: Copyright 2026 D1 Reimagined contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include "core/d1_controls_rewrite.h"

namespace Core::D1Controls {
namespace {

constexpr std::string_view Marker =
    "# Keyboard and mouse wheel (F10 > Controls rewrites this block)";

TEST(D1ControlsRewriteTest, WritesBlockWhenOtherLinesEmpty) {
    std::array<std::vector<std::string>, ControlActions.size()> keys{};
    keys[0] = {"w"};
    keys[SuperActionIndex] = {"f"};

    const std::string out = RewriteControlsBlock({}, 0, keys, Marker);
    EXPECT_NE(out.find(Marker), std::string::npos);
    EXPECT_NE(out.find("axis_left_y_minus = w"), std::string::npos);
    EXPECT_NE(out.find("l1 = f"), std::string::npos);
    EXPECT_NE(out.find("r1 = f"), std::string::npos);
}

TEST(D1ControlsRewriteTest, WritesBlockWhenFileHasOnlyComments) {
    std::array<std::vector<std::string>, ControlActions.size()> keys{};
    keys[4] = {"space"};
    const std::vector<std::string> comments = {"# Header comment", "# Second comment"};

    const std::string out = RewriteControlsBlock(comments, comments.size(), keys, Marker);
    const auto comment_pos = out.find("# Second comment");
    const auto block_pos = out.find(Marker);
    ASSERT_NE(comment_pos, std::string::npos);
    ASSERT_NE(block_pos, std::string::npos);
    EXPECT_LT(comment_pos, block_pos);
    EXPECT_NE(out.find("cross = space"), std::string::npos);
}

TEST(D1ControlsRewriteTest, WritesBlockWhenOriginalKeyLinesWereAtEndOfFile) {
    std::array<std::vector<std::string>, ControlActions.size()> keys{};
    keys[7] = {"mousewheelup"};
    const std::vector<std::string> non_key_lines = {
        "# controller settings",
        "gamepad_deadzone = 10",
        "controller_cross = cross",
    };

    // Original parser sets insert_at == other_lines.size() when all key lines were trailing.
    const std::string out = RewriteControlsBlock(non_key_lines, non_key_lines.size(), keys, Marker);
    EXPECT_NE(out.find("gamepad_deadzone = 10"), std::string::npos);
    EXPECT_NE(out.find("r2 = mousewheelup"), std::string::npos);
    EXPECT_LT(out.find("controller_cross = cross"), out.find(Marker));
}

TEST(D1ControlsRewriteTest, PreservesMidFileInsertionPointAndWritesAtomically) {
    std::array<std::vector<std::string>, ControlActions.size()> keys{};
    keys[9] = {"e"};
    const std::vector<std::string> lines = {"# top", "footer = keep"};

    const std::string out = RewriteControlsBlock(lines, 1, keys, Marker);
    EXPECT_LT(out.find("# top"), out.find(Marker));
    EXPECT_LT(out.find("square = e"), out.find("footer = keep"));

    const auto dir = std::filesystem::temp_directory_path() / "d1_controls_test";
    const auto target = dir / "test.ini";
    ASSERT_TRUE(WriteIniAtomic(target, out));
    {
        std::ifstream in(target, std::ios::binary);
        std::string read_back((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
        EXPECT_EQ(read_back, out);
    }
    EXPECT_FALSE(std::filesystem::exists(dir / "test.ini.tmp"));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

} // namespace
} // namespace Core::D1Controls
