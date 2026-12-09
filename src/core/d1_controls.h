// SPDX-FileCopyrightText: Copyright 2026 D1 Reimagined contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

union SDL_Event;

namespace Core::D1Controls {

// D1: the Controls part of the F10 panel: each action's keyboard keys from the active input config
// (d1-pc.ini with D1_PC_LAYOUT=1), rebound by clicking a key and pressing the new one.

/// Draws the section inside the panel's window (render thread).
void Draw();
/// Called for every SDL event on the event thread. Takes the key a rebind waits for, and applies
/// edits (writes the file, reloads the bindings) here, where the bindings are used. True: consumed.
bool ProcessEvent(const SDL_Event& event, bool panel_open);

} // namespace Core::D1Controls
