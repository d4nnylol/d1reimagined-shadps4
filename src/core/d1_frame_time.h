// SPDX-FileCopyrightText: Copyright 2026 d1reimagined contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

namespace Core::D1FrameTime {

/// D1_INTERP=1 (CUSA00219 56578): rendering above the fixed 60 Hz simulation, with the camera and
/// shader time interpolated by the engine's kept tick fraction. Installs its detours; call right
/// after the game's patches are applied.
void Install();

/// True when D1_INTERP=1 is set and not blocked by the fixed-clock override check.
bool Enabled();

/// True while D1_INTERP immediate presentation is active (false before Install or if blocked).
bool ImmediateActive();

} // namespace Core::D1FrameTime
