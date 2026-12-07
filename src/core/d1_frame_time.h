// SPDX-FileCopyrightText: Copyright 2026 d1reimagined contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

namespace Core::D1FrameTime {

/// D1_INTERP=1 (CUSA00219 56578): rendering above the fixed 60 Hz simulation, with the camera and
/// shader time interpolated by the engine's kept tick fraction. Installs its detours; call right
/// after the game's patches are applied.
void Install();

/// True when D1_INTERP=1 is set: the presenter then presents flips as they arrive, as with
/// D1_FLIP_IMMEDIATE=1, while the vblank keeps the configured rate.
bool Enabled();

} // namespace Core::D1FrameTime
