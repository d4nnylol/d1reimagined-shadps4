// SPDX-FileCopyrightText: Copyright 2026 D1 Reimagined contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// D1 (CUSA00219, executable 56578): recoil above 30 fps. Recoil rises with "Frame rate above 30"
// (the 60 Hz engine clock), so some part of it is counted per tick instead of per second. The
// player look function 0x91B500 (rdx = input record, rcx = &P[player] + 0x20, r8 = look output;
// xmm0 -> [rbp-0x2DC], xmm1 -> [rbp-0x30C]) keeps the recoil offset at record +0xD0 (pitch) /
// +0xD4 (yaw):
//   0x91C330  while the weapon's recoil window is open (record +0xD8 and +0xDC above 0, filled by
//             0xBC9960), the pass's pitch/yaw delta ([rbp-0x2D0] / [rbp-0x2C0]) is added to it;
//   0x91C71A  otherwise recovery drains it back out of the pass's view change ([rbp-0x174] pitch,
//             [rbp-0x178] yaw) over [rbp-0x30C] (0x91C7A3 / 0x91D18E);
//   0x91D4CE  the pass's view change goes to 0x920B90, which divides it by [rbp-0x2DC] into a rate.
// (The 7 Oct mouse notes name the same code 0x1CA0 lower, from another copy: 0x91AA17 there is
// 0x91C6B7 here, same bytes.)
//   D1_RECOIL_PROBE=1  diagnostic, off by default: once a second while the look function runs,
//                      logs its calls, both time arguments, the pitch the recoil window added to
//                      the offset, the offset recovery started from, and the view pitch sent on.
//                      Fire the same weapon at 30 and at 60: the sum that doubles is the per-tick
//                      one.
// The kick itself is 0x900AD0 (called at 0x91C006 with the pass's time step): each of 8 recoil
// slots adds curve(its phase) x its strength x scale to the pass's pitch/yaw, where
// scale = dt / tick x 0x166AFC0 (0x900BA2..0x900BB4), dt = [rbp-0x6C] (the pass's time step) and
// tick = 0x591B80(), the engine clock's tick length (*0x26BC880 + 8). The strengths are per 30 Hz
// tick: with the 60 Hz clock the tick is 1/60, so every 1/60 s got a whole 30 Hz tick's kick and
// recoil doubled (probe, 11 Dec: the window added -0.05 to -0.06 pitch a second at 30, -0.09 to
// -0.18 at 60; the largest offset -0.12 against -0.33).
//   D1_RECOIL_FIX=0    default on for 56578: before 0x900BA2 reads [rbp-0x6C] (its only reader),
//                      dt is scaled by tick x 30, so the kick is divided by 1/30 at any clock and
//                      the kick per second is the 30 Hz game's. At the stock clock it changes
//                      nothing. With it the largest offset was 0.18 against 0.12 at 30 (auto
//                      rifle); running the kick once per 1/30 s left that the same and made the
//                      camera shake step, so the rest is not the kick's sampling.
//   D1_QUALITY_PROBE=1 diagnostic, off by default: an item's talent quality, 0x286890 (rdi = the
//                      item element + 0x38: grid u16 at +0x20, node states at +0x22), the active
//                      nodes' share of its value (level + quality curve + this, 0x26F400). Logged
//                      once per distinct grid, node states and result: a Year 1 item's upgrade
//                      nodes lift it past 400, and this says by how much.
//   D1_ITEM_LEVEL_CAP  default 60 (Attack/Defense 400), 0 = off; the responder's knob of the same
//                      name caps level + quality curve, this caps the talent quality on top: at
//                      0x286890's return it is lowered so level (element +0x18) + quality curve
//                      (curve offset +0x20 plus this, a line of slope 0.1 through 0) stays at or
//                      under the cap. Year 1 upgrade and element nodes showed 412 to 440 (11 Dec);
//                      every caller (0x26F400 infusion, 0x26F8E0 stats) passes element + 0x38, so
//                      every weapon and armour piece stops at 400. Items under the cap keep their
//                      bonus up to it. That left Song of Ir Yut 420, Necrochasm and Thorn 412 and
//                      Vex Mythoclast 415 on screen (11 Dec) with the talent quality 0 for all, so
//                      the item stat value 0x26F8E0 builds (its node stats, 0x2871D0, plus its
//                      investment stats, 0x281A20) is also capped at its return (0x26F9E2): no
//                      item stat passes the cap's value (60 -> 400; 10 a level above 40). Other
//                      stats (impact, range, armour stats) stay far below it. The screens use its
//                      twin 0x26FA00 (talent quality from 0x286770), capped at 0x26FB46 alike.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

#include <fmt/format.h>
#include "common/d1_serials.h"
#include "common/logging/log.h"
#include "common/memory_patcher.h"
#include "core/cpu_patches.h"
#include "core/d1_recoil.h"

namespace Core::D1Recoil {
namespace {

constexpr u64 LookEntry = 0x91B51D; // vmovss [rbp-0x30C],xmm1 ; vmovss [rbp-0x2DC],xmm0
constexpr std::array<u8, 16> LookEntrySpan = {0xC5, 0xFA, 0x11, 0x8D, 0xF4, 0xFC, 0xFF, 0xFF,
                                              0xC5, 0xFA, 0x11, 0x85, 0x24, 0xFD, 0xFF, 0xFF};
constexpr u64 WindowAdd = 0x91C330; // vmovaps xmm0,[rbp-0x2D0] (rbx = look record)
constexpr std::array<u8, 8> WindowAddSpan = {0xC5, 0xF8, 0x28, 0x85, 0x30, 0xFD, 0xFF, 0xFF};
constexpr u64 Recovery = 0x91C71D; // vmovss xmm0,[rbx+0xD4] (rbx = look record)
constexpr std::array<u8, 8> RecoverySpan = {0xC5, 0xFA, 0x10, 0x83, 0xD4, 0x00, 0x00, 0x00};
constexpr u64 ViewOut = 0x91D4A8; // vmovss xmm0,[rbp-0x178], just before the 0x920B90 call
constexpr std::array<u8, 8> ViewOutSpan = {0xC5, 0xFA, 0x10, 0x85, 0x88, 0xFE, 0xFF, 0xFF};

constexpr u64 QualityReturn = 0x286B06; // movsx eax,r14w ; add rsp,0x88 (r14w = the result)
constexpr std::array<u8, 11> QualityReturnSpan = {0x41, 0x0F, 0xBF, 0xC6, 0x48, 0x81,
                                                  0xC4, 0x88, 0x00, 0x00, 0x00};

constexpr u64 StatReturn = 0x26F9E2; // add ebx,[rbp-0x4C] ; mov eax,ebx (eax = the stat value)
constexpr std::array<u8, 5> StatReturnSpan = {0x03, 0x5D, 0xB4, 0x89, 0xD8};
// Its twin 0x26FA00 (the inventory and character screens, 0xA1C850, 0xA04BD0, 0xA85C70) takes the
// talent quality from 0x286770 instead, so the screens still showed 412 to 420.
constexpr u64 StatReturn2 = 0x26FB46; // mov eax,ebx ; add rsp,0x28 (eax = the stat value)
constexpr std::array<u8, 6> StatReturn2Span = {0x89, 0xD8, 0x48, 0x83, 0xC4, 0x28};

constexpr u64 KickScale = 0x900BA2; // vmovss xmm1,[rbp-0x6C] ; vdivss xmm0,xmm1,xmm0
constexpr std::array<u8, 9> KickScaleSpan = {0xC5, 0xFA, 0x10, 0x4D, 0x94, 0xC5, 0xF2, 0x5E, 0xC0};
constexpr u64 ClockPtr = 0x26BC880; // the engine clock; +0x08 the tick length in seconds
// The 8 recoil slots 0x900AD0 walks: *0x273DA50 -> 8 records of 0x54 bytes (+0 id, -1 = empty),
// then each slot's phase (f32) at +0x2A0 + 4 x slot, compared with the slot's duration.
constexpr u64 SlotsPtr = 0x273DA50;

float F(u64 address) {
    float v;
    std::memcpy(&v, reinterpret_cast<const void*>(address), sizeof(v));
    return v;
}

struct Window {
    u64 calls = 0, window_passes = 0, recovery_passes = 0, view_passes = 0;
    double dt_rate = 0, dt_recovery = 0, window_pitch = 0, recovery_offset = 0, view_pitch = 0,
           view_pitch_abs = 0;
    float max_offset = 0;
    u64 shots = 0, slot_passes = 0;
    double phase_advance = 0, slot_time = 0;
};
std::mutex g_mutex;
Window g_now;
std::chrono::steady_clock::time_point g_start = std::chrono::steady_clock::now();

void Flush(std::chrono::steady_clock::time_point now) {
    const Window w = g_now;
    g_now = {};
    g_start = now;
    if (w.window_passes == 0 && w.recovery_passes == 0) {
        return; // no recoil this second
    }
    LOG_INFO(Core,
             "D1 recoil probe: {} look passes/s, time args {:.5f} (rate) / {:.5f} (recovery); "
             "window {} passes, pitch added {:+.5f}; recovery {} passes from avg offset {:+.5f}, "
             "max offset {:+.5f}; view pitch sent {:+.5f} (abs {:.5f}) over {} passes",
             w.calls, w.calls ? w.dt_rate / w.calls : 0.0, w.calls ? w.dt_recovery / w.calls : 0.0,
             w.window_passes, w.window_pitch, w.recovery_passes,
             w.recovery_passes ? w.recovery_offset / w.recovery_passes : 0.0, w.max_offset,
             w.view_pitch, w.view_pitch_abs, w.view_passes);
    LOG_INFO(Core,
             "D1 recoil probe: {} kicks started; slot phase advanced {:.4f} per second of pass "
             "time over {} slot passes",
             w.shots, w.slot_time > 0 ? w.phase_advance / w.slot_time : 0.0, w.slot_passes);
}

void PS4_SYSV_ABI OnLookEntry(D1DetourRegisters* regs, u64) {
    const auto now = std::chrono::steady_clock::now();
    std::scoped_lock lk{g_mutex};
    if (now - g_start >= std::chrono::seconds(1)) {
        Flush(now);
    }
    ++g_now.calls;
    g_now.dt_recovery += F(regs->rbp - 0x30C);
    g_now.dt_rate += F(regs->rbp - 0x2DC);
}

void PS4_SYSV_ABI OnWindowAdd(D1DetourRegisters* regs, u64) {
    std::scoped_lock lk{g_mutex};
    ++g_now.window_passes;
    g_now.window_pitch += F(regs->rbp - 0x2D0);
}

void PS4_SYSV_ABI OnRecovery(D1DetourRegisters* regs, u64) {
    const float offset = F(regs->rbx + 0xD0);
    std::scoped_lock lk{g_mutex};
    ++g_now.recovery_passes;
    g_now.recovery_offset += offset;
    if (std::abs(offset) > std::abs(g_now.max_offset)) {
        g_now.max_offset = offset;
    }
}

void PS4_SYSV_ABI OnViewOut(D1DetourRegisters* regs, u64) {
    const float pitch = F(regs->rbp - 0x174);
    std::scoped_lock lk{g_mutex};
    ++g_now.view_passes;
    g_now.view_pitch += pitch;
    g_now.view_pitch_abs += std::abs(pitch);
}

bool g_fix = true;    // D1_RECOIL_FIX
bool g_probe = false; // D1_RECOIL_PROBE
float g_slot_phase[8] = {-1, -1, -1, -1, -1, -1, -1, -1};

// The probe's view of the kick: how many recoil slots start (a phase back to its start) and how
// fast a slot's phase runs against the passes' time step.
void ProbeSlots(float dt) {
    const u64 base = *reinterpret_cast<const u64*>(MemoryPatcher::g_eboot_address + SlotsPtr);
    if (base == 0) {
        return;
    }
    std::scoped_lock lk{g_mutex};
    for (int i = 0; i < 8; ++i) {
        s32 id = -1;
        std::memcpy(&id, reinterpret_cast<const void*>(base + 0x54 * i), sizeof(id));
        if (id == -1) {
            g_slot_phase[i] = -1;
            continue;
        }
        const float phase = F(base + 0x2A0 + 4 * i);
        if (g_slot_phase[i] < 0 || phase < g_slot_phase[i]) {
            ++g_now.shots;
        } else {
            ++g_now.slot_passes;
            g_now.phase_advance += phase - g_slot_phase[i];
            g_now.slot_time += dt;
        }
        g_slot_phase[i] = phase;
    }
}

void PS4_SYSV_ABI OnKickScale(D1DetourRegisters* regs, u64) {
    if (g_probe) {
        ProbeSlots(F(regs->rbp - 0x6C));
    }
    if (!g_fix) {
        return;
    }
    const u64 clock = *reinterpret_cast<const u64*>(MemoryPatcher::g_eboot_address + ClockPtr);
    if (clock == 0) {
        return;
    }
    const float tick = F(clock + 8);
    if (!(tick > 0.0f) || tick >= 1.0f / 30.0f - 1e-6f) {
        return; // the stock 30 Hz clock (or an unreadable one): as the game does
    }
    // The kick's strengths are per 30 Hz tick, and dt / tick is dt x 60 on the 60 Hz clock (dt x 30
    // at stock): dt is scaled by tick x 30, so the kick per second is the 30 Hz game's, as smoothly
    // as the frame rate allows. (Running it once per 1/30 s instead, 11 Dec, moved the
    // camera in visible 30 Hz steps and kicked no less.)
    float* dt = reinterpret_cast<float*>(regs->rbp - 0x6C);
    *dt *= tick * 30.0f;
}

int g_item_level_cap = 60; // D1_ITEM_LEVEL_CAP; 0 = off
bool g_quality_probe = false;

void PS4_SYSV_ABI OnStatReturn(D1DetourRegisters* regs, u64) {
    if (g_item_level_cap <= 0) {
        return;
    }
    const s32 cap = 200 + 10 * (std::max(g_item_level_cap, 40) - 40);
    const auto value = static_cast<s32>(regs->rax & 0xFFFFFFFF);
    if (value <= cap) {
        return;
    }
    regs->rax = static_cast<u32>(cap);
    regs->rbx = (regs->rbx & ~u64{0xFFFFFFFF}) | static_cast<u32>(cap);
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1) < 40) {
        LOG_INFO(Core, "D1 item cap: stat value {} lowered to {}", value, cap);
    }
}

std::mutex g_quality_mutex;
std::set<std::string> g_quality_seen;

void PS4_SYSV_ABI OnQualityReturn(D1DetourRegisters* regs, u64) {
    u64 item = 0;
    std::memcpy(&item, reinterpret_cast<const void*>(regs->rbp - 0x70), sizeof(item));
    if (item == 0) {
        return;
    }
    const auto* p = reinterpret_cast<const u8*>(item);
    u16 grid = 0;
    std::memcpy(&grid, p + 0x20, sizeof(grid));
    std::string states;
    for (int i = 0; i < 36; ++i) {
        states += static_cast<char>('0' + std::min<int>(p[0x22 + i], 9));
    }
    auto quality = static_cast<s16>(regs->r14 & 0xFFFF);
    if (g_item_level_cap > 0 && quality > 0) {
        s32 level = 0;
        s16 offset = 0;
        std::memcpy(&level, p - 0x38 + 0x18, sizeof(level));
        std::memcpy(&offset, p - 0x38 + 0x20, sizeof(offset));
        const int room = std::max(0, (g_item_level_cap - level) * 10 - int(offset));
        if (quality > room) {
            quality = static_cast<s16>(room);
            regs->r14 = (regs->r14 & ~u64{0xFFFF}) | static_cast<u16>(quality);
        }
    }
    if (!g_quality_probe) {
        return;
    }
    const std::string key = fmt::format("{} {} {}", grid, states, quality);
    std::scoped_lock lk{g_quality_mutex};
    if (g_quality_seen.size() < 2000 && g_quality_seen.insert(key).second) {
        LOG_INFO(Core, "D1 quality probe: grid {} nodes {} talent quality {}", grid, states,
                 quality);
    }
}

} // namespace

void Install() {
    if (!Core::IsSupportedD1Build()) {
        return;
    }
    const char* f = std::getenv("D1_RECOIL_FIX");
    g_fix = f == nullptr || std::strcmp(f, "0") != 0;
    const char* rp = std::getenv("D1_RECOIL_PROBE");
    g_probe = rp != nullptr && std::strcmp(rp, "1") == 0;
    if (g_fix || g_probe) {
        LOG_INFO(Core, "D1 recoil fix: {}",
                 !InstallD1Detour(KickScale, KickScaleSpan, OnKickScale)
                     ? "not installed (bytes differ)"
                 : g_fix ? "the kick is per 30 Hz tick at any frame rate"
                         : "off (probe only)");
    }
    if (const char* c = std::getenv("D1_ITEM_LEVEL_CAP"); c != nullptr && *c != '\0') {
        g_item_level_cap = std::max(0, std::atoi(c));
    }
    if (const char* q = std::getenv("D1_QUALITY_PROBE"); q != nullptr && std::strcmp(q, "1") == 0) {
        g_quality_probe = true;
    }
    if (g_item_level_cap > 0 || g_quality_probe) {
        const bool on = InstallD1Detour(QualityReturn, QualityReturnSpan, OnQualityReturn) &&
                        (g_item_level_cap <= 0 ||
                         (InstallD1Detour(StatReturn, StatReturnSpan, OnStatReturn, true) &&
                          InstallD1Detour(StatReturn2, StatReturn2Span, OnStatReturn, true)));
        LOG_INFO(Core, "D1 item cap: {}{}",
                 !on                    ? "not installed (bytes differ)"
                 : g_item_level_cap > 0 ? fmt::format("level {} with upgrades", g_item_level_cap)
                                        : std::string("off"),
                 g_quality_probe ? ", quality probe listening" : "");
    }
    const char* v = std::getenv("D1_RECOIL_PROBE");
    if (v == nullptr || std::strcmp(v, "1") != 0) {
        return;
    }
    const int on = int(InstallD1Detour(LookEntry, LookEntrySpan, OnLookEntry, true)) +
                   int(InstallD1Detour(WindowAdd, WindowAddSpan, OnWindowAdd)) +
                   int(InstallD1Detour(Recovery, RecoverySpan, OnRecovery)) +
                   int(InstallD1Detour(ViewOut, ViewOutSpan, OnViewOut));
    LOG_INFO(Core, "D1 recoil probe: {} of 4 sites listening", on);
}

} // namespace Core::D1Recoil
