// SPDX-FileCopyrightText: Copyright 2026 d1reimagined contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// D1 (CUSA00219, executable 56578): D1_INTERP=1 renders above the fixed 60 Hz simulation.
//
// The simulation stays at the 60 Hz time-control patch's 60 ticks a second, with the fixed-clock
// override byte off (0x18DCAA4 = 0, the "engine elapsed-time ticks" patch): the engine's own
// accumulator (0x591710) then ticks by wall time and allows frames with no tick. D1_INTERP turns
// the outer deadline off (0x594A8E jg -> nops) and presents flips as they arrive (as
// D1_FLIP_IMMEDIATE), so frames are limited by the renderer while the vblank stays at the
// configured 60. Its phase 0 fixes keep per-frame systems at wall speed; the phase 1 camera blend
// of the 01.29 design (2026-10-07 handoff, 2-frame-rate-independence, source/d1_frame_time.c) is
// here but off by default (camera mode 2), since in play it made turning and emotes jitter while
// the director every frame alone looked smooth. Every 56578
// address below was re-derived in the 56578 eboot (01.29 address in brackets):
//
//   G  = *0x26BC880 [0x26a3c00]  +0x08 h (tick length), +0x0C tick count
//   G2 = *0x26BC888 [0x26a3c08]  +0x00 flags (bit 1 paused, 0x591B30), +0x08 the kept fraction of
//                                a tick, written by 0x591710 at 0x591A14 [0x5905c0 / 0x5908c4]
//   frame record 0x26C6FD8 [0x26ae348]: two 0x38-byte slots, published index at +0x70 (0x591F90);
//                                +0x08 the frame's share of its catch-up group, +0x0C accepted
//                                time, +0x2B last frame of the group
//   camera globals *0x273C3E0 [0x2723060]: +0x46C position, +0x494 forward, +0x4A0 up
//
// Phase 0 (per-frame units, wrong once frames outnumber ticks):
//   director  F11's 0x4CCA40 [0x4cba50] calls the camera director 0x8EFAB0 [0x8ede20] at
//             0x4CCA7C with XMM0 = h every frame. It now gets the wall time since its last run
//             (0.5..100 ms), so its smoothing keeps wall speed. It must run every frame: gating it
//             to tick frames (the 01.29 design) drew the first-person gun and the Ghost twice.
//   fades     F10 passes the frame's share to 0x7CE920, 0x7D8C30, 0x873F50 [0x7ccca0, 0x7d6fb0,
//             0x8722c0] on tick frames only: they now get h.
//   cloth     0x7F2585 / 0x7F258F [0x7f0905 / 0x7f090f] load a constant 0.0333 s per solve: now
//             the frame's share (record +0x08), found by the packet (RDX) in a ring the view-build
//             wrap fills; no match: the packet's accepted time (+0x192E8).
//   UI clock  0x94CE00 [0x94b160] adds trunc(dt x 1000) ms a frame (0x94CE71 vmulss, 0x94CE79
//             vcvttss2si): the fraction is carried.
// Phase 1 (interpolation):
//   alpha     the record's +0x2B frame: G2+8 (clamped 0..1), else 1. With the override byte on,
//             G2+8 belongs to no tick, so alpha is 1 and nothing is blended or added.
//   camera    the extract-path view build 0x814A10 [0x812d90] (called from the extract jobs at
//             0x7EBE7C / 0x7ECE89 with RDI = the frame packet) serves its view callback's getter
//             call 0x52CE65 -> 0x8F4B10 [0x52be45 -> 0x8f2e80] (RDI position, RSI forward, RDX up),
//             on that thread only, the live camera position pulled back by the part of the last
//             tick step still to come: live - (cur - prev) x (1 - t), where prev and cur are the
//             director's results on the last two tick frames (taken when it returns, 0x4CCA81).
//             The rotation stays live (the director turns the view every frame; pulling it back
//             made the gun jitter). Both views (world and first person, switch 0x814ADD
//             [0x812e5d]) get the same camera: blending only the world view showed the gun twice.
//             Cuts and respawns are not blended.
// Build 56578 provenance: every 56578 VA below was derived from the 56578 eboot by matching
// the 01.29 frame-rate/clock globals and call graph (56578 VAs vs 01.29 in brackets above):
//   Clock/record/override: *0x26BC880, *0x26BC888, 0x26C6FD8 (updated by 0x591710/0x591F90),
//                          0x18DCAA4 (fixed-clock override byte), 0x594A8E (outer jg deadline)
//   Director/view/getter:  0x4CCA40 -> 0x8EFAB0, *0x273C3E0, 0x814A10 (jobs 0x7EBE7C/0x7ECE89),
//                          0x52CE65 -> 0x8F4B10, 0x82F460 shader time
//   Per-frame units:       fades 0x7CE920/0x7D8C30/0x873F50, cloth 0x7F2585/0x7F258F, UI 0x94CE71
// Tuned/observed constants (empirical in build 56578 playtests):
//   StallNs = 50 ms (3 ticks at 60 Hz); director dt clamp 0.0005..0.1 s; camera cut thresholds
//   2.5 units/tick step or (>90 deg turn && >0.5 units/tick step); getter match tol 1e-4.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

#include "common/logging/log.h"
#include "common/memory_patcher.h"
#include "common/path_util.h"
#include "core/cpu_patches.h"
#include "core/d1_frame_time.h"

namespace Core::D1FrameTime {

namespace {

constexpr u64 ClockPtr = 0x26BC880;
constexpr u64 ControlPtr = 0x26BC888;
constexpr u64 FrameRecord = 0x26C6FD8;
constexpr u64 CameraPtr = 0x273C3E0;
constexpr u64 OverrideByte = 0x18DCAA4;
constexpr u64 OuterDeadline = 0x594A8E;
constexpr std::array<u8, 2> OuterDeadlineSpan = {0x7F, 0x50}; // jg 0x594AE0

constexpr u64 DirectorCall = 0x4CCA7C; // call 0x8EFAB0
constexpr std::array<u8, 5> DirectorCallSpan = {0xE8, 0x2F, 0x30, 0x42, 0x00};
constexpr u64 DirectorReturn = 0x4CCA81; // mov r15,[rbx]; cmp byte [r15+2],0
constexpr std::array<u8, 8> DirectorReturnSpan = {0x4C, 0x8B, 0x3B, 0x41, 0x80, 0x7F, 0x02, 0x00};

constexpr std::array<u64, 3> FadeEntries = {0x7CE920, 0x7D8C30, 0x873F50};
constexpr std::array<std::array<u8, 6>, 3> FadeSpans = {{
    {0x55, 0x48, 0x89, 0xE5, 0x41, 0x56},
    {0x55, 0x48, 0x89, 0xE5, 0x41, 0x56},
    {0x55, 0x48, 0x89, 0xE5, 0x41, 0x57},
}};

constexpr u64 ClothLoadA = 0x7F2585; // vmovss xmm0,[0x1660790] (0.0333)
constexpr std::array<u8, 8> ClothSpanA = {0xC5, 0xFA, 0x10, 0x05, 0x03, 0xE2, 0xE6, 0x00};
constexpr u64 ClothLoadB = 0x7F258F;
constexpr std::array<u8, 8> ClothSpanB = {0xC5, 0xFA, 0x10, 0x05, 0xF9, 0xE1, 0xE6, 0x00};
constexpr u64 PacketAccepted = 0x192E8;

constexpr u64 UiMultiply = 0x94CE71; // vmulss xmm0,xmm0,[1000.0]
constexpr std::array<u8, 8> UiSpan = {0xC5, 0xFA, 0x59, 0x05, 0x97, 0x02, 0xD2, 0x00};

constexpr u64 ViewCallA = 0x7EBE7C; // call 0x8152C0 (jmp 0x814A10)
constexpr std::array<u8, 5> ViewCallSpanA = {0xE8, 0x3F, 0x94, 0x02, 0x00};
constexpr u64 ViewDoneA = 0x7EBE81; // call 0x841F10
constexpr std::array<u8, 5> ViewDoneSpanA = {0xE8, 0x8A, 0x60, 0x05, 0x00};
constexpr u64 ViewCallB = 0x7ECE89;
constexpr std::array<u8, 5> ViewCallSpanB = {0xE8, 0x32, 0x84, 0x02, 0x00};
constexpr u64 ViewDoneB = 0x7ECE8E;
constexpr std::array<u8, 5> ViewDoneSpanB = {0xE8, 0x7D, 0x50, 0x05, 0x00};
constexpr u64 FirstPersonSwitch = 0x814ADD; // lea r14,[0x26F1770]
constexpr std::array<u8, 7> FirstPersonSpan = {0x4C, 0x8D, 0x35, 0x8C, 0xCC, 0xED, 0x01};
constexpr u64 GetterCall = 0x52CE65; // call 0x8F4B10
constexpr std::array<u8, 5> GetterCallSpan = {0xE8, 0xA6, 0x7C, 0x3C, 0x00};
constexpr u64 GetterReturn = 0x52CE6A; // lea rdi,[rbx+0x100]
constexpr std::array<u8, 7> GetterReturnSpan = {0x48, 0x8D, 0xBB, 0x00, 0x01, 0x00, 0x00};
constexpr u64 ShaderTimeA = 0x7EBEAA; // call 0x82F460 (RBX = the time block, packet + 0x18960)
constexpr std::array<u8, 5> ShaderTimeSpanA = {0xE8, 0xB1, 0x35, 0x04, 0x00};
constexpr u64 ShaderTimeB = 0x7ECEB7;
constexpr std::array<u8, 5> ShaderTimeSpanB = {0xE8, 0xA4, 0x25, 0x04, 0x00};

constexpr u64 StallNs = 50'000'000; // no tick for three tick periods

std::atomic<bool> g_enabled{false};
std::atomic<bool> g_blocked{false};   // set if fixed-clock override is still on
std::atomic<bool> g_alpha_one{false}; // the fixed-clock override is on: G2+8 belongs to no tick
std::atomic<bool> g_director{false};  // the director's call and return are hooked
std::atomic<bool> g_deadline_patched{false}; // Install wrote the outer-deadline NOPs
// Camera mode (0 default, or 1/2 via D1_INTERP_CAMERA or user/d1-interp-camera.txt at boot).
// 0 avoids view/getter/shader-time detours; WatchMode switches mode live only if detours installed.
std::atomic<int> g_mode{0};
// Optional runtime toggles via user/d1-interp-camera.txt: H forces engine h for director,
// U disables unit fixes (cloth/fades/UI clock). (Executable code is never rewritten live.)
std::atomic<bool> g_director_h{false}, g_units_off{false};

template <typename T>
T Read(uintptr_t addr) {
    T v;
    std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(T));
    return v;
}

template <typename T>
void Write(uintptr_t addr, T v) {
    std::memcpy(reinterpret_cast<void*>(addr), &v, sizeof(T));
}

uintptr_t Base() {
    return static_cast<uintptr_t>(MemoryPatcher::g_eboot_address);
}

uintptr_t Pointer(u64 vaddr) {
    return static_cast<uintptr_t>(Read<u64>(Base() + vaddr));
}

u64 NowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

float* SavedXmm(D1DetourRegisters* regs, int i) {
    // InstallD1Detour's trampoline saves ymm0-15 below the registers, 32-aligned.
    const uintptr_t area = (reinterpret_cast<uintptr_t>(regs) & ~uintptr_t{31}) - 16 * 32;
    return reinterpret_cast<float*>(area + i * 32);
}

void SetXmm0(D1DetourRegisters* regs, float v) {
    float* x = SavedXmm(regs, 0);
    x[0] = v;
    x[1] = x[2] = x[3] = 0.0f; // as a vmovss load leaves them
}

// h and the tick count; h falls back to 1/60 when the block is absent or the value implausible.
float TickH(u32* ticks) {
    const uintptr_t g = Pointer(ClockPtr);
    float h = 1.0f / 60.0f;
    *ticks = 0;
    if (g == 0) {
        return h;
    }
    const float v = Read<float>(g + 0x08);
    if (v > 0.001f && v < 0.1f) {
        h = v;
    }
    *ticks = Read<u32>(g + 0x0C);
    return h;
}

bool Paused() { // 0x591B30
    const uintptr_t g = Pointer(ClockPtr), g2 = Pointer(ControlPtr);
    return g != 0 && g2 != 0 && Read<u8>(g) != 0 && (Read<u8>(g2) & 2) != 0;
}

float KeptFraction() {
    const uintptr_t g2 = Pointer(ControlPtr);
    if (g2 == 0) {
        return 1.0f;
    }
    const float f = Read<float>(g2 + 0x08);
    return f >= 0.0f ? std::min(f, 1.0f) : 0.0f; // NaN -> 0
}

uintptr_t Record() {
    const s32 idx = Read<s32>(Base() + FrameRecord + 0x70);
    return Base() + FrameRecord + (idx & 1) * 0x38;
}

// ---- counters (reported every 5 s from the director's thread) ----
struct Counters {
    std::atomic<u64> builds, runs, stall_runs, resyncs, blends, snaps, conflicts, served, mismatch,
        time_adds, cloth, cloth_fallback, fades, ui;
};
Counters c;
u64 g_report_ns = 0;

void Count(std::atomic<u64>& n) {
    n.fetch_add(1, std::memory_order_relaxed);
}
u64 Take(std::atomic<u64>& n) {
    return n.exchange(0, std::memory_order_relaxed);
}

void Report(u64 now) {
    if (g_report_ns == 0) {
        g_report_ns = now;
        return;
    }
    if (now - g_report_ns < 5'000'000'000ull) {
        return;
    }
    g_report_ns = now;
    LOG_INFO(Lib_VideoOut,
             "D1_INTERP 5 s: {} view builds, director {} runs / {} stalled; camera {} blended, {} "
             "snaps, {} resyncs, {} conflicts, {} served, {} mismatched; shader time {}; cloth "
             "{} ({} fallback); fades {}; ui {}",
             Take(c.builds), Take(c.runs), Take(c.stall_runs), Take(c.blends), Take(c.snaps),
             Take(c.resyncs), Take(c.conflicts), Take(c.served), Take(c.mismatch),
             Take(c.time_adds), Take(c.cloth), Take(c.cloth_fallback), Take(c.fades), Take(c.ui));
}

// ---- the camera director: every frame, with the wall time since its last run ----
// Skipping it on frames without a tick (the 01.29 design's gate) drew the first-person gun and the
// Ghost twice and flickered: the game expects it every frame. It now runs every frame as shipped,
// with real time instead of h, so its smoothing keeps wall speed above 60 FPS ('H' in the mode file
// restores the engine's h). Its result after each tick is the snapshot the blend works from.
struct Pose {
    std::array<float, 3> pos, fwd, up;
};

Pose ReadPose(uintptr_t cam) {
    Pose p;
    std::memcpy(p.pos.data(), reinterpret_cast<const void*>(cam + 0x46C), 12);
    std::memcpy(p.fwd.data(), reinterpret_cast<const void*>(cam + 0x494), 12);
    std::memcpy(p.up.data(), reinterpret_cast<const void*>(cam + 0x4A0), 12);
    return p;
}

float Dist(const std::array<float, 3>& a, const std::array<float, 3>& b) {
    const float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return std::sqrt(x * x + y * y + z * z);
}

float Dot(const std::array<float, 3>& a, const std::array<float, 3>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

std::array<float, 3> Normalized(std::array<float, 3> v, const std::array<float, 3>& fallback) {
    const float n = std::sqrt(Dot(v, v));
    if (!(n > 1e-6f)) {
        return fallback;
    }
    for (float& x : v) {
        x /= n;
    }
    return v;
}

struct Snapshots {
    bool valid = false;
    Pose prev{}, cur{}; // the director's result after the last two ticks it saw
    u32 ticks = 0;      // the tick count at cur
    u32 span = 1;       // ticks between prev and cur
};
std::mutex g_snap_mutex;
Snapshots g_snap;

struct DirectorState {
    bool init = false;
    u32 seen_ticks = 0;
    u64 last_run_ns = 0, last_change_ns = 0;
    bool stall = false; // this run: paused or no tick for three periods
};
DirectorState g_dir; // F11 runs once per outer frame, frames are serialized

void PS4_SYSV_ABI DirectorBefore(D1DetourRegisters* regs, u64) {
    const u64 now = NowNs();
    Report(now);
    u32 ticks = 0;
    TickH(&ticks);
    auto& d = g_dir;
    if (!d.init) {
        d.init = true;
        d.seen_ticks = ticks;
        d.last_run_ns = d.last_change_ns = now;
        return; // the engine's h, once
    }
    if (ticks != d.seen_ticks) {
        d.seen_ticks = ticks;
        d.last_change_ns = now;
    }
    d.stall = Paused() || now - d.last_change_ns > StallNs;
    if (d.stall) {
        Count(c.stall_runs);
    }
    if (!g_director_h.load(std::memory_order_relaxed)) {
        SetXmm0(regs, std::clamp((now - d.last_run_ns) * 1e-9f, 0.0005f, 0.1f));
    }
    d.last_run_ns = now;
    Count(c.runs);
}

void PS4_SYSV_ABI DirectorAfter(D1DetourRegisters*, u64) {
    const uintptr_t cam = Pointer(CameraPtr);
    if (cam == 0) {
        return;
    }
    const Pose pose = ReadPose(cam);
    u32 ticks = 0;
    TickH(&ticks);
    std::scoped_lock lk{g_snap_mutex};
    auto& s = g_snap;
    if (g_dir.stall) {
        s.valid = false;
        return;
    }
    if (!s.valid) {
        s.prev = s.cur = pose;
        s.ticks = ticks;
        s.span = 1;
        s.valid = true;
        Count(c.snaps);
        return;
    }
    if (ticks == s.ticks) {
        return; // no tick this frame: the director only smoothed
    }
    const s32 delta = static_cast<s32>(ticks - s.ticks);
    s.prev = s.cur;
    s.cur = pose;
    s.ticks = ticks;
    s.span = static_cast<u32>(std::clamp(delta, 1, 2));
    // Cuts are not blended: the tick count set from outside, a jump over 2.5 units a tick, or a
    // turn over 90 degrees a tick together with a step over 0.5 units a tick.
    const float step = Dist(s.prev.pos, s.cur.pos) / s.span;
    const float cos_turn = Dot(Normalized(s.prev.fwd, s.cur.fwd), Normalized(s.cur.fwd, s.cur.fwd));
    if (delta < 1 || delta > 2) {
        s.prev = s.cur;
        Count(c.resyncs);
    } else if (step > 2.5f || (cos_turn < 0.0f && step > 0.5f) || !std::isfinite(step)) {
        s.prev = s.cur;
        Count(c.snaps);
    }
}

// The live position pulled back by the part of the last tick step still to come:
// live - (cur - prev) x (1 - t). Only the position: the director turns the view every frame
// itself, and pulling the rotation back as well made the gun and the Ghost jitter when turning.
Pose Corrected(const Pose& live, const Pose& prev, const Pose& cur, float t) {
    const float k = 1.0f - t;
    Pose r = live;
    for (int i = 0; i < 3; ++i) {
        r.pos[i] = live.pos[i] - (cur.pos[i] - prev.pos[i]) * k;
    }
    return r;
}

struct ThreadView {
    bool active = false; // between the extract build's start and its end
    Pose blend{}, live{};
    uintptr_t out[3] = {0, 0, 0};
    bool alpha_valid = false; // for the shader-time call later in the same job
    float alpha = 1.0f;
};
thread_local ThreadView tl;

// The cloth's share by packet: (packet, accepted, share), filled at the view build.
struct ShareEntry {
    std::atomic<u64> packet{0};
    std::atomic<u32> accepted{0}, share{0};
};
std::array<ShareEntry, 8> g_shares;
std::atomic<u32> g_share_next{0};

float AlphaNow(uintptr_t rec) {
    if (g_alpha_one) {
        return 1.0f;
    }
    return Read<u8>(rec + 0x2B) != 0 ? KeptFraction() : 1.0f;
}

void PS4_SYSV_ABI ViewBefore(D1DetourRegisters* regs, u64) {
    Count(c.builds);
    tl.active = false;
    tl.out[0] = tl.out[1] = tl.out[2] = 0;
    const uintptr_t rec = Record();
    const u64 packet = regs->rdi;
    // Stash this frame's share for the cloth solve of the same packet.
    {
        const u32 slot = g_share_next.fetch_add(1, std::memory_order_relaxed) % g_shares.size();
        auto& e = g_shares[slot];
        e.packet.store(0, std::memory_order_relaxed);
        e.accepted.store(Read<u32>(rec + 0x0C), std::memory_order_relaxed);
        e.share.store(Read<u32>(rec + 0x08), std::memory_order_relaxed);
        e.packet.store(packet, std::memory_order_release);
    }
    const float alpha = AlphaNow(rec);
    tl.alpha = alpha;
    const int mode = g_mode.load(std::memory_order_relaxed);
    tl.alpha_valid = !g_alpha_one.load(std::memory_order_relaxed) && mode != 0;
    const uintptr_t cam = Pointer(CameraPtr);
    if (cam == 0 || g_alpha_one.load(std::memory_order_relaxed) ||
        !g_director.load(std::memory_order_relaxed) || mode == 0) {
        return;
    }
    const Pose live = ReadPose(cam);
    std::unique_lock lk{g_snap_mutex, std::try_to_lock};
    if (!lk.owns_lock()) {
        Count(c.conflicts);
        return;
    }
    const auto& s = g_snap;
    if (!s.valid || s.prev.pos == s.cur.pos) {
        return; // nothing to blend: served live
    }
    const float t = std::clamp((static_cast<float>(s.span) - 1.0f + alpha) / s.span, 0.0f, 1.0f);
    if (t >= 1.0f) {
        return;
    }
    tl.blend = Corrected(live, s.prev, s.cur, t);
    tl.live = live;
    tl.active = true;
    Count(c.blends);
}

void PS4_SYSV_ABI ViewDone(D1DetourRegisters*, u64) {
    tl.active = false;
}

void PS4_SYSV_ABI FirstPersonView(D1DetourRegisters*, u64) {
    if (g_mode.load(std::memory_order_relaxed) != 2) {
        tl.active = false; // mode 1: the first-person view on the live pose
    }
}

void WatchMode() {
    const auto file =
        Common::FS::GetUserPath(Common::FS::PathType::UserDir) / "d1-interp-camera.txt";
    int last = -1;
    for (;;) {
        std::ifstream in(file);
        char ch = 0;
        if (in.get(ch) && ch >= '0' && ch <= '2') {
            g_mode.store(ch - '0', std::memory_order_relaxed);
            std::string rest;
            std::getline(in, rest);
            const bool dd = rest.find('H') != std::string::npos;
            const bool u = rest.find('U') != std::string::npos;
            if (dd != g_director_h.exchange(dd) || u != g_units_off.exchange(u)) {
                LOG_INFO(Lib_VideoOut, "D1_INTERP: director dt {}, unit fixes {}",
                         dd ? "h" : "wall time", u ? "off" : "on");
            }
        }
        if (const int now = g_mode.load(std::memory_order_relaxed); now != last) {
            LOG_INFO(Lib_VideoOut, "D1_INTERP: camera mode {} ({})", now,
                     now == 0   ? "nothing interpolated"
                     : now == 1 ? "world view blended, first-person view live"
                                : "both views blended");
            last = now;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}

void PS4_SYSV_ABI GetterBefore(D1DetourRegisters* regs, u64) {
    if (!tl.active) {
        return;
    }
    tl.out[0] = regs->rdi;
    tl.out[1] = regs->rsi;
    tl.out[2] = regs->rdx;
}

void PS4_SYSV_ABI GetterAfter(D1DetourRegisters*, u64) {
    if (!tl.active || tl.out[0] == 0) {
        return;
    }
    const std::array<const std::array<float, 3>*, 3> live = {&tl.live.pos, &tl.live.fwd,
                                                             &tl.live.up};
    const std::array<const std::array<float, 3>*, 3> blend = {&tl.blend.pos, &tl.blend.fwd,
                                                              &tl.blend.up};
    for (int i = 0; i < 3; ++i) {
        auto* out = reinterpret_cast<float*>(tl.out[i]);
        // Only outputs that are the live pose (the getter's own fallbacks are left alone).
        bool same = true;
        for (int k = 0; k < 3; ++k) {
            same = same && std::fabs(out[k] - (*live[i])[k]) <= 1e-4f * (1.0f + std::fabs(out[k]));
        }
        if (same) {
            std::memcpy(out, blend[i]->data(), 12);
        } else {
            Count(c.mismatch);
        }
    }
    tl.out[0] = tl.out[1] = tl.out[2] = 0;
    Count(c.served);
}

void PS4_SYSV_ABI ShaderTimeAfter(D1DetourRegisters* regs, u64) {
    if (!tl.alpha_valid) {
        return;
    }
    tl.alpha_valid = false;
    u32 ticks = 0;
    const float add = tl.alpha * TickH(&ticks);
    const uintptr_t block = static_cast<uintptr_t>(regs->rbx);
    const float a = Read<float>(block + 0x0C);
    const bool d_follows = Read<float>(block + 0x18) == a;
    Write<float>(block + 0x0C, a + add);
    Write<float>(block + 0x10, Read<float>(block + 0x10) + add);
    Write<float>(block + 0x14, Read<float>(block + 0x14) + add);
    if (d_follows) {
        Write<float>(block + 0x18, a + add);
    }
    Count(c.time_adds);
}

// ---- phase 0 units ----
void PS4_SYSV_ABI ClothShare(D1DetourRegisters* regs, u64) {
    if (g_units_off.load(std::memory_order_relaxed)) {
        return; // the engine's 0.0333 is already in XMM0
    }
    const u64 packet = regs->rdx;
    const u32 accepted = Read<u32>(static_cast<uintptr_t>(packet) + PacketAccepted);
    float share = 0.0f;
    bool found = false;
    for (auto& e : g_shares) {
        if (e.packet.load(std::memory_order_acquire) == packet &&
            e.accepted.load(std::memory_order_relaxed) == accepted) {
            const u32 bits = e.share.load(std::memory_order_relaxed);
            std::memcpy(&share, &bits, 4);
            found = true;
            break;
        }
    }
    if (!found) {
        std::memcpy(&share, &accepted, 4);
        Count(c.cloth_fallback);
    }
    if (!(share >= 0.0f)) {
        share = 0.0f;
    }
    SetXmm0(regs, std::min(share, 0.1f));
    Count(c.cloth);
}

void PS4_SYSV_ABI FadeH(D1DetourRegisters* regs, u64) {
    if (g_units_off.load(std::memory_order_relaxed)) {
        return;
    }
    u32 ticks = 0;
    SetXmm0(regs, TickH(&ticks));
    Count(c.fades);
}

float g_ui_fraction = 0.0f; // 0x94CE00 has one caller (F11), once per frame

void PS4_SYSV_ABI UiCarry(D1DetourRegisters* regs, u64) {
    if (g_units_off.load(std::memory_order_relaxed)) {
        return;
    }
    float* x = SavedXmm(regs, 0);
    const float v = x[0] * 1000.0f + g_ui_fraction;
    if (!(v >= 0.0f) || v > 1e6f) {
        return;
    }
    const float n = std::floor(v);
    g_ui_fraction = v - n;
    x[0] = (n + 0.5f) / 1000.0f; // the engine's x1000 and truncation then give n
    Count(c.ui);
}

bool EnvOn(const char* name) {
    const char* s = std::getenv(name);
    return s != nullptr && std::strcmp(s, "1") == 0;
}

int g_installed = 0, g_applicable = 0;

bool Detour(const char* what, u64 site, std::span<const u8> span, D1DetourCallback cb,
            bool after = false) {
    ++g_applicable;
    if (InstallD1Detour(site, span, cb, after)) {
        ++g_installed;
        return true;
    }
    LOG_ERROR(Lib_VideoOut, "D1_INTERP: {} ({:#x}) was refused", what, site);
    return false;
}

} // namespace

bool Enabled() {
    static const bool on = EnvOn("D1_INTERP");
    return on && !g_blocked.load(std::memory_order_relaxed);
}

bool ImmediateActive() {
    return g_enabled.load(std::memory_order_relaxed) && !g_blocked.load(std::memory_order_relaxed);
}

void Install() {
    const bool env_on = Enabled();
    if (!env_on || MemoryPatcher::g_game_serial != "CUSA00219") {
        return;
    }
    // Check fixed-clock override BEFORE touching OuterDeadline: if still on, uncapping the
    // deadline would speed up the simulation, so refuse D1_INTERP and fall back cleanly.
    const bool alpha_one = Read<u8>(Base() + OverrideByte) != 0;
    g_alpha_one.store(alpha_one, std::memory_order_relaxed);
    if (alpha_one) {
        g_blocked.store(true, std::memory_order_relaxed);
        LOG_ERROR(Lib_VideoOut,
                  "D1_INTERP: fixed-clock override byte {:#x} is still on (one tick per frame); "
                  "enable the patch \"engine elapsed-time ticks, fixed-clock override off\". "
                  "Disabling D1_INTERP so gameplay cannot speed up.",
                  OverrideByte);
        return;
    }

    // Frames limited by the renderer, not the outer deadline (16.7 or 33.4 ms).
    const uintptr_t deadline = Base() + OuterDeadline;
    if (std::memcmp(reinterpret_cast<const void*>(deadline), OuterDeadlineSpan.data(), 2) == 0) {
        Write<u16>(deadline, 0x9090);
        g_deadline_patched.store(true, std::memory_order_relaxed);
        LOG_INFO(Lib_VideoOut, "D1_INTERP: outer deadline {:#x} off", OuterDeadline);
    } else if (Read<u16>(deadline) == 0x9090) {
        LOG_INFO(Lib_VideoOut, "D1_INTERP: outer deadline {:#x} already off", OuterDeadline);
    } else {
        g_blocked.store(true, std::memory_order_relaxed);
        LOG_ERROR(Lib_VideoOut,
                  "D1_INTERP: outer deadline {:#x} holds unexpected bytes; refusing D1_INTERP",
                  OuterDeadline);
        return;
    }

    int init_mode = 0;
    if (const char* cam = std::getenv("D1_INTERP_CAMERA");
        cam != nullptr && cam[0] >= '0' && cam[0] <= '2') {
        init_mode = cam[0] - '0';
    } else {
        const auto file =
            Common::FS::GetUserPath(Common::FS::PathType::UserDir) / "d1-interp-camera.txt";
        std::ifstream in(file);
        char ch = 0;
        if (in.get(ch) && ch >= '0' && ch <= '2') {
            init_mode = ch - '0';
        }
    }
    g_mode.store(init_mode, std::memory_order_relaxed);

    // The director every frame with wall time; its return takes the tick snapshots.
    g_director.store(
        Detour("director call", DirectorCall, DirectorCallSpan, DirectorBefore) &&
            Detour("director return", DirectorReturn, DirectorReturnSpan, DirectorAfter),
        std::memory_order_relaxed);
    for (size_t i = 0; i < FadeEntries.size(); ++i) {
        Detour("fade/age entry", FadeEntries[i], FadeSpans[i], FadeH);
    }
    Detour("cloth load A", ClothLoadA, ClothSpanA, ClothShare, true);
    Detour("cloth load B", ClothLoadB, ClothSpanB, ClothShare, true);
    Detour("UI clock", UiMultiply, UiSpan, UiCarry);
    if (init_mode != 0) {
        Detour("view build A", ViewCallA, ViewCallSpanA, ViewBefore);
        Detour("view build A done", ViewDoneA, ViewDoneSpanA, ViewDone);
        Detour("view build B", ViewCallB, ViewCallSpanB, ViewBefore);
        Detour("view build B done", ViewDoneB, ViewDoneSpanB, ViewDone);
        Detour("first-person view", FirstPersonSwitch, FirstPersonSpan, FirstPersonView);
        Detour("camera getter", GetterCall, GetterCallSpan, GetterBefore);
        Detour("camera getter return", GetterReturn, GetterReturnSpan, GetterAfter);
        Detour("shader time A", ShaderTimeA, ShaderTimeSpanA, ShaderTimeAfter, true);
        Detour("shader time B", ShaderTimeB, ShaderTimeSpanB, ShaderTimeAfter, true);
    }
    g_enabled.store(true, std::memory_order_relaxed);
    std::thread(WatchMode).detach();
    LOG_INFO(Lib_VideoOut,
             "D1_INTERP: {} of {} sites installed (camera mode {}); director {}; flips presented "
             "as they arrive, vblank at the configured rate",
             g_installed, g_applicable, init_mode,
             g_director.load(std::memory_order_relaxed) ? "every frame with wall time"
                                                        : "as shipped (no camera blend)");
}

} // namespace Core::D1FrameTime
