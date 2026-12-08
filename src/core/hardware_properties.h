// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <tuple>

#include "common/bit_util.h"
#include "common/common_types.h"

namespace Core {

namespace Hardware {

constexpr u64 BASE_CLOCK_RATE = 1'020'000'000; // Default CPU Frequency = 1020 MHz
constexpr u64 CNTFREQ = 19'200'000;            // CNTPCT_EL0 Frequency = 19.2 MHz
// Built for up to 6 emulated cores (Switch 2 games run threads on cores 4 and 5). How many are
// used is the "cpu_cores" setting (4-6), applied when a game boots (SetActiveCpuCores).
constexpr u32 NUM_CPU_CORES = 6;               // Maximum - sync with dynarmic exclusive_monitor.h
constexpr u32 SWITCH1_CPU_CORES = 4;           // Cores a Switch 1 program may address

inline std::atomic<u32> active_cpu_cores{SWITCH1_CPU_CORES};

inline u32 ActiveCpuCores() {
    return active_cpu_cores.load(std::memory_order_relaxed);
}

inline void SetActiveCpuCores(u32 count) {
    active_cpu_cores.store((std::clamp)(count, SWITCH1_CPU_CORES, NUM_CPU_CORES),
                           std::memory_order_relaxed);
}

// Virtual to physical core: the active cores map to themselves; virtual core 63 (the kernel's
// "any core" id) to core 3, everything else to core 0 (as the fixed 4-core map did).
inline s32 VirtualToPhysicalCore(size_t virt_core) {
    if (virt_core < ActiveCpuCores()) {
        return static_cast<s32>(virt_core);
    }
    return virt_core == 63 ? 3 : 0;
}

static constexpr inline size_t NumVirtualCores = Common::BitSize<u64>();

static constexpr inline u64 VirtualCoreMask = [] {
    u64 mask = 0;
    for (size_t i = 0; i < NumVirtualCores; ++i) {
        mask |= (UINT64_C(1) << i);
    }
    return mask;
}();

inline u64 ConvertVirtualCoreMaskToPhysical(u64 v_core_mask) {
    u64 p_core_mask = 0;
    while (v_core_mask != 0) {
        const u64 next = std::countr_zero(v_core_mask);
        v_core_mask &= ~(static_cast<u64>(1) << next);
        p_core_mask |= (static_cast<u64>(1) << VirtualToPhysicalCore(next));
    }
    return p_core_mask;
}

// Cortex-A57 supports 4 memory watchpoints
constexpr u64 NUM_WATCHPOINTS = 4;

} // namespace Hardware

} // namespace Core
