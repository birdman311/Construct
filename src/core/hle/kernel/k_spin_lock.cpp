// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "core/hle/kernel/k_spin_lock.h"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#define KSPINLOCK_PAUSE() _mm_pause()
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define KSPINLOCK_PAUSE() _mm_pause()
#else
#define KSPINLOCK_PAUSE() ((void)0)
#endif

namespace Kernel {

void KSpinLock::Lock() {
    // The scheduler lock is held only briefly, but std::mutex puts a waiting core to sleep
    // at once and waking it costs far more than the hold. A profile of HWAI fights showed
    // CPUCore_0 asleep here ~10% of the time. Spin a short while first, then block.
    for (int i = 0; i < 128; ++i) {
        if (m_lock.try_lock()) {
            return;
        }
        for (int j = 0; j < 8; ++j) {
            KSPINLOCK_PAUSE();
        }
    }
    m_lock.lock();
}

void KSpinLock::Unlock() {
    m_lock.unlock();
}

bool KSpinLock::TryLock() {
    return m_lock.try_lock();
}

} // namespace Kernel
