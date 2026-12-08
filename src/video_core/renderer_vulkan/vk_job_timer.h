// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <deque>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;

/// Diagnostics (CONSTRUCT_GPU_TIMES=1): times every draw and dispatch on the host GPU and logs the
/// slow ones. Everything runs on the scheduler's worker thread.
class JobTimer {
public:
    enum class Kind : u32 { Begin, Uploads, Other, Draw, DrawIndirect, Dispatch, DispatchIndirect };

    struct Job {
        Kind kind;
        u32 a, b, c;  ///< draws: vertices, instances, target size; dispatches: groups
        u64 vs, fs;   ///< shader hashes; dispatches: the compute shader in vs
    };

    /// Null unless enabled and supported.
    static std::unique_ptr<JobTimer> Create(const Device& device);

    explicit JobTimer(const Device& device);

    void BeginSubmission(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf);

    /// The work recorded since the previous mark was this job.
    void Mark(vk::CommandBuffer cmdbuf, const Job& job);

    /// Last mark of the submission, before its command buffer ends.
    void EndSubmission(vk::CommandBuffer cmdbuf);

    /// Reads the times of finished submissions.
    void Collect();

private:
    static constexpr u32 NUM_SLABS = 32;
    static constexpr u32 SLAB_SIZE = 4096;

    struct Slab {
        std::vector<Job> jobs;
        std::chrono::steady_clock::time_point submitted;
        u32 lost{};
    };

    struct Total {
        double ms{}, longest{};
        u64 count{};
        Job slowest{};
    };

    void Write(vk::CommandBuffer cmdbuf, const Job& job, VkPipelineStageFlagBits stage);
    void Report();

    const Device& device;
    double tick_ms;
    vk::QueryPool pool;
    std::array<Slab, NUM_SLABS> slabs;
    std::vector<u32> free_slabs;
    std::deque<u32> pending;
    u32 current = NUM_SLABS;
    std::vector<u64> times;
    u64 last_end{};
    std::map<std::tuple<u32, u64, u64>, Total> totals;
    u64 submissions{}, untimed{}, lost{};
    std::chrono::steady_clock::time_point last_report = std::chrono::steady_clock::now();
};

} // namespace Vulkan
