// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <string>

#include <fmt/format.h>

#include "common/logging.h"
#include "video_core/renderer_vulkan/vk_job_timer.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {
namespace {

constexpr double SLOW_JOB_MS = 15.0;

std::string Describe(const JobTimer::Job& job) {
    using Kind = JobTimer::Kind;
    switch (job.kind) {
    case Kind::Begin:
    case Kind::Uploads:
        return "uploads / work between submissions";
    case Kind::Other:
        return "copies, clears and other passes";
    case Kind::Draw:
        return fmt::format("draw vs {:016x} fs {:016x}, {} vertices x {} instances, target {}x{}",
                           job.vs, job.fs, job.a, job.b, job.c >> 16, job.c & 0xffff);
    case Kind::DrawIndirect:
        return fmt::format("indirect draw vs {:016x} fs {:016x}, target {}x{}", job.vs, job.fs,
                           job.c >> 16, job.c & 0xffff);
    case Kind::Dispatch:
        return fmt::format("dispatch cs {:016x}, {}x{}x{} groups", job.vs, job.a, job.b, job.c);
    case Kind::DispatchIndirect:
        return fmt::format("indirect dispatch cs {:016x}", job.vs);
    }
    return {};
}

} // Anonymous namespace

std::unique_ptr<JobTimer> JobTimer::Create(const Device& device) {
    const char* const value = std::getenv("CONSTRUCT_GPU_TIMES");
    if (value == nullptr || value[0] != '1') {
        return nullptr;
    }
    if (!device.IsHostQueryResetSupported() || device.GetTimestampPeriod() <= 0.0f) {
        LOG_WARNING(Render_Vulkan, "GPU times are not supported on this device");
        return nullptr;
    }
    LOG_INFO(Render_Vulkan, "GPU times are on");
    return std::make_unique<JobTimer>(device);
}

JobTimer::JobTimer(const Device& device_)
    : device{device_}, tick_ms{device_.GetTimestampPeriod() / 1e6} {
    pool = device.GetLogical().CreateQueryPool({
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = NUM_SLABS * SLAB_SIZE,
        .pipelineStatistics = 0,
    });
    device.GetLogical().ResetQueryPool(*pool, 0, NUM_SLABS * SLAB_SIZE);
    for (u32 i = 0; i < NUM_SLABS; ++i) {
        free_slabs.push_back(i);
    }
    times.resize(SLAB_SIZE);
}

void JobTimer::Write(vk::CommandBuffer cmdbuf, const Job& job, VkPipelineStageFlagBits stage) {
    Slab& slab = slabs[current];
    cmdbuf.WriteTimestamp(stage, *pool, current * SLAB_SIZE + static_cast<u32>(slab.jobs.size()));
    slab.jobs.push_back(job);
}

void JobTimer::BeginSubmission(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) {
    Collect();
    if (free_slabs.empty()) {
        current = NUM_SLABS;
        ++untimed;
        return;
    }
    current = free_slabs.back();
    free_slabs.pop_back();
    Write(upload_cmdbuf, Job{.kind = Kind::Begin}, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    Write(cmdbuf, Job{.kind = Kind::Uploads}, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
}

void JobTimer::Mark(vk::CommandBuffer cmdbuf, const Job& job) {
    if (current == NUM_SLABS) {
        return;
    }
    if (slabs[current].jobs.size() >= SLAB_SIZE - 1) {
        ++slabs[current].lost;
        return;
    }
    Write(cmdbuf, job, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
}

void JobTimer::EndSubmission(vk::CommandBuffer cmdbuf) {
    if (current == NUM_SLABS) {
        return;
    }
    Write(cmdbuf, Job{.kind = Kind::Other}, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    slabs[current].submitted = std::chrono::steady_clock::now();
    pending.push_back(current);
    current = NUM_SLABS;
}

void JobTimer::Collect() {
    const auto& logical = device.GetLogical();
    while (!pending.empty()) {
        const u32 index = pending.front();
        Slab& slab = slabs[index];
        const u32 first = index * SLAB_SIZE;
        const u32 count = static_cast<u32>(slab.jobs.size());
        if (logical.GetQueryResults(*pool, first, count, count * sizeof(u64), times.data(),
                                    sizeof(u64), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
            break;
        }
        pending.pop_front();
        // The begin mark may run while the previous submission is still busy.
        u64 previous = (std::max)(times[0], last_end);
        for (u32 i = 1; i < count; ++i) {
            const double ms = times[i] > previous ? (times[i] - previous) * tick_ms : 0.0;
            previous = (std::max)(previous, times[i]);
            const Job& job = slab.jobs[i];
            Total& total = totals[{static_cast<u32>(job.kind), job.vs, job.fs}];
            total.ms += ms;
            ++total.count;
            if (ms >= total.longest) {
                total.longest = ms;
                total.slowest = job;
            }
            if (ms > SLOW_JOB_MS) {
                LOG_INFO(Render_Vulkan, "SLOW GPU JOB {:.0f} ms: {} (job {} of {}, sent {:.0f} ms ago, before it: {})",
                         ms, Describe(job), i, count - 1,
                         std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - slab.submitted).count(),
                         Describe(slab.jobs[i - 1]));
            }
        }
        last_end = previous;
        ++submissions;
        lost += slab.lost;
        logical.ResetQueryPool(*pool, first, count);
        slab.jobs.clear();
        slab.lost = 0;
        free_slabs.push_back(index);
    }
    if (std::chrono::steady_clock::now() - last_report >= std::chrono::seconds(5)) {
        Report();
    }
}

void JobTimer::Report() {
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - last_report).count();
    last_report = now;
    std::vector<const Total*> order;
    double busy = 0.0;
    for (const auto& [key, total] : totals) {
        order.push_back(&total);
        busy += total.ms;
    }
    std::ranges::sort(order, [](const Total* a, const Total* b) { return a->ms > b->ms; });
    std::string text;
    for (size_t i = 0; i < (std::min)(order.size(), size_t{6}); ++i) {
        text += fmt::format("\n    {:.0f} ms in {} (longest {:.1f} ms): {}", order[i]->ms,
                            order[i]->count, order[i]->longest, Describe(order[i]->slowest));
    }
    LOG_INFO(Render_Vulkan, "GPU times in {:.1f} s: busy {:.0f}%, {} submissions, {} untimed, {} jobs lost{}",
             seconds, busy / (seconds * 10.0), submissions, untimed, lost, text);
    totals.clear();
    submissions = untimed = lost = 0;
}

} // namespace Vulkan
