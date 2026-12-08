// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#ifdef NIGHTLY_BUILD
#include <boost/algorithm/string/classification.hpp>
#include <boost/algorithm/string/split.hpp>
#endif

#include <charconv>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include "common/net/net.h"
#include "common/scm_rev.h"
#include "update_checker.h"

#include "common/logging.h"

#ifndef NIGHTLY_BUILD
// The numbers of a version or tag: "Construct-1.10" gives {1, 10}.
static std::vector<int> VersionNumbers(std::string_view text) {
    std::vector<int> numbers;
    const char* it = text.data();
    const char* const end = it + text.size();
    while (it != end) {
        int value = 0;
        const auto [next, error] = *it >= '0' && *it <= '9' ? std::from_chars(it, end, value)
                                                            : std::from_chars_result{it + 1, {}};
        if (error != std::errc{})
            return {};
        if (*it >= '0' && *it <= '9')
            numbers.push_back(value);
        it = next;
    }
    while (!numbers.empty() && numbers.back() == 0)
        numbers.pop_back(); // 2.0 is the same version as 2
    return numbers;
}
#endif

std::optional<Common::Net::Release> UpdateChecker::GetUpdate() {
    const auto latest = Common::Net::GetLatestRelease();
    if (!latest) return std::nullopt;

    LOG_INFO(Frontend, "Latest release is {}, this is {}", latest->tag, Common::g_construct_version);

#ifdef NIGHTLY_BUILD
    std::vector<std::string> result;

    boost::split(result, latest->tag, boost::is_any_of("."));
    if (result.size() != 2)
        return std::nullopt;

    const std::string tag = result[1];

    boost::split(result, std::string{Common::g_build_version}, boost::is_any_of("-"));
    if (result.empty())
        return std::nullopt;

    const std::string build = result[0];
    if (tag != build)
        return latest;
#else
    // Only a higher number is an update, so a build newer than the last release stays quiet.
    if (VersionNumbers(latest->tag) > VersionNumbers(Common::g_construct_version))
        return latest;
#endif

    return std::nullopt;
}
