// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

struct QwenDirectBundleIoStats {
    std::uint64_t batches = 0;
    std::uint64_t preadv_zero_copy_bundles = 0;
    std::uint64_t worker_parallel_bundles = 0;
    std::uint64_t fallback_bundles = 0;
    std::int32_t first_preadv_errno = 0;
    std::uint32_t captured_fds = 0;
    bool has_shared_window = false;
    bool bank_ptrs_verified = false;
};

extern "C" void qwen_direct_bundle_io_stats(QwenDirectBundleIoStats * out);
