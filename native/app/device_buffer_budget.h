// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>

namespace qwen_app {
#if defined(QWEN4_NATIVE_TITLE)
inline constexpr std::uint64_t model_postload_device_budget = 7516192768ull;
inline constexpr std::uint64_t model_postload_single_buffer = 2147483648ull;
inline constexpr std::uint64_t model_internal_workspace_budget = 256ull << 20;
#else
inline constexpr std::uint64_t model_postload_device_budget = 1792ull << 20;
inline constexpr std::uint64_t model_postload_single_buffer = 512ull << 20;
inline constexpr std::uint64_t model_internal_workspace_budget = 256ull << 20;
#endif
struct DeviceBufferStats { std::uint64_t live = 0, peak = 0, allocations = 0; };
// This tracks GGML device buffers and one fixed internal workspace reservation
// per active backend after resident model loading. It excludes the already
// admitted model and separately reserved transfer staging.
// Round conservatively to 2 MiB, above the selected native BO granularity.
class DeviceBufferBudget {
public:
    void enable() {
        if (enabled_ || failed_) fail("The post-load device budget cannot be enabled twice");
        owner_ = std::this_thread::get_id(); enabled_ = true;
    }
    std::uint64_t reserve(std::uint64_t bytes) {
        healthy();
        if (pending_)
            fail("Post-load device reservation is incomplete: requested="+std::to_string(bytes)+
                " pending="+std::to_string(pending_)+" live="+std::to_string(stats_.live));
        if (!bytes || bytes > model_postload_single_buffer)
            fail("Post-load device buffer size is outside its scope: requested="+std::to_string(bytes)+
                " limit="+std::to_string(model_postload_single_buffer)+" live="+std::to_string(stats_.live));
        const auto rounded = (bytes + (2u << 20) - 1) & ~std::uint64_t((2u << 20) - 1);
        if (rounded > model_postload_device_budget - stats_.live ||
            std::none_of(entries_.begin(), entries_.end(), [](const auto & entry) { return !entry.key; }))
            fail("The aggregate post-load device allocation budget is exhausted");
        pending_ = rounded;
        return rounded;
    }
    void commit(const void * key) {
        healthy();
        if (!key || !pending_ || std::any_of(entries_.begin(), entries_.end(), [&](const auto & entry) { return entry.key == key; }))
            fail("A post-load device allocation has no unique successful reservation");
        auto entry = std::find_if(entries_.begin(), entries_.end(), [](const auto & item) { return !item.key; });
        if (entry == entries_.end()) fail("The post-load device allocation ledger is full");
        *entry = {key, pending_}; stats_.live += pending_; pending_ = 0;
        stats_.peak = std::max(stats_.peak, stats_.live); ++stats_.allocations;
    }
    void released(const void * key) {
        healthy();
        if (pending_) fail("A device allocation was freed during an incomplete reservation");
        const auto entry = std::find_if(entries_.begin(), entries_.end(), [&](const auto & item) { return item.key == key; });
        // Pre-load model buffers were admitted separately and are not charged twice.
        if (entry != entries_.end() && entry->key) { stats_.live -= entry->bytes; *entry = {}; }
    }
    DeviceBufferStats stats() { healthy(); return stats_; }
    void workspace(const void * key, const std::array<std::uint64_t, 4> & capacities) {
        healthy();
        std::uint64_t total = 0;
        for (const auto bytes : capacities) {
            if (bytes > model_internal_workspace_budget) fail("An internal Vulkan workspace buffer exceeds its fixed bound");
            const auto aligned = (std::max<std::uint64_t>(1, bytes) + (2u << 20) - 1) & ~std::uint64_t((2u << 20) - 1);
            if (aligned > model_internal_workspace_budget - total) fail("The four internal Vulkan buffers exceed the workspace budget");
            total += aligned;
        }
        const auto entry = std::find_if(entries_.begin(), entries_.end(), [&](const auto & item) { return item.key == key; });
        if (entry != entries_.end() && entry->key) {
            if (!entry->workspace) fail("The internal workspace aliases another live device allocation");
            return;
        }
        reserve(model_internal_workspace_budget); commit(key);
        auto added = std::find_if(entries_.begin(), entries_.end(), [&](const auto & item) { return item.key == key; });
        added->workspace = true;
    }
    void close_completed() {
        healthy();
        if (pending_ || stats_.live) fail("Post-load device buffers have not all completed their release");
    }
private:
    struct Entry { const void * key = nullptr; std::uint64_t bytes = 0; bool workspace = false; };
    std::array<Entry, 8192> entries_{};
    DeviceBufferStats stats_;
    std::thread::id owner_;
    std::uint64_t pending_ = 0;
    bool enabled_ = false, failed_ = false;
    [[noreturn]] void fail(const std::string & reason) { failed_ = true; throw std::runtime_error(reason); }
    void healthy() {
        if (!enabled_ || failed_ || owner_ != std::this_thread::get_id())
            fail("The post-load device ledger has no healthy admitted producer");
    }
};
DeviceBufferStats native_model_device_stats();
}
