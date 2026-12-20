// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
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
    std::uint64_t shadow_prefetch_submitted = 0;
    std::uint64_t shadow_prefetch_hits = 0;
    std::uint64_t prefill_prefetch_submitted = 0;
    std::uint64_t prefill_prefetch_hits = 0;
    bool shadow_ring_flex_backed = false;
};

extern "C" void qwen_direct_bundle_io_stats(QwenDirectBundleIoStats * out);
struct ggml_tensor;
extern "C" void qwen_register_shadow_bundle_fd(unsigned il, int fd) noexcept;
extern "C" std::uint8_t * qwen_resolve_vk_uma_tensor_base(
    struct ggml_tensor * tensor, std::size_t * out_avail_bytes) noexcept;
extern "C" void qwen_shadow_register_layer_router(
    unsigned il, const float * w_gate_uma, const float * cur_uma, unsigned n_rows) noexcept;
extern "C" void qwen_shadow_observe_layer_routes(
    unsigned il, const std::int32_t * cur_ids, unsigned n_ids) noexcept;
extern "C" void qwen_shadow_kick_next_layer(
    unsigned cur_il, unsigned next_il, std::size_t bundle_stride,
    const std::int32_t * next_slot_map, unsigned n_expert, unsigned cur_layer_misses) noexcept;
extern "C" void qwen_shadow_kick_next_layer_cascade(
    unsigned cur_il, unsigned next_il, std::size_t bundle_stride,
    const std::int32_t * next_slot_map, const std::int32_t * next2_slot_map,
    unsigned n_expert, unsigned cur_layer_misses) noexcept;
extern "C" bool qwen_shadow_save_coact(const char * path) noexcept;
extern "C" bool qwen_shadow_load_coact(const char * path) noexcept;
extern "C" void qwen_shadow_kick_prefill_next_layer(
    unsigned next_il, std::size_t bundle_stride,
    const std::int32_t * next_slot_map, unsigned n_expert,
    const std::uint32_t * next_freq_hint) noexcept;
extern "C" bool qwen_shadow_try_consume_prefetched(
    unsigned il, unsigned ex, std::size_t role_bytes,
    std::uint8_t * dst0, std::uint8_t * dst1, std::uint8_t * dst2) noexcept;
extern "C" bool qwen_shadow_pin_prefetched(
    unsigned il, unsigned ex, std::size_t role_bytes,
    const std::uint8_t ** out_src, unsigned * out_ring_slot) noexcept;
extern "C" void qwen_shadow_release_pinned(unsigned ring_slot, bool is_prefill) noexcept;
