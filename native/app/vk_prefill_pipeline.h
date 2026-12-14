// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace qwen_app {

inline std::atomic<std::uint8_t *> g_vk_serialize_submissions_ptr{nullptr};
inline std::atomic<std::uint64_t> g_vk_prefill_pipelined_batches{0};

// Bind the pinned ggml-vulkan device serialize_submissions flag (6e2d202e79f5e80c-gpu.o,
// llama.cpp 0a1ef309) from a caller-verified Vulkan ggml_backend_t only when all three
// runtime layout canaries match; otherwise remain unbound (fail-safe no-op).
inline void try_bind_vk_serialize_flag(const void * vulkan_backend) noexcept {
    if (!vulkan_backend || g_vk_serialize_submissions_ptr.load(std::memory_order_relaxed) != nullptr) {
        return;
    }
    constexpr std::size_t kVkBackendContextOffset = 0x90;
    constexpr std::size_t kVkContextDevicePtrOffset = 0x18;
    constexpr std::size_t kVkDeviceSuballocBlockOffset = 0x390;
    constexpr std::size_t kVkDeviceMaxNodesOffset = 0x3f4;
    constexpr std::size_t kVkDeviceSerializeOffset = 0x448;
    constexpr std::uint64_t kExpectedSuballocBytes = 2147483648ULL;

    std::uint8_t * ctx = nullptr;
    std::memcpy(&ctx, reinterpret_cast<const std::uint8_t *>(vulkan_backend) + kVkBackendContextOffset, sizeof(ctx));
    if (!ctx || (reinterpret_cast<std::uintptr_t>(ctx) % alignof(void *)) != 0) {
        return;
    }
    std::uint8_t * vk_dev = nullptr;
    std::memcpy(&vk_dev, ctx + kVkContextDevicePtrOffset, sizeof(vk_dev));
    if (!vk_dev || (reinterpret_cast<std::uintptr_t>(vk_dev) % alignof(void *)) != 0) {
        return;
    }
    std::uint64_t suballoc = 0;
    std::uint32_t max_nodes = 0;
    std::uint8_t ser_val = 0;
    std::memcpy(&suballoc, vk_dev + kVkDeviceSuballocBlockOffset, sizeof(suballoc));
    std::memcpy(&max_nodes, vk_dev + kVkDeviceMaxNodesOffset, sizeof(max_nodes));
    std::memcpy(&ser_val, vk_dev + kVkDeviceSerializeOffset, sizeof(ser_val));
    if (suballoc == kExpectedSuballocBytes && max_nodes == 1u && ser_val == 1u) {
        g_vk_serialize_submissions_ptr.store(vk_dev + kVkDeviceSerializeOffset, std::memory_order_release);
    }
}

} // namespace qwen_app
