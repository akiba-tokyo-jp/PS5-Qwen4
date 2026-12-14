// SPDX-License-Identifier: MIT
// Lease-verified SPIR-V replacement provider for PS5 gfx1013 compute shaders
// (32-token sparse MoE prefill matmul_id active-column culling + Wave64 Q8_0/Q4_0/Q2_0/Q2_K/F32 matvecs + TopK/Norm/Sum).
#include "fused_shader_lease.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

extern "C" {
#include "hash/sha256/sha256.h"
const void * __real_qwen_app_prepare_shader_code(const void *, std::size_t, std::size_t *, void **);
void qwen_app_complete_shader_code(void *);
}

#include "ps5_compute_shader_assets.h"

namespace {
std::atomic<std::uint64_t> g_module_preparations[QWEN_PS5_COMPUTE_SHADER_COUNT]{};

bool digest_matches(const void * data, std::size_t size, const unsigned char * expected) {
    sha256_t state;
    unsigned char result[32];
    sha256_init(&state);
    sha256_update(&state, static_cast<const unsigned char *>(data), size);
    sha256_final(&state, result);
    return std::memcmp(result, expected, sizeof(result)) == 0;
}
} // namespace

extern "C" void qwen_ps5_shader_counts(std::uint64_t * counts, std::size_t capacity) noexcept {
    if (!counts) return;
    const std::size_t limit = capacity < QWEN_PS5_COMPUTE_SHADER_COUNT ? capacity : QWEN_PS5_COMPUTE_SHADER_COUNT;
    for (std::size_t i = 0; i < limit; ++i) {
        counts[i] = g_module_preparations[i].load(std::memory_order_relaxed);
    }
}

extern "C" const void * __wrap_qwen_app_prepare_shader_code(
    const void * storage,
    std::size_t bytes,
    std::size_t * decoded,
    void ** lease)
{
    for (std::size_t i = 0; i < QWEN_PS5_COMPUTE_SHADER_COUNT; ++i) {
        const auto & source = qwen_ps5_compute_shader_sources[i];
        if (storage == source.original) {
            if (bytes != source.original_stored) {
                throw std::runtime_error("PS5 compute shader source size differs from linked registry");
            }
            const void * module = qwen_app::prepare_fused_shader(
                source.replacement,
                source.replacement_bytes,
                decoded,
                lease,
                source,
                {__real_qwen_app_prepare_shader_code, qwen_app_complete_shader_code, digest_matches});
            g_module_preparations[i].fetch_add(1, std::memory_order_relaxed);
            return module;
        }
    }
    return __real_qwen_app_prepare_shader_code(storage, bytes, decoded, lease);
}
