// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__) || defined(__SSE4_1__)
#include <immintrin.h>
#endif

// Non-temporal 32-byte-aligned AVX2 VMOVNTDQA (_mm256_stream_load_si256) burst
// reader for PS5 UMA write-combined (HostVisible | HostCoherent, non-HostCached)
// Vulkan buffers after GPU queue completion and GL2 writeback.
inline void qwen_wc_stream_copy_span(
    std::uint8_t * dst,
    const std::uint8_t * buf_base,
    std::size_t byte_offset,
    std::size_t len,
    std::size_t buf_size) noexcept
{
    if (len == 0 || !dst || !buf_base) return;
    if (byte_offset > buf_size || len > buf_size - byte_offset) return;
#if defined(__AVX2__)
    const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(buf_base);
    if ((base_addr & 31u) != 0u) {
        std::memcpy(dst, buf_base + byte_offset, len);
        return;
    }
    std::size_t cur_off = byte_offset;
    std::size_t rem = len;
    std::uint8_t * out = dst;

    const std::size_t head_mis = cur_off & 31u;
    if (head_mis != 0u) {
        const std::size_t aligned_off = cur_off & ~std::size_t(31u);
        const std::size_t take = std::min(rem, std::size_t(32u) - head_mis);
        if (aligned_off + 32u <= buf_size) {
            alignas(32) std::uint8_t tmp[32];
            const __m256i v = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(buf_base + aligned_off));
            _mm256_store_si256(reinterpret_cast<__m256i *>(tmp), v);
            std::memcpy(out, tmp + head_mis, take);
        } else {
            std::memcpy(out, buf_base + cur_off, take);
        }
        cur_off += take;
        out += take;
        rem -= take;
    }

    while (rem >= 64u) {
        const __m256i v0 = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(buf_base + cur_off));
        const __m256i v1 = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(buf_base + cur_off + 32u));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + 32u), v1);
        cur_off += 64u;
        out += 64u;
        rem -= 64u;
    }

    if (rem >= 32u) {
        const __m256i v0 = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(buf_base + cur_off));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out), v0);
        cur_off += 32u;
        out += 32u;
        rem -= 32u;
    }

    if (rem > 0u) {
        if (cur_off + 32u <= buf_size) {
            alignas(32) std::uint8_t tmp[32];
            const __m256i v = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(buf_base + cur_off));
            _mm256_store_si256(reinterpret_cast<__m256i *>(tmp), v);
            std::memcpy(out, tmp, rem);
        } else if (rem >= 16u) {
            const __m128i v16 = _mm_stream_load_si128(reinterpret_cast<const __m128i *>(buf_base + cur_off));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out), v16);
            if (rem > 16u) {
                std::memcpy(out + 16u, buf_base + cur_off + 16u, rem - 16u);
            }
        } else {
            std::memcpy(out, buf_base + cur_off, rem);
        }
    }
#else
    std::memcpy(dst, buf_base + byte_offset, len);
#endif
}
