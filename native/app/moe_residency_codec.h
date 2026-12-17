// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace qwen_app {

struct QwenMoeResidencyHeader {
    char magic[8];          // "Q4MOER01"
    std::uint32_t version;  // 1
    std::uint32_t count;    // number of packed entries (1..10240)
    std::uint32_t n_layers; // 40 (Qwen4-35B-A3B)
    std::uint32_t n_expert; // 256 (Qwen4-35B-A3B)
    std::uint64_t checksum; // FNV-1a 64-bit over payload bytes
};

inline constexpr char kQwenMoeResidencyMagic[8] = {'Q', '4', 'M', 'O', 'E', 'R', '0', '1'};
inline constexpr std::uint32_t kMaxMoeResidencyEntries = 10496u;
inline constexpr std::uint32_t kMoeResidencyProtectedBit = 0x40000000u;
inline constexpr std::uint32_t kMoeResidencyKeyMask = 0x3fffffffu;

inline std::uint64_t qwen_fnv1a64(const void * data, std::size_t n,
                                  std::uint64_t seed = 14695981039346656037ULL) noexcept {
    std::uint64_t h = seed;
    const auto * p = static_cast<const std::uint8_t *>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

template <typename OpenFn, typename CloseFn>
inline bool qwen_moe_residency_write_entries_with(
    const char * path,
    const std::int32_t * entries,
    std::size_t count,
    std::uint32_t n_layers,
    std::uint32_t n_expert,
    std::size_t min_entries,
    OpenFn open_fn,
    CloseFn close_fn) noexcept
{
    try {
        if (!path || !*path || !entries || count < min_entries || count > kMaxMoeResidencyEntries) {
            return false;
        }
        QwenMoeResidencyHeader hdr{};
        std::memcpy(hdr.magic, kQwenMoeResidencyMagic, 8);
        hdr.version = 1u;
        hdr.count = static_cast<std::uint32_t>(count);
        hdr.n_layers = n_layers;
        hdr.n_expert = n_expert;
        const std::size_t payload_bytes = count * sizeof(std::int32_t);
        hdr.checksum = qwen_fnv1a64(entries, payload_bytes);

        const std::string tmp_path = std::string(path) + ".tmp";
        (void)std::remove(tmp_path.c_str());
        const int fd = open_fn(tmp_path.c_str(), true);
        if (fd < 0) return false;

        auto write_all = [&](const void * src, std::size_t len) noexcept -> bool {
            const auto * p = static_cast<const std::uint8_t *>(src);
            std::size_t done = 0;
            while (done < len) {
#if defined(_WIN32)
                const int w = ::_write(fd, p + done, static_cast<unsigned>(len - done));
#else
                const ssize_t w = ::write(fd, p + done, len - done);
#endif
                if (w <= 0) return false;
                done += static_cast<std::size_t>(w);
            }
            return true;
        };

        const bool ok = write_all(&hdr, sizeof(hdr)) && write_all(entries, payload_bytes);
        close_fn(fd);
        if (!ok) {
            (void)std::remove(tmp_path.c_str());
            return false;
        }
        if (std::rename(tmp_path.c_str(), path) != 0) {
            (void)std::remove(path);
            if (std::rename(tmp_path.c_str(), path) != 0) {
                (void)std::remove(tmp_path.c_str());
                return false;
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}

template <typename OpenFn, typename CloseFn>
inline bool qwen_moe_residency_read_entries_with(
    const char * path,
    std::uint32_t expected_layers,
    std::uint32_t expected_expert,
    std::vector<std::int32_t> & out_entries,
    OpenFn open_fn,
    CloseFn close_fn) noexcept
{
    try {
        out_entries.clear();
        if (!path || !*path) return false;
        const int fd = open_fn(path, false);
        if (fd < 0) return false;

        auto read_all = [&](void * dst, std::size_t len) noexcept -> bool {
            auto * p = static_cast<std::uint8_t *>(dst);
            std::size_t done = 0;
            while (done < len) {
#if defined(_WIN32)
                const int r = ::_read(fd, p + done, static_cast<unsigned>(len - done));
#else
                const ssize_t r = ::read(fd, p + done, len - done);
#endif
                if (r <= 0) return false;
                done += static_cast<std::size_t>(r);
            }
            return true;
        };

        QwenMoeResidencyHeader hdr{};
        const auto layers_compat = [&](std::uint32_t file_layers) noexcept -> bool {
            if (file_layers == expected_layers) return true;
            if (expected_expert == 256u && (file_layers == 40u || file_layers == 41u) &&
                (expected_layers == 40u || expected_layers == 41u)) {
                return true;
            }
            return false;
        };
        if (!read_all(&hdr, sizeof(hdr)) ||
            std::memcmp(hdr.magic, kQwenMoeResidencyMagic, 8) != 0 ||
            hdr.version != 1u ||
            !layers_compat(hdr.n_layers) ||
            hdr.n_expert != expected_expert ||
            hdr.count == 0u || hdr.count > kMaxMoeResidencyEntries) {
            close_fn(fd);
            return false;
        }
        std::vector<std::int32_t> raw(hdr.count);
        const std::size_t payload_bytes = raw.size() * sizeof(std::int32_t);
        const bool ok = read_all(raw.data(), payload_bytes);
        close_fn(fd);
        if (!ok || qwen_fnv1a64(raw.data(), payload_bytes) != hdr.checksum) {
            return false;
        }
        out_entries = std::move(raw);
        return true;
    } catch (...) {
        out_entries.clear();
        return false;
    }
}

inline int qwen_moe_portable_open(const char * path, bool write_trunc) noexcept {
#if defined(_WIN32)
    return write_trunc
        ? ::_open(path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE)
        : ::_open(path, _O_RDONLY | _O_BINARY);
#else
    return write_trunc
        ? ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644)
        : ::open(path, O_RDONLY, 0);
#endif
}

inline void qwen_moe_portable_close(int fd) noexcept {
#if defined(_WIN32)
    ::_close(fd);
#else
    ::close(fd);
#endif
}

} // namespace qwen_app
