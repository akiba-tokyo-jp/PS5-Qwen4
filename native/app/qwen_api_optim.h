// SPDX-License-Identifier: MIT
#pragma once
#include "direct_gpu_bundle_io.h"
#include "ple_precast_fusion.h"
#include "vk_prefill_pipeline.h"

#include "llama.h"
#include "llama-batch.h"
#include "llama_engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__PROSPERO__) || defined(__ORBIS__) || __has_include(<ps5platform/kernel.h>)
#define QWEN_API_HAS_PS5_DIRECT_MEMORY 1
#include <ps5platform/kernel.h>
#else
#define QWEN_API_HAS_PS5_DIRECT_MEMORY 0
#endif

#if defined(__ELF__)
extern "C" void qwen_load_tail_select(bool) __attribute__((weak));
#endif

namespace qwen_api_opt {

inline std::atomic<bool> in_prefill{false};
inline std::atomic<bool> in_prefill_need_last_logit{true};

inline void enable_single_submit_decode_tail() noexcept {
#if defined(__ELF__)
    if (qwen_load_tail_select) {
        qwen_load_tail_select(true);
    }
#endif
}

struct DecodeAsyncGuard {
    std::uint8_t * ser_ptr_ = nullptr;
    std::uint8_t prev_ = 1u;
    DecodeAsyncGuard() noexcept {
        if (auto * p = qwen_app::g_vk_serialize_submissions_ptr.load(std::memory_order_acquire)) {
            ser_ptr_ = p;
            prev_ = *p;
            *p = 0u;
        }
    }
    ~DecodeAsyncGuard() {
        if (ser_ptr_) {
            *ser_ptr_ = prev_;
        }
    }
    DecodeAsyncGuard(const DecodeAsyncGuard &) = delete;
    DecodeAsyncGuard & operator=(const DecodeAsyncGuard &) = delete;
};

struct PrefillGuard {
    std::uint8_t * ser_ptr_ = nullptr;
    explicit PrefillGuard(std::size_t batch_tokens = 0, bool need_last_logit = true) noexcept {
        in_prefill_need_last_logit.store(need_last_logit, std::memory_order_relaxed);
        in_prefill.store(true, std::memory_order_relaxed);
        if (batch_tokens >= 4) {
            if (auto * p = qwen_app::g_vk_serialize_submissions_ptr.load(std::memory_order_acquire)) {
                if (*p == 1u) {
                    *p = 0u;
                    ser_ptr_ = p;
                    qwen_app::g_vk_prefill_pipelined_batches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }
    ~PrefillGuard() {
        if (ser_ptr_) *ser_ptr_ = 1u;
        in_prefill.store(false, std::memory_order_relaxed);
        in_prefill_need_last_logit.store(true, std::memory_order_relaxed);
    }
    PrefillGuard(const PrefillGuard &) = delete;
    PrefillGuard & operator=(const PrefillGuard &) = delete;
};

inline std::uint64_t query_available_direct_bytes() noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
    const auto pool = sceKernelGetDirectMemorySize();
    std::int64_t start = -1;
    std::size_t avail = 0;
    return (pool > 0 && sceKernelAvailableDirectMemorySize(
        0, pool, PS5_KERNEL_DIRECT_ALIGNMENT, &start, &avail) == 0) ? avail : 0u;
#else
    return 0u;
#endif
}

inline std::uint64_t query_available_flexible_bytes() noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
    std::size_t avail = 0;
    return sceKernelAvailableFlexibleMemorySize(&avail) == 0 ? avail : 0u;
#else
    return 0u;
#endif
}

class DirectBuffer {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
    std::uint8_t * ptr_ = nullptr;
    std::int64_t phys_ = -1;
    std::size_t capacity_ = 0;
#else
    std::vector<std::uint8_t> host_storage_;
#endif
    std::size_t large_floor_ = (168u << 20);
    std::size_t large_gran_ = (16u << 20);
public:
    DirectBuffer() = default;
    ~DirectBuffer() { reset(); }
    DirectBuffer(const DirectBuffer &) = delete;
    DirectBuffer & operator=(const DirectBuffer &) = delete;

    void set_large_sizing(std::size_t floor_bytes, std::size_t gran_bytes = (2u << 20)) noexcept {
        large_floor_ = floor_bytes;
        large_gran_ = gran_bytes;
    }
    std::size_t large_floor() const noexcept { return large_floor_; }

    void reset() noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        if (ptr_ && capacity_) {
            (void)sceKernelMunmap(ptr_, capacity_);
        }
        if (phys_ >= 0 && capacity_) {
            (void)sceKernelReleaseDirectMemory(phys_, capacity_);
        }
        ptr_ = nullptr;
        phys_ = -1;
        capacity_ = 0;
#else
        std::vector<std::uint8_t>().swap(host_storage_);
#endif
    }

    bool ensure(std::size_t needed, std::size_t min_direct_reserve = (1024u << 20)) noexcept {
        if (needed == 0) return false;
        if (needed > (64u << 20) && needed > large_floor_) return false;
        const std::size_t target = (needed > (64u << 20)) ? std::max<std::size_t>(needed, large_floor_) : needed;
        const std::size_t gran = (needed > (64u << 20)) ? large_gran_ : (2u << 20);
        if (target > std::numeric_limits<std::size_t>::max() - gran) return false;
        const std::size_t aligned = ((target + gran - 1) / gran) * gran;
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        if (ptr_) return needed <= capacity_;
        const std::int64_t pool = sceKernelGetDirectMemorySize();
        if (pool <= 0) return false;
        std::int64_t avail_start = -1;
        std::size_t avail = 0;
        if (sceKernelAvailableDirectMemorySize(0, pool, PS5_KERNEL_DIRECT_ALIGNMENT, &avail_start, &avail) < 0) {
            return false;
        }
        if (avail + capacity_ < aligned + min_direct_reserve) return false;
        reset();
        std::int64_t phys = -1;
        if (sceKernelAllocateDirectMemory(0, pool, aligned, PS5_KERNEL_DIRECT_ALIGNMENT,
                                          PS5_KERNEL_DIRECT_TYPE_CPU, &phys) != 0 || phys < 0) {
            return false;
        }
        void * addr = nullptr;
        if (sceKernelMapDirectMemory(&addr, aligned,
                                     PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                     0, phys, PS5_KERNEL_DIRECT_ALIGNMENT) != 0 || !addr) {
            (void)sceKernelReleaseDirectMemory(phys, aligned);
            return false;
        }
        ptr_ = static_cast<std::uint8_t *>(addr);
        phys_ = phys;
        capacity_ = aligned;
        return true;
#else
        (void)min_direct_reserve;
        if (needed <= host_storage_.size()) return true;
        try {
            host_storage_.resize(aligned);
            return true;
        } catch (...) {
            reset();
            return false;
        }
#endif
    }

    std::uint8_t * data() noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        return ptr_;
#else
        return host_storage_.empty() ? nullptr : host_storage_.data();
#endif
    }

    const std::uint8_t * data() const noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        return ptr_;
#else
        return host_storage_.empty() ? nullptr : host_storage_.data();
#endif
    }

    std::size_t capacity() const noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        return capacity_;
#else
        return host_storage_.size();
#endif
    }
};

struct PrefixSlot {
    bool valid = false;
    bool has_logits = false;
    bool canonical_32 = false;
    bool ssd_persisted = false;
    std::uint8_t kind = 0; // 1=shared_prefix, 2=full_prompt, 3=turn_end
    std::uint64_t last_used = 0;
    std::vector<llama_token> tokens;
    DirectBuffer state_buf;
    std::size_t state_size = 0;
    DirectBuffer logits_buf;
    std::size_t logits_offset = 0;
    std::size_t logits_count = 0;

    bool has_inline_logits() const noexcept {
        return has_logits && logits_count > 0 && state_size > 0 && logits_offset >= state_size &&
               state_buf.data() != nullptr &&
               (logits_offset + logits_count * sizeof(float) <= state_buf.capacity());
    }
    std::uint8_t * logits_data() noexcept {
        return has_inline_logits() ? (state_buf.data() + logits_offset) : logits_buf.data();
    }
    const std::uint8_t * logits_data() const noexcept {
        return has_inline_logits() ? (state_buf.data() + logits_offset) : logits_buf.data();
    }
    std::size_t total_used_bytes() const noexcept {
        if (!valid || state_size == 0) return 0u;
        return has_inline_logits() ? (logits_offset + logits_count * sizeof(float)) : state_size;
    }
    llama_pos min_pos = -1;
    llama_pos max_pos = -1;

    void invalidate() noexcept {
        valid = false;
        has_logits = false;
        canonical_32 = false;
        ssd_persisted = false;
        kind = 0;
        last_used = 0;
        tokens.clear();
        state_size = 0;
        logits_offset = 0;
        logits_count = 0;
        min_pos = -1;
        max_pos = -1;
    }

    void clear_all() noexcept {
        invalidate();
        state_buf.reset();
        logits_buf.reset();
    }
};

struct PrefixCacheStats {
    std::uint64_t exact_hits = 0;
    std::uint64_t partial_hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t captures = 0;
    std::uint64_t turn_end_captures = 0;
    std::uint64_t turn_end_hits = 0;
    std::uint64_t total_reused_tokens = 0;
    std::uint32_t last_reused_tokens = 0;
    std::uint32_t last_hit_kind = 0; // 0=miss, 1=shared_prefix, 2=exact, 3=turn_end
    double last_restore_ms = 0.0;
    double last_capture_ms = 0.0;
    std::uint64_t ssd_hits = 0;
    std::uint64_t ssd_saves = 0;
    std::uint64_t ssd_indexed_entries = 0;
    double last_ssd_load_ms = 0.0;
    double last_ssd_save_ms = 0.0;
};

} // namespace qwen_api_opt

#ifndef QWEN_API_OPTIM_NO_WRAP
extern "C" int32_t __real_llama_process(llama_context *, llama_process_type, llama_batch_ext *);

extern "C" int32_t __wrap_llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    const bool need_last = qwen_api_opt::in_prefill_need_last_logit.load(std::memory_order_relaxed);
    if (type != LLAMA_PROCESS_TYPE_DECODE || !qwen_api_opt::in_prefill.load(std::memory_order_relaxed) ||
        !batch || batch->tokens.empty() || (batch->tokens.size() == 1 && need_last)) {
        return __real_llama_process(ctx, type, batch);
    }
    const std::size_t count = batch->tokens.size();
    for (std::size_t i = 0; i < count; ++i) {
        if (!llama_batch_ext_set_output_logits(batch, int32_t(i), need_last && (i + 1 == count))) {
            throw std::runtime_error("Prefill output selection failed");
        }
    }
    const auto restore = [&]() {
        for (std::size_t i = 0; i < count; ++i) {
            (void)llama_batch_ext_set_output_logits(batch, int32_t(i), true);
        }
    };
    int32_t rc = 0;
    try {
        rc = __real_llama_process(ctx, type, batch);
    } catch (...) {
        restore();
        throw;
    }
    restore();
    return rc;
}
#endif

namespace qwen_app {

struct PrefixCacheHelper {
    static constexpr std::size_t kMaxSlots = 4;
    static constexpr std::size_t kMinDirectReserveBytes = (1024u << 20);
    static constexpr std::size_t kMinSnapPrefixTokens = 32;
    static constexpr std::size_t kMinSnapAdvanceTokens = 16;
    static constexpr std::size_t kKpoolCompressRatio = 4;

    static constexpr bool is_kpool_aligned(std::size_t pos_len) noexcept {
        return pos_len > 0 && (pos_len % kKpoolCompressRatio) == 0;
    }

    struct ScopedGpuBoundary {
        void (*complete_)();
        void (*retain_)();
        bool completed_ = false;
        ScopedGpuBoundary(void (*b)(), void (*c)(), void (*r)()) : complete_(c), retain_(r) {
            if (b) b();
        }
        void complete() {
            if (complete_) complete_();
            completed_ = true;
        }
        ~ScopedGpuBoundary() {
            if (!completed_ && retain_) retain_();
        }
    };

    std::array<qwen_api_opt::PrefixSlot, kMaxSlots> slots_{};
    PrefixCacheHelper() noexcept {
        // Re-tiered for Qwen4-35B-A3B (-44.4% GDN state: 62.9 MiB base + ~21.25 KiB/tok across 10 QSA layers):
        // 152 MiB covers full 4,096-token context + inline FP32 logits; total 436 MiB saves 126 MiB Direct-RAM.
        slots_[0].state_buf.set_large_sizing(152u << 20, 2u << 20);
        slots_[1].state_buf.set_large_sizing(112u << 20, 2u << 20);
        slots_[2].state_buf.set_large_sizing(92u << 20, 2u << 20);
        slots_[3].state_buf.set_large_sizing(80u << 20, 2u << 20);
    }
    static bool relocate_slot_contents(qwen_api_opt::PrefixSlot & src, qwen_api_opt::PrefixSlot & dst) noexcept {
        if (!src.valid || src.state_size == 0 || !src.state_buf.data()) return false;
        const std::size_t bytes = src.total_used_bytes();
        if (bytes == 0 || (bytes > (64u << 20) && bytes > dst.state_buf.large_floor())) return false;
        if (!dst.state_buf.ensure(bytes, kMinDirectReserveBytes)) return false;
        try {
            dst.tokens = src.tokens;
        } catch (...) {
            return false;
        }
        std::memcpy(dst.state_buf.data(), src.state_buf.data(), bytes);
        dst.state_size = src.state_size;
        dst.logits_offset = src.logits_offset;
        dst.logits_count = src.logits_count;
        dst.has_logits = src.has_logits;
        dst.canonical_32 = src.canonical_32;
        dst.ssd_persisted = src.ssd_persisted;
        dst.kind = src.kind;
        dst.min_pos = src.min_pos;
        dst.max_pos = src.max_pos;
        dst.last_used = src.last_used;
        dst.valid = true;
        src.invalidate();
        return true;
    }
    std::uint64_t lru_tick_ = 0;
    qwen_api_opt::PrefixCacheStats stats{};
    std::vector<llama_token> tmp_prefix_tokens;
    std::vector<llama_token> tmp_turn_tokens;
    int active_full_idx_ = -1;
    int active_turn_idx_ = -1;

    static constexpr std::size_t kMaxSsdSlots = 12;
    static constexpr char kSsdPrefixMagic[8] = {'Q', '4', 'P', 'X', 'S', 'S', 'D', '1'};

    struct SsdPrefixFileHeader {
        char magic[8];
        std::uint32_t version;
        std::uint8_t kind;
        std::uint8_t has_logits;
        std::uint8_t canonical_32;
        std::uint8_t reserved0;
        std::uint32_t n_ctx;
        std::uint32_t canon_chunk;
        std::int32_t min_pos;
        std::int32_t max_pos;
        std::uint32_t token_count;
        std::uint32_t logits_count;
        std::uint64_t state_size;
        std::uint64_t last_used;
        std::uint64_t meta_checksum;
        std::uint64_t state_checksum;
    };

    struct SsdIndexEntry {
        bool valid = false;
        bool has_logits = false;
        bool canonical_32 = false;
        std::uint8_t kind = 0;
        std::uint64_t last_used = 0;
        llama_pos min_pos = -1;
        llama_pos max_pos = -1;
        std::size_t state_size = 0;
        std::size_t logits_count = 0;
        std::uint64_t state_checksum = 0;
        std::vector<llama_token> tokens;
    };

    bool ssd_enabled_ = false;
    bool ssd_spill_on_evict_ = false;
    std::string ssd_dir_;
    std::uint32_t ssd_n_ctx_ = 0;
    std::uint32_t ssd_canon_chunk_ = 128;
    std::array<SsdIndexEntry, kMaxSsdSlots> ssd_index_{};

    static void set_engine_prefill_tokens(LlamaEngine & engine, std::uint32_t width) noexcept {
        if (width >= 1) engine.prefill_tokens_ = width;
    }

    static std::uint64_t fnv1a64_bytes(const void * data, std::size_t len,
                                       std::uint64_t seed = 14695981039346656037ULL) noexcept {
        std::uint64_t h = seed;
        const auto * p = static_cast<const std::uint8_t *>(data);
        for (std::size_t i = 0; i < len; ++i) {
            h ^= static_cast<std::uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    static std::uint64_t sample_state_checksum(const std::uint8_t * state_ptr, std::size_t state_sz,
                                               const std::uint8_t * lg_ptr, std::size_t lg_bytes) noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        if (state_ptr && state_sz > 0) {
            const std::size_t head_n = std::min<std::size_t>(4096u, state_sz);
            h = fnv1a64_bytes(state_ptr, head_n, h);
            if (state_sz > 4096u) {
                h = fnv1a64_bytes(state_ptr + state_sz - head_n, head_n, h);
            }
            for (std::size_t off = 262144u; off + 64u <= state_sz; off += 262144u) {
                h = fnv1a64_bytes(state_ptr + off, 64u, h);
            }
        }
        if (lg_ptr && lg_bytes > 0) {
            const std::size_t lhead = std::min<std::size_t>(4096u, lg_bytes);
            h = fnv1a64_bytes(lg_ptr, lhead, h);
            if (lg_bytes > 4096u) {
                h = fnv1a64_bytes(lg_ptr + lg_bytes - lhead, lhead, h);
            }
        }
        return h;
    }

    std::string ssd_slot_path(std::size_t idx) const {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "/px-%02u.bin", static_cast<unsigned>(idx));
        return ssd_dir_ + buf;
    }

    static bool write_all_fd(int fd, const void * src, std::size_t total) noexcept {
        const auto * p = static_cast<const std::uint8_t *>(src);
        std::size_t done = 0;
        while (done < total) {
            const std::size_t chunk = std::min<std::size_t>(total - done, 16u << 20);
#if defined(_WIN32)
            const int w = ::_write(fd, p + done, static_cast<unsigned>(chunk));
#else
            const ssize_t w = ::write(fd, p + done, chunk);
#endif
            if (w <= 0) return false;
            done += static_cast<std::size_t>(w);
        }
        return true;
    }

    static bool read_all_fd(int fd, void * dst, std::size_t total) noexcept {
        auto * p = static_cast<std::uint8_t *>(dst);
        std::size_t done = 0;
        while (done < total) {
            const std::size_t chunk = std::min<std::size_t>(total - done, 16u << 20);
#if defined(_WIN32)
            const int r = ::_read(fd, p + done, static_cast<unsigned>(chunk));
#else
            const ssize_t r = ::read(fd, p + done, chunk);
#endif
            if (r <= 0) return false;
            done += static_cast<std::size_t>(r);
        }
        return true;
    }

    static int open_ro_portable(const char * path) noexcept {
#if defined(_WIN32)
        return ::_open(path, _O_RDONLY | _O_BINARY);
#else
        return ::open(path, O_RDONLY, 0);
#endif
    }

    static int open_wo_trunc_portable(const char * path) noexcept {
#if defined(_WIN32)
        return ::_open(path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
        return ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
#endif
    }

    static void close_portable(int fd) noexcept {
#if defined(_WIN32)
        ::_close(fd);
#else
        ::close(fd);
#endif
    }

    void update_ssd_indexed_count() noexcept {
        std::uint64_t n = 0;
        for (const auto & e : ssd_index_) if (e.valid) ++n;
        stats.ssd_indexed_entries = n;
    }

    void configure_ssd_store(const std::string & dir, bool enabled, std::uint32_t n_ctx,
                             std::uint32_t canon_chunk = 128u, bool spill_on_evict = false) noexcept {
        ssd_enabled_ = enabled && !dir.empty();
        ssd_spill_on_evict_ = spill_on_evict;
        ssd_dir_ = dir;
        ssd_n_ctx_ = n_ctx;
        ssd_canon_chunk_ = canon_chunk;
        for (auto & e : ssd_index_) e = {};
        if (!ssd_enabled_) {
            update_ssd_indexed_count();
            return;
        }
#if defined(_WIN32)
        (void)::_mkdir(ssd_dir_.c_str());
#else
        (void)::mkdir(ssd_dir_.c_str(), 0755);
#endif
        for (std::size_t i = 0; i < kMaxSsdSlots; ++i) {
            const std::string p = ssd_slot_path(i);
            const int fd = open_ro_portable(p.c_str());
            if (fd < 0) continue;
            SsdPrefixFileHeader hdr{};
            if (!read_all_fd(fd, &hdr, sizeof(hdr)) ||
                std::memcmp(hdr.magic, kSsdPrefixMagic, 8) != 0 ||
                hdr.version != 1u ||
                hdr.n_ctx != ssd_n_ctx_ ||
                hdr.canon_chunk != ssd_canon_chunk_ ||
                hdr.token_count == 0u || hdr.token_count > ssd_n_ctx_ ||
                hdr.state_size == 0u || hdr.state_size > (512ull << 20)) {
                close_portable(fd);
                continue;
            }
            std::vector<llama_token> toks(hdr.token_count);
            if (!read_all_fd(fd, toks.data(), toks.size() * sizeof(llama_token))) {
                close_portable(fd);
                continue;
            }
            close_portable(fd);
            std::uint64_t mh = fnv1a64_bytes(&hdr, offsetof(SsdPrefixFileHeader, meta_checksum));
            mh = fnv1a64_bytes(toks.data(), toks.size() * sizeof(llama_token), mh);
            if (mh != hdr.meta_checksum) continue;

            SsdIndexEntry & e = ssd_index_[i];
            e.valid = true;
            e.kind = hdr.kind;
            e.has_logits = (hdr.has_logits != 0);
            e.canonical_32 = (hdr.canonical_32 != 0);
            e.last_used = hdr.last_used;
            e.min_pos = hdr.min_pos;
            e.max_pos = hdr.max_pos;
            e.state_size = static_cast<std::size_t>(hdr.state_size);
            e.logits_count = hdr.logits_count;
            e.state_checksum = hdr.state_checksum;
            e.tokens = std::move(toks);
            if (e.last_used > lru_tick_) lru_tick_ = e.last_used;
        }
        update_ssd_indexed_count();
    }

    bool save_slot_to_ssd(qwen_api_opt::PrefixSlot & slot) noexcept {
        if (!ssd_enabled_ || !slot.valid || slot.ssd_persisted || slot.tokens.empty() ||
            slot.state_size == 0 || !slot.state_buf.data()) {
            return false;
        }
        if (!slot.canonical_32 && !slot.has_logits && slot.kind != 3) {
            return false;
        }
        const auto t0 = ProfileClock::now();
        std::size_t target_idx = kMaxSsdSlots;
        for (std::size_t i = 0; i < kMaxSsdSlots; ++i) {
            if (ssd_index_[i].valid && ssd_index_[i].tokens == slot.tokens) {
                if ((ssd_index_[i].has_logits || !slot.has_logits) &&
                    (ssd_index_[i].canonical_32 || !slot.canonical_32)) {
                    ssd_index_[i].last_used = slot.last_used;
                    slot.ssd_persisted = true;
                    return true;
                }
                target_idx = i;
                break;
            }
        }
        if (target_idx >= kMaxSsdSlots) {
            for (std::size_t i = 0; i < kMaxSsdSlots; ++i) {
                if (!ssd_index_[i].valid) {
                    target_idx = i;
                    break;
                }
            }
        }
        if (target_idx >= kMaxSsdSlots) {
            std::size_t lru_i = 0;
            for (std::size_t i = 1; i < kMaxSsdSlots; ++i) {
                if (ssd_index_[i].last_used < ssd_index_[lru_i].last_used) lru_i = i;
            }
            target_idx = lru_i;
        }

        const std::size_t lg_bytes = slot.has_logits ? (slot.logits_count * sizeof(float)) : 0u;
        const std::uint8_t * lg_ptr = (lg_bytes > 0 && slot.logits_data()) ? slot.logits_data() : nullptr;

        SsdPrefixFileHeader hdr{};
        std::memcpy(hdr.magic, kSsdPrefixMagic, 8);
        hdr.version = 1u;
        hdr.kind = slot.kind;
        hdr.has_logits = (lg_ptr != nullptr) ? 1u : 0u;
        hdr.canonical_32 = slot.canonical_32 ? 1u : 0u;
        hdr.n_ctx = ssd_n_ctx_;
        hdr.canon_chunk = ssd_canon_chunk_;
        hdr.min_pos = slot.min_pos;
        hdr.max_pos = slot.max_pos;
        hdr.token_count = static_cast<std::uint32_t>(slot.tokens.size());
        hdr.logits_count = (lg_ptr != nullptr) ? static_cast<std::uint32_t>(slot.logits_count) : 0u;
        hdr.state_size = slot.state_size;
        hdr.last_used = slot.last_used;
        std::uint64_t mh = fnv1a64_bytes(&hdr, offsetof(SsdPrefixFileHeader, meta_checksum));
        mh = fnv1a64_bytes(slot.tokens.data(), slot.tokens.size() * sizeof(llama_token), mh);
        hdr.meta_checksum = mh;
        hdr.state_checksum = sample_state_checksum(slot.state_buf.data(), slot.state_size, lg_ptr, lg_bytes);

        const std::string final_path = ssd_slot_path(target_idx);
        const std::string tmp_path = final_path + ".tmp";
        (void)std::remove(tmp_path.c_str());
        const int fd = open_wo_trunc_portable(tmp_path.c_str());
        if (fd < 0) return false;
        const bool ok =
            write_all_fd(fd, &hdr, sizeof(hdr)) &&
            write_all_fd(fd, slot.tokens.data(), slot.tokens.size() * sizeof(llama_token)) &&
            write_all_fd(fd, slot.state_buf.data(), slot.state_size) &&
            (lg_ptr == nullptr || write_all_fd(fd, lg_ptr, lg_bytes));
        close_portable(fd);
        if (!ok) {
            (void)std::remove(tmp_path.c_str());
            return false;
        }
        if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            (void)std::remove(final_path.c_str());
            if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
                (void)std::remove(tmp_path.c_str());
                return false;
            }
        }

        SsdIndexEntry & e = ssd_index_[target_idx];
        e.valid = true;
        e.kind = hdr.kind;
        e.has_logits = (hdr.has_logits != 0);
        e.canonical_32 = (hdr.canonical_32 != 0);
        e.last_used = hdr.last_used;
        e.min_pos = hdr.min_pos;
        e.max_pos = hdr.max_pos;
        e.state_size = slot.state_size;
        e.logits_count = hdr.logits_count;
        e.state_checksum = hdr.state_checksum;
        e.tokens = slot.tokens;
        slot.ssd_persisted = true;
        ++stats.ssd_saves;
        stats.last_ssd_save_ms = double(profile_elapsed_ns(t0)) / 1e6;
        update_ssd_indexed_count();
        return true;
    }

    qwen_api_opt::PrefixSlot * promote_ssd_slot_to_ram(std::size_t ssd_idx) noexcept {
        if (!ssd_enabled_ || ssd_idx >= kMaxSsdSlots || !ssd_index_[ssd_idx].valid) return nullptr;
        SsdIndexEntry & e = ssd_index_[ssd_idx];
        const auto t0 = ProfileClock::now();

        const std::size_t lg_bytes = e.has_logits ? (e.logits_count * sizeof(float)) : 0u;
        const std::size_t lg_off = (e.state_size + 63u) & ~std::size_t(63u);
        const std::size_t total_need = (lg_bytes > 0) ? (lg_off + lg_bytes) : e.state_size;
        int dst_idx = -1;
        for (std::size_t i = 0; i < kMaxSlots; ++i) {
            if (!slots_[i].valid && slots_[i].state_buf.capacity() >= total_need) {
                if (dst_idx < 0 || slots_[i].state_buf.capacity() < slots_[std::size_t(dst_idx)].state_buf.capacity()) {
                    dst_idx = static_cast<int>(i);
                }
            }
        }
        if (dst_idx < 0) {
            int best_unalloc = -1;
            for (std::size_t i = 0; i < kMaxSlots; ++i) {
                if (!slots_[i].valid && slots_[i].state_buf.capacity() == 0 &&
                    (total_need <= (64u << 20) || slots_[i].state_buf.large_floor() >= total_need)) {
                    if (best_unalloc < 0 ||
                        slots_[i].state_buf.large_floor() < slots_[std::size_t(best_unalloc)].state_buf.large_floor()) {
                        best_unalloc = static_cast<int>(i);
                    }
                }
            }
            if (best_unalloc >= 0 && slots_[std::size_t(best_unalloc)].state_buf.ensure(total_need, kMinDirectReserveBytes)) {
                dst_idx = best_unalloc;
            }
        }
        if (dst_idx < 0) {
            for (std::size_t i = 0; i < kMaxSlots; ++i) {
                if (slots_[i].state_buf.capacity() < total_need) continue;
                if (dst_idx < 0 || slots_[i].last_used < slots_[std::size_t(dst_idx)].last_used) {
                    dst_idx = static_cast<int>(i);
                }
            }
        }
        if (dst_idx < 0) return nullptr;

        auto & slot = slots_[std::size_t(dst_idx)];
        if (ssd_spill_on_evict_ && slot.valid && !slot.ssd_persisted) {
            (void)save_slot_to_ssd(slot);
        }
        if (dst_idx == active_full_idx_) active_full_idx_ = -1;
        if (dst_idx == active_turn_idx_) active_turn_idx_ = -1;

        slot.invalidate();
        if (!slot.state_buf.ensure(total_need, kMinDirectReserveBytes)) return nullptr;

        const std::string p = ssd_slot_path(ssd_idx);
        const int fd = open_ro_portable(p.c_str());
        if (fd < 0) {
            e = {};
            update_ssd_indexed_count();
            return nullptr;
        }
        SsdPrefixFileHeader hdr{};
        std::vector<llama_token> file_toks(e.tokens.size());
        const bool ok =
            read_all_fd(fd, &hdr, sizeof(hdr)) &&
            hdr.state_size == e.state_size &&
            hdr.token_count == e.tokens.size() &&
            read_all_fd(fd, file_toks.data(), file_toks.size() * sizeof(llama_token)) &&
            read_all_fd(fd, slot.state_buf.data(), e.state_size) &&
            (lg_bytes == 0 || read_all_fd(fd, slot.state_buf.data() + lg_off, lg_bytes));
        close_portable(fd);
        if (!ok || file_toks != e.tokens) {
            slot.invalidate();
            e = {};
            update_ssd_indexed_count();
            return nullptr;
        }
        const std::uint8_t * lg_ptr = (lg_bytes > 0) ? (slot.state_buf.data() + lg_off) : nullptr;
        if (sample_state_checksum(slot.state_buf.data(), e.state_size, lg_ptr, lg_bytes) != e.state_checksum) {
            slot.invalidate();
            e = {};
            update_ssd_indexed_count();
            return nullptr;
        }

        slot.tokens = e.tokens;
        slot.state_size = e.state_size;
        slot.logits_offset = e.has_logits ? lg_off : 0u;
        slot.logits_count = e.has_logits ? e.logits_count : 0u;
        slot.has_logits = e.has_logits;
        slot.canonical_32 = e.canonical_32;
        slot.ssd_persisted = true;
        slot.kind = e.kind;
        slot.min_pos = e.min_pos;
        slot.max_pos = e.max_pos;
        slot.last_used = ++lru_tick_;
        slot.valid = true;
        e.last_used = slot.last_used;
        ++stats.ssd_hits;
        stats.last_ssd_load_ms = double(profile_elapsed_ns(t0)) / 1e6;
        return &slot;
    }

    bool persist_one_dirty_slot_if_any() noexcept {
        if (!ssd_enabled_) return false;
        int best = -1;
        for (std::size_t i = 0; i < kMaxSlots; ++i) {
            const auto & s = slots_[i];
            if (!s.valid || s.ssd_persisted) continue;
            const bool high_value = (s.kind == 1 && s.canonical_32) ||
                                    ((s.kind == 2 && s.has_logits) && s.tokens.size() >= 96u) ||
                                    (s.kind == 3 && s.tokens.size() >= 96u);
            if (!high_value) continue;
            if (best < 0 || s.tokens.size() > slots_[std::size_t(best)].tokens.size()) {
                best = static_cast<int>(i);
            }
        }
        return (best >= 0) ? save_slot_to_ssd(slots_[std::size_t(best)]) : false;
    }

    void clear() noexcept {
        for (auto & s : slots_) s.clear_all();
        lru_tick_ = 0;
        stats = {};
        active_full_idx_ = -1;
        active_turn_idx_ = -1;
    }

    std::uint64_t direct_mapped_bytes() const noexcept {
        std::uint64_t total = 0;
        for (const auto & s : slots_) {
            total += s.state_buf.capacity() + s.logits_buf.capacity();
        }
        return total;
    }

    std::size_t valid_slot_count() const noexcept {
        std::size_t n = 0;
        for (const auto & s : slots_) {
            if (s.valid) ++n;
        }
        return n;
    }

    std::size_t latest_slot_tokens_of_kind(std::uint8_t kind) const noexcept {
        const qwen_api_opt::PrefixSlot * best = nullptr;
        for (const auto & s : slots_) {
            if (s.valid && s.kind == kind) {
                if (!best || s.last_used > best->last_used) best = &s;
            }
        }
        return best ? best->tokens.size() : 0u;
    }

    std::size_t compute_snap_pos(const LlamaEngine & engine, const std::string & rendered_prefix) {
        if (rendered_prefix.empty() || rendered_prefix.size() > std::size_t(std::numeric_limits<int>::max())) {
            return 0;
        }
        const int len = static_cast<int>(rendered_prefix.size());
        const int rc = llama_tokenize(engine.vocabulary_, rendered_prefix.data(), len, nullptr, 0, true, true);
        if (rc >= 0 || rc == std::numeric_limits<int>::min()) return 0;
        const std::size_t need = std::size_t(-rc);
        if (need == 0) return 0;
        tmp_prefix_tokens.resize(need);
        const int n = llama_tokenize(engine.vocabulary_, rendered_prefix.data(), len,
                                     tmp_prefix_tokens.data(), int(tmp_prefix_tokens.size()), true, true);
        if (n <= 0) return 0;
        tmp_prefix_tokens.resize(std::size_t(n));
        const std::size_t lim = std::min(tmp_prefix_tokens.size(), engine.prompt_.size());
        std::size_t common = 0;
        while (common < lim && tmp_prefix_tokens[common] == engine.prompt_[common]) ++common;
        if (common >= engine.prompt_.size()) {
            common = engine.prompt_.size() > 1 ? engine.prompt_.size() - 1 : 0;
        }
        return (common >= kMinSnapPrefixTokens && common < engine.prompt_.size()) ? common : 0;
    }

    bool capture_into_slot(LlamaEngine & engine, qwen_api_opt::PrefixSlot & slot,
                           const llama_token * tok_ptr, std::size_t pos_len,
                           bool save_logits, std::uint8_t kind, bool canonical_32 = false) {
        const auto t0 = ProfileClock::now();
        if (!tok_ptr || pos_len == 0) {
            return false;
        }
        const std::size_t sz = llama_state_seq_get_size_ext(engine.context_, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (sz == 0) {
            return false;
        }
        slot.valid = false;
        slot.has_logits = false;
        slot.canonical_32 = false;
        slot.ssd_persisted = false;
        slot.logits_offset = 0;
        slot.logits_count = 0;
        int vocab_i = 0;
        std::size_t lg_bytes = 0;
        const std::size_t lg_off = (sz + 63u) & ~std::size_t(63u);
        if (save_logits) {
            vocab_i = llama_vocab_n_tokens(engine.vocabulary_);
            if (vocab_i <= 0) {
                slot.invalidate();
                return false;
            }
            lg_bytes = std::size_t(vocab_i) * sizeof(float);
        }
        const std::size_t total_need = save_logits ? (lg_off + lg_bytes) : sz;
        if ((total_need > (64u << 20) && total_need > slot.state_buf.large_floor()) ||
            !slot.state_buf.ensure(total_need, kMinDirectReserveBytes)) {
            slot.invalidate();
            return false;
        }
        if (save_logits) {
            const float * lg = engine.effective_logits();
            if (!lg) {
                slot.invalidate();
                return false;
            }
            for (int i = 0; i < vocab_i; ++i) {
                if (!std::isfinite(lg[i])) {
                    slot.invalidate();
                    return false;
                }
            }
            std::memcpy(slot.state_buf.data() + lg_off, lg, lg_bytes);
            slot.logits_offset = lg_off;
            slot.logits_count = std::size_t(vocab_i);
            slot.has_logits = true;
        }
        const auto mem = llama_get_memory(engine.context_);
        const llama_pos pmin = llama_memory_seq_pos_min(mem, 0);
        const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
        if (pmin < 0 || pmax < pmin || pmax != llama_pos(pos_len - 1)) {
            slot.invalidate();
            return false;
        }
        const std::size_t got = llama_state_seq_get_data_ext(
            engine.context_, slot.state_buf.data(), sz, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        llama_synchronize(engine.context_);
        if (engine.gpu_checkpoint_) engine.gpu_checkpoint_();
        engine.guard();
        if (got != sz) {
            slot.invalidate();
            return false;
        }
        slot.state_size = sz;
        slot.min_pos = pmin;
        slot.max_pos = pmax;
        slot.tokens.assign(tok_ptr, tok_ptr + pos_len);
        slot.canonical_32 = canonical_32;
        slot.kind = kind;
        slot.last_used = ++lru_tick_;
        slot.valid = true;
        ++stats.captures;
        if (kind == 3) ++stats.turn_end_captures;
        stats.last_capture_ms += double(profile_elapsed_ns(t0)) / 1e6;
        return true;
    }

    int upsert_slot(LlamaEngine & engine, const llama_token * tok_ptr, std::size_t pos_len,
                    bool save_logits, std::uint8_t kind, bool canonical_32 = false,
                    int avoid_idx = -1, int avoid_idx2 = -1, bool allow_evict_canonical = true) {
        if (!tok_ptr || pos_len == 0) return -1;

        const std::size_t raw_sz = llama_state_seq_get_size_ext(engine.context_, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        const std::size_t est_lg = save_logits ? (std::size_t(std::max(0, llama_vocab_n_tokens(engine.vocabulary_))) * sizeof(float)) : 0u;
        const std::size_t need_cap = save_logits ? (((raw_sz + 63u) & ~std::size_t(63u)) + est_lg) : raw_sz;

        for (std::size_t i = 0; i < kMaxSlots; ++i) {
            auto & s = slots_[i];
            if (s.valid && s.tokens.size() == pos_len &&
                std::equal(s.tokens.begin(), s.tokens.end(), tok_ptr)) {
                if ((!save_logits || s.has_logits) && (!canonical_32 || s.canonical_32)) {
                    s.last_used = ++lru_tick_;
                    if (kind == 3) s.kind = 3;
                    return static_cast<int>(i);
                }
                if (need_cap <= (64u << 20) || need_cap <= s.state_buf.large_floor()) {
                    return capture_into_slot(engine, s, tok_ptr, pos_len, save_logits, kind, canonical_32)
                        ? static_cast<int>(i) : -1;
                }
            }
        }

        // 1. Smallest fitting pre-allocated free slot
        int best_free = -1;
        for (std::size_t i = 0; i < kMaxSlots; ++i) {
            if (!slots_[i].valid && slots_[i].state_buf.capacity() >= need_cap && need_cap > 0) {
                if (best_free < 0 || slots_[i].state_buf.capacity() < slots_[std::size_t(best_free)].state_buf.capacity()) {
                    best_free = static_cast<int>(i);
                }
            }
        }
        if (best_free >= 0) {
            if (capture_into_slot(engine, slots_[std::size_t(best_free)], tok_ptr, pos_len, save_logits, kind, canonical_32)) {
                return best_free;
            }
        }

        // 2. Smallest fitting unallocated slot
        int best_unalloc = -1;
        for (std::size_t i = 0; i < kMaxSlots; ++i) {
            if (!slots_[i].valid && slots_[i].state_buf.capacity() == 0 &&
                (need_cap <= (64u << 20) || slots_[i].state_buf.large_floor() >= need_cap)) {
                if (best_unalloc < 0 ||
                    slots_[i].state_buf.large_floor() < slots_[std::size_t(best_unalloc)].state_buf.large_floor()) {
                    best_unalloc = static_cast<int>(i);
                }
            }
        }
        if (best_unalloc >= 0) {
            if (capture_into_slot(engine, slots_[std::size_t(best_unalloc)], tok_ptr, pos_len, save_logits, kind, canonical_32)) {
                return best_unalloc;
            }
        }

        // 3. Check if any fitting slot holds a snapshot that should be relocated into a better (non-canonical/older) smaller victim
        int best_sv = -1;
        int best_donor = -1;
        for (std::size_t d = 0; d < kMaxSlots; ++d) {
            const int di = static_cast<int>(d);
            if (di == avoid_idx || di == avoid_idx2) continue;
            auto & donor = slots_[d];
            if (!donor.valid || donor.state_buf.capacity() < need_cap) continue;
            // If donor itself is already non-canonical and older than every other non-canonical slot, no relocation needed
            const std::size_t d_used = donor.total_used_bytes();
            if (d_used == 0) continue;
            for (std::size_t s = 0; s < kMaxSlots; ++s) {
                const int si = static_cast<int>(s);
                if (si == di || si == avoid_idx || si == avoid_idx2) continue;
                auto & sv = slots_[s];
                if (!sv.valid) continue;
                // Only relocate out of donor if sv itself cannot directly hold need_cap
                if (sv.state_buf.capacity() >= need_cap) continue;
                const std::size_t sv_cap = std::max(sv.state_buf.capacity(), sv.state_buf.large_floor());
                if (d_used > sv_cap) continue;
                if (sv.canonical_32 && !allow_evict_canonical) continue;
                const bool sv_better =
                    (!sv.canonical_32 && donor.canonical_32) ||
                    (sv.canonical_32 == donor.canonical_32 && sv.last_used < donor.last_used);
                if (!sv_better) continue;
                if (best_sv < 0 ||
                    (!sv.canonical_32 && slots_[std::size_t(best_sv)].canonical_32) ||
                    (sv.canonical_32 == slots_[std::size_t(best_sv)].canonical_32 &&
                     sv.last_used < slots_[std::size_t(best_sv)].last_used)) {
                    best_sv = si;
                    best_donor = di;
                }
            }
        }
        if (best_sv >= 0 && best_donor >= 0) {
            // Only relocate if there isn't already a direct fitting victim that is even better than best_sv
            bool has_better_direct = false;
            for (std::size_t i = 0; i < kMaxSlots; ++i) {
                const int ii = static_cast<int>(i);
                if (!slots_[i].valid || slots_[i].state_buf.capacity() < need_cap ||
                    ii == avoid_idx || ii == avoid_idx2) continue;
                if (slots_[i].canonical_32 && !allow_evict_canonical) continue;
                const auto & bsv = slots_[std::size_t(best_sv)];
                if ((!slots_[i].canonical_32 && bsv.canonical_32) ||
                    (slots_[i].canonical_32 == bsv.canonical_32 && slots_[i].last_used <= bsv.last_used)) {
                    has_better_direct = true;
                    break;
                }
            }
            if (!has_better_direct) {
                auto & small_vic = slots_[std::size_t(best_sv)];
                if (ssd_spill_on_evict_ && small_vic.valid && !small_vic.ssd_persisted) {
                    (void)save_slot_to_ssd(small_vic);
                }
                if (best_sv == active_full_idx_) active_full_idx_ = -1;
                if (best_sv == active_turn_idx_) active_turn_idx_ = -1;
                small_vic.invalidate();
                if (relocate_slot_contents(slots_[std::size_t(best_donor)], small_vic)) {
                    if (active_full_idx_ == best_donor) active_full_idx_ = best_sv;
                    if (active_turn_idx_ == best_donor) active_turn_idx_ = best_sv;
                    if (capture_into_slot(engine, slots_[std::size_t(best_donor)], tok_ptr, pos_len, save_logits, kind, canonical_32)) {
                        return best_donor;
                    }
                }
            }
        }

        int victim_idx = -1;
        for (std::size_t i = 0; i < kMaxSlots; ++i) {
            const int ii = static_cast<int>(i);
            if (!slots_[i].valid || slots_[i].state_buf.capacity() < need_cap ||
                ii == avoid_idx || ii == avoid_idx2 || slots_[i].canonical_32) continue;
            if (victim_idx < 0 || slots_[i].last_used < slots_[std::size_t(victim_idx)].last_used) {
                victim_idx = ii;
            }
        }
        if (victim_idx < 0 && allow_evict_canonical) {
            for (std::size_t i = 0; i < kMaxSlots; ++i) {
                const int ii = static_cast<int>(i);
                if (!slots_[i].valid || slots_[i].state_buf.capacity() < need_cap ||
                    ii == avoid_idx || ii == avoid_idx2) continue;
                if (victim_idx < 0 || slots_[i].last_used < slots_[std::size_t(victim_idx)].last_used) {
                    victim_idx = ii;
                }
            }
        }
        if (victim_idx < 0 && allow_evict_canonical) {
            for (std::size_t i = 0; i < kMaxSlots; ++i) {
                if (!slots_[i].valid || slots_[i].state_buf.capacity() < need_cap) continue;
                if (victim_idx < 0 || slots_[i].last_used < slots_[std::size_t(victim_idx)].last_used) {
                    victim_idx = static_cast<int>(i);
                }
            }
        }
        if (victim_idx >= 0) {
            if (ssd_spill_on_evict_ && slots_[std::size_t(victim_idx)].valid &&
                !slots_[std::size_t(victim_idx)].ssd_persisted) {
                (void)save_slot_to_ssd(slots_[std::size_t(victim_idx)]);
            }
            if (victim_idx == active_full_idx_) active_full_idx_ = -1;
            if (victim_idx == active_turn_idx_) active_turn_idx_ = -1;
            if (capture_into_slot(engine, slots_[std::size_t(victim_idx)], tok_ptr, pos_len, save_logits, kind, canonical_32)) {
                return victim_idx;
            }
        }
        return -1;
    }

    bool restore_slot(LlamaEngine & engine, qwen_api_opt::PrefixSlot & slot) {
        const auto t0 = ProfileClock::now();
        if (!slot.valid || slot.tokens.empty() || slot.state_size == 0 || !slot.state_buf.data()) {
            return false;
        }
        const auto mem = llama_get_memory(engine.context_);
        llama_memory_clear(mem, true);
        llama_sampler_reset(engine.sampler_);
        const std::size_t got = llama_state_seq_set_data_ext(
            engine.context_, slot.state_buf.data(), slot.state_size, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        llama_synchronize(engine.context_);
        if (engine.gpu_checkpoint_) engine.gpu_checkpoint_();
        engine.guard();
        if (got != slot.state_size ||
            llama_memory_seq_pos_min(mem, 0) != slot.min_pos ||
            llama_memory_seq_pos_max(mem, 0) != slot.max_pos) {
            slot.invalidate();
            llama_memory_clear(mem, true);
            llama_sampler_reset(engine.sampler_);
            return false;
        }
        slot.last_used = ++lru_tick_;
        stats.last_restore_ms = double(profile_elapsed_ns(t0)) / 1e6;
        return true;
    }

    void prefill_cached(LlamaEngine & engine, std::uint32_t context_tokens, const std::string & rendered_prefix) {
        engine.require_healthy();
        if (engine.speculative_stats_.enabled && (engine.ready_ || engine.speculative_bonus_ready_)) {
            throw std::invalid_argument("A speculative request cannot prefill again before cleanup");
        }
        if (engine.prompt_.empty() || engine.prompt_.size() >= context_tokens || context_tokens > llama_n_ctx(engine.context_)) {
            throw std::invalid_argument("Invalid context admission");
        }
        try {
            engine.guard();
            ScopedGpuBoundary boundary(engine.gpu_begin_, engine.gpu_complete_, engine.gpu_retain_);
            engine.stage("inference_before_prefill");
            stats.last_restore_ms = 0.0;
            stats.last_capture_ms = 0.0;

            const std::size_t prompt_len = engine.prompt_.size();
            const std::size_t raw_snap_pos = compute_snap_pos(engine, rendered_prefix);
            if (lru_tick_ == 0) {
                active_full_idx_ = -1;
                active_turn_idx_ = -1;
            }
            const int prev_active_full = active_full_idx_;
            const int prev_active_turn = active_turn_idx_;
            active_full_idx_ = -1;
            active_turn_idx_ = -1;

            // 1. Check exact full-prompt match first
            qwen_api_opt::PrefixSlot * exact_cand = nullptr;
            for (auto & s : slots_) {
                if (s.valid && s.has_logits && s.tokens == engine.prompt_) {
                    if (!exact_cand || s.last_used > exact_cand->last_used) {
                        exact_cand = &s;
                    }
                }
            }
            if (!exact_cand && ssd_enabled_) {
                int best_ssd_exact = -1;
                for (std::size_t si = 0; si < kMaxSsdSlots; ++si) {
                    const auto & se = ssd_index_[si];
                    if (se.valid && se.has_logits && se.tokens == engine.prompt_) {
                        if (best_ssd_exact < 0 || se.last_used > ssd_index_[std::size_t(best_ssd_exact)].last_used) {
                            best_ssd_exact = static_cast<int>(si);
                        }
                    }
                }
                if (best_ssd_exact >= 0) {
                    exact_cand = promote_ssd_slot_to_ram(static_cast<std::size_t>(best_ssd_exact));
                }
            }
            if (exact_cand) {
                const std::size_t vocab_n = std::size_t(llama_vocab_n_tokens(engine.vocabulary_));
                if (exact_cand->logits_count == vocab_n && restore_slot(engine, *exact_cand)) {
                    const float * saved_lg = reinterpret_cast<const float *>(exact_cand->logits_data());
                    engine.restored_logits_.assign(saved_lg, saved_lg + vocab_n);
                    engine.restored_logits_active_ = true;
                    engine.position_ = llama_pos(prompt_len);
                    engine.pending_ = LLAMA_TOKEN_NULL;
                    engine.ready_ = true;
                    active_full_idx_ = static_cast<int>(exact_cand - slots_.data());
                    ++stats.exact_hits;
                    stats.total_reused_tokens += prompt_len;
                    stats.last_reused_tokens = std::uint32_t(prompt_len);
                    stats.last_hit_kind = 2;
                    boundary.complete();
                    engine.stage("inference_exact_prefix_prefill_restored_completed");
                    return;
                }
            }

            // 2. Check longest eligible kpool-aligned proper prefix match (< prompt_len).
            // Cross-session slots require canonical_32 batch lineage so hybrid Gated DeltaNet state
            // matches canonical 32-token prefill; consecutive active-session slots remain directly reusable.
            qwen_api_opt::PrefixSlot * part_cand = nullptr;
            for (std::size_t idx = 0; idx < kMaxSlots; ++idx) {
                auto & s = slots_[idx];
                const int ii = static_cast<int>(idx);
                const bool eligible = s.canonical_32 || (ii == prev_active_full) || (ii == prev_active_turn);
                if (eligible && s.valid && !s.tokens.empty() && s.tokens.size() < prompt_len &&
                    is_kpool_aligned(s.tokens.size())) {
                    if (std::equal(s.tokens.begin(), s.tokens.end(), engine.prompt_.begin())) {
                        if (!part_cand ||
                            s.tokens.size() > part_cand->tokens.size() ||
                            (s.tokens.size() == part_cand->tokens.size() && s.last_used > part_cand->last_used)) {
                            part_cand = &s;
                        }
                    }
                }
            }

            if (ssd_enabled_) {
                const std::size_t ram_best_len = part_cand ? part_cand->tokens.size() : 0u;
                int best_ssd_part = -1;
                for (std::size_t si = 0; si < kMaxSsdSlots; ++si) {
                    const auto & se = ssd_index_[si];
                    if (se.valid && se.canonical_32 && !se.tokens.empty() && se.tokens.size() < prompt_len &&
                        se.tokens.size() >= ram_best_len + 32u && is_kpool_aligned(se.tokens.size())) {
                        if (std::equal(se.tokens.begin(), se.tokens.end(), engine.prompt_.begin())) {
                            if (best_ssd_part < 0 ||
                                se.tokens.size() > ssd_index_[std::size_t(best_ssd_part)].tokens.size() ||
                                (se.tokens.size() == ssd_index_[std::size_t(best_ssd_part)].tokens.size() &&
                                 se.last_used > ssd_index_[std::size_t(best_ssd_part)].last_used)) {
                                best_ssd_part = static_cast<int>(si);
                            }
                        }
                    }
                }
                if (best_ssd_part >= 0) {
                    if (auto * promoted = promote_ssd_slot_to_ram(static_cast<std::size_t>(best_ssd_part))) {
                        part_cand = promoted;
                    }
                }
            }
            bool restored_partial = false;
            int restored_slot_idx = -1;
            if (part_cand && restore_slot(engine, *part_cand)) {
                restored_slot_idx = static_cast<int>(part_cand - slots_.data());
                const std::size_t reused_len = part_cand->tokens.size();
                engine.restored_logits_active_ = false;
                engine.position_ = llama_pos(reused_len);
                engine.pending_ = LLAMA_TOKEN_NULL;
                engine.ready_ = false;
                ++stats.partial_hits;
                if (part_cand->kind == 3) ++stats.turn_end_hits;
                stats.total_reused_tokens += reused_len;
                stats.last_reused_tokens = std::uint32_t(reused_len);
                stats.last_hit_kind = (part_cand->kind == 3) ? 3u : 1u;
                restored_partial = true;
                engine.stage("inference_common_prefix_restored_completed");
            }

            if (!restored_partial) {
                llama_memory_clear(llama_get_memory(engine.context_), true);
                llama_sampler_reset(engine.sampler_);
                engine.restored_logits_active_ = false;
                engine.position_ = 0;
                engine.pending_ = LLAMA_TOKEN_NULL;
                engine.ready_ = false;
                ++stats.misses;
                stats.last_reused_tokens = 0;
                stats.last_hit_kind = 0;
            }

            constexpr std::size_t chunk = 32;
            const std::size_t cur_pos = std::size_t(engine.position_);
            const bool cur_canonical_32 = restored_partial
                ? (part_cand->canonical_32 && ((part_cand->tokens.size() % chunk) == 0))
                : true;

            std::size_t snap_pos = 0;
            if (cur_canonical_32 && raw_snap_pos >= kMinSnapPrefixTokens && raw_snap_pos < prompt_len) {
                const std::size_t cand_snap = (raw_snap_pos / chunk) * chunk;
                if (cand_snap >= cur_pos + kMinSnapAdvanceTokens && cand_snap >= kMinSnapPrefixTokens &&
                    cand_snap < prompt_len && is_kpool_aligned(cand_snap)) {
                    snap_pos = cand_snap;
                }
            }
            bool want_prefix_capture = (snap_pos > 0);
            int snap_slot_idx = restored_slot_idx;
            if (want_prefix_capture) {
                for (std::size_t i = 0; i < kMaxSlots; ++i) {
                    auto & s = slots_[i];
                    if (s.valid && s.canonical_32 && s.tokens.size() == snap_pos &&
                        std::equal(s.tokens.begin(), s.tokens.end(), engine.prompt_.begin())) {
                        s.last_used = ++lru_tick_;
                        snap_slot_idx = static_cast<int>(i);
                        want_prefix_capture = false;
                        break;
                    }
                }
            }

            std::size_t tail_canon_pos = 0;
            if (cur_canonical_32 && !rendered_prefix.empty() && prompt_len > chunk) {
                const std::size_t cand_tail = ((prompt_len - 1) / chunk) * chunk;
                if (cand_tail >= cur_pos + chunk && cand_tail >= kMinSnapPrefixTokens &&
                    cand_tail < prompt_len && cand_tail != snap_pos && is_kpool_aligned(cand_tail) &&
                    (snap_pos == 0 || cand_tail >= snap_pos + 2 * chunk)) {
                    tail_canon_pos = cand_tail;
                }
            }
            bool want_tail_capture = (tail_canon_pos > 0);
            int tail_slot_idx = -1;
            if (want_tail_capture) {
                for (std::size_t i = 0; i < kMaxSlots; ++i) {
                    auto & s = slots_[i];
                    if (s.valid && s.canonical_32 && s.tokens.size() == tail_canon_pos &&
                        std::equal(s.tokens.begin(), s.tokens.end(), engine.prompt_.begin())) {
                        s.last_used = ++lru_tick_;
                        tail_slot_idx = static_cast<int>(i);
                        want_tail_capture = false;
                        break;
                    }
                }
            }

            engine.inside_prefill_ = true;
            for (std::size_t i = std::size_t(engine.position_); i < prompt_len;) {
                std::size_t step_limit = prompt_len - i;
                if (want_prefix_capture && i < snap_pos && i + step_limit > snap_pos) {
                    step_limit = snap_pos - i;
                }
                if (want_tail_capture && i < tail_canon_pos && i + step_limit > tail_canon_pos) {
                    step_limit = tail_canon_pos - i;
                }
                std::size_t raw_count = std::min<std::size_t>(engine.prefill_tokens_, step_limit);
                if (raw_count > chunk) {
                    raw_count = (raw_count / chunk) * chunk;
                }
                const auto count = std::uint32_t(raw_count);
                const bool is_final_prompt_step = (i + count >= prompt_len);
                {
                    qwen_api_opt::PrefillGuard pg(count, is_final_prompt_step);
                    engine.process_batch(engine.prompt_.data() + i, count, engine.position_);
                }
                engine.position_ += count;
                i += count;
                if (want_prefix_capture && std::size_t(engine.position_) == snap_pos) {
                    snap_slot_idx = upsert_slot(engine, engine.prompt_.data(), snap_pos, false, 1, true, restored_slot_idx, tail_slot_idx);
                    want_prefix_capture = false;
                    engine.stage("inference_common_prefix_capture_completed");
                }
                if (want_tail_capture && std::size_t(engine.position_) == tail_canon_pos) {
                    tail_slot_idx = upsert_slot(engine, engine.prompt_.data(), tail_canon_pos, false, 1, true, restored_slot_idx, snap_slot_idx);
                    want_tail_capture = false;
                    engine.stage("inference_common_prefix_capture_completed");
                }
            }
            engine.inside_prefill_ = false;

            const bool full_canon_32 = cur_canonical_32 && ((prompt_len % chunk) == 0) && is_kpool_aligned(prompt_len);
            active_full_idx_ = upsert_slot(engine, engine.prompt_.data(), prompt_len, true, 2, full_canon_32, snap_slot_idx, tail_slot_idx);
            boundary.complete();
            engine.ready_ = true;
            engine.stage("inference_prefill_completed");
        } catch (...) {
            engine.inside_prefill_ = false;
            engine.failed_ = true;
            throw;
        }
    }

    bool capture_turn_end(LlamaEngine & engine, const std::vector<llama_token> & generated_ids,
                          std::uint32_t context_tokens) noexcept {
        try {
            if (engine.failed_ || !engine.ready_ || engine.prompt_.empty() || generated_ids.empty()) {
                return false;
            }
            const std::size_t prompt_len = engine.prompt_.size();
            const auto mem = llama_get_memory(engine.context_);
            const llama_pos pmin = llama_memory_seq_pos_min(mem, 0);
            const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
            if (pmin < 0 || pmax < pmin || pmax < llama_pos(prompt_len)) {
                return false;
            }
            const std::size_t total_len = std::size_t(pmax) + 1;
            if (total_len > std::size_t(engine.position_)) {
                return false;
            }
            const std::size_t in_mem_gen = total_len - prompt_len;
            if (in_mem_gen == 0 || in_mem_gen > generated_ids.size()) {
                return false;
            }
            if (total_len + 4 >= context_tokens || total_len > llama_n_ctx(engine.context_)) {
                return false;
            }
            if (!is_kpool_aligned(total_len)) {
                return false;
            }
            tmp_turn_tokens.clear();
            tmp_turn_tokens.reserve(total_len);
            tmp_turn_tokens.insert(tmp_turn_tokens.end(), engine.prompt_.begin(), engine.prompt_.end());
            tmp_turn_tokens.insert(tmp_turn_tokens.end(), generated_ids.begin(),
                                   generated_ids.begin() + static_cast<std::ptrdiff_t>(in_mem_gen));

            if (lru_tick_ == 0) {
                active_full_idx_ = -1;
                active_turn_idx_ = -1;
            }
            engine.guard();
            ScopedGpuBoundary boundary(engine.gpu_begin_, engine.gpu_complete_, engine.gpu_retain_);
            const int idx = upsert_slot(engine, tmp_turn_tokens.data(), total_len, false, 3, false, active_full_idx_, -1, false);
            boundary.complete();
            if (idx >= 0) {
                active_turn_idx_ = idx;
                engine.stage("inference_turn_end_checkpoint_capture_completed");
                return true;
            }
            return false;
        } catch (...) {
            return false;
        }
    }
};

} // namespace qwen_app

#if defined(__ELF__)
#define QWEN_API_WEAK_SYM __attribute__((weak))
#else
#define QWEN_API_WEAK_SYM
#endif
extern "C" QWEN_API_WEAK_SYM unsigned qwen_app_moe_actual_slots() noexcept;
extern "C" QWEN_API_WEAK_SYM unsigned qwen_app_moe_occupied_slots() noexcept;
extern "C" QWEN_API_WEAK_SYM void qwen_app_moe_prewarm_stats(
    std::uint32_t * out_actual_slots,
    std::uint32_t * out_occupied_slots,
    std::uint32_t * out_prewarmed_slots,
    std::uint32_t * out_prewarmed_primary,
    std::uint32_t * out_prewarmed_part_preadv,
    double * out_prewarm_ms,
    std::uint64_t * out_saves) noexcept;
extern "C" QWEN_API_WEAK_SYM bool qwen_app_moe_save_residency(const char * path) noexcept;
extern "C" QWEN_API_WEAK_SYM std::uint32_t qwen_app_moe_prewarm_residency(const char * path) noexcept;

#if defined(__ELF__) && !defined(QWEN_API_OPTIM_NO_WRAP)
// Admit up to 3,968 Direct-RAM MoE expert slots (+384 MiB across the 3 banks, each <= 1.987 GiB < 2.00 GiB)
// while delegating all single-buffer, free-slot, and owner-thread ledger checks to the retained implementation.
extern "C" std::uint64_t __real__ZN8qwen_app18DeviceBufferBudget7reserveEm(void * self, std::uint64_t bytes);

extern "C" std::uint64_t __wrap__ZN8qwen_app18DeviceBufferBudget7reserveEm(
    void * self,
    std::uint64_t bytes)
{
    constexpr std::uint64_t kOrigCap     = 6199160832ull;
#if defined(QWEN4_NATIVE_TITLE)
    constexpr std::uint64_t kExpandedCap = 7516192768ull;
#else
    constexpr std::uint64_t kExpandedCap = 6912212992ull;
#endif
    constexpr std::uint64_t kExtra       = kExpandedCap - kOrigCap;
    constexpr std::uint64_t kSingleCap   = 2147483648ull;
    constexpr std::uint64_t kQuantum     = (2ull << 20);
    if (self && bytes > 0 && bytes <= kSingleCap) {
        auto * live_ptr = reinterpret_cast<std::uint64_t *>(static_cast<std::uint8_t *>(self) + 0x30000);
        const std::uint64_t live = *live_ptr;
        const std::uint64_t rounded = (bytes + kQuantum - 1ull) & ~(kQuantum - 1ull);
        if (live >= kExtra && live <= kExpandedCap && rounded <= kExpandedCap - live &&
            (live > kOrigCap || rounded > kOrigCap - live)) {
            *live_ptr = live - kExtra;
            try {
                const std::uint64_t res = __real__ZN8qwen_app18DeviceBufferBudget7reserveEm(self, bytes);
                *live_ptr = live;
                return res;
            } catch (...) {
                *live_ptr = live;
                throw;
            }
        }
    }
    return __real__ZN8qwen_app18DeviceBufferBudget7reserveEm(self, bytes);
}
#endif
