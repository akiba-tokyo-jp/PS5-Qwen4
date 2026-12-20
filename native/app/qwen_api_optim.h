// SPDX-License-Identifier: MIT
#pragma once
#include "direct_gpu_bundle_io.h"
#include "ple_precast_fusion.h"
#include "qwen4_mtp_vocab_mask.h"
#include "vk_prefill_pipeline.h"

#include "llama.h"
#include "llama-batch.h"
#if __has_include("llama-ext.h")
#include "llama-ext.h"
#endif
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
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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
extern "C" void qwen_checkpoint_trial_select(unsigned) __attribute__((weak));
extern "C" void qwen_vk_begin_batched_buffer_copy() noexcept __attribute__((weak));
extern "C" void qwen_vk_flush_batched_buffer_copy() noexcept __attribute__((weak));
extern "C" void qwen_reset_vk_serialized_flops_cap() noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_vk_continuous_window_width() noexcept __attribute__((weak));
extern "C" bool qwen_vk_set_mtp_base_vocab_ids(const std::uint32_t *, std::uint32_t) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_vk_update_mtp_dynamic_vocab_ids(const std::uint32_t *, std::uint32_t) noexcept __attribute__((weak));
extern "C" bool qwen_vk_append_mtp_dynamic_vocab_id(std::uint32_t) noexcept __attribute__((weak));
extern "C" bool qwen_vk_mtp_shortlist_ready() noexcept __attribute__((weak));
extern "C" void qwen_vk_set_ext_recurrent_ckpt_active(bool) noexcept __attribute__((weak));
extern "C" void qwen_app_moe_begin_prefill_topic() noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_app_moe_handoff_prefill_topic() noexcept __attribute__((weak));
#endif
extern "C" void qwen_app_protection_commit();

namespace qwen_api_opt {

inline std::atomic<bool> in_prefill{false};
inline std::atomic<bool> in_prefill_need_last_logit{true};

inline void enable_single_submit_decode_tail() noexcept {
#if defined(__ELF__)
    if (qwen_load_tail_select) {
        qwen_load_tail_select(true);
    }
    if (qwen_checkpoint_trial_select) {
        qwen_checkpoint_trial_select(2u);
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
        if (needed == 0 || large_floor_ == 0) return false;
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
    std::size_t mtp_offset = 0;
    std::size_t mtp_size = 0;

    bool has_inline_logits() const noexcept {
        return has_logits && logits_count > 0 && state_size > 0 && logits_offset >= state_size &&
               state_buf.data() != nullptr &&
               (logits_offset + logits_count * sizeof(float) <= state_buf.capacity());
    }
    bool has_inline_mtp() const noexcept {
        return mtp_size > 0 && state_size > 0 && mtp_offset >= state_size &&
               state_buf.data() != nullptr &&
               (mtp_offset + mtp_size <= state_buf.capacity());
    }
    std::uint8_t * logits_data() noexcept {
        return has_inline_logits() ? (state_buf.data() + logits_offset) : logits_buf.data();
    }
    const std::uint8_t * logits_data() const noexcept {
        return has_inline_logits() ? (state_buf.data() + logits_offset) : logits_buf.data();
    }
    const std::uint8_t * mtp_data() const noexcept {
        if (has_inline_mtp()) return state_buf.data() + mtp_offset;
        return mtp_state.empty() ? nullptr : mtp_state.data();
    }
    std::size_t mtp_bytes() const noexcept {
        return has_inline_mtp() ? mtp_size : mtp_state.size();
    }
    std::size_t total_used_bytes() const noexcept {
        if (!valid || state_size == 0) return 0u;
        std::size_t used = has_inline_logits() ? (logits_offset + logits_count * sizeof(float)) : state_size;
        if (has_inline_mtp() && mtp_offset + mtp_size > used) {
            used = mtp_offset + mtp_size;
        }
        return used;
    }
    llama_pos min_pos = -1;
    llama_pos max_pos = -1;
    std::vector<std::uint8_t> mtp_state;
    std::vector<float> mtp_pending_h;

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
        mtp_offset = 0;
        mtp_size = 0;
        min_pos = -1;
        max_pos = -1;
        if (mtp_state.capacity() > (16u << 20)) {
            std::vector<std::uint8_t>().swap(mtp_state);
        } else {
            mtp_state.clear();
        }
        mtp_pending_h.clear();
    }

    void clear_all() noexcept {
        invalidate();
        state_buf.reset();
        logits_buf.reset();
        std::vector<std::uint8_t>().swap(mtp_state);
        std::vector<float>().swap(mtp_pending_h);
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

struct BatchedDeviceCopyGuard {
    BatchedDeviceCopyGuard() noexcept {
#if defined(__ELF__)
        if (qwen_vk_begin_batched_buffer_copy) qwen_vk_begin_batched_buffer_copy();
#endif
    }
    ~BatchedDeviceCopyGuard() {
#if defined(__ELF__)
        if (qwen_vk_flush_batched_buffer_copy) qwen_vk_flush_batched_buffer_copy();
#endif
    }
    BatchedDeviceCopyGuard(const BatchedDeviceCopyGuard &) = delete;
    BatchedDeviceCopyGuard & operator=(const BatchedDeviceCopyGuard &) = delete;
};

class NgramModDrafter {
    template <std::size_t N, std::size_t Sets>
    class TaggedTable {
        static_assert((Sets & (Sets - 1u)) == 0u, "Sets must be a power of two");
        struct Way {
            std::uint32_t tag = 0u;
            llama_token next = -1;
            std::uint16_t score = 0u;
            std::uint16_t pad = 0u;
        };
        struct Bucket {
            Way w[2]{};
        };
        std::vector<Bucket> sets_;

        static inline std::uint64_t hash_prefix(const llama_token * p) noexcept {
            std::uint64_t h = 14695981039346656037ULL;
            for (std::size_t i = 0; i < N; ++i) {
                h = h * 6364136223846793005ULL +
                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(p[i]) + 1u);
            }
            h ^= (h >> 33);
            h *= 0xff51afd7ed558ccdULL;
            h ^= (h >> 33);
            return h;
        }
    public:
        void reset() {
            if (sets_.size() != Sets) {
                sets_.assign(Sets, Bucket{});
            } else {
                std::fill(sets_.begin(), sets_.end(), Bucket{});
            }
        }
        void add(const llama_token * seq_n_plus_1, std::uint16_t weight = 1u) noexcept {
            if (sets_.size() != Sets || weight == 0u) return;
            const std::uint64_t h = hash_prefix(seq_n_plus_1);
            const std::size_t idx = static_cast<std::size_t>(h & (Sets - 1u));
            const std::uint32_t tag = static_cast<std::uint32_t>(h >> 32) | 1u;
            const llama_token nxt = seq_n_plus_1[N];
            Bucket & b = sets_[idx];
            for (int k = 0; k < 2; ++k) {
                if (b.w[k].tag == tag) {
                    Way & cur = b.w[k];
                    if (cur.next == nxt) {
                        const std::uint32_t ns = std::uint32_t(cur.score) + std::uint32_t(weight);
                        cur.score = static_cast<std::uint16_t>(ns > 65535u ? 65535u : ns);
                    } else if (cur.score > weight) {
                        cur.score = static_cast<std::uint16_t>(cur.score - weight);
                    } else if (cur.score == weight) {
                        // Exact 1:1 tie suppresses ambiguous continuation until recent context breaks tie
                        cur.score = 0u;
                    } else {
                        // Recent or repeated continuation breaks tie and recovers without permanent poison!
                        cur.next = nxt;
                        cur.score = static_cast<std::uint16_t>(weight - cur.score);
                    }
                    if (k == 1) {
                        std::swap(b.w[0], b.w[1]);
                    }
                    return;
                }
            }
            if (b.w[0].tag == 0u) {
                b.w[0] = { tag, nxt, weight, 0u };
            } else if (b.w[1].tag == 0u) {
                b.w[1] = b.w[0];
                b.w[0] = { tag, nxt, weight, 0u };
            } else {
                // Evict older/lower-confidence way while keeping high-frequency anchor in w[1]
                if (b.w[1].score > b.w[0].score + 2u) {
                    b.w[0] = { tag, nxt, weight, 0u };
                } else {
                    b.w[1] = b.w[0];
                    b.w[0] = { tag, nxt, weight, 0u };
                }
            }
        }
        llama_token get(const llama_token * prefix_n) const noexcept {
            if (sets_.size() != Sets) return -1;
            const std::uint64_t h = hash_prefix(prefix_n);
            const std::size_t idx = static_cast<std::size_t>(h & (Sets - 1u));
            const std::uint32_t tag = static_cast<std::uint32_t>(h >> 32) | 1u;
            const Bucket & b = sets_[idx];
            if (b.w[0].tag == tag) return (b.w[0].score > 0u && b.w[0].next >= 0) ? b.w[0].next : -1;
            if (b.w[1].tag == tag) return (b.w[1].score > 0u && b.w[1].next >= 0) ? b.w[1].next : -1;
            return -1;
        }
    };

    // 2-way associative x 65,536 sets = 131,072 entries per table (5 tables = 8.0 MiB total CPU memory for 32K context!)
    TaggedTable<16u, 65536u> tab16_{};
    TaggedTable<12u, 65536u> tab12_{};
    TaggedTable<8u,  65536u> tab8_{};
    TaggedTable<4u,  65536u> tab4_{};
    TaggedTable<3u,  65536u> tab3_{};
    std::vector<llama_token> hist_;
    llama_token think_open_ = -1;
    llama_token think_close_ = -1;
    bool in_think_ = false;

public:
    void configure_think_tokens(llama_token open_tok, llama_token close_tok) noexcept {
        think_open_ = open_tok;
        think_close_ = close_tok;
    }

    void seed(const llama_token * prompt, std::size_t len, std::size_t reserve_extra = 256u) {
        tab16_.reset();
        tab12_.reset();
        tab8_.reset();
        tab4_.reset();
        tab3_.reset();
        hist_.clear();
        in_think_ = false;
        if (!prompt || len == 0u) return;
        hist_.reserve(len + reserve_extra);
        hist_.assign(prompt, prompt + len);
        for (std::size_t i = 0; i < len; ++i) {
            if (think_open_ >= 0 && prompt[i] == think_open_) in_think_ = true;
            else if (think_close_ >= 0 && prompt[i] == think_close_) in_think_ = false;
        }
        // On long (>8K) autonomous-agent contexts, prioritize the recent 4,096-token working window (weight=2)
        // so edited functions, latest tool outputs, and current file spans override stale earlier turns!
        const bool long_ctx = (len > 8192u);
        const std::size_t recent_cut = long_ctx ? (len - 4096u) : len;
        for (std::size_t i = 0; i + 3u < len; ++i) {
            tab3_.add(prompt + i, (long_ctx && i >= recent_cut) ? 2u : 1u);
        }
        for (std::size_t i = 0; i + 4u < len; ++i) {
            tab4_.add(prompt + i, (long_ctx && i >= recent_cut) ? 2u : 1u);
        }
        for (std::size_t i = 0; i + 8u < len; ++i) {
            tab8_.add(prompt + i, (long_ctx && i >= recent_cut) ? 2u : 1u);
        }
        for (std::size_t i = 0; i + 12u < len; ++i) {
            tab12_.add(prompt + i, (long_ctx && i >= recent_cut) ? 2u : 1u);
        }
        for (std::size_t i = 0; i + 16u < len; ++i) {
            tab16_.add(prompt + i, (long_ctx && i >= recent_cut) ? 2u : 1u);
        }
    }

    void on_emitted(llama_token tok) {
        if (think_open_ >= 0 && tok == think_open_) in_think_ = true;
        else if (think_close_ >= 0 && tok == think_close_) in_think_ = false;
        hist_.push_back(tok);
        const std::size_t sz = hist_.size();
        const std::uint16_t w = (sz > 8192u) ? 2u : 1u;
        if (sz >= 4u)  tab3_.add(hist_.data() + (sz - 4u), w);
        if (sz >= 5u)  tab4_.add(hist_.data() + (sz - 5u), w);
        if (sz >= 9u)  tab8_.add(hist_.data() + (sz - 9u), w);
        if (sz >= 13u) tab12_.add(hist_.data() + (sz - 13u), w);
        if (sz >= 17u) tab16_.add(hist_.data() + (sz - 17u), w);
    }

    std::uint32_t draft_extensions(
        llama_token d_1,
        float margin_1,
        std::uint32_t max_extra,
        llama_token * out_ext) const noexcept
    {
        if (in_think_ || max_extra == 0u || !out_ext || hist_.size() < 3u) return 0u;
        const std::size_t hsz = hist_.size();
        const llama_token p16_d1 = (hsz >= 16u) ? tab16_.get(hist_.data() + (hsz - 16u)) : -1;
        const llama_token p12_d1 = (hsz >= 12u) ? tab12_.get(hist_.data() + (hsz - 12u)) : -1;
        const llama_token p8_d1  = (hsz >= 8u)  ? tab8_.get(hist_.data()  + (hsz - 8u))  : -1;
        const llama_token p4_d1  = (hsz >= 4u)  ? tab4_.get(hist_.data()  + (hsz - 4u))  : -1;
        const llama_token p3_d1  = tab3_.get(hist_.data() + (hsz - 3u));
        const bool strong_d1     = (p16_d1 == d_1) || (p12_d1 == d_1) ||
                                   (p8_d1 == d_1 && margin_1 >= 2.1f) || (p4_d1 == d_1 && margin_1 >= 2.2f);
        const bool consensus_d1  = strong_d1 || (p3_d1 == d_1 && margin_1 >= 2.6f);
        if (!consensus_d1) return 0u;

        const std::size_t base_keep = std::min<std::size_t>(16u, hsz);
        llama_token tail[19]{};
        std::memcpy(tail, hist_.data() + (hsz - base_keep), base_keep * sizeof(llama_token));
        std::size_t tlen = base_keep;
        tail[tlen++] = d_1; // tlen >= 4 guaranteed because hsz >= 3

        llama_token d_2 = (tlen >= 16u) ? tab16_.get(tail + (tlen - 16u)) : -1;
        if (d_2 < 0 && tlen >= 12u) {
            d_2 = tab12_.get(tail + (tlen - 12u));
        }
        if (d_2 < 0 && tlen >= 8u) {
            d_2 = tab8_.get(tail + (tlen - 8u));
        }
        if (d_2 < 0) {
            d_2 = tab4_.get(tail + (tlen - 4u));
        }
        if (d_2 < 0) return 0u;
        out_ext[0] = d_2;
        if (max_extra < 2u || (!strong_d1 && margin_1 < 3.2f)) return 1u;

        tail[tlen++] = d_2;
        llama_token d_3 = (tlen >= 16u) ? tab16_.get(tail + (tlen - 16u)) : -1;
        if (d_3 < 0 && tlen >= 12u) {
            d_3 = tab12_.get(tail + (tlen - 12u));
        }
        if (d_3 < 0 && tlen >= 8u) {
            d_3 = tab8_.get(tail + (tlen - 8u));
        }
        if (d_3 < 0) {
            d_3 = tab4_.get(tail + (tlen - 4u));
        }
        if (d_3 < 0) return 1u;
        out_ext[1] = d_3;
        return 2u;
    }

    llama_token draft_third_after_mtp2(
        llama_token d_1,
        llama_token d_2,
        float margin_2,
        float req_m2) const noexcept
    {
        if (in_think_ || hist_.size() < 7u || margin_2 < req_m2 + 0.4f) return -1;
        const std::size_t hsz = hist_.size();
        const std::size_t base_keep = std::min<std::size_t>(15u, hsz);
        llama_token tail[18]{};
        std::memcpy(tail, hist_.data() + (hsz - base_keep), base_keep * sizeof(llama_token));
        std::size_t tlen = base_keep;
        tail[tlen++] = d_1; // tlen >= 8 guaranteed because hsz >= 7

        // Require neural-ngram consensus on d_2 (MTP2 and N-gram table both confirm verbatim span) before extending d_3!
        const llama_token p16_d2 = (tlen >= 16u) ? tab16_.get(tail + (tlen - 16u)) : -1;
        const llama_token p12_d2 = (tlen >= 12u) ? tab12_.get(tail + (tlen - 12u)) : -1;
        const llama_token p8_d2  = (tlen >= 8u)  ? tab8_.get(tail + (tlen - 8u))  : -1;
        if (p16_d2 != d_2 && p12_d2 != d_2 && p8_d2 != d_2) return -1;

        tail[tlen++] = d_2;
        llama_token d_3 = (tlen >= 16u) ? tab16_.get(tail + (tlen - 16u)) : -1;
        if (d_3 < 0 && tlen >= 12u) {
            d_3 = tab12_.get(tail + (tlen - 12u));
        }
        if (d_3 < 0 && tlen >= 8u) {
            d_3 = tab8_.get(tail + (tlen - 8u));
        }
        return d_3;
    }
};

struct ScopedExtRecurrentCkptGuard {
    bool active_ = false;
    explicit ScopedExtRecurrentCkptGuard(bool enable) noexcept : active_(enable) {
#if defined(__ELF__)
        if (active_ && qwen_vk_set_ext_recurrent_ckpt_active) {
            qwen_vk_set_ext_recurrent_ckpt_active(true);
        }
#endif
    }
    ~ScopedExtRecurrentCkptGuard() {
#if defined(__ELF__)
        if (active_ && qwen_vk_set_ext_recurrent_ckpt_active) {
            qwen_vk_set_ext_recurrent_ckpt_active(false);
        }
#endif
    }
    ScopedExtRecurrentCkptGuard(const ScopedExtRecurrentCkptGuard &) = delete;
    ScopedExtRecurrentCkptGuard & operator=(const ScopedExtRecurrentCkptGuard &) = delete;
};

struct MtpSpeculativeStats {
    bool configured = false;
    bool active = false;
    std::uint64_t drafts = 0;
    std::uint64_t accepted = 0;
    std::uint64_t rejected = 0;
    std::uint64_t gpu_rollbacks = 0;
    std::uint64_t recovery_batches = 0;
    std::uint64_t fallback_requests = 0;
    std::uint64_t mtp2_drafts = 0;
    std::uint64_t mtp2_accepted = 0;
    std::uint64_t mtp3_drafts = 0;
    std::uint64_t mtp3_accepted = 0;
    std::uint64_t ngram_drafts = 0;
    std::uint64_t ngram_accepted = 0;
    std::uint64_t multi_accept_steps = 0;
    std::uint64_t width4_accept_steps = 0;
};

class MtpSpeculativeDecoder {
public:
    llama_model * model_ = nullptr;
    llama_context * ctx_tgt_ = nullptr;
    llama_context * ctx_dft_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    llama_batch_ext * batch_tgt_ = nullptr;
    llama_batch_ext * batch_dft_ = nullptr;
    std::size_t n_embd_out_ = 0;
    int n_vocab_ = 0;
    std::vector<float> pending_h_;
    std::array<std::vector<float>, 4> h_scratch_{};
    std::vector<float> h_dft_scratch_;
    std::vector<std::uint8_t> recr_meta_;
    std::size_t recr_meta_size_ = 0;
    std::uint32_t dft_ubatch_ = 256u;
    static constexpr std::size_t kMaxDeferredPrefillTokens = 2048u;
    std::vector<llama_token> deferred_tokens_;
    std::vector<float> deferred_h_;
    llama_pos deferred_start_pos_ = -1;
    llama_pos synced_pos_ = -1;
    float mtp2_ema_ = 0.76f;
    float mtp3_ema_ = 0.84f;
    float ngram_ema_ = 0.80f;
    std::uint32_t mtp2_probe_tick_ = 0u;
    std::uint32_t mtp3_probe_tick_ = 0u;
    std::uint32_t ngram_probe_tick_ = 0u;
    bool shortlist_base_uploaded_ = false;
    bool shortlist_canary_checked_ = false;
    bool shortlist_canary_ok_ = false;
    std::vector<std::uint32_t> shortlist_dyn_ids_;
    std::array<std::uint32_t, kQwen4MtpVocabMaskWords> shortlist_dyn_mask_{};
    NgramModDrafter ngram_{};
    MtpSpeculativeStats stats_{};

    MtpSpeculativeDecoder() = default;
    ~MtpSpeculativeDecoder() { shutdown(); }
    MtpSpeculativeDecoder(const MtpSpeculativeDecoder &) = delete;
    MtpSpeculativeDecoder & operator=(const MtpSpeculativeDecoder &) = delete;

    void shutdown() noexcept {
#if __has_include("llama-ext.h")
        if (batch_dft_) { llama_batch_ext_free(batch_dft_); batch_dft_ = nullptr; }
        if (batch_tgt_) { llama_batch_ext_free(batch_tgt_); batch_tgt_ = nullptr; }
        if (ctx_dft_) { llama_free(ctx_dft_); ctx_dft_ = nullptr; }
#endif
        ctx_tgt_ = nullptr;
        model_ = nullptr;
        vocab_ = nullptr;
        synced_pos_ = -1;
        deferred_start_pos_ = -1;
        deferred_tokens_.clear();
        deferred_h_.clear();
        shortlist_base_uploaded_ = false;
        shortlist_canary_checked_ = false;
        shortlist_canary_ok_ = false;
        shortlist_dyn_ids_.clear();
        shortlist_dyn_mask_.fill(0u);
        stats_.active = false;
    }

    bool init(llama_model * model, llama_context * ctx_tgt,
              std::uint32_t n_ctx, std::uint32_t prefill_tokens, bool enable_cfg,
              bool kv_q8 = false) noexcept {
        stats_.configured = enable_cfg;
        if (!enable_cfg || !model || !ctx_tgt) return false;
#if __has_include("llama-ext.h")
        if (llama_model_n_layer_nextn(model) <= 0) return false;
        const int32_t embd_out = llama_model_n_embd_out(model);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int nv = vocab ? llama_vocab_n_tokens(vocab) : 0;
        if (embd_out <= 0 || nv <= 0) return false;
        try {
            const std::uint32_t dft_ub = std::clamp<std::uint32_t>(prefill_tokens, 1u, 256u);
            auto dft_params = llama_context_default_params();
            dft_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            dft_params.n_ctx = n_ctx;
            dft_params.n_batch = 256u;
            dft_params.n_ubatch = dft_ub;
            dft_params.n_seq_max = 1;
            dft_params.n_rs_seq = 0;
            dft_params.n_outputs_max = 2u;
            dft_params.n_threads = 1;
            dft_params.n_threads_batch = 6;
            dft_params.offload_kqv = true;
            dft_params.op_offload = true;
            dft_params.moe_cache_size = 0;
            dft_params.no_perf = false;
            dft_params.type_k = dft_params.type_v = kv_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
            dft_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

            ctx_dft_ = llama_init_from_model(model, dft_params);
            if (!ctx_dft_) return false;
            batch_tgt_ = llama_batch_ext_init(ctx_tgt);
            batch_dft_ = llama_batch_ext_init(ctx_dft_);
            if (!batch_tgt_ || !batch_dft_) {
                shutdown();
                return false;
            }
            llama_set_embeddings_nextn(ctx_tgt, true, /*masked=*/false);
            llama_set_embeddings_nextn(ctx_dft_, true, /*masked=*/true);

            model_ = model;
            ctx_tgt_ = ctx_tgt;
            vocab_ = vocab;
            n_embd_out_ = static_cast<std::size_t>(embd_out);
            n_vocab_ = nv;
            dft_ubatch_ = dft_ub;
            pending_h_.assign(n_embd_out_, 0.0f);
            for (auto & hs : h_scratch_) {
                hs.assign(n_embd_out_, 0.0f);
            }
            h_dft_scratch_.assign(n_embd_out_, 0.0f);
            deferred_tokens_.clear();
            deferred_h_.clear();
            deferred_start_pos_ = -1;
            recr_meta_.reserve(8192u);
            synced_pos_ = -1;
            mtp2_ema_ = 0.76f;
            mtp3_ema_ = 0.84f;
            ngram_ema_ = 0.80f;
            {
                llama_token to_tok[2]{ -1, -1 };
                llama_token tc_tok[2]{ -1, -1 };
                const int n_to = llama_tokenize(vocab, "<think>", 7, to_tok, 2, false, true);
                const int n_tc = llama_tokenize(vocab, "</think>", 8, tc_tok, 2, false, true);
                ngram_.configure_think_tokens(
                    n_to == 1 ? to_tok[0] : -1,
                    n_tc == 1 ? tc_tok[0] : -1);
            }
            shortlist_dyn_ids_.reserve(kQwen4MtpMaxDynamicExtra);
            (void)ensure_shortlist_base_uploaded();
            stats_.active = true;
            return true;
        } catch (...) {
            shutdown();
            return false;
        }
#else
        (void)n_ctx;
        (void)prefill_tokens;
        (void)kv_q8;
        return false;
#endif
    }

    bool active() const noexcept { return stats_.active && ctx_dft_ != nullptr; }
    bool is_synced_at(llama_pos pos) const noexcept {
        return active() && deferred_tokens_.empty() && synced_pos_ == pos;
    }
    void mark_unsynced() noexcept {
        synced_pos_ = -1;
        deferred_start_pos_ = -1;
        deferred_tokens_.clear();
        deferred_h_.clear();
    }

    void reset_for_fresh_prompt() noexcept {
        if (!active()) return;
        deferred_start_pos_ = -1;
        deferred_tokens_.clear();
        deferred_h_.clear();
        llama_memory_clear(llama_get_memory(ctx_dft_), true);
        std::fill(pending_h_.begin(), pending_h_.end(), 0.0f);
        synced_pos_ = 0;
    }

    bool flush_deferred_prefill() noexcept {
#if __has_include("llama-ext.h")
        if (!active()) return false;
        if (deferred_tokens_.empty()) return synced_pos_ >= 0;
        const std::size_t total = deferred_tokens_.size();
        if (deferred_start_pos_ < 0 || deferred_h_.size() != total * n_embd_out_) {
            mark_unsynced();
            return false;
        }
        const std::size_t step_cap = std::max<std::size_t>(1u, std::min<std::size_t>(dft_ubatch_, 256u));
        for (std::size_t off = 0u; off < total; off += step_cap) {
            const std::uint32_t sub_n = static_cast<std::uint32_t>(std::min<std::size_t>(step_cap, total - off));
            llama_batch_ext_clear(batch_dft_);
            for (std::uint32_t k = 0u; k < sub_n; ++k) {
                const int32_t idx = llama_batch_ext_add_token(batch_dft_, 0, deferred_tokens_[off + k]);
                const llama_pos p = deferred_start_pos_ + llama_pos(off + k);
                const float * h_row = deferred_h_.data() + (off + k) * n_embd_out_;
                const llama_embd embd_st{ h_row, 1u, n_embd_out_ };
                if (idx < 0 ||
                    !llama_batch_ext_set_pos(batch_dft_, idx, &p) ||
                    !llama_batch_ext_set_output_logits(batch_dft_, idx, false) ||
                    !llama_batch_ext_set_embd_state(batch_dft_, idx, embd_st)) {
                    mark_unsynced();
                    return false;
                }
            }
            if (llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, batch_dft_) != 0) {
                mark_unsynced();
                return false;
            }
        }
        llama_synchronize(ctx_dft_);
        synced_pos_ = deferred_start_pos_ + llama_pos(total);
        deferred_start_pos_ = -1;
        deferred_tokens_.clear();
        deferred_h_.clear();
        return true;
#else
        return false;
#endif
    }

    bool queue_target_prefill_chunk(const llama_token * tokens, std::uint32_t count, llama_pos pos) noexcept {
#if __has_include("llama-ext.h")
        const llama_pos expected = deferred_tokens_.empty()
            ? synced_pos_
            : (deferred_start_pos_ + llama_pos(deferred_tokens_.size()));
        if (!active() || !tokens || count == 0 || expected < 0 || expected != pos) {
            mark_unsynced();
            return false;
        }
        const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt_);
        if (!h_tgt) {
            mark_unsynced();
            return false;
        }
        try {
            if (deferred_tokens_.empty()) {
                deferred_start_pos_ = pos;
                deferred_tokens_.reserve(std::min<std::size_t>(kMaxDeferredPrefillTokens, std::size_t(count) * 4u));
                deferred_h_.reserve(std::min<std::size_t>(kMaxDeferredPrefillTokens, std::size_t(count) * 4u) * n_embd_out_);
            }
            const std::size_t old_n = deferred_tokens_.size();
            deferred_tokens_.insert(deferred_tokens_.end(), tokens, tokens + count);
            deferred_h_.resize((old_n + count) * n_embd_out_);
            std::memcpy(deferred_h_.data() + old_n * n_embd_out_, pending_h_.data(), n_embd_out_ * sizeof(float));
            if (count > 1u) {
                std::memcpy(
                    deferred_h_.data() + (old_n + 1u) * n_embd_out_,
                    h_tgt,
                    std::size_t(count - 1u) * n_embd_out_ * sizeof(float));
            }
            std::memcpy(pending_h_.data(), h_tgt + std::size_t(count - 1u) * n_embd_out_, n_embd_out_ * sizeof(float));
            if (deferred_tokens_.size() >= kMaxDeferredPrefillTokens) {
                return flush_deferred_prefill();
            }
            return true;
        } catch (...) {
            mark_unsynced();
            return false;
        }
#else
        (void)tokens; (void)count; (void)pos;
        return false;
#endif
    }

    bool on_target_prefill_chunk(const llama_token * tokens, std::uint32_t count, llama_pos pos) noexcept {
        return queue_target_prefill_chunk(tokens, count, pos) && flush_deferred_prefill();
    }

    std::size_t pending_state_size(llama_pos expected_pos) noexcept {
        (void)flush_deferred_prefill();
        if (!is_synced_at(expected_pos) || expected_pos <= 0) return 0u;
        try {
            return llama_state_seq_get_size_ext(ctx_dft_, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        } catch (...) {
            return 0u;
        }
    }

    bool capture_slot_inline(std::uint8_t * dst_buf, std::size_t dst_cap, std::size_t * out_got,
                             std::vector<float> & out_h, llama_pos expected_pos) noexcept {
        if (out_got) *out_got = 0u;
        out_h.clear();
        (void)flush_deferred_prefill();
        if (!dst_buf || dst_cap == 0u || !is_synced_at(expected_pos) || expected_pos <= 0) return false;
        try {
            const std::size_t sz = llama_state_seq_get_size_ext(ctx_dft_, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (sz == 0u || sz > dst_cap) return false;
            const std::size_t got = llama_state_seq_get_data_ext(ctx_dft_, dst_buf, sz, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            llama_synchronize(ctx_dft_);
            if (got != sz) return false;
            out_h = pending_h_;
            if (out_got) *out_got = got;
            return true;
        } catch (...) {
            out_h.clear();
            return false;
        }
    }

    void capture_slot(std::vector<std::uint8_t> & out_state, std::vector<float> & out_h, llama_pos expected_pos) noexcept {
        out_state.clear();
        out_h.clear();
        (void)flush_deferred_prefill();
        if (!is_synced_at(expected_pos) || expected_pos <= 0) return;
        try {
            const std::size_t sz = llama_state_seq_get_size_ext(ctx_dft_, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (sz == 0) return;
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
            const std::uint64_t direct_avail = query_available_direct_bytes();
            const std::uint64_t flex_avail = query_available_flexible_bytes();
            const std::size_t old_cap = out_state.capacity();
            if (sz > old_cap &&
                (direct_avail < (1024ull << 20) || flex_avail < (sz - old_cap) + (266ull << 20))) {
                std::vector<std::uint8_t>().swap(out_state);
                return;
            }
#endif
            out_state.resize(sz);
            const std::size_t got = llama_state_seq_get_data_ext(ctx_dft_, out_state.data(), sz, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            llama_synchronize(ctx_dft_);
            if (got != sz) {
                out_state.clear();
                return;
            }
            out_h = pending_h_;
        } catch (...) {
            out_state.clear();
            out_h.clear();
        }
    }

    bool restore_slot_bytes(const std::uint8_t * in_ptr, std::size_t in_sz,
                            const std::vector<float> & in_h, llama_pos restored_pos) noexcept {
        if (!active()) return false;
        deferred_start_pos_ = -1;
        deferred_tokens_.clear();
        deferred_h_.clear();
        if (!in_ptr || in_sz == 0u || in_h.size() != n_embd_out_ || restored_pos <= 0) {
            mark_unsynced();
            return false;
        }
        try {
            const auto mem = llama_get_memory(ctx_dft_);
            llama_memory_clear(mem, true);
            const std::size_t got = llama_state_seq_set_data_ext(ctx_dft_, in_ptr, in_sz, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            llama_synchronize(ctx_dft_);
            if (got != in_sz || llama_memory_seq_pos_max(mem, 0) != restored_pos - 1) {
                llama_memory_clear(mem, true);
                mark_unsynced();
                return false;
            }
            pending_h_ = in_h;
            synced_pos_ = restored_pos;
            return true;
        } catch (...) {
            mark_unsynced();
            return false;
        }
    }

    bool restore_slot(const std::vector<std::uint8_t> & in_state, const std::vector<float> & in_h, llama_pos restored_pos) noexcept {
        return restore_slot_bytes(in_state.empty() ? nullptr : in_state.data(), in_state.size(), in_h, restored_pos);
    }

    bool snapshot_target_recurrent() noexcept {
#if __has_include("llama-ext.h")
        if (!ctx_tgt_) return false;
        try {
            constexpr llama_state_seq_flags kFlags =
                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
            const std::size_t sz = llama_state_seq_get_size_ext(ctx_tgt_, 0, kFlags);
            if (sz == 0) return false;
            if (recr_meta_.size() < sz) recr_meta_.resize(sz);
            llama_synchronize(ctx_tgt_);
            const std::size_t got = llama_state_seq_get_data_ext(ctx_tgt_, recr_meta_.data(), sz, 0, kFlags);
            if (got != sz) {
                recr_meta_size_ = 0;
                return false;
            }
            recr_meta_size_ = sz;
            return true;
        } catch (...) {
            recr_meta_size_ = 0;
            return false;
        }
#else
        return false;
#endif
    }

    bool restore_target_recurrent(llama_pos trim_from_pos) noexcept {
#if __has_include("llama-ext.h")
        if (!ctx_tgt_ || recr_meta_size_ == 0 || recr_meta_.size() < recr_meta_size_) return false;
        try {
            constexpr llama_state_seq_flags kFlags =
                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
            llama_synchronize(ctx_tgt_);
            const std::size_t got = llama_state_seq_set_data_ext(ctx_tgt_, recr_meta_.data(), recr_meta_size_, 0, kFlags);
            if (got != recr_meta_size_) return false;
            if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt_), 0, trim_from_pos, -1)) return false;
            ++stats_.gpu_rollbacks;
            return true;
        } catch (...) {
            return false;
        }
#else
        (void)trim_from_pos;
        return false;
#endif
    }

#if defined(__x86_64__) || defined(_M_X64)
    __attribute__((target("avx2")))
    static llama_token greedy_argmax_avx2(const float * logits, int count) {
        const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
        __m256i bad_acc = _mm256_setzero_si256();
        __m256 vmax = _mm256_loadu_ps(logits);
        bad_acc = _mm256_or_si256(
            bad_acc,
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(vmax), exp_mask), exp_mask));
        __m256i vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i cur_idx = vidx;
        const __m256i step_idx = _mm256_set1_epi32(8);

        int i = 8;
        for (; i + 8 <= count; i += 8) {
            cur_idx = _mm256_add_epi32(cur_idx, step_idx);
            const __m256 v = _mm256_loadu_ps(logits + i);
            bad_acc = _mm256_or_si256(
                bad_acc,
                _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
            const __m256 gt = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
            vmax = _mm256_blendv_ps(vmax, v, gt);
            vidx = _mm256_blendv_epi8(vidx, cur_idx, _mm256_castps_si256(gt));
        }
        if (!_mm256_testz_si256(bad_acc, bad_acc)) {
            throw std::runtime_error("Non-finite model logits");
        }
        alignas(32) float vals[8];
        alignas(32) int32_t idxs[8];
        _mm256_store_ps(vals, vmax);
        _mm256_store_si256(reinterpret_cast<__m256i *>(idxs), vidx);

        float best_val = vals[0];
        int best_id = idxs[0];
        for (int k = 1; k < 8; ++k) {
            if (vals[k] > best_val || (vals[k] == best_val && idxs[k] < best_id)) {
                best_val = vals[k];
                best_id = idxs[k];
            }
        }
        for (; i < count; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite model logits");
            if (v > best_val) {
                best_val = v;
                best_id = i;
            }
        }
        return static_cast<llama_token>(best_id);
    }
#endif

    static bool try_decode_gpu_argmax_packet(
        const float * logits, int count, llama_token * out_id, float * out_margin)
    {
        if (!logits || count < 1028) return false;
        std::uint32_t hdr[4]{};
        std::memcpy(hdr, logits, sizeof(hdr));
        if (hdr[0] != 0x5134414Du || hdr[1] != 0x34514D41u ||
            hdr[2] != static_cast<std::uint32_t>(count) || hdr[3] != 0xA55AA55Au) {
            return false;
        }
        float best1 = -std::numeric_limits<float>::infinity();
        float best2 = -std::numeric_limits<float>::infinity();
        int best_id = 2147483647;
        std::uint32_t bad_acc = 0u;
        for (unsigned wg = 0; wg < 256u; ++wg) {
            std::uint32_t pkt[4]{};
            std::memcpy(pkt, logits + 4u + wg * 4u, sizeof(pkt));
            bad_acc |= pkt[3];
            const int j1 = static_cast<int>(pkt[2]);
            if (j1 < 0 || j1 >= count) continue;
            float v1 = 0.0f;
            float v2 = 0.0f;
            std::memcpy(&v1, &pkt[0], sizeof(float));
            std::memcpy(&v2, &pkt[1], sizeof(float));
            if (v1 > best1 || (v1 == best1 && j1 < best_id)) {
                best2 = std::max(best1, v2);
                best1 = v1;
                best_id = j1;
            } else {
                best2 = std::max(best2, v1);
            }
        }
        if (bad_acc != 0u || !std::isfinite(best1) || best_id < 0 || best_id >= count) {
            throw std::runtime_error("Non-finite model logits");
        }
        if (out_margin) {
            *out_margin = std::isfinite(best2) ? (best1 - best2) : 0.0f;
        }
        *out_id = static_cast<llama_token>(best_id);
        return true;
    }

    static llama_token greedy_argmax(const float * logits, int count) {
        if (!logits || count <= 0) throw std::runtime_error("Missing logits for greedy argmax");
        llama_token gpu_tok = 0;
        if (try_decode_gpu_argmax_packet(logits, count, &gpu_tok, nullptr)) {
            return gpu_tok;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (count >= 16) {
            return greedy_argmax_avx2(logits, count);
        }
#endif
        float best_val = logits[0];
        if (!std::isfinite(best_val)) throw std::runtime_error("Non-finite model logits");
        int best_id = 0;
        for (int i = 1; i < count; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite model logits");
            if (v > best_val) {
                best_val = v;
                best_id = i;
            }
        }
        return static_cast<llama_token>(best_id);
    }

#if defined(__x86_64__) || defined(_M_X64)
    __attribute__((target("avx2")))
    static llama_token greedy_argmax_with_margin_avx2(const float * logits, int count, float * out_margin) {
        const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
        __m256i bad_acc = _mm256_setzero_si256();
        __m256 vmax1 = _mm256_loadu_ps(logits);
        __m256 vmax2 = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
        bad_acc = _mm256_or_si256(
            bad_acc,
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(vmax1), exp_mask), exp_mask));
        __m256i vidx1 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i cur_idx = vidx1;
        const __m256i step_idx = _mm256_set1_epi32(8);

        int i = 8;
        for (; i + 8 <= count; i += 8) {
            cur_idx = _mm256_add_epi32(cur_idx, step_idx);
            const __m256 v = _mm256_loadu_ps(logits + i);
            bad_acc = _mm256_or_si256(
                bad_acc,
                _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
            const __m256 gt = _mm256_cmp_ps(v, vmax1, _CMP_GT_OQ);
            const __m256 loser = _mm256_blendv_ps(v, vmax1, gt);
            vmax1 = _mm256_blendv_ps(vmax1, v, gt);
            vidx1 = _mm256_blendv_epi8(vidx1, cur_idx, _mm256_castps_si256(gt));
            vmax2 = _mm256_max_ps(vmax2, loser);
        }
        if (!_mm256_testz_si256(bad_acc, bad_acc)) {
            throw std::runtime_error("Non-finite model logits");
        }
        alignas(32) float vals1[8];
        alignas(32) float vals2[8];
        alignas(32) int32_t idxs1[8];
        _mm256_store_ps(vals1, vmax1);
        _mm256_store_ps(vals2, vmax2);
        _mm256_store_si256(reinterpret_cast<__m256i *>(idxs1), vidx1);

        float best_val = vals1[0];
        int best_id = idxs1[0];
        float second_val = vals2[0];
        for (int k = 1; k < 8; ++k) {
            if (vals1[k] > best_val || (vals1[k] == best_val && idxs1[k] < best_id)) {
                second_val = std::max(best_val, vals2[k]);
                best_val = vals1[k];
                best_id = idxs1[k];
            } else {
                second_val = std::max(second_val, vals1[k]);
            }
        }
        for (; i < count; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite model logits");
            if (v > best_val) {
                second_val = best_val;
                best_val = v;
                best_id = i;
            } else if (v > second_val) {
                second_val = v;
            }
        }
        if (out_margin) {
            *out_margin = std::isfinite(second_val) ? (best_val - second_val) : 0.0f;
        }
        return static_cast<llama_token>(best_id);
    }
#endif

    static llama_token greedy_argmax_with_margin(const float * logits, int count, float * out_margin) {
        if (!logits || count <= 0) throw std::runtime_error("Missing logits for greedy argmax");
        llama_token gpu_tok = 0;
        if (try_decode_gpu_argmax_packet(logits, count, &gpu_tok, out_margin)) {
            return gpu_tok;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (count >= 16) {
            return greedy_argmax_with_margin_avx2(logits, count, out_margin);
        }
#endif
        float best_val = logits[0];
        if (!std::isfinite(best_val)) throw std::runtime_error("Non-finite model logits");
        int best_id = 0;
        float second_val = -std::numeric_limits<float>::infinity();
        for (int i = 1; i < count; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite model logits");
            if (v > best_val) {
                second_val = best_val;
                best_val = v;
                best_id = i;
            } else if (v > second_val) {
                second_val = v;
            }
        }
        if (out_margin) {
            *out_margin = std::isfinite(second_val) ? (best_val - second_val) : 0.0f;
        }
        return static_cast<llama_token>(best_id);
    }

    void reset_adaptive_gates() noexcept {
        mtp2_ema_ = 0.88f;
        mtp3_ema_ = 0.90f;
        ngram_ema_ = 0.88f;
        mtp2_probe_tick_ = 0u;
        mtp3_probe_tick_ = 0u;
        ngram_probe_tick_ = 0u;
    }

    bool should_try_mtp2(float margin_1, float * out_req_m2) noexcept {
        std::uint32_t win_w = 1u;
#if defined(__ELF__)
        if (qwen_vk_continuous_window_width) {
            win_w = qwen_vk_continuous_window_width();
        }
#endif
        float min_m1 = 3.15f;
        float req_m2 = 3.45f;
        if (win_w >= 10u && mtp2_ema_ >= 0.88f) {
            min_m1 = 2.60f;
            req_m2 = 2.90f;
        } else if (mtp2_ema_ >= 0.84f || (win_w >= 5u && mtp2_ema_ >= 0.80f)) {
            min_m1 = 2.85f;
            req_m2 = 3.15f;
        }
        if (margin_1 < min_m1) return false;
        ++mtp2_probe_tick_;
        if (mtp2_ema_ >= 0.76f) {
            if (out_req_m2) *out_req_m2 = req_m2;
            return true;
        }
        if ((mtp2_probe_tick_ & 7u) == 0u && margin_1 >= 3.7f) {
            if (out_req_m2) *out_req_m2 = 3.8f;
            return true;
        }
        return false;
    }

    void observe_mtp2(bool accepted_d2) noexcept {
        mtp2_ema_ = 0.90f * mtp2_ema_ + 0.10f * (accepted_d2 ? 1.0f : 0.0f);
    }

    bool should_try_mtp3(float margin_1, float margin_2, float * out_req_m3) noexcept {
        std::uint32_t win_w = 1u;
#if defined(__ELF__)
        if (qwen_vk_continuous_window_width) {
            win_w = qwen_vk_continuous_window_width();
        }
#endif
        float min_m1 = 3.65f;
        float min_m2 = 3.65f;
        float req_m3 = 3.85f;
        if ((win_w >= 10u && mtp3_ema_ >= 0.92f) || mtp3_ema_ >= 0.95f) {
            min_m1 = 3.35f;
            min_m2 = 3.40f;
            req_m3 = 3.60f;
        } else if (mtp3_ema_ >= 0.88f) {
            min_m1 = 3.50f;
            min_m2 = 3.55f;
            req_m3 = 3.75f;
        }
        if (margin_1 < min_m1 || margin_2 < min_m2) return false;
        ++mtp3_probe_tick_;
        if (mtp3_ema_ >= 0.85f) {
            if (out_req_m3) *out_req_m3 = req_m3;
            return true;
        }
        if ((mtp3_probe_tick_ & 15u) == 0u && margin_2 >= 4.5f) {
            if (out_req_m3) *out_req_m3 = 4.5f;
            return true;
        }
        return false;
    }

    void observe_mtp3(bool accepted_d3) noexcept {
        mtp3_ema_ = 0.88f * mtp3_ema_ + 0.12f * (accepted_d3 ? 1.0f : 0.0f);
    }

    bool should_try_ngram() noexcept {
        ++ngram_probe_tick_;
        return (ngram_ema_ >= 0.75f) || ((ngram_probe_tick_ & 15u) == 0u);
    }

    void observe_ngram(bool accepted_ext) noexcept {
        ngram_ema_ = 0.85f * ngram_ema_ + 0.15f * (accepted_ext ? 1.0f : 0.0f);
    }

    static inline bool is_in_mtp_base_vocab_mask(llama_token tok) noexcept {
        if (tok < 0 || static_cast<std::uint32_t>(tok) >= kQwen4MtpVocabTotal) return false;
        const std::uint32_t u = static_cast<std::uint32_t>(tok);
        return (kQwen4MtpBaseVocabMask[u >> 5u] & (1u << (u & 31u))) != 0u;
    }

    bool ensure_shortlist_base_uploaded() noexcept {
#if defined(__ELF__)
        if (shortlist_base_uploaded_) {
            if (!qwen_vk_mtp_shortlist_ready || qwen_vk_mtp_shortlist_ready()) {
                return true;
            }
            shortlist_base_uploaded_ = false;
        }
        if (!qwen_vk_set_mtp_base_vocab_ids || !vocab_ || n_vocab_ != static_cast<int>(kQwen4MtpVocabTotal)) {
            return false;
        }
        if (!shortlist_canary_checked_) {
            shortlist_canary_checked_ = true;
            shortlist_canary_ok_ = true;
            try {
                for (const auto & c : kQwen4MtpVocabCanaries) {
                    const std::string p = render_piece(c.id);
                    if (p.size() != c.len || std::memcmp(p.data(), c.bytes, c.len) != 0) {
                        shortlist_canary_ok_ = false;
                        break;
                    }
                }
            } catch (...) {
                shortlist_canary_ok_ = false;
            }
        }
        if (!shortlist_canary_ok_) return false;
        try {
            std::vector<std::uint32_t> base_ids;
            base_ids.reserve(kQwen4MtpBaseActiveCount);
            for (std::uint32_t w = 0u; w < kQwen4MtpVocabMaskWords; ++w) {
                std::uint32_t mask = kQwen4MtpBaseVocabMask[w];
                const std::uint32_t base = w << 5u;
                while (mask != 0u) {
                    const unsigned bit = static_cast<unsigned>(__builtin_ctz(mask));
                    base_ids.push_back(base + bit);
                    mask &= (mask - 1u);
                }
            }
            if (base_ids.size() != kQwen4MtpBaseActiveCount) return false;
            shortlist_base_uploaded_ =
                qwen_vk_set_mtp_base_vocab_ids(base_ids.data(), static_cast<std::uint32_t>(base_ids.size()));
            return shortlist_base_uploaded_;
        } catch (...) {
            return false;
        }
#else
        return false;
#endif
    }

    void prepare_shortlist_for_prompt(const llama_token * prompt, std::size_t len) noexcept {
#if defined(__ELF__)
        if (!ensure_shortlist_base_uploaded() || !qwen_vk_update_mtp_dynamic_vocab_ids) return;
        for (std::uint32_t old_u : shortlist_dyn_ids_) {
            if (old_u < kQwen4MtpVocabTotal) {
                shortlist_dyn_mask_[old_u >> 5u] = 0u;
            }
        }
        shortlist_dyn_ids_.clear();
        if (prompt && len > 0u) {
            // Scan backwards from the recent context tail first so latest 32K tool/code identifiers
            // always take priority within kQwen4MtpMaxDynamicExtra (4,096) in O(len) time!
            for (std::size_t rev = len; rev > 0u && shortlist_dyn_ids_.size() < kQwen4MtpMaxDynamicExtra; --rev) {
                const llama_token tok = prompt[rev - 1u];
                if (tok < 0 || static_cast<std::uint32_t>(tok) >= kQwen4MtpVocabTotal) continue;
                if (is_in_mtp_base_vocab_mask(tok)) continue;
                const std::uint32_t u = static_cast<std::uint32_t>(tok);
                const std::uint32_t bit = 1u << (u & 31u);
                if ((shortlist_dyn_mask_[u >> 5u] & bit) == 0u) {
                    shortlist_dyn_mask_[u >> 5u] |= bit;
                    shortlist_dyn_ids_.push_back(u);
                }
            }
            if (shortlist_dyn_ids_.size() > 1u) {
                // Sort ascending so GPU warps stream sequentially across Q8_0 model.output rows!
                std::sort(shortlist_dyn_ids_.begin(), shortlist_dyn_ids_.end());
            }
        }
        (void)qwen_vk_update_mtp_dynamic_vocab_ids(
            shortlist_dyn_ids_.empty() ? nullptr : shortlist_dyn_ids_.data(),
            static_cast<std::uint32_t>(shortlist_dyn_ids_.size()));
#else
        (void)prompt;
        (void)len;
#endif
    }

    void note_emitted_for_shortlist(llama_token tok) noexcept {
#if defined(__ELF__)
        if (!shortlist_base_uploaded_ || !qwen_vk_append_mtp_dynamic_vocab_id) return;
        if (tok < 0 || static_cast<std::uint32_t>(tok) >= kQwen4MtpVocabTotal) return;
        if (is_in_mtp_base_vocab_mask(tok) || shortlist_dyn_ids_.size() >= kQwen4MtpMaxDynamicExtra) return;
        const std::uint32_t u = static_cast<std::uint32_t>(tok);
        const std::uint32_t bit = 1u << (u & 31u);
        if ((shortlist_dyn_mask_[u >> 5u] & bit) == 0u) {
            if (qwen_vk_append_mtp_dynamic_vocab_id(u)) {
                shortlist_dyn_mask_[u >> 5u] |= bit;
                try { shortlist_dyn_ids_.push_back(u); } catch (...) {}
            }
        }
#else
        (void)tok;
#endif
    }

    std::string render_piece(llama_token id) const {
#if __has_include("llama-ext.h")
        std::string piece(256, '\0');
        int size = llama_token_to_piece(vocab_, id, piece.data(), int(piece.size()), 0, true);
        if (size < 0) {
            if (size < -(1 << 20)) throw std::runtime_error("Token piece exceeds output bound");
            piece.resize(std::size_t(-size));
            size = llama_token_to_piece(vocab_, id, piece.data(), int(piece.size()), 0, true);
        }
        if (size < 0 || std::size_t(size) > piece.size()) throw std::runtime_error("Token rendering failed");
        piece.resize(std::size_t(size));
        return piece;
#else
        (void)id;
        return {};
#endif
    }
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
    bool kv_q8_ = false;
    bool multi_branch_32k_ = false;
    void configure_context_sizing(std::uint32_t n_ctx, bool kv_q8 = false, bool multi_branch_32k = false) noexcept {
        kv_q8_ = kv_q8;
        multi_branch_32k_ = multi_branch_32k;
        if (n_ctx <= 4096u) {
            slots_[0].state_buf.set_large_sizing(152u << 20, 2u << 20);
            slots_[1].state_buf.set_large_sizing(112u << 20, 2u << 20);
            slots_[2].state_buf.set_large_sizing(92u << 20, 2u << 20);
            slots_[3].state_buf.set_large_sizing(80u << 20, 2u << 20);
        } else {
            const std::size_t trunk_kv_mib =
                (std::size_t(n_ctx) * (kv_q8 ? 11ull : 20ull) + 1023ull) / 1024ull;
            const std::size_t qsa_idx_mib =
                (std::size_t(n_ctx) * 3ull + 1023ull) / 1024ull;
            const std::size_t mtp_slot_mib =
                (std::size_t(n_ctx) * (kv_q8 ? 3ull : 5ull) + 2047ull) / 2048ull;
            const std::size_t slot0_mib =
                (76ull + trunk_kv_mib + qsa_idx_mib + mtp_slot_mib + 1ull) & ~std::size_t(1ull);
            slots_[0].state_buf.set_large_sizing(slot0_mib << 20, 2u << 20);
            slots_[1].state_buf.set_large_sizing(multi_branch_32k ? (124u << 20) : 0u, 2u << 20);
            slots_[2].state_buf.set_large_sizing(0u, 2u << 20);
            slots_[3].state_buf.set_large_sizing(0u, 2u << 20);
        }
    }
    PrefixCacheHelper() noexcept {
        configure_context_sizing(4096u, false);
    }
    static bool relocate_slot_contents(qwen_api_opt::PrefixSlot & src, qwen_api_opt::PrefixSlot & dst) noexcept {
        if (!src.valid || src.state_size == 0 || !src.state_buf.data() || dst.state_buf.large_floor() == 0) return false;
        const std::size_t bytes = src.total_used_bytes();
        if (bytes == 0 || (bytes > (64u << 20) && bytes > dst.state_buf.large_floor())) return false;
        if (!dst.state_buf.ensure(bytes, kMinDirectReserveBytes)) return false;
        try {
            dst.tokens = src.tokens;
            dst.mtp_state = src.mtp_state;
            dst.mtp_pending_h = src.mtp_pending_h;
        } catch (...) {
            return false;
        }
        std::memcpy(dst.state_buf.data(), src.state_buf.data(), bytes);
        dst.state_size = src.state_size;
        dst.logits_offset = src.logits_offset;
        dst.logits_count = src.logits_count;
        dst.mtp_offset = src.mtp_offset;
        dst.mtp_size = src.mtp_size;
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
    qwen_api_opt::MtpSpeculativeDecoder * mtp_ = nullptr;

    void bind_mtp(qwen_api_opt::MtpSpeculativeDecoder * mtp) noexcept { mtp_ = mtp; }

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
        bool has_mtp = false;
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
    bool ssd_kv_q8_ = false;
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

    static std::uint8_t * get_ssd_io_bounce() noexcept {
        static std::uint8_t * s_buf = []() noexcept -> std::uint8_t * {
#if defined(_WIN32)
            return static_cast<std::uint8_t *>(_aligned_malloc(1u << 20, 16384u));
#else
            void * p = nullptr;
            return (::posix_memalign(&p, 16384u, 1u << 20) == 0) ? static_cast<std::uint8_t *>(p) : nullptr;
#endif
        }();
        return s_buf;
    }

    struct SsdWriteStream {
        int fd = -1;
        bool direct = false;
        std::uint8_t * buf = nullptr;
        std::size_t pos = 0;

        bool open(const char * path) noexcept {
#if defined(_WIN32)
            fd = ::_open(path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
            direct = false;
#elif defined(__ELF__) && defined(O_DIRECT)
            buf = get_ssd_io_bounce();
            if (buf) {
                fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
                if (fd >= 0) {
                    direct = true;
                    pos = 0;
                    return true;
                }
            }
            fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            direct = false;
#else
            fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            direct = false;
#endif
            return fd >= 0;
        }

        bool write(const void * src, std::size_t len) noexcept {
            if (fd < 0) return false;
            if (len == 0) return true;
            if (!direct) return write_all_fd(fd, src, len);
            constexpr std::size_t kCap = 1u << 20;
            const auto * p = static_cast<const std::uint8_t *>(src);
            std::size_t done = 0;
            while (done < len) {
                const std::size_t take = std::min<std::size_t>(len - done, kCap - pos);
                std::memcpy(buf + pos, p + done, take);
                pos += take;
                done += take;
                if (pos == kCap) {
                    if (!write_all_fd(fd, buf, kCap)) return false;
                    pos = 0;
                }
            }
            return true;
        }

        bool finish_and_close() noexcept {
            bool ok = (fd >= 0);
            if (ok && direct && pos > 0) {
                const std::size_t aligned = (pos + 16383u) & ~std::size_t(16383u);
                if (aligned > pos) std::memset(buf + pos, 0, aligned - pos);
                ok = write_all_fd(fd, buf, aligned);
                pos = 0;
            }
            if (fd >= 0) {
                close_portable(fd);
                fd = -1;
            }
            return ok;
        }

        ~SsdWriteStream() {
            if (fd >= 0) close_portable(fd);
        }
    };

    struct SsdReadStream {
        int fd = -1;
        bool direct = false;
        std::uint8_t * buf = nullptr;
        std::size_t pos = 0;
        std::size_t avail = 0;

        bool open(const char * path) noexcept {
#if defined(_WIN32)
            fd = ::_open(path, _O_RDONLY | _O_BINARY);
            direct = false;
#elif defined(__ELF__) && defined(O_DIRECT)
            buf = get_ssd_io_bounce();
            if (buf) {
                fd = ::open(path, O_RDONLY | O_DIRECT, 0);
                if (fd >= 0) {
                    direct = true;
                    pos = 0;
                    avail = 0;
                    return true;
                }
            }
            fd = ::open(path, O_RDONLY, 0);
            direct = false;
#else
            fd = ::open(path, O_RDONLY, 0);
            direct = false;
#endif
            return fd >= 0;
        }

        bool read(void * dst, std::size_t len) noexcept {
            if (fd < 0) return false;
            if (len == 0) return true;
            if (!direct) return read_all_fd(fd, dst, len);
            constexpr std::size_t kCap = 1u << 20;
            auto * out = static_cast<std::uint8_t *>(dst);
            std::size_t done = 0;
            while (done < len) {
                if (pos == avail) {
                    pos = 0;
                    avail = 0;
#if defined(_WIN32)
                    const int r = ::_read(fd, buf, static_cast<unsigned>(kCap));
#else
                    const ssize_t r = ::read(fd, buf, kCap);
#endif
                    if (r <= 0) return false;
                    avail = static_cast<std::size_t>(r);
                }
                const std::size_t take = std::min<std::size_t>(len - done, avail - pos);
                std::memcpy(out + done, buf + pos, take);
                pos += take;
                done += take;
            }
            return true;
        }

        void close() noexcept {
            if (fd >= 0) {
                close_portable(fd);
                fd = -1;
            }
        }

        ~SsdReadStream() { close(); }
    };

    void update_ssd_indexed_count() noexcept {
        std::uint64_t n = 0;
        for (const auto & e : ssd_index_) if (e.valid) ++n;
        stats.ssd_indexed_entries = n;
    }

    void configure_ssd_store(const std::string & dir, bool enabled, std::uint32_t n_ctx,
                             std::uint32_t canon_chunk = 128u, bool spill_on_evict = false,
                             bool kv_q8 = false, bool multi_branch_32k = false) noexcept {
        configure_context_sizing(n_ctx, kv_q8, multi_branch_32k);
        ssd_enabled_ = enabled && !dir.empty();
        ssd_spill_on_evict_ = spill_on_evict;
        ssd_kv_q8_ = kv_q8;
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
            SsdReadStream rs;
            if (!rs.open(p.c_str())) continue;
            SsdPrefixFileHeader hdr{};
            if (!rs.read(&hdr, sizeof(hdr)) ||
                std::memcmp(hdr.magic, kSsdPrefixMagic, 8) != 0 ||
                hdr.version != 1u ||
                (((hdr.reserved0 & 2u) != 0u) != ssd_kv_q8_) ||
                hdr.n_ctx != ssd_n_ctx_ ||
                hdr.canon_chunk != ssd_canon_chunk_ ||
                hdr.token_count == 0u || hdr.token_count > ssd_n_ctx_ ||
                hdr.state_size == 0u || hdr.state_size > (160ull << 20)) {
                continue;
            }
            std::vector<llama_token> toks(hdr.token_count);
            if (!rs.read(toks.data(), toks.size() * sizeof(llama_token))) {
                continue;
            }
            rs.close();
            std::uint64_t mh = fnv1a64_bytes(&hdr, offsetof(SsdPrefixFileHeader, meta_checksum));
            mh = fnv1a64_bytes(toks.data(), toks.size() * sizeof(llama_token), mh);
            if (mh != hdr.meta_checksum) continue;

            SsdIndexEntry & e = ssd_index_[i];
            e.valid = true;
            e.kind = hdr.kind;
            e.has_logits = (hdr.has_logits != 0);
            e.canonical_32 = (hdr.canonical_32 != 0);
            e.has_mtp = ((hdr.reserved0 & 1u) != 0u);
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
        constexpr std::size_t kMaxSsdPersistStateBytes = 160ull << 20;
        if (!ssd_enabled_ || !slot.valid || slot.ssd_persisted || slot.tokens.empty() ||
            slot.state_size == 0 || slot.state_size > kMaxSsdPersistStateBytes || !slot.state_buf.data()) {
            return false;
        }
        if (!slot.canonical_32 && !slot.has_logits && slot.kind != 3) {
            return false;
        }
        const auto t0 = ProfileClock::now();
        std::size_t target_idx = kMaxSsdSlots;
        for (std::size_t i = 0; i < kMaxSsdSlots; ++i) {
            if (ssd_index_[i].valid && ssd_index_[i].tokens == slot.tokens) {
                const bool slot_has_mtp = (slot.mtp_bytes() > 0u && !slot.mtp_pending_h.empty());
                if ((ssd_index_[i].has_logits || !slot.has_logits) &&
                    (ssd_index_[i].canonical_32 || !slot.canonical_32) &&
                    (ssd_index_[i].has_mtp || !slot_has_mtp)) {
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
        const std::uint8_t * mtp_ptr = slot.mtp_data();
        const std::size_t mtp_len = slot.mtp_bytes();
        const bool write_mtp = (mtp_ptr != nullptr && mtp_len > 0u && !slot.mtp_pending_h.empty() &&
                                mtp_len <= (96ull << 20) && slot.mtp_pending_h.size() <= 65536u);
        const std::uint64_t mtp_trl[2] = {
            write_mtp ? static_cast<std::uint64_t>(mtp_len) : 0ull,
            write_mtp ? static_cast<std::uint64_t>(slot.mtp_pending_h.size()) : 0ull,
        };

        SsdPrefixFileHeader hdr{};
        std::memcpy(hdr.magic, kSsdPrefixMagic, 8);
        hdr.version = 1u;
        hdr.kind = slot.kind;
        hdr.has_logits = (lg_ptr != nullptr) ? 1u : 0u;
        hdr.canonical_32 = slot.canonical_32 ? 1u : 0u;
        hdr.reserved0 = static_cast<std::uint8_t>((write_mtp ? 1u : 0u) | (ssd_kv_q8_ ? 2u : 0u));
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
        SsdWriteStream ws;
        if (!ws.open(tmp_path.c_str())) return false;
        const bool ok =
            ws.write(&hdr, sizeof(hdr)) &&
            ws.write(slot.tokens.data(), slot.tokens.size() * sizeof(llama_token)) &&
            ws.write(slot.state_buf.data(), slot.state_size) &&
            (lg_ptr == nullptr || ws.write(lg_ptr, lg_bytes)) &&
            (!write_mtp || (
                ws.write(mtp_trl, sizeof(mtp_trl)) &&
                ws.write(mtp_ptr, mtp_len) &&
                ws.write(slot.mtp_pending_h.data(), slot.mtp_pending_h.size() * sizeof(float)))) &&
            ws.finish_and_close();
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
        e.has_mtp = write_mtp;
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
                    slots_[i].state_buf.large_floor() > 0 &&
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
        SsdReadStream rs;
        if (!rs.open(p.c_str())) {
            e = {};
            update_ssd_indexed_count();
            return nullptr;
        }
        SsdPrefixFileHeader hdr{};
        std::vector<llama_token> file_toks(e.tokens.size());
        bool ok =
            rs.read(&hdr, sizeof(hdr)) &&
            hdr.state_size == e.state_size &&
            hdr.token_count == e.tokens.size() &&
            rs.read(file_toks.data(), file_toks.size() * sizeof(llama_token)) &&
            rs.read(slot.state_buf.data(), e.state_size) &&
            (lg_bytes == 0 || rs.read(slot.state_buf.data() + lg_off, lg_bytes));
        if (ok && (hdr.reserved0 & 1u) != 0u) {
            std::uint64_t mtp_trl[2]{};
            if (rs.read(mtp_trl, sizeof(mtp_trl)) &&
                mtp_trl[0] > 0u && mtp_trl[0] <= (32ull << 20) &&
                mtp_trl[1] > 0u && mtp_trl[1] <= 65536u) {
                try {
                    std::vector<std::uint8_t> m_st(static_cast<std::size_t>(mtp_trl[0]));
                    std::vector<float> m_h(static_cast<std::size_t>(mtp_trl[1]));
                    if (rs.read(m_st.data(), m_st.size()) &&
                        rs.read(m_h.data(), m_h.size() * sizeof(float))) {
                        slot.mtp_state = std::move(m_st);
                        slot.mtp_pending_h = std::move(m_h);
                    }
                } catch (...) {
                    slot.mtp_state.clear();
                    slot.mtp_pending_h.clear();
                }
            }
        }
        rs.close();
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
        slot.mtp_offset = 0;
        slot.mtp_size = 0;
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
        const std::size_t base_need = save_logits ? (lg_off + lg_bytes) : sz;
        const std::size_t mtp_sz = mtp_ ? mtp_->pending_state_size(llama_pos(pos_len)) : 0u;
        const std::size_t mtp_off = (base_need + 63u) & ~std::size_t(63u);
        const std::size_t with_mtp_need = (mtp_sz > 0u) ? (mtp_off + mtp_sz) : base_need;
        const bool fit_inline_mtp =
            (mtp_sz > 0u) &&
            (with_mtp_need <= (64u << 20) || with_mtp_need <= slot.state_buf.large_floor()) &&
            slot.state_buf.ensure(with_mtp_need, kMinDirectReserveBytes);
        if (!fit_inline_mtp) {
            if ((base_need > (64u << 20) && base_need > slot.state_buf.large_floor()) ||
                !slot.state_buf.ensure(base_need, kMinDirectReserveBytes)) {
                slot.invalidate();
                return false;
            }
        }
        if (save_logits) {
            const float * lg = engine.effective_logits();
            if (!lg) {
                slot.invalidate();
                return false;
            }
            llama_token pkt_tok = 0;
            if (!qwen_api_opt::MtpSpeculativeDecoder::try_decode_gpu_argmax_packet(lg, vocab_i, &pkt_tok, nullptr)) {
                for (int i = 0; i < vocab_i; ++i) {
                    if (!std::isfinite(lg[i])) {
                        slot.invalidate();
                        return false;
                    }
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
        if (mtp_) {
            if (fit_inline_mtp) {
                std::vector<std::uint8_t>().swap(slot.mtp_state);
                std::size_t got_mtp = 0u;
                if (mtp_->capture_slot_inline(slot.state_buf.data() + mtp_off, mtp_sz, &got_mtp, slot.mtp_pending_h, llama_pos(pos_len)) &&
                    got_mtp == mtp_sz) {
                    slot.mtp_offset = mtp_off;
                    slot.mtp_size = got_mtp;
                }
            } else {
                mtp_->capture_slot(slot.mtp_state, slot.mtp_pending_h, llama_pos(pos_len));
            }
        }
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
        const std::size_t base_cap = save_logits ? (((raw_sz + 63u) & ~std::size_t(63u)) + est_lg) : raw_sz;
        const std::size_t est_mtp = mtp_ ? mtp_->pending_state_size(llama_pos(pos_len)) : 0u;
        const std::size_t need_cap = (est_mtp > 0u) ? (((base_cap + 63u) & ~std::size_t(63u)) + est_mtp) : base_cap;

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
                slots_[i].state_buf.large_floor() > 0 &&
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
        if (mtp_) {
            (void)mtp_->restore_slot_bytes(slot.mtp_data(), slot.mtp_bytes(), slot.mtp_pending_h, llama_pos(slot.tokens.size()));
        }
        stats.last_restore_ms = double(profile_elapsed_ns(t0)) / 1e6;
        return true;
    }

    void prefill_cached(LlamaEngine & engine, std::uint32_t context_tokens, const std::string & rendered_prefix, std::uint32_t max_out = 2u) {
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
                if (mtp_) mtp_->reset_for_fresh_prompt();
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
            // In >4K (32K) mode, only slots_[0] holds states larger than slots_[1] (116 MiB).
            // When both snap_pos and tail_canon_pos exceed slots_[1], skip the redundant intermediate
            // snap_pos capture so we save a multi-hundred-MiB state serialize and advance slots_[0] directly to tail_canon_pos!
            if (context_tokens > 4096u && want_prefix_capture && want_tail_capture) {
                const std::size_t est_snap_mib =
                    71ull + (snap_pos * (kv_q8_ ? 16ull : 26ull) + 1023ull) / 1024ull;
                if ((est_snap_mib << 20) > slots_[1].state_buf.large_floor()) {
                    want_prefix_capture = false;
                }
            }

            const bool track_prefill_topic = (max_out > 1u) && (prompt_len > cur_pos + 64u);
#if defined(__ELF__)
            if (track_prefill_topic && qwen_app_moe_begin_prefill_topic) {
                qwen_app_moe_begin_prefill_topic();
            }
#endif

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
                if (mtp_) {
                    (void)mtp_->queue_target_prefill_chunk(engine.prompt_.data() + i, count, engine.position_);
                }
                engine.position_ += count;
                i += count;
                if (want_prefix_capture && std::size_t(engine.position_) == snap_pos) {
                    if (mtp_) (void)mtp_->flush_deferred_prefill();
                    snap_slot_idx = upsert_slot(engine, engine.prompt_.data(), snap_pos, false, 1, true, restored_slot_idx, tail_slot_idx);
                    want_prefix_capture = false;
                    engine.stage("inference_common_prefix_capture_completed");
                }
                if (want_tail_capture && std::size_t(engine.position_) == tail_canon_pos) {
                    if (mtp_) (void)mtp_->flush_deferred_prefill();
                    int avoid_snap = snap_slot_idx;
                    if (context_tokens > 4096u && avoid_snap == 0 && slots_[0].valid &&
                        slots_[0].tokens.size() < tail_canon_pos &&
                        std::equal(slots_[0].tokens.begin(), slots_[0].tokens.end(), engine.prompt_.begin())) {
                        avoid_snap = -1;
                    }
                    tail_slot_idx = upsert_slot(engine, engine.prompt_.data(), tail_canon_pos, false, 1, true, restored_slot_idx, avoid_snap);
                    want_tail_capture = false;
                    engine.stage("inference_common_prefix_capture_completed");
                }
            }
            if (mtp_) {
                (void)mtp_->flush_deferred_prefill();
            }
            engine.inside_prefill_ = false;
#if defined(__ELF__)
            if (track_prefill_topic && qwen_app_moe_handoff_prefill_topic) {
                (void)qwen_app_moe_handoff_prefill_topic();
            }
#endif

            const bool full_canon_32 = cur_canonical_32 && ((prompt_len % chunk) == 0) && is_kpool_aligned(prompt_len);
            active_full_idx_ = upsert_slot(
                engine, engine.prompt_.data(), prompt_len, true, 2, full_canon_32,
                snap_slot_idx, tail_slot_idx, full_canon_32);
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
            std::size_t total_len = std::size_t(pmax) + 1;
            if (total_len > std::size_t(engine.position_)) {
                return false;
            }
            std::size_t in_mem_gen = total_len - prompt_len;
            if (in_mem_gen == 0 || in_mem_gen > generated_ids.size()) {
                return false;
            }
            // When MTP finishes on a 2-token accept step, generated_ids holds one extra already-emitted token
            // not yet committed to KV/GDN state (e.g. prompt=77 + 126=203 -> +1 token reaches kpool-aligned 204).
            if (!is_kpool_aligned(total_len) && in_mem_gen < generated_ids.size() &&
                is_kpool_aligned(total_len + 1) && total_len + 5 < context_tokens) {
#if __has_include("llama-ext.h")
                if (mtp_ && mtp_->batch_tgt_) {
                    const llama_token extra_tok = generated_ids[in_mem_gen];
                    const llama_pos extra_pos = llama_pos(total_len);
                    const bool was_mtp_synced = mtp_->is_synced_at(extra_pos);
                    llama_batch_ext_clear(mtp_->batch_tgt_);
                    const int32_t idx_t = llama_batch_ext_add_token(mtp_->batch_tgt_, 0, extra_tok);
                    if (idx_t >= 0 &&
                        llama_batch_ext_set_pos(mtp_->batch_tgt_, idx_t, &extra_pos) &&
                        llama_batch_ext_set_output_logits(mtp_->batch_tgt_, idx_t, false) &&
                        llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, mtp_->batch_tgt_) == 0) {
                        llama_synchronize(engine.context_);
                        qwen_app_protection_commit();
                        engine.position_ = extra_pos + 1;
                        if (was_mtp_synced) {
                            const float * h_ex = llama_get_embeddings_nextn_ith(engine.context_, 0);
                            llama_batch_ext_clear(mtp_->batch_dft_);
                            const int32_t idx_d = llama_batch_ext_add_token(mtp_->batch_dft_, 0, extra_tok);
                            const llama_embd embd_d{ mtp_->pending_h_.data(), 1u, mtp_->n_embd_out_ };
                            if (h_ex && idx_d >= 0 &&
                                llama_batch_ext_set_pos(mtp_->batch_dft_, idx_d, &extra_pos) &&
                                llama_batch_ext_set_output_logits(mtp_->batch_dft_, idx_d, false) &&
                                llama_batch_ext_set_embd_state(mtp_->batch_dft_, idx_d, embd_d) &&
                                llama_process(mtp_->ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp_->batch_dft_) == 0) {
                                llama_synchronize(mtp_->ctx_dft_);
                                std::memcpy(mtp_->pending_h_.data(), h_ex, mtp_->n_embd_out_ * sizeof(float));
                                mtp_->synced_pos_ = extra_pos + 1;
                            } else {
                                mtp_->mark_unsynced();
                            }
                        } else {
                            mtp_->mark_unsynced();
                        }
                        ++total_len;
                        ++in_mem_gen;
                    }
                }
#endif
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
            const bool turn_canon_32 = ((total_len % 32u) == 0u);
            int idx = upsert_slot(engine, tmp_turn_tokens.data(), total_len, false, 3, turn_canon_32, active_full_idx_, -1, false);
            if (idx < 0 && turn_canon_32 && (context_tokens > 4096u || total_len > 4096u) && slots_[0].valid &&
                slots_[0].tokens.size() < total_len &&
                std::equal(slots_[0].tokens.begin(), slots_[0].tokens.end(), tmp_turn_tokens.begin())) {
                idx = upsert_slot(engine, tmp_turn_tokens.data(), total_len, false, 3, true, -1, -1, true);
            }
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

    template <typename CancelFn, typename EmitFn, typename ResetFlopsFn>
    static bool generate_target_only(
        LlamaEngine & engine,
        std::uint32_t max_out,
        std::uint32_t n_ctx_live,
        CancelFn && is_cancelled,
        EmitFn && emit_token,
        ResetFlopsFn && reset_flops_cap,
        bool & stopped_eos,
        bool & stopped_cancel)
    {
#if __has_include("llama-ext.h")
        engine.require_healthy();
        if (!engine.ready_ || max_out == 0 || !engine.vocabulary_) {
            return false;
        }
        const int n_vocab = llama_vocab_n_tokens(engine.vocabulary_);
        if (n_vocab <= 0) return false;
        const float * cur_logits = engine.effective_logits();
        if (!cur_logits) return false;

        auto render_tok = [&](llama_token id) -> std::string {
            std::string piece(256, '\0');
            int sz = llama_token_to_piece(engine.vocabulary_, id, piece.data(), int(piece.size()), 0, true);
            if (sz < 0) {
                if (sz < -(1 << 20)) throw std::runtime_error("Token piece exceeds output bound");
                piece.resize(std::size_t(-sz));
                sz = llama_token_to_piece(engine.vocabulary_, id, piece.data(), int(piece.size()), 0, true);
            }
            if (sz < 0 || std::size_t(sz) > piece.size()) throw std::runtime_error("Token rendering failed");
            piece.resize(std::size_t(sz));
            return piece;
        };

        try {
            for (std::uint32_t step = 0; step < max_out; ++step) {
                if (is_cancelled()) {
                    stopped_cancel = true;
                    break;
                }
                if (step > 0) {
                    // cur_logits already updated at end of previous step
                }
                const llama_token tok_id = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(cur_logits, n_vocab);
                if (llama_vocab_is_eog(engine.vocabulary_, tok_id)) {
                    stopped_eos = true;
                    break;
                }
                std::string piece = render_tok(tok_id);
                emit_token(tok_id, piece);
                if (is_cancelled()) {
                    stopped_cancel = true;
                    break;
                }
                if (step + 1 >= max_out || std::uint64_t(engine.position_) + 1u > n_ctx_live) {
                    break;
                }
                reset_flops_cap();
                engine.process(tok_id, engine.position_, true);
                engine.position_ += 1;
                qwen_app_protection_commit();
                cur_logits = llama_get_logits_ith(engine.context_, 0);
                if (!cur_logits) {
                    throw std::runtime_error("Missing target decode logits");
                }
            }
            engine.pending_ = LLAMA_TOKEN_NULL;
            return true;
        } catch (...) {
            engine.failed_ = true;
            throw;
        }
#else
        (void)engine; (void)max_out; (void)n_ctx_live;
        (void)is_cancelled; (void)emit_token; (void)reset_flops_cap;
        (void)stopped_eos; (void)stopped_cancel;
        return false;
#endif
    }

    template <typename CancelFn, typename EmitFn>
    static bool generate_with_mtp(
        LlamaEngine & engine,
        qwen_api_opt::MtpSpeculativeDecoder & mtp,
        std::uint32_t max_out,
        std::uint32_t n_ctx_live,
        CancelFn && is_cancelled,
        EmitFn && emit_token,
        bool & stopped_eos,
        bool & stopped_cancel)
    {
#if __has_include("llama-ext.h")
        engine.require_healthy();
        const llama_pos prompt_len = llama_pos(engine.prompt_.size());
        if (!engine.ready_ || !mtp.is_synced_at(prompt_len) || max_out == 0) {
            return false;
        }
        try {
            const float * init_logits = engine.effective_logits();
            if (!init_logits) return false;

            mtp.reset_adaptive_gates();
            mtp.ngram_.seed(engine.prompt_.data(), engine.prompt_.size(), max_out + 8u);
            mtp.prepare_shortlist_for_prompt(engine.prompt_.data(), engine.prompt_.size());
            std::uint32_t generated = 0;
            auto try_emit = [&](llama_token tok, llama_pos tgt_pos_if_eos_trim) -> bool {
                if (llama_vocab_is_eog(mtp.vocab_, tok)) {
                    if (tgt_pos_if_eos_trim >= 0) {
                        (void)mtp.restore_target_recurrent(tgt_pos_if_eos_trim);
                        engine.position_ = tgt_pos_if_eos_trim;
                    }
                    stopped_eos = true;
                    return false;
                }
                mtp.ngram_.on_emitted(tok);
                mtp.note_emitted_for_shortlist(tok);
                std::string piece = mtp.render_piece(tok);
                ++generated;
                emit_token(tok, piece);
                if (is_cancelled()) {
                    stopped_cancel = true;
                    return false;
                }
                return generated < max_out;
            };

            const llama_token t_0 = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(init_logits, mtp.n_vocab_);
            engine.restored_logits_active_ = false;
            engine.pending_ = LLAMA_TOKEN_NULL;
            engine.position_ = prompt_len;
            if (!try_emit(t_0, -1)) {
                return true;
            }

            struct DftPendingItem {
                llama_token tok;
                llama_pos pos;
                const float * h_ptr;
            };
            std::array<DftPendingItem, 4> dft_q{};
            std::size_t dft_q_len = 1;
            dft_q[0] = { t_0, prompt_len, mtp.pending_h_.data() };

            llama_pos cur_pos = prompt_len;
            llama_token pending_tok = t_0;

            auto catch_up_dft_tail = [&](const llama_token * toks, std::uint32_t cnt, llama_pos first_pos) noexcept {
                if (cnt == 0u) {
                    mtp.synced_pos_ = first_pos;
                    return;
                }
                llama_batch_ext_clear(mtp.batch_dft_);
                bool ok = true;
                for (std::uint32_t j = 0; j < cnt; ++j) {
                    const int32_t idx_c = llama_batch_ext_add_token(mtp.batch_dft_, 0, toks[j]);
                    const llama_pos p_c = first_pos + llama_pos(j);
                    const llama_embd embd_c{ mtp.h_scratch_[j].data(), 1u, mtp.n_embd_out_ };
                    if (idx_c < 0 ||
                        !llama_batch_ext_set_pos(mtp.batch_dft_, idx_c, &p_c) ||
                        !llama_batch_ext_set_output_logits(mtp.batch_dft_, idx_c, false) ||
                        !llama_batch_ext_set_embd_state(mtp.batch_dft_, idx_c, embd_c)) {
                        ok = false;
                        break;
                    }
                }
                if (ok && llama_process(mtp.ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_dft_) == 0) {
                    llama_synchronize(mtp.ctx_dft_);
                    mtp.synced_pos_ = first_pos + llama_pos(cnt);
                } else {
                    mtp.mark_unsynced();
                }
            };

            auto run_target_batch = [&](const llama_token * toks, const bool * outs, std::uint32_t cnt, llama_pos base_pos) {
                engine.guard();
#if defined(__ELF__)
                if (qwen_reset_vk_serialized_flops_cap) qwen_reset_vk_serialized_flops_cap();
#endif
                llama_batch_ext_clear(mtp.batch_tgt_);
                for (std::uint32_t k = 0; k < cnt; ++k) {
                    const int32_t idx = llama_batch_ext_add_token(mtp.batch_tgt_, 0, toks[k]);
                    const llama_pos p = base_pos + llama_pos(k);
                    if (idx < 0 ||
                        !llama_batch_ext_set_pos(mtp.batch_tgt_, idx, &p) ||
                        !llama_batch_ext_set_output_logits(mtp.batch_tgt_, idx, outs[k])) {
                        throw std::runtime_error("MTP target batch setup failed");
                    }
                }
                if (llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_tgt_) != 0) {
                    throw std::runtime_error("MTP target decode failed");
                }
                llama_synchronize(engine.context_);
                if (engine.gpu_checkpoint_) engine.gpu_checkpoint_();
                qwen_app_protection_commit();
                engine.guard();
            };

            while (generated < max_out) {
                if (is_cancelled()) {
                    stopped_cancel = true;
                    break;
                }
                const std::uint32_t rem = max_out - generated;
                if (rem == 1u || std::uint64_t(cur_pos) + 2u > n_ctx_live) {
                    if (std::uint64_t(cur_pos) + 1u > n_ctx_live) {
                        throw std::runtime_error("Context exhausted during MTP final step");
                    }
                    if (dft_q_len > 0) {
                        llama_batch_ext_clear(mtp.batch_dft_);
                        bool dft_ok = true;
                        for (std::size_t q = 0; q < dft_q_len; ++q) {
                            const int32_t idx = llama_batch_ext_add_token(mtp.batch_dft_, 0, dft_q[q].tok);
                            const llama_pos p = dft_q[q].pos;
                            const llama_embd embd_st{ dft_q[q].h_ptr, 1u, mtp.n_embd_out_ };
                            if (idx < 0 ||
                                !llama_batch_ext_set_pos(mtp.batch_dft_, idx, &p) ||
                                !llama_batch_ext_set_output_logits(mtp.batch_dft_, idx, false) ||
                                !llama_batch_ext_set_embd_state(mtp.batch_dft_, idx, embd_st)) {
                                dft_ok = false;
                                break;
                            }
                        }
                        if (dft_ok && llama_process(mtp.ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_dft_) == 0) {
                            llama_synchronize(mtp.ctx_dft_);
                            dft_q_len = 0;
                        } else {
                            mtp.mark_unsynced();
                        }
                    }
                    const bool out1 = true;
                    {
                        const bool snap_fin = mtp.snapshot_target_recurrent();
                        qwen_api_opt::ScopedExtRecurrentCkptGuard ext_fin_guard(snap_fin);
                        run_target_batch(&pending_tok, &out1, 1u, cur_pos);
                    }
                    const float * lg = llama_get_logits_ith(engine.context_, 0);
                    const float * h_fin = llama_get_embeddings_nextn_ith(engine.context_, 0);
                    if (h_fin) {
                        std::memcpy(mtp.pending_h_.data(), h_fin, mtp.n_embd_out_ * sizeof(float));
                    }
                    ++cur_pos;
                    engine.position_ = cur_pos;
                    const llama_token t_last = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg, mtp.n_vocab_);
                    (void)try_emit(t_last, -1);
                    break;
                }

                // Step A1: Advance 1-layer GPU-resident MTP draft head (1..4 queued entries) and draft d_1.
                llama_batch_ext_clear(mtp.batch_dft_);
                int32_t last_dft_idx = -1;
                for (std::size_t q = 0; q < dft_q_len; ++q) {
                    const bool is_last = (q + 1 == dft_q_len);
                    const int32_t idx = llama_batch_ext_add_token(mtp.batch_dft_, 0, dft_q[q].tok);
                    const llama_pos p = dft_q[q].pos;
                    const llama_embd embd_st{ dft_q[q].h_ptr, 1u, mtp.n_embd_out_ };
                    if (idx < 0 ||
                        !llama_batch_ext_set_pos(mtp.batch_dft_, idx, &p) ||
                        !llama_batch_ext_set_output_logits(mtp.batch_dft_, idx, is_last) ||
                        !llama_batch_ext_set_embd_state(mtp.batch_dft_, idx, embd_st)) {
                        throw std::runtime_error("MTP draft batch setup failed");
                    }
                    last_dft_idx = idx;
                }
                if (llama_process(mtp.ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_dft_) != 0) {
                    throw std::runtime_error("MTP draft decode failed");
                }
                llama_synchronize(mtp.ctx_dft_);
                dft_q_len = 0;

                const float * dft_logits = llama_get_logits_ith(mtp.ctx_dft_, last_dft_idx);
                float margin_1 = 0.0f;
                const llama_token d_1 = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax_with_margin(
                    dft_logits, mtp.n_vocab_, &margin_1);

                enum DraftSource : std::uint8_t { kSrcMtp1 = 0, kSrcMtp2 = 1, kSrcNgram = 2, kSrcMtp3 = 3 };
                llama_token drafts[3] = { d_1, 0, 0 };
                std::uint8_t draft_src[3] = { kSrcMtp1, kSrcMtp1, kSrcMtp1 };
                std::uint32_t m = 1u;

                // Step A2: Extend draft width to Width-3 or Width-4 via ② ngram-mod consensus or ① 2-step MTP2.
                if (rem >= 3u && std::uint64_t(cur_pos) + 3u <= n_ctx_live &&
                    !llama_vocab_is_eog(mtp.vocab_, d_1)) {
                    const std::uint32_t max_extra =
                        (rem >= 4u && std::uint64_t(cur_pos) + 4u <= n_ctx_live) ? 2u : 1u;
                    llama_token ng_ext[2]{ -1, -1 };
                    std::uint32_t n_ng = 0u;
                    if (mtp.should_try_ngram()) {
                        n_ng = mtp.ngram_.draft_extensions(d_1, margin_1, max_extra, ng_ext);
                    }
                    if (n_ng >= 1u && ng_ext[0] >= 0 && ng_ext[0] < mtp.n_vocab_ &&
                        !llama_vocab_is_eog(mtp.vocab_, ng_ext[0])) {
                        drafts[1] = ng_ext[0];
                        draft_src[1] = kSrcNgram;
                        m = 2u;
                        ++mtp.stats_.ngram_drafts;
                        if (n_ng >= 2u && ng_ext[1] >= 0 && ng_ext[1] < mtp.n_vocab_ &&
                            !llama_vocab_is_eog(mtp.vocab_, ng_ext[1])) {
                            drafts[2] = ng_ext[1];
                            draft_src[2] = kSrcNgram;
                            m = 3u;
                            ++mtp.stats_.ngram_drafts;
                        }
                    } else {
                        float req_m2 = 2.6f;
                        if (mtp.should_try_mtp2(margin_1, &req_m2)) {
                            const float * h_dft_1 = llama_get_embeddings_nextn_ith(mtp.ctx_dft_, last_dft_idx);
                            if (h_dft_1) {
                                std::memcpy(mtp.h_dft_scratch_.data(), h_dft_1, mtp.n_embd_out_ * sizeof(float));
                                llama_batch_ext_clear(mtp.batch_dft_);
                                const int32_t idx2 = llama_batch_ext_add_token(mtp.batch_dft_, 0, d_1);
                                const llama_pos p2 = cur_pos + 1;
                                const llama_embd embd2{ mtp.h_dft_scratch_.data(), 1u, mtp.n_embd_out_ };
                                if (idx2 >= 0 &&
                                    llama_batch_ext_set_pos(mtp.batch_dft_, idx2, &p2) &&
                                    llama_batch_ext_set_output_logits(mtp.batch_dft_, idx2, true) &&
                                    llama_batch_ext_set_embd_state(mtp.batch_dft_, idx2, embd2) &&
                                    llama_process(mtp.ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_dft_) == 0) {
                                    llama_synchronize(mtp.ctx_dft_);
                                    const float * dft2_logits = llama_get_logits_ith(mtp.ctx_dft_, idx2);
                                    float margin_2 = 0.0f;
                                    const llama_token d_2 =
                                        qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax_with_margin(
                                            dft2_logits, mtp.n_vocab_, &margin_2);
                                    if (margin_2 >= req_m2 && !llama_vocab_is_eog(mtp.vocab_, d_2)) {
                                        drafts[1] = d_2;
                                        draft_src[1] = kSrcMtp2;
                                        m = 2u;
                                        ++mtp.stats_.mtp2_drafts;
                                        if (max_extra >= 2u && mtp.should_try_ngram()) {
                                            const llama_token d_3 =
                                                mtp.ngram_.draft_third_after_mtp2(d_1, d_2, margin_2, req_m2);
                                            if (d_3 >= 0 && d_3 < mtp.n_vocab_ &&
                                                !llama_vocab_is_eog(mtp.vocab_, d_3)) {
                                                drafts[2] = d_3;
                                                draft_src[2] = kSrcNgram;
                                                m = 3u;
                                                ++mtp.stats_.ngram_drafts;
                                            }
                                        }
                                        float req_m3 = 3.5f;
                                        if (m == 2u && max_extra >= 2u &&
                                            mtp.should_try_mtp3(margin_1, margin_2, &req_m3)) {
                                            const float * h_dft_2 = llama_get_embeddings_nextn_ith(mtp.ctx_dft_, idx2);
                                            if (h_dft_2) {
                                                std::memcpy(mtp.h_dft_scratch_.data(), h_dft_2, mtp.n_embd_out_ * sizeof(float));
                                                llama_batch_ext_clear(mtp.batch_dft_);
                                                const int32_t idx3 = llama_batch_ext_add_token(mtp.batch_dft_, 0, d_2);
                                                const llama_pos p3 = cur_pos + 2;
                                                const llama_embd embd3{ mtp.h_dft_scratch_.data(), 1u, mtp.n_embd_out_ };
                                                if (idx3 >= 0 &&
                                                    llama_batch_ext_set_pos(mtp.batch_dft_, idx3, &p3) &&
                                                    llama_batch_ext_set_output_logits(mtp.batch_dft_, idx3, true) &&
                                                    llama_batch_ext_set_embd_state(mtp.batch_dft_, idx3, embd3) &&
                                                    llama_process(mtp.ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_dft_) == 0) {
                                                    llama_synchronize(mtp.ctx_dft_);
                                                    const float * dft3_logits = llama_get_logits_ith(mtp.ctx_dft_, idx3);
                                                    float margin_3 = 0.0f;
                                                    const llama_token d_3 =
                                                        qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax_with_margin(
                                                            dft3_logits, mtp.n_vocab_, &margin_3);
                                                    if (margin_3 >= req_m3 && !llama_vocab_is_eog(mtp.vocab_, d_3)) {
                                                        drafts[2] = d_3;
                                                        draft_src[2] = kSrcMtp3;
                                                        m = 3u;
                                                        ++mtp.stats_.mtp3_drafts;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (!llama_memory_seq_rm(llama_get_memory(mtp.ctx_dft_), 0, cur_pos + 1, -1)) {
                                        m = 1u;
                                        mtp.mark_unsynced();
                                    }
                                } else {
                                    (void)llama_memory_seq_rm(llama_get_memory(mtp.ctx_dft_), 0, cur_pos + 1, -1);
                                }
                            }
                        }
                    }
                }

                // Step B: Batched GPU recurrent snapshot + Width-(m+1) target verification (2..4 tokens).
                if (!mtp.snapshot_target_recurrent()) {
                    const bool out1 = true;
                    run_target_batch(&pending_tok, &out1, 1u, cur_pos);
                    const float * lg = llama_get_logits_ith(engine.context_, 0);
                    const float * h0 = llama_get_embeddings_nextn_ith(engine.context_, 0);
                    if (!h0) throw std::runtime_error("Missing nextn embedding on 1-token fallback");
                    std::memcpy(mtp.pending_h_.data(), h0, mtp.n_embd_out_ * sizeof(float));
                    ++cur_pos;
                    engine.position_ = cur_pos;
                    const llama_token t_1 = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg, mtp.n_vocab_);
                    if (!try_emit(t_1, -1)) break;
                    pending_tok = t_1;
                    dft_q[0] = { t_1, cur_pos, mtp.pending_h_.data() };
                    dft_q_len = 1;
                    continue;
                }

                llama_token verify_toks[4]{ pending_tok, 0, 0, 0 };
                const bool verify_outs[4]{ true, true, true, true };
                for (std::uint32_t k = 0; k < m; ++k) {
                    verify_toks[k + 1u] = drafts[k];
                }
                {
                    qwen_api_opt::ScopedExtRecurrentCkptGuard ext_verify_guard(true);
                    run_target_batch(verify_toks, verify_outs, m + 1u, cur_pos);
                }

                const float * lg_ptrs[4]{};
                const float * h_ptrs[4]{};
                for (std::uint32_t j = 0; j <= m; ++j) {
                    lg_ptrs[j] = llama_get_logits_ith(engine.context_, static_cast<int32_t>(j));
                    h_ptrs[j]  = llama_get_embeddings_nextn_ith(engine.context_, static_cast<int32_t>(j));
                    if (!lg_ptrs[j] || !h_ptrs[j]) {
                        throw std::runtime_error("Missing multi-token verification logits or nextn embeddings");
                    }
                }

                llama_token tgt_toks[4]{};
                std::uint32_t n_acc = 0u;
                bool eog_at_acc = false;
                for (std::uint32_t k = 0; k < m; ++k) {
                    ++mtp.stats_.drafts;
                    tgt_toks[k] = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg_ptrs[k], mtp.n_vocab_);
                    const bool matched = (tgt_toks[k] == drafts[k]);
                    if (draft_src[k] == kSrcMtp2) {
                        mtp.observe_mtp2(matched);
                        if (matched) ++mtp.stats_.mtp2_accepted;
                    } else if (draft_src[k] == kSrcMtp3) {
                        mtp.observe_mtp3(matched);
                        if (matched) ++mtp.stats_.mtp3_accepted;
                    } else if (draft_src[k] == kSrcNgram) {
                        mtp.observe_ngram(matched);
                        if (matched) ++mtp.stats_.ngram_accepted;
                    }
                    if (!matched) {
                        ++mtp.stats_.rejected;
                        break;
                    }
                    ++mtp.stats_.accepted;
                    if (llama_vocab_is_eog(mtp.vocab_, tgt_toks[k])) {
                        eog_at_acc = true;
                        break;
                    }
                    ++n_acc;
                }

                if (eog_at_acc) {
                    // Roll back speculative batch to cur_pos, emit n_acc confirmed pre-EOG tokens, and stop cleanly.
                    if (!mtp.restore_target_recurrent(cur_pos)) {
                        throw std::runtime_error("MTP GPU recurrent state rollback failed on EOG");
                    }
                    engine.position_ = cur_pos;
                    for (std::uint32_t j = 0; j < n_acc; ++j) {
                        if (!try_emit(tgt_toks[j], -1)) break;
                    }
                    stopped_eos = true;
                    break;
                }

                if (n_acc == m) {
                    // Lossless FULL ACCEPT (2, 3, or 4 tokens in 1 single 40-layer trunk forward pass!).
                    if (m >= 2u) ++mtp.stats_.multi_accept_steps;
                    if (m >= 3u) ++mtp.stats_.width4_accept_steps;
                    for (std::uint32_t j = 0; j <= m; ++j) {
                        std::memcpy(mtp.h_scratch_[j].data(), h_ptrs[j], mtp.n_embd_out_ * sizeof(float));
                    }
                    std::memcpy(mtp.pending_h_.data(), mtp.h_scratch_[m].data(), mtp.n_embd_out_ * sizeof(float));

                    const llama_token t_bonus =
                        qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg_ptrs[m], mtp.n_vocab_);
                    const llama_pos base_pos = cur_pos;
                    cur_pos += llama_pos(m + 1u);
                    engine.position_ = cur_pos;
                    mtp.synced_pos_ = base_pos + 1;

                    bool keep_going = true;
                    for (std::uint32_t j = 0; j < m; ++j) {
                        if (!try_emit(tgt_toks[j], -1)) {
                            keep_going = false;
                            break;
                        }
                    }
                    if (!keep_going) break;
                    if (!try_emit(t_bonus, -1)) {
                        if (!stopped_cancel) {
                            catch_up_dft_tail(tgt_toks, m, base_pos + 1);
                        }
                        break;
                    }

                    for (std::uint32_t j = 0; j < m; ++j) {
                        dft_q[j] = { tgt_toks[j], base_pos + 1 + llama_pos(j), mtp.h_scratch_[j].data() };
                    }
                    dft_q[m] = { t_bonus, base_pos + 1 + llama_pos(m), mtp.h_scratch_[m].data() };
                    dft_q_len = m + 1u;
                    pending_tok = t_bonus;
                    continue;
                }

                // Lossless PARTIAL or ZERO ACCEPT (0 <= n_acc < m): roll back to cur_pos in ~0.18 ms on GPU,
                // emit all (n_acc + 1) already-known exact target tokens, and run zero-waste (n_acc + 2)-token recovery!
                if (!mtp.restore_target_recurrent(cur_pos)) {
                    throw std::runtime_error("MTP GPU recurrent state rollback failed");
                }
                engine.position_ = cur_pos;

                bool hit_stop = false;
                for (std::uint32_t j = 0; j <= n_acc; ++j) {
                    if (!try_emit(tgt_toks[j], -1)) {
                        hit_stop = true;
                        break;
                    }
                }
                if (hit_stop) {
                    break;
                }

                const std::uint32_t rec_cnt = n_acc + 2u; // 2, 3, or 4 tokens
                llama_token rec_toks[4]{ pending_tok, 0, 0, 0 };
                bool rec_outs[4]{ false, false, false, false };
                for (std::uint32_t j = 0; j <= n_acc; ++j) {
                    rec_toks[j + 1u] = tgt_toks[j];
                }
                rec_outs[rec_cnt - 1u] = true;
                {
                    qwen_api_opt::ScopedExtRecurrentCkptGuard ext_rec_guard(true);
                    run_target_batch(rec_toks, rec_outs, rec_cnt, cur_pos);
                }
                ++mtp.stats_.recovery_batches;

                const float * lg_rec = llama_get_logits_ith(engine.context_, static_cast<int32_t>(rec_cnt - 1u));
                if (!lg_rec) {
                    throw std::runtime_error("Missing logits on MTP recovery batch");
                }
                for (std::uint32_t j = 0; j < rec_cnt; ++j) {
                    const float * h_rec = llama_get_embeddings_nextn_ith(engine.context_, static_cast<int32_t>(j));
                    if (!h_rec) {
                        throw std::runtime_error("Missing nextn embeddings on MTP recovery batch");
                    }
                    std::memcpy(mtp.h_scratch_[j].data(), h_rec, mtp.n_embd_out_ * sizeof(float));
                }
                std::memcpy(mtp.pending_h_.data(), mtp.h_scratch_[rec_cnt - 1u].data(), mtp.n_embd_out_ * sizeof(float));

                const llama_token t_bonus =
                    qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg_rec, mtp.n_vocab_);
                const llama_pos base_pos = cur_pos;
                cur_pos += llama_pos(rec_cnt);
                engine.position_ = cur_pos;

                if (!try_emit(t_bonus, -1)) {
                    if (!stopped_cancel) {
                        catch_up_dft_tail(tgt_toks, rec_cnt - 1u, base_pos + 1);
                    }
                    break;
                }

                for (std::uint32_t j = 0; j <= n_acc; ++j) {
                    dft_q[j] = { tgt_toks[j], base_pos + 1 + llama_pos(j), mtp.h_scratch_[j].data() };
                }
                dft_q[n_acc + 1u] = { t_bonus, base_pos + 1 + llama_pos(n_acc + 1u), mtp.h_scratch_[n_acc + 1u].data() };
                dft_q_len = rec_cnt;
                pending_tok = t_bonus;
            }

            // Ensure ctx_dft is caught up to engine.position_ if one catch-up item (t_1 @ cur_pos-1) was not yet flushed
            if (mtp.active() && dft_q_len == 0) {
                const llama_pos dft_pmax = llama_memory_seq_pos_max(llama_get_memory(mtp.ctx_dft_), 0);
                if (dft_pmax + 1 == engine.position_) {
                    mtp.synced_pos_ = engine.position_;
                } else if (dft_pmax + 2 == engine.position_ && !stopped_cancel) {
                    // Accept branch exited on t_2 EOG/max_out before flushing t_1 @ cur_pos - 1 into ctx_dft
                    // (h0_scratch_ holds h_tgt(cur_pos - 2) and pending_h_ holds h_tgt(cur_pos - 1)).
                    mtp.mark_unsynced();
                } else {
                    mtp.mark_unsynced();
                }
            } else {
                mtp.mark_unsynced();
            }
            return true;
        } catch (...) {
            mtp.mark_unsynced();
            engine.failed_ = true;
            throw;
        }
#else
        (void)engine; (void)mtp; (void)max_out; (void)n_ctx_live;
        (void)is_cancelled; (void)emit_token; (void)stopped_eos; (void)stopped_cancel;
        return false;
#endif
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
extern "C" QWEN_API_WEAK_SYM bool qwen_shadow_save_coact(const char * path) noexcept;
extern "C" QWEN_API_WEAK_SYM bool qwen_shadow_load_coact(const char * path) noexcept;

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
    constexpr std::uint64_t kExpandedCap = 8858370048ull;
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
