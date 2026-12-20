// SPDX-License-Identifier: MIT
// Layer-wide 8-core zero-copy O_DIRECT preadv scatter-DMA engine for Qwen4 Q4_0 ("Q4EXQ401",
// 1,769,472 B stride, 40 parts) expert bundles, plus backward-compatible 66-part support.

#include "direct_gpu_bundle_io.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <memory>
#include <mutex>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__PROSPERO__) || defined(__ORBIS__) || __has_include(<ps5platform/kernel.h>)
#define QWEN_BUNDLE_HAS_PS5_DIRECT_MEM 1
#include <ps5platform/kernel.h>
#else
#define QWEN_BUNDLE_HAS_PS5_DIRECT_MEM 0
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>
#ifndef MAP_ANON
#ifdef MAP_ANONYMOUS
#define MAP_ANON MAP_ANONYMOUS
#endif
#endif
using qwen_io_off_t = off_t;
#else
#include <fcntl.h>
#include <malloc.h>
#include <sys/types.h>
#ifndef O_DIRECT
#define O_DIRECT 0x00010000
#endif
using qwen_io_off_t = std::int64_t;
struct iovec {
    void * iov_base;
    std::size_t iov_len;
};
extern "C" ssize_t qwen_host_preadv(int fd, const struct iovec * iov, int iovcnt, qwen_io_off_t offset);
#endif

extern "C" int __real_open(const char * path, int flags, ...);
extern "C" int __real_close(int fd);
extern "C" ssize_t __real_pread(int fd, void * buf, std::size_t nbyte, qwen_io_off_t offset);

extern "C" int __wrap_open(const char * path, int flags, ...);
extern "C" int __wrap_close(int fd);
extern "C" ssize_t __wrap_pread(int fd, void * buf, std::size_t nbyte, qwen_io_off_t offset);

namespace {

static constexpr int kCapturedBundleSlotCount = 69; // 0..40 = Qwen4 part-000..040 (or 0..65 legacy), 66..68 = probes
static std::atomic<int> g_direct_bundle_part_fd_plus1[kCapturedBundleSlotCount]{}; // 0 = unset, otherwise fd + 1
static std::atomic<void *> g_direct_bundle_shared_window{nullptr};
static std::mutex g_direct_bundle_alloc_win_mtx;
static void * g_direct_bundle_owned_window = nullptr;
static std::atomic<std::uint64_t> g_direct_bundle_batches{0};
static std::atomic<std::uint64_t> g_direct_bundle_preadv_ok{0};
static std::atomic<std::uint64_t> g_direct_bundle_worker_parallel_ok{0};
static std::atomic<std::uint64_t> g_direct_bundle_fallback{0};
static std::atomic<std::int32_t> g_direct_bundle_first_preadv_errno{0};
// 0 = untested, 1 = preadv works for all slots, 2 = preadv only works on 16K-aligned slots, 3 = preadv rejected
static std::atomic<int> g_direct_bundle_preadv_mode{0};
static std::atomic<bool> g_direct_bundle_bank_ptrs_verified{false};

static inline std::uint8_t * qwen_get_or_alloc_direct_bundle_window() noexcept {
    if (auto * existing = static_cast<std::uint8_t *>(g_direct_bundle_shared_window.load(std::memory_order_acquire))) {
        return existing;
    }
    std::lock_guard<std::mutex> lk(g_direct_bundle_alloc_win_mtx);
    if (auto * existing = static_cast<std::uint8_t *>(g_direct_bundle_shared_window.load(std::memory_order_relaxed))) {
        return existing;
    }
    constexpr std::size_t kScratchBytes = 8u << 20; // 4 fallback worker leases * 2 MiB (>= 1,769,472 B Q4_0 stride)
    void * mem = nullptr;
#if defined(_WIN32)
    mem = _aligned_malloc(kScratchBytes, 16384u);
#else
    if (posix_memalign(&mem, 16384u, kScratchBytes) != 0) {
        mem = nullptr;
    }
#endif
    if (!mem) return nullptr;
    std::memset(mem, 0, 16384u);
    g_direct_bundle_owned_window = mem;
    g_direct_bundle_shared_window.store(mem, std::memory_order_release);
    return static_cast<std::uint8_t *>(mem);
}

static inline ssize_t call_preadv_scatter(int fd, const struct iovec * iov, int iovcnt, qwen_io_off_t offset) noexcept {
#if defined(__unix__) || defined(__APPLE__)
    return ::preadv(fd, iov, iovcnt, offset);
#else
    return qwen_host_preadv(fd, iov, iovcnt, offset);
#endif
}

struct VkBufferStructPrefixMirror {
    std::uint64_t vk_buffer_handle;
    std::uint64_t vk_device_memory;
    std::uint32_t memory_property_flags;
    std::uint32_t pad0;
    void * ptr;
    std::size_t size;
};

struct VkBufferContextPrefixMirror {
    std::weak_ptr<void> device_ref;
    std::shared_ptr<VkBufferStructPrefixMirror> dev_buffer;
};

struct GgmlBackendBufferPrefixMirror {
    void * iface_fns[11];
    void * buft;
    void * context;
    std::size_t size;
};

struct VerifiedBankCacheEntry {
    ggml_tensor * tensor = nullptr;
    std::uint8_t * base = nullptr;
    std::size_t avail = 0;
};
static std::array<VerifiedBankCacheEntry, 16> g_verified_direct_banks{};

static std::uint8_t * resolve_vk_direct_bank_base(ggml_tensor * tensor, std::size_t * out_avail_bytes) noexcept {
    if (!tensor || tensor->view_src || tensor->view_offs || !tensor->buffer) {
        return nullptr;
    }
    const auto * raw_buf = reinterpret_cast<const GgmlBackendBufferPrefixMirror *>(tensor->buffer);
    if (!raw_buf->context) {
        return nullptr;
    }
    for (const auto & e : g_verified_direct_banks) {
        if (e.tensor == tensor) {
            if (out_avail_bytes) *out_avail_bytes = e.avail;
            return e.base;
        }
    }
    const char * bname = ggml_backend_buffer_name(tensor->buffer);
    if (!bname || std::strncmp(bname, "Vulkan", 6) != 0) {
        return nullptr;
    }
    const auto * bctx = static_cast<const VkBufferContextPrefixMirror *>(raw_buf->context);
    const auto & lease = bctx->dev_buffer;
    constexpr std::uint32_t kReqFlags = 0x1u | 0x2u | 0x4u; // DeviceLocal | HostVisible | HostCoherent
    if (!lease || !lease->ptr || (lease->memory_property_flags & kReqFlags) != kReqFlags) {
        return nullptr;
    }
    const auto raw_tptr = reinterpret_cast<std::uintptr_t>(tensor->data);
    if (raw_tptr < 0x1000u) return nullptr;
    const std::size_t toff = static_cast<std::size_t>(raw_tptr - 0x1000u);
    const std::size_t tbytes = ggml_nbytes(tensor);
    if (toff >= lease->size || tbytes > lease->size - toff || tbytes < 64u) {
        return nullptr;
    }
    std::uint8_t * candidate = static_cast<std::uint8_t *>(lease->ptr) + toff;

    const std::size_t canary_off = tbytes - 16u;
    std::uint64_t saved = 0;
    ggml_backend_tensor_get(tensor, &saved, canary_off, sizeof(saved));
    const std::uint64_t c1 = 0x51a7e29bc40d83f1ULL;
    const std::uint64_t c2 = 0xa93e1d640bf752c8ULL;
    ggml_backend_tensor_set(tensor, &c1, canary_off, sizeof(c1));
    std::uint64_t obs1 = 0;
    std::memcpy(&obs1, candidate + canary_off, sizeof(obs1));
    ggml_backend_tensor_set(tensor, &c2, canary_off, sizeof(c2));
    std::uint64_t obs2 = 0;
    std::memcpy(&obs2, candidate + canary_off, sizeof(obs2));
    ggml_backend_tensor_set(tensor, &saved, canary_off, sizeof(saved));

    if (obs1 != c1 || obs2 != c2) {
        return nullptr;
    }
    const std::size_t avail = tbytes;
    for (auto & e : g_verified_direct_banks) {
        if (e.tensor == nullptr) {
            e.tensor = tensor;
            e.base = candidate;
            e.avail = avail;
            break;
        }
    }
    g_direct_bundle_bank_ptrs_verified.store(true, std::memory_order_relaxed);
    if (out_avail_bytes) *out_avail_bytes = avail;
    return candidate;
}

static int parse_full_bundle_part_index(const char * path) noexcept {
    if (!path) return -1;
    if (std::strstr(path, "qwen4-expert-bundles") ||
        std::strstr(path, "expert-bundles") ||
        std::strstr(path, "bundles-q4_0") ||
        std::strstr(path, "bundles-q2") ||
        std::strstr(path, "qwen-full-bundles-")) {
        const char * p = std::strstr(path, "/part-");
        if (!p) p = std::strstr(path, "\\part-");
        if (!p) return -1;
        p += 6;
        if (p[0] < '0' || p[0] > '9' || p[1] < '0' || p[1] > '9' || p[2] < '0' || p[2] > '9') return -1;
        if (std::strcmp(p + 3, ".bin") != 0) return -1;
        const int idx = (p[0] - '0') * 100 + (p[1] - '0') * 10 + (p[2] - '0');
        return (idx >= 0 && idx < 66) ? idx : -1;
    }
    if (std::strstr(path, "qwen-Q2-bundle-probe-e51afcf0c180afeb0f38c44c19adfc0c.bin")) return 66;
    if (std::strstr(path, "qwen-Q2-bundle-probe-62617875aad303f053170624d1b54e3b.bin")) return 67;
    if (std::strstr(path, "qwen-Q2-bundle-probe-6f33936aafe0aba2f2b8298c05e7f705.bin")) return 68;
    return -1;
}

static inline bool qwen_resolve_qwen4_bundle_fd_and_offset(
    unsigned il,
    unsigned ex,
    std::size_t bundle_stride,
    int * out_fd,
    std::uint64_t * out_offset) noexcept
{
    if (!out_fd || !out_offset || il >= 41u || ex >= 256u || bundle_stride == 0u) return false;
    const int fd_p1 = g_direct_bundle_part_fd_plus1[il].load(std::memory_order_relaxed);
    if (fd_p1 <= 0) return false;
    *out_fd = fd_p1 - 1;
    *out_offset = static_cast<std::uint64_t>(ex) * static_cast<std::uint64_t>(bundle_stride);
    return true;
}

static std::array<std::atomic<int>, 41> g_shadow_bundle_part_fd_plus1{};

static inline bool qwen_resolve_qwen4_shadow_bundle_fd_and_offset(
    unsigned il,
    unsigned ex,
    std::size_t bundle_stride,
    int * out_fd,
    std::uint64_t * out_offset) noexcept
{
    if (!out_fd || !out_offset || il >= 41u || ex >= 256u || bundle_stride == 0u) return false;
    int fd_p1 = g_shadow_bundle_part_fd_plus1[il].load(std::memory_order_relaxed);
    if (fd_p1 <= 0) {
        fd_p1 = g_direct_bundle_part_fd_plus1[il].load(std::memory_order_relaxed);
    }
    if (fd_p1 <= 0) return false;
    *out_fd = fd_p1 - 1;
    *out_offset = static_cast<std::uint64_t>(ex) * static_cast<std::uint64_t>(bundle_stride);
    return true;
}

static inline bool qwen_resolve_bundle_fd_and_offset(int bidx, int * out_fd, std::uint64_t * out_offset) noexcept {
    if (!out_fd || !out_offset || bidx < 0) return false;
    int slot_idx = -1;
    unsigned local_ord = 0;
    if (bidx >= 4096) {
        const unsigned ordinal = static_cast<unsigned>(bidx - 4096);
        const unsigned part = ordinal / 348u;
        if (part >= 66u) return false;
        slot_idx = static_cast<int>(part);
        local_ord = ordinal % 348u;
    } else if (bidx < 336) {
        slot_idx = 66;
        local_ord = static_cast<unsigned>(bidx);
    } else if (bidx >= 512 && bidx < 596) {
        slot_idx = 67;
        local_ord = static_cast<unsigned>(bidx - 512);
    } else if (bidx >= 1024 && bidx < 2048) {
        slot_idx = 68;
        local_ord = static_cast<unsigned>(bidx - 1024);
    } else {
        return false;
    }
    const int fd_p1 = g_direct_bundle_part_fd_plus1[slot_idx].load(std::memory_order_relaxed);
    if (fd_p1 <= 0) return false;
    *out_fd = fd_p1 - 1;
    *out_offset = static_cast<std::uint64_t>(local_ord) * 1540096ULL;
    return true;
}

struct DirectBundleJob {
    int fd;
    int slot;
    std::uint64_t file_offset;
    std::uint8_t * dst0;
    std::uint8_t * dst1;
    std::uint8_t * dst2;
    std::size_t gate_bytes = 537600u;
    std::size_t up_bytes = 537600u;
    std::size_t down_bytes = 460800u;
    std::size_t bundle_stride = 1540096u;
};

class DirectGpuBundlePool {
    static constexpr unsigned kWorkers = 7;   // 1 calling main thread + up to 7 workers = 8 physical PS5 Zen 2 cores
    static constexpr unsigned kMaxLanes = 8;
    static constexpr std::size_t kLeaseStride = 2u << 20; // 2 MiB >= 1,769,472 B Qwen4 Q4_0 stride

    struct alignas(64) LaneStripe {
        std::atomic<unsigned> cursor{0};
        unsigned end = 0;
    };

    std::mutex mtx_;
    std::array<std::condition_variable, kWorkers> cv_worker_{};
    std::condition_variable cv_done_;
    std::array<std::thread, kWorkers> threads_{};
    std::array<std::uint64_t, kWorkers> worker_epoch_{};
    bool started_ = false;
    bool stop_ = false;

    const DirectBundleJob * jobs_ = nullptr;
    unsigned job_count_ = 0;
    unsigned active_lanes_ = 0;
    unsigned active_workers_ = 0;
    std::uint8_t * window_base_ = nullptr;
    std::array<LaneStripe, kMaxLanes> stripes_{};
    std::atomic<unsigned> finished_workers_{0};
    std::atomic<bool> batch_error_{false};

    static bool execute_one_job(const DirectBundleJob & j, std::uint8_t * lease) noexcept {
        const std::size_t payload = j.gate_bytes + j.up_bytes + j.down_bytes;
        if (payload == 0u || j.bundle_stride < payload || j.bundle_stride > kLeaseStride) {
            return false;
        }
        const int pmode = g_direct_bundle_preadv_mode.load(std::memory_order_relaxed);
        const bool aligned_16k =
            ((reinterpret_cast<std::uintptr_t>(j.dst0) & 16383u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(j.dst1) & 16383u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(j.dst2) & 16383u) == 0u);
        if (pmode == 0 || pmode == 1 || (pmode == 2 && aligned_16k)) {
            struct iovec iov[3] = {
                { j.dst0, j.gate_bytes },
                { j.dst1, j.up_bytes },
                { j.dst2, j.down_bytes },
            };
            const ssize_t got_v = call_preadv_scatter(j.fd, iov, 3, static_cast<qwen_io_off_t>(j.file_offset));
            if (got_v == static_cast<ssize_t>(payload)) {
                if (pmode == 0 && !aligned_16k) {
                    g_direct_bundle_preadv_mode.store(1, std::memory_order_relaxed);
                }
                g_direct_bundle_preadv_ok.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            const int err = errno;
            std::int32_t expected_err = 0;
            g_direct_bundle_first_preadv_errno.compare_exchange_strong(expected_err, err ? err : -1);
            if (aligned_16k) {
                g_direct_bundle_preadv_mode.store(3, std::memory_order_relaxed);
            } else if (pmode == 0) {
                g_direct_bundle_preadv_mode.store(2, std::memory_order_relaxed);
            }
        }
        if (!lease) return false;
        const ssize_t got = __real_pread(j.fd, lease, j.bundle_stride, static_cast<qwen_io_off_t>(j.file_offset));
        if (got != static_cast<ssize_t>(j.bundle_stride)) return false;
        std::memcpy(j.dst0, lease, j.gate_bytes);
        std::memcpy(j.dst1, lease + j.gate_bytes, j.up_bytes);
        std::memcpy(j.dst2, lease + j.gate_bytes + j.up_bytes, j.down_bytes);
        g_direct_bundle_worker_parallel_ok.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    void run_lane(unsigned lane, std::uint8_t * lease, unsigned total_lanes) noexcept {
        for (unsigned step = 0; step < total_lanes; ++step) {
            const unsigned s = (lane + step) % total_lanes;
            const unsigned end_s = stripes_[s].end;
            for (;;) {
                if (!lease && g_direct_bundle_preadv_mode.load(std::memory_order_relaxed) == 3) {
                    return;
                }
                if (batch_error_.load(std::memory_order_relaxed)) {
                    return;
                }
                const unsigned idx = stripes_[s].cursor.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= end_s) break;
                if (!execute_one_job(jobs_[idx], lease)) {
                    batch_error_.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        }
    }

    void worker_loop(unsigned w) noexcept {
        std::uint64_t seen_epoch = 0;
        const unsigned lane = w + 1u;
        for (;;) {
            unsigned target_workers = 0;
            unsigned total_lanes = 0;
            std::uint8_t * win = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_worker_[w].wait(lk, [&] { return stop_ || worker_epoch_[w] != seen_epoch; });
                if (stop_) return;
                seen_epoch = worker_epoch_[w];
                target_workers = active_workers_;
                total_lanes = active_lanes_;
                win = window_base_;
            }

            std::uint8_t * lease = (win && lane < 4u) ? (win + static_cast<std::size_t>(lane) * kLeaseStride) : nullptr;
            run_lane(lane, lease, total_lanes);

            if (finished_workers_.fetch_add(1u, std::memory_order_acq_rel) + 1u == target_workers) {
                std::lock_guard<std::mutex> lk(mtx_);
                cv_done_.notify_one();
            }
        }
    }

    void ensure_started() {
        if (started_) return;
        for (unsigned w = 0; w < kWorkers; ++w) {
            threads_[w] = std::thread([this, w] { worker_loop(w); });
        }
        started_ = true;
    }

public:
    DirectGpuBundlePool() = default;
    ~DirectGpuBundlePool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!started_) return;
            stop_ = true;
        }
        for (unsigned w = 0; w < kWorkers; ++w) {
            cv_worker_[w].notify_one();
        }
        for (auto & t : threads_) {
            if (t.joinable()) t.join();
        }
    }

    bool execute_batch_with_parallel_hook(
        const DirectBundleJob * jobs,
        unsigned count,
        std::uint8_t * shared_window,
        void (*parallel_fn)(void *),
        void * parallel_ctx)
    {
        if (count == 0) {
            if (parallel_fn) parallel_fn(parallel_ctx);
            return true;
        }
        if (!jobs) return false;
        if (!shared_window) {
            shared_window = qwen_get_or_alloc_direct_bundle_window();
            if (!shared_window) return false;
        }
        if (count == 1 && !parallel_fn) {
            if (!execute_one_job(jobs[0], shared_window)) return false;
            g_direct_bundle_batches.fetch_add(1, std::memory_order_relaxed);
            return true;
        }

        const unsigned max_lanes =
            (g_direct_bundle_preadv_mode.load(std::memory_order_relaxed) == 3) ? 4u : kMaxLanes;
        const unsigned total_lanes = (count == 1 && parallel_fn) ? 2u : std::min<unsigned>(count, max_lanes);
        const unsigned wake_n = total_lanes - 1u;

        {
            std::lock_guard<std::mutex> lk(mtx_);
            ensure_started();
            jobs_ = jobs;
            job_count_ = count;
            active_lanes_ = total_lanes;
            active_workers_ = wake_n;
            window_base_ = shared_window;
            if (count == 1 && parallel_fn) {
                stripes_[0].cursor.store(0u, std::memory_order_relaxed);
                stripes_[0].end = 0u;
                stripes_[1].cursor.store(0u, std::memory_order_relaxed);
                stripes_[1].end = 1u;
            } else {
                for (unsigned lane = 0; lane < total_lanes; ++lane) {
                    stripes_[lane].cursor.store((lane * count) / total_lanes, std::memory_order_relaxed);
                    stripes_[lane].end = ((lane + 1u) * count) / total_lanes;
                }
            }
            finished_workers_.store(0u, std::memory_order_relaxed);
            batch_error_.store(false, std::memory_order_relaxed);
            for (unsigned w = 0; w < wake_n; ++w) {
                ++worker_epoch_[w];
            }
        }

        for (unsigned w = 0; w < wake_n; ++w) {
            cv_worker_[w].notify_one();
        }

        if (parallel_fn) {
            parallel_fn(parallel_ctx);
        }

        run_lane(0u, shared_window, total_lanes);

        bool ok = false;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&] { return finished_workers_.load(std::memory_order_acquire) == wake_n; });
            ok = !batch_error_.load(std::memory_order_relaxed);
            jobs_ = nullptr;
            job_count_ = 0;
        }

        if (ok) {
            g_direct_bundle_batches.fetch_add(1, std::memory_order_relaxed);
        }
        return ok;
    }

    bool execute_batch(const DirectBundleJob * jobs, unsigned count, std::uint8_t * shared_window) {
        return execute_batch_with_parallel_hook(jobs, count, shared_window, nullptr, nullptr);
    }
};

static DirectGpuBundlePool g_direct_bundle_pool;

// === Route ③++: Flexible-RAM 16-Slot / 4-Lane O_DIRECT Decode Shadow & Prefill Bulk Prefetch Ring ===
// Overlaps layer (il + 1) uncached Q4_0 expert NVMe O_DIRECT pread with layer il GPU MUL_MAT_ID + Attention/GDN
// in both Decode (up to 8 router+coact picks across 4 parallel O_DIRECT lanes) and Prefill (up to 16 topic-hot
// uncached experts across 4 parallel O_DIRECT lanes), backed by PS5 Flexible RAM (+52 MiB Direct RAM saved!).
class QwenShadowPrefetchRing {
    static constexpr unsigned kMaxLayers   = 40u;
    static constexpr unsigned kNumExperts  = 256u;
    static constexpr unsigned kHiddenDim   = 2048u;
    static constexpr unsigned kMaxRows     = 4u;
    static constexpr unsigned kRingSlots   = 16u; // 16 * 1,769,472 B = 27.00 MiB (+ 40 MiB FP16 routers = ~67 MiB in Flexible RAM!)
    static constexpr unsigned kRowTopM     = 8u;  // Exact Top-8 router boundary (ranks 6..7 gated by co-activation)
    static constexpr unsigned kShadowK     = 8u;  // Up to 8 uncached Decode experts prefetched concurrently across 4 O_DIRECT lanes
    static constexpr unsigned kPrefillK    = 16u; // Up to 16 uncached Prefill experts prefetched concurrently across 4 O_DIRECT lanes
    static constexpr unsigned kIoHelpers   = 3u;  // 1 main shadow worker + 3 I/O helpers = 4 concurrent O_DIRECT lanes
    static constexpr std::size_t kQ4Stride = 1769472u; // 3 * 589,824 B (108 * 16 KiB)
    static constexpr std::size_t kRingBytesAligned =
        ((std::size_t(kRingSlots) * kQ4Stride) + 65535u) & ~std::size_t(65535u);
    static constexpr std::size_t kWFp16BytesAligned =
        ((std::size_t(kMaxLayers) * kNumExperts * kHiddenDim * sizeof(std::uint16_t)) + 65535u) & ~std::size_t(65535u);
    static constexpr std::size_t kTotalDirectBytes =
        ((kRingBytesAligned + kWFp16BytesAligned) + (2u << 20) - 1u) & ~std::size_t((2u << 20) - 1u);
    static constexpr std::size_t kFlexAllocBytes =
        ((kRingBytesAligned + kWFp16BytesAligned + 16384u) + 65535u) & ~std::size_t(65535u);

    enum SlotState : std::uint8_t { kEmpty = 0, kInFlight = 1, kReady = 2, kPinned = 3 };

    struct RingEntry {
        unsigned il = 0xFFFFFFFFu;
        unsigned ex = 0xFFFFFFFFu;
        SlotState state = kEmpty;
        bool is_prefill = false;
        std::uint64_t stamp = 0;
    };

    struct LayerRouterPtrs {
        std::atomic<const float *> w_gate{nullptr};
        std::atomic<const float *> cur{nullptr};
        std::atomic<unsigned> n_rows{0u};
    };

    std::array<LayerRouterPtrs, kMaxLayers> routers_{};
    std::array<std::atomic<bool>, kMaxLayers> w_fp16_ready_{};
    std::uint16_t * w_fp16_mem_ = nullptr;
    std::atomic<bool> flex_backed_{false};
#if QWEN_BUNDLE_HAS_PS5_DIRECT_MEM
    void * flex_mmap_base_ = nullptr;
    std::size_t flex_mmap_cap_ = 0u;
    std::int64_t direct_phys_ = -1;
    std::size_t direct_cap_ = 0u;
#endif
    std::mutex mtx_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    std::array<std::condition_variable, kIoHelpers> cv_helpers_{};
    std::uint8_t * ring_mem_ = nullptr;
    std::array<RingEntry, kRingSlots> ring_{};
    unsigned ring_hand_ = 0u;
    std::uint64_t tick_ = 0u;

    struct ReservedShadowJob {
        int fd = -1;
        unsigned slot = 0u;
        unsigned next_il = 0u;
        unsigned ex = 0u;
        bool is_prefill = false;
    };

    bool has_req_ = false;
    bool req_is_prefill_ = false;
    bool stop_ = false;
    bool thread_started_ = false;
    std::array<bool, kIoHelpers> helper_started_{};
    std::array<bool, kIoHelpers> helper_busy_{};
    std::array<std::uint64_t, kIoHelpers> helper_epoch_{};
    std::array<std::array<ReservedShadowJob, kPrefillK>, kIoHelpers> helper_jobs_{};
    std::array<unsigned, kIoHelpers> helper_job_count_{};
    unsigned req_cur_il_ = 0u;
    unsigned req_next_il_ = 0u;
    unsigned req_n_rows_ = 1u;
    unsigned req_n_cur_ids_ = 0u;
    std::array<std::int32_t, 32> req_cur_ids_{};
    std::array<std::uint64_t, 4> req_uncached_bits_{};
    std::array<std::uint64_t, 4> req_uncached_bits2_{};
    bool req_has_next2_ = false;
    std::array<std::uint32_t, kNumExperts> req_prefill_freq_{};
    bool req_has_prefill_freq_ = false;
    alignas(32) std::array<float, kMaxRows * kHiddenDim> req_cur_{};
    // Strata-inspired cross-layer co-activation table: packed 2x (uint8 target_ex, uint8 count) in uint32 per (il, ex) (~40 KiB BSS)
    std::array<std::array<std::atomic<std::uint32_t>, kNumExperts>, kMaxLayers> coact_{};
    std::array<std::atomic<std::uint8_t>, kMaxLayers> layer_miss_heat_{};
    std::array<std::int32_t, 32> last_obs_ids_{};
    unsigned last_obs_il_ = 0xFFFFFFFFu;
    unsigned last_obs_n_ids_ = 0u;
    std::thread worker_;
    std::array<std::thread, kIoHelpers> io_helpers_{};

    std::atomic<std::uint64_t> submitted_{0};
    std::atomic<std::uint64_t> hits_{0};
    std::atomic<std::uint64_t> prefill_submitted_{0};
    std::atomic<std::uint64_t> prefill_hits_{0};

    bool ensure_started_locked() noexcept {
        if (!ring_mem_ || !w_fp16_mem_) {
#if QWEN_BUNDLE_HAS_PS5_DIRECT_MEM
            // Prefer PS5 Flexible RAM (MAP_ANON) so all 52 MiB of Direct RAM stay available for GPU-resident MoE slots!
            std::size_t flex_avail = 0;
            constexpr std::size_t kMinFlexReserve = 272ull << 20; // >= 264 MiB safety floor + 8 MiB cushion
            if (sceKernelAvailableFlexibleMemorySize(&flex_avail) == 0 &&
                flex_avail >= kFlexAllocBytes + kMinFlexReserve) {
                void * p = ::mmap(nullptr, kFlexAllocBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                if (p != MAP_FAILED && p != nullptr) {
                    std::memset(p, 0, kFlexAllocBytes);
                    const std::uintptr_t aligned_addr =
                        (reinterpret_cast<std::uintptr_t>(p) + 16383u) & ~std::uintptr_t(16383u);
                    flex_mmap_base_ = p;
                    flex_mmap_cap_ = kFlexAllocBytes;
                    ring_mem_ = reinterpret_cast<std::uint8_t *>(aligned_addr);
                    w_fp16_mem_ = reinterpret_cast<std::uint16_t *>(ring_mem_ + kRingBytesAligned);
                    flex_backed_.store(true, std::memory_order_relaxed);
                }
            }
            if (!ring_mem_ || !w_fp16_mem_) {
                const std::int64_t pool = sceKernelGetDirectMemorySize();
                if (pool <= 0) return false;
                std::int64_t avail_start = -1;
                std::size_t avail = 0;
                if (sceKernelAvailableDirectMemorySize(0, pool, PS5_KERNEL_DIRECT_ALIGNMENT, &avail_start, &avail) < 0) {
                    return false;
                }
                constexpr std::size_t kMinDirectReserve = 1024ull << 20;
                if (avail < kTotalDirectBytes + kMinDirectReserve) {
                    return false;
                }
                std::int64_t phys = -1;
                if (sceKernelAllocateDirectMemory(
                        0, pool, kTotalDirectBytes, PS5_KERNEL_DIRECT_ALIGNMENT,
                        PS5_KERNEL_DIRECT_TYPE_CPU, &phys) != 0 || phys < 0) {
                    return false;
                }
                void * addr = nullptr;
                if (sceKernelMapDirectMemory(
                        &addr, kTotalDirectBytes,
                        PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                        0, phys, PS5_KERNEL_DIRECT_ALIGNMENT) != 0 || !addr) {
                    (void)sceKernelReleaseDirectMemory(phys, kTotalDirectBytes);
                    return false;
                }
                direct_phys_ = phys;
                direct_cap_ = kTotalDirectBytes;
                ring_mem_ = static_cast<std::uint8_t *>(addr);
                w_fp16_mem_ = reinterpret_cast<std::uint16_t *>(ring_mem_ + kRingBytesAligned);
                flex_backed_.store(false, std::memory_order_relaxed);
            }
#elif defined(_WIN32)
            ring_mem_ = static_cast<std::uint8_t *>(_aligned_malloc(kRingBytesAligned, 16384u));
            w_fp16_mem_ = static_cast<std::uint16_t *>(_aligned_malloc(kWFp16BytesAligned, 64u));
            if (!ring_mem_ || !w_fp16_mem_) return false;
            flex_backed_.store(true, std::memory_order_relaxed);
#else
            void * p = nullptr;
            void * wp = nullptr;
            if (posix_memalign(&p, 16384u, kRingBytesAligned) == 0) {
                ring_mem_ = static_cast<std::uint8_t *>(p);
            }
            if (posix_memalign(&wp, 64u, kWFp16BytesAligned) == 0) {
                w_fp16_mem_ = static_cast<std::uint16_t *>(wp);
            }
            if (!ring_mem_ || !w_fp16_mem_) return false;
            flex_backed_.store(true, std::memory_order_relaxed);
#endif
        }
        for (unsigned h = 0u; h < kIoHelpers; ++h) {
            if (!helper_started_[h]) {
                try {
                    io_helpers_[h] = std::thread([this, h]() { helper_loop(h); });
                    helper_started_[h] = true;
                } catch (...) {
                    helper_started_[h] = false;
                }
            }
        }
        if (!thread_started_) {
            try {
                worker_ = std::thread([this]() { worker_loop(); });
                thread_started_ = true;
            } catch (...) {
                return false;
            }
        }
        return true;
    }

#if defined(__x86_64__) || defined(_M_X64)
    __attribute__((target("avx2")))
    static void stream_copy_f32_2048_avx2(float * dst_aligned32, const float * src) noexcept {
        if ((reinterpret_cast<std::uintptr_t>(src) & 31u) == 0u) {
            _mm_mfence();
            for (unsigned i = 0; i < kHiddenDim; i += 8u) {
                const __m256i v = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(src + i));
                _mm256_store_ps(dst_aligned32 + i, _mm256_castsi256_ps(v));
            }
        } else {
            for (unsigned i = 0; i < kHiddenDim; i += 8u) {
                _mm256_store_ps(dst_aligned32 + i, _mm256_loadu_ps(src + i));
            }
        }
    }

    __attribute__((target("avx2,f16c")))
    static void cache_router_fp16_avx2(std::uint16_t * dst_fp16, const float * src_uma) noexcept {
        constexpr std::size_t kTotal = std::size_t(kNumExperts) * kHiddenDim;
        const bool aligned32 = ((reinterpret_cast<std::uintptr_t>(src_uma) & 31u) == 0u);
        if (aligned32) _mm_mfence();
        for (std::size_t i = 0; i < kTotal; i += 8u) {
            const __m256 vf = aligned32
                ? _mm256_castsi256_ps(_mm256_stream_load_si256(reinterpret_cast<const __m256i *>(src_uma + i)))
                : _mm256_loadu_ps(src_uma + i);
            const __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_fp16 + i), vh);
        }
    }

    __attribute__((target("avx2,fma,f16c")))
    static float dot2048_fp16_avx2(const std::uint16_t * a_fp16, const float * b_aligned32) noexcept {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (unsigned i = 0; i < kHiddenDim; i += 32u) {
            const __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a_fp16 + i)));
            const __m256 a1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a_fp16 + i + 8u)));
            const __m256 a2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a_fp16 + i + 16u)));
            const __m256 a3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a_fp16 + i + 24u)));
            acc0 = _mm256_fmadd_ps(a0, _mm256_load_ps(b_aligned32 + i),       acc0);
            acc1 = _mm256_fmadd_ps(a1, _mm256_load_ps(b_aligned32 + i + 8u),  acc1);
            acc2 = _mm256_fmadd_ps(a2, _mm256_load_ps(b_aligned32 + i + 16u), acc2);
            acc3 = _mm256_fmadd_ps(a3, _mm256_load_ps(b_aligned32 + i + 24u), acc3);
        }
        __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        __m128 lo = _mm256_castps256_ps128(sum);
        __m128 hi = _mm256_extractf128_ps(sum, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        return _mm_cvtss_f32(s1);
    }

    __attribute__((target("avx2,fma")))
    static float dot2048_avx2(const float * a, const float * b) noexcept {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (unsigned i = 0; i < kHiddenDim; i += 32u) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),       _mm256_loadu_ps(b + i),       acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u),  _mm256_loadu_ps(b + i + 8u),  acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16u), _mm256_loadu_ps(b + i + 16u), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24u), _mm256_loadu_ps(b + i + 24u), acc3);
        }
        __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        __m128 lo = _mm256_castps256_ps128(sum);
        __m128 hi = _mm256_extractf128_ps(sum, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        return _mm_cvtss_f32(s1);
    }
#endif

    static float dot2048(const float * a, const float * b) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        return dot2048_avx2(a, b);
#else
        float s = 0.0f;
        for (unsigned i = 0; i < kHiddenDim; ++i) s += a[i] * b[i];
        return s;
#endif
    }

    void update_coact_pair(unsigned prev_il, unsigned prev_ex, unsigned next_ex) noexcept {
        if (prev_il + 1u >= kMaxLayers || prev_ex >= kNumExperts || next_ex >= kNumExperts) return;
        auto & cell = coact_[prev_il][prev_ex];
        std::uint32_t v = cell.load(std::memory_order_relaxed);
        std::uint8_t e0 = static_cast<std::uint8_t>(v & 0xFFu);
        std::uint8_t c0 = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
        std::uint8_t e1 = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
        std::uint8_t c1 = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
        if (c0 > 0u && e0 == next_ex) {
            if (c0 < 254u) ++c0;
        } else if (c1 > 0u && e1 == next_ex) {
            if (c1 < 254u) ++c1;
            if (c1 > c0) {
                std::swap(e0, e1);
                std::swap(c0, c1);
            }
        } else if (c0 == 0u) {
            e0 = static_cast<std::uint8_t>(next_ex);
            c0 = 1u;
        } else if (c1 == 0u) {
            e1 = static_cast<std::uint8_t>(next_ex);
            c1 = 1u;
        } else {
            --c1;
            if (c1 == 0u) {
                e1 = static_cast<std::uint8_t>(next_ex);
                c1 = 1u;
            }
        }
        const std::uint32_t nv =
            static_cast<std::uint32_t>(e0) |
            (static_cast<std::uint32_t>(c0) << 8) |
            (static_cast<std::uint32_t>(e1) << 16) |
            (static_cast<std::uint32_t>(c1) << 24);
        cell.store(nv, std::memory_order_relaxed);
    }

    void execute_reserved_job(const ReservedShadowJob & job, bool abort_if_superseded) noexcept {
        if (abort_if_superseded) {
            std::lock_guard<std::mutex> lk(mtx_);
            if (has_req_ || stop_) {
                ring_[job.slot] = {};
                cv_done_.notify_all();
                return;
            }
        }
        std::uint8_t * dst = ring_mem_ + std::size_t(job.slot) * kQ4Stride;
        const qwen_io_off_t foff = static_cast<qwen_io_off_t>(std::uint64_t(job.ex) * kQ4Stride);
        std::size_t done = 0;
        bool read_ok = true;
        while (done < kQ4Stride) {
            const ssize_t r = __real_pread(job.fd, dst + done, kQ4Stride - done, foff + qwen_io_off_t(done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { read_ok = false; break; }
            done += static_cast<std::size_t>(r);
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (read_ok) {
                ring_[job.slot].state = kReady;
                submitted_.fetch_add(1, std::memory_order_relaxed);
                if (job.is_prefill) {
                    prefill_submitted_.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                ring_[job.slot] = {};
            }
        }
        cv_done_.notify_all();
    }

    void helper_loop(unsigned h) noexcept {
        std::uint64_t seen_epoch = 0u;
        for (;;) {
            std::array<ReservedShadowJob, kPrefillK> local_jobs{};
            unsigned count = 0u;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_helpers_[h].wait(lk, [&] { return stop_ || helper_epoch_[h] != seen_epoch; });
                if (stop_) return;
                seen_epoch = helper_epoch_[h];
                local_jobs = helper_jobs_[h];
                count = helper_job_count_[h];
            }
            for (unsigned i = 0u; i < count; ++i) {
                execute_reserved_job(local_jobs[i], /*abort_if_superseded=*/(i > 0u));
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                helper_busy_[h] = false;
            }
            cv_done_.notify_all();
        }
    }

    void dispatch_reserved_jobs_4lane(
        const ReservedShadowJob * all_jobs,
        unsigned n_all) noexcept
    {
        if (!all_jobs || n_all == 0u) return;
        std::array<ReservedShadowJob, kPrefillK> main_jobs{};
        unsigned n_main_jobs = 0u;
        std::array<bool, kIoHelpers> woke{};
        bool any_woke = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            unsigned active_lanes = 1u;
            std::array<unsigned, kIoHelpers> usable_helpers{};
            unsigned n_usable = 0u;
            for (unsigned h = 0u; h < kIoHelpers; ++h) {
                if (helper_started_[h] && !helper_busy_[h]) {
                    usable_helpers[n_usable++] = h;
                    helper_job_count_[h] = 0u;
                }
            }
            active_lanes = 1u + std::min<unsigned>(n_usable, (n_all > 1u) ? (n_all - 1u) : 0u);
            for (unsigned j = 0u; j < n_all; ++j) {
                const unsigned lane = j % active_lanes;
                if (lane == 0u) {
                    main_jobs[n_main_jobs++] = all_jobs[j];
                } else {
                    const unsigned h = usable_helpers[lane - 1u];
                    helper_jobs_[h][helper_job_count_[h]++] = all_jobs[j];
                }
            }
            for (unsigned u = 0u; u + 1u < active_lanes; ++u) {
                const unsigned h = usable_helpers[u];
                if (helper_job_count_[h] > 0u) {
                    helper_busy_[h] = true;
                    ++helper_epoch_[h];
                    woke[h] = true;
                    any_woke = true;
                }
            }
        }
        for (unsigned h = 0u; h < kIoHelpers; ++h) {
            if (woke[h]) cv_helpers_[h].notify_one();
        }
        for (unsigned j = 0u; j < n_main_jobs; ++j) {
            execute_reserved_job(main_jobs[j], /*abort_if_superseded=*/(j > 0u));
        }
        if (any_woke) {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&] {
                for (unsigned h = 0u; h < kIoHelpers; ++h) {
                    if (woke[h] && helper_busy_[h]) return false;
                }
                return true;
            });
        }
    }

    void worker_loop() noexcept {
        alignas(32) std::array<float, kMaxRows * kHiddenDim> local_cur{};
        std::array<std::uint64_t, 4> local_uncached{};
        std::array<std::uint64_t, 4> local_uncached2{};
        std::array<std::int32_t, 32> local_cur_ids{};
        std::array<std::uint32_t, kNumExperts> local_prefill_freq{};
        for (;;) {
            unsigned cur_il = 0u;
            unsigned next_il = 0u;
            unsigned n_rows = 1u;
            unsigned n_cur_ids = 0u;
            bool is_prefill = false;
            bool has_pf_freq = false;
            bool has_next2 = false;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_req_.wait(lk, [&] { return stop_ || has_req_; });
                if (stop_) return;
                is_prefill = req_is_prefill_;
                cur_il = req_cur_il_;
                next_il = req_next_il_;
                local_uncached = req_uncached_bits_;
                local_uncached2 = req_uncached_bits2_;
                has_next2 = req_has_next2_;
                if (is_prefill) {
                    has_pf_freq = req_has_prefill_freq_;
                    if (has_pf_freq) local_prefill_freq = req_prefill_freq_;
                } else {
                    n_rows = std::clamp(req_n_rows_, 1u, kMaxRows);
                    n_cur_ids = std::min<unsigned>(req_n_cur_ids_, 32u);
                    local_cur_ids = req_cur_ids_;
                    std::memcpy(local_cur.data(), req_cur_.data(), std::size_t(n_rows) * kHiddenDim * sizeof(float));
                }
                has_req_ = false;
            }

            if (next_il >= kMaxLayers) continue;
            int pfd = -1;
            std::uint64_t dummy_off = 0;
            if (!qwen_resolve_qwen4_shadow_bundle_fd_and_offset(next_il, 0u, kQ4Stride, &pfd, &dummy_off) || pfd < 0) {
                continue;
            }

            struct Cand { float score; unsigned ex; };

            if (is_prefill) {
                std::array<Cand, kNumExperts> pf_cands{};
                unsigned n_pf = 0u;
                for (unsigned e = 0u; e < kNumExperts; ++e) {
                    if (((local_uncached[e >> 6] >> (e & 63u)) & 1ull) == 0ull) continue;
                    float sc = has_pf_freq ? static_cast<float>(local_prefill_freq[e]) : 0.0f;
                    // Reinforce with learned cross-layer co-activation hub inflow when prompt freq ties on cold chunk 0
                    if (next_il > 0u) {
                        const std::uint32_t cv = coact_[next_il - 1u][e].load(std::memory_order_relaxed);
                        sc += 0.01f * static_cast<float>((cv >> 8) & 0xFFu);
                    }
                    pf_cands[n_pf++] = { sc, e };
                }
                if (n_pf == 0u) continue;
                const unsigned take = std::min<unsigned>(n_pf, kPrefillK);
                if (n_pf > take) {
                    std::partial_sort(
                        pf_cands.begin(), pf_cands.begin() + take, pf_cands.begin() + n_pf,
                        [](const Cand & x, const Cand & y) {
                            if (x.score != y.score) return x.score > y.score;
                            return x.ex < y.ex;
                        });
                }
                // Sort chosen top-K experts by ascending expert ID (= ascending NVMe LBA!) before 4-lane striping!
                std::sort(
                    pf_cands.begin(), pf_cands.begin() + take,
                    [](const Cand & x, const Cand & y) { return x.ex < y.ex; });

                std::array<ReservedShadowJob, kPrefillK> all_jobs{};
                unsigned n_all = 0u;
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    if (!has_req_ && !stop_) {
                        for (unsigned p_idx = 0u; p_idx < take && n_all < kPrefillK; ++p_idx) {
                            const unsigned ex = pf_cands[p_idx].ex;
                            bool already = false;
                            for (unsigned s = 0u; s < kRingSlots; ++s) {
                                if (ring_[s].state != kEmpty && ring_[s].il == next_il && ring_[s].ex == ex) {
                                    already = true;
                                    break;
                                }
                            }
                            if (already) continue;
                            unsigned chosen_slot = kRingSlots;
                            for (unsigned tries = 0u; tries < kRingSlots; ++tries) {
                                const unsigned s = (ring_hand_ + tries) % kRingSlots;
                                if (ring_[s].state != kInFlight && ring_[s].state != kPinned) {
                                    chosen_slot = s;
                                    ring_hand_ = (s + 1u) % kRingSlots;
                                    break;
                                }
                            }
                            if (chosen_slot >= kRingSlots) break;
                            ring_[chosen_slot] = { next_il, ex, kInFlight, true, ++tick_ };
                            all_jobs[n_all++] = { pfd, chosen_slot, next_il, ex, true };
                        }
                    }
                }
                dispatch_reserved_jobs_4lane(all_jobs.data(), n_all);
                continue;
            }

            const bool has_uncached1 =
                ((local_uncached[0] | local_uncached[1] | local_uncached[2] | local_uncached[3]) != 0ull);
            const unsigned eval_rows = std::min<unsigned>(n_rows, kMaxRows);

            struct PickedLayerCand {
                float score;
                unsigned il;
                unsigned ex;
                int fd;
            };
            std::array<PickedLayerCand, kMaxRows * kRowTopM * 2u> all_picks{};
            unsigned n_all_picks = 0u;
            std::array<std::array<unsigned, 4>, kMaxRows> mid_top4{};
            std::array<unsigned, kMaxRows> mid_top4_cnt{};

            const float * w_next = routers_[next_il].w_gate.load(std::memory_order_relaxed);
            if (w_next) {
#if defined(__x86_64__) || defined(_M_X64)
                std::uint16_t * w_fp16_layer = w_fp16_mem_ + std::size_t(next_il) * kNumExperts * kHiddenDim;
                if (!w_fp16_ready_[next_il].load(std::memory_order_acquire)) {
                    cache_router_fp16_avx2(w_fp16_layer, w_next);
                    w_fp16_ready_[next_il].store(true, std::memory_order_release);
                }
#endif
                std::array<Cand, kNumExperts> row_cands{};
                std::array<std::uint64_t, 4> picked_bits{};

                for (unsigned r = 0; r < eval_rows; ++r) {
                    std::array<float, kNumExperts> coact_bonus{};
                    if (cur_il < kMaxLayers && n_cur_ids >= (r + 1u) * 8u) {
                        const std::int32_t * row_ids = local_cur_ids.data() + r * 8u;
                        for (unsigned k = 0; k < 5u; ++k) {
                            const int id = row_ids[k];
                            if (id < 0 || unsigned(id) >= kNumExperts) continue;
                            const std::uint32_t cv = coact_[cur_il][unsigned(id)].load(std::memory_order_relaxed);
                            const std::uint8_t c0 = static_cast<std::uint8_t>((cv >> 8) & 0xFFu);
                            const std::uint8_t c1 = static_cast<std::uint8_t>((cv >> 24) & 0xFFu);
                            if (c0 >= 2u) {
                                const unsigned t0 = cv & 0xFFu;
                                coact_bonus[t0] += 0.34f * std::min(1.0f, float(c0) * 0.0625f);
                            }
                            if (c1 >= 2u) {
                                const unsigned t1 = (cv >> 16) & 0xFFu;
                                coact_bonus[t1] += 0.24f * std::min(1.0f, float(c1) * 0.0625f);
                            }
                        }
                    }

                    const float * cur_row = local_cur.data() + std::size_t(r) * kHiddenDim;
#if defined(__x86_64__) || defined(_M_X64)
                    for (unsigned e = 0; e < kNumExperts; ++e) {
                        row_cands[e] = {
                            dot2048_fp16_avx2(w_fp16_layer + std::size_t(e) * kHiddenDim, cur_row) + coact_bonus[e],
                            e
                        };
                    }
#else
                    for (unsigned e = 0; e < kNumExperts; ++e) {
                        row_cands[e] = {
                            dot2048(w_next + std::size_t(e) * kHiddenDim, cur_row) + coact_bonus[e],
                            e
                        };
                    }
#endif
                    std::partial_sort(
                        row_cands.begin(), row_cands.begin() + kRowTopM, row_cands.end(),
                        [](const Cand & x, const Cand & y) { return x.score > y.score; });

                    for (unsigned m_i = 0u; m_i < 4u && m_i < kRowTopM; ++m_i) {
                        mid_top4[r][m_i] = row_cands[m_i].ex;
                    }
                    mid_top4_cnt[r] = 4u;

                    if (has_uncached1) {
                        const float row_top6_floor = row_cands[5].score;
                        for (unsigned rank = 0; rank < kRowTopM; ++rank) {
                            const unsigned ex = row_cands[rank].ex;
                            if (rank >= 6u && coact_bonus[ex] < 0.08f) continue;
                            if (((local_uncached[ex >> 6] >> (ex & 63u)) & 1ull) == 0ull) continue;
                            const std::uint64_t bit = 1ull << (ex & 63u);
                            if (picked_bits[ex >> 6] & bit) continue;
                            picked_bits[ex >> 6] |= bit;
                            const float rel_margin = (row_cands[rank].score - row_top6_floor) - (r >= 2u ? 0.04f : 0.0f) + 2.0f;
                            all_picks[n_all_picks++] = { rel_margin, next_il, ex, pfd };
                        }
                    }
                }
            }

            // 2-Layer Cascade (il + 2): when il + 1 is all-hit or leaves spare 4-lane prefetch slots (< 6 picks),
            // score il + 2 uncached experts via 2-hop co-activation (cur_il -> il+1 -> il+2) + residual router proxy!
            const unsigned next2_il = next_il + 1u;
            const bool has_uncached2 =
                has_next2 && next2_il < kMaxLayers &&
                ((local_uncached2[0] | local_uncached2[1] | local_uncached2[2] | local_uncached2[3]) != 0ull);
            if (has_uncached2 && n_all_picks < 6u) {
                int pfd2 = -1;
                std::uint64_t dummy_off2 = 0;
                const float * w_next2 = routers_[next2_il].w_gate.load(std::memory_order_relaxed);
                if (w_next2 && qwen_resolve_qwen4_shadow_bundle_fd_and_offset(next2_il, 0u, kQ4Stride, &pfd2, &dummy_off2) && pfd2 >= 0) {
#if defined(__x86_64__) || defined(_M_X64)
                    std::uint16_t * w_fp16_layer2 = w_fp16_mem_ + std::size_t(next2_il) * kNumExperts * kHiddenDim;
                    if (!w_fp16_ready_[next2_il].load(std::memory_order_acquire)) {
                        cache_router_fp16_avx2(w_fp16_layer2, w_next2);
                        w_fp16_ready_[next2_il].store(true, std::memory_order_release);
                    }
#endif
                    std::array<Cand, kNumExperts> row2_cands{};
                    std::array<std::uint64_t, 4> picked2_bits{};
                    for (unsigned r = 0u; r < eval_rows; ++r) {
                        std::array<float, kNumExperts> coact2_bonus{};
                        for (unsigned m_i = 0u; m_i < mid_top4_cnt[r]; ++m_i) {
                            const unsigned mid_ex = mid_top4[r][m_i];
                            const std::uint32_t cv2 = coact_[next_il][mid_ex].load(std::memory_order_relaxed);
                            const std::uint8_t c0 = static_cast<std::uint8_t>((cv2 >> 8) & 0xFFu);
                            const std::uint8_t c1 = static_cast<std::uint8_t>((cv2 >> 24) & 0xFFu);
                            if (c0 >= 2u) {
                                coact2_bonus[cv2 & 0xFFu] += 0.30f * std::min(1.0f, float(c0) * 0.0625f);
                            }
                            if (c1 >= 2u) {
                                coact2_bonus[(cv2 >> 16) & 0xFFu] += 0.20f * std::min(1.0f, float(c1) * 0.0625f);
                            }
                        }
                        const float * cur_row = local_cur.data() + std::size_t(r) * kHiddenDim;
#if defined(__x86_64__) || defined(_M_X64)
                        for (unsigned e = 0u; e < kNumExperts; ++e) {
                            row2_cands[e] = {
                                dot2048_fp16_avx2(w_fp16_layer2 + std::size_t(e) * kHiddenDim, cur_row) + coact2_bonus[e],
                                e
                            };
                        }
#else
                        for (unsigned e = 0u; e < kNumExperts; ++e) {
                            row2_cands[e] = {
                                dot2048(w_next2 + std::size_t(e) * kHiddenDim, cur_row) + coact2_bonus[e],
                                e
                            };
                        }
#endif
                        std::partial_sort(
                            row2_cands.begin(), row2_cands.begin() + 6u, row2_cands.end(),
                            [](const Cand & x, const Cand & y) { return x.score > y.score; });
                        const float row2_floor = row2_cands[4].score;
                        for (unsigned rank = 0u; rank < 5u; ++rank) {
                            const unsigned ex2 = row2_cands[rank].ex;
                            if (rank >= 4u && coact2_bonus[ex2] < 0.10f) continue;
                            if (((local_uncached2[ex2 >> 6] >> (ex2 & 63u)) & 1ull) == 0ull) continue;
                            const std::uint64_t bit = 1ull << (ex2 & 63u);
                            if (picked2_bits[ex2 >> 6] & bit) continue;
                            picked2_bits[ex2 >> 6] |= bit;
                            const float rel_margin = (row2_cands[rank].score - row2_floor) - (r >= 2u ? 0.05f : 0.0f);
                            all_picks[n_all_picks++] = { rel_margin, next2_il, ex2, pfd2 };
                        }
                    }
                }
            }

            if (n_all_picks > 1u) {
                std::sort(
                    all_picks.begin(), all_picks.begin() + n_all_picks,
                    [](const PickedLayerCand & x, const PickedLayerCand & y) { return x.score > y.score; });
            }

            std::array<ReservedShadowJob, kPrefillK> all_jobs{};
            unsigned n_all = 0u;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (!has_req_ && !stop_) {
                    for (unsigned p_idx = 0; p_idx < n_all_picks && n_all < kShadowK; ++p_idx) {
                        const unsigned tgt_il = all_picks[p_idx].il;
                        const unsigned ex = all_picks[p_idx].ex;
                        const int tgt_fd = all_picks[p_idx].fd;
                        bool already = false;
                        for (unsigned s = 0; s < kRingSlots; ++s) {
                            if (ring_[s].state != kEmpty && ring_[s].il == tgt_il && ring_[s].ex == ex) {
                                already = true;
                                break;
                            }
                        }
                        if (already) continue;
                        unsigned chosen_slot = kRingSlots;
                        for (unsigned tries = 0; tries < kRingSlots; ++tries) {
                            const unsigned s = (ring_hand_ + tries) % kRingSlots;
                            if (ring_[s].state != kInFlight && ring_[s].state != kPinned) {
                                chosen_slot = s;
                                ring_hand_ = (s + 1u) % kRingSlots;
                                break;
                            }
                        }
                        if (chosen_slot >= kRingSlots) break;
                        ring_[chosen_slot] = { tgt_il, ex, kInFlight, false, ++tick_ };
                        all_jobs[n_all++] = { tgt_fd, chosen_slot, tgt_il, ex, false };
                    }
                }
            }
            dispatch_reserved_jobs_4lane(all_jobs.data(), n_all);
        }
    }

public:
    QwenShadowPrefetchRing() = default;
    ~QwenShadowPrefetchRing() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_req_.notify_all();
        for (auto & cv : cv_helpers_) cv.notify_all();
        if (worker_.joinable()) worker_.join();
        for (auto & t : io_helpers_) {
            if (t.joinable()) t.join();
        }
#if QWEN_BUNDLE_HAS_PS5_DIRECT_MEM
        if (flex_mmap_base_ && flex_mmap_cap_) {
            (void)::munmap(flex_mmap_base_, flex_mmap_cap_);
            flex_mmap_base_ = nullptr;
            flex_mmap_cap_ = 0u;
        } else {
            if (ring_mem_ && direct_cap_) {
                (void)sceKernelMunmap(ring_mem_, direct_cap_);
            }
            if (direct_phys_ >= 0 && direct_cap_) {
                (void)sceKernelReleaseDirectMemory(direct_phys_, direct_cap_);
            }
        }
        ring_mem_ = nullptr;
        w_fp16_mem_ = nullptr;
        direct_phys_ = -1;
        direct_cap_ = 0u;
#else
        if (ring_mem_) {
#if defined(_WIN32)
            _aligned_free(ring_mem_);
#else
            std::free(ring_mem_);
#endif
            ring_mem_ = nullptr;
        }
        if (w_fp16_mem_) {
#if defined(_WIN32)
            _aligned_free(w_fp16_mem_);
#else
            std::free(w_fp16_mem_);
#endif
            w_fp16_mem_ = nullptr;
        }
#endif
    }

    void register_router(unsigned il, const float * w_gate_uma, const float * cur_uma, unsigned n_rows) noexcept {
        if (il >= kMaxLayers || !w_gate_uma || !cur_uma || n_rows == 0u) return;
        const float * prev_w = routers_[il].w_gate.exchange(w_gate_uma, std::memory_order_relaxed);
        if (prev_w != nullptr && prev_w != w_gate_uma) {
            w_fp16_ready_[il].store(false, std::memory_order_release);
        }
        routers_[il].cur.store(cur_uma, std::memory_order_relaxed);
        routers_[il].n_rows.store(n_rows, std::memory_order_relaxed);
    }

    void observe_layer_routes(unsigned il, const std::int32_t * cur_ids, unsigned n_ids) noexcept {
        if (il >= kMaxLayers || !cur_ids || n_ids < 8u || n_ids > 32u || (n_ids % 8u) != 0u) {
            last_obs_il_ = 0xFFFFFFFFu;
            last_obs_n_ids_ = 0u;
            return;
        }
        if (last_obs_il_ + 1u == il && last_obs_n_ids_ == n_ids) {
            const unsigned rows = n_ids / 8u;
            for (unsigned r = 0; r < rows; ++r) {
                const std::int32_t * prev_r = last_obs_ids_.data() + r * 8u;
                const std::int32_t * cur_r  = cur_ids + r * 8u;
                for (unsigned kp = 0; kp < 4u; ++kp) {
                    const int pe = prev_r[kp];
                    if (pe < 0 || unsigned(pe) >= kNumExperts) continue;
                    for (unsigned kc = 0; kc < 4u; ++kc) {
                        const int ce = cur_r[kc];
                        if (ce >= 0 && unsigned(ce) < kNumExperts) {
                            update_coact_pair(il - 1u, unsigned(pe), unsigned(ce));
                        }
                    }
                }
            }
        }
        std::memcpy(last_obs_ids_.data(), cur_ids, n_ids * sizeof(std::int32_t));
        last_obs_il_ = il;
        last_obs_n_ids_ = n_ids;
    }

    void kick_next_layer_cascade(
        unsigned cur_il,
        unsigned next_il,
        std::size_t bundle_stride,
        const std::int32_t * next_slot_map,
        const std::int32_t * next2_slot_map,
        unsigned n_expert,
        unsigned cur_layer_misses,
        bool allow_ahead_heat) noexcept
    {
        if (cur_il >= kMaxLayers || next_il >= kMaxLayers ||
            bundle_stride != kQ4Stride || !next_slot_map || n_expert != kNumExperts) {
            return;
        }
        if (cur_layer_misses >= 1u) {
            layer_miss_heat_[cur_il].store(4u, std::memory_order_relaxed);
        } else {
            const std::uint8_t prev_h = layer_miss_heat_[cur_il].load(std::memory_order_relaxed);
            if (prev_h > 0u) {
                layer_miss_heat_[cur_il].store(static_cast<std::uint8_t>(prev_h - 1u), std::memory_order_relaxed);
            }
        }
        if (cur_layer_misses < 1u) {
            if (!allow_ahead_heat) return;
            const bool next_hot = (layer_miss_heat_[next_il].load(std::memory_order_relaxed) > 0u) ||
                                  (next_il + 1u < kMaxLayers &&
                                   layer_miss_heat_[next_il + 1u].load(std::memory_order_relaxed) > 0u);
            if (!next_hot) return;
        }
        const float * cur_ptr = routers_[cur_il].cur.load(std::memory_order_relaxed);
        const float * w_next  = routers_[next_il].w_gate.load(std::memory_order_relaxed);
        const unsigned n_rows = std::clamp(routers_[cur_il].n_rows.load(std::memory_order_relaxed), 1u, kMaxRows);
        if (!cur_ptr || !w_next) return;
        if (g_direct_bundle_part_fd_plus1[next_il].load(std::memory_order_relaxed) <= 0) return;

        std::array<std::uint64_t, 4> uncached{};
        for (unsigned e = 0; e < kNumExperts; ++e) {
            if (next_slot_map[e] < 0) {
                uncached[e >> 6] |= (1ull << (e & 63u));
            }
        }
        std::array<std::uint64_t, 4> uncached2{};
        bool has_next2 = false;
        if (next2_slot_map && next_il + 1u < kMaxLayers &&
            g_direct_bundle_part_fd_plus1[next_il + 1u].load(std::memory_order_relaxed) > 0 &&
            routers_[next_il + 1u].w_gate.load(std::memory_order_relaxed) != nullptr) {
            for (unsigned e = 0; e < kNumExperts; ++e) {
                if (next2_slot_map[e] < 0) {
                    uncached2[e >> 6] |= (1ull << (e & 63u));
                }
            }
            has_next2 = ((uncached2[0] | uncached2[1] | uncached2[2] | uncached2[3]) != 0ull);
        }
        const bool has_unc1 = ((uncached[0] | uncached[1] | uncached[2] | uncached[3]) != 0ull);
        if (!has_unc1 && !has_next2) {
            return; // Both next_il and next_il + 1 are 100% cached!
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!ensure_started_locked()) return;
            req_is_prefill_ = false;
            req_cur_il_ = cur_il;
            req_next_il_ = next_il;
            req_n_rows_ = n_rows;
            if (last_obs_il_ == cur_il && last_obs_n_ids_ <= 32u) {
                req_n_cur_ids_ = last_obs_n_ids_;
                req_cur_ids_ = last_obs_ids_;
            } else {
                req_n_cur_ids_ = 0u;
            }
            req_uncached_bits_ = uncached;
            req_uncached_bits2_ = uncached2;
            req_has_next2_ = has_next2;
#if defined(__x86_64__) || defined(_M_X64)
            for (unsigned r = 0; r < n_rows; ++r) {
                stream_copy_f32_2048_avx2(req_cur_.data() + std::size_t(r) * kHiddenDim, cur_ptr + std::size_t(r) * kHiddenDim);
            }
#else
            std::memcpy(req_cur_.data(), cur_ptr, std::size_t(n_rows) * kHiddenDim * sizeof(float));
#endif
            has_req_ = true;
        }
        cv_req_.notify_one();
    }

    void kick_next_layer(
        unsigned cur_il,
        unsigned next_il,
        std::size_t bundle_stride,
        const std::int32_t * next_slot_map,
        unsigned n_expert,
        unsigned cur_layer_misses) noexcept
    {
        kick_next_layer_cascade(
            cur_il, next_il, bundle_stride, next_slot_map, nullptr, n_expert, cur_layer_misses, false);
    }

    struct CoactFileHeader {
        char magic[8];
        std::uint32_t version;
        std::uint32_t n_layers;
        std::uint32_t n_experts;
        std::uint32_t non_zero_cells;
        std::uint64_t checksum;
    };

    static std::uint64_t coact_fnv1a64(const void * data, std::size_t n) noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        const auto * p = static_cast<const std::uint8_t *>(data);
        for (std::size_t i = 0; i < n; ++i) {
            h ^= static_cast<std::uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    bool save_coact(const char * path) const noexcept {
        if (!path || !*path) return false;
        std::array<std::uint32_t, kMaxLayers * kNumExperts> flat{};
        std::uint32_t non_zero = 0u;
        for (unsigned il = 0u; il < kMaxLayers; ++il) {
            for (unsigned ex = 0u; ex < kNumExperts; ++ex) {
                const std::uint32_t v = coact_[il][ex].load(std::memory_order_relaxed);
                flat[il * kNumExperts + ex] = v;
                if (v != 0u) ++non_zero;
            }
        }
        if (non_zero < 64u) return false;
        CoactFileHeader hdr{};
        std::memcpy(hdr.magic, "Q4COAC01", 8u);
        hdr.version = 1u;
        hdr.n_layers = kMaxLayers;
        hdr.n_experts = kNumExperts;
        hdr.non_zero_cells = non_zero;
        hdr.checksum = coact_fnv1a64(flat.data(), sizeof(flat));

        char tmp_path[512];
        const int sn = std::snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
        if (sn <= 0 || std::size_t(sn) >= sizeof(tmp_path)) return false;
        (void)std::remove(tmp_path);
#if defined(_WIN32)
        const int fd = ::_open(tmp_path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, 0644);
#else
        const int fd = __real_open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
#endif
        if (fd < 0) return false;
        auto wr_all = [&](const void * src, std::size_t len) noexcept -> bool {
            const auto * p = static_cast<const std::uint8_t *>(src);
            std::size_t done = 0u;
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
        const bool ok = wr_all(&hdr, sizeof(hdr)) && wr_all(flat.data(), sizeof(flat));
#if defined(_WIN32)
        ::_close(fd);
#else
        __real_close(fd);
#endif
        if (!ok) {
            (void)std::remove(tmp_path);
            return false;
        }
        if (std::rename(tmp_path, path) != 0) {
            (void)std::remove(path);
            if (std::rename(tmp_path, path) != 0) {
                (void)std::remove(tmp_path);
                return false;
            }
        }
        return true;
    }

    bool load_coact(const char * path) noexcept {
        if (!path || !*path) return false;
#if defined(_WIN32)
        const int fd = ::_open(path, _O_RDONLY | _O_BINARY);
#else
        const int fd = __real_open(path, O_RDONLY, 0);
#endif
        if (fd < 0) return false;
        auto rd_all = [&](void * dst, std::size_t len) noexcept -> bool {
            auto * p = static_cast<std::uint8_t *>(dst);
            std::size_t done = 0u;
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
        CoactFileHeader hdr{};
        std::array<std::uint32_t, kMaxLayers * kNumExperts> flat{};
        const bool ok = rd_all(&hdr, sizeof(hdr)) &&
                        std::memcmp(hdr.magic, "Q4COAC01", 8u) == 0 &&
                        hdr.version == 1u &&
                        hdr.n_layers == kMaxLayers &&
                        hdr.n_experts == kNumExperts &&
                        rd_all(flat.data(), sizeof(flat)) &&
                        coact_fnv1a64(flat.data(), sizeof(flat)) == hdr.checksum;
#if defined(_WIN32)
        ::_close(fd);
#else
        __real_close(fd);
#endif
        if (!ok) return false;
        for (unsigned il = 0u; il < kMaxLayers; ++il) {
            for (unsigned ex = 0u; ex < kNumExperts; ++ex) {
                coact_[il][ex].store(flat[il * kNumExperts + ex], std::memory_order_relaxed);
            }
        }
        return true;
    }

    void kick_prefill_next_layer(
        unsigned next_il,
        std::size_t bundle_stride,
        const std::int32_t * next_slot_map,
        unsigned n_expert,
        const std::uint32_t * next_freq_hint) noexcept
    {
        if (next_il >= kMaxLayers || bundle_stride != kQ4Stride || !next_slot_map || n_expert != kNumExperts) {
            return;
        }
        if (g_direct_bundle_part_fd_plus1[next_il].load(std::memory_order_relaxed) <= 0) return;

        std::array<std::uint64_t, 4> uncached{};
        for (unsigned e = 0; e < kNumExperts; ++e) {
            if (next_slot_map[e] < 0) {
                uncached[e >> 6] |= (1ull << (e & 63u));
            }
        }
        if ((uncached[0] | uncached[1] | uncached[2] | uncached[3]) == 0ull) {
            return;
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!ensure_started_locked()) return;
            req_is_prefill_ = true;
            req_cur_il_ = (next_il > 0u) ? (next_il - 1u) : 0u;
            req_next_il_ = next_il;
            req_uncached_bits_ = uncached;
            req_has_prefill_freq_ = (next_freq_hint != nullptr);
            if (next_freq_hint != nullptr) {
                std::memcpy(req_prefill_freq_.data(), next_freq_hint, kNumExperts * sizeof(std::uint32_t));
            }
            has_req_ = true;
        }
        cv_req_.notify_one();
    }

    bool pin_prefetched(
        unsigned il,
        unsigned ex,
        std::size_t role_bytes,
        const std::uint8_t ** out_src,
        unsigned * out_ring_slot,
        bool * out_was_prefill = nullptr) noexcept
    {
        if (il >= kMaxLayers || ex >= kNumExperts || role_bytes * 3u != kQ4Stride ||
            !out_src || !out_ring_slot || !thread_started_) {
            return false;
        }
        const std::uint8_t * src = nullptr;
        unsigned hit_slot = kRingSlots;
        bool was_pf = false;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            for (;;) {
                int found_inflight = -1;
                for (unsigned s = 0; s < kRingSlots; ++s) {
                    if (ring_[s].il == il && ring_[s].ex == ex) {
                        if (ring_[s].state == kReady) {
                            hit_slot = s;
                            was_pf = ring_[s].is_prefill;
                            src = ring_mem_ + std::size_t(s) * kQ4Stride;
                            ring_[s].state = kPinned;
                            break;
                        }
                        if (ring_[s].state == kInFlight) {
                            found_inflight = static_cast<int>(s);
                        }
                    }
                }
                if (src != nullptr || found_inflight < 0) break;
                cv_done_.wait(lk);
            }
        }
        if (!src) return false;
        *out_src = src;
        *out_ring_slot = hit_slot;
        if (out_was_prefill) *out_was_prefill = was_pf;
        return true;
    }

    void release_pinned(unsigned ring_slot, bool count_prefill_override = false) noexcept {
        if (ring_slot >= kRingSlots) return;
        bool was_pf = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            was_pf = ring_[ring_slot].is_prefill || count_prefill_override;
            ring_[ring_slot] = {};
        }
        cv_done_.notify_all();
        hits_.fetch_add(1, std::memory_order_relaxed);
        if (was_pf) {
            prefill_hits_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    bool try_consume(
        unsigned il,
        unsigned ex,
        std::size_t role_bytes,
        std::uint8_t * dst0,
        std::uint8_t * dst1,
        std::uint8_t * dst2) noexcept
    {
        if (!dst0 || !dst1 || !dst2) return false;
        const std::uint8_t * src = nullptr;
        unsigned hit_slot = kRingSlots;
        bool was_pf = false;
        if (!pin_prefetched(il, ex, role_bytes, &src, &hit_slot, &was_pf)) {
            return false;
        }

        std::memcpy(dst0, src,                   role_bytes);
        std::memcpy(dst1, src + role_bytes,      role_bytes);
        std::memcpy(dst2, src + 2u * role_bytes, role_bytes);

        release_pinned(hit_slot, was_pf);
        return true;
    }

    std::uint64_t submitted() const noexcept { return submitted_.load(std::memory_order_relaxed); }
    std::uint64_t hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    std::uint64_t prefill_submitted() const noexcept { return prefill_submitted_.load(std::memory_order_relaxed); }
    std::uint64_t prefill_hits() const noexcept { return prefill_hits_.load(std::memory_order_relaxed); }
    bool flex_backed() const noexcept { return flex_backed_.load(std::memory_order_relaxed); }
};

static QwenShadowPrefetchRing g_shadow_prefetch_ring;

} // namespace

extern "C" int __wrap_open(const char * path, int flags, ...) {
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = static_cast<mode_t>(va_arg(ap, int));
        va_end(ap);
    }
    const int fd = __real_open(path, flags, mode);
    if (fd >= 0 && (flags & (O_WRONLY | O_RDWR)) == 0) {
        const int part = parse_full_bundle_part_index(path);
        if (part >= 0 && ((flags & O_DIRECT) != 0 || part >= 66)) {
            int expected = 0;
            g_direct_bundle_part_fd_plus1[part].compare_exchange_strong(expected, fd + 1, std::memory_order_acq_rel);
        }
    }
    return fd;
}

extern "C" int __wrap_close(int fd) {
    if (fd >= 0) {
        for (int i = 0; i < kCapturedBundleSlotCount; ++i) {
            int expected = fd + 1;
            g_direct_bundle_part_fd_plus1[i].compare_exchange_strong(expected, 0, std::memory_order_acq_rel);
        }
        for (std::size_t i = 0; i < g_shadow_bundle_part_fd_plus1.size(); ++i) {
            int expected = fd + 1;
            g_shadow_bundle_part_fd_plus1[i].compare_exchange_strong(expected, 0, std::memory_order_acq_rel);
        }
    }
    return __real_close(fd);
}

#if defined(__GNUC__) || defined(__clang__)
#define QWEN_BUNDLE_EXPORT __attribute__((visibility("default")))
#else
#define QWEN_BUNDLE_EXPORT
#endif

extern "C" QWEN_BUNDLE_EXPORT void qwen_register_shadow_bundle_fd(unsigned il, int fd) noexcept {
    if (il < g_shadow_bundle_part_fd_plus1.size()) {
        g_shadow_bundle_part_fd_plus1[il].store((fd >= 0) ? (fd + 1) : 0, std::memory_order_release);
    }
}

extern "C" QWEN_BUNDLE_EXPORT std::uint8_t * qwen_resolve_vk_uma_tensor_base(
    ggml_tensor * tensor, std::size_t * out_avail_bytes) noexcept
{
    return resolve_vk_direct_bank_base(tensor, out_avail_bytes);
}

extern "C" ssize_t __wrap_pread(int fd, void * buf, std::size_t nbyte, qwen_io_off_t offset) {
    if (g_direct_bundle_shared_window.load(std::memory_order_relaxed) == nullptr &&
        buf != nullptr && nbyte == 16384u && fd >= 0 &&
        (reinterpret_cast<std::uintptr_t>(buf) & 16383u) == 0u) {
        const int p0_plus1 = g_direct_bundle_part_fd_plus1[0].load(std::memory_order_acquire);
        if (p0_plus1 > 0 && fd == p0_plus1 - 1) {
            void * expected = nullptr;
            g_direct_bundle_shared_window.compare_exchange_strong(expected, buf, std::memory_order_acq_rel);
        }
    }
    return __real_pread(fd, buf, nbyte, offset);
}

extern "C" void qwen_direct_bundle_io_stats(QwenDirectBundleIoStats * out) {
    if (!out) return;
    out->batches = g_direct_bundle_batches.load(std::memory_order_relaxed);
    out->preadv_zero_copy_bundles = g_direct_bundle_preadv_ok.load(std::memory_order_relaxed);
    out->worker_parallel_bundles = g_direct_bundle_worker_parallel_ok.load(std::memory_order_relaxed);
    out->fallback_bundles = g_direct_bundle_fallback.load(std::memory_order_relaxed);
    out->first_preadv_errno = g_direct_bundle_first_preadv_errno.load(std::memory_order_relaxed);
    std::uint32_t fds = 0;
    for (int i = 0; i < kCapturedBundleSlotCount; ++i) {
        if (g_direct_bundle_part_fd_plus1[i].load(std::memory_order_relaxed) > 0) ++fds;
    }
    out->captured_fds = fds;
    out->has_shared_window = (g_direct_bundle_shared_window.load(std::memory_order_relaxed) != nullptr);
    out->bank_ptrs_verified = g_direct_bundle_bank_ptrs_verified.load(std::memory_order_relaxed);
    out->shadow_prefetch_submitted = g_shadow_prefetch_ring.submitted();
    out->shadow_prefetch_hits = g_shadow_prefetch_ring.hits();
    out->prefill_prefetch_submitted = g_shadow_prefetch_ring.prefill_submitted();
    out->prefill_prefetch_hits = g_shadow_prefetch_ring.prefill_hits();
    out->shadow_ring_flex_backed = g_shadow_prefetch_ring.flex_backed();
}

extern "C" __attribute__((visibility("default"))) void qwen_shadow_register_layer_router(
    unsigned il, const float * w_gate_uma, const float * cur_uma, unsigned n_rows) noexcept
{
    g_shadow_prefetch_ring.register_router(il, w_gate_uma, cur_uma, n_rows);
}

extern "C" __attribute__((visibility("default"))) void qwen_shadow_observe_layer_routes(
    unsigned il, const std::int32_t * cur_ids, unsigned n_ids) noexcept
{
    g_shadow_prefetch_ring.observe_layer_routes(il, cur_ids, n_ids);
}

extern "C" __attribute__((visibility("default"))) void qwen_shadow_kick_next_layer(
    unsigned cur_il, unsigned next_il, std::size_t bundle_stride,
    const std::int32_t * next_slot_map, unsigned n_expert, unsigned cur_layer_misses) noexcept
{
    g_shadow_prefetch_ring.kick_next_layer(cur_il, next_il, bundle_stride, next_slot_map, n_expert, cur_layer_misses);
}

extern "C" __attribute__((visibility("default"))) void qwen_shadow_kick_next_layer_cascade(
    unsigned cur_il, unsigned next_il, std::size_t bundle_stride,
    const std::int32_t * next_slot_map, const std::int32_t * next2_slot_map,
    unsigned n_expert, unsigned cur_layer_misses) noexcept
{
    g_shadow_prefetch_ring.kick_next_layer_cascade(
        cur_il, next_il, bundle_stride, next_slot_map, next2_slot_map, n_expert, cur_layer_misses, true);
}

extern "C" __attribute__((visibility("default"))) bool qwen_shadow_save_coact(const char * path) noexcept {
    return g_shadow_prefetch_ring.save_coact(path);
}

extern "C" __attribute__((visibility("default"))) bool qwen_shadow_load_coact(const char * path) noexcept {
    return g_shadow_prefetch_ring.load_coact(path);
}

extern "C" __attribute__((visibility("default"))) void qwen_shadow_kick_prefill_next_layer(
    unsigned next_il, std::size_t bundle_stride,
    const std::int32_t * next_slot_map, unsigned n_expert,
    const std::uint32_t * next_freq_hint) noexcept
{
    g_shadow_prefetch_ring.kick_prefill_next_layer(next_il, bundle_stride, next_slot_map, n_expert, next_freq_hint);
}

extern "C" __attribute__((visibility("default"))) bool qwen_shadow_try_consume_prefetched(
    unsigned il, unsigned ex, std::size_t role_bytes,
    std::uint8_t * dst0, std::uint8_t * dst1, std::uint8_t * dst2) noexcept
{
    return g_shadow_prefetch_ring.try_consume(il, ex, role_bytes, dst0, dst1, dst2);
}

extern "C" __attribute__((visibility("default"))) bool qwen_shadow_pin_prefetched(
    unsigned il, unsigned ex, std::size_t role_bytes,
    const std::uint8_t ** out_src, unsigned * out_ring_slot) noexcept
{
    return g_shadow_prefetch_ring.pin_prefetched(il, ex, role_bytes, out_src, out_ring_slot);
}

extern "C" __attribute__((visibility("default"))) void qwen_shadow_release_pinned(
    unsigned ring_slot, bool is_prefill) noexcept
{
    g_shadow_prefetch_ring.release_pinned(ring_slot, is_prefill);
}
