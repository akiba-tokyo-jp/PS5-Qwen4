// SPDX-License-Identifier: MIT
// Layer-wide 8-core zero-copy O_DIRECT preadv scatter-DMA engine for Qwen4 Q4_0 ("Q4EXQ401",
// 1,769,472 B stride, 40 parts) and Q2 ("Q4EXQ201", 983,040 B stride, 40 parts) expert bundles,
// plus backward-compatible support for 66-part Q2 bundles.

#include "direct_gpu_bundle_io.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <memory>
#include <mutex>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>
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

    bool execute_batch(const DirectBundleJob * jobs, unsigned count, std::uint8_t * shared_window) {
        if (!jobs || count == 0) return false;
        if (!shared_window) {
            shared_window = qwen_get_or_alloc_direct_bundle_window();
            if (!shared_window) return false;
        }
        if (count == 1) {
            if (!execute_one_job(jobs[0], shared_window)) return false;
            g_direct_bundle_batches.fetch_add(1, std::memory_order_relaxed);
            return true;
        }

        const unsigned max_lanes =
            (g_direct_bundle_preadv_mode.load(std::memory_order_relaxed) == 3) ? 4u : kMaxLanes;
        const unsigned total_lanes = std::min<unsigned>(count, max_lanes);
        const unsigned wake_n = total_lanes - 1u;

        {
            std::lock_guard<std::mutex> lk(mtx_);
            ensure_started();
            jobs_ = jobs;
            job_count_ = count;
            active_lanes_ = total_lanes;
            active_workers_ = wake_n;
            window_base_ = shared_window;
            for (unsigned lane = 0; lane < total_lanes; ++lane) {
                stripes_[lane].cursor.store((lane * count) / total_lanes, std::memory_order_relaxed);
                stripes_[lane].end = ((lane + 1u) * count) / total_lanes;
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
};

static DirectGpuBundlePool g_direct_bundle_pool;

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
    }
    return __real_close(fd);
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
}
