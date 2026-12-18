// SPDX-License-Identifier: MIT
// PS5-Qwen4 (Title PPSA99194, :8087) bounded Direct O_DIRECT model source owner,
// 4-worker StreamingReadPool + ImmutableRowCache (256 B PLE & 4096 B embedding rows),
// load-only 64 MiB fenced GPU upload hook, and 7.00 GiB post-load DeviceBufferBudget.

#include "qwen4_mapped_source_reader.private.h"
#include "mapped_source_bridge.h"
#include "mapped_copy.h"
#include "padded_cache_bridge.h"
#include "paired_source_io.h"
#include "streaming_read_pool.h"
#include "device_buffer_budget.h"
#include "resident_phase_vm.h"
#include "system_memory.h"
#include "source_contention.h"
#include "direct_metadata.h"
#include "logical_source_bridge.h"
#include "predictive_cache_bridge.h"
#include "six_bank_refill.h"
#include "expert_q2_sparse.h"
#include "throughput_options.h"
#include "scheduler_slot_maps.h"
#include "native_gpu.h"

#include <ps5platform/kernel.h>
#include <ps5platform/heap.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

namespace {
std::atomic<bool> resident_VM_scope{false};

class NativeReads final : public qwen_app::SourceReadOps {
    std::unique_ptr<qwen_app::PairedSourceIO> parallel_;
    std::unique_ptr<qwen_app::StreamingReadPool> stream_pool_;
    std::unique_ptr<qwen_app::SourceContentionMonitor> probe_;
    bool selected_schedule_ = false;
    static constexpr std::size_t kMaxLaneFdGroups = 4;
    std::array<std::atomic<int>, kMaxLaneFdGroups> lane_primary_{};
    std::array<std::array<std::atomic<int>, 4>, kMaxLaneFdGroups> lane_fds_{};
    std::array<std::string, kMaxLaneFdGroups> lane_paths_{};
    std::mutex lane_open_mtx_;
public:
    NativeReads() noexcept {
        for (std::size_t i = 0; i < kMaxLaneFdGroups; ++i) {
            lane_primary_[i].store(-1, std::memory_order_relaxed);
            for (unsigned l = 0; l < 4; ++l) {
                lane_fds_[i][l].store(-1, std::memory_order_relaxed);
            }
        }
    }
    int resolve_lane_fd(unsigned lane, int primary_fd) noexcept {
        const unsigned idx = lane & 3u;
        if (idx == 0u || primary_fd < 0) return primary_fd;
        for (std::size_t i = 0; i < kMaxLaneFdGroups; ++i) {
            if (lane_primary_[i].load(std::memory_order_acquire) == primary_fd) {
                int lfd = lane_fds_[i][idx].load(std::memory_order_acquire);
                if (lfd >= 0) return lfd;
                if (lfd == -1) {
                    std::lock_guard<std::mutex> lk(lane_open_mtx_);
                    if (lane_primary_[i].load(std::memory_order_acquire) != primary_fd) break;
                    lfd = lane_fds_[i][idx].load(std::memory_order_relaxed);
                    if (lfd == -1 && !lane_paths_[i].empty()) {
                        struct stat st_p{};
                        int extra = open(lane_paths_[i].c_str(), O_RDONLY | O_NOFOLLOW | O_DIRECT);
                        if (extra >= 0) {
                            struct stat st_e{};
                            if (fstat(primary_fd, &st_p) != 0 || fstat(extra, &st_e) != 0 ||
                                st_p.st_dev != st_e.st_dev || st_p.st_ino != st_e.st_ino) {
                                (void)close(extra);
                                extra = -2;
                            }
                        } else {
                            extra = -2;
                        }
                        lane_fds_[i][idx].store(extra, std::memory_order_release);
                        lfd = extra;
                    }
                }
                return lfd >= 0 ? lfd : primary_fd;
            }
        }
        return primary_fd;
    }
    void require_metadata_idle() {
        if (parallel_) parallel_->require_completed();
        if (stream_pool_) stream_pool_->require_completed();
    }
    void enable_selected_schedule() {
        if (!parallel_ || selected_schedule_ || probe_)
            throw std::runtime_error("The selected source schedule requires a fresh admitted worker");
        selected_schedule_ = true;
    }
    void start_completed_trace_probe() {
        if (!parallel_ || probe_) throw std::runtime_error("A fresh, completed source diagnostic owner is required");
        probe_ = std::make_unique<qwen_app::SourceContentionMonitor>();
        probe_->start();
    }
    void probe_completed_pair(unsigned round, unsigned mode, unsigned index,
            const std::array<qwen_app::SourceReadRequest, 2> & requests,
            const std::array<std::uint64_t, 2> & expected, const qwen_app::CompletedSourcePair & key) {
        probe_->begin_pair(round, mode, index, requests, expected, key);
        std::array<std::int64_t, 2> got{};
        if (mode == 0 || mode == 2) got = parallel_->read(requests);
        else for (unsigned i = 0; i < 2; ++i)
            got[i] = read_at(requests[i].fd, requests[i].target, requests[i].bytes, requests[i].offset);
        probe_->complete_pair(got);
    }
    std::string finish_completed_trace_probe() { return probe_->finish_completed(); }
    void start_parallel() {
        if (parallel_ || stream_pool_) throw std::runtime_error("The source I/O worker may only start once");
        parallel_ = std::make_unique<qwen_app::PairedSourceIO>(*this);
        parallel_->start();
        stream_pool_ = std::make_unique<qwen_app::StreamingReadPool>(
            [this](unsigned lane, const qwen_app::BoundedReadRequest & r) {
                return read_at_lane(lane, r.fd, r.target, r.bytes, r.offset);
            });
        stream_pool_->start();
    }
    void stop_parallel_completed() {
        if (!parallel_) throw std::runtime_error("The paired source worker is missing");
        if (stream_pool_) {
            stream_pool_->stop_completed();
            stream_pool_.reset();
        }
        parallel_->stop_completed();
        parallel_.reset();
    }
    template <class Before, class Consume>
    void stream(const std::array<qwen_app::SourceReadRequest, 12> & requests,
                unsigned count,
                const std::array<void *, 4> & leases,
                Before before,
                Consume consume) {
        if (!selected_schedule_ || !stream_pool_)
            throw std::runtime_error("Streaming read pool is not admitted");
        std::array<qwen_app::BoundedReadRequest, 12> jobs{};
        for (unsigned i = 0; i < count; ++i) {
            jobs[i] = {requests[i].fd, requests[i].target, requests[i].bytes, requests[i].offset};
        }
        stream_pool_->run(jobs.data(), count, leases, before, consume);
    }
    void delivery(std::uint64_t * out) {
        if (!out) return;
        if (!stream_pool_) {
            std::fill_n(out, 16, std::uint64_t(0));
            return;
        }
        const auto s = stream_pool_->delivery_timing();
        std::copy(s.begin(), s.end(), out);
    }
    void cold_timing(std::uint64_t * out) {
        if (!out) return;
        if (!stream_pool_) {
            std::fill_n(out, 4, std::uint64_t(0));
            return;
        }
        stream_pool_->timing(out);
    }
    std::array<std::int64_t, 2> read_pair(const std::array<qwen_app::SourceReadRequest, 2> & requests) override {
        if (!selected_schedule_ || !parallel_ || !qwen_app::source_schedule_parallel(
                identity(requests[0].fd), requests[0].offset, requests[0].bytes,
                identity(requests[1].fd), requests[1].offset, requests[1].bytes))
            throw std::runtime_error("Concurrent native source reads are not qualified for these complete file ranges");
        return parallel_->read(requests);
    }
    std::array<std::int64_t, 6> read_batch(const std::array<qwen_app::SourceReadRequest, 6> & requests) {
        if (!selected_schedule_ || !parallel_ || probe_)
            throw std::runtime_error("Six-demand delivery requires the admitted existing source worker");
        return parallel_->read_batch(requests);
    }
    qwen_app::SourcePipelineTimes pipeline_pair(const std::array<qwen_app::SourceReadRequest, 2> & requests,
            const std::array<std::uint64_t, 2> & expected, const std::function<void(unsigned)> & before_read,
            const std::function<void(unsigned, const void *)> & consume) override {
        if (!parallel_) throw std::runtime_error("The source pipeline has not passed CPU startup");
        return parallel_->pipeline(requests, expected, before_read, consume);
    }
    qwen_app::SourceIdentity identity(int fd) override {
        struct stat info{};
        if (fstat(fd, &info) || !S_ISREG(info.st_mode) || !info.st_ino || info.st_size <= 0 || (info.st_mode & 0022))
            throw std::runtime_error("Native source descriptor identity is not admitted");
        return {std::uint64_t(info.st_dev), std::uint64_t(info.st_ino), std::uint64_t(info.st_mode),
            std::uint64_t(info.st_uid), std::uint64_t(info.st_gid), std::uint64_t(info.st_size),
            std::uint64_t(info.st_mtim.tv_sec), std::uint64_t(info.st_mtim.tv_nsec),
            std::uint64_t(info.st_ctim.tv_sec), std::uint64_t(info.st_ctim.tv_nsec)};
    }
    int open_direct(const std::string & path) override {
        const int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_DIRECT);
        if (fd < 0) return fd;
        struct stat st{};
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= (8ll << 30)) {
            std::lock_guard<std::mutex> lk(lane_open_mtx_);
            for (std::size_t i = 0; i < kMaxLaneFdGroups; ++i) {
                int expected = -1;
                if (lane_primary_[i].compare_exchange_strong(expected, -2, std::memory_order_acq_rel)) {
                    lane_paths_[i] = path;
                    lane_fds_[i][0].store(fd, std::memory_order_relaxed);
                    for (unsigned l = 1; l < 4; ++l) {
                        lane_fds_[i][l].store(-1, std::memory_order_relaxed);
                    }
                    lane_primary_[i].store(fd, std::memory_order_release);
                    break;
                }
            }
        }
        return fd;
    }
    bool close_file(int fd) override {
        if (fd >= 0) {
            std::lock_guard<std::mutex> lk(lane_open_mtx_);
            for (std::size_t i = 0; i < kMaxLaneFdGroups; ++i) {
                if (lane_primary_[i].load(std::memory_order_acquire) == fd) {
                    lane_primary_[i].store(-2, std::memory_order_release);
                    for (unsigned l = 1; l < 4; ++l) {
                        const int extra = lane_fds_[i][l].exchange(-1, std::memory_order_acq_rel);
                        if (extra >= 0 && extra != fd) {
                            (void)close(extra);
                        }
                    }
                    lane_fds_[i][0].store(-1, std::memory_order_relaxed);
                    lane_paths_[i].clear();
                    lane_primary_[i].store(-1, std::memory_order_release);
                }
            }
        }
        return close(fd) == 0;
    }
    std::int64_t read_at_lane(unsigned lane, int fd, void * target, std::size_t bytes, std::uint64_t offset) {
        return read_at(resolve_lane_fd(lane, fd), target, bytes, offset);
    }
    std::int64_t read_at(int fd, void * target, std::size_t bytes, std::uint64_t offset) override {
        static_assert(sizeof(off_t) == 8, "Original model source offsets require 64-bit native I/O");
        if (bytes > qwen_app::model_read_window || offset > std::uint64_t(std::numeric_limits<off_t>::max()))
            throw std::runtime_error("Native source read exceeds its fixed window");
        if (probe_ && probe_->active()) return probe_->read_at(fd, target, bytes, offset);
        return pread(fd, target, bytes, static_cast<off_t>(offset));
    }
    std::uint64_t system_headroom() override {
        const auto memory = qwen_app::admit_native_system_memory();
        if (resident_VM_scope.load(std::memory_order_relaxed))
            qwen_app::require_resident_existing_source_VM(memory);
        return qwen_app::qualified_system_headroom(memory);
    }
    std::uint64_t prefetch_system_headroom() override {
        const auto memory = qwen_app::observe_native_system_memory();
        if (resident_VM_scope.load(std::memory_order_relaxed))
            qwen_app::require_resident_existing_source_VM(memory);
        return qwen_app::qualified_system_headroom(memory);
    }
};

NativeReads ops;
std::unique_ptr<qwen_app::Qwen4MappedSourceReader> reader;
std::vector<qwen_app::ExpertQ2SourceSegments> configured_segments;
void * window = nullptr;
std::atomic<bool> active{false};
std::atomic<bool> compute_limits{false};
std::atomic<bool> parallel_ready{false};
std::atomic<bool> six_refill{false};
std::atomic<std::uint64_t> six_batches{0}, six_reads{0}, six_logical_bytes{0};
std::atomic<std::uint64_t> workspace_actual_peak_bytes{0};
bool small_rows_selected = true;
std::array<std::uint64_t, 5> small_rows_counters{};
qwen_app::DeviceBufferBudget device_budget;

qwen_app::Qwen4MappedSourceReader & required() {
    if (!active.load(std::memory_order_acquire) || !reader)
        throw std::runtime_error("The bounded model source reader is not active");
    return *reader;
}
} // namespace

namespace qwen_app {

void configure_expert_q2_source_segments(std::vector<ExpertQ2SourceSegments> segments) {
    if (reader || window || active.load())
        throw std::runtime_error("Composite sources cannot be reconfigured after source startup");
    configured_segments = std::move(segments);
}

void configure_native_six_bank_refill(bool enabled) {
    required().require_completed_window();
    ops.require_metadata_idle();
    if (enabled && (!parallel_ready.load() || !qwen_app_padded_cache_enabled() ||
        qwen_app::selected_padded_cache_geometry().active_slots != 53 || qwen_app_predictive_cache_enabled()))
        throw std::runtime_error("Six-demand delivery is an independent original-cache experiment");
    six_refill.store(enabled);
}

bool start_native_six_bank_refill(const std::array<std::uintptr_t, 6> & addresses,
        const std::array<ExpertPrefetchDestination, 3> & banks, const std::array<int, 2> & slots,
        const std::array<std::size_t, 3> & residues) {
    if (!six_refill.load()) return false;
    const auto completed = required().try_owned_bank_batch(addresses, banks, slots, residues,
        [](const auto & requests) { return ops.read_batch(requests); });
    if (completed) { ++six_batches; six_reads += 6; six_logical_bytes += 6 * bank_expert_bytes; }
    return completed;
}

void start_native_model_sources(std::vector<SourceFile> files, std::vector<LogicalSourceFile> logical) {
    if (reader || window || active.load() || sysconf(_SC_PAGESIZE) != long(model_read_alignment))
        throw std::runtime_error("A new native source reader and qualified page size are required");
    if (posix_memalign(&window, model_read_alignment, model_read_window) || !window)
        throw std::runtime_error("The fixed native source window could not be allocated");
    if (!ps5_heap_owns(window))
        throw std::runtime_error("The source read window is outside the tracked Direct CPU heap");
    reader = std::make_unique<Qwen4MappedSourceReader>(std::move(files), ops, window, std::move(logical));
    reader->preflight();
    active.store(true, std::memory_order_release);
}

void enable_resident_source_VM() {
    required().require_completed_window();
    if (resident_VM_scope.exchange(true))
        throw std::runtime_error("Resident source VM scope cannot repeat");
}

SourceReadStats native_model_source_stats() { return required().stats(); }

bool start_native_expert_prefetch(const std::array<std::uintptr_t, 3> & sources,
        const std::array<ExpertPrefetchDestination, 3> & banks, int slot,
        const std::array<std::size_t, 3> & residues) {
    if (!qwen_app_predictive_cache_enabled() || !compute_limits.load() || !parallel_ready.load())
        throw std::runtime_error("Predictive reads require the explicit native cache and compute admission");
    return required().begin_expert_prefetch(sources, banks, slot, residues);
}

SourceReadRequest begin_native_metadata_window(const std::string & path) {
    required().require_completed_window();
    ops.require_metadata_idle();
    return required().begin_metadata_window(path);
}

extern "C" void qwen_app_complete_predictive_expert() {
    if (qwen_app_predictive_cache_enabled()) required().complete_expert_prefetch();
}

void end_native_metadata_window() { required().end_metadata_window(); }

void enable_native_source_schedule() {
    required().require_completed_window();
    ops.enable_selected_schedule();
    required().qualify_source_schedule();
}

void enable_native_completed_source_trace() { required().enable_completed_pair_trace(); }

std::string run_native_completed_source_trace() {
    required().require_completed_window();
    ops.start_completed_trace_probe();
    required().replay_completed_pair_trace([&](unsigned round, unsigned mode, unsigned index,
            const auto & requests, const auto & expected, const auto & key) {
        ops.probe_completed_pair(round, mode, index, requests, expected, key);
    });
    required().require_completed_window();
    return ops.finish_completed_trace_probe();
}

void start_native_source_parallel_reads() {
    required().require_completed_window();
    if (parallel_ready.load()) throw std::runtime_error("Parallel source preflight cannot repeat");
    ops.start_parallel();
    required().preflight_pipeline();
    parallel_ready.store(true, std::memory_order_release);
}

void enforce_native_model_compute_limits() {
    required().require_completed_window();
    device_budget.enable();
    compute_limits.store(true, std::memory_order_release);
}

void stop_native_model_sources() {
    device_budget.close_completed();
    required().close_completed();
    if (parallel_ready.load(std::memory_order_acquire)) ops.stop_parallel_completed();
    if (qwen_app_padded_cache_enabled()) configure_native_padded_cache(false, 0);
    parallel_ready.store(false, std::memory_order_release);
    six_refill.store(false);
    resident_VM_scope.store(false);
    active.store(false, std::memory_order_release);
    compute_limits.store(false, std::memory_order_release);
    configured_segments.clear();
    reader.reset();
    free(window);
    window = nullptr;
}

DeviceBufferStats native_model_device_stats() { return device_budget.stats(); }

} // namespace qwen_app

extern "C" bool qwen_app_six_bank_refill_enabled() { return six_refill.load(); }
extern "C" void qwen_app_six_bank_refill_counters(qwen_six_bank_refill_stats * out) {
    if (out) *out = {six_batches.load(), six_reads.load(), six_logical_bytes.load()};
}
extern "C" bool qwen_app_model_reads_enabled() { return active.load(std::memory_order_acquire); }
extern "C" bool qwen_app_try_streaming_model_window(void * destination, const void * source, std::size_t bytes) {
    if (!qwen_app::mapped_copy_configured.load() || !qwen_app::mapped_copy_scope.load() ||
        !active.load(std::memory_order_acquire) || !compute_limits.load(std::memory_order_acquire)) return false;
    if (!required().borrowed_window_contains(source, bytes)) return false;
    return qwen_app::try_streaming_mapped_copy(destination, source, bytes);
}
extern "C" bool qwen_app_model_compute_limits_enabled() { return compute_limits.load(std::memory_order_acquire); }
extern "C" std::size_t qwen_app_model_source_logical_size(int fd, std::size_t physical_bytes) {
    return qwen_app_model_reads_enabled()
        ? std::size_t(required().logical_file_bytes(fd))
        : std::size_t(qwen_app::native_metadata_logical_bytes(fd, physical_bytes));
}
extern "C" void qwen_app_model_mapping_open(void * at, std::size_t bytes, int fd) {
    if (qwen_app_model_reads_enabled()) required().register_mapping(reinterpret_cast<std::uintptr_t>(at), bytes, fd);
}
extern "C" void qwen_app_model_mapping_before_unmap(void * at, std::size_t bytes) {
    if (qwen_app_model_reads_enabled()) required().before_unmap(reinterpret_cast<std::uintptr_t>(at), bytes);
}
extern "C" void qwen_app_model_mapping_after_unmap(void * at, std::size_t bytes) {
    if (qwen_app_model_reads_enabled()) required().after_unmap(reinterpret_cast<std::uintptr_t>(at), bytes);
}
extern "C" bool qwen_app_model_source_range(const void * at, std::size_t bytes) {
    return qwen_app_model_reads_enabled() && required().contains(reinterpret_cast<std::uintptr_t>(at), bytes);
}
extern "C" std::size_t qwen_app_padded_source_residue(const void * at, std::size_t bytes) {
    if (!qwen_app_padded_cache_enabled()) throw std::runtime_error("Padded cache is not admitted");
    return required().source_bank_residue(reinterpret_cast<std::uintptr_t>(at), bytes);
}
extern "C" void qwen_app_record_padded_scatter(std::size_t bytes) { required().record_padded_scatter(bytes); }
extern "C" bool qwen_app_read_owned_bank(const void * first, const void * second, unsigned count, const int * slots,
        std::size_t residue, void * bank, std::size_t capacity, std::size_t alignment) {
    if (!qwen_app_padded_cache_enabled() || !qwen_app_model_compute_limits_enabled() || !parallel_ready.load())
        throw std::runtime_error("Direct bank reads require the admitted source/compute lifecycle");
    return required().try_owned_bank_reads(
        {reinterpret_cast<std::uintptr_t>(first), reinterpret_cast<std::uintptr_t>(second)},
        count, slots, residue, bank, capacity, alignment);
}
extern "C" bool qwen_app_model_source_range_metadata(const void * at, std::size_t bytes) {
    return qwen_app_model_reads_enabled() && required().contains_metadata(reinterpret_cast<std::uintptr_t>(at), bytes);
}
extern "C" void qwen_app_model_source_read_CPU(void * target, const void * at, std::size_t bytes) {
    if (!target || !bytes || qwen_app_model_source_range_metadata(target, bytes))
        throw std::runtime_error("A CPU source copy requires owned writable destination memory");
    for (std::size_t done = 0; done < bytes;) {
        std::size_t copied = 0;
        const auto * source = required().prepare(reinterpret_cast<std::uintptr_t>(at) + done, bytes - done, copied);
        if (!copied || copied > bytes - done) throw std::runtime_error("The bounded CPU source copy did not advance");
        std::memcpy(static_cast<unsigned char *>(target) + done, source, copied);
        required().completed();
        done += copied;
    }
}
extern "C" const void * qwen_app_model_source_chunk(const void * at, std::size_t wanted, std::size_t * copied) {
    if (!copied) throw std::invalid_argument("A completed source byte count is required");
    return required().prepare(reinterpret_cast<std::uintptr_t>(at), wanted, *copied);
}
extern "C" void qwen_app_model_source_chunk_completed() { required().completed(); }
extern "C" bool qwen_app_model_source_pair_enabled(std::size_t bytes) {
    return qwen_app_model_reads_enabled() && parallel_ready.load(std::memory_order_acquire) &&
        bytes && bytes <= qwen_app::model_read_window / 2 - qwen_app::model_read_alignment;
}
extern "C" void qwen_app_model_source_pair(const void * first, const void * second, std::size_t bytes, const void ** windows) {
    if (!windows || !qwen_app_model_source_pair_enabled(bytes))
        throw std::runtime_error("A qualified bounded source pair is required");
    const auto result = required().prepare_pair(
        {reinterpret_cast<std::uintptr_t>(first), reinterpret_cast<std::uintptr_t>(second)}, bytes);
    windows[0] = result[0];
    windows[1] = result[1];
}
extern "C" void qwen_app_model_source_upload_pair(const void * first, const void * second, std::size_t bytes,
        void * context, void (*consume)(void *, unsigned, const void *)) {
    if (!context || !consume || !qwen_app_model_source_pair_enabled(bytes))
        throw std::runtime_error("A qualified pipelined upload and synchronous consumer are required");
    required().upload_pair(
        {reinterpret_cast<std::uintptr_t>(first), reinterpret_cast<std::uintptr_t>(second)}, bytes,
        [&](unsigned index, const void * win) { consume(context, index, win); });
}
extern "C" void qwen_app_model_device_buffer_reserve(std::size_t bytes) {
    if (!qwen_app_model_compute_limits_enabled()) return;
    required().require_completed_window();
    const auto reserved = device_budget.reserve(bytes);
    const auto pool = sceKernelGetDirectMemorySize();
    std::int64_t physical = 0;
    std::size_t available = 0;
    if (pool <= 0 || sceKernelAvailableDirectMemorySize(0, pool, 65536, &physical, &available) < 0 ||
        available < reserved + (512ull << 20))
        throw std::runtime_error("Fresh Direct reserve cannot admit the post-load device buffer");
}
extern "C" void qwen_app_model_workspace_admit(const void * key, const std::size_t * capacities, std::size_t largest_new) {
    if (!qwen_app_model_compute_limits_enabled()) return;
    required().require_completed_window();
    if (!capacities || largest_new > qwen_app::model_internal_workspace_budget)
        throw std::runtime_error("The internal Vulkan workspace plan is invalid");
    std::uint64_t sum_cap = 0;
    for (unsigned i = 0; i < 4; ++i) sum_cap += capacities[i];
    std::uint64_t prev_peak = workspace_actual_peak_bytes.load(std::memory_order_relaxed);
    while (sum_cap > prev_peak && !workspace_actual_peak_bytes.compare_exchange_weak(prev_peak, sum_cap)) {}
    device_budget.workspace(key, {capacities[0], capacities[1], capacities[2], capacities[3]});
    const auto pool = sceKernelGetDirectMemorySize();
    std::int64_t physical = 0;
    std::size_t available = 0;
    const auto aligned = largest_new ? ((largest_new + (2u << 20) - 1) & ~std::size_t((2u << 20) - 1)) : 0;
    if (pool <= 0 || sceKernelAvailableDirectMemorySize(0, pool, 65536, &physical, &available) < 0 ||
        available < aligned + (512ull << 20))
        throw std::runtime_error("Fresh Direct reserve cannot admit the internal Vulkan workspace");
}
extern "C" std::uint64_t qwen_app_workspace_actual_peak() {
    return workspace_actual_peak_bytes.load(std::memory_order_relaxed);
}
extern "C" void qwen_app_model_device_buffer_commit(const void * key) {
    if (qwen_app_model_compute_limits_enabled()) device_budget.commit(key);
}
extern "C" void qwen_app_model_device_buffer_released(const void * key) {
    if (qwen_app_model_compute_limits_enabled()) device_budget.released(key);
}

// Load-only 64 MiB fenced GPU upload staging hooks.
extern "C" bool qwen_app_resident_GPU_load_copy() {
    return resident_VM_scope.load(std::memory_order_relaxed) && !compute_limits.load(std::memory_order_relaxed);
}
extern "C" void qwen_app_resident_GPU_upload_completed(std::uint64_t bytes) {
    static std::uint64_t since_checkpoint = 0;
    if (!qwen_app_resident_GPU_load_copy() || !bytes || bytes > (64u << 20))
        throw std::runtime_error("Completed bounded resident GPU upload required");
    since_checkpoint += bytes;
    if (since_checkpoint >= (64u << 20)) {
        qwen_native_driver_checkpoint();
        since_checkpoint = 0;
    }
}

// 4-worker batched PLE (256 B) & token-embedding (4096 B) small-row reads + ImmutableRowCache.
extern "C" void qwen_app_small_rows_select(bool enabled) {
    required().require_completed_window();
    ops.require_metadata_idle();
    small_rows_selected = enabled;
}
extern "C" void qwen_app_small_rows_stats(std::uint64_t * out) {
    if (!out) throw std::runtime_error("Small-row counters require an owned destination");
    std::copy(small_rows_counters.begin(), small_rows_counters.end(), out);
}
extern "C" bool qwen_app_small_rows(const void * const * addresses, unsigned count, std::size_t bytes,
        void * opaque, void (*consume)(void *, unsigned, const void *)) {
    if (!small_rows_selected) return false;
    required().require_completed_window();
    ops.require_metadata_idle();
    if (!qwen_app_model_compute_limits_enabled() || !parallel_ready.load() || !addresses || !opaque || !consume || !count || count > 8)
        throw std::runtime_error("Small-row batch requires the original live source owner");
    std::array<std::uintptr_t, 8> at{};
    for (unsigned i = 0; i < count; ++i) at[i] = reinterpret_cast<std::uintptr_t>(addresses[i]);
    return required().upload_small_rows(
        at,
        count,
        bytes,
        [&](const auto & r, unsigned n, const auto & leases, const auto & before, const auto & use) {
            ops.stream(r, n, leases, before, use);
        },
        [&](unsigned i, const void * data) { consume(opaque, i, data); },
        small_rows_counters);
}
extern "C" void qwen_app_prewarm_ple_rows(
        const void * base_at,
        const std::int32_t * row_indices,
        std::size_t n_indices,
        std::size_t row_bytes,
        std::size_t row_stride) {
#if defined(QWEN4_NATIVE_TITLE)
    if (!small_rows_selected || !qwen_app_model_reads_enabled() ||
        !qwen_app_model_compute_limits_enabled() || !parallel_ready.load() ||
        !base_at || !row_indices || n_indices <= 32) {
        return;
    }
    try {
        required().require_completed_window();
        ops.require_metadata_idle();
        (void)required().prewarm_small_rows_wide(
            reinterpret_cast<std::uintptr_t>(base_at),
            row_indices,
            n_indices,
            row_bytes,
            row_stride,
            [&](const auto & r, unsigned n, const auto & leases, const auto & before, const auto & use) {
                ops.stream(r, n, leases, before, use);
            },
            small_rows_counters);
    } catch (...) {
        // Non-fatal: downstream per-row GET_ROWS falls back cleanly on any unexpected address layout.
    }
#else
    (void)base_at; (void)row_indices; (void)n_indices; (void)row_bytes; (void)row_stride;
#endif
}
extern "C" void qwen_app_row_cache_select(bool enabled, bool clear) {
    required().require_completed_window();
    ops.require_metadata_idle();
    required().select_row_cache(enabled, clear);
}
extern "C" void qwen_app_row_cache_stats(std::uint64_t * out) {
    if (!out) return;
    const auto s = required().row_cache_stats();
    std::copy(s.begin(), s.end(), out);
}
extern "C" void qwen_app_delivery_timing(std::uint64_t * out) { ops.delivery(out); }
extern "C" void qwen_app_cold_quad_timing(std::uint64_t * out) { ops.cold_timing(out); }
extern "C" void qwen_app_cold_stream_select(bool) {}

// Legacy Qwen3.8 Q2_bundle / Q2_quad C hooks disabled in PS5-Qwen4 (superseded by 40-part direct_gpu_bundle_io.inc).
extern "C" void qwen_app_select_Q2_reader(unsigned mode) {
    qwen_app::Q2_reader_candidate_mode.store(mode <= 1 ? mode : 1, std::memory_order_relaxed);
}
extern "C" void qwen_app_Q2_reader_stats(std::uint64_t * out) {
    if (!out) return;
    if (active.load(std::memory_order_acquire) && reader) {
        const auto s = reader->candidate_stats();
        std::copy(s.begin(), s.end(), out);
    } else {
        std::fill_n(out, 3, std::uint64_t(0));
    }
}
extern "C" void qwen_app_select_Q2_bundle(bool) {}
extern "C" bool qwen_app_Q2_bundle_enabled() { return false; }
extern "C" std::uint64_t qwen_app_Q2_bundle_hits() { return 0; }
extern "C" int qwen_app_Q2_bundle_index(unsigned, unsigned) { return -1; }
extern "C" bool qwen_app_try_Q2_bundle(unsigned, unsigned, void *, void (*)(void *, unsigned, const void *, std::size_t)) {
    return false;
}
extern "C" unsigned qwen_app_try_Q2_bundle_group(unsigned, const unsigned *, unsigned, void *,
        void (*)(void *, unsigned, unsigned, const void *, std::size_t)) {
    return 0;
}
extern "C" void qwen_app_select_Q2_adjacent(bool) {}
extern "C" std::uint64_t qwen_app_Q2_merged_calls_saved() { return 0; }
extern "C" void qwen_app_select_Q2_IO_reduction(unsigned) {}
extern "C" bool qwen_app_Q2_quad_enabled() { return false; }
extern "C" void qwen_app_Q2_quad_stats(std::uint64_t * out) {
    if (out) { out[0] = 0; out[1] = 0; }
}
extern "C" bool qwen_app_try_Q2_quad(const void * const *, std::size_t, void *, void (*)(void *, unsigned, const void *)) {
    return false;
}
extern "C" void qwen_app_select_Q2_normal_IO(unsigned) {}
extern "C" void qwen_app_Q2_normal_IO_stats(std::uint64_t * out) {
    if (out) std::fill_n(out, 4, std::uint64_t(0));
}
extern "C" void qwen_app_Q2_stream_stats(std::uint64_t * out) {
    if (out) std::fill_n(out, 4, std::uint64_t(0));
}
extern "C" bool qwen_app_try_Q2_stream(const void * const *, const std::size_t *, unsigned, void *,
        void (*)(void *, unsigned, const void *)) {
    return false;
}
extern "C" void qwen_app_select_current_bundle(bool) {}
extern "C" std::uint64_t qwen_app_current_bundle_hits() { return 0; }
extern "C" void qwen_app_io_trial_select(bool) {}
extern "C" std::uint64_t qwen_app_large_bundle_index_hits() { return 0; }
extern "C" std::uint64_t qwen_app_large_bundle_decode_index_hits() { return 0; }
extern "C" void qwen_app_source_io_occupancy(std::uint64_t * out, std::size_t count) {
    if (out && count) std::fill_n(out, count, std::uint64_t(0));
}
extern "C" void qwen_app_source_read_latency(std::uint64_t * out, std::size_t count) {
    if (out && count) std::fill_n(out, count, std::uint64_t(0));
}
extern "C" unsigned long long qwen_post_pack_seals_reused() { return 0; }

// Redirect precompiled ggml-backend scheduler.o's bind_before_allocation call
// to the Qwen4-aware SchedulerSlotMaps implementation (256 or 512 experts).
extern "C" bool __wrap__ZN8qwen_app17SchedulerSlotMaps22bind_before_allocationEP12ggml_backendPK11ggml_tensorPS3_i(
    qwen_app::SchedulerSlotMaps * self,
    ggml_backend_t backend,
    const ggml_tensor * source,
    ggml_tensor * destination,
    int copy) {
    return self ? self->bind_before_allocation_qwen4(backend, source, destination, copy) : false;
}
