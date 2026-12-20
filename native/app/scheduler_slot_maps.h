// SPDX-License-Identifier: MIT
#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "vk_prefill_pipeline.h"

#if defined(__ELF__)
extern "C" __attribute__((weak)) void qwen_register_vk_backend_for_uma_read(ggml_backend_t) noexcept;
extern "C" __attribute__((weak)) bool qwen_vk_backend_is_gpu_idle(ggml_backend_t) noexcept;
extern "C" __attribute__((weak)) std::uint8_t * qwen_resolve_vk_uma_tensor_base(
    ggml_tensor * tensor, std::size_t * out_avail_bytes) noexcept;
inline void qwen_try_register_vk_backend_for_uma_read(ggml_backend_t backend) noexcept {
    if (qwen_register_vk_backend_for_uma_read) {
        qwen_register_vk_backend_for_uma_read(backend);
    }
}
#else
inline void qwen_try_register_vk_backend_for_uma_read(ggml_backend_t) noexcept {}
#endif

namespace qwen_app {
class SchedulerSlotMaps;
inline SchedulerSlotMaps * scheduler_slot_map_owner = nullptr;
inline std::atomic<bool> scheduler_slot_map_reuse{false};
// Publications, uploads, reuses, pre-allocation bindings, sent/saved bytes,
// allocations, allocated bytes, callback checks, source comparisons.
inline std::array<std::uint64_t, 10> scheduler_slot_map_counts{};

class SchedulerSlotMaps {
    static constexpr std::size_t kMaxExperts = 512, guard = 64;
    static constexpr std::int32_t sentinel = 0x13579bdf;
    ggml_backend_t backend_;
    std::size_t capacity_;
    std::size_t experts_ = 256;
    std::size_t stride_ = 256 + 2 * guard;
    ggml_context * context_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    ggml_tensor * storage_ = nullptr;
    std::vector<ggml_tensor *> maps_;
    std::vector<const ggml_tensor *> sources_;
    std::vector<std::array<std::int32_t, kMaxExperts>> sent_;
    std::vector<bool> valid_;
    std::uint8_t * uma_storage_base_ = nullptr;
    std::size_t uma_storage_avail_ = 0;
    bool uma_probed_ = false;

    std::uint8_t * ensure_uma_storage_base() noexcept {
        if (!uma_probed_) {
            uma_probed_ = true;
#if defined(__ELF__)
            if (qwen_resolve_vk_uma_tensor_base && storage_) {
                uma_storage_base_ = qwen_resolve_vk_uma_tensor_base(storage_, &uma_storage_avail_);
            }
#endif
        }
        return uma_storage_base_;
    }

    static void need(bool value, const char * message) {
        if (!value) throw std::runtime_error(message);
    }
    bool geometry(const ggml_tensor * tensor) const {
        return tensor && tensor->type == GGML_TYPE_I32 &&
            static_cast<std::size_t>(ggml_nelements(tensor)) == experts_ &&
            ggml_is_contiguous(tensor) &&
            !tensor->view_src && !tensor->view_offs;
    }
    static std::size_t detect_experts(const std::vector<const ggml_tensor *> & sources) {
        for (const auto * src : sources) {
            if (src) {
                const auto n = ggml_nelements(src);
                need(n == 256 || n == 512, "Scheduler slot-map expert count must be 256 or 512");
                return static_cast<std::size_t>(n);
            }
        }
        throw std::runtime_error("At least one non-null CPU slot-map source required");
    }
public:
    SchedulerSlotMaps(ggml_backend_t backend,
                     std::vector<const ggml_tensor *> sources, std::size_t capacity):
        backend_(backend), capacity_(capacity),
        experts_(detect_experts(sources)), stride_(experts_ + 2 * guard),
        maps_(sources.size()), sources_(std::move(sources)),
        sent_(maps_.size()), valid_(maps_.size(), false) {
        need(!scheduler_slot_map_owner && backend && !maps_.empty() &&
             maps_.size() <= 64 && capacity && capacity <= INT32_MAX,
             "One serialized bounded scheduler slot-map owner required");
        if (const char * bname = ggml_backend_name(backend_);
            bname && std::strncmp(bname, "Vulkan", 6) == 0) {
            try_bind_vk_serialize_flag(backend_);
            qwen_try_register_vk_backend_for_uma_read(backend_);
        }
        for (auto * source : sources_) need(!source || (geometry(source) && source->data),
                                           "Complete owned CPU slot-map source required");
        ggml_init_params params{};
        params.no_alloc = true;
        params.mem_size = (maps_.size() + 1) * ggml_tensor_overhead() + 256;
        context_ = ggml_init(params);
        need(context_ != nullptr, "Scheduler slot-map metadata allocation failed");
        storage_ = ggml_new_tensor_1d(context_, GGML_TYPE_I32, maps_.size() * stride_);
        for (std::size_t layer = 0; layer < maps_.size(); ++layer)
            maps_[layer] = ggml_view_1d(context_, storage_, experts_,
                                      (layer * stride_ + guard) * sizeof(std::int32_t));
        buffer_ = ggml_backend_alloc_ctx_tensors(context_, backend_);
        if (!buffer_) {
            ggml_free(context_); context_ = nullptr;
            throw std::runtime_error("Scheduler slot-map device allocation failed");
        }
        std::vector<std::int32_t> initial(maps_.size() * stride_, sentinel);
        for (std::size_t layer = 0; layer < maps_.size(); ++layer)
            std::fill_n(initial.begin() + layer * stride_ + guard, experts_, -1);
        ggml_backend_tensor_set(storage_, initial.data(), 0, initial.size() * sizeof(std::int32_t));
        ++scheduler_slot_map_counts[6];
        scheduler_slot_map_counts[7] += ggml_backend_buffer_get_size(buffer_);
        scheduler_slot_map_owner = this;
    }
    SchedulerSlotMaps(const SchedulerSlotMaps &) = delete;
    SchedulerSlotMaps & operator=(const SchedulerSlotMaps &) = delete;
    ~SchedulerSlotMaps() {
        if (scheduler_slot_map_owner == this) scheduler_slot_map_owner = nullptr;
        if (buffer_) ggml_backend_buffer_free(buffer_);
        if (context_) ggml_free(context_);
    }
    std::size_t expert_count() const noexcept { return experts_; }
    std::size_t layer_count() const noexcept { return maps_.size(); }
    const ggml_tensor * device_map_tensor(std::size_t layer) const noexcept {
        return layer < maps_.size() ? maps_[layer] : nullptr;
    }
    bool is_layer_valid(std::size_t layer) const noexcept {
        return layer < valid_.size() && valid_[layer];
    }
    bool has_source(std::size_t layer) const noexcept {
        return layer < sources_.size() && sources_[layer] != nullptr;
    }
    bool bind_before_allocation_qwen4(ggml_backend_t backend, const ggml_tensor * source,
                                      ggml_tensor * destination, int copy) {
        if (!source) return false;
        const auto found = std::find(sources_.begin(), sources_.end(), source);
        if (found == sources_.end()) return false;
        need(backend == backend_ && copy == 0 && geometry(source) && geometry(destination),
             "Scheduler slot-map backend/copy/layout contract differs");
        need(!destination->buffer && !destination->data,
             "Scheduler slot maps must bind before any allocation");
        const auto layer = std::size_t(found - sources_.begin());
        need(ggml_backend_tensor_alloc(buffer_, destination, maps_[layer]->data) == GGML_STATUS_SUCCESS,
             "Scheduler slot-map tensor initialization failed");
        ++scheduler_slot_map_counts[3];
        return true;
    }
    bool bind_before_allocation(ggml_backend_t backend, const ggml_tensor * source,
                                ggml_tensor * destination, int copy) {
        return bind_before_allocation_qwen4(backend, source, destination, copy);
    }
    bool try_skip_unchanged(ggml_backend_t backend, unsigned layer, const ggml_tensor * source,
                            ggml_tensor * destination) {
        if (layer >= sources_.size() || sources_[layer] != source) return false;
        if (!valid_[layer] || !scheduler_slot_map_reuse.load(std::memory_order_relaxed)) return false;
        need(backend == backend_ && geometry(source) && geometry(destination) &&
             destination->buffer == buffer_ && destination->data == maps_[layer]->data,
             "Scheduler slot-map storage changed after graph allocation");
        ++scheduler_slot_map_counts[8];
        ++scheduler_slot_map_counts[0]; ++scheduler_slot_map_counts[9];
        ++scheduler_slot_map_counts[2]; scheduler_slot_map_counts[5] += experts_ * sizeof(std::int32_t);
        return true;
    }
    bool publish(ggml_backend_t backend, unsigned layer, const ggml_tensor * source,
                 ggml_tensor * destination) {
        if (layer >= sources_.size() || sources_[layer] != source) return false;
        ++scheduler_slot_map_counts[8];
        need(backend == backend_ && geometry(source) && geometry(destination) &&
             destination->buffer == buffer_ && destination->data == maps_[layer]->data,
             "Scheduler slot-map storage changed after graph allocation");
        const auto * values = static_cast<const std::int32_t *>(source->data);
        for (std::size_t i = 0; i < experts_; ++i)
            need(values[i] >= -1 && (values[i] < 0 || std::size_t(values[i]) < capacity_),
                 "Scheduler slot map contains an unowned Expert slot");
        ++scheduler_slot_map_counts[0]; ++scheduler_slot_map_counts[9];
        const bool same = valid_[layer] && !std::memcmp(values, sent_[layer].data(), experts_ * sizeof(*values));
        if (!scheduler_slot_map_reuse.load(std::memory_order_relaxed) || !same) {
#if defined(__ELF__)
            if (!qwen_vk_backend_is_gpu_idle || !qwen_vk_backend_is_gpu_idle(backend_)) {
                ggml_backend_synchronize(backend_);
            }
#else
            ggml_backend_synchronize(backend_);
#endif
            const std::size_t byte_off = (std::size_t(layer) * stride_ + guard) * sizeof(std::int32_t);
            const std::size_t byte_len = experts_ * sizeof(*values);
            std::uint8_t * uma_base = ensure_uma_storage_base();
            if (uma_base && byte_off + byte_len <= uma_storage_avail_) {
                std::memcpy(uma_base + byte_off, values, byte_len);
#if defined(__x86_64__) || defined(_M_X64)
                _mm_sfence();
#endif
            } else {
                ggml_backend_tensor_set(destination, values, 0, byte_len);
            }
            std::memcpy(sent_[layer].data(), values, byte_len); valid_[layer] = true;
            ++scheduler_slot_map_counts[1]; scheduler_slot_map_counts[4] += byte_len;
        } else {
            ++scheduler_slot_map_counts[2]; scheduler_slot_map_counts[5] += experts_ * sizeof(*values);
        }
        return true;
    }
    void prime_from_sources() {
        std::vector<std::int32_t> packed(maps_.size() * stride_, sentinel);
        for (std::size_t layer = 0; layer < maps_.size(); ++layer) {
            if (!sources_[layer]) {
                std::fill_n(packed.begin() + layer * stride_ + guard, experts_, -1);
                valid_[layer] = false;
                continue;
            }
            const auto * values = static_cast<const std::int32_t *>(sources_[layer]->data);
            for (std::size_t i = 0; i < experts_; ++i) {
                need(values[i] >= -1 && (values[i] < 0 || std::size_t(values[i]) < capacity_),
                     "Scheduler slot map contains an unowned Expert slot");
            }
            std::memcpy(&packed[layer * stride_ + guard], values, experts_ * sizeof(*values));
            std::memcpy(sent_[layer].data(), values, experts_ * sizeof(*values));
            valid_[layer] = true;
        }
        ggml_backend_synchronize(backend_);
        const std::size_t packed_bytes = packed.size() * sizeof(std::int32_t);
        std::uint8_t * uma_base = ensure_uma_storage_base();
        if (uma_base && packed_bytes <= uma_storage_avail_) {
            std::memcpy(uma_base, packed.data(), packed_bytes);
#if defined(__x86_64__) || defined(_M_X64)
            _mm_sfence();
#endif
        } else {
            ggml_backend_tensor_set(storage_, packed.data(), 0, packed_bytes);
        }
        ++scheduler_slot_map_counts[1];
        scheduler_slot_map_counts[4] += maps_.size() * experts_ * sizeof(std::int32_t);
    }
    ggml_backend_t backend() const noexcept { return backend_; }
    void verify_completed() const {
        std::vector<std::int32_t> actual(maps_.size() * stride_);
        ggml_backend_tensor_get(storage_, actual.data(), 0, actual.size() * sizeof(std::int32_t));
        for (std::size_t layer = 0; layer < maps_.size(); ++layer) {
            for (std::size_t i = 0; i < guard; ++i)
                need(actual[layer * stride_ + i] == sentinel &&
                     actual[layer * stride_ + guard + experts_ + i] == sentinel,
                     "Scheduler slot-map guard differs");
            for (std::size_t i = 0; i < experts_; ++i)
                need(actual[layer * stride_ + guard + i] == (valid_[layer] ? sent_[layer][i] : -1),
                     "Scheduler slot-map GPU bytes differ from the published CPU map");
        }
    }
};
inline void bind_scheduler_slot_map(ggml_backend_t backend, const ggml_tensor * source,
                                    ggml_tensor * destination, int copy) {
    if (scheduler_slot_map_owner)
        scheduler_slot_map_owner->bind_before_allocation(backend, source, destination, copy);
}
}
