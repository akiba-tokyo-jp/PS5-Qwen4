// SPDX-License-Identifier: MIT
#include "completed_expert_routes.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

extern "C" void __real_ggml_backend_tensor_get_async(ggml_backend_t, const ggml_tensor *, void *, size_t, size_t);
extern "C" void __real_ggml_backend_synchronize(ggml_backend_t);

namespace {
std::uint32_t g_cfg_route_layers = 0; // 0 = auto-detect (40 for top-8, 48 for top-10)
std::uint32_t g_cfg_top_k = 0;        // 0 = auto-detect (8 or 10)
std::uint32_t g_cfg_n_expert = 0;     // 0 = auto-detect (256 for top-8, 512 for top-10)

struct Observer {
    std::vector<qwen_app::CompletedExpertRoute> rows;
    std::size_t used = 0;
    std::thread::id producer = std::this_thread::get_id();
    ggml_backend_t backend = nullptr;
    const std::int32_t * ids = nullptr;
    unsigned layer = 0, tokens = 0;
    unsigned active_layers = 48, active_top_k = 10, active_n_expert = 512;
    bool geometry_locked = false;
    bool get_returned = false, failed = false;
    Observer() : rows(qwen_app::expert_route_capacity) {
        if (g_cfg_route_layers != 0) {
            active_layers = g_cfg_route_layers;
            active_top_k = g_cfg_top_k;
            active_n_expert = g_cfg_n_expert;
            geometry_locked = true;
        }
    }
};
std::unique_ptr<Observer> observer;
std::mutex observer_mutex;
bool capture_quarantined = false;
std::atomic<bool> observer_active{false};
[[noreturn]] void fail(const char * message) {
    capture_quarantined = true;
    observer_active.store(false, std::memory_order_release);
    if (observer) observer->failed = true;
    throw qwen_app::ExpertRouteCaptureError(message);
}
void healthy() {
    if (capture_quarantined || !observer || observer->failed || observer->producer != std::this_thread::get_id())
        fail("Completed expert-route observer is quarantined or has another producer");
}
int route_layer(const ggml_tensor * tensor, unsigned max_layers) {
    if (!tensor) return -1;
    constexpr char prefix[] = "ffn_moe_topk-";
    const char * name = ggml_get_name(tensor);
    if (std::strncmp(name, prefix, sizeof(prefix) - 1)) return -1;
    const char * p = name + sizeof(prefix) - 1;
    if (*p < '0' || *p > '9') return -1;
    unsigned layer = unsigned(*p++ - '0');
    if (*p >= '0' && *p <= '9') layer = layer * 10 + unsigned(*p++ - '0');
    if (!*p) return -1;
    if ((std::strcmp(p, " (reshaped)") && std::strcmp(p, " (cont) (reshaped)")) || layer >= max_layers)
        fail("Selected expert tensor has an unexpected layer identity");
    return int(layer);
}
} // namespace

namespace qwen_app {
void configure_completed_expert_route_geometry(std::uint32_t trunk_layers, std::uint32_t top_k, std::uint32_t n_expert) {
    std::lock_guard<std::mutex> lock(observer_mutex);
    if (observer) fail("Cannot reconfigure route geometry while observer is active");
    if (!((trunk_layers == 40 && top_k == 8 && n_expert == 256) ||
          (trunk_layers == 48 && top_k == 10 && n_expert == 512) ||
          (trunk_layers == 0 && top_k == 0 && n_expert == 0))) {
        fail("Unsupported completed expert-route model geometry");
    }
    g_cfg_route_layers = trunk_layers;
    g_cfg_top_k = top_k;
    g_cfg_n_expert = n_expert;
}
void begin_completed_expert_routes() {
    std::lock_guard<std::mutex> lock(observer_mutex);
    if (capture_quarantined || observer) fail("Completed expert-route capture cannot replace a live or failed owner");
    observer = std::make_unique<Observer>();
    observer_active.store(true, std::memory_order_release);
}
bool completed_expert_routes_pending() {
    std::lock_guard<std::mutex> lock(observer_mutex);
    return capture_quarantined || (observer && (observer->ids || observer->failed));
}
std::uint32_t completed_expert_route_cursor() {
    std::lock_guard<std::mutex> lock(observer_mutex);
    healthy();
    if (observer->ids || observer->used % observer->active_layers) fail("Route comparison requires a completed whole process");
    return std::uint32_t(observer->used);
}
void compare_completed_expert_route_ranges(std::uint32_t first, std::uint32_t second, std::uint32_t count) {
    std::lock_guard<std::mutex> lock(observer_mutex);
    healthy();
    const unsigned nl = observer->active_layers;
    const unsigned tk = observer->active_top_k;
    if (observer->ids || observer->used % nl || first % nl || second % nl || count % nl ||
        first > observer->used || second > observer->used ||
        count > observer->used - first || count > observer->used - second)
        fail("Route comparison exceeds its completed owned process ranges");
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto & a = observer->rows[first + i];
        const auto & b = observer->rows[second + i];
        if (a.layer != b.layer || a.tokens != b.tokens) fail("Restored expert-route geometry differs");
        for (unsigned j = 0; j < tk * a.tokens; ++j)
            if (a.ids[j] != b.ids[j]) fail("Restored original expert selections differ");
    }
}
void quarantine_completed_expert_routes() {
    std::lock_guard<std::mutex> lock(observer_mutex);
    capture_quarantined = true;
    observer_active.store(false, std::memory_order_release);
    if (observer) observer->failed = true;
}
SingleTokenExpertRoutes last_completed_single_token_routes() {
    std::lock_guard<std::mutex> lock(observer_mutex);
    healthy();
    const unsigned nl = observer->active_layers;
    const unsigned tk = observer->active_top_k;
    if (observer->ids || observer->used < nl || observer->used % nl)
        fail("Online cost requires a completed whole-token route");
    SingleTokenExpertRoutes result{};
    for (unsigned l = 0; l < nl; ++l) {
        const auto & row = observer->rows[observer->used - nl + l];
        if (row.layer != l || row.tokens != 1)
            fail("Online cost cannot substitute batched routes for ordinary observations");
        std::copy_n(row.ids.begin(), tk, result.begin() + l * tk);
    }
    return result;
}
std::vector<CompletedExpertRoute> finish_completed_expert_routes(std::uint64_t calls) {
    std::lock_guard<std::mutex> lock(observer_mutex);
    healthy();
    const unsigned nl = observer->active_layers;
    if (!calls || calls > expert_route_capacity / nl || observer->ids ||
        observer->used != calls * nl)
        fail("Completed expert routes do not cover every original model layer");
    std::vector<CompletedExpertRoute> result(observer->rows.begin(), observer->rows.begin() + observer->used);
    observer.reset();
    observer_active.store(false, std::memory_order_release);
    return result;
}
} // namespace qwen_app

extern "C" void __wrap_ggml_backend_tensor_get_async(ggml_backend_t backend,
        const ggml_tensor * tensor, void * target, size_t offset, size_t bytes) {
    if (!observer_active.load(std::memory_order_acquire)) {
        __real_ggml_backend_tensor_get_async(backend, tensor, target, offset, bytes);
        return;
    }
    bool capture = false;
    {
        std::lock_guard<std::mutex> lock(observer_mutex);
        try {
            if (observer && !capture_quarantined) {
                const unsigned max_l = observer->geometry_locked ? observer->active_layers : 48u;
                const int layer = route_layer(tensor, max_l);
                if (layer >= 0) {
                    healthy();
                    const auto * unflattened = tensor->src[0];
                    if (!unflattened) fail("Selected expert metadata missing unflattened source");
                    if (!observer->geometry_locked) {
                        if (unflattened->ne[0] == 8) {
                            observer->active_layers = 40;
                            observer->active_top_k = 8;
                            observer->active_n_expert = 256;
                            observer->geometry_locked = true;
                        } else if (unflattened->ne[0] == 10) {
                            observer->active_layers = 48;
                            observer->active_top_k = 10;
                            observer->active_n_expert = 512;
                            observer->geometry_locked = true;
                        } else {
                            fail("Unsupported top-k width in expert-route capture");
                        }
                    }
                    const auto tk = static_cast<int64_t>(observer->active_top_k);
                    const auto tokens = tensor->ne[0] / tk;
                    if (observer->ids || !backend || !target || offset ||
                        tensor->type != GGML_TYPE_I32 || tensor->op != GGML_OP_RESHAPE ||
                        tensor->ne[0] % tk || tokens < 1 || tokens > 4 ||
                        tensor->ne[1] != 1 || tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
                        unflattened->ne[0] != tk || unflattened->ne[1] != tokens ||
                        unflattened->ne[2] != 1 || unflattened->ne[3] != 1 ||
                        !ggml_is_contiguous(tensor) ||
                        bytes != std::size_t(tensor->ne[0]) * sizeof(std::int32_t) ||
                        observer->used >= qwen_app::expert_route_capacity ||
                        unsigned(layer) >= observer->active_layers ||
                        unsigned(layer) != observer->used % observer->active_layers) {
                        fail("Selected expert metadata exceeds its bounded original cache contract");
                    }
                    observer->backend = backend;
                    observer->ids = static_cast<const std::int32_t *>(target);
                    observer->layer = unsigned(layer);
                    observer->tokens = unsigned(tokens);
                    observer->get_returned = false;
                    capture = true;
                }
            }
        } catch (const qwen_app::ExpertRouteCaptureError &) {
            capture = false;
        }
    }
    try {
        __real_ggml_backend_tensor_get_async(backend, tensor, target, offset, bytes);
        if (capture) {
            std::lock_guard<std::mutex> lock(observer_mutex);
            if (observer && !capture_quarantined) observer->get_returned = true;
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock(observer_mutex);
        observer_active.store(false, std::memory_order_release);
        if (observer) {
            observer->failed = true;
            capture_quarantined = true;
        }
        throw;
    }
}

extern "C" void __wrap_ggml_backend_synchronize(ggml_backend_t backend) {
    if (!observer_active.load(std::memory_order_acquire)) {
        __real_ggml_backend_synchronize(backend);
        return;
    }
    try {
        __real_ggml_backend_synchronize(backend);
    } catch (...) {
        std::lock_guard<std::mutex> lock(observer_mutex);
        observer_active.store(false, std::memory_order_release);
        if (observer) {
            observer->failed = true;
            capture_quarantined = true;
        }
        throw;
    }
    std::lock_guard<std::mutex> lock(observer_mutex);
    if (capture_quarantined || !observer || !observer->ids || !observer->get_returned || observer->backend != backend)
        return;
    if (observer->producer != std::this_thread::get_id()) return;
    try {
        healthy();
        auto & row = observer->rows[observer->used];
        row.layer = std::uint8_t(observer->layer);
        row.tokens = std::uint8_t(observer->tokens);
        row.experts = std::uint8_t(observer->active_top_k);
        const unsigned count = observer->active_top_k * observer->tokens;
        const int max_exp = static_cast<int>(observer->active_n_expert);
        for (unsigned i = 0; i < count; ++i) {
            const auto id = observer->ids[i];
            if (id < 0 || id >= max_exp)
                fail("A synchronized selected expert ID exceeds the original vocabulary");
            row.ids[i] = std::uint16_t(id);
        }
        ++observer->used;
        observer->ids = nullptr;
        observer->backend = nullptr;
        observer->get_returned = false;
    } catch (const qwen_app::ExpertRouteCaptureError &) {
        return;
    }
}

extern "C" bool qwen_completed_routes_is_active() noexcept {
    return observer_active.load(std::memory_order_acquire);
}

namespace {
std::atomic<bool> g_m2b_route_event_latched{false};
std::atomic<std::uint64_t> g_m2b_fused_router_layers{0};
} // namespace

#if defined(__ELF__) || defined(QWEN_TEST_ROUTE_EVENT_LATCH)
extern "C" void __real_qwen_app_route_begin(unsigned);
extern "C" void __real_qwen_app_routing_event_begin();

extern "C" void __wrap_qwen_app_route_begin(unsigned bits) {
    g_m2b_route_event_latched.store(false, std::memory_order_release);
    __real_qwen_app_route_begin(bits);
}

extern "C" void __wrap_qwen_app_routing_event_begin() {
    __real_qwen_app_routing_event_begin();
    g_m2b_route_event_latched.store(true, std::memory_order_release);
}
#endif

extern "C" bool qwen_app_route_event_is_latched() noexcept {
    return g_m2b_route_event_latched.load(std::memory_order_acquire);
}

extern "C" void qwen_m2b_note_fused_router_layer() noexcept {
    g_m2b_fused_router_layers.fetch_add(1, std::memory_order_relaxed);
}

extern "C" std::uint64_t qwen_m2b_fused_router_layer_count() noexcept {
    return g_m2b_fused_router_layers.load(std::memory_order_relaxed);
}
