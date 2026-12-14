// SPDX-License-Identifier: MIT
// Persistent F32 pre-transposed/pre-cast PLE depthwise conv1d tap cache and
// telemetry helpers for llama_model_qwen4exp::graph::build_ple.

#include "ple_precast_fusion.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct PrecastPleConvCache {
    std::mutex mtx;
    const void * bound_buffer_handle = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * taps[64][8]{};
    std::atomic<std::uint64_t> precast_hits{0};
    std::atomic<std::uint64_t> joined_kv_hits{0};

    ~PrecastPleConvCache() {
        std::lock_guard<std::mutex> lk(mtx);
        reset_unlocked();
    }

    void reset_unlocked() noexcept {
        if (buf) {
            ggml_backend_buffer_free(buf);
            buf = nullptr;
        }
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        bound_buffer_handle = nullptr;
        std::memset(taps, 0, sizeof(taps));
    }

    template <typename LayersVec>
    ggml_tensor * get_tap(const LayersVec & layers, int il, int64_t k, int64_t kern, int64_t hc_dim) {
        if (il < 0 || il >= 64 || k < 0 || k >= 8 || kern <= 0 || kern > 8 || hc_dim <= 0) {
            return nullptr;
        }
        const int n_layer = static_cast<int>(layers.size());
        if (il >= n_layer || n_layer <= 0 || n_layer > 64) {
            return nullptr;
        }
        const ggml_tensor * w_cur = layers[static_cast<std::size_t>(il)].ple_conv1d;
        if (!w_cur || !w_cur->buffer || !w_cur->data) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lk(mtx);
        if (bound_buffer_handle != w_cur->buffer) {
            reset_unlocked();
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(w_cur->buffer);
            if (!buft) {
                return nullptr;
            }
            ggml_init_params ip{};
            ip.mem_size = static_cast<std::size_t>(n_layer * kern + 4) * ggml_tensor_overhead() + 1024;
            ip.mem_buffer = nullptr;
            ip.no_alloc = true;
            ctx = ggml_init(ip);
            if (!ctx) {
                return nullptr;
            }
            for (int l = 0; l < n_layer; ++l) {
                const ggml_tensor * wl = layers[static_cast<std::size_t>(l)].ple_conv1d;
                if (!wl || wl->buffer != w_cur->buffer || !wl->data || wl->ne[0] != kern || wl->ne[1] != hc_dim) {
                    continue;
                }
                if (wl->type != GGML_TYPE_BF16 && wl->type != GGML_TYPE_F16 && wl->type != GGML_TYPE_F32) {
                    reset_unlocked();
                    return nullptr;
                }
                for (int64_t tap = 0; tap < kern; ++tap) {
                    taps[l][tap] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hc_dim);
                    ggml_format_name(taps[l][tap], "ple_conv1d_f32_l%d_k%d", l, static_cast<int>(tap));
                }
            }
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            if (!buf) {
                reset_unlocked();
                return nullptr;
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            std::vector<std::uint8_t> raw;
            std::vector<float> col_f32(static_cast<std::size_t>(hc_dim));
            for (int l = 0; l < n_layer; ++l) {
                const ggml_tensor * wl = layers[static_cast<std::size_t>(l)].ple_conv1d;
                if (!wl || wl->ne[0] != kern || wl->ne[1] != hc_dim || !taps[l][0]) {
                    continue;
                }
                raw.resize(ggml_nbytes(wl));
                ggml_backend_tensor_get(wl, raw.data(), 0, raw.size());
                for (int64_t tap = 0; tap < kern; ++tap) {
                    for (int64_t c = 0; c < hc_dim; ++c) {
                        const std::uint8_t * elem = raw.data()
                            + static_cast<std::size_t>(c) * wl->nb[1]
                            + static_cast<std::size_t>(tap) * wl->nb[0];
                        float val = 0.0f;
                        if (wl->type == GGML_TYPE_BF16) {
                            ggml_bf16_t b16{};
                            std::memcpy(&b16, elem, sizeof(b16));
                            val = ggml_bf16_to_fp32(b16);
                        } else if (wl->type == GGML_TYPE_F16) {
                            ggml_fp16_t f16{};
                            std::memcpy(&f16, elem, sizeof(f16));
                            val = ggml_fp16_to_fp32(f16);
                        } else {
                            std::memcpy(&val, elem, sizeof(val));
                        }
                        col_f32[static_cast<std::size_t>(c)] = val;
                    }
                    ggml_backend_tensor_set(taps[l][tap], col_f32.data(), 0, col_f32.size() * sizeof(float));
                }
            }
            bound_buffer_handle = w_cur->buffer;
        }
        return taps[il][k];
    }
};

static PrecastPleConvCache g_ple_conv_cache;

} // namespace

extern "C" void qwen_ple_fusion_stats(std::uint64_t * out_precast_graph_hits, std::uint64_t * out_joined_kv_graph_hits) {
    if (out_precast_graph_hits) {
        *out_precast_graph_hits = g_ple_conv_cache.precast_hits.load(std::memory_order_relaxed);
    }
    if (out_joined_kv_graph_hits) {
        *out_joined_kv_graph_hits = g_ple_conv_cache.joined_kv_hits.load(std::memory_order_relaxed);
    }
}
