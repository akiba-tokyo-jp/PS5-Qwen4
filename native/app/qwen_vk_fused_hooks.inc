// SPDX-License-Identifier: MIT
// Fused PS5 gfx1013 Wave64 GDN Vulkan pipeline dispatch hooks + Zero-Node Canonical-32 Multi-Chunk Prefill wrappers.
#include "qwen_gdn_fused_spv.h"
#include "expert_routing_policy.h"
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

vk_subbuffer _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(
    const ggml_backend_vk_context * ctx, const ggml_tensor * t, bool allow_misaligned)
    asm("_Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb");

void _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
    ggml_backend_vk_context * ctx, vk_pipeline & pipeline, uint32_t n)
    asm("_Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj");

void __real__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * src0, ggml_tensor * dst)
    asm("__real__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_");

void __wrap__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * src0, ggml_tensor * dst)
    asm("__wrap__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_");

void __real__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
    asm("__real__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi");

void __wrap__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
    asm("__wrap__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi");

void __real__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
    asm("__real__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi");

void __wrap__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
    asm("__wrap__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi");

void __real__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx,
    const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
    const ggml_tensor * mask, const ggml_tensor * sinks, ggml_tensor * dst)
    asm("__real__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_");

void __wrap__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx,
    const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
    const ggml_tensor * mask, const ggml_tensor * sinks, ggml_tensor * dst)
    asm("__wrap__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_");

void __real__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, ggml_cgraph * cgraph, int node_idx)
    asm("__real__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi");

void __wrap__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, ggml_cgraph * cgraph, int node_idx)
    asm("__wrap__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi");

extern "C" __attribute__((weak)) void qwen_shadow_register_layer_router(
    unsigned il, const float * w_gate_uma, const float * cur_uma, unsigned n_rows) noexcept;
extern "C" bool qwen_app_route_is_decode();

static_assert(offsetof(vk_device_struct, max_nodes_per_submit) == 0x3f4, "vk_device_struct max_nodes_per_submit offset mismatch");

namespace {

struct QwenMtpShortlistPushConstants {
    uint32_t n_vocab;
    uint32_t n_active;
    uint32_t w_byte_off;
    uint32_t x_f32_off;
    uint32_t ids_u32_off;
    uint32_t dst_u32_off;
};

struct QwenGdnGatesPushConstants {
    uint32_t num_v_heads;
    uint32_t n_tokens;
    uint32_t nb_b1;
    uint32_t nb_a1;
    uint32_t b_off;
    uint32_t a_off;
    uint32_t dt_off;
    uint32_t sa_off;
    uint32_t d_off;
};

struct QwenGdnInplacePushConstants {
    uint32_t H;
    uint32_t n_tokens;
    uint32_t n_seqs;
    uint32_t sq1, sq2, sq3;
    uint32_t sv1, sv2, sv3;
    uint32_t sb1, sb2, sb3;
    uint32_t neq1, rq3;
    float    scale;
    uint32_t q_base;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t g_base;
    uint32_t b_base;
    uint32_t sin_base;
    uint32_t sout_base;
    uint32_t dst_base;
};

struct QwenRng128PushConstants {
    uint32_t H;
    uint32_t nb_z1;
    uint32_t nb_z2;
    uint32_t x_off;
    uint32_t w_off;
    uint32_t z_off;
    uint32_t d_off;
    float    eps;
};

struct QwenGdnConvSiluL2PushConstants {
    uint32_t nb01_f32;
    uint32_t nb02_f32;
    uint32_t nb11_f32;
    uint32_t dst_nb1_f32;
    uint32_t dst_nb2_f32;
    uint32_t qk_heads;
    uint32_t src0_off;
    uint32_t src1_off;
    uint32_t dst_off;
    float    eps_div_128;
    float    inv_sqrt_128;
};

struct QwenGdnConvSiluL2Dec1PushConstants {
    uint32_t nb11_f32;
    uint32_t nb_x1_f32;
    uint32_t dst_nb1_f32;
    uint32_t n_tokens;
    uint32_t qk_heads;
    uint32_t sin_off;
    uint32_t x_off;
    uint32_t w_off;
    uint32_t sout_off;
    uint32_t dst_off;
    float    eps_div_128;
    float    inv_sqrt_128;
};

struct QwenArgmaxMarginPushConstants {
    uint32_t n_vocab;
    uint32_t nb_src1_f32;
    uint32_t nb_dst1_u32;
    uint32_t src_off;
    uint32_t dst_off;
};

struct QwenGdnFusedPipelines {
    vk_device_struct * bound_dev = nullptr;
    vk_pipeline gdn_gt;
    vk_pipeline gdn_ip;
    vk_pipeline rng_128;
    vk_pipeline gdn_csl;
    vk_pipeline gdn_cs1;
    vk_pipeline argmax_m;
    vk_pipeline mtp_sl;
};

static QwenGdnFusedPipelines g_qwen_gdn_pipes;
static std::mutex g_qwen_gdn_pipe_mtx;
static std::atomic<uint64_t> g_qwen_gdn_counts[5]{};
static std::atomic<uint64_t> g_qwen_argmax_margin_dispatches{0};
static std::atomic<uint64_t> g_qwen_mtp_shortlist_dispatches{0};
static std::atomic<uint64_t> g_qwen_gpu_cache_rank_dispatches{0};

// === Route ② & ① + ⑤-B: Coherent UMA Router Trace + MTP Shortlist IDs + GPU Checkpoint Buffers ===
static constexpr size_t kQwenSpecSelStrideBytes    = 128u; // up to Width-4 (4 tokens * Top-8 * 4B = 128B/layer)
static constexpr size_t kQwenSpecSelMaxLayers      = 64u;
static constexpr size_t kQwenSpecSelBufBytes       = kQwenSpecSelStrideBytes * kQwenSpecSelMaxLayers; // 8 KiB
static constexpr size_t kQwenMtpVocabIdsOffset     = kQwenSpecSelBufBytes; // 8192 B aligned descriptor base
static constexpr uint32_t kQwenMtpMaxVocabIds      = 154000u;              // 148,299 base + up to 5,701 dynamic IDs
static constexpr size_t kQwenSpecSelTotalBufBytes  = kQwenMtpVocabIdsOffset + kQwenMtpMaxVocabIds * sizeof(uint32_t);
static constexpr size_t kQwenSpecWindowCkptBytes   = 24ull << 20;  // 24 MiB: [0..8 MiB) pre-window galloc + [8..24 MiB) boundary live-across (GDN state deduplicated via A-1)
static constexpr size_t kQwenSpecPreWinCkptBytes   = 8ull << 20;
static constexpr size_t kQwenSpecBndryCkptOffset   = kQwenSpecPreWinCkptBytes;
static constexpr size_t kQwenSpecBndryCkptBytes    = kQwenSpecWindowCkptBytes - kQwenSpecPreWinCkptBytes; // 16 MiB
static constexpr size_t kQwenMtpRecrCkptOffset     = kQwenSpecWindowCkptBytes;
static constexpr size_t kQwenMtpRecrCkptBytes      = 32ull << 20;  // optional MTP slice (not allocated when enable_mtp_slice=false)

static vk_buffer g_qwen_spec_sel_buf;
static vk_buffer g_qwen_spec_ckpt_buf;
static std::mutex g_qwen_spec_buf_mtx;
static std::atomic<uint32_t> g_qwen_mtp_base_vocab_count{0u};
static std::atomic<uint32_t> g_qwen_mtp_active_vocab_count{0u};
static thread_local bool g_qwen_spec_sel_trace_active = false;
static thread_local uint32_t g_qwen_spec_traced_mask_lo = 0u;
static thread_local uint32_t g_qwen_spec_traced_mask_hi = 0u;
static thread_local uint32_t g_qwen_spec_bndry_mask_lo = 0u;
static thread_local uint32_t g_qwen_spec_bndry_mask_hi = 0u;

struct QwenCkptSpan {
    vk_buffer buf;
    vk_buffer ckpt_buf;           // nullptr => g_qwen_spec_ckpt_buf; non-null => external recurrent checkpoint buffer (restore-only!)
    size_t src_off;
    size_t ckpt_off;
    size_t size;
    int16_t state_split = -1;     // -1 = pre-window galloc_buf live-in; >= 0 = recurrent/conv state mutated in split k
    int32_t max_reader_node = -1; // highest graph node index reading this pre-window galloc_buf tensor
};

struct QwenExtRecrEntry {
    vk_buffer_struct * src_raw = nullptr;
    vk_buffer ckpt_buf;
    size_t src_off = 0;
    size_t ckpt_off = 0;
    size_t size = 0;
};
static std::mutex g_qwen_ext_recr_mtx;
static std::vector<QwenExtRecrEntry> g_qwen_ext_recr_entries;
static std::atomic<bool> g_qwen_ext_recr_active{false};

static thread_local std::array<std::vector<QwenCkptSpan>, kQwenSpecSelMaxLayers> g_qwen_spec_bndry_spans{};
static thread_local std::array<const ggml_tensor *, kQwenSpecSelMaxLayers> g_qwen_spec_bndry_prob_node{};
static thread_local std::array<int32_t, kQwenSpecSelMaxLayers> g_qwen_spec_bndry_end_delta{};

static inline void qwen_relax_decode_submit_node_cap(ggml_backend_vk_context * ctx) noexcept {
    // Upstream ggml_backend_vk_graph_compute asserts device->max_nodes_per_submit == 1 on entry, sets it to 256
    // during node recording, and resets it to 1 on exit. Keep 256 during Prefill so RADV kicks Batch #1 to the GPU
    // while CPU finishes recording tail nodes, and promote 256 -> 1536 inside Decode graph passes.
    if (ctx && ctx->device && ctx->device->max_nodes_per_submit == 256u &&
        (g_qwen_spec_sel_trace_active || qwen_app_route_is_decode())) {
        ctx->device->max_nodes_per_submit = 1536u;
    }
}

static inline void qwen_mark_layer_bndry_captured(unsigned il) noexcept {
    if (il < 32u) g_qwen_spec_bndry_mask_lo |= (1u << il);
    else if (il < 64u) g_qwen_spec_bndry_mask_hi |= (1u << (il - 32u));
}
static inline void qwen_unmark_layer_bndry_captured(unsigned il) noexcept {
    if (il < 32u) g_qwen_spec_bndry_mask_lo &= ~(1u << il);
    else if (il < 64u) g_qwen_spec_bndry_mask_hi &= ~(1u << (il - 32u));
}
static inline bool qwen_is_layer_bndry_captured(unsigned il) noexcept {
    if (il < 32u) return (g_qwen_spec_bndry_mask_lo & (1u << il)) != 0u;
    if (il < 64u) return (g_qwen_spec_bndry_mask_hi & (1u << (il - 32u))) != 0u;
    return false;
}
static inline void qwen_clear_bndry_captures() noexcept {
    g_qwen_spec_bndry_mask_lo = 0u;
    g_qwen_spec_bndry_mask_hi = 0u;
    for (size_t i = 0; i < kQwenSpecSelMaxLayers; ++i) {
        g_qwen_spec_bndry_spans[i].clear();
        g_qwen_spec_bndry_prob_node[i] = nullptr;
        g_qwen_spec_bndry_end_delta[i] = 0;
    }
}

static inline void qwen_mark_layer_traced(unsigned il) noexcept {
    if (il < 32u) g_qwen_spec_traced_mask_lo |= (1u << il);
    else if (il < 64u) g_qwen_spec_traced_mask_hi |= (1u << (il - 32u));
}
static inline void qwen_unmark_layer_traced(unsigned il) noexcept {
    if (il < 32u) g_qwen_spec_traced_mask_lo &= ~(1u << il);
    else if (il < 64u) g_qwen_spec_traced_mask_hi &= ~(1u << (il - 32u));
}
static inline bool qwen_is_layer_traced(unsigned il) noexcept {
    if (il < 32u) return (g_qwen_spec_traced_mask_lo & (1u << il)) != 0u;
    if (il < 64u) return (g_qwen_spec_traced_mask_hi & (1u << (il - 32u))) != 0u;
    return false;
}
static inline void qwen_clear_traced_layers() noexcept {
    g_qwen_spec_traced_mask_lo = 0u;
    g_qwen_spec_traced_mask_hi = 0u;
}

static void qwen_record_topk_sel_trace(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const ggml_cgraph * cgraph,
    int node_idx,
    const ggml_tensor * prob_node,
    const vk_subbuffer & ids_buf,
    const ggml_tensor * ids,
    unsigned il) noexcept
{
    if (!g_qwen_spec_sel_trace_active || !g_qwen_spec_sel_buf || !ids || il >= kQwenSpecSelMaxLayers ||
        ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
        ids->ne[0] <= 0 || ids->ne[1] < 1 || ids->ne[1] > 4 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        !ids_buf.buffer || !subctx || !subctx->s || !subctx->s->buffer) {
        return;
    }
    const size_t row_bytes = static_cast<size_t>(ids->ne[0]) * sizeof(int32_t);
    const size_t n_rows    = static_cast<size_t>(ids->ne[1]);
    const size_t dst_bytes = row_bytes * n_rows;
    if (dst_bytes == 0u || dst_bytes > kQwenSpecSelStrideBytes || ids->nb[1] < row_bytes) {
        return;
    }
    const size_t src_span = (n_rows - 1u) * ids->nb[1] + row_bytes;
    if (ids_buf.offset + src_span > ids_buf.buffer->size) {
        return;
    }

    // Check whether this topk_moe dispatch is the exact final non-empty op before orig_splits[k].i_start
    // (allowing build_moe_cache_slots's trailing GGML_OP_CONT on selected_experts for n_tokens = 2..4).
    bool record_bndry = false;
    const ggml_tensor * trailing_ids_cont = nullptr;
    vk_subbuffer trailing_cont_sb{};
    size_t trailing_cont_off = 0u;
    const auto & bspans = g_qwen_spec_bndry_spans[il];
    if (g_qwen_spec_ckpt_buf && !bspans.empty() && ctx && cgraph && prob_node &&
        g_qwen_spec_bndry_prob_node[il] == prob_node && g_qwen_spec_bndry_end_delta[il] > 0) {
        const int after_fused = node_idx + 1 + static_cast<int>(ctx->num_additional_fused_ops);
        const int split_end   = node_idx + static_cast<int>(g_qwen_spec_bndry_end_delta[il]);
        if (after_fused <= split_end && split_end <= cgraph->n_nodes) {
            record_bndry = true;
            for (int j = after_fused; j < split_end; ++j) {
                ggml_tensor * trailing = cgraph->nodes[j];
                if (!trailing || ggml_vk_is_empty(trailing)) {
                    continue;
                }
                if (!trailing_ids_cont &&
                    trailing->op == GGML_OP_CONT &&
                    trailing->src[0] == ids &&
                    trailing->type == GGML_TYPE_I32 &&
                    ggml_is_contiguous(trailing) &&
                    ggml_nbytes(trailing) == dst_bytes) {
                    const vk_subbuffer csb =
                        _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, trailing, true);
                    const size_t coff = csb.offset + get_misalign_bytes(ctx, trailing);
                    if (csb.buffer && coff + dst_bytes <= csb.buffer->size) {
                        trailing_ids_cont = trailing;
                        trailing_cont_sb  = csb;
                        trailing_cont_off = coff;
                        continue;
                    }
                }
                record_bndry = false;
                trailing_ids_cont = nullptr;
                break;
            }
        }
    }

    vk::CommandBuffer & cmd = subctx->s->buffer->buf;
    if (record_bndry) {
        vk::MemoryBarrier mb_pre(
            vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite);
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eTransfer,
            {},
            { mb_pre },
            {},
            {});
    } else {
        vk::BufferMemoryBarrier b_pre(
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eTransferRead,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            ids_buf.buffer->buffer,
            ids_buf.offset,
            src_span);
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eTransfer,
            {},
            {},
            { b_pre },
            {});
    }

    const vk::DeviceSize dst_base = static_cast<vk::DeviceSize>(il) * kQwenSpecSelStrideBytes;
    if (n_rows == 1u || ids->nb[1] == row_bytes) {
        vk::BufferCopy bc(ids_buf.offset, dst_base, dst_bytes);
        cmd.copyBuffer(ids_buf.buffer->buffer, g_qwen_spec_sel_buf->buffer, { bc });
    } else {
        std::array<vk::BufferCopy, 4> bcs{};
        for (size_t r = 0; r < n_rows; ++r) {
            bcs[r] = vk::BufferCopy(ids_buf.offset + r * ids->nb[1], dst_base + r * row_bytes, row_bytes);
        }
        cmd.copyBuffer(ids_buf.buffer->buffer, g_qwen_spec_sel_buf->buffer, static_cast<uint32_t>(n_rows), bcs.data());
    }

    if (record_bndry) {
        if (trailing_ids_cont) {
            if (n_rows == 1u || ids->nb[1] == row_bytes) {
                vk::BufferCopy bc_c(ids_buf.offset, trailing_cont_off, dst_bytes);
                cmd.copyBuffer(ids_buf.buffer->buffer, trailing_cont_sb.buffer->buffer, { bc_c });
            } else {
                std::array<vk::BufferCopy, 4> bcs_c{};
                for (size_t r = 0; r < n_rows; ++r) {
                    bcs_c[r] = vk::BufferCopy(
                        ids_buf.offset + r * ids->nb[1],
                        trailing_cont_off + r * row_bytes,
                        row_bytes);
                }
                cmd.copyBuffer(
                    ids_buf.buffer->buffer,
                    trailing_cont_sb.buffer->buffer,
                    static_cast<uint32_t>(n_rows),
                    bcs_c.data());
            }
            vk::MemoryBarrier mb_cont(
                vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eTransferRead);
            cmd.pipelineBarrier(
                vk::PipelineStageFlagBits::eTransfer,
                vk::PipelineStageFlagBits::eTransfer,
                {},
                { mb_cont },
                {},
                {});
        }
        for (const auto & sp : bspans) {
            if (!sp.buf || sp.size == 0u) continue;
            vk::BufferCopy bc(sp.src_off, sp.ckpt_off, sp.size);
            cmd.copyBuffer(sp.buf->buffer, g_qwen_spec_ckpt_buf->buffer, { bc });
        }
        vk::MemoryBarrier mb_post(
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eTransferRead |
            vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer |
            vk::PipelineStageFlagBits::eComputeShader,
            {},
            { mb_post },
            {},
            {});
        qwen_mark_layer_bndry_captured(il);
    } else {
        vk::BufferMemoryBarrier b_post(
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eHostRead,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            g_qwen_spec_sel_buf->buffer,
            dst_base,
            dst_bytes);
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost,
            {},
            {},
            { b_post },
            {});
    }

    qwen_mark_layer_traced(il);
}

static vk_pipeline qwen_create_raw_spv_pipeline(
    vk_device & device,
    const char * name,
    const uint32_t * spv_words,
    size_t spv_bytes,
    uint32_t param_count,
    uint32_t push_const_size,
    std::array<uint32_t, 3> wg_denoms,
    bool require_full_sg = false,
    uint32_t req_sg_size = 0)
{
    vk_pipeline p = std::make_shared<vk_pipeline_struct>();
    p->name = name;
    p->push_constant_size = push_const_size;
    p->parameter_count = param_count;
    p->wg_denoms = wg_denoms;
    p->align = 1;
    p->initialized = true;

    vk::ShaderModuleCreateInfo smci({}, spv_bytes, spv_words);
    p->shader_module = device->device.createShaderModule(smci);

    vk::PushConstantRange pcr(vk::ShaderStageFlagBits::eCompute, 0, push_const_size);
    vk::PipelineLayoutCreateInfo plci({}, device->dsl, pcr);
    p->layout = device->device.createPipelineLayout(plci);

    vk::PipelineShaderStageCreateFlags stage_flags{};
    if (device->subgroup_require_full_support && require_full_sg) {
        stage_flags |= vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroupsEXT;
    }
    vk::PipelineShaderStageCreateInfo ssci(
        stage_flags,
        vk::ShaderStageFlagBits::eCompute,
        p->shader_module,
        "main",
        nullptr);

    vk::PipelineShaderStageRequiredSubgroupSizeCreateInfoEXT rss{};
    rss.requiredSubgroupSize = req_sg_size;
    if (device->subgroup_size_control && req_sg_size > 0 &&
        device->subgroup_min_size <= req_sg_size && req_sg_size <= device->subgroup_max_size) {
        ssci.setPNext(&rss);
    }

    vk::ComputePipelineCreateInfo cpci({}, ssci, p->layout);
    vk::PipelineRobustnessCreateInfoEXT rci{};
    if (device->pipeline_robustness) {
        rci.storageBuffers = vk::PipelineRobustnessBufferBehaviorEXT::eDisabled;
        rci.uniformBuffers = vk::PipelineRobustnessBufferBehaviorEXT::eDisabled;
        cpci.setPNext(&rci);
    }
    p->pipeline = device->device.createComputePipeline(VK_NULL_HANDLE, cpci).value;
    {
        std::lock_guard<std::mutex> lk(device->compile_mutex);
        device->all_pipelines.push_back(p);
        p->compiled = true;
        p->compile_pending = false;
    }
    return p;
}

static void qwen_ensure_gdn_pipelines(ggml_backend_vk_context * ctx) {
    if (g_qwen_gdn_pipes.bound_dev == ctx->device.get() && g_qwen_gdn_pipes.gdn_gt) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_qwen_gdn_pipe_mtx);
    if (g_qwen_gdn_pipes.bound_dev == ctx->device.get() && g_qwen_gdn_pipes.gdn_gt) {
        return;
    }
    vk_device & dev = ctx->device;
    const uint32_t sg = dev->subgroup_size;
    g_qwen_gdn_pipes.gdn_gt = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_gdn_gates", qwen_ps5_gdn_gates_spv, qwen_ps5_gdn_gates_spv_bytes,
        5, sizeof(QwenGdnGatesPushConstants), {64u, 1u, 1u}, false, 0);
    g_qwen_gdn_pipes.gdn_ip = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_gdn_inplace", qwen_ps5_gdn_inplace_spv, qwen_ps5_gdn_inplace_spv_bytes,
        8, sizeof(QwenGdnInplacePushConstants), {1u, 1u, 8u}, true, sg);
    g_qwen_gdn_pipes.rng_128 = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_rms_norm_gated128", qwen_ps5_rms_norm_gated128_spv, qwen_ps5_rms_norm_gated128_spv_bytes,
        4, sizeof(QwenRng128PushConstants), {128u, 1u, 1u}, true, sg);
    g_qwen_gdn_pipes.gdn_csl = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_gdn_conv_silu_l2", qwen_ps5_gdn_conv_silu_l2_spv, qwen_ps5_gdn_conv_silu_l2_spv_bytes,
        3, sizeof(QwenGdnConvSiluL2PushConstants), {128u, 1u, 1u}, true, sg);
    g_qwen_gdn_pipes.gdn_cs1 = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_gdn_conv_silu_l2_dec1", qwen_ps5_gdn_conv_silu_l2_dec1_spv, qwen_ps5_gdn_conv_silu_l2_dec1_spv_bytes,
        5, sizeof(QwenGdnConvSiluL2Dec1PushConstants), {128u, 1u, 1u}, true, sg);
    g_qwen_gdn_pipes.argmax_m = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_argmax_margin", qwen_ps5_argmax_margin_spv, qwen_ps5_argmax_margin_spv_bytes,
        2, sizeof(QwenArgmaxMarginPushConstants), {256u, 1u, 1u}, false, 0);
    if (sg == 64u) {
        g_qwen_gdn_pipes.mtp_sl = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_mtp_shortlist_q8_0", qwen_ps5_mtp_shortlist_q8_0_spv, qwen_ps5_mtp_shortlist_q8_0_spv_bytes,
            4, sizeof(QwenMtpShortlistPushConstants), {256u, 1u, 1u}, true, sg);
    }
    g_qwen_gdn_pipes.bound_dev = dev.get();
}

static inline uint32_t qwen_f32_off(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
    return static_cast<uint32_t>(get_misalign_bytes(ctx, t) / sizeof(float));
}

} // namespace

extern "C" __attribute__((visibility("default"))) void qwen_gdn_conv_l2_stats(uint64_t * out2) noexcept {
    if (!out2) return;
    out2[0] = g_qwen_gdn_counts[3].load(std::memory_order_relaxed);
    out2[1] = g_qwen_gdn_counts[4].load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) void qwen_gdn_fused_stats(uint64_t * out3) noexcept {
    if (!out3) return;
    for (int i = 0; i < 3; ++i) {
        out3[i] = g_qwen_gdn_counts[i].load(std::memory_order_relaxed);
    }
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_gpu_cache_rank_dispatch_count() noexcept {
    return g_qwen_gpu_cache_rank_dispatches.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_argmax_margin_dispatch_count() noexcept {
    return g_qwen_argmax_margin_dispatches.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_mtp_shortlist_dispatch_count() noexcept {
    return g_qwen_mtp_shortlist_dispatches.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) bool qwen_vk_set_mtp_base_vocab_ids(
    const uint32_t * ids, uint32_t count) noexcept
{
    if (!ids || count == 0u || count > kQwenMtpMaxVocabIds) return false;
    std::lock_guard<std::mutex> lk(g_qwen_spec_buf_mtx);
    if (!g_qwen_spec_sel_buf || !g_qwen_spec_sel_buf->ptr ||
        g_qwen_spec_sel_buf->size < kQwenMtpVocabIdsOffset + static_cast<size_t>(count) * sizeof(uint32_t)) {
        return false;
    }
    auto * dst = reinterpret_cast<uint32_t *>(
        static_cast<uint8_t *>(g_qwen_spec_sel_buf->ptr) + kQwenMtpVocabIdsOffset);
    std::memcpy(dst, ids, static_cast<size_t>(count) * sizeof(uint32_t));
    g_qwen_mtp_base_vocab_count.store(count, std::memory_order_release);
    g_qwen_mtp_active_vocab_count.store(count, std::memory_order_release);
    return true;
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_vk_update_mtp_dynamic_vocab_ids(
    const uint32_t * extra_ids, uint32_t extra_count) noexcept
{
    const uint32_t base = g_qwen_mtp_base_vocab_count.load(std::memory_order_acquire);
    if (base == 0u || !g_qwen_spec_sel_buf || !g_qwen_spec_sel_buf->ptr) return 0u;
    const uint32_t room = (base < kQwenMtpMaxVocabIds) ? (kQwenMtpMaxVocabIds - base) : 0u;
    const uint32_t add  = (extra_ids && extra_count > 0u) ? std::min(extra_count, room) : 0u;
    if (add > 0u) {
        auto * dst = reinterpret_cast<uint32_t *>(
            static_cast<uint8_t *>(g_qwen_spec_sel_buf->ptr) + kQwenMtpVocabIdsOffset) + base;
        std::memcpy(dst, extra_ids, static_cast<size_t>(add) * sizeof(uint32_t));
    }
    const uint32_t total = base + add;
    g_qwen_mtp_active_vocab_count.store(total, std::memory_order_release);
    return total;
}

extern "C" __attribute__((visibility("default"))) bool qwen_vk_append_mtp_dynamic_vocab_id(uint32_t tok_id) noexcept {
    const uint32_t base = g_qwen_mtp_base_vocab_count.load(std::memory_order_acquire);
    const uint32_t cur  = g_qwen_mtp_active_vocab_count.load(std::memory_order_acquire);
    if (base == 0u || cur < base || cur >= kQwenMtpMaxVocabIds || !g_qwen_spec_sel_buf || !g_qwen_spec_sel_buf->ptr) {
        return false;
    }
    auto * dst = reinterpret_cast<uint32_t *>(
        static_cast<uint8_t *>(g_qwen_spec_sel_buf->ptr) + kQwenMtpVocabIdsOffset);
    dst[cur] = tok_id;
    g_qwen_mtp_active_vocab_count.store(cur + 1u, std::memory_order_release);
    return true;
}

extern "C" __attribute__((visibility("default"))) bool qwen_vk_mtp_shortlist_ready() noexcept {
    auto * owner = qwen_app::scheduler_slot_map_owner;
    if (!owner || !owner->backend()) return false;
    auto * vk_ctx = static_cast<ggml_backend_vk_context *>(owner->backend()->context);
    if (!vk_ctx || !vk_ctx->device || vk_ctx->device->subgroup_size != 64u) return false;
    return g_qwen_mtp_active_vocab_count.load(std::memory_order_acquire) > 0u &&
           g_qwen_spec_sel_buf != nullptr;
}

void __wrap__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * src0, ggml_tensor * dst)
{
    qwen_relax_decode_submit_node_cap(ctx);
    if (!dst || dst->name[0] != 'q') {
        __real__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(ctx, subctx, src0, dst);
        return;
    }

    if (std::strncmp(dst->name, "qwen_mtp_sl_am", 14) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.mtp_sl;
        const uint32_t n_active = g_qwen_mtp_active_vocab_count.load(std::memory_order_acquire);
        const ggml_tensor * t_x = dst->src[0];
        const ggml_tensor * t_w = dst->src[1];
        const uint32_t w_misalign = t_w ? get_misalign_bytes(ctx, t_w) : 3u;
        GGML_ASSERT(pipe && g_qwen_spec_sel_buf && n_active > 0u && t_x && t_w && (w_misalign & 3u) == 0u);
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        QwenMtpShortlistPushConstants pc{
            static_cast<uint32_t>(t_w->ne[1]),
            n_active,
            w_misalign,
            qwen_f32_off(ctx, t_x),
            0u,
            qwen_f32_off(ctx, dst),
        };

        const vk_subbuffer b_w   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_w, true);
        const vk_subbuffer b_x   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x, true);
        const vk_subbuffer b_ids = { g_qwen_spec_sel_buf, kQwenMtpVocabIdsOffset, static_cast<size_t>(n_active) * sizeof(uint32_t) };
        const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst, true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_w, b_x, b_ids, b_dst }, pc, { 256u * 256u, 1u, 1u });
        g_qwen_argmax_margin_dispatches.fetch_add(1, std::memory_order_relaxed);
        g_qwen_mtp_shortlist_dispatches.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_gdn_cs1_", 13) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.gdn_cs1;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_sin  = dst->src[0];
        const ggml_tensor * t_x    = dst->src[1];
        const ggml_tensor * t_w    = dst->src[2];
        const ggml_tensor * t_sout = dst->src[3];

        const uint32_t qk_heads = static_cast<uint32_t>(dst->op_params[0]);
        float eps = 1e-6f;
        std::memcpy(&eps, &dst->op_params[1], sizeof(float));
        const uint32_t conv_channels = static_cast<uint32_t>(dst->ne[0]);
        const uint32_t n_tokens      = static_cast<uint32_t>(dst->ne[1]);

        QwenGdnConvSiluL2Dec1PushConstants pc{
            static_cast<uint32_t>(t_w->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_x->nb[1] / sizeof(float)),
            static_cast<uint32_t>(dst->nb[1] / sizeof(float)),
            n_tokens,
            qk_heads,
            qwen_f32_off(ctx, t_sin),
            qwen_f32_off(ctx, t_x),
            qwen_f32_off(ctx, t_w),
            qwen_f32_off(ctx, t_sout),
            qwen_f32_off(ctx, dst),
            eps / 128.0f,
            1.0f / std::sqrt(128.0f),
        };

        const vk_subbuffer b_sin  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_sin,  true);
        const vk_subbuffer b_x    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x,    true);
        const vk_subbuffer b_w    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_w,    true);
        const vk_subbuffer b_sout = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_sout, true);
        const vk_subbuffer b_d    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,    true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_sin, b_x, b_w, b_sout, b_d }, pc, { conv_channels, 1u, 1u });
        ctx->unsynced_nodes_written.push_back(t_sout);
        g_qwen_gdn_counts[3].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_argmax_m", 13) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.argmax_m;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_src = dst->src[0];
        const uint32_t n_vocab = static_cast<uint32_t>(t_src->ne[0]);
        const uint32_t n_out   = static_cast<uint32_t>(dst->ne[1]);

        QwenArgmaxMarginPushConstants pc{
            n_vocab,
            static_cast<uint32_t>(t_src->nb[1] / sizeof(float)),
            static_cast<uint32_t>(dst->nb[1] / sizeof(uint32_t)),
            qwen_f32_off(ctx, t_src),
            qwen_f32_off(ctx, dst),
        };

        const vk_subbuffer b_src = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_src, true);
        const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,   true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_src, b_dst }, pc, { 256u * 256u, n_out, 1u });
        g_qwen_argmax_margin_dispatches.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_gdn_csl_", 13) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.gdn_csl;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_in = dst->src[0];
        const ggml_tensor * t_w  = dst->src[1];

        const uint32_t qk_heads = static_cast<uint32_t>(dst->op_params[0]);
        float eps = 1e-6f;
        std::memcpy(&eps, &dst->op_params[1], sizeof(float));
        const uint32_t conv_channels = static_cast<uint32_t>(dst->ne[0]);
        const uint32_t n_seq_tokens  = static_cast<uint32_t>(dst->ne[1]);
        const uint32_t n_seqs        = static_cast<uint32_t>(dst->ne[2]);

        QwenGdnConvSiluL2PushConstants pc{
            static_cast<uint32_t>(t_in->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_in->nb[2] / sizeof(float)),
            static_cast<uint32_t>(t_w->nb[1] / sizeof(float)),
            static_cast<uint32_t>(dst->nb[1] / sizeof(float)),
            static_cast<uint32_t>(dst->nb[2] / sizeof(float)),
            qk_heads,
            qwen_f32_off(ctx, t_in),
            qwen_f32_off(ctx, t_w),
            qwen_f32_off(ctx, dst),
            eps / 128.0f,
            1.0f / std::sqrt(128.0f),
        };

        const vk_subbuffer b_in = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_in, true);
        const vk_subbuffer b_w  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_w,  true);
        const vk_subbuffer b_d  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,  true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_in, b_w, b_d }, pc, { conv_channels, n_seq_tokens, n_seqs });
        g_qwen_gdn_counts[4].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_gdn_gt_", 12) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.gdn_gt;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_b  = dst->src[0];
        const ggml_tensor * t_a  = dst->src[1];
        const ggml_tensor * t_dt = dst->src[2];
        const ggml_tensor * t_sa = dst->src[3];

        const uint32_t num_v_heads = static_cast<uint32_t>(dst->ne[0]);
        const uint32_t n_tokens    = static_cast<uint32_t>(dst->ne[1] * dst->ne[2]);

        QwenGdnGatesPushConstants pc{
            num_v_heads,
            n_tokens,
            static_cast<uint32_t>(t_b->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_a->nb[1] / sizeof(float)),
            qwen_f32_off(ctx, t_b),
            qwen_f32_off(ctx, t_a),
            qwen_f32_off(ctx, t_dt),
            qwen_f32_off(ctx, t_sa),
            qwen_f32_off(ctx, dst),
        };

        const vk_subbuffer b_b  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_b,  true);
        const vk_subbuffer b_a  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_a,  true);
        const vk_subbuffer b_dt = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_dt, true);
        const vk_subbuffer b_sa = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_sa, true);
        const vk_subbuffer b_d  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,  true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_b, b_a, b_dt, b_sa, b_d }, pc, { 64u, n_tokens, 1u });
        g_qwen_gdn_counts[0].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_gdn_ip_", 12) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.gdn_ip;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_q    = dst->src[0];
        const ggml_tensor * t_k    = dst->src[1];
        const ggml_tensor * t_v    = dst->src[2];
        const ggml_tensor * t_g    = dst->src[3];
        const ggml_tensor * t_beta = dst->src[4];
        const ggml_tensor * t_sin  = dst->src[5];
        const ggml_tensor * t_sout = dst->src[6];

        const uint32_t S_v      = static_cast<uint32_t>(t_v->ne[0]);
        const uint32_t H        = static_cast<uint32_t>(t_v->ne[1]);
        const uint32_t n_tokens = static_cast<uint32_t>(t_v->ne[2]);
        const uint32_t n_seqs   = static_cast<uint32_t>(t_v->ne[3]);

        QwenGdnInplacePushConstants pc{
            H, n_tokens, n_seqs,
            static_cast<uint32_t>(t_q->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_q->nb[2] / sizeof(float)),
            static_cast<uint32_t>(t_q->nb[3] / sizeof(float)),
            static_cast<uint32_t>(t_v->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_v->nb[2] / sizeof(float)),
            static_cast<uint32_t>(t_v->nb[3] / sizeof(float)),
            static_cast<uint32_t>(t_beta->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_beta->nb[2] / sizeof(float)),
            static_cast<uint32_t>(t_beta->nb[3] / sizeof(float)),
            static_cast<uint32_t>(t_q->ne[1]),
            static_cast<uint32_t>(t_v->ne[3] / t_q->ne[3]),
            1.0f / std::sqrt(static_cast<float>(S_v)),
            qwen_f32_off(ctx, t_q),
            qwen_f32_off(ctx, t_k),
            qwen_f32_off(ctx, t_v),
            qwen_f32_off(ctx, t_g),
            qwen_f32_off(ctx, t_beta),
            qwen_f32_off(ctx, t_sin),
            qwen_f32_off(ctx, t_sout),
            qwen_f32_off(ctx, dst),
        };

        const vk_subbuffer b_q    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_q,    true);
        const vk_subbuffer b_k    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_k,    true);
        const vk_subbuffer b_v    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_v,    true);
        const vk_subbuffer b_g    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_g,    true);
        const vk_subbuffer b_beta = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_beta, true);
        const vk_subbuffer b_sin  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_sin,  true);
        const vk_subbuffer b_sout = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_sout, true);
        const vk_subbuffer b_d    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,    true);

        ggml_vk_dispatch_pipeline(
            ctx, subctx, pipe, { b_q, b_k, b_v, b_g, b_beta, b_sin, b_sout, b_d }, pc, { H, n_seqs, S_v });
        ctx->unsynced_nodes_written.push_back(t_sout);
        g_qwen_gdn_counts[1].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_rng_128_", 13) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.rng_128;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_x = dst->src[0];
        const ggml_tensor * t_w = dst->src[1];
        const ggml_tensor * t_z = dst->src[2];

        float eps = 1e-6f;
        std::memcpy(&eps, &dst->op_params[1], sizeof(float));

        const uint32_t H        = static_cast<uint32_t>(dst->ne[1]);
        const uint32_t n_tokens = static_cast<uint32_t>(dst->ne[2] * dst->ne[3]);

        QwenRng128PushConstants pc{
            H,
            static_cast<uint32_t>(t_z->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_z->nb[2] / sizeof(float)),
            qwen_f32_off(ctx, t_x),
            qwen_f32_off(ctx, t_w),
            qwen_f32_off(ctx, t_z),
            qwen_f32_off(ctx, dst),
            eps,
        };

        const vk_subbuffer b_x = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x, true);
        const vk_subbuffer b_w = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_w, true);
        const vk_subbuffer b_z = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_z, true);
        const vk_subbuffer b_d = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst, true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_x, b_w, b_z, b_d }, pc, { 128u, H, n_tokens });
        g_qwen_gdn_counts[2].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    __real__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(ctx, subctx, src0, dst);
}

void __wrap__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
{
    qwen_relax_decode_submit_node_cap(ctx);
    ggml_tensor * dst = (cgraph && node_idx >= 0 && node_idx < cgraph->n_nodes) ? cgraph->nodes[node_idx] : nullptr;
    ggml_tensor * src0 = dst ? dst->src[0] : nullptr;
    ggml_tensor * src1 = dst ? dst->src[1] : nullptr;
    if (ctx && ctx->num_additional_fused_ops == 0 && dst && src0 && src1 &&
        dst->ne[1] > 32 && (dst->ne[1] % 32) == 0 && dst->ne[1] <= 512 &&
        dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[1] == dst->ne[1] && src1->ne[2] == 1 && src1->ne[3] == 1)
    {
        const ggml_tensor d_orig = *dst;
        ggml_tensor s1_view = *src1;
        s1_view.view_src = src1->view_src ? src1->view_src : src1;
        s1_view.ne[1] = 32;
        s1_view.nb[2] = 32 * src1->nb[1];
        s1_view.nb[3] = s1_view.nb[2];

        dst->view_src = d_orig.view_src ? d_orig.view_src : dst;
        dst->ne[1] = 32;
        dst->nb[2] = 32 * d_orig.nb[1];
        dst->nb[3] = dst->nb[2];
        dst->src[1] = &s1_view;

        for (int64_t off = 0; off < d_orig.ne[1]; off += 32) {
            s1_view.view_offs = src1->view_offs + static_cast<size_t>(off) * src1->nb[1];
            s1_view.data      = static_cast<uint8_t *>(s1_view.view_src->data) + s1_view.view_offs;
            dst->view_offs    = d_orig.view_offs + static_cast<size_t>(off) * d_orig.nb[1];
            ctx->prealloc_y_last_pipeline_used = nullptr;
            ctx->prealloc_y_last_tensor_used   = nullptr;
            __real__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(ctx, subctx, cgraph, node_idx);
        }
        ctx->prealloc_y_last_pipeline_used = nullptr;
        ctx->prealloc_y_last_tensor_used   = nullptr;
        *dst = d_orig;
        return;
    }
    __real__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(ctx, subctx, cgraph, node_idx);
}

void __wrap__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
{
    qwen_relax_decode_submit_node_cap(ctx);
    ggml_tensor * dst = (cgraph && node_idx >= 0 && node_idx < cgraph->n_nodes) ? cgraph->nodes[node_idx] : nullptr;
    ggml_tensor * src0 = dst ? dst->src[0] : nullptr;
    ggml_tensor * src1 = dst ? dst->src[1] : nullptr;
    ggml_tensor * src2 = dst ? dst->src[2] : nullptr;
    if (ctx && ctx->num_additional_fused_ops == 0 && dst && src0 && src1 && src2 &&
        dst->ne[2] > 32 && (dst->ne[2] % 32) == 0 && dst->ne[2] <= 512 && dst->ne[3] == 1 &&
        src1->ne[2] == dst->ne[2] && src1->ne[3] == 1 &&
        src2->ne[1] == dst->ne[2] && src2->ne[2] == 1 && src2->ne[3] == 1)
    {
        const ggml_tensor d_orig = *dst;
        ggml_tensor s1_view = *src1;
        s1_view.view_src = src1->view_src ? src1->view_src : src1;
        s1_view.ne[2] = 32;
        s1_view.nb[3] = 32 * src1->nb[2];

        ggml_tensor s2_view = *src2;
        s2_view.view_src = src2->view_src ? src2->view_src : src2;
        s2_view.ne[1] = 32;
        s2_view.nb[2] = 32 * src2->nb[1];
        s2_view.nb[3] = s2_view.nb[2];

        dst->view_src = d_orig.view_src ? d_orig.view_src : dst;
        dst->ne[2] = 32;
        dst->nb[3] = 32 * d_orig.nb[2];
        dst->src[1] = &s1_view;
        dst->src[2] = &s2_view;

        for (int64_t off = 0; off < d_orig.ne[2]; off += 32) {
            s1_view.view_offs = src1->view_offs + static_cast<size_t>(off) * src1->nb[2];
            s1_view.data      = static_cast<uint8_t *>(s1_view.view_src->data) + s1_view.view_offs;
            s2_view.view_offs = src2->view_offs + static_cast<size_t>(off) * src2->nb[1];
            s2_view.data      = static_cast<uint8_t *>(s2_view.view_src->data) + s2_view.view_offs;
            dst->view_offs    = d_orig.view_offs + static_cast<size_t>(off) * d_orig.nb[2];
            ctx->prealloc_y_last_pipeline_used = nullptr;
            ctx->prealloc_y_last_tensor_used   = nullptr;
            __real__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(ctx, subctx, cgraph, node_idx);
        }
        ctx->prealloc_y_last_pipeline_used = nullptr;
        ctx->prealloc_y_last_tensor_used   = nullptr;
        *dst = d_orig;
        return;
    }
    __real__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(ctx, subctx, cgraph, node_idx);
}

void __wrap__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx,
    const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
    const ggml_tensor * mask, const ggml_tensor * sinks, ggml_tensor * dst)
{
    if (ctx && q && k && v && mask && dst &&
        q->ne[1] > 32 && (q->ne[1] % 32) == 0 && q->ne[1] <= 512 && q->ne[3] == 1 &&
        mask->ne[1] == q->ne[1] && mask->ne[2] == 1 && mask->ne[3] == 1 &&
        dst->ne[2] == q->ne[1] && dst->ne[3] == 1)
    {
        ggml_tensor q_view = *q;
        q_view.view_src = q->view_src ? q->view_src : const_cast<ggml_tensor *>(q);
        q_view.ne[1] = 32;

        ggml_tensor m_view = *mask;
        m_view.view_src = mask->view_src ? mask->view_src : const_cast<ggml_tensor *>(mask);
        m_view.ne[1] = 32;
        m_view.nb[2] = 32 * mask->nb[1];
        m_view.nb[3] = m_view.nb[2];

        ggml_tensor d_view = *dst;
        d_view.view_src = dst->view_src ? dst->view_src : dst;
        d_view.ne[2] = 32;
        d_view.nb[3] = 32 * dst->nb[2];

        for (int64_t off = 0; off < q->ne[1]; off += 32) {
            q_view.view_offs = q->view_offs + static_cast<size_t>(off) * q->nb[1];
            q_view.data      = static_cast<uint8_t *>(q_view.view_src->data) + q_view.view_offs;
            m_view.view_offs = mask->view_offs + static_cast<size_t>(off) * mask->nb[1];
            m_view.data      = static_cast<uint8_t *>(m_view.view_src->data) + m_view.view_offs;
            d_view.view_offs = dst->view_offs + static_cast<size_t>(off) * dst->nb[2];
            d_view.data      = static_cast<uint8_t *>(d_view.view_src->data) + d_view.view_offs;
            __real__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_(
                ctx, subctx, &q_view, k, v, &m_view, sinks, &d_view);
        }
        return;
    }
    __real__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_(
        ctx, subctx, q, k, v, mask, sinks, dst);
}

void __wrap__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, ggml_cgraph * cgraph, int node_idx)
{
    qwen_relax_decode_submit_node_cap(ctx);
    if (ctx && cgraph && node_idx >= 0 &&
        node_idx + 7 < cgraph->n_nodes &&
        node_idx + ctx->num_additional_fused_ops < cgraph->n_nodes &&
        ctx->fused_topk_moe_mode == TOPK_MOE_EARLY_SOFTMAX_NORM &&
        qwen_app::routing_policy(qwen_app_route_mode()).cache_rank)
    {
        ggml_tensor * prob_node = cgraph->nodes[node_idx];
        ggml_tensor * clamp = cgraph->nodes[node_idx + 7];
        auto * owner = qwen_app::scheduler_slot_map_owner;
        if (prob_node && clamp && clamp->op == GGML_OP_CLAMP && owner && owner->backend() &&
            ctx == static_cast<ggml_backend_vk_context *>(owner->backend()->context) &&
            std::strncmp(prob_node->name, "ffn_moe_probs-", 14) == 0)
        {
            const float clamp_max = ggml_get_op_params_f32(clamp, 1);
            const char * p = prob_node->name + 14;
            unsigned il = 0;
            bool ok_il = (*p >= '0' && *p <= '9');
            while (ok_il && *p >= '0' && *p <= '9') {
                il = il * 10u + unsigned(*p - '0');
                ++p;
                if (il >= 64u) ok_il = false;
            }
            if (ok_il && *p == '\0' && std::isfinite(clamp_max) &&
                il < owner->layer_count() && owner->has_source(il)) {
                const ggml_tensor * slot_map = owner->device_map_tensor(il);
                ggml_tensor * logits = prob_node->src[0];
                ggml_tensor * weights = cgraph->nodes[node_idx + ctx->num_additional_fused_ops];
                ggml_tensor * ids = cgraph->nodes[node_idx + 3];
                if (slot_map && slot_map->buffer && logits && weights && ids &&
                    logits->type == GGML_TYPE_F32 &&
                    weights->type == GGML_TYPE_F32 &&
                    ids->type == GGML_TYPE_I32 &&
                    logits->ne[0] == static_cast<int64_t>(owner->expert_count()) &&
                    logits->ne[1] >= 1 && logits->ne[1] <= 4 &&
                    weights->ne[1] <= logits->ne[0])
                {
                    if (qwen_shadow_register_layer_router && il < 40u &&
                        logits->op == GGML_OP_MUL_MAT && logits->src[0] && logits->src[1] &&
                        logits->src[0]->type == GGML_TYPE_F32 && logits->src[1]->type == GGML_TYPE_F32 &&
                        logits->src[0]->ne[0] == 2048 && logits->src[0]->ne[1] == 256 &&
                        logits->src[1]->ne[0] == 2048) {
                        const vk_subbuffer w_sb   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, logits->src[0], true);
                        const vk_subbuffer cur_sb = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, logits->src[1], true);
                        const size_t w_off   = w_sb.offset   + get_misalign_bytes(ctx, logits->src[0]);
                        const size_t cur_off = cur_sb.offset + get_misalign_bytes(ctx, logits->src[1]);
                        if (w_sb.buffer && w_sb.buffer->ptr &&
                            w_off + 256u * 2048u * sizeof(float) <= w_sb.buffer->size &&
                            cur_sb.buffer && cur_sb.buffer->ptr &&
                            cur_off + 2048u * sizeof(float) <= cur_sb.buffer->size) {
                            const unsigned n_cur_rows =
                                (logits->src[1]->nb[1] == 2048u * sizeof(float) &&
                                 cur_off + static_cast<size_t>(logits->ne[1]) * 2048u * sizeof(float) <= cur_sb.buffer->size)
                                    ? static_cast<unsigned>(logits->ne[1])
                                    : 1u;
                            qwen_shadow_register_layer_router(
                                il,
                                reinterpret_cast<const float *>(static_cast<const uint8_t *>(w_sb.buffer->ptr) + w_off),
                                reinterpret_cast<const float *>(static_cast<const uint8_t *>(cur_sb.buffer->ptr) + cur_off),
                                n_cur_rows);
                        }
                    }
                    const uint32_t idx = static_cast<uint32_t>(std::ceil(std::log2(float(prob_node->ne[0]))));
                    if (idx < num_topk_moe_pipelines) {
                        const bool use_push = prob_node->ne[0] != (1u << idx);
                        vk_pipeline & pipeline = ctx->device->pipeline_topk_moe[idx][use_push];
                        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
                            ctx, pipeline, 1);

                        const vk_subbuffer logits_buf  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, logits, false);
                        const vk_subbuffer slot_buf    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, slot_map, true);
                        const vk_subbuffer weights_buf = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, weights, false);
                        const vk_subbuffer ids_buf     = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, ids, false);
                        const uint32_t slot_off = static_cast<uint32_t>(get_misalign_bytes(ctx, slot_map) / sizeof(int32_t));

                        vk_op_topk_moe_push_constants pc{};
                        pc.n_rows         = static_cast<uint32_t>(logits->ne[1]);
                        pc.n_experts_push = static_cast<uint32_t>(logits->ne[0]);
                        pc.n_expert_used  = static_cast<uint32_t>(weights->ne[1]);
                        pc.clamp_min      = ggml_get_op_params_f32(clamp, 0);
                        pc.clamp_max      = clamp_max;
                        pc.gating_func    = 0u;
                        pc.has_bias       = 2u | (slot_off << 2);
                        pc.with_norm      = 1u;
                        if (ctx->fused_topk_moe_scale) {
                            pc.output_scale = ggml_get_op_params_f32(weights, 0);
                            pc.output_bias  = ggml_get_op_params_f32(weights, 1);
                        } else {
                            pc.output_scale = 1.0f;
                            pc.output_bias  = 0.0f;
                        }

                        ggml_vk_dispatch_pipeline(
                            ctx, subctx, pipeline,
                            { logits_buf, slot_buf, weights_buf, ids_buf },
                            pc,
                            { (pc.n_rows + 3u) / 4u, 1u, 1u });
                        qwen_record_topk_sel_trace(ctx, subctx, cgraph, node_idx, prob_node, ids_buf, ids, il);
                        g_qwen_gpu_cache_rank_dispatches.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
    }
    __real__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi(
        ctx, subctx, cgraph, node_idx);
    if (g_qwen_spec_sel_trace_active && ctx && cgraph && node_idx >= 0 && node_idx + 3 < cgraph->n_nodes &&
        ctx->fused_topk_moe_mode == TOPK_MOE_EARLY_SOFTMAX_NORM) {
        ggml_tensor * prob_node = cgraph->nodes[node_idx];
        ggml_tensor * ids = cgraph->nodes[node_idx + 3];
        if (prob_node && ids && ids->type == GGML_TYPE_I32 &&
            std::strncmp(prob_node->name, "ffn_moe_probs-", 14) == 0) {
            const char * p = prob_node->name + 14;
            unsigned il = 0;
            bool ok_il = (*p >= '0' && *p <= '9');
            while (ok_il && *p >= '0' && *p <= '9') {
                il = il * 10u + unsigned(*p - '0');
                ++p;
                if (il >= kQwenSpecSelMaxLayers) ok_il = false;
            }
            if (ok_il && *p == '\0') {
                const vk_subbuffer ids_buf =
                    _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, ids, false);
                qwen_record_topk_sel_trace(ctx, subctx, cgraph, node_idx, prob_node, ids_buf, ids, il);
            }
        }
    }
}

// === Route ②: All-Hit Layer Continuous GPU Multi-Split Execution + Route ① Fast GPU Recurrent Snapshot ===
extern "C" __attribute__((weak)) bool qwen_completed_routes_is_active() noexcept;
extern "C" __attribute__((weak)) int32_t qwen_app_moe_slot_map_layer(const ggml_tensor * src) noexcept;
extern "C" __attribute__((weak)) bool qwen_app_moe_check_all_hit_readonly(
    int32_t il, const int32_t * ids_ptr, size_t n_ids) noexcept;
extern "C" __attribute__((weak)) bool qwen_app_moe_commit_all_hit_layer(
    ggml_backend_t backend, int32_t il, const ggml_tensor * src, ggml_tensor * dst,
    const int32_t * ids_ptr, size_t n_ids) noexcept;
extern "C" __attribute__((weak)) bool qwen_app_moe_refill_and_publish_layer(
    ggml_backend_t backend, int32_t il, const ggml_tensor * src, ggml_tensor * dst,
    const int32_t * ids_ptr, size_t n_ids) noexcept;
extern "C" __attribute__((weak)) uint64_t qwen_app_moe_total_misses() noexcept;

namespace {

struct QwenSchedSplitCompat {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor ** inputs;
    int n_inputs;
    int inputs_capacity;
    struct ggml_cgraph graph;
};

struct QwenSchedCompat {
    bool is_reset;
    bool is_alloc;
    int n_backends;
    ggml_backend_t backends[16];
    ggml_backend_buffer_type_t bufts[16];
    ggml_gallocr_t galloc;
    struct ggml_hash_set hash_set;
    int * hv_tensor_backend_ids;
    struct ggml_tensor ** hv_tensor_copies;
    int * node_backend_ids;
    int * leaf_backend_ids;
    int * prev_node_backend_ids;
    int * prev_leaf_backend_ids;
    struct ggml_cgraph graph;
    struct QwenSchedSplitCompat * splits;
    int n_splits;
    int splits_capacity;
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[16][4];
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;
    struct ggml_context * ctx;
    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;
    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;
    ggml_backend_sched_realloc_callback callback_realloc;
    void * callback_realloc_user_data;
    char * context_buffer;
    size_t context_buffer_size;
    bool op_offload;
    int debug;
    int graph_size;
    int prev_graph_size;
    int debug_realloc;
};

static_assert(offsetof(QwenSchedCompat, n_splits) == 0x1c0, "ggml_backend_sched n_splits offset mismatch");
static_assert(offsetof(QwenSchedCompat, callback_eval) == 0x3f0, "ggml_backend_sched callback_eval offset mismatch");
static_assert(offsetof(QwenSchedCompat, callback_copy) == 0x400, "ggml_backend_sched callback_copy offset mismatch");

static std::atomic<uint64_t> g_qwen_cont_windows_all_hit{0};
static std::atomic<uint64_t> g_qwen_cont_elided_syncs{0};
static std::atomic<uint64_t> g_qwen_cont_window_replays{0};
static std::atomic<uint64_t> g_qwen_cont_zero_replay_rescues{0};
static std::atomic<uint64_t> g_qwen_cont_ext_ckpt_reuses{0};
static std::atomic<uint64_t> g_qwen_cont_single_splits{0};
static std::atomic<uint32_t> g_qwen_cont_window_width{1};
static std::atomic<uint32_t> g_qwen_cont_clean_pass_streak{0};
static std::atomic<uint64_t> g_qwen_mtp_gpu_snapshots{0};
static std::atomic<uint64_t> g_qwen_mtp_gpu_restores{0};

static std::vector<QwenCkptSpan> g_qwen_mtp_saved_spans;

static inline const ggml_tensor * qwen_unwrap_view_root(const ggml_tensor * t) noexcept {
    while (t && t->view_src) t = t->view_src;
    return t;
}

static inline bool qwen_is_view_like_op(enum ggml_op op) noexcept {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static void qwen_record_ckpt_copies(
    ggml_backend_vk_context * vk_ctx,
    const std::vector<QwenCkptSpan> & spans,
    bool to_checkpoint)
{
    if (spans.empty() || !vk_ctx || !g_qwen_spec_ckpt_buf) return;
    bool has_work = false;
    for (const auto & sp : spans) {
        if (!sp.buf || sp.size == 0u) continue;
        if (to_checkpoint && sp.ckpt_buf) continue;
        has_work = true;
        break;
    }
    if (!has_work) return;

    vk_context subctx = ggml_vk_get_compute_ctx(vk_ctx);
    vk::CommandBuffer & cmd = subctx->s->buffer->buf;

    vk::MemoryBarrier mb_pre(
        vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eHostWrite,
        vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite);
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eHost,
        vk::PipelineStageFlagBits::eTransfer,
        {},
        { mb_pre },
        {},
        {});

    for (const auto & sp : spans) {
        if (!sp.buf || sp.size == 0u) continue;
        if (to_checkpoint) {
            if (sp.ckpt_buf) continue; // Externally snapshotted in mem_storage[0]; zero duplicate save!
            vk::BufferCopy bc(sp.src_off, sp.ckpt_off, sp.size);
            cmd.copyBuffer(sp.buf->buffer, g_qwen_spec_ckpt_buf->buffer, { bc });
        } else {
            vk::Buffer src_vk = sp.ckpt_buf ? sp.ckpt_buf->buffer : g_qwen_spec_ckpt_buf->buffer;
            vk::BufferCopy bc(sp.ckpt_off, sp.src_off, sp.size);
            cmd.copyBuffer(src_vk, sp.buf->buffer, { bc });
        }
    }

    vk::MemoryBarrier mb_post(
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
        vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite);
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eTransfer,
        vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
        {},
        { mb_post },
        {},
        {});
}

struct QwenRawBufRange {
    vk_buffer_struct * raw_ptr;
    vk_buffer buf;
    size_t off;
    size_t end;
    int16_t state_split = -1;
    int32_t max_reader_node = -1;
};

static bool qwen_build_merged_ckpt_spans(
    std::vector<QwenRawBufRange> & raw_ranges,
    size_t ckpt_base_offset,
    size_t ckpt_capacity,
    std::vector<QwenCkptSpan> & out_spans,
    size_t * out_bytes_used = nullptr)
{
    out_spans.clear();
    if (out_bytes_used) *out_bytes_used = 0u;
    if (raw_ranges.empty()) return true;
    std::sort(raw_ranges.begin(), raw_ranges.end(), [](const QwenRawBufRange & a, const QwenRawBufRange & b) {
        if (a.state_split != b.state_split) return a.state_split < b.state_split;
        if (a.raw_ptr != b.raw_ptr) return a.raw_ptr < b.raw_ptr;
        if (a.off != b.off) return a.off < b.off;
        return a.end < b.end;
    });
    size_t cursor = 0u;
    QwenRawBufRange cur = raw_ranges[0];
    auto flush_cur = [&]() -> bool {
        const size_t sz = cur.end - cur.off;
        const size_t aligned_cursor = (cursor + 15u) & ~size_t(15u);
        if (aligned_cursor > ckpt_capacity || sz > ckpt_capacity - aligned_cursor) {
            return false;
        }
        out_spans.push_back({ cur.buf, nullptr, cur.off, ckpt_base_offset + aligned_cursor, sz, cur.state_split, cur.max_reader_node });
        cursor = aligned_cursor + sz;
        return true;
    };
    for (size_t i = 1; i < raw_ranges.size(); ++i) {
        const auto & nxt = raw_ranges[i];
        // Never merge across distinct state_split tags; for pre-window galloc_buf tensors (state_split < 0),
        // merge only genuinely overlapping views (nxt.off < cur.end) so distinct adjacent root tensors keep exact liveness.
        const bool can_merge =
            (nxt.state_split == cur.state_split) &&
            (nxt.raw_ptr == cur.raw_ptr) &&
            ((cur.state_split >= 0) ? (nxt.off <= cur.end) : (nxt.off < cur.end));
        if (can_merge) {
            if (nxt.end > cur.end) cur.end = nxt.end;
            if (nxt.max_reader_node > cur.max_reader_node) cur.max_reader_node = nxt.max_reader_node;
        } else {
            if (!flush_cur()) return false;
            cur = nxt;
        }
    }
    if (!flush_cur()) return false;
    if (out_bytes_used) *out_bytes_used = (cursor + 15u) & ~size_t(15u);
    return true;
}

struct QwenSpecTraceScope {
    bool prev_;
    explicit QwenSpecTraceScope(bool en) noexcept : prev_(g_qwen_spec_sel_trace_active) {
        g_qwen_spec_sel_trace_active = en;
        if (en) {
            qwen_clear_traced_layers();
            qwen_clear_bndry_captures();
        }
    }
    ~QwenSpecTraceScope() {
        qwen_clear_bndry_captures();
        g_qwen_spec_sel_trace_active = prev_;
    }
};

struct QwenSchedSplitsRestoreGuard {
    QwenSchedCompat * sc_;
    QwenSchedSplitCompat * orig_splits_;
    int orig_n_splits_;
    explicit QwenSchedSplitsRestoreGuard(QwenSchedCompat * sc) noexcept
        : sc_(sc), orig_splits_(sc->splits), orig_n_splits_(sc->n_splits) {}
    ~QwenSchedSplitsRestoreGuard() {
        sc_->splits = orig_splits_;
        sc_->n_splits = orig_n_splits_;
    }
};

} // namespace

extern "C" __attribute__((visibility("default"))) void qwen_vk_init_continuous_decode_buffers(bool enable_mtp_slice) noexcept {
    auto * owner = qwen_app::scheduler_slot_map_owner;
    if (!owner || !owner->backend()) return;
    auto * vk_ctx = static_cast<ggml_backend_vk_context *>(owner->backend()->context);
    if (!vk_ctx || !vk_ctx->device) return;
    std::lock_guard<std::mutex> lk(g_qwen_spec_buf_mtx);
    try {
        ggml_backend_synchronize(owner->backend());
        if (vk_ctx->prealloc_size_add_rms_partials < 16384u) {
            vk_ctx->prealloc_size_add_rms_partials = 16384u;
        }
        if (!g_qwen_spec_sel_buf || g_qwen_spec_sel_buf->size < kQwenSpecSelTotalBufBytes) {
            if (g_qwen_spec_sel_buf) {
                ggml_vk_destroy_buffer(g_qwen_spec_sel_buf);
            }
            g_qwen_spec_sel_buf = ggml_vk_create_buffer_check(
                vk_ctx->device,
                kQwenSpecSelTotalBufBytes,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
            if (g_qwen_spec_sel_buf && g_qwen_spec_sel_buf->ptr) {
                std::memset(g_qwen_spec_sel_buf->ptr, 0xff, kQwenSpecSelBufBytes);
                std::memset(
                    static_cast<uint8_t *>(g_qwen_spec_sel_buf->ptr) + kQwenMtpVocabIdsOffset,
                    0,
                    kQwenSpecSelTotalBufBytes - kQwenSpecSelBufBytes);
            }
            g_qwen_mtp_base_vocab_count.store(0u, std::memory_order_release);
            g_qwen_mtp_active_vocab_count.store(0u, std::memory_order_release);
        }
        const size_t want_ckpt = kQwenSpecWindowCkptBytes + (enable_mtp_slice ? kQwenMtpRecrCkptBytes : 0u);
        if (!g_qwen_spec_ckpt_buf || g_qwen_spec_ckpt_buf->size < want_ckpt) {
            if (g_qwen_spec_ckpt_buf) {
                ggml_vk_destroy_buffer(g_qwen_spec_ckpt_buf);
            }
            g_qwen_spec_ckpt_buf = ggml_vk_create_buffer_device(vk_ctx->device, want_ckpt);
        }
    } catch (...) {
        // Non-fatal: falls back to single-split execution if Direct-RAM cannot admit checkpoint buffer.
    }
}

extern "C" __attribute__((visibility("default"))) void qwen_vk_continuous_decode_stats(uint64_t * out5) noexcept {
    if (!out5) return;
    out5[0] = g_qwen_cont_windows_all_hit.load(std::memory_order_relaxed);
    out5[1] = g_qwen_cont_elided_syncs.load(std::memory_order_relaxed);
    out5[2] = g_qwen_cont_window_replays.load(std::memory_order_relaxed);
    out5[3] = g_qwen_cont_single_splits.load(std::memory_order_relaxed);
    out5[4] = g_qwen_cont_window_width.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_vk_continuous_window_width() noexcept {
    return g_qwen_cont_window_width.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_vk_continuous_zero_replay_count() noexcept {
    return g_qwen_cont_zero_replay_rescues.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_vk_continuous_ext_ckpt_reuse_count() noexcept {
    return g_qwen_cont_ext_ckpt_reuses.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) void qwen_vk_set_ext_recurrent_ckpt_active(bool active) noexcept {
    g_qwen_ext_recr_active.store(active, std::memory_order_release);
}

extern "C" __attribute__((visibility("default"))) void qwen_vk_publish_ext_recurrent_ckpt(
    ggml_tensor * const * org, ggml_tensor * const * cpy, size_t count) noexcept
{
    try {
        auto * owner = qwen_app::scheduler_slot_map_owner;
        if (!owner || !owner->backend() || !org || !cpy || count == 0u) return;
        ggml_backend_t vk_backend = owner->backend();
        auto * vk_ctx = static_cast<ggml_backend_vk_context *>(vk_backend->context);
        if (!vk_ctx) return;
        ggml_backend_buffer_type_t vk_buft = ggml_backend_get_default_buffer_type(vk_backend);

        std::vector<QwenExtRecrEntry> fresh;
        fresh.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const ggml_tensor * to = org[i];
            const ggml_tensor * tc = cpy[i];
            if (!to || !tc || !ggml_is_contiguous(to) || !ggml_is_contiguous(tc)) continue;
            const ggml_tensor * ro = qwen_unwrap_view_root(to);
            const ggml_tensor * rc = qwen_unwrap_view_root(tc);
            if (!ro || !rc || !ro->buffer || !rc->buffer ||
                ggml_backend_buffer_get_type(ro->buffer) != vk_buft ||
                ggml_backend_buffer_get_type(rc->buffer) != vk_buft) {
                continue;
            }
            const size_t nb = ggml_nbytes(to);
            if (nb == 0u || ggml_nbytes(tc) != nb) continue;
            const vk_subbuffer sbo =
                _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, to, true);
            const vk_subbuffer sbc =
                _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, tc, true);
            const size_t off_o = sbo.offset + get_misalign_bytes(vk_ctx, to);
            const size_t off_c = sbc.offset + get_misalign_bytes(vk_ctx, tc);
            if (!sbo.buffer || !sbc.buffer || off_o + nb > sbo.buffer->size || off_c + nb > sbc.buffer->size) {
                continue;
            }
            fresh.push_back({ sbo.buffer.get(), sbc.buffer, off_o, off_c, nb });
        }
        std::lock_guard<std::mutex> lk(g_qwen_ext_recr_mtx);
        g_qwen_ext_recr_entries = std::move(fresh);
    } catch (...) {
        std::lock_guard<std::mutex> lk(g_qwen_ext_recr_mtx);
        g_qwen_ext_recr_entries.clear();
    }
}

extern "C" __attribute__((visibility("default"))) bool qwen_vk_mtp_snapshot_tensors(
    const ggml_tensor * const * tensors, size_t n_tensors) noexcept
{
    try {
        auto * owner = qwen_app::scheduler_slot_map_owner;
        if (!owner || !owner->backend() || !tensors || n_tensors == 0u || !g_qwen_spec_ckpt_buf) return false;
        if (g_qwen_spec_ckpt_buf->size < kQwenMtpRecrCkptOffset + kQwenMtpRecrCkptBytes) return false;
        ggml_backend_t vk_backend = owner->backend();
        auto * vk_ctx = static_cast<ggml_backend_vk_context *>(vk_backend->context);
        if (!vk_ctx) return false;
        ggml_backend_buffer_type_t vk_buft = ggml_backend_get_default_buffer_type(vk_backend);

        std::vector<QwenRawBufRange> ranges;
        ranges.reserve(n_tensors);
        for (size_t i = 0; i < n_tensors; ++i) {
            const ggml_tensor * t = tensors[i];
            const ggml_tensor * r = qwen_unwrap_view_root(t);
            if (!t || !r || !r->buffer || ggml_backend_buffer_get_type(r->buffer) != vk_buft) return false;
            const size_t nb = ggml_nbytes(t);
            if (nb == 0u) continue;
            const vk_subbuffer sb =
                _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, t, true);
            if (!sb.buffer || sb.offset + nb > sb.buffer->size) return false;
            ranges.push_back({ sb.buffer.get(), sb.buffer, sb.offset, sb.offset + nb });
        }
        if (!qwen_build_merged_ckpt_spans(ranges, kQwenMtpRecrCkptOffset, kQwenMtpRecrCkptBytes, g_qwen_mtp_saved_spans)) {
            g_qwen_mtp_saved_spans.clear();
            return false;
        }
        qwen_record_ckpt_copies(vk_ctx, g_qwen_mtp_saved_spans, /*to_checkpoint=*/true);
        ggml_backend_synchronize(vk_backend);
        g_qwen_mtp_gpu_snapshots.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (...) {
        g_qwen_mtp_saved_spans.clear();
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) bool qwen_vk_mtp_restore_tensors() noexcept {
    try {
        auto * owner = qwen_app::scheduler_slot_map_owner;
        if (!owner || !owner->backend() || g_qwen_mtp_saved_spans.empty() || !g_qwen_spec_ckpt_buf) return false;
        ggml_backend_t vk_backend = owner->backend();
        auto * vk_ctx = static_cast<ggml_backend_vk_context *>(vk_backend->context);
        if (!vk_ctx) return false;
        qwen_record_ckpt_copies(vk_ctx, g_qwen_mtp_saved_spans, /*to_checkpoint=*/false);
        ggml_backend_synchronize(vk_backend);
        g_qwen_mtp_gpu_restores.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (...) {
        return false;
    }
}

static ggml_backend_vk_context * qwen_sched_find_vk_ctx(
    ggml_backend_sched_t sched, ggml_backend_t * out_backend) noexcept
{
    if (out_backend) *out_backend = nullptr;
    if (!sched) return nullptr;
    const auto * sc = reinterpret_cast<const QwenSchedCompat *>(sched);
    for (int b = 0; b < sc->n_backends; ++b) {
        ggml_backend_t be = sc->backends[b];
        if (!be) continue;
        const char * nm = ggml_backend_name(be);
        if (nm && std::strncmp(nm, "Vulkan", 6) == 0 && be->context) {
            if (out_backend) *out_backend = be;
            return static_cast<ggml_backend_vk_context *>(be->context);
        }
    }
    return nullptr;
}

static bool qwen_sched_uses_backend(ggml_backend_sched_t sched, ggml_backend_t target) noexcept {
    if (!sched || !target) return false;
    const auto * sc = reinterpret_cast<const QwenSchedCompat *>(sched);
    for (int b = 0; b < sc->n_backends; ++b) {
        if (sc->backends[b] == target) return true;
    }
    return false;
}

static bool qwen_try_run_continuous_decode_sched(
    ggml_backend_sched_t sched,
    struct ggml_cgraph * graph,
    ggml_backend_t vk_backend,
    ggml_backend_vk_context * vk_ctx,
    enum ggml_status * out_status);

static std::array<std::atomic<uint8_t>, kQwenSpecSelMaxLayers> g_qwen_layer_miss_cooldown{};

extern "C" __attribute__((visibility("default"))) void qwen_vk_note_decode_layer_miss(
    unsigned il, unsigned n_misses) noexcept
{
    if (il >= kQwenSpecSelMaxLayers) return;
    auto & slot = g_qwen_layer_miss_cooldown[il];
    if (n_misses > 0u) {
        const uint8_t cd = (n_misses >= 2u) ? 5u : 3u;
        slot.store(cd, std::memory_order_relaxed);
    } else {
        uint8_t cur = slot.load(std::memory_order_relaxed);
        if (cur > 0u) {
            slot.store(static_cast<uint8_t>(cur - 1u), std::memory_order_relaxed);
        }
    }
}

static inline void qwen_count_clean_decode_layers(
    uint32_t * out_clean_layers, uint32_t * out_clean_pairs) noexcept
{
    uint32_t clean = 0u;
    uint32_t pairs = 0u;
    bool prev_clean = false;
    for (unsigned il = 0u; il < 40u; ++il) {
        const bool is_c = (g_qwen_layer_miss_cooldown[il].load(std::memory_order_relaxed) == 0u);
        if (is_c) {
            ++clean;
            if (prev_clean) ++pairs;
        }
        prev_clean = is_c;
    }
    if (out_clean_layers) *out_clean_layers = clean;
    if (out_clean_pairs) *out_clean_pairs = pairs;
}

static bool qwen_try_run_continuous_decode_sched(
    ggml_backend_sched_t sched,
    struct ggml_cgraph * graph,
    ggml_backend_t vk_backend,
    ggml_backend_vk_context * vk_ctx,
    enum ggml_status * out_status)
{
    if (!sched || !graph || !vk_backend || !vk_ctx || !out_status) return false;
    if (!g_qwen_spec_sel_buf || !g_qwen_spec_sel_buf->ptr || !g_qwen_spec_ckpt_buf) return false;
    if (!qwen_app_moe_slot_map_layer || !qwen_app_moe_check_all_hit_readonly ||
        !qwen_app_moe_commit_all_hit_layer || !qwen_app_moe_refill_and_publish_layer) {
        return false;
    }
    if (qwen_completed_routes_is_active && qwen_completed_routes_is_active()) return false;

    uint32_t win_w = g_qwen_cont_window_width.load(std::memory_order_relaxed);
    if (win_w < 1u) win_w = 1u;
    if (win_w > 40u) win_w = 40u;

    // Fast zero-overhead hysteresis during cold / cache-warming passes:
    // step straight to 16 on a 0-miss pass, 8 on 1..2 misses, or engage 6-layer per-layer-cooldown
    // adaptive sub-windows whenever >= 14 layers and >= 4 adjacent layer pairs have 0 miss cooldown!
    if (win_w <= 1u && qwen_app_moe_total_misses) {
        const uint64_t misses_before = qwen_app_moe_total_misses();
        const enum ggml_status st = __real_ggml_backend_sched_graph_compute_async(sched, graph);
        if (st == GGML_STATUS_SUCCESS) {
            const uint64_t misses_after = qwen_app_moe_total_misses();
            const uint64_t pass_misses = (misses_after >= misses_before) ? (misses_after - misses_before) : 0u;
            uint32_t clean_layers = 0u, clean_pairs = 0u;
            qwen_count_clean_decode_layers(&clean_layers, &clean_pairs);
            if (pass_misses == 0u) {
                g_qwen_cont_clean_pass_streak.fetch_add(1u, std::memory_order_relaxed);
                g_qwen_cont_window_width.store(16u, std::memory_order_relaxed);
            } else if (pass_misses <= 2u) {
                g_qwen_cont_clean_pass_streak.store(0u, std::memory_order_relaxed);
                g_qwen_cont_window_width.store(8u, std::memory_order_relaxed);
            } else if (pass_misses <= 28u && clean_layers >= 18u && clean_pairs >= 6u) {
                g_qwen_cont_clean_pass_streak.store(0u, std::memory_order_relaxed);
                g_qwen_cont_window_width.store(5u, std::memory_order_relaxed);
            } else {
                g_qwen_cont_clean_pass_streak.store(0u, std::memory_order_relaxed);
            }
        }
        *out_status = st;
        return true;
    }

    const uint64_t total_misses_before = qwen_app_moe_total_misses ? qwen_app_moe_total_misses() : 0ull;

    auto * sc = reinterpret_cast<QwenSchedCompat *>(sched);
    if (sc->callback_eval != nullptr || sc->n_copies != 1) return false;

    if (!sc->is_reset && !sc->is_alloc) {
        ggml_backend_sched_reset(sched);
    }
    if (!sc->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            *out_status = GGML_STATUS_ALLOC_FAILED;
            return true;
        }
    }

    const int n_splits = sc->n_splits;
    if (n_splits < 4 || n_splits > 64) return false;

    int vk_backend_id = -1;
    for (int b = 0; b < sc->n_backends; ++b) {
        if (sc->backends[b] == vk_backend) {
            vk_backend_id = b;
            break;
        }
    }
    if (vk_backend_id < 0) return false;

    auto * owner = qwen_app::scheduler_slot_map_owner;
    if (!owner) return false;

    struct SplitMeta {
        bool eligible = false;
        int32_t il = -1;
        const ggml_tensor * slot_src = nullptr;
        ggml_tensor * slot_dst = nullptr;
        size_t n_ids = 0;
    };
    std::array<SplitMeta, 64> meta{};
    int eligible_count = 0;

    for (int s = 1; s < n_splits; ++s) {
        QwenSchedSplitCompat & sp = sc->splits[s];
        if (sp.backend_id != vk_backend_id || sp.n_inputs != 1 || sp.i_start != sc->splits[s - 1].i_end) {
            continue;
        }
        const ggml_tensor * slot_src = sp.inputs[0];
        const int32_t il = qwen_app_moe_slot_map_layer(slot_src);
        if (il < 0 || il >= int32_t(kQwenSpecSelMaxLayers) || !owner->is_layer_valid(static_cast<size_t>(il))) {
            continue;
        }
        const ggml_tensor * dev_map = owner->device_map_tensor(static_cast<size_t>(il));
        if (!dev_map || !dev_map->data) continue;

        ggml_tensor * slot_dst = nullptr;
        size_t n_ids = 0;
        for (int j = 0; j < sp.graph.n_nodes; ++j) {
            ggml_tensor * node = sp.graph.nodes[j];
            if (node && node->op == GGML_OP_GET_ROWS && node->src[0] && node->src[0]->data == dev_map->data &&
                node->src[1] && ggml_is_contiguous(node->src[1])) {
                slot_dst = node->src[0];
                n_ids = static_cast<size_t>(ggml_nelements(node->src[1]));
                break;
            }
        }
        if (!slot_dst || n_ids == 0u || n_ids * sizeof(int32_t) > kQwenSpecSelStrideBytes) {
            continue;
        }
        meta[static_cast<size_t>(s)] = { true, il, slot_src, slot_dst, n_ids };
        ++eligible_count;
    }
    if (eligible_count < 2) return false;

    size_t max_n_ids = 0u;
    for (int s_i = 1; s_i < n_splits; ++s_i) {
        if (meta[static_cast<size_t>(s_i)].eligible && meta[static_cast<size_t>(s_i)].n_ids > max_n_ids) {
            max_n_ids = meta[static_cast<size_t>(s_i)].n_ids;
        }
    }
    // Width-3 / Width-4 (24..32 routed expert lookups/layer) already amortizes 3..4 tokens per Trunk pass:
    // require genuinely high layer stability (>= 28 clean layers, >= 10 clean pairs) and cap sub-windows to 4
    // so speculative window rollbacks never erode MTP2/MTP3 Width-4 gains!
    if (max_n_ids >= 24u && win_w < 10u) {
        uint32_t cl_w = 0u, cp_w = 0u;
        qwen_count_clean_decode_layers(&cl_w, &cp_w);
        if (cl_w < 34u || cp_w < 14u) {
            *out_status = __real_ggml_backend_sched_graph_compute_async(sched, graph);
            return true;
        }
        if (win_w > 4u) win_w = 4u;
    }

    ggml_backend_buffer_type_t vk_buft = ggml_backend_get_default_buffer_type(vk_backend);
    ggml_backend_buffer_t galloc_buf = nullptr;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * n = graph->nodes[i];
        if (n && !n->view_src && n->buffer && !qwen_is_view_like_op(n->op) && n->op != GGML_OP_NONE &&
            (n->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            ggml_backend_buffer_get_type(n->buffer) == vk_buft &&
            ggml_backend_buffer_get_usage(n->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            galloc_buf = n->buffer;
            break;
        }
    }
    if (!galloc_buf) return false;

    // Precompute galloc_buf write/read liveness intervals in O(N) for sub-50us pre-window + boundary span collection.
    struct GallocRootLiveness {
        int first_write = -1;
        int max_reader  = -1;
        std::vector<int> write_nodes;
    };
    std::unordered_map<const ggml_tensor *, GallocRootLiveness> galloc_live;
    galloc_live.reserve(static_cast<size_t>(graph->n_nodes) * 2u);
    auto note_galloc_write = [&](const ggml_tensor * t, int idx) {
        const ggml_tensor * r = qwen_unwrap_view_root(t);
        if (!r || r->buffer != galloc_buf) return;
        auto & lv = galloc_live[r];
        if (lv.first_write < 0) lv.first_write = idx;
        if (lv.write_nodes.empty() || lv.write_nodes.back() != idx) {
            lv.write_nodes.push_back(idx);
        }
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * n = graph->nodes[i];
        if (!n) continue;
        if (!qwen_is_view_like_op(n->op) && n->op != GGML_OP_NONE) {
            note_galloc_write(n, i);
            if (n->op == GGML_OP_CPY && n->src[1]) {
                note_galloc_write(n->src[1], i);
            }
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * src = n->src[k];
            if (!src) continue;
            const ggml_tensor * r = qwen_unwrap_view_root(src);
            if (!r || r->buffer != galloc_buf) continue;
            auto & lv = galloc_live[r];
            if (i > lv.max_reader) lv.max_reader = i;
        }
    }

    QwenSpecTraceScope trace_scope(true);
    QwenSchedSplitsRestoreGuard splits_guard(sc);
    QwenSchedSplitCompat * const orig_splits = splits_guard.orig_splits_;

    auto run_single_split_slice = [&](int start_s, int count_s) -> enum ggml_status {
        if (start_s > 0) {
            ggml_backend_synchronize(vk_backend);
        }
        sc->splits = orig_splits + start_s;
        sc->n_splits = count_s;
        vk_ctx->last_total_flops = 0;
        return __real_ggml_backend_sched_graph_compute_async(sched, graph);
    };

    auto reset_desc_if_high = [&]() noexcept {
        if (vk_ctx->descriptor_set_idx > 2800u && vk_ctx->descriptor_set_idx < kQwenPrefillDescBase) {
            vk_ctx->descriptor_set_idx = 0u;
            vk_ctx->pipeline_descriptor_set_requirements = 0u;
        }
    };

    uint32_t misses_this_pass = 0u;

    std::vector<QwenExtRecrEntry> local_ext_entries;
    if (g_qwen_ext_recr_active.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_qwen_ext_recr_mtx);
        local_ext_entries = g_qwen_ext_recr_entries;
    }

    struct PriorMutatedRange {
        vk_buffer_struct * raw_ptr;
        size_t off;
        size_t end;
    };
    std::vector<PriorMutatedRange> prior_mutated;
    std::vector<QwenCkptSpan> ext_ckpt_spans;
    std::vector<QwenRawBufRange> raw_ranges;
    std::vector<QwenCkptSpan> ckpt_spans;
    prior_mutated.reserve(64);
    ext_ckpt_spans.reserve(64);
    raw_ranges.reserve(96);
    ckpt_spans.reserve(96);

    auto is_split_subwin_clean = [&](int idx) noexcept -> bool {
        if (idx < 0 || idx >= n_splits) return false;
        const auto & m = meta[static_cast<size_t>(idx)];
        if (!m.eligible || m.il < 0 || m.il >= int32_t(kQwenSpecSelMaxLayers)) return false;
        return g_qwen_layer_miss_cooldown[static_cast<size_t>(m.il)].load(std::memory_order_relaxed) == 0u;
    };
    auto has_clean_pair_at = [&](int idx) noexcept -> bool {
        return (idx + 1 < n_splits) && is_split_subwin_clean(idx) && is_split_subwin_clean(idx + 1);
    };

    int s = 0;
    uint32_t cur_win_cap = win_w;
    bool reset_cap_for_s = true;
    while (s < n_splits) {
        if (reset_cap_for_s) {
            cur_win_cap = win_w;
            reset_cap_for_s = false;
        }
        if (!has_clean_pair_at(s) || cur_win_cap <= 1u) {
            int run_end = s;
            if (win_w <= 1u) {
                run_end = n_splits - 1;
            } else if (cur_win_cap <= 1u) {
                run_end = s;
            } else {
                while (run_end + 1 < n_splits && !has_clean_pair_at(run_end + 1)) {
                    ++run_end;
                }
            }
            const int cnt = run_end - s + 1;
            const enum ggml_status st = run_single_split_slice(s, cnt);
            if (st != GGML_STATUS_SUCCESS) {
                *out_status = st;
                return true;
            }
            for (int k = s; k <= run_end; ++k) {
                if (meta[static_cast<size_t>(k)].eligible) {
                    g_qwen_cont_single_splits.fetch_add(1, std::memory_order_relaxed);
                }
            }
            s = run_end + 1;
            reset_cap_for_s = true;
            continue;
        }

        int s_end = s;
        while (s_end + 1 < n_splits &&
               is_split_subwin_clean(s_end + 1) &&
               uint32_t(s_end + 1 - s + 1) <= cur_win_cap) {
            ++s_end;
        }
        if (s_end == s) {
            const enum ggml_status st = run_single_split_slice(s, 1);
            if (st != GGML_STATUS_SUCCESS) {
                *out_status = st;
                return true;
            }
            g_qwen_cont_single_splits.fetch_add(1, std::memory_order_relaxed);
            ++s;
            reset_cap_for_s = true;
            continue;
        }

        // Collect pre-window GPU checkpoint spans into [0 .. kQwenSpecPreWinCkptBytes):
        // 1) All live-in galloc_buf tensors read in [i_win_start .. graph->n_nodes) not freshly produced before first read,
        //    tagged with state_split = -1 and max_reader_node.
        // 2) All recurrent/conv state slices mutated in-place inside [i_win_start .. i_win_end),
        //    tagged with state_split = k (the split index that mutates them).
        const int i_win_start = orig_splits[s].i_start;
        const int i_win_end   = orig_splits[s_end].i_end;
        raw_ranges.clear();
        ext_ckpt_spans.clear();
        prior_mutated.clear();
        bool spans_ok = true;
        std::unordered_map<const ggml_tensor *, int32_t> live_in_max_reader;
        live_in_max_reader.reserve(64u);

        if (!local_ext_entries.empty() && i_win_start > 0) {
            auto note_prior_mut = [&](const ggml_tensor * t) {
                if (!t || !ggml_is_contiguous(t)) return;
                const ggml_tensor * r = qwen_unwrap_view_root(t);
                if (!r || !r->buffer || ggml_backend_buffer_get_type(r->buffer) != vk_buft) return;
                const size_t nb = ggml_nbytes(t);
                if (nb == 0u) return;
                const vk_subbuffer sb =
                    _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, t, true);
                const size_t exact_off = sb.offset + get_misalign_bytes(vk_ctx, t);
                if (sb.buffer && exact_off + nb <= sb.buffer->size) {
                    prior_mutated.push_back({ sb.buffer.get(), exact_off, exact_off + nb });
                }
            };
            for (int idx = 0; idx < i_win_start; ++idx) {
                const ggml_tensor * node = graph->nodes[idx];
                if (!node) continue;
                if (std::strncmp(node->name, "qwen_gdn_cs1_", 13) == 0 && node->src[3]) {
                    note_prior_mut(node->src[3]);
                } else if (std::strncmp(node->name, "qwen_gdn_ip_", 12) == 0 && node->src[6]) {
                    note_prior_mut(node->src[6]);
                } else if (node->op == GGML_OP_CPY && node->src[1]) {
                    const ggml_tensor * dst_r = qwen_unwrap_view_root(node->src[1]);
                    if (dst_r && dst_r->buffer && dst_r->buffer != galloc_buf &&
                        ggml_backend_buffer_get_type(dst_r->buffer) == vk_buft &&
                        ggml_backend_buffer_get_usage(dst_r->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        note_prior_mut(node->src[1]);
                    }
                }
            }
        }

        auto add_tensor_span = [&](const ggml_tensor * t, int16_t state_split_tag, int32_t max_reader_tag) {
            if (!t || !spans_ok) return;
            if (!ggml_is_contiguous(t)) {
                spans_ok = false;
                return;
            }
            const ggml_tensor * r = qwen_unwrap_view_root(t);
            if (!r || !r->buffer || ggml_backend_buffer_get_type(r->buffer) != vk_buft) return;
            const size_t nb = ggml_nbytes(t);
            if (nb == 0u) return;
            const vk_subbuffer sb =
                _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, t, true);
            const size_t exact_off = sb.offset + get_misalign_bytes(vk_ctx, t);
            if (!sb.buffer || exact_off + nb > sb.buffer->size) {
                spans_ok = false;
                return;
            }
            if (state_split_tag >= 0 && !local_ext_entries.empty()) {
                bool mutated_before_win = false;
                for (const auto & pm : prior_mutated) {
                    if (pm.raw_ptr == sb.buffer.get() && exact_off < pm.end && pm.off < exact_off + nb) {
                        mutated_before_win = true;
                        break;
                    }
                }
                if (!mutated_before_win) {
                    for (const auto & ext : local_ext_entries) {
                        if (ext.src_raw == sb.buffer.get() &&
                            exact_off >= ext.src_off &&
                            exact_off + nb <= ext.src_off + ext.size) {
                            ext_ckpt_spans.push_back({
                                sb.buffer,
                                ext.ckpt_buf,
                                exact_off,
                                ext.ckpt_off + (exact_off - ext.src_off),
                                nb,
                                state_split_tag,
                                -1
                            });
                            return;
                        }
                    }
                }
            }
            raw_ranges.push_back({ sb.buffer.get(), sb.buffer, exact_off, exact_off + nb, state_split_tag, max_reader_tag });
        };

        int cur_sp_scan = s;
        for (int idx = i_win_start; idx < graph->n_nodes && spans_ok; ++idx) {
            const ggml_tensor * node = graph->nodes[idx];
            if (!node) continue;
            if (idx < i_win_end) {
                while (cur_sp_scan < s_end && idx >= orig_splits[cur_sp_scan].i_end) {
                    ++cur_sp_scan;
                }
                const int16_t sp_tag = static_cast<int16_t>(cur_sp_scan);
                if (std::strncmp(node->name, "qwen_gdn_cs1_", 13) == 0 && node->src[3]) {
                    add_tensor_span(node->src[3], sp_tag, -1);
                } else if (std::strncmp(node->name, "qwen_gdn_ip_", 12) == 0 && node->src[6]) {
                    add_tensor_span(node->src[6], sp_tag, -1);
                } else if (node->op == GGML_OP_CPY && node->src[1]) {
                    const ggml_tensor * dst_r = qwen_unwrap_view_root(node->src[1]);
                    if (dst_r && dst_r->buffer && dst_r->buffer != galloc_buf &&
                        ggml_backend_buffer_get_type(dst_r->buffer) == vk_buft &&
                        ggml_backend_buffer_get_usage(dst_r->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        add_tensor_span(node->src[1], sp_tag, -1);
                    }
                }
            }
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                const ggml_tensor * src = node->src[k];
                if (!src) continue;
                const ggml_tensor * r = qwen_unwrap_view_root(src);
                if (!r || r->buffer != galloc_buf) continue;
                const auto it_lv = galloc_live.find(r);
                const int fw = (it_lv != galloc_live.end()) ? it_lv->second.first_write : -1;
                const bool produced_in_tail = (fw >= i_win_start && fw < idx);
                if (!produced_in_tail) {
                    auto & mr = live_in_max_reader[r];
                    if (idx > mr) mr = idx;
                }
            }
        }
        for (const auto & kv : live_in_max_reader) {
            add_tensor_span(kv.first, -1, kv.second);
        }

        if (!spans_ok ||
            !qwen_build_merged_ckpt_spans(raw_ranges, 0u, kQwenSpecPreWinCkptBytes, ckpt_spans)) {
            // Shrink only cur_win_cap for this sub-window without polluting the MoE-hit-streak win_w!
            cur_win_cap = (cur_win_cap > 2u) ? (cur_win_cap / 2u) : 1u;
            if (cur_win_cap > 1u) {
                continue;
            }
            const enum ggml_status st = run_single_split_slice(s, n_splits - s);
            if (st != GGML_STATUS_SUCCESS) {
                *out_status = st;
                return true;
            }
            for (int k = s; k < n_splits; ++k) {
                if (meta[static_cast<size_t>(k)].eligible) {
                    g_qwen_cont_single_splits.fetch_add(1, std::memory_order_relaxed);
                }
            }
            s = n_splits;
            reset_cap_for_s = true;
            continue;
        }

        // Plan zero-replay boundary live-across snapshots for splits k in [s + 1 .. s_end] into [52 MiB .. 72 MiB).
        qwen_clear_bndry_captures();
        {
            size_t bndry_cursor = 0u;
            std::vector<QwenRawBufRange> bndry_raw;
            bndry_raw.reserve(16u);
            for (int k = s + 1; k <= s_end; ++k) {
                const int32_t il_k = meta[static_cast<size_t>(k)].il;
                if (il_k < 0 || il_k >= int32_t(kQwenSpecSelMaxLayers)) continue;
                const int b_idx    = orig_splits[k].i_start;
                const int prev_beg = orig_splits[k - 1].i_start;
                char expected_prob_name[32]{};
                std::snprintf(expected_prob_name, sizeof(expected_prob_name), "ffn_moe_probs-%d", int(il_k));
                int prob_idx = -1;
                for (int j = b_idx - 1; j >= prev_beg; --j) {
                    const ggml_tensor * nj = graph->nodes[j];
                    if (nj && std::strcmp(nj->name, expected_prob_name) == 0) {
                        prob_idx = j;
                        break;
                    }
                }
                if (prob_idx < 0 || b_idx <= prob_idx) continue;

                bndry_raw.clear();
                bool b_ok = true;
                for (const auto & kv : galloc_live) {
                    const ggml_tensor * r = kv.first;
                    const auto & lv = kv.second;
                    if (lv.max_reader < b_idx || lv.write_nodes.empty()) continue;
                    // Check if r had any write inside [i_win_start .. b_idx).
                    const auto it_w = std::lower_bound(lv.write_nodes.begin(), lv.write_nodes.end(), i_win_start);
                    if (it_w == lv.write_nodes.end() || *it_w >= b_idx) continue;
                    const size_t nb = ggml_nbytes(r);
                    if (nb == 0u) continue;
                    const vk_subbuffer sb =
                        _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, r, true);
                    const size_t exact_off = sb.offset + get_misalign_bytes(vk_ctx, r);
                    if (!sb.buffer || exact_off + nb > sb.buffer->size) {
                        b_ok = false;
                        break;
                    }
                    bndry_raw.push_back({ sb.buffer.get(), sb.buffer, exact_off, exact_off + nb, -1, lv.max_reader });
                }
                if (!b_ok || bndry_raw.empty()) continue;
                if (bndry_cursor >= kQwenSpecBndryCkptBytes) break;
                size_t used_b = 0u;
                auto & out_b = g_qwen_spec_bndry_spans[static_cast<size_t>(il_k)];
                if (qwen_build_merged_ckpt_spans(
                        bndry_raw,
                        kQwenSpecBndryCkptOffset + bndry_cursor,
                        kQwenSpecBndryCkptBytes - bndry_cursor,
                        out_b,
                        &used_b)) {
                    bndry_cursor += used_b;
                    g_qwen_spec_bndry_prob_node[static_cast<size_t>(il_k)] = graph->nodes[prob_idx];
                    g_qwen_spec_bndry_end_delta[static_cast<size_t>(il_k)] = b_idx - prob_idx;
                } else {
                    out_b.clear();
                }
            }
        }

        qwen_record_ckpt_copies(vk_ctx, ckpt_spans, /*to_checkpoint=*/true);
        if (!ext_ckpt_spans.empty()) {
            ckpt_spans.insert(ckpt_spans.end(), ext_ckpt_spans.begin(), ext_ckpt_spans.end());
            g_qwen_cont_ext_ckpt_reuses.fetch_add(1, std::memory_order_relaxed);
        }
        // Preserve meta[s].il (already traced by split s - 1!), clearing only meta[s + 1 .. s_end].il to verify fresh trace.
        for (int k = s + 1; k <= s_end; ++k) {
            if (meta[static_cast<size_t>(k)].il >= 0) {
                qwen_unmark_layer_traced(static_cast<unsigned>(meta[static_cast<size_t>(k)].il));
            }
        }

        struct ggml_cgraph merged_graph = ggml_graph_view(graph, i_win_start, i_win_end);
        vk_ctx->last_total_flops = 0;
        enum ggml_status ec = ggml_backend_graph_compute_async(vk_backend, &merged_graph);
        if (ec != GGML_STATUS_SUCCESS) {
            *out_status = ec;
            return true;
        }
        ggml_backend_synchronize(vk_backend);
        vk_ctx->last_total_flops = 0;
        reset_desc_if_high();

        const uint8_t * sel_base = static_cast<const uint8_t *>(g_qwen_spec_sel_buf->ptr);
        int s_miss = -1;
        bool trace_valid = true;
        for (int s_chk = s; s_chk <= s_end; ++s_chk) {
            const auto & m = meta[static_cast<size_t>(s_chk)];
            if (!qwen_is_layer_traced(static_cast<unsigned>(m.il))) {
                trace_valid = false;
                s_miss = s_chk;
                break;
            }
            const auto * ids_ptr = reinterpret_cast<const int32_t *>(
                sel_base + static_cast<size_t>(m.il) * kQwenSpecSelStrideBytes);
            if (!qwen_app_moe_check_all_hit_readonly(m.il, ids_ptr, m.n_ids)) {
                s_miss = s_chk;
                break;
            }
        }

        if (s_miss < 0 && trace_valid) {
            // 100% All-Hit window! Commit SLRU metadata on CPU with zero GPU syncs.
            for (int s_chk = s; s_chk <= s_end; ++s_chk) {
                const auto & m = meta[static_cast<size_t>(s_chk)];
                const auto * ids_ptr = reinterpret_cast<const int32_t *>(
                    sel_base + static_cast<size_t>(m.il) * kQwenSpecSelStrideBytes);
                (void)qwen_app_moe_commit_all_hit_layer(
                    vk_backend, m.il, m.slot_src, m.slot_dst, ids_ptr, m.n_ids);
            }
            g_qwen_cont_windows_all_hit.fetch_add(1, std::memory_order_relaxed);
            g_qwen_cont_elided_syncs.fetch_add(static_cast<uint64_t>(s_end - s), std::memory_order_relaxed);
            if (win_w >= 10u) {
                win_w = (win_w < 20u) ? 20u : 40u;
            } else if (max_n_ids <= 16u && win_w < 6u) {
                win_w = 6u;
            }
            s = s_end + 1;
            reset_cap_for_s = true;
            continue;
        }

        // Miss (or untraced fallback) at s_miss: restore pre-window GPU checkpoint cleanly and drop immediately
        // to 1 on >= 2 missed sub-windows so noisy passes never burn extra speculative window replays!
        ++misses_this_pass;
        auto step_down_win_w = [](uint32_t cur_w, uint32_t pass_m, bool traced_ok) noexcept -> uint32_t {
            if (!traced_ok || pass_m >= 2u) return 1u;
            if (cur_w >= 24u) return 10u;
            if (cur_w >= 10u) return 6u;
            return 4u;
        };
        g_qwen_cont_clean_pass_streak.store(0u, std::memory_order_relaxed);
        g_qwen_cont_window_replays.fetch_add(1, std::memory_order_relaxed);

        // Zero-Replay Rescue (Item ②): if s_miss > s and the exact boundary live-across snapshot at
        // orig_splits[s_miss].i_start was captured inside qwen_record_topk_sel_trace, selectively restore only
        // post-s_miss recurrent/conv state + live-across galloc_buf tensors, commit [s .. s_miss - 1] SLRU hits on CPU,
        // and skip GPU re-execution of [s .. s_miss - 1] completely!
        bool can_skip_replay = false;
        std::vector<QwenCkptSpan> selective_restore_spans;
        if (trace_valid && s_miss > s) {
            const int32_t il_miss = meta[static_cast<size_t>(s_miss)].il;
            if (il_miss >= 0 && il_miss < int32_t(kQwenSpecSelMaxLayers) &&
                qwen_is_layer_bndry_captured(static_cast<unsigned>(il_miss)) &&
                !g_qwen_spec_bndry_spans[static_cast<size_t>(il_miss)].empty()) {
                const int b_miss_idx = orig_splits[s_miss].i_start;
                selective_restore_spans.reserve(ckpt_spans.size());
                std::vector<const QwenCkptSpan *> kept_state_spans;
                for (const auto & sp : ckpt_spans) {
                    if ((sp.state_split < 0 && sp.max_reader_node >= b_miss_idx) ||
                        (sp.state_split >= s_miss)) {
                        selective_restore_spans.push_back(sp);
                    } else if (sp.state_split >= 0) {
                        kept_state_spans.push_back(&sp);
                    }
                }
                can_skip_replay = true;
                for (const auto * kp : kept_state_spans) {
                    for (const auto & rp : selective_restore_spans) {
                        if (kp->buf == rp.buf &&
                            kp->src_off < rp.src_off + rp.size &&
                            rp.src_off < kp->src_off + kp->size) {
                            can_skip_replay = false;
                            break;
                        }
                    }
                    if (!can_skip_replay) break;
                }
            }
        }

        if (can_skip_replay) {
            const int32_t il_miss = meta[static_cast<size_t>(s_miss)].il;
            if (!selective_restore_spans.empty()) {
                qwen_record_ckpt_copies(vk_ctx, selective_restore_spans, /*to_checkpoint=*/false);
            }
            qwen_record_ckpt_copies(
                vk_ctx,
                g_qwen_spec_bndry_spans[static_cast<size_t>(il_miss)],
                /*to_checkpoint=*/false);
            ggml_backend_synchronize(vk_backend);
            for (int s_chk = s; s_chk < s_miss; ++s_chk) {
                const auto & m = meta[static_cast<size_t>(s_chk)];
                const auto * ids_ptr = reinterpret_cast<const int32_t *>(
                    sel_base + static_cast<size_t>(m.il) * kQwenSpecSelStrideBytes);
                (void)qwen_app_moe_commit_all_hit_layer(
                    vk_backend, m.il, m.slot_src, m.slot_dst, ids_ptr, m.n_ids);
            }
            g_qwen_cont_elided_syncs.fetch_add(static_cast<uint64_t>(s_miss - s), std::memory_order_relaxed);
            g_qwen_cont_zero_replay_rescues.fetch_add(1, std::memory_order_relaxed);
        } else {
            qwen_record_ckpt_copies(vk_ctx, ckpt_spans, /*to_checkpoint=*/false);
            if (s_miss > s) {
                // Fallback replay of confirmed all-hit prefix [s .. s_miss - 1] BEFORE refilling s_miss.
                struct ggml_cgraph hit_prefix = ggml_graph_view(graph, i_win_start, orig_splits[s_miss - 1].i_end);
                vk_ctx->last_total_flops = 0;
                ec = ggml_backend_graph_compute_async(vk_backend, &hit_prefix);
                if (ec != GGML_STATUS_SUCCESS) {
                    *out_status = ec;
                    return true;
                }
                ggml_backend_synchronize(vk_backend);
                vk_ctx->last_total_flops = 0;
                reset_desc_if_high();
                for (int s_chk = s; s_chk < s_miss; ++s_chk) {
                    const auto & m = meta[static_cast<size_t>(s_chk)];
                    const auto * ids_ptr = reinterpret_cast<const int32_t *>(
                        sel_base + static_cast<size_t>(m.il) * kQwenSpecSelStrideBytes);
                    (void)qwen_app_moe_commit_all_hit_layer(
                        vk_backend, m.il, m.slot_src, m.slot_dst, ids_ptr, m.n_ids);
                }
                if (s_miss - 1 > s) {
                    g_qwen_cont_elided_syncs.fetch_add(static_cast<uint64_t>(s_miss - 1 - s), std::memory_order_relaxed);
                }
            } else {
                ggml_backend_synchronize(vk_backend);
            }
        }

        if (trace_valid && s_miss >= s) {
            const auto & m_miss = meta[static_cast<size_t>(s_miss)];
            const int32_t * miss_ids_ptr = reinterpret_cast<const int32_t *>(
                sel_base + static_cast<size_t>(m_miss.il) * kQwenSpecSelStrideBytes);
            std::array<int32_t, 32> miss_ids_copy{};
            std::memcpy(miss_ids_copy.data(), miss_ids_ptr, m_miss.n_ids * sizeof(int32_t));
            if (qwen_app_moe_refill_and_publish_layer(
                    vk_backend, m_miss.il, m_miss.slot_src, m_miss.slot_dst, miss_ids_copy.data(), m_miss.n_ids)) {
                vk_ctx->last_total_flops = 0;
                ec = ggml_backend_graph_compute_async(vk_backend, &orig_splits[s_miss].graph);
                if (ec != GGML_STATUS_SUCCESS) {
                    *out_status = ec;
                    return true;
                }
                ggml_backend_synchronize(vk_backend);
                vk_ctx->last_total_flops = 0;
                reset_desc_if_high();
                win_w = step_down_win_w(win_w, misses_this_pass, trace_valid);
                s = s_miss + 1;
                reset_cap_for_s = true;
                continue;
            }
        }

        // Fallback: execute s_miss via upstream single-split runner.
        const enum ggml_status st = run_single_split_slice(s_miss, 1);
        if (st != GGML_STATUS_SUCCESS) {
            *out_status = st;
            return true;
        }
        win_w = step_down_win_w(win_w, misses_this_pass, trace_valid);
        s = s_miss + 1;
        reset_cap_for_s = true;
    }

    if (win_w > 1u) {
        const uint64_t total_misses_after = qwen_app_moe_total_misses ? qwen_app_moe_total_misses() : total_misses_before;
        const uint64_t total_pass_misses =
            (total_misses_after >= total_misses_before) ? (total_misses_after - total_misses_before) : 0ull;
        uint32_t clean_layers = 0u, clean_pairs = 0u;
        qwen_count_clean_decode_layers(&clean_layers, &clean_pairs);
        if (clean_layers < 18u || clean_pairs < 6u || total_pass_misses > 28ull) {
            win_w = 1u;
        } else if (misses_this_pass == 0u && total_pass_misses == 0ull && clean_layers >= 38u) {
            win_w = (win_w < 16u) ? 16u : 40u;
        } else if (clean_layers < 36u && win_w > 6u) {
            win_w = 6u;
        } else if (misses_this_pass == 0u && win_w < 5u) {
            win_w = 5u;
        }
    }
    g_qwen_cont_window_width.store(win_w, std::memory_order_relaxed);
    *out_status = GGML_STATUS_SUCCESS;
    return true;
}
