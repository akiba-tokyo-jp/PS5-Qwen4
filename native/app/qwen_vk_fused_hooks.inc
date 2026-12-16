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

namespace {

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
    uint32_t qk_heads;
    uint32_t sin_off;
    uint32_t x_off;
    uint32_t w_off;
    uint32_t sout_off;
    uint32_t dst_off;
    float    eps_div_128;
    float    inv_sqrt_128;
};

struct QwenGdnFusedPipelines {
    vk_device_struct * bound_dev = nullptr;
    vk_pipeline gdn_gt;
    vk_pipeline gdn_ip;
    vk_pipeline rng_128;
    vk_pipeline gdn_csl;
    vk_pipeline gdn_cs1;
};

static QwenGdnFusedPipelines g_qwen_gdn_pipes;
static std::mutex g_qwen_gdn_pipe_mtx;
static std::atomic<uint64_t> g_qwen_gdn_counts[5]{};
static std::atomic<uint64_t> g_qwen_gpu_cache_rank_dispatches{0};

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

void __wrap__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * src0, ggml_tensor * dst)
{
    if (!dst || dst->name[0] != 'q') {
        __real__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(ctx, subctx, src0, dst);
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

        QwenGdnConvSiluL2Dec1PushConstants pc{
            static_cast<uint32_t>(t_w->nb[1] / sizeof(float)),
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
    ggml_tensor * dst = (cgraph && node_idx >= 0 && node_idx < cgraph->n_nodes) ? cgraph->nodes[node_idx] : nullptr;
    ggml_tensor * src0 = dst ? dst->src[0] : nullptr;
    ggml_tensor * src1 = dst ? dst->src[1] : nullptr;
    if (ctx && ctx->num_additional_fused_ops == 0 && dst && src0 && src1 &&
        dst->ne[1] > 32 && (dst->ne[1] % 32) == 0 && dst->ne[1] <= 256 &&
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
    ggml_tensor * dst = (cgraph && node_idx >= 0 && node_idx < cgraph->n_nodes) ? cgraph->nodes[node_idx] : nullptr;
    ggml_tensor * src0 = dst ? dst->src[0] : nullptr;
    ggml_tensor * src1 = dst ? dst->src[1] : nullptr;
    ggml_tensor * src2 = dst ? dst->src[2] : nullptr;
    if (ctx && ctx->num_additional_fused_ops == 0 && dst && src0 && src1 && src2 &&
        dst->ne[2] > 32 && (dst->ne[2] % 32) == 0 && dst->ne[2] <= 256 && dst->ne[3] == 1 &&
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
        q->ne[1] > 32 && (q->ne[1] % 32) == 0 && q->ne[1] <= 256 && q->ne[3] == 1 &&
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
    if (ctx && cgraph && node_idx >= 0 &&
        node_idx + 7 < cgraph->n_nodes &&
        node_idx + ctx->num_additional_fused_ops < cgraph->n_nodes &&
        ctx->fused_topk_moe_mode == TOPK_MOE_EARLY_SOFTMAX_NORM &&
        qwen_app::routing_policy(qwen_app_route_mode()).cache_rank)
    {
        ggml_tensor * prob_node = cgraph->nodes[node_idx];
        ggml_tensor * clamp = cgraph->nodes[node_idx + 7];
        auto * owner = qwen_app::scheduler_slot_map_owner;
        if (prob_node && clamp && clamp->op == GGML_OP_CLAMP && owner &&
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
            if (ok_il && *p == '\0' && std::isfinite(clamp_max) && il < owner->layer_count()) {
                const ggml_tensor * slot_map = owner->device_map_tensor(il);
                ggml_tensor * logits = prob_node->src[0];
                ggml_tensor * weights = cgraph->nodes[node_idx + ctx->num_additional_fused_ops];
                ggml_tensor * ids = cgraph->nodes[node_idx + 3];
                if (slot_map && slot_map->buffer && logits && weights && ids &&
                    logits->type == GGML_TYPE_F32 &&
                    weights->type == GGML_TYPE_F32 &&
                    ids->type == GGML_TYPE_I32 &&
                    logits->ne[0] == static_cast<int64_t>(owner->expert_count()) &&
                    logits->ne[1] >= 1 && logits->ne[1] <= 2 &&
                    weights->ne[1] <= logits->ne[0])
                {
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
                        g_qwen_gpu_cache_rank_dispatches.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
    }
    __real__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi(
        ctx, subctx, cgraph, node_idx);
}
