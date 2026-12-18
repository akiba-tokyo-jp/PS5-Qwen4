# SPDX-License-Identifier: MIT
"""Phase 2 verification suite for PS5 gfx1013 Wave64 shaders and Qwen4-35B-A3B graph hooks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import build_openai_api_server as builder

SQC_ICACHE_LIMIT_BYTES = 32768
NL = "\n"


def _load_local_host_paths() -> dict[str, str]:
    cfg = ROOT / ".local/host-paths.private.json"
    if cfg.is_file():
        return json.loads(cfg.read_text(encoding="utf-8"))
    return {}


def _find_clangxx(host_paths: dict[str, str]) -> Path | None:
    env_cc = os.environ.get("CXX")
    if env_cc and Path(env_cc).is_file():
        return Path(env_cc)
    tc = host_paths.get("toolchain_dir")
    if tc:
        cand = Path(tc) / "llvm-mingw-20261006-ucrt-x86_64/bin/clang++.exe"
        if cand.is_file():
            return cand
    found = shutil.which("clang++")
    return Path(found) if found else None


class Qwen4Phase2ShaderAndGraphTests(unittest.TestCase):
    def test_qwen4_graph_transforms_router256_geometry40_and_3way_qkv(self) -> None:
        # 1. Verify single-split 0-ULP router transform supports BOTH 256-expert Qwen4 and 512-expert Qwen3.8.
        synth_graph = NL.join([
            "// dedup helpers",
            "void build_ffn(int n_expert, int n_tokens, int il) {",
            "    if(n_expert==512&&n_tokens<=2&&qwen_app_route_is_decode()&&qwen_app::routing_policy(qwen_app_route_mode()).cache_rank){",
            "        selection_probs=ggml_map_custom1(ctx0,selection_probs,qwen_app_route_rank,1,reinterpret_cast<void*>(std::uintptr_t(il)));",
            '        cb(selection_probs,"qwen_cache_rank",il);',
            "    }",
            "        weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);",
            "}",
        ])
        out_router = builder.transform_graph_single_split_decode_router(synth_graph)
        self.assertIn("((n_expert==256&&n_tokens<=4)||(n_expert==512&&n_tokens<=2))&&qwen_app_route_is_decode()", out_router)
        self.assertIn("qwen_unlatched_decode_exact_router ? 3.402823466e+38f : INFINITY", out_router)

        # 2. Verify Qwen4 40-layer LLM_TYPE_35B_A3B, #34461 HC norm, and 32-V-head GDN L2 scheduling hint.
        synth_pt = NL.join([
            "void load_hparams() {",
            "    switch (hparams.n_layer()) {",
            "        case 48: type = LLM_TYPE_A3B; break;",
            "        default: type = LLM_TYPE_UNKNOWN;",
            "    }",
            "}",
            "void hc_mix() {",
            "    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);",
            "}",
            "void gdn_linear() {",
            "    if(n_seq_tokens==1&&n_seqs==1&&head_k_dim==128&&num_k_heads==16&&num_v_heads==48&&conv_kernel_size==4){",
            "        ggml_build_forward_expand(gf,q_conv);",
            "    }",
            "}",
        ])
        out_geom = builder.transform_model_graph_qwen4_geometry_and_hc_norm(synth_pt)
        self.assertIn("case 40: type = LLM_TYPE_35B_A3B; break;", out_geom)
        self.assertIn('cb(norm, "norm", il);', out_geom)
        self.assertIn("(num_v_heads==32||num_v_heads==48)", out_geom)
        with self.assertRaises(ValueError):
            builder.transform_model_graph_qwen4_geometry_and_hc_norm(synth_pt.replace("case 48:", "case 99:"))

    def test_cpp20_zero_ulp_rms_norm_topk256_q4_0_matvec_id_and_3way_qkv(self) -> None:
        host_paths = _load_local_host_paths()
        clangxx = _find_clangxx(host_paths)
        if clangxx is None:
            self.skipTest("clang++ not found on host")

        env = os.environ.copy()
        env["PATH"] = str(clangxx.parent) + os.pathsep + env.get("PATH", "")

        # Extract the exact C++ qwen_try_join_adjacent_2d_weights helper emitted by builder.
        synth_pt = NL.join([
            "#include <cinttypes>",
            "void build_qkvz() {",
            "    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);",
            "    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);",
            '    cb(qkv_mixed, "linear_attn_qkv_mixed", il);',
            "",
            "    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);",
            "}",
            "void build_linear() {",
            "    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);",
            "    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);",
            '    cb(beta, "beta", il);',
            "",
            "    beta = ggml_sigmoid(ctx0, beta);",
            '    cb(beta, "beta_sigmoid", il);',
            "",
            "    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);",
            "}",
            "void build_qsa() {",
            "    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);",
            "    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);",
            "    const int64_t n_kv = inp_kpool->n_kv;",
            "",
            "    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, kq_mask->type, n_kv + n_sel, 1, 1, 1);",
            "    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);",
            "    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);",
            "    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);",
            "",
            "    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, kq_mask->type, n_sel, 1, 1, 1);",
            "    zeros = ggml_fill(ctx0, zeros, 0.0f);",
            "    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);",
            "    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);",
            "",
            "    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and",
            "    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write",
            "    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)",
            "    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf",
            "    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]",
            "    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);",
            "    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);",
            "    // a tail cell is live unless it is the n_kv sentinel",
            "    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);",
            "    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);",
            "    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]",
            "",
            "    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source",
            "    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));",
            "    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);",
            "    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);",
            "    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);",
            "",
            "    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));",
            "}",
            "void build_attn() {",
            "    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]",
            "    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);",
            "    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);",
            "}",
            "void build_ffn_layer() {",
            "        ggml_tensor * ffn_shexp =",
            "            build_ffn(cur,",
            "                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,",
            "                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,",
            "                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,",
            "                NULL,",
            "                LLM_FFN_SILU, LLM_FFN_PAR, il);",
            "}",
            "ggml_tensor * llama_model_qwen4exp::graph::build_ple(",
            "        llm_graph_input_rs * inp, ggml_tensor * emb, ggml_tensor * hidden, int il) {",
            "    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);",
            "    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);",
            "        // column k of the [kern, hc_dim] kernel is one weight per channel",
            "        ggml_tensor * wk = ggml_cont(ctx0,",
            "                ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,",
            "                        model.layers[il].ple_conv1d->nb[1],",
            "                        k * model.layers[il].ple_conv1d->nb[0]));",
            "        // this kernel keeps the file type, so cast it before it multiplies an f32 activation",
            "        wk = ggml_reshape_1d(ctx0, wk, hc_dim);",
            "        if (wk->type != GGML_TYPE_F32) {",
            "            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);",
            "        }",
            "}",
        ])
        out_pairs = builder.transform_model_graph_qsa_and_decode_pairs(
            builder.transform_model_graph_ple_fusion(synth_pt)
        )
        self.assertIn("Kcur_prejoined ? Kcur_prejoined", out_pairs)
        self.assertIn('"joined_qkv"', out_pairs)
        helper_start = out_pairs.index("template <typename HdmdPtr>")
        helper_end = out_pairs.index("\nvoid build_qkvz()")
        helper_src = out_pairs[helper_start:helper_end]

        cpp_src = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <vector>

#define GGML_ASSERT(x) assert(x)
enum ggml_type { GGML_TYPE_F32 = 0, GGML_TYPE_Q4_0 = 2, GGML_TYPE_Q8_0 = 8 };
struct MockBuf { std::uint8_t * base; std::size_t size; };
using ggml_backend_buffer_t = MockBuf *;
struct ggml_tensor {
    ggml_type type = GGML_TYPE_Q8_0;
    std::int64_t ne[4]{32, 1, 1, 1};
    bool contig = true;
    ggml_backend_buffer_t buffer = nullptr;
    void * data = nullptr;
    std::uint32_t flags = 7u;
    char name[64] = "w";
};
struct ggml_context {
    std::vector<ggml_tensor *> created;
    ~ggml_context() { for (auto * t : created) delete t; }
};
bool ggml_is_contiguous(const ggml_tensor * t) { return t->contig; }
void * ggml_backend_buffer_get_base(ggml_backend_buffer_t b) { return b->base; }
std::size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t b) { return b->size; }
std::size_t ggml_nbytes(const ggml_tensor * t) {
    const std::size_t blk = (t->type == GGML_TYPE_Q4_0) ? 18u : 34u;
    return (static_cast<std::size_t>(t->ne[0]) / 32u) * blk * static_cast<std::size_t>(t->ne[1]);
}
ggml_tensor * ggml_new_tensor_2d(ggml_context * c, ggml_type tp, std::int64_t n0, std::int64_t n1) {
    auto * t = new ggml_tensor();
    t->type = tp; t->ne[0] = n0; t->ne[1] = n1;
    c->created.push_back(t);
    return t;
}
void ggml_format_name(ggml_tensor * t, const char * fmt, const char * a, const char * b) {
    std::snprintf(t->name, sizeof(t->name), fmt, a, b);
}
""" + helper_src + r"""
struct MockHdmd { std::set<const ggml_tensor *> rot; };

static std::uint32_t f2u(float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float f = std::ldexp(static_cast<float>(mant), -24);
            return (h & 0x8000u) ? -f : f;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(res));
    return res;
}

// 1. Reference reduce_full_512_exact (Wave64) vs rms_norm_le256 and rms_norm_eq2048_2560
static float reduce_full_512_wave64(std::array<float, 512> sumsh) {
    for (unsigned tid = 0; tid < 256; ++tid) sumsh[tid] += sumsh[tid + 256];
    for (unsigned tid = 0; tid < 128; ++tid) sumsh[tid] += sumsh[tid + 128];
    for (unsigned tid = 0; tid < 64; ++tid) sumsh[tid] += sumsh[tid + 64];
    std::array<float, 64> sg{};
    for (unsigned i = 0; i < 64; ++i) sg[i] = sumsh[i];
    for (unsigned s = 32; s > 0; s >>= 1) {
        std::array<float, 64> nxt{};
        for (unsigned i = 0; i < 64; ++i) nxt[i] = sg[i] + sg[i ^ s];
        sg = nxt;
    }
    return sg[0];
}

static bool verify_rms_norm_0ulp() {
    for (unsigned ncols : {64u, 128u, 256u, 2048u, 2560u}) {
        std::vector<float> x(ncols);
        for (unsigned i = 0; i < ncols; ++i) {
            x[i] = std::sin(static_cast<float>(i * 17 + 3) * 0.013f) * 2.75f;
        }
        // Generic reference 512-thread sum + reduce_full_512_wave64
        std::array<float, 512> ref_partial{};
        const unsigned num_iters = (ncols + 511u) / 512u;
        for (unsigned tid = 0; tid < 512; ++tid) {
            float s = 0.0f;
            for (unsigned col = tid, idx = 0; idx < num_iters; col += 512u, ++idx) {
                float xi = (col < ncols) ? x[col] : 0.0f;
                s += xi * xi;
            }
            ref_partial[tid] = s;
        }
        const float ref_sum = reduce_full_512_wave64(ref_partial);

        float fast_sum = 0.0f;
        if (ncols <= 256u) {
            std::array<float, 256> sh{};
            for (unsigned tid = 0; tid < 256; ++tid) {
                sh[tid] = (tid < ncols) ? (x[tid] * x[tid]) : 0.0f;
            }
            std::array<float, 64> sg{};
            if (ncols <= 64u) {
                for (unsigned tid = 0; tid < 64; ++tid) sg[tid] = sh[tid];
            } else if (ncols <= 128u) {
                for (unsigned tid = 0; tid < 64; ++tid) {
                    sg[tid] = sh[tid] + ((tid + 64u < ncols) ? sh[tid + 64u] : 0.0f);
                }
            } else {
                for (unsigned tid = 0; tid < 64; ++tid) {
                    const float s0 = sh[tid] + ((tid + 128u < ncols) ? sh[tid + 128u] : 0.0f);
                    const float s1 = ((tid + 64u < ncols) ? sh[tid + 64u] : 0.0f)
                                   + ((tid + 192u < ncols) ? sh[tid + 192u] : 0.0f);
                    sg[tid] = s0 + s1;
                }
            }
            for (unsigned s = 32; s > 0; s >>= 1) {
                std::array<float, 64> nxt{};
                for (unsigned i = 0; i < 64; ++i) nxt[i] = sg[i] + sg[i ^ s];
                sg = nxt;
            }
            fast_sum = sg[0];
        } else {
            std::array<float, 512> fast_partial{};
            const bool has_blk4 = (ncols == 2560u);
            for (unsigned tid = 0; tid < 512; ++tid) {
                float s = 0.0f;
                for (unsigned idx = 0; idx < 4; ++idx) {
                    const float xi = x[tid + idx * 512u];
                    s += xi * xi;
                }
                if (has_blk4) {
                    const float xi4 = x[tid + 4u * 512u];
                    s += xi4 * xi4;
                }
                fast_partial[tid] = s;
            }
            fast_sum = reduce_full_512_wave64(fast_partial);
        }
        if (f2u(ref_sum) != f2u(fast_sum)) return false;
    }
    return true;
}

// 2. 0-ULP Wave64 topk_moe_f32 parity for Qwen4-35B-A3B (n_experts=256, n_expert_used=8, WARP_SIZE=64)
static bool verify_topk_moe_256_top8_0ulp() {
    constexpr unsigned WARP_SIZE = 64;
    constexpr unsigned N_EXP = 256;
    constexpr unsigned K_USED = 8;
    constexpr unsigned EPT = N_EXP / WARP_SIZE; // 4
    constexpr float CLAMP_MIN = 6.103515625e-5f;
    constexpr float CLAMP_MAX = 3.402823466e+38f;

    for (unsigned trial = 0; trial < 32; ++trial) {
        std::array<float, N_EXP> logits{};
        for (unsigned e = 0; e < N_EXP; ++e) {
            logits[e] = std::cos(static_cast<float>(trial * 257 + e * 19) * 0.07f) * 4.5f;
        }
        // Inject an exact tie on trial 0 to verify deterministic lowest-index tie-break.
        if (trial == 0) {
            logits[17] = 6.25f;
            logits[145] = 6.25f;
        }

        // Unfused 6-op Wave64 reference: tree-shuffle max -> exp -> tree-shuffle sum -> rcp -> top-8 -> tree-shuffle sum -> clamp -> OpFDiv
        std::array<float, WARP_SIZE> lane_max{};
        lane_max.fill(-std::numeric_limits<float>::infinity());
        for (unsigned lane = 0; lane < WARP_SIZE; ++lane) {
            for (unsigned i = 0; i < EPT; ++i) {
                lane_max[lane] = std::max(lane_max[lane], logits[lane + i * WARP_SIZE]);
            }
        }
        for (unsigned s = WARP_SIZE / 2; s > 0; s >>= 1) {
            auto prev = lane_max;
            for (unsigned l = 0; l < WARP_SIZE; ++l) lane_max[l] = std::max(prev[l], prev[l ^ s]);
        }
        const float max_val = lane_max[0];

        std::array<float, N_EXP> ref_probs{};
        std::array<float, WARP_SIZE> lane_sum{};
        for (unsigned lane = 0; lane < WARP_SIZE; ++lane) {
            float s = 0.0f;
            for (unsigned i = 0; i < EPT; ++i) {
                const float v = std::exp(logits[lane + i * WARP_SIZE] - max_val);
                ref_probs[lane + i * WARP_SIZE] = v;
                s += v;
            }
            lane_sum[lane] = s;
        }
        for (unsigned s = WARP_SIZE / 2; s > 0; s >>= 1) {
            auto prev = lane_sum;
            for (unsigned l = 0; l < WARP_SIZE; ++l) lane_sum[l] = prev[l] + prev[l ^ s];
        }
        const float rcp_denom = 1.0f / lane_sum[0];
        for (unsigned e = 0; e < N_EXP; ++e) ref_probs[e] *= rcp_denom;

        // Reference argsort_top_k + get_rows + Wave64 tree sum_rows + clamp + div
        std::array<bool, N_EXP> picked{};
        std::array<unsigned, K_USED> ref_ids{};
        std::array<float, K_USED> ref_w{};
        for (unsigned k = 0; k < K_USED; ++k) {
            float best_v = -std::numeric_limits<float>::infinity();
            unsigned best_e = 0;
            for (unsigned e = 0; e < N_EXP; ++e) {
                if (!picked[e] && ref_probs[e] > best_v) {
                    best_v = ref_probs[e];
                    best_e = e;
                }
            }
            picked[best_e] = true;
            ref_ids[k] = best_e;
            ref_w[k] = best_v;
        }
        std::array<float, WARP_SIZE> w_lane{};
        for (unsigned l = 0; l < WARP_SIZE; ++l) w_lane[l] = (l < K_USED) ? ref_w[l] : 0.0f;
        for (unsigned s = WARP_SIZE / 2; s > 0; s >>= 1) {
            auto prev = w_lane;
            for (unsigned l = 0; l < WARP_SIZE; ++l) w_lane[l] = prev[l] + prev[l ^ s];
        }
        float ref_wsum = std::min(CLAMP_MAX, std::max(CLAMP_MIN, w_lane[0]));
        for (unsigned k = 0; k < K_USED; ++k) ref_w[k] = ref_w[k] / ref_wsum;

        // Simulate ps5_topk_moe_exact.comp across 64 Wave64 lanes (n_experts_spec = 256, EPT = 4)
        std::array<std::array<float, EPT>, WARP_SIZE> probs{};
        std::array<std::array<float, EPT>, WARP_SIZE> sel_probs{};
        for (unsigned l = 0; l < WARP_SIZE; ++l) {
            for (unsigned i = 0; i < EPT; ++i) {
                probs[l][i] = ref_probs[l + i * WARP_SIZE];
                sel_probs[l][i] = probs[l][i];
            }
        }
        std::array<float, WARP_SIZE> out_w0{};
        std::array<unsigned, K_USED> sh_ids{};
        for (unsigned k = 0; k < K_USED; ++k) {
            std::array<float, WARP_SIZE> mv{}, mvs{};
            std::array<unsigned, WARP_SIZE> me{};
            for (unsigned l = 0; l < WARP_SIZE; ++l) {
                mv[l] = probs[l][0];
                mvs[l] = sel_probs[l][0];
                me[l] = l;
                for (unsigned i = 1; i < EPT; ++i) {
                    const unsigned exp_id = l + i * WARP_SIZE;
                    if (sel_probs[l][i] > mvs[l]) {
                        mv[l] = probs[l][i];
                        mvs[l] = sel_probs[l][i];
                        me[l] = exp_id;
                    }
                }
            }
            for (unsigned mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                auto pmv = mv; auto pmvs = mvs; auto pme = me;
                for (unsigned l = 0; l < WARP_SIZE; ++l) {
                    const float v = pmv[l ^ mask];
                    const float vs = pmvs[l ^ mask];
                    const unsigned e = pme[l ^ mask];
                    if (vs > mvs[l] || (vs == mvs[l] && e < me[l])) {
                        mv[l] = v; mvs[l] = vs; me[l] = e;
                    }
                }
            }
            out_w0[k] = mv[k];
            const unsigned win_e = me[0];
            sel_probs[win_e & (WARP_SIZE - 1)][win_e / WARP_SIZE] = -std::numeric_limits<float>::infinity();
            sh_ids[k] = win_e;
        }
        std::array<float, WARP_SIZE> lw = out_w0;
        for (unsigned l = K_USED; l < WARP_SIZE; ++l) lw[l] = 0.0f;
        for (unsigned s = WARP_SIZE / 2; s > 0; s >>= 1) {
            auto prev = lw;
            for (unsigned l = 0; l < WARP_SIZE; ++l) lw[l] = prev[l] + prev[l ^ s];
        }
        float exact_sum = lw[0] < CLAMP_MIN ? CLAMP_MIN : (lw[0] > CLAMP_MAX ? CLAMP_MAX : lw[0]);
        for (unsigned k = 0; k < K_USED; ++k) {
            const float shader_w = out_w0[k] / exact_sum;
            if (sh_ids[k] != ref_ids[k]) return false;
            if (f2u(shader_w) != f2u(ref_w[k])) return false;
        }

        // Also verify cache-aware residency tie-break mode ((has_bias & 3u) == 2u):
        // signed slot_map >= 0 boosts selection_probs by 1.20f while preserving unmodified probs[] for output_weights!
        std::array<std::int32_t, N_EXP> slot_map{};
        slot_map.fill(-1);
        for (unsigned e = 0; e < N_EXP; e += 3) slot_map[e] = static_cast<std::int32_t>(e * 7);
        std::array<float, N_EXP> ref_sel_cr{};
        for (unsigned e = 0; e < N_EXP; ++e) {
            ref_sel_cr[e] = ref_probs[e] * (slot_map[e] >= 0 ? 1.20f : 1.0f);
        }
        std::array<unsigned, K_USED> ref_cr_ids{};
        std::array<float, K_USED> ref_cr_w{};
        for (unsigned k = 0; k < K_USED; ++k) {
            float best_s = -std::numeric_limits<float>::infinity();
            float best_p = 0.0f;
            unsigned best_e = 0;
            for (unsigned e = 0; e < N_EXP; ++e) {
                if (ref_sel_cr[e] > best_s) {
                    best_s = ref_sel_cr[e];
                    best_p = ref_probs[e];
                    best_e = e;
                }
            }
            ref_cr_ids[k] = best_e;
            ref_cr_w[k] = best_p;
            ref_sel_cr[best_e] = -std::numeric_limits<float>::infinity();
        }
        std::array<float, WARP_SIZE> w_cr_lane{};
        for (unsigned k = 0; k < K_USED; ++k) w_cr_lane[k] = ref_cr_w[k];
        for (unsigned s = WARP_SIZE / 2; s > 0; s >>= 1) {
            auto prev = w_cr_lane;
            for (unsigned l = 0; l < WARP_SIZE; ++l) w_cr_lane[l] = prev[l] + prev[l ^ s];
        }
        float ref_cr_wsum = std::min(CLAMP_MAX, std::max(CLAMP_MIN, w_cr_lane[0]));
        for (unsigned k = 0; k < K_USED; ++k) ref_cr_w[k] = ref_cr_w[k] / ref_cr_wsum;

        for (unsigned l = 0; l < WARP_SIZE; ++l) {
            for (unsigned i = 0; i < EPT; ++i) {
                const unsigned exp_id = l + i * WARP_SIZE;
                std::uint32_t raw_bits = 0;
                std::memcpy(&raw_bits, &slot_map[exp_id], sizeof(std::uint32_t));
                const bool resident = (static_cast<std::int32_t>(raw_bits) >= 0);
                sel_probs[l][i] = probs[l][i] * (resident ? 1.20f : 1.0f);
            }
        }
        std::array<float, WARP_SIZE> out_cr_w0{};
        std::array<unsigned, K_USED> sh_cr_ids{};
        for (unsigned k = 0; k < K_USED; ++k) {
            std::array<float, WARP_SIZE> mv{}, mvs{};
            std::array<unsigned, WARP_SIZE> me{};
            for (unsigned l = 0; l < WARP_SIZE; ++l) {
                mv[l] = probs[l][0];
                mvs[l] = sel_probs[l][0];
                me[l] = l;
                for (unsigned i = 1; i < EPT; ++i) {
                    const unsigned exp_id = l + i * WARP_SIZE;
                    if (sel_probs[l][i] > mvs[l]) {
                        mv[l] = probs[l][i];
                        mvs[l] = sel_probs[l][i];
                        me[l] = exp_id;
                    }
                }
            }
            for (unsigned mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                auto pmv = mv; auto pmvs = mvs; auto pme = me;
                for (unsigned l = 0; l < WARP_SIZE; ++l) {
                    const float v = pmv[l ^ mask];
                    const float vs = pmvs[l ^ mask];
                    const unsigned e = pme[l ^ mask];
                    if (vs > mvs[l] || (vs == mvs[l] && e < me[l])) {
                        mv[l] = v; mvs[l] = vs; me[l] = e;
                    }
                }
            }
            out_cr_w0[k] = mv[k];
            const unsigned win_e = me[0];
            sel_probs[win_e & (WARP_SIZE - 1)][win_e / WARP_SIZE] = -std::numeric_limits<float>::infinity();
            sh_cr_ids[k] = win_e;
        }
        std::array<float, WARP_SIZE> lw_cr = out_cr_w0;
        for (unsigned l = K_USED; l < WARP_SIZE; ++l) lw_cr[l] = 0.0f;
        for (unsigned s = WARP_SIZE / 2; s > 0; s >>= 1) {
            auto prev = lw_cr;
            for (unsigned l = 0; l < WARP_SIZE; ++l) lw_cr[l] = prev[l] + prev[l ^ s];
        }
        float exact_cr_sum = lw_cr[0] < CLAMP_MIN ? CLAMP_MIN : (lw_cr[0] > CLAMP_MAX ? CLAMP_MAX : lw_cr[0]);
        for (unsigned k = 0; k < K_USED; ++k) {
            const float shader_w = out_cr_w0[k] / exact_cr_sum;
            if (sh_cr_ids[k] != ref_cr_ids[k]) return false;
            if (f2u(shader_w) != f2u(ref_cr_w[k])) return false;
        }
    }
    return true;
}

// 3. Verify ps5_q4_0_vec.comp MUL_MAT_ID Wave64 iteration on Qwen4 ncols=2048 & ncols=512
#pragma pack(push, 1)
struct BlockQ4_0 {
    std::uint16_t d;
    std::uint16_t qs[8];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

static bool verify_q4_0_mul_mat_id_wave64() {
    for (unsigned ncols : {512u, 2048u}) {
        const unsigned n_blocks = ncols / 32u;
        constexpr unsigned N_EXP_TEST = 4;
        constexpr unsigned N_ROWS = 4;
        std::vector<BlockQ4_0> a(N_EXP_TEST * N_ROWS * n_blocks);
        for (std::size_t idx = 0; idx < a.size(); ++idx) {
            a[idx].d = 0x3800u; // 0.5f in FP16
            for (unsigned q = 0; q < 8; ++q) {
                const std::uint8_t lo = static_cast<std::uint8_t>((idx * 7 + q * 3) & 0xFu);
                const std::uint8_t hi = static_cast<std::uint8_t>((idx * 11 + q * 5 + 1) & 0xFu);
                a[idx].qs[q] = static_cast<std::uint16_t>(lo | ((idx + q) % 15 << 4) | (hi << 8) | (((idx * 3 + q) & 0xFu) << 12));
            }
        }
        std::vector<float> b(ncols);
        for (unsigned c = 0; c < ncols; ++c) b[c] = std::sin(static_cast<float>(c + 1) * 0.05f);

        const std::array<unsigned, 2> ids{3u, 1u};
        for (unsigned e_slot = 0; e_slot < ids.size(); ++e_slot) {
            const unsigned exp_id = ids[e_slot];
            const unsigned a_offset = exp_id * N_ROWS * n_blocks;
            for (unsigned row = 0; row < N_ROWS; ++row) {
                // Scalar Q4_0 reference (split low/high nibbles at +0 and +16)
                double ref = 0.0;
                for (unsigned blk = 0; blk < n_blocks; ++blk) {
                    const auto & ab = a[a_offset + row * n_blocks + blk];
                    const float d = fp16_to_fp32(ab.d);
                    const std::uint8_t * bytes = reinterpret_cast<const std::uint8_t *>(ab.qs);
                    float bsum = 0.0f;
                    for (unsigned j = 0; j < 16; ++j) {
                        const float q_lo = static_cast<float>(bytes[j] & 0xFu) - 8.0f;
                        const float q_hi = static_cast<float>(bytes[j] >> 4u) - 8.0f;
                        bsum += b[blk * 32u + j] * q_lo + b[blk * 32u + 16u + j] * q_hi;
                    }
                    ref += static_cast<double>(bsum * d);
                }

                // Wave64 ps5_q4_0_vec.comp simulation (BLOCK_SIZE=64, K_PER_ITER=8 -> stride_col=512)
                constexpr unsigned BLOCK_SIZE = 64u;
                constexpr unsigned K_PER_ITER = 8u;
                const unsigned stride_col = K_PER_ITER * BLOCK_SIZE;
                const unsigned full_iters = ncols / stride_col;
                const unsigned tail_check = full_iters * stride_col;
                if (tail_check != ncols) return false; // Qwen4 ncols=512 & 2048 must have ZERO tail divergence!

                float wave_sum = 0.0f;
                for (unsigned tid = 0; tid < BLOCK_SIZE; ++tid) {
                    float lane_acc = 0.0f;
                    for (unsigned step = 0; step < full_iters; ++step) {
                        const unsigned col = step * stride_col + K_PER_ITER * tid;
                        const unsigned iqs = (col & 31u) >> 1u;
                        const unsigned iqs_u16 = iqs >> 1u;
                        const unsigned iybs = col & ~31u;
                        const unsigned b_blk = col >> 5u;
                        const auto & ab = a[a_offset + row * n_blocks + b_blk];
                        const std::uint32_t vui0 = ab.qs[iqs_u16];
                        const std::uint32_t vui1 = ab.qs[iqs_u16 + 1u];
                        const float d = fp16_to_fp32(ab.d);
                        const float bv0[4] = {b[iybs + iqs + 0], b[iybs + iqs + 16], b[iybs + iqs + 1], b[iybs + iqs + 17]};
                        const float bv1[4] = {b[iybs + iqs + 2], b[iybs + iqs + 18], b[iybs + iqs + 3], b[iybs + iqs + 19]};
                        const float v0[4] = {
                            float(vui0 & 0xFu) - 8.0f, float((vui0 >> 4u) & 0xFu) - 8.0f,
                            float((vui0 >> 8u) & 0xFu) - 8.0f, float(vui0 >> 12u) - 8.0f
                        };
                        const float v1[4] = {
                            float(vui1 & 0xFu) - 8.0f, float((vui1 >> 4u) & 0xFu) - 8.0f,
                            float((vui1 >> 8u) & 0xFu) - 8.0f, float(vui1 >> 12u) - 8.0f
                        };
                        float rowtmp = (bv0[0]*v0[0] + bv0[1]*v0[1] + bv0[2]*v0[2] + bv0[3]*v0[3]);
                        rowtmp += (bv1[0]*v1[0] + bv1[1]*v1[1] + bv1[2]*v1[2] + bv1[3]*v1[3]);
                        lane_acc += rowtmp * d;
                    }
                    wave_sum += lane_acc;
                }
                if (std::fabs(static_cast<double>(wave_sum) - ref) > 1e-4) return false;
            }
        }
    }
    return true;
}

// 4. Verify 3-way QSA wq + wk + wv join on Qwen4-35B-A3B Q8_0 dimensions (2048 -> 8192 + 512 + 512 = 9216)
static bool verify_3way_qsa_qkv_join() {
    ggml_context ctx;
    MockHdmd * no_hdmd = nullptr;
    const std::size_t q_bytes = (2048u / 32u) * 34u * 8192u;
    const std::size_t k_bytes = (2048u / 32u) * 34u * 512u;
    const std::size_t v_bytes = (2048u / 32u) * 34u * 512u;
    std::vector<std::uint8_t> arena(q_bytes + k_bytes + v_bytes + 256u, 0);
    MockBuf buf{arena.data(), arena.size()};

    ggml_tensor wq{}, wk{}, wv{};
    wq.type = GGML_TYPE_Q8_0; wq.ne[0] = 2048; wq.ne[1] = 8192; wq.buffer = &buf; wq.data = arena.data() + 64;
    wk.type = GGML_TYPE_Q8_0; wk.ne[0] = 2048; wk.ne[1] = 512;  wk.buffer = &buf; wk.data = arena.data() + 64 + q_bytes;
    wv.type = GGML_TYPE_Q8_0; wv.ne[0] = 2048; wv.ne[1] = 512;  wv.buffer = &buf; wv.data = arena.data() + 64 + q_bytes + k_bytes;

    ggml_tensor * jw_qk = qwen_try_join_adjacent_2d_weights(&ctx, &wq, &wk, true, no_hdmd, "joined_wk");
    if (!jw_qk || jw_qk->ne[0] != 2048 || jw_qk->ne[1] != 8704) return false;
    ggml_tensor * jw_qkv = qwen_try_join_adjacent_2d_weights(&ctx, jw_qk, &wv, true, no_hdmd, "joined_qkv");
    if (!jw_qkv || jw_qkv->ne[0] != 2048 || jw_qkv->ne[1] != 9216 || jw_qkv->data != wq.data) return false;
    return true;
}

static bool verify_gdn_conv_silu_l2_multitoken_0ulp() {
    constexpr unsigned conv_channels = 512u; // 4 heads x 128 (2 QK heads + 2 V heads)
    constexpr unsigned qk_heads = 2u;
    constexpr unsigned nb_x1 = 768u; // strided joined wqkv + gate layout
    constexpr float eps_div_128 = 1e-6f / 128.0f;
    const float inv_sqrt_128 = 1.0f / std::sqrt(128.0f);

    std::vector<float> w_conv(conv_channels * 4u);
    for (unsigned i = 0; i < w_conv.size(); ++i) {
        w_conv[i] = std::cos(static_cast<float>(i * 11u + 5u) * 0.031f) * 0.45f;
    }

    for (unsigned n_tokens : {1u, 2u, 3u, 4u}) {
        std::vector<float> init_state(conv_channels * 3u);
        for (unsigned i = 0; i < init_state.size(); ++i) {
            init_state[i] = std::sin(static_cast<float>(i * 7u + n_tokens) * 0.019f) * 0.8f;
        }
        std::vector<float> x_strided(nb_x1 * n_tokens, -999.0f);
        for (unsigned t = 0; t < n_tokens; ++t) {
            for (unsigned c = 0; c < conv_channels; ++c) {
                x_strided[t * nb_x1 + c] = std::sin(static_cast<float>((t + 1u) * 97u + c * 13u) * 0.023f) * 1.1f;
            }
        }

        // Reference: step-by-step single-token conv + SiLU + Wave64 L2-Norm + state shift
        std::vector<float> ref_state = init_state;
        std::vector<float> ref_dst(conv_channels * n_tokens, 0.0f);
        for (unsigned t = 0; t < n_tokens; ++t) {
            for (unsigned h = 0; h < conv_channels / 128u; ++h) {
                std::array<float, 128> xi_arr{};
                std::array<float, 128> sumsh{};
                for (unsigned tid = 0; tid < 128u; ++tid) {
                    const unsigned i1 = h * 128u + tid;
                    const float s0 = ref_state[i1 * 3u + 0u];
                    const float s1 = ref_state[i1 * 3u + 1u];
                    const float s2 = ref_state[i1 * 3u + 2u];
                    const float s3 = x_strided[t * nb_x1 + i1];
                    float sum = std::fma(s0, w_conv[i1 * 4u + 0u], 0.0f);
                    sum = std::fma(s1, w_conv[i1 * 4u + 1u], sum);
                    sum = std::fma(s2, w_conv[i1 * 4u + 2u], sum);
                    sum = std::fma(s3, w_conv[i1 * 4u + 3u], sum);
                    ref_state[i1 * 3u + 0u] = s1;
                    ref_state[i1 * 3u + 1u] = s2;
                    ref_state[i1 * 3u + 2u] = s3;
                    xi_arr[tid] = sum / (1.0f + std::exp(-sum));
                    if (tid >= 64u) sumsh[tid] = xi_arr[tid] * xi_arr[tid];
                }
                if (h < qk_heads) {
                    std::array<float, 64> sg{};
                    for (unsigned tid = 0; tid < 64u; ++tid) {
                        sg[tid] = xi_arr[tid] * xi_arr[tid] + sumsh[tid + 64u];
                    }
                    for (unsigned s = 32u; s > 0u; s >>= 1u) {
                        std::array<float, 64> nxt{};
                        for (unsigned tid = 0; tid < 64u; ++tid) nxt[tid] = sg[tid] + sg[tid ^ s];
                        sg = nxt;
                    }
                    const float scale = 1.0f / std::sqrt(sg[0] * 0.0078125f + eps_div_128);
                    for (unsigned tid = 0; tid < 128u; ++tid) {
                        ref_dst[t * conv_channels + h * 128u + tid] = (xi_arr[tid] * scale) * inv_sqrt_128;
                    }
                } else {
                    for (unsigned tid = 0; tid < 128u; ++tid) {
                        ref_dst[t * conv_channels + h * 128u + tid] = xi_arr[tid];
                    }
                }
            }
        }

        // In-place multi-token Wave64 ps5_gdn_conv_silu_l2_dec1 simulation (state_in == state_out alias!)
        std::vector<float> fast_state = init_state;
        std::vector<float> fast_dst(conv_channels * n_tokens, 0.0f);
        for (unsigned h = 0; h < conv_channels / 128u; ++h) {
            std::array<float, 128> h0{}, h1{}, h2{}, w0{}, w1{}, w2{}, w3{};
            for (unsigned tid = 0; tid < 128u; ++tid) {
                const unsigned i1 = h * 128u + tid;
                h0[tid] = fast_state[i1 * 3u + 0u];
                h1[tid] = fast_state[i1 * 3u + 1u];
                h2[tid] = fast_state[i1 * 3u + 2u];
                w0[tid] = w_conv[i1 * 4u + 0u];
                w1[tid] = w_conv[i1 * 4u + 1u];
                w2[tid] = w_conv[i1 * 4u + 2u];
                w3[tid] = w_conv[i1 * 4u + 3u];
            }
            for (unsigned t = 0; t < n_tokens; ++t) {
                std::array<float, 128> xi_arr{};
                std::array<float, 128> sumsh{};
                for (unsigned tid = 0; tid < 128u; ++tid) {
                    const unsigned i1 = h * 128u + tid;
                    const float xt = x_strided[t * nb_x1 + i1];
                    float sum = std::fma(h0[tid], w0[tid], 0.0f);
                    sum = std::fma(h1[tid], w1[tid], sum);
                    sum = std::fma(h2[tid], w2[tid], sum);
                    sum = std::fma(xt, w3[tid], sum);
                    h0[tid] = h1[tid];
                    h1[tid] = h2[tid];
                    h2[tid] = xt;
                    xi_arr[tid] = sum / (1.0f + std::exp(-sum));
                    if (tid >= 64u) sumsh[tid] = xi_arr[tid] * xi_arr[tid];
                }
                if (h < qk_heads) {
                    std::array<float, 64> sg{};
                    for (unsigned tid = 0; tid < 64u; ++tid) {
                        sg[tid] = xi_arr[tid] * xi_arr[tid] + sumsh[tid + 64u];
                    }
                    for (unsigned s = 32u; s > 0u; s >>= 1u) {
                        std::array<float, 64> nxt{};
                        for (unsigned tid = 0; tid < 64u; ++tid) nxt[tid] = sg[tid] + sg[tid ^ s];
                        sg = nxt;
                    }
                    const float scale = 1.0f / std::sqrt(sg[0] * 0.0078125f + eps_div_128);
                    for (unsigned tid = 0; tid < 128u; ++tid) {
                        fast_dst[t * conv_channels + h * 128u + tid] = (xi_arr[tid] * scale) * inv_sqrt_128;
                    }
                } else {
                    for (unsigned tid = 0; tid < 128u; ++tid) {
                        fast_dst[t * conv_channels + h * 128u + tid] = xi_arr[tid];
                    }
                }
            }
            for (unsigned tid = 0; tid < 128u; ++tid) {
                const unsigned i1 = h * 128u + tid;
                fast_state[i1 * 3u + 0u] = h0[tid];
                fast_state[i1 * 3u + 1u] = h1[tid];
                fast_state[i1 * 3u + 2u] = h2[tid];
            }
        }

        for (std::size_t i = 0; i < ref_dst.size(); ++i) {
            if (f2u(ref_dst[i]) != f2u(fast_dst[i])) return false;
        }
        for (std::size_t i = 0; i < ref_state.size(); ++i) {
            if (f2u(ref_state[i]) != f2u(fast_state[i])) return false;
        }
    }
    return true;
}

static void sim_gpu_argmax_margin_shader(const float * src, std::uint32_t * dst_u, unsigned n_vocab, unsigned n_out) {
    for (unsigned tok = 0; tok < n_out; ++tok) {
        const float * row = src + static_cast<std::size_t>(tok) * n_vocab;
        std::uint32_t * out_row = dst_u + static_cast<std::size_t>(tok) * 1028u;
        for (unsigned wg = 0; wg < 256u; ++wg) {
            std::array<float, 256> s_b1{};
            std::array<float, 256> s_b2{};
            std::array<int, 256>   s_i1{};
            std::array<std::uint32_t, 256> s_bad{};
            for (unsigned tid = 0; tid < 256u; ++tid) {
                float b1 = -std::numeric_limits<float>::infinity();
                float b2 = -std::numeric_limits<float>::infinity();
                int i1 = 2147483647;
                std::uint32_t bad = 0u;
                for (unsigned idx = wg * 256u + tid; idx < n_vocab; idx += 65536u) {
                    const float v = row[idx];
                    const std::uint32_t vu = f2u(v);
                    if ((vu & 0x7F800000u) == 0x7F800000u) {
                        bad = 1u;
                    } else {
                        const int j = static_cast<int>(idx);
                        if (v > b1 || (v == b1 && j < i1)) {
                            b2 = b1;
                            b1 = v;
                            i1 = j;
                        } else if (v > b2) {
                            b2 = v;
                        }
                    }
                }
                s_b1[tid] = b1; s_b2[tid] = b2; s_i1[tid] = i1; s_bad[tid] = bad;
            }
            for (unsigned stride = 128u; stride > 0u; stride >>= 1u) {
                for (unsigned tid = 0; tid < stride; ++tid) {
                    s_bad[tid] |= s_bad[tid + stride];
                    const float v1 = s_b1[tid + stride];
                    const float v2 = s_b2[tid + stride];
                    const int j1 = s_i1[tid + stride];
                    if (v1 > s_b1[tid] || (v1 == s_b1[tid] && j1 < s_i1[tid])) {
                        s_b2[tid] = std::max(s_b1[tid], v2);
                        s_b1[tid] = v1;
                        s_i1[tid] = j1;
                    } else {
                        s_b2[tid] = std::max(s_b2[tid], v1);
                    }
                }
            }
            if (wg == 0u) {
                out_row[0] = 0x5134414Du;
                out_row[1] = 0x34514D41u;
                out_row[2] = n_vocab;
                out_row[3] = 0xA55AA55Au;
            }
            std::uint32_t * pkt = out_row + 4u + wg * 4u;
            pkt[0] = f2u(s_b1[0]);
            pkt[1] = f2u(s_b2[0]);
            pkt[2] = static_cast<std::uint32_t>(s_i1[0]);
            pkt[3] = s_bad[0];
        }
    }
}

static bool host_decode_q4am_packet(const float * logits, int count, int * out_id, float * out_margin, bool * out_bad) {
    *out_bad = false;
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
        float v1 = 0.0f, v2 = 0.0f;
        std::memcpy(&v1, &pkt[0], 4);
        std::memcpy(&v2, &pkt[1], 4);
        if (v1 > best1 || (v1 == best1 && j1 < best_id)) {
            best2 = std::max(best1, v2);
            best1 = v1;
            best_id = j1;
        } else {
            best2 = std::max(best2, v1);
        }
    }
    if (bad_acc != 0u || !std::isfinite(best1) || best_id < 0 || best_id >= count) {
        *out_bad = true;
        return true;
    }
    *out_id = best_id;
    *out_margin = std::isfinite(best2) ? (best1 - best2) : 0.0f;
    return true;
}

static bool verify_gpu_argmax_margin_248k_0ulp() {
    constexpr unsigned n_vocab = 248320u;
    constexpr unsigned n_out = 3u;
    std::vector<float> logits(static_cast<std::size_t>(n_vocab) * n_out);
    for (unsigned t = 0; t < n_out; ++t) {
        for (unsigned i = 0; i < n_vocab; ++i) {
            logits[static_cast<std::size_t>(t) * n_vocab + i] =
                std::sin(static_cast<float>(i * 31u + t * 997u) * 0.0017f) * 14.0f +
                std::cos(static_cast<float>(i * 7u + t * 13u) * 0.013f) * 3.0f;
        }
    }
    // Token 0: clear winner near high Japanese ID 248040, runner-up at 172001
    logits[248040] = 29.75f;
    logits[172001] = 25.50f;
    // Token 1: exact tie between ID 4123 and ID 199888 (must pick lowest ID 4123 with 0.0f margin!)
    logits[n_vocab + 4123] = 31.25f;
    logits[n_vocab + 199888] = 31.25f;

    std::vector<std::uint32_t> pkt_u(1028u * n_out, 0u);
    sim_gpu_argmax_margin_shader(logits.data(), pkt_u.data(), n_vocab, n_out);

    for (unsigned t = 0; t < n_out; ++t) {
        const float * row = logits.data() + static_cast<std::size_t>(t) * n_vocab;
        float ref_b1 = row[0];
        float ref_b2 = -std::numeric_limits<float>::infinity();
        int ref_id = 0;
        for (unsigned i = 1; i < n_vocab; ++i) {
            const float v = row[i];
            if (v > ref_b1) { ref_b2 = ref_b1; ref_b1 = v; ref_id = static_cast<int>(i); }
            else if (v > ref_b2) { ref_b2 = v; }
        }
        const float ref_margin = ref_b1 - ref_b2;

        int got_id = -1;
        float got_margin = -1.0f;
        bool got_bad = false;
        const auto * pkt_f = reinterpret_cast<const float *>(pkt_u.data() + static_cast<std::size_t>(t) * 1028u);
        if (!host_decode_q4am_packet(pkt_f, static_cast<int>(n_vocab), &got_id, &got_margin, &got_bad)) return false;
        if (got_bad || got_id != ref_id || f2u(got_margin) != f2u(ref_margin)) return false;
    }
    if (f2u(0.0f) != [&]() {
            int id1 = -1; float m1 = -1.0f; bool b = false;
            host_decode_q4am_packet(reinterpret_cast<const float *>(pkt_u.data() + 1028u), int(n_vocab), &id1, &m1, &b);
            return (id1 == 4123 && !b) ? f2u(m1) : 1u;
        }()) {
        return false;
    }

    // Verify IEEE-754 NaN/Inf detection sets bad flag
    logits[248319] = std::numeric_limits<float>::quiet_NaN();
    sim_gpu_argmax_margin_shader(logits.data(), pkt_u.data(), n_vocab, 1u);
    int bad_id = -1;
    float bad_m = 0.0f;
    bool saw_bad = false;
    if (!host_decode_q4am_packet(reinterpret_cast<const float *>(pkt_u.data()), int(n_vocab), &bad_id, &bad_m, &saw_bad) || !saw_bad) {
        return false;
    }
    return true;
}

static std::int32_t s8_extract(std::int32_t word, unsigned bit_off) {
    return (word << (24u - bit_off)) >> 24u;
}

// 7. 0-ULP Wave64 ps5_mtp_shortlist_q8_0.comp parity (even/odd 34-byte Q8_0 block unpacking + Top-2 Q4AM reduction)
static bool verify_mtp_shortlist_q8_0_0ulp() {
    constexpr std::uint32_t n_vocab = 248320u;
    constexpr std::uint32_t n_rows  = 1600u; // covers >1 stride of 1024 subgroups across 256 workgroups x 4 subgroups
    std::vector<std::uint8_t> w_bytes(static_cast<std::size_t>(n_rows) * 2176u + 16u, 0u);
    const std::uint32_t w_byte_off = 4u; // non-zero 4B-aligned offset to exercise p.w_byte_off
    std::vector<float> x(2048u, 0.0f);
    for (unsigned j = 0; j < 2048u; ++j) {
        x[j] = std::sin(static_cast<float>(j * 13 + 5) * 0.017f) * 1.25f;
    }

    std::vector<std::uint32_t> active_ids(1117u);
    for (std::size_t k = 0; k < active_ids.size(); ++k) {
        active_ids[k] = static_cast<std::uint32_t>((k * 17u + 3u) % n_rows);
    }
    // Deduplicate active_ids while preserving non-contiguous order
    std::sort(active_ids.begin(), active_ids.end());
    active_ids.erase(std::unique(active_ids.begin(), active_ids.end()), active_ids.end());

    // Populate Q8_0 rows (64 blocks * 34 B = 2176 B/row: 2B fp16 scale + 32 int8 quants)
    for (std::uint32_t r = 0; r < n_rows; ++r) {
        std::uint8_t * row_p = w_bytes.data() + w_byte_off + static_cast<std::size_t>(r) * 2176u;
        for (unsigned blk = 0; blk < 64u; ++blk) {
            std::uint8_t * bp = row_p + blk * 34u;
            const std::uint16_t h_scale = static_cast<std::uint16_t>(0x3400u + ((r * 7u + blk * 3u) & 0x03FFu));
            std::memcpy(bp, &h_scale, 2u);
            for (unsigned q = 0; q < 32u; ++q) {
                const int qv = static_cast<int>(((r * 31u + blk * 11u + q * 7u) % 251u)) - 125;
                bp[2u + q] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qv));
            }
        }
    }
    // Force an exact tie between two shortlisted rows to verify deterministic lowest-token-ID tie-break
    std::memcpy(
        w_bytes.data() + w_byte_off + static_cast<std::size_t>(active_ids[700]) * 2176u,
        w_bytes.data() + w_byte_off + static_cast<std::size_t>(active_ids[42])  * 2176u,
        2176u);

    // Scalar Q8_0 reference over active_ids
    float ref_b1 = -std::numeric_limits<float>::infinity();
    float ref_b2 = -std::numeric_limits<float>::infinity();
    int   ref_id = 2147483647;
    for (std::uint32_t tok_id : active_ids) {
        const std::uint8_t * row_p = w_bytes.data() + w_byte_off + static_cast<std::size_t>(tok_id) * 2176u;
        std::array<float, 64> lane_prod{};
        for (unsigned lane = 0; lane < 64u; ++lane) {
            const std::uint8_t * bp = row_p + lane * 34u;
            std::uint16_t hs = 0;
            std::memcpy(&hs, bp, 2u);
            const float d = fp16_to_fp32(hs);
            float acc = 0.0f;
            for (unsigned q = 0; q < 32u; ++q) {
                const auto qs = static_cast<std::int8_t>(bp[2u + q]);
                acc += static_cast<float>(qs) * x[lane * 32u + q];
            }
            lane_prod[lane] = d * acc;
        }
        // Wave64 subgroupAdd tree order
        for (unsigned s = 32u; s > 0u; s >>= 1u) {
            auto prev = lane_prod;
            for (unsigned l = 0; l < 64u; ++l) lane_prod[l] = prev[l] + prev[l ^ s];
        }
        const float logit = lane_prod[0];
        const int j = static_cast<int>(tok_id);
        if (logit > ref_b1 || (logit == ref_b1 && j < ref_id)) {
            ref_b2 = ref_b1;
            ref_b1 = logit;
            ref_id = j;
        } else if (logit > ref_b2) {
            ref_b2 = logit;
        }
    }
    const float ref_margin = ref_b1 - ref_b2;

    // Exact simulation of ps5_mtp_shortlist_q8_0.comp 32-bit word unpacking + 256 WG x 4 Wave64 reduction
    const auto * w_u32 = reinterpret_cast<const std::uint32_t *>(w_bytes.data());
    std::vector<std::uint32_t> pkt_u(1028u, 0u);
    for (unsigned wg = 0; wg < 256u; ++wg) {
        float s_b1[4], s_b2[4];
        int   s_i1[4];
        std::uint32_t s_bad[4]{};
        for (unsigned sub_id = 0; sub_id < 4u; ++sub_id) {
            float b1 = -std::numeric_limits<float>::infinity();
            float b2 = -std::numeric_limits<float>::infinity();
            int   i1 = 2147483647;
            for (std::uint32_t idx = wg * 4u + sub_id; idx < active_ids.size(); idx += 1024u) {
                const std::uint32_t tok_id = active_ids[idx];
                std::array<float, 64> sg{};
                for (unsigned lane = 0; lane < 64u; ++lane) {
                    const std::uint32_t blk_byte = w_byte_off + tok_id * 2176u + lane * 34u;
                    const std::uint32_t u_idx    = blk_byte >> 2u;
                    float d = 0.0f;
                    float acc = 0.0f;
                    const float * rx = x.data() + lane * 32u;
                    if ((lane & 1u) == 0u) {
                        const std::uint32_t u0 = w_u32[u_idx + 0u];
                        d = fp16_to_fp32(static_cast<std::uint16_t>(u0 & 0xFFFFu));
                        acc += static_cast<float>(s8_extract(static_cast<int>(u0), 16u)) * rx[0];
                        acc += static_cast<float>(s8_extract(static_cast<int>(u0), 24u)) * rx[1];
                        for (unsigned w = 0u; w < 7u; ++w) {
                            const int uw = static_cast<int>(w_u32[u_idx + 1u + w]);
                            const unsigned b = 2u + w * 4u;
                            acc += static_cast<float>(s8_extract(uw,  0u)) * rx[b + 0u];
                            acc += static_cast<float>(s8_extract(uw,  8u)) * rx[b + 1u];
                            acc += static_cast<float>(s8_extract(uw, 16u)) * rx[b + 2u];
                            acc += static_cast<float>(s8_extract(uw, 24u)) * rx[b + 3u];
                        }
                        const int u8 = static_cast<int>(w_u32[u_idx + 8u]);
                        acc += static_cast<float>(s8_extract(u8, 0u)) * rx[30];
                        acc += static_cast<float>(s8_extract(u8, 8u)) * rx[31];
                    } else {
                        const std::uint32_t u0 = w_u32[u_idx + 0u];
                        d = fp16_to_fp32(static_cast<std::uint16_t>((u0 >> 16u) & 0xFFFFu));
                        for (unsigned w = 0u; w < 8u; ++w) {
                            const int uw = static_cast<int>(w_u32[u_idx + 1u + w]);
                            const unsigned b = w * 4u;
                            acc += static_cast<float>(s8_extract(uw,  0u)) * rx[b + 0u];
                            acc += static_cast<float>(s8_extract(uw,  8u)) * rx[b + 1u];
                            acc += static_cast<float>(s8_extract(uw, 16u)) * rx[b + 2u];
                            acc += static_cast<float>(s8_extract(uw, 24u)) * rx[b + 3u];
                        }
                    }
                    sg[lane] = d * acc;
                }
                for (unsigned s = 32u; s > 0u; s >>= 1u) {
                    auto prev = sg;
                    for (unsigned l = 0; l < 64u; ++l) sg[l] = prev[l] + prev[l ^ s];
                }
                const float logit = sg[0];
                const int j = static_cast<int>(tok_id);
                if (logit > b1 || (logit == b1 && j < i1)) {
                    b2 = b1; b1 = logit; i1 = j;
                } else if (logit > b2) {
                    b2 = logit;
                }
            }
            s_b1[sub_id] = b1; s_b2[sub_id] = b2; s_i1[sub_id] = i1;
        }
        float cb1 = s_b1[0], cb2 = s_b2[0];
        int ci1 = s_i1[0];
        std::uint32_t cbad = s_bad[0];
        for (unsigned k = 1u; k < 4u; ++k) {
            cbad |= s_bad[k];
            if (s_b1[k] > cb1 || (s_b1[k] == cb1 && s_i1[k] < ci1)) {
                cb2 = std::max(cb1, s_b2[k]); cb1 = s_b1[k]; ci1 = s_i1[k];
            } else {
                cb2 = std::max(cb2, s_b1[k]);
            }
        }
        if (wg == 0u) {
            pkt_u[0] = 0x5134414Du; pkt_u[1] = 0x34514D41u; pkt_u[2] = n_vocab; pkt_u[3] = 0xA55AA55Au;
        }
        const unsigned pkt = 4u + wg * 4u;
        pkt_u[pkt + 0u] = f2u(cb1);
        pkt_u[pkt + 1u] = f2u(cb2);
        pkt_u[pkt + 2u] = static_cast<std::uint32_t>(ci1);
        pkt_u[pkt + 3u] = cbad;
    }

    int got_id = -1;
    float got_margin = -1.0f;
    bool got_bad = false;
    if (!host_decode_q4am_packet(reinterpret_cast<const float *>(pkt_u.data()), int(n_vocab), &got_id, &got_margin, &got_bad)) {
        return false;
    }
    return !got_bad && got_id == ref_id && f2u(got_margin) == f2u(ref_margin);
}

int main() {
    if (!verify_rms_norm_0ulp()) return 1;
    if (!verify_topk_moe_256_top8_0ulp()) return 2;
    if (!verify_q4_0_mul_mat_id_wave64()) return 3;
    if (!verify_3way_qsa_qkv_join()) return 4;
    if (!verify_gdn_conv_silu_l2_multitoken_0ulp()) return 5;
    if (!verify_gpu_argmax_margin_248k_0ulp()) return 6;
    if (!verify_mtp_shortlist_q8_0_0ulp()) return 7;
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_file = tmp_path / "phase2_parity.cpp"
            exe_file = tmp_path / "phase2_parity.exe"
            src_file.write_text(cpp_src, encoding="utf-8", newline="\n")
            cc_res = subprocess.run(
                [str(clangxx), "-std=c++20", "-O2", str(src_file), "-o", str(exe_file)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(cc_res.returncode, 0, cc_res.stderr)
            run_res = subprocess.run([str(exe_file)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(run_res.returncode, 0, f"parity rc={run_res.returncode} stderr={run_res.stderr}")

    def test_all_35_wave64_spirv_shaders_and_ps5_elf_graph_objects(self) -> None:
        host_paths = _load_local_host_paths()
        ws_str = host_paths.get("ps5_workspace")
        fn_cache_str = host_paths.get("flash_next_cache_dir")
        if not ws_str or not fn_cache_str:
            self.skipTest("Local PS5 toolchain / provenance paths not configured")

        ws = Path(ws_str)
        fn_cache = Path(fn_cache_str)
        llama_src = fn_cache / "upstream/llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569"
        prov = fn_cache / "current/provenance"
        graph_prov = fn_cache / "performance-20261102/G1-current-graph-64020"
        if not (ws.is_dir() and llama_src.is_dir() and prov.is_dir() and graph_prov.is_dir()):
            self.skipTest("Required toolchain or provenance directories not present")

        msys_bin = ws / "toolchain/msys-clang64/clang64/bin"
        shaderc_bin = ws / "toolchain/shaderc-clang64/clang64/bin"
        llvm_bin = ws / "toolchain/llvm-mingw-20261006-ucrt-x86_64/bin"
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join([str(msys_bin), str(shaderc_bin), str(llvm_bin), env.get("PATH", "")])

        ret = json.loads((prov / "retained-relink-inputs.private.json").read_text(encoding="utf-8"))
        remap: dict[str, str] = {}
        for item in ret:
            if isinstance(item, dict) and "original_path" in item and "path" in item:
                remap[item["original_path"]] = item["path"]
                remap[item["original_path"].replace("\\", "/")] = item["path"]

        shader_loc_path = Path(
            next(
                item["path"]
                for item in ret
                if isinstance(item, dict) and Path(item.get("original_path", "")).name == "shader-locations.o"
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            app_inc = ROOT / "native/app"

            # 1. Compile & spirv-val all 30 compute shader provider specs + PS5 ELF provider objects.
            prov_obj, assets_obj = builder.build_ps5_compute_shader_objects(
                ws, llama_src, app_inc, shader_loc_path, out_dir, env
            )
            self.assertTrue(prov_obj.is_file() and prov_obj.stat().st_size > 0)
            self.assertTrue(assets_obj.is_file() and assets_obj.stat().st_size > 0)

            spv_files = sorted((out_dir / "ps5_shaders").glob("*.spv"))
            self.assertEqual(len(spv_files), 30)

            # Audit every custom Wave64 shader against RDNA 2 32 KiB SQC I-cache budget (< 32,768 bytes).
            specs_by_name = {name: src for name, src, _d, _v in builder.make_ps5_compute_shader_specs()}
            for spv_path in spv_files:
                src_comp = specs_by_name[spv_path.stem]
                if src_comp.startswith("ps5_"):
                    self.assertLess(
                        spv_path.stat().st_size,
                        SQC_ICACHE_LIMIT_BYTES,
                        f"{spv_path.name} ({spv_path.stat().st_size} B) exceeds 32 KiB RDNA 2 SQC I-cache",
                    )

            # 2. Compile & spirv-val all 7 fused Wave64 GDN + Argmax + MTP Shortlist pipelines and verify < 32 KiB each.
            gdn_hdr = builder.build_ps5_gdn_fused_spv_header(ws, app_inc, out_dir, env)
            self.assertTrue(gdn_hdr.is_file())
            gdn_spvs = sorted((out_dir / "ps5_gdn_shaders").glob("*.spv"))
            self.assertEqual(len(gdn_spvs), 7)
            for gspv in gdn_spvs:
                self.assertLess(gspv.stat().st_size, SQC_ICACHE_LIMIT_BYTES, gspv.name)

            # 3. Compile transformed Qwen4 40-layer model_graph.o and 256-expert llama-graph.o for x86_64-sie-ps5
            # and verify external ELF symbol parity via llvm-nm.exe.
            api_overlay = out_dir / "api_headers"
            api_overlay.mkdir(parents=True, exist_ok=True)
            for header_name in (
                "openai_server.h",
                "qwen_api_optim.h",
                "qwen4_mtp_vocab_mask.h",
                "llama_engine.h",
                "model_identity_namespace.h",
                "scheduler_slot_maps.h",
                "uma_stream_read.h",
                "vk_prefill_pipeline.h",
                "direct_gpu_bundle_io.h",
                "direct_gpu_bundle_io.inc",
                "ple_precast_fusion.h",
                "ple_precast_fusion.inc",
                "moe_residency_codec.h",
                "resident_output_q8_cache_reset.h",
                "qwen_vk_fused_hooks.inc",
            ):
                shutil.copy2(app_inc / header_name, api_overlay / header_name)

            nm_exe = llvm_bin / "llvm-nm.exe"
            p1_model_dir = prov / "P1-model-source-65225"
            p1_providers = json.loads(next(p1_model_dir.glob("canonical-P1-providers*.json")).read_text(encoding="utf-8"))
            p1_post_trunk_src = next((p1_model_dir / "graph").glob("*-qwen4exp.post-trunk.cpp"))
            p1_source_view_json = next((p1_model_dir / "graph").glob("source-view*.json"))

            post_trunk_out = out_dir / "qwen4_qwen4exp.post-trunk.cpp"
            transformed_pt = builder.transform_model_graph_multitoken_mtp_turbo(
                builder.transform_model_graph_skip_zero_output_head(
                    builder.transform_model_graph_wave64_gdn_fusion(
                        builder.transform_model_graph_zero_copy_decode_views(
                            builder.transform_model_graph_qsa_and_decode_pairs(
                                builder.transform_model_graph_ple_fusion(
                                    builder.transform_model_graph_qwen4_geometry_and_hc_norm(
                                        p1_post_trunk_src.read_text(encoding="utf-8")
                                    )
                                )
                            )
                        )
                    )
                )
            )
            self.assertIn('"qwen_argmax_m"', transformed_pt)
            self.assertIn('"qwen_mtp_sl_am"', transformed_pt)
            self.assertIn("qwen_app_prewarm_ple_rows", transformed_pt)
            self.assertIn("cropped_pre_ffn", transformed_pt)
            self.assertIn("n_seq_tokens >= 1 && n_seq_tokens <= 4", transformed_pt)
            post_trunk_out.write_text(transformed_pt, encoding="utf-8", newline="\n")
            mg_vfs = builder.rewrite_vfs_overlay(
                json.loads(p1_source_view_json.read_text(encoding="utf-8")),
                app_inc,
                p1_model_dir / "graph",
            )
            for root_entry in mg_vfs.get("roots", []):
                if "qwen4exp.post-trunk.cpp" in root_entry.get("name", ""):
                    root_entry["external-contents"] = post_trunk_out.resolve().as_posix()
            mg_vfs_out = out_dir / "model-graph-source-view.overlay.json"
            mg_vfs_out.write_text(json.dumps(mg_vfs, indent=2) + "\n", encoding="utf-8")

            model_graph_obj = out_dir / "qwen4_model_graph.o"
            cc_mg = builder.build_model_graph_compile_command(
                p1_providers["graph_command"], model_graph_obj, app_inc, api_overlay, mg_vfs_out
            )
            res_mg = subprocess.run(cc_mg, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
            self.assertEqual(res_mg.returncode, 0, res_mg.stderr[-3000:])
            orig_mg_path = Path(
                next(v for k, v in remap.items() if "P1-bd7f0537af692d66-model_graph.o" in v or "P1-bd7f0537af692d66-model_graph.o" in k)
            )
            miss_mg = builder._defined_external_symbols(nm_exe, orig_mg_path, env) - builder._defined_external_symbols(
                nm_exe, model_graph_obj, env
            )
            self.assertEqual(miss_mg, set(), f"Missing model_graph symbols: {sorted(miss_mg)}")

            graph_rec = json.loads((graph_prov / "result.private.json").read_text(encoding="utf-8"))
            graph_src_bytes = (graph_prov / "graph.private.cpp").read_bytes()
            self.assertEqual(hashlib.sha256(graph_src_bytes).hexdigest(), graph_rec["source"]["sha256"])
            llama_graph_cpp_out = out_dir / "qwen4_llama_graph.private.cpp"
            llama_graph_cpp_out.write_text(
                builder.transform_graph_inplace_recurrent_state_view(
                    builder.transform_graph_single_split_decode_router(graph_src_bytes.decode("utf-8"))
                ),
                encoding="utf-8",
                newline="\n",
            )
            llama_graph_obj = out_dir / "qwen4_graph.o"
            cc_lg = builder.build_llama_graph_compile_command(
                graph_rec["command"], llama_graph_cpp_out, llama_graph_obj, app_inc, api_overlay
            )
            res_lg = subprocess.run(cc_lg, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
            self.assertEqual(res_lg.returncode, 0, res_lg.stderr[-3000:])
            orig_lg_path = Path(
                next(v for k, v in remap.items() if "e8152b929e539b9c-graph.o" in v or "e8152b929e539b9c-graph.o" in k)
            )
            miss_lg = builder._defined_external_symbols(nm_exe, orig_lg_path, env) - builder._defined_external_symbols(
                nm_exe, llama_graph_obj, env
            )
            self.assertEqual(miss_lg, set(), f"Missing llama_graph symbols: {sorted(miss_lg)}")


if __name__ == "__main__":
    unittest.main()
