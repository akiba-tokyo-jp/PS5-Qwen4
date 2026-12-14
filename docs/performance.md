# Performance and validation

The underlying model and driver baseline is **R1 + P1**, extended in the
maintained headless OpenAI-compatible HTTP/SSE server (`PPSA99191`,
`qwen3.8-flash-next`, `n_ctx = 2048`) to **`qw1_qw3_ub256_wave64_gdn_conv_l2`**
(`1a_turn_end_multislot` + `2a_light_stage_sync` +
`2b_all_hit_layer_fastpath` + `4c_request_scoped_gpu_boundary` +
`r3b_prefill_pipelined_vk` + `n2b_qd8_zero_copy_gpu_direct_preadv` +
`n4b_ple_precast_and_joined_kv_fusion` + `d1b_radv_mid_split_gl2_retention` +
`d3b2_radv_non_gfx_compute_cb_db_and_gl2_elision` +
`d2_profile_isolated_persistent_shader_cache` +
`s1b_ps5_q80_vec_and_matmul_id_active_col_cull` +
`m2a_uma_stream_load_zero_submit_moe_sync` +
`m2b2_zero_split_exact_gpu_router` +
`p3_p4b_ssd_prefix_and_hot_moe_prewarm` +
`c2_c6_wave64_router_qsa_pairs_primary_preadv` +
`g1_g4_inplace_rs_and_zero_copy_views` +
`a2_a3_persistent_desc_spinkick_moe3968` +
`f1_f2_f4_wave64_fusion_ub128_async_uma64m` +
`qw1_qw3_ub256_wave64_gdn_conv_l2`). Results come from bounded native validation and
17-case HTTP cohorts on one PS5, not general answer-quality, >2048-context or
sustained-service qualification.

## Metric and conditions

Decode rate is `(generated_tokens - 1) * 1000 / decode_ms`. The first generated
token is associated with prefill/TTFT and excluded from the decode numerator.
Prefill, TTFT, whole-request time and end-to-end throughput are separate metrics.
Build, deployment and result-transport time are not inference speed.

| Condition | Meaning |
| --- | --- |
| Cold | First request with an empty application expert cache |
| Retained | Expert weights remain cached; request/KV state is reset |
| Exact-prefix | The same prefix reuses explicitly qualified request state |

Cold does not mean a rebooted console or guaranteed empty OS file cache.
Cached files, expert weights and reusable request state are different conditions.
S1's third condition was retained2, not exact-prefix.

## Completed matched comparisons

| Change | Condition | Control tok/s | Candidate tok/s | Change |
| --- | --- | ---: | ---: | ---: |
| R1: completed-stage synchronization | Cold | 10.075792 | 10.214440 | +1.376% |
| R1 | Retained | 11.952293 | 12.142559 | +1.592% |
| R1 | Exact-prefix | 13.031378 | 13.255748 | +1.722% |
| P1: cold-prefill output refinement over R1 | Cold | 10.162065 | 10.436816 | +2.704% |
| P1 | Retained | 12.094066 | 12.172570 | +0.649% |
| P1 | Exact-prefix | 13.264824 | 13.217511 | -0.357% |

Each change has its own matched control. Multiplying their percentages would
invent an unmeasured cumulative comparison. P1 establishes no exact-prefix gain.
These `R1 + P1` pre-server engine baseline figures (`10.437 / 12.173 / 13.218 tok/s`
for cold / retained / exact-prefix) are preserved here as historical context for
the standalone OpenAI HTTP/SSE server campaigns below.

The [complete report](native-performance-comparisons-20261102.md) and
[JSON evidence](native-performance-comparisons-20261102.json) preserve cohort
identity, inputs, controls, numerical checks and ordinary restoration.

## Numerical and quality limits

R1 matches all 69 ordered full-vocabulary F32 rows, actual routes, tokens and
output bytes against its reference. P1 matches 68 of 69 rows; the first cold row
differs, with maximum absolute logit difference `0.1812725067138672`. Its
observed tokens and ordered routes match.

Finite outputs, identical greedy tokens or a counting-task pass do not prove
unchanged broad reasoning quality. A check against the same quantized model
also does not establish original-BF16 equivalence. Precision, routing, reduction
order and output-selection changes must be disclosed.

## Other completed candidates

| Family | Disposition |
| --- | --- |
| G1: GPU ranking/sort | Not adopted after tested refinements |
| Q1: shared-weight quantization | Not adopted |
| Q2: Up / Gate-Up IQ2 | Original and minimum-stream model profiles slower than recorded P1 in all three conditions |
| Q3: Down IQ2 | Full-plane, source-prefix and minimum-stream profiles slower than recorded P1 in all three conditions |
| I1: source prefetch | Not adopted after distinct refinements |
| S1: speculative/MTP execution | Not adopted; its second retained request is not exact-prefix |

See [source/stream follow-ups](source-capacity-and-stream-followups-20261104.md).
Component correctness is not a whole-model speedup. Single negative screens
are identified as screens, not ABBA means. No tested rejection proves every
future improvement impossible.

## Strata: historical single-session record and later HTTP evaluation

ST1/ST2 have no eligible existing Q8_1 activation-conversion path under the
selected arithmetic policy. In the 2026-11-05 single-request session, both ST3
cache-wait refinements passed native numerical/route equivalence (`group` first
timing run `10.446024 / 12.258107 / 13.373284 tok/s` vs first control
`10.401232 / 12.199695 / 13.349245 tok/s`, ordered cold / retained /
exact-prefix), before transport was lost while collecting that candidate's
ordinary-close receipt; see
[interrupted validation](strata-validation-20261105.md).

Both ST3 variants (`3b_st3_readback` and `3b_st3_group`) were subsequently
evaluated end-to-end on dedicated Title `PPSA99191` in the December 2026 OpenAI
API server campaign below, where both proved neutral against `2_prefix_reuse`
and were not adopted.

## OpenAI API server optimization comparison (2026-12)

On dedicated PS5 Title `PPSA99191` (`qwen3.8-flash-next`, `n_ctx = 2048`, 32
generated greedy tokens per request), nine native server arms were benchmarked
end-to-end over HTTP (`/v1/chat/completions`):

| Arm | `R0_cold` (p=67) wall / tok/s | `R3_long_retained` (p=246) prefill / wall | `R4_long_exact` (p=246) prefill / wall / tok/s | `R5_long_shared_prefix` (p=241, 192 reused) prefill / wall / tok/s | Disposition |
| --- | ---: | ---: | ---: | ---: | --- |
| `0_baseline` | 9,925.1 ms / 8.923 | 15,018.0 ms / 18,122.4 ms | 13,570.9 ms / 16,042.1 ms / 12.715 | 13,496.5 ms / 16,516.0 ms / 10.389 | Reference |
| `1_cache_retention` | 9,906.1 ms / 9.095 | 14,176.6 ms / 17,279.7 ms | 13,555.9 ms / 16,023.0 ms / 12.705 | 13,427.0 ms / 16,431.0 ms / 10.435 | Adopted (Stage 1) |
| `2_prefix_reuse` | 10,092.9 ms / 9.100 | 14,090.4 ms / 17,162.6 ms | **32.8 ms / 2,091.6 ms / 15.209** | **2,724.6 ms / 5,683.1 ms / 10.583** | **Adopted (Stage 2)** |
| `3a_short_tile_1or2` | 9,971.7 ms / 9.107 | 14,809.8 ms / 17,883.3 ms | 32.8 ms / 2,089.7 ms / 15.281 | 2,729.3 ms / 5,917.0 ms / 10.455 | Rejected (long prefill/wall regression) |
| `3a_short_tile_1row` | 10,064.7 ms / 9.108 | 14,116.6 ms / 17,203.0 ms | 33.5 ms / 2,094.3 ms / 15.183 | 2,714.4 ms / 5,664.0 ms / 10.600 | Rejected (neutral vs Stage 2) |
| `3b_st3_readback` | 9,978.2 ms / 9.106 | 14,135.4 ms / 17,214.7 ms | 33.5 ms / 2,088.2 ms / 15.232 | 2,714.4 ms / 5,674.8 ms / 10.591 | Rejected (neutral vs Stage 2) |
| `3b_st3_group` | 9,962.7 ms / 9.106 | 14,097.9 ms / 17,164.5 ms | 32.8 ms / 2,097.3 ms / 15.221 | 2,721.4 ms / 5,686.3 ms / 10.600 | Rejected (neutral vs Stage 2) |
| `3c_short_tile_all7_1or2` | 9,996.9 ms / 9.097 | 15,099.3 ms / 18,240.8 ms | 33.4 ms / 3,095.2 ms / 15.283 | 2,701.5 ms / 5,636.0 ms / 10.646 | Rejected (R3/R4 wall regression) |
| `3c_short_tile_all7_1row` | 9,998.2 ms / 9.116 | 14,140.1 ms / 17,232.3 ms | 32.8 ms / 2,098.4 ms / 15.212 | 2,742.2 ms / 6,137.8 ms / 10.593 | Rejected (R5 wall regression) |

All candidate arms (`2_prefix_reuse` through `3c_short_tile_all7_1row`)
produced byte-identical greedy token outputs (`eq = True`) across all six
cases (`R0_cold`, `R1_retained`, `R2_exact_short` at 44->32.1 ms prefill,
`R3_long_retained`, `R4_long_exact`, `R5_long_shared_prefix`). Only Stages 1
and 2 (`2_prefix_reuse`) were retained from that nine-arm screen.

### Multi-slot turn-end checkpoint, lightweight stage-sync, all-hit layer fast-path, request-scoped GPU boundary, prefill-pipelined Vulkan, QD=8 zero-copy `preadv` and PLE fusion extensions (2026-12-12)

Against the merged `2_prefix_reuse` baseline (`0_baseline` in this follow-up
campaign), a 17-request HTTP benchmark covering single-turn regimes (6 cases),
interleaved 2-session multi-turn dialogue (6 cases, 48 tokens/turn) and
761-token long-prefill shock + decode recovery (5 cases) evaluated Stage 1,
Stage 2, Stage 3, Stage 4, Phase R and Phase N (zero-copy NVMe->GPU DMA, routing
and PLE fusion) extensions:

| Arm | Exact greedy parity | Single-turn mean / warm-exact decode | Multi-turn follow-up prefill / mean decode | Long-prefill shock (761 tok) rate / upload | Recovery decode (`LP3` / `LP4`) | Suite total | Disposition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `0_baseline` (`2_prefix_reuse`) | Reference (17/17) | 11.982 / 13.830 tok/s | 43,810.9 ms / 10.987 tok/s | 19.05 tok/s / 50,302.5 MB | 10.841 / 11.595 tok/s | 183,169.0 ms | Control |
| `1a_turn_end_multislot` | **17 / 17** | 12.004 / 13.876 tok/s | **24,334.0 ms** / 11.010 tok/s | 19.00 tok/s / 50,394.6 MB | 10.858 / 11.725 tok/s | 162,695.3 ms | Adopted (Stage 1A) |
| `1b_decode_expert_freeze` | 8 / 17 (5/5 Cohort C) | 12.491 / 14.879 tok/s | 15,349.4 ms / 11.277 tok/s | 15.64 tok/s / 66,536.5 MB | 10.914 / 11.858 tok/s | 172,752.6 ms | Rejected |
| `2a_light_stage_sync` | **17 / 17** | 13.277 / 15.531 tok/s | 24,238.9 ms / 12.111 tok/s | 19.06 tok/s / 50,394.6 MB | 11.917 / 12.850 tok/s | 158,106.0 ms | Adopted (Stage 2A) |
| `2a2_direct_greedy_sampler` | 17 / 17 | 13.309 / 15.605 tok/s | 24,313.8 ms / 12.070 tok/s | 19.02 tok/s / 50,394.6 MB | 11.913 / 12.822 tok/s | 158,005.4 ms | Rejected (neutral) |
| `2b_all_hit_layer_fastpath` | **17 / 17** | 13.383 / 15.692 tok/s | 24,278.4 ms / 12.117 tok/s | 19.05 tok/s / 50,394.6 MB | 11.865 / 12.875 tok/s | 157,679.6 ms | Adopted (Stage 2B) |
| `3a_relative_pread_prefetch` | 17 / 17 | 13.296 / 15.613 tok/s | 24,345.2 ms / 12.084 tok/s | 18.95 tok/s / 50,394.6 MB | 11.894 / 12.847 tok/s | 158,308.7 ms | Rejected |
| `3b_cache_only_speculative` | 11 / 17 | 13.542 / 16.081 tok/s | 24,452.3 ms / 12.005 tok/s | 19.08 tok/s / 50,285.6 MB | 11.576 / 12.607 tok/s | 159,267.0 ms | Rejected |
| `3c_zero_output_mid_prefill` | 17 / 17 | 13.334 / 15.618 tok/s | 24,236.2 ms / 12.119 tok/s | 19.02 tok/s / 50,394.6 MB | 11.935 / 12.853 tok/s | 157,713.5 ms | Rejected (neutral) |
| `4a_canonical_chain_multiturn` | 14 / 17 | 13.353 / 15.668 tok/s | 15,786.2 ms / 12.377 tok/s | 18.99 tok/s / 50,635.8 MB | 11.993 / 12.693 tok/s | 147,212.7 ms | Rejected |
| `4b_moe_copy_hotpath` | 17 / 17 | 13.377 / 15.694 tok/s | 24,384.7 ms / 12.106 tok/s | 19.06 tok/s / 50,394.6 MB | 11.944 / 12.937 tok/s | 157,672.7 ms | Rejected (neutral) |
| `4c_request_scoped_gpu_boundary` | **17 / 17** | 15.703 / 18.858 tok/s | 24,031.3 ms / 13.938 tok/s | 19.16 tok/s / 50,394.6 MB | 13.639 / 14.874 tok/s | 150,884.5 ms | Adopted (Stage 4C) |
| `4d_prewarmed_lean_checkpoints` | 17 / 17 | 15.652 / 18.796 tok/s | 24,060.2 ms / 13.876 tok/s | 19.15 tok/s / 50,394.6 MB | 13.630 / 14.887 tok/s | 150,997.2 ms | Rejected (neutral) |
| `4e_avx2_nt_expert_upload` | 17 / 17 | 15.544 / 18.715 tok/s | 24,453.4 ms / 13.712 tok/s | 18.88 tok/s / 50,394.6 MB | 13.431 / 14.678 tok/s | 153,020.3 ms | Rejected |
| `r1a_winsys_wait_and_submit_fastpath` | 17 / 17 | 15.694 / 18.860 tok/s | 24,038.7 ms / 13.878 tok/s | 19.16 tok/s / 50,394.6 MB | 13.569 / 14.910 tok/s | 151,349.0 ms | Rejected (neutral) |
| `r2_compiler_vector_half_recompute` | 17 / 17 | 15.701 / 18.895 tok/s | 24,074.3 ms / 13.906 tok/s | 19.16 tok/s / 50,394.6 MB | 13.616 / 14.986 tok/s | 150,860.6 ms | Rejected (neutral) |
| `r3a_pipelined_vk_submissions` | 17 / 17 | 15.435 / 18.519 tok/s | 23,787.1 ms / 13.737 tok/s | 19.33 tok/s / 50,394.6 MB | 13.454 / 14.750 tok/s | 150,417.9 ms | Superseded by R3B |
| `r3b_prefill_pipelined_vk` | **17 / 17** | 15.686 / 18.875 tok/s | 23,794.7 ms / 13.925 tok/s | 19.30 tok/s / 50,394.6 MB | 13.571 / 14.880 tok/s | 149,883.7 ms | Adopted (Phase R3B) |
| `r4_pigeonhole_kpool_turn_end` | 14 / 17 | 15.623 / 18.726 tok/s | 19,348.4 ms / 14.404 tok/s | 19.29 tok/s / 50,552.8 MB | 13.598 / 14.595 tok/s | 143,534.5 ms | Rejected |
| `n1_fused_cpu_router_single_split` | 4 / 17 | 14.405 / 16.838 tok/s | 23,761.2 ms / 13.169 tok/s | 19.37 tok/s / 50,214.9 MB | 12.772 / 12.213 tok/s | 155,446.5 ms | Rejected |
| `n1b_gpu_residency_rank_single_split` | 0 / 17 | 14.804 / 15.327 tok/s | 17,958.6 ms / 15.187 tok/s | 19.47 tok/s / 49,522.2 MB | 15.539 / 16.626 tok/s | 139,217.1 ms | Rejected |
| `n2a_zero_copy_gpu_direct_preadv` | **17 / 17** | 15.786 / 18.915 tok/s | 19,343.6 ms / 14.082 tok/s | 23.91 tok/s / 50,394.6 MB | 13.796 / 15.077 tok/s | 128,830.9 ms | Superseded by N2B |
| `n2b_qd8_zero_copy_gpu_direct_preadv` | **17 / 17** | 15.792 / 18.879 tok/s | 18,100.6 ms / 14.069 tok/s | 25.59 tok/s / 50,394.6 MB | 13.811 / 15.097 tok/s | 123,125.0 ms | Adopted (Phase N2B) |
| `n2c_qd12_adaptive_zero_copy_preadv` | 17 / 17 | 15.752 / 18.889 tok/s | 18,217.9 ms / 14.033 tok/s | 25.40 tok/s / 50,394.6 MB | 13.721 / 15.032 tok/s | 124,066.3 ms | Superseded by N2B |
| `n3a_confidence_gated_resident_tail_routing` | 17 / 17 | 15.732 / 18.803 tok/s | 18,087.4 ms / 13.993 tok/s | 25.72 tok/s / 50,394.6 MB | 13.741 / 15.050 tok/s | 123,339.1 ms | Rejected (neutral) |
| `n3b_k4_expert_routing_screen` | 0 / 17 | 14.287 / 16.836 tok/s | 13,194.5 ms / 12.324 tok/s | 33.99 tok/s / 31,965.7 MB | 9.818 / 12.322 tok/s | 117,019.5 ms | Rejected |
| `n4a_elide_unused_rs_rollback_copies` | **17 / 17** | 15.867 / 18.987 tok/s | 18,057.3 ms / 14.114 tok/s | 25.71 tok/s / 50,394.6 MB | 13.817 / 15.098 tok/s | 122,717.5 ms | Extended in N4B |
| `n4b_ple_precast_and_joined_kv_fusion` | **17 / 17** | 15.897 / 19.053 tok/s | 18,092.8 ms / 14.131 tok/s | 25.70 tok/s / 50,394.6 MB | 13.828 / 15.173 tok/s | 122,706.4 ms | Adopted (Phase N4B) |
| `d1_radv_light_eop_and_icache` | **17 / 17** | 16.026 / 19.199 tok/s | 18,064.7 ms / 14.296 tok/s | 25.73 tok/s / 50,394.6 MB | 14.039 / 15.337 tok/s | 122,367.6 ms | Extended in D1B |
| `d1b_radv_mid_split_gl2_retention` | **17 / 17** | 16.098 / 19.373 tok/s | 18,058.6 ms / 14.284 tok/s | 25.72 tok/s / 50,394.6 MB | 13.949 / 15.369 tok/s | 122,247.0 ms | Adopted (Phase D1B) |
| `d2_profile_isolated_persistent_shader_cache` (warm, standalone on `N4B`) | **17 / 17** | 16.028 / 19.030 tok/s | 18,083.9 ms / 14.098 tok/s | 25.68 tok/s / 50,394.6 MB | 13.844 / 15.137 tok/s | 121,623.1 ms | Adopted (Phase D2) |
| `d3a_radv_compute_barrier_gl2_retention` | 17 / 17 | 16.099 / 19.333 tok/s | 18,062.1 ms / 14.206 tok/s | 25.71 tok/s / 50,394.6 MB | 13.931 / 15.278 tok/s | 122,305.0 ms | Superseded by D3B2 |
| `d3b2_radv_non_gfx_compute_cb_db_and_gl2_elision` | **17 / 17** | 17.354 / 21.179 tok/s | 17,947.7 ms / 15.188 tok/s | 25.83 tok/s / 50,394.6 MB | 14.815 / 16.335 tok/s | 119,476.8 ms | Adopted (Phase D3B2) |
| `d3c_radv_dedup_compute_l2_prefetch` | 17 / 17 | 17.285 / 21.097 tok/s | 17,981.0 ms / 15.038 tok/s | 25.86 tok/s / 50,394.6 MB | 14.790 / 16.289 tok/s | 119,668.4 ms | Rejected (neutral) |
| `d3b2_d2_cold_populate_shader_cache` (first populate) | **17 / 17** | 17.374 / 21.200 tok/s | 17,929.0 ms / 15.171 tok/s | 25.89 tok/s / 50,394.6 MB | 14.786 / 16.327 tok/s | 119,646.3 ms | Cold-populate pass |
| `d3b2_d2_radv_compute_gl2_and_shader_cache` (warm cache) | **17 / 17** | 17.542 / 21.202 tok/s | 17,910.2 ms / 15.159 tok/s | 25.77 tok/s / 50,394.6 MB | 14.823 / 16.328 tok/s | 118,421.4 ms | Adopted (Combined D1B+D3B2+D2) |
| `s1a_ps5_wave64_moe_q2k_q20_vec_shaders` (warm cache) | 17 / 17 | 17.521 / 21.191 tok/s | 17,953.5 ms / 15.188 tok/s | 25.75 tok/s / 50,394.6 MB | 14.812 / 16.331 tok/s | 118,499.6 ms | Rejected (neutral; DRAM-bound) |
| `s1b_ps5_q80_vec_and_matmul_id_active_col_cull` (warm cache) | **17 / 17** | 17.537 / 21.239 tok/s | 17,662.0 ms / 15.161 tok/s | 26.19 tok/s / 50,394.6 MB | 14.858 / 16.308 tok/s | 117,302.7 ms | Adopted (Stage S1B) |
| `m2a_uma_stream_load_zero_submit_moe_sync` (warm cache) | **17 / 17** | 18.518 / 22.601 tok/s | 17,603.2 ms / 15.919 tok/s | 26.22 tok/s / 50,394.6 MB | 15.539 / 17.125 tok/s | 115,338.1 ms | Extended in M2B2 |
| `m2b_fused_topk_moe_single_split_decode` (warm cache) | 6 / 17 | 20.156 / 24.378 tok/s | 17,614.0 ms / 16.164 tok/s | 25.62 tok/s / 52,915.2 MB | 15.679 / 15.617 tok/s | 115,986.7 ms | Refined in M2B2 (`topk_moe` 1-ULP drift) |
| `m2b2_zero_split_exact_gpu_router` (warm cache) | **17 / 17** | 19.363 / 23.747 tok/s | 17,598.7 ms / 16.488 tok/s | 26.26 tok/s / 50,394.6 MB | 16.074 / 17.866 tok/s | 114,009.3 ms | Adopted (Stage M2B2) |
| `p1_ubatch64` (`prefill_tokens = 64`, warm cache) | 0 / 17 | 18.875 / 22.878 tok/s | 14,678.7 ms / 13.799 tok/s | 29.46 tok/s / 46,786.6 MB | 15.276 / 16.929 tok/s | 105,396.9 ms | Rejected (multi-turn GDN premature EOS) |
| `p1_ubatch128` (`prefill_tokens = 128`, warm cache) | 0 / 17 | 18.698 / 22.648 tok/s | 13,114.2 ms / 11.797 tok/s | 35.32 tok/s / 39,077.4 MB | 15.515 / 17.269 tok/s | 97,173.5 ms | Rejected (`R1->R3` GDN state bleed & premature EOS) |
| `p2_shexp_ssd_overlap` (intra-layer `shexp` + `preadv` overlap) | 17 / 17 | 18.232 / 22.171 tok/s | 18,325.4 ms / 15.704 tok/s | 24.96 tok/s / 50,394.6 MB | 15.322 / 17.078 tok/s | 119,900.3 ms | Rejected (+54.7 us/layer split+fence > `shexp`) |
| `p3_ssd_prefix_store` (sync spill-on-evict screen, cold SSD) | **17 / 17** | 19.349 / 23.768 tok/s | 17,578.3 ms / 16.423 tok/s | 26.25 tok/s / 50,394.6 MB | 15.985 / 17.912 tok/s | 115,318.5 ms | Refined to idle persistence (`120.5x` restart restore) |
| `p4a_slots3968` (3,968-slot monolithic MoE bank expansion) | — | — | — | — | — | `backend_abort` | Rejected (`3,712` = physical Direct extent ceiling) |
| `p4b_slots3712_hot_prewarm` (sequential-LBA `QD=8` startup pre-warm) | **17 / 17** | 19.632 / 23.959 tok/s | 17,518.3 ms / 16.484 tok/s | 26.27 tok/s / 50,316.3 MB | 16.078 / 17.855 tok/s | 112,860.9 ms | Extended in P3+P4B (`R0_cold` prefill `-22.82%`) |
| `p3_p4b_ssd_prefix_and_hot_moe_prewarm` (cold SSD prefix, `ssd_enabled=false`) | **17 / 17** | 19.623 / 24.027 tok/s | 17,570.4 ms / 16.556 tok/s | 26.28 tok/s / 50,234.9 MB | 16.133 / 17.848 tok/s | 113,025.8 ms | Adopted (Cold-SSD-prefix baseline) |
| `p3_p4b_ssd_prefix_and_hot_moe_prewarm` (default warm canonical SSD prefix) | **17 / 17** | 19.642 / 24.090 tok/s | 14,177.9 ms / 16.356 tok/s | 26.32 tok/s / 50,190.3 MB | 16.145 / 17.838 tok/s | 108,577.6 ms | Extended in C2-C6 |
| `c2b_dual_exact_fused_topk_moe` (cold SSD prefix) | **17 / 17** | 20.136 / 24.879 tok/s | 17,561.7 ms / 16.827 tok/s | 26.31 tok/s / 50,234.9 MB | 16.394 / 18.210 tok/s | 112,394.3 ms | Extended in C3 (0-ULP fused router) |
| `c3_qsa_single_sentinel_mask` (cold SSD prefix, on `C2B`) | **17 / 17** | 20.522 / 25.392 tok/s | 17,507.1 ms / 17.038 tok/s | 26.32 tok/s / 50,234.9 MB | 16.565 / 18.458 tok/s | 111,925.4 ms | Extended in C4B (`-144` QSA nodes/step) |
| `c4_resident_pair_joining` (all `n_tokens >= 1`, cold SSD prefix) | 0 / 17 | 20.584 / 25.431 tok/s | 17,501.4 ms / 17.052 tok/s | 26.34 tok/s / 50,198.4 MB | 16.592 / 18.471 tok/s | 111,769.1 ms | Refined in C4B (`shexp` `split_k` drift at `n=32`) |
| `c4b_exact_decode_pair_joining` (`n_tokens == 1`, cold SSD prefix, on `C2B+C3`) | **17 / 17** | 20.601 / 25.407 tok/s | 17,510.2 ms / 17.046 tok/s | 26.32 tok/s / 50,234.9 MB | 16.611 / 18.497 tok/s | 111,817.8 ms | Extended in C5 (144 joined pairs/tok) |
| `c5_ps5_wave64_norm_shaders` (cold SSD prefix, on `C2B+C3+C4B`) | **17 / 17** | 20.662 / 25.569 tok/s | 17,485.8 ms / 17.065 tok/s | 26.33 tok/s / 50,234.9 MB | 16.680 / 18.610 tok/s | 111,590.7 ms | Extended in C6 (18 Wave64 shaders) |
| `c6_direct_io_primary_and_wakeup` (cold SSD prefix, on `C2B..C5`) | **17 / 17** | 20.725 / 25.595 tok/s | 17,083.6 ms / 17.278 tok/s | 26.99 tok/s / 50,234.9 MB | 16.742 / 18.589 tok/s | 109,759.9 ms | Adopted as C2-C6 (`fallback_bundles=0`) |
| `c7a_multiturn_session_checkpoints` (cross-session `turn_end` reuse) | 16 / 17 | 20.719 / 25.580 tok/s | 10,084.2 ms / 17.412 tok/s | 26.96 tok/s / 50,318.2 MB | 16.701 / 18.562 tok/s | 102,709.4 ms | Rejected (`MT5` 1-tok vs 32-tok FP drift) |
| `c7b_exact_multisession_prefill_checkpoints` (cross-session `352` snap) | 16 / 17 | 20.768 / 25.689 tok/s | 12,188.4 ms / 17.365 tok/s | 26.97 tok/s / 50,318.2 MB | 16.729 / 18.604 tok/s | 104,866.5 ms | Rejected (`MT2=236` non-canonical-32 chain) |
| `c7c_true_canonical32_chain` (batch-aware `canonical_32` tiebreak) | 14 / 17 | 20.733 / 25.732 tok/s | 11,244.5 ms / 17.631 tok/s | 26.82 tok/s / 50,634.2 MB | 16.718 / 18.170 tok/s | 101,674.7 ms | Rejected (`0_baseline` `MT2` used `236`) |
| `c1a_macro_batch256_ubatch32` (`n_batch=256, n_ubatch=32`, cold SSD) | 17 / 17 | 20.718 / 25.604 tok/s | 17,113.3 ms / 17.252 tok/s | 26.99 tok/s / 50,327.0 MB | 16.743 / 18.687 tok/s | 109,847.1 ms | Rejected (neutral, `-16.8 MB` Direct RAM) |
| `c1b_unified_ubatch64` (`n_ubatch=64, canon_chunk=64`, cold SSD) | 0 / 17 | 20.142 / 24.815 tok/s | 19,150.9 ms / 17.890 tok/s | 30.29 tok/s / 46,517.8 MB | 16.014 / 17.535 tok/s | 104,675.4 ms | Rejected (early EOS & Cohort B/C regression) |
| `c2_c6_wave64_router_qsa_pairs_primary_preadv` (repo build, cold SSD prefix) | **17 / 17** | **20.741 / 25.632 tok/s** | **17,108.6 ms / 17.217 tok/s** | **26.98 tok/s** / 50,305.5 MB | **16.670 / 18.603 tok/s** | **109,685.2 ms** | Adopted (Cold-SSD-prefix `-3,340.5 ms`) |
| `c2_c6_wave64_router_qsa_pairs_primary_preadv` (repo build, 1st-seed warm SSD) | **17 / 17** | **21.293 / 27.157 tok/s** | **5,130.8 ms / 17.503 tok/s** | **26.60 tok/s** / 51,221.0 MB | **16.960 / 18.285 tok/s** | **80,611.8 ms** | Extended in G1+G4 |
| `d8_zero_prefill_midlayer_flop_splits` (cold SSD prefix, on `C2-C6`) | 17 / 17 | 20.765 / 25.716 tok/s | 17,344.3 ms / 17.231 tok/s | 26.65 tok/s / 50,273.3 MB | 16.696 / 18.691 tok/s | 110,602.1 ms | Rejected (`+349.8 ms` `LP2`; `/40` split hides CPU record) |
| `d9_spillfree_topk_and_wave64_q4_0_vec` (cold SSD prefix, on `C2-C6`) | 17 / 17 | 20.679 / 25.675 tok/s | 17,122.8 ms / 17.161 tok/s | 26.95 tok/s / 50,279.4 MB | 16.729 / 18.597 tok/s | 110,086.5 ms | Rejected (`59,952 B` SPIR-V overflows 32 KiB SQC I-cache) |
| `g1_gdn_inplace_and_conv_tail` (`build_rs` in-place view, cold SSD prefix) | **17 / 17** | 21.326 / 26.572 tok/s | 17,035.7 ms / 17.476 tok/s | 27.03 tok/s / 50,305.5 MB | 17.041 / 19.110 tok/s | 108,891.7 ms | Extended in G1+G4 (`-235 MiB`/tok GDDR6 copies) |
| `g2_qsa_kv_row_list_fa` (`fa_sparse_compact_subgroup`, cold SSD prefix) | 17 / 17 | 20.763 / 25.703 tok/s | 17,128.2 ms / 17.136 tok/s | 26.94 tok/s / 50,291.7 MB | 16.718 / 18.692 tok/s | 109,942.7 ms | Rejected (`fa_mask_opt` 64-tile skip optimal at `n_ctx=2048`) |
| `g3_tiled_transpose_concat` (LDS tiled transpose, cold SSD prefix) | 17 / 17 | 20.649 / 25.620 tok/s | 17,117.3 ms / 17.116 tok/s | 26.96 tok/s / 50,290.2 MB | 16.646 / 18.595 tok/s | 110,219.0 ms | Rejected (4 MiB `GL2` absorbs 1.4 MiB; LDS/barrier cut occupancy) |
| `g4_ple_hc_qsa_zero_copy_fusions` (cold SSD prefix, on `C2-C6`) | **17 / 17** | 20.931 / 26.001 tok/s | 17,094.5 ms / 17.290 tok/s | 26.95 tok/s / 50,297.9 MB | 16.832 / 18.870 tok/s | 109,443.3 ms | Extended in G1+G4 (`-444` decode `CONT` dispatches/tok) |
| `g5_lightning_indexer_1d_lds` (1D flattened LDS, cold SSD prefix) | 17 / 17 | 20.742 / 25.697 tok/s | 17,110.2 ms / 17.056 tok/s | 26.92 tok/s / 50,288.6 MB | 16.710 / 18.706 tok/s | 109,943.7 ms | Rejected (NIR/ACO already constant-folds 2D `ds_read_b64`) |
| `g6_wave64_gdn_kernel` (Wave64 GDN kernel, cold SSD prefix) | 17 / 17 | 20.724 / 25.667 tok/s | 17,144.2 ms / 17.142 tok/s | 27.01 tok/s / 50,268.7 MB | 16.724 / 18.614 tok/s | 110,074.2 ms | Rejected (neutral; GDN is 118 MiB state-bandwidth bound) |
| `r10_neartie_logit_bias_and_commit_skip` (near-tie resident bias, cold SSD) | 17 / 17 | 20.674 / 25.611 tok/s | 17,129.7 ms / 17.242 tok/s | 26.93 tok/s / 50,270.2 MB | 16.680 / 18.625 tok/s | 109,989.9 ms | Excluded (`99.4–99.5%` hit rate leaves `<15` parity-safe swaps) |
| `g1_g4_inplace_rs_and_zero_copy_views` (repo build, cold SSD prefix) | **17 / 17** | **21.537 / 26.845 tok/s** | **17,101.3 ms / 17.677 tok/s** | **26.98 tok/s** / 50,284.0 MB | **17.187 / 19.268 tok/s** | **108,722.1 ms** | **Adopted (Cold-SSD-prefix `-963.2 ms` vs C2-C6)** |
| `g1_g4_inplace_rs_and_zero_copy_views` (repo build, steady-state 12-slot SSD) | **17 / 17** | **22.259–22.273 / 28.657 tok/s** | **3,663.6–3,671.1 ms / 17.950–18.036 tok/s** | **26.79–26.80 tok/s** / 50,665.0 MB | **17.125–17.154 / 18.948–18.958 tok/s** | **86,900.3–87,002.2 ms** | Adopted (Stage G1+G4) |
| `a2_a3_persistent_desc_spinkick_moe3968` (repo build, cold SSD prefix) | **17 / 17** | **22.000 / 27.355 tok/s** | **16,375.0 ms / 18.477 tok/s** | **27.87 tok/s** / 47,339.5 MB | **17.581 / 19.513 tok/s** | **104,950.2 ms** | Adopted (Stage A2+A3 cold-SSD baseline) |
| `a2_a3_persistent_desc_spinkick_moe3968` (repo build, warm SSD prefix) | **17 / 17** | **22.702 / 29.211 tok/s** | **6,459.5 ms / 18.680 tok/s** | **27.83 tok/s** / 47,534.6 MB | **17.588 / 19.280 tok/s** | **86,964.0 ms** | Extended in F1+F2+F4 |
| `f1_wave64_mega_fusion` (mask `0x3fc`, cold SSD prefix, on `A2+A3`) | **17 / 17** | 22.862 / 27.245 tok/s | 16,424.9 ms / 18.897 tok/s | 27.99 tok/s / 47,359.5 MB | 17.918 / 19.972 tok/s | 103,419.5 ms | Extended in F2 (25 Wave64 shaders + 3 GDN fusions) |
| `f2_layer_major_ub128_zero_lmhead` (cold SSD prefix, on `F1`) | **17 / 17** | 22.847 / 28.710 tok/s | **14,457.6 ms** / 18.457 tok/s | **34.85 tok/s** / 37,372.4 MB | 18.126 / 19.689 tok/s | 94,834.3 ms | Extended in F4 (`n_ubatch=128` canonical-32 slicing) |
| `f3_flex_compact_6bank_moe4096` (cold SSD prefix, on `F1+F2`) | 17 / 17 | 23.046 / 28.964 tok/s | 21,286.6 ms / 18.717 tok/s | 34.60 tok/s / 37,679.6 MB | 18.337 / 19.858 tok/s | 101,941.3 ms | Rejected (24+24 SLRU split & `4->3` RAM prefix slots) |
| `f4_two_gear_uma64m_zero_split` (`mode=2`, cold SSD prefix, on `F1+F2`) | **17 / 17** | 22.671 / 28.281 tok/s | 14,485.0 ms / 18.476 tok/s | 34.70 tok/s / 37,377.0 MB | 18.072 / 19.462 tok/s | 94,952.5 ms | Adopted in F1+F2+F4 (`94,666.7 ms` mode-2 screen) |
| `f5_subbundle_qd_spinkick_io` (cold SSD prefix, on `F1+F2+F4`) | 17 / 17 | 22.395 / 28.052 tok/s | 14,500.4 ms / 18.166 tok/s | 34.77 tok/s / 37,374.0 MB | 17.705 / 19.177 tok/s | 95,865.9 ms | Rejected (single-FD vnode lock & 7-core spin contention) |
| `f6_selfspec_w2_ngram` (width-2 self-speculative screen, on `F1+F2+F4`) | 2 / 8 (smoke) | — (`44.16–45.26` 0-miss) | — | — | — | — | Rejected (`N=2` 1–2 ULP drift & `+126.9 ms` `LP1_warm_1`) |
| `f1_f2_f4_wave64_fusion_ub128_async_uma64m` (repo build, cold SSD prefix) | **17 / 17** | **22.537–22.616 / 28.146–28.322 tok/s** | **14,454.0–14,460.3 ms / 18.490–18.568 tok/s** | **34.74–34.79 tok/s** / 37,366.3 MB | **17.826–17.946 / 19.334–19.485 tok/s** | **95,061.6–95,101.9 ms** | Adopted (Cold-SSD-prefix `-9,848.3 to -9,888.7 ms`) |
| `f1_f2_f4_wave64_fusion_ub128_async_uma64m` (repo build, steady-state warm SSD) | **17 / 17** | **22.617 / 28.335 tok/s** | **6,121.1 ms / 18.472 tok/s** | **34.50 tok/s** / 37,736.5 MB | **18.040 / 19.417 tok/s** | **81,911.1 ms** | Extended in QW1+QW3 |
| `drv1_me_acquire_compute_barriers` (ME `PKT3_ACQUIRE_MEM` barrier, cold SSD) | 17 / 17 | 22.589 / 28.198 tok/s | 14,507.6 ms / 18.426 tok/s | 34.67 tok/s / 37,374.0 MB | 17.901 / 19.440 tok/s | 95,242.9 ms | Rejected (neutral, `+140.9 ms / +0.15%`) |
| `drv2_compute_cmdbuf_state_reduction` (compute cmdbuf state elision, cold SSD) | 17 / 17 | 22.610 / 28.257 tok/s | 14,468.2 ms / 18.498 tok/s | 34.72 tok/s / 37,370.9 MB | 17.953 / 19.479 tok/s | 95,085.9 ms | Rejected (neutral, `-16.1 ms / -0.02%`) |
| `qw1_macro_prefill_ub256` (`n_ubatch=256` + 4-tier `562 MiB` Direct pool, cold SSD) | **17 / 17** | 22.671 / 28.288 tok/s | 14,917.2 ms / 18.458 tok/s | **40.06 tok/s** / **29,059.6 MB** | 18.081 / 19.510 tok/s | 94,062.4 ms | Extended with donor relocation in QW1+QW3 |
| `qw2_adaptive_multilayer_warm_decode` (`PKT3_COND_EXEC` warm-gated multi-layer) | 17 / 17 (single-submit) | — | — | — | — | `wait_for_fences_failed` / slower | Rejected (multi-submit fence skip / async overlap loss) |
| `qw3_zero_ulp_gdn_conv_silu_dual_l2` (0-ULP Wave64 GDN conv+SiLU+dual-L2, cold SSD) | **17 / 17** | 22.845 / 28.604 tok/s | 14,435.5 ms / 18.618 tok/s | 34.77 tok/s / 37,370.9 MB | 18.149 / 19.654 tok/s | 94,692.6 ms | Adopted in QW1+QW3 (**41.367 / 38.864 tok/s** 0-miss) |
| `qw4_per_worker_fds_lba_sorted_preadv` (8x69 per-lane FDs + spin-wake, cold SSD) | 17 / 17 | 22.625 / 28.297 tok/s | 14,476.0 ms / 18.477 tok/s | 34.73 tok/s / 37,370.9 MB | 17.916 / 19.486 tok/s | 95,107.7 ms | Rejected (neutral, `+5.7 ms / +0.01%`) |
| `qw1_qw3_ub256_wave64_gdn_conv_l2` (repo build, cold SSD prefix) | **17 / 17** | **22.860 / 28.612 tok/s** | **13,620.8 ms / 18.610 tok/s** | **39.80 tok/s** / **29,059.6 MB** | **18.228 / 19.645 tok/s** | **90,121.0 ms** | **Adopted (Cold-SSD-prefix `-4,980.9 ms / -5.24%` vs F1+F2+F4)** |
| `qw1_qw3_ub256_wave64_gdn_conv_l2` (repo build, steady-state 12-slot warm SSD) | **17 / 17** | **23.581 / 30.428 tok/s** | **4,917.9 ms / 19.336 tok/s** | **102.7 ms exact SSD** (`214.8x`) | **18.135 / 19.951 tok/s** | **53,602.9 ms** | **Adopted (`main` default, `-28,308.2 ms / -34.56%` warm SSD)** |

`1a_turn_end_multislot` expands the PS5 Direct-memory sequence cache to 6 slots
(1 GiB Direct reserve floor, 168 MiB minimum / 16 MiB granularity for >64 MiB
state snapshots), captures canonical 32-token prefill boundaries so cross-session
restores preserve hybrid Gated DeltaNet sub-batch alignment (`MT5` 461-token
prefill **25,702.8 ms -> 12,976.7 ms**, `MT6` 225-token prefill **11,684.8 ms ->
4,962.6 ms**, follow-up reused tokens **524 / 1,344 -> 876 / 1,344**), and
records `kpool`-aligned turn-end snapshots. `1b_decode_expert_freeze` froze up to
56 decode-hot experts per layer (2,688 / 3,712 cache slots), starving 32-token
prefill batches (+8,609 ms long prefill, +16.14 GB SSD upload) for negligible
recovery gain over existing two-touch probation (which already retained 101.14%
of pre-shock decode rate) while also using a pre-canonical-32 snapshot overlay
that drifted across session switches. Building on `1a_turn_end_multislot`,
`2a_light_stage_sync` omits the validation-only per-token stage observer
(journal `write`/`fsync` and boundary-memory probes) in steady-state API
serving while preserving startup/lifecycle stage reporting, lifting decode
throughput by ~10-12%. `2a2_direct_greedy_sampler` wrapped `llama_sampler_sample`
with a zero-allocation 1-pass F32 CPU greedy scan and preserved 17/17 parity,
but remained neutral within measurement noise (-0.06% overall; multi-turn mean
12.111 -> 12.070 tok/s). Building directly on `2a_light_stage_sync`,
`2b_all_hit_layer_fastpath` adds an atomic lock-free bypass in
`completed_expert_routes.cpp` when route capture is inactive (eliminating 98
mutex lock/unlock pairs per token across 48 MoE layers) and skips MoE
miss-delivery scaffolding plus 512-entry `SchedulerSlotMaps` validation/memcmp
when `fills.empty()` (`SchedulerSlotMaps::try_skip_unchanged`), improving all
six single-turn decode regimes (`R0` `9.889 -> 9.937`, `R1` `12.051 -> 12.105`,
`R2` `17.569 -> 17.668`, `R3` `11.131 -> 11.182`, `R4` `17.628 -> 17.693`, `R5`
`11.397 -> 11.716 tok/s`; warm/exact mean `+1.04%`) with **17/17** exact greedy
parity. Three Stage 3 candidates and two pre-4C Stage 4 candidates were also
tested and excluded: `3a_relative_pread_prefetch` speculatively queued same-rank
next-layer expert offsets onto a background `pread` worker (51 predictions and
0 hits across 138,770 SSD reads, **+629.1 ms** suite regression);
`3b_cache_only_speculative` ran cost-gated cache-resident n-gram draft tokens
through compact-rollback width-2 verification (30 / 40 accepted drafts, lifting
`R2_exact_short` to **18.670 tok/s**, but width-2 evaluation perturbed
cache-aware 1.5x residency ranking and hybrid Gated DeltaNet FP rounding to
**11 / 17** parity while unaccepted width-2 misses regressed overall suite time
by **+1,587.4 ms**, consistent with historical auxiliary ordinary MTP `S1`
regressions of `-4.29%` to `-21.70%`); `3c_zero_output_mid_prefill`
short-circuited post-trunk `n_outputs = 0` on non-final 32-token prefill chunks
with **17 / 17** parity, remaining neutral (**+33.9 ms / +0.02%**) because
existing 1-row prefill logit cropping already bounds per-chunk Q8_0 LM-head
projection to ~1.3 ms on PS5 GDDR6; `4a_canonical_chain_multiturn` preferred
chunk-aligned canonical-32 restores on `MT2` to extend cross-session reuse to
352 / 426 tokens on `MT5` (**15,786.2 ms** follow-up prefill, **147,212.7 ms**
suite total), but re-evaluating 12 tokens (`224..236`) on `MT2` altered SLRU
state under cache-aware 1.5x residency routing (**14 / 17** vs `0_baseline`);
and `4b_moe_copy_hotpath` micro-optimized CPU lookup/sort/timer paths inside MoE
`copy()` with **17 / 17** parity, remaining neutral (**-6.9 ms / -0.004%**)
because GPU `topk` synchronization and SSD `pread` dominate `copy()`. Building
on `2b_all_hit_layer_fastpath`, **`4c_request_scoped_gpu_boundary`** coalesces
`DriverLifecycle` `begin_work` / `complete_work` (`vkDeviceWaitIdle`,
`retire_quiet` and `.driver.log` + `.stages` `fsync`s) and per-batch
`gpu_checkpoint` calls from 11 SSD `fsync`s + 2 `vkDeviceWaitIdle` drains per
decoded token down to one RAII `RequestGpuBoundary` per HTTP request while
preserving immediate idempotent `qwen_native_driver_retain` fault protection.
`4c_request_scoped_gpu_boundary` improved all **17 / 17** benchmark requests
with **17 / 17** exact greedy parity, lifting exact-prefix decode to **21.592 /
21.634 tok/s** (`R2` / `R4`; **25.080 tok/s** once fully warm post-restart),
single-turn mean / warm-exact decode to **15.703 / 18.858 tok/s**, multi-turn
mean decode to **13.938 tok/s**, post-shock recovery to **13.639 /
14.874 tok/s**, and cutting suite total by another **-6,795.1 ms** to
**150,884.5 ms** (**-32,284.5 ms / -17.63%** vs `0_baseline`).
`4c_request_scoped_gpu_boundary` was superseded as the default builder arm by
**`r3b_prefill_pipelined_vk`**. Two post-4C screens and two PS5 RADV/ACO driver
rebuilds were first evaluated and excluded: `4d_prewarmed_lean_checkpoints`
pre-allocated all 6 Direct-memory checkpoint slots (1.22 GB) at startup
(`R0_cold` prefill `6,467.0 -> 6,424.3 ms`, **17 / 17** parity) but remained
neutral overall (**+112.7 ms / +0.07%**); `4e_avx2_nt_expert_upload` replaced
>=256 KiB UMA `memcpy` expert uploads with AVX2 non-temporal
`_mm256_stream_si256` + `_mm_sfence` stores (290,482 calls / 149.47 GB,
**17 / 17** parity) and regressed suite total by **+2,135.9 ms (+1.42%)**
relative to regular Write-Back `memcpy`; `r1a_winsys_wait_and_submit_fastpath`
recompiled PS5 winsys 32-pause spin polling, 2.5 ms spin + 50..200 us adaptive
backoff, batch sync scan, stack submit plans and 2 MiB CS chunk reuse
(**17 / 17** parity, **+464.6 ms** neutral); and
`r2_compiler_vector_half_recompute` recompiled Mesa NIR vector half-select
folding + ACO bounded two-use recompute (**17 / 17** parity, `R4` **21.681 tok/s**,
**-23.8 ms / -0.016%** neutral). Unsetting `GGML_VK_SERIALIZE_SUBMISSIONS`
globally (`r3a_pipelined_vk_submissions`, **17 / 17** parity) overlapped CPU
command recording with GPU execution across 24,220 mid-graph FLOP splits and cut
suite total by **-466.6 ms** (`LP2` prefill `39,721.2 -> 39,370.9 ms`), but
re-enabled 30,759 `almost_ready` tail splits that slightly slowed 1-token decode
(`21.634 -> 21.349 tok/s`). **`r3b_prefill_pipelined_vk`** (`native/app/vk_prefill_pipeline.h`
+ `PrefillGuard`) binds the three-canary-verified Vulkan `serialize_submissions`
flag and toggles it to `false` strictly during multi-token (`>= 4`) prefill
batches (69 pipelined batches across the 17-case suite) while keeping 1-token
decode serialized, preserving **17 / 17** exact greedy parity, accelerating all
15 non-exact prefills (`LP2` **39,422.2 ms / 19.30 tok/s**, `R3` **13,849.1 ms**,
multi-turn follow-up **23,794.7 ms**), lifting `R4` exact decode to
**21.693 tok/s** (warm/exact mean **18.875 tok/s**), and lowering suite total by
another **-1,000.8 ms** to **149,883.7 ms** (**-33,285.3 ms / -18.17%** vs
`0_baseline`), and `r4_pigeonhole_kpool_turn_end`
forced `kpool` (4-token) alignment at turn end by advancing 0..3 deterministic
ChatML boundary tokens and allowing cross-session non-canonical restores (firing
`turn_end` hits at 252 and 336 tokens on `MT2`/`MT3` and lowering follow-up
prefill to **19,348.4 ms**), but chained non-canonical Gated DeltaNet recurrent
drift truncated `MT3` generation from 48 to 6 tokens via premature EOS
(**14 / 17** parity; its lower **19,348.4 ms** follow-up prefill and
**143,534.5 ms** suite total partly reflect fewer `MT3` decode tokens and a
shortened 461 -> 422-token `MT5` prompt) while adding +171.1..+299.9 ms
request-total overhead on single-turn `R0`/`R3`/`R4`, so it was rejected. Two
router-split refinements (`n1_fused_cpu_router_single_split`, **4 / 17** parity,
**155,446.5 ms**; `n1b_gpu_residency_rank_single_split`, **0 / 17** parity,
exact-prefix `R2`/`R4` **16.130 / 15.721 tok/s**) were also screened and
rejected: CPU top-k/weight custom ops added 96 GGML CPU threadpool wakeups/token
and random reads from GPU Direct memory, while unlatched GPU residency multiplies
extended the unfused router barrier chain before per-layer `slot_map` `copy()`
boundaries and altered routes (artificially truncating `R5`/`MT3`/`MT5`).
Building on `r3b_prefill_pipelined_vk`, **`n2b_qd8_zero_copy_gpu_direct_preadv`**
(`native/app/direct_gpu_bundle_io.h`, `native/app/direct_gpu_bundle_io.inc`)
reuses the 66 already-admitted read-only `O_DIRECT` full-bundle descriptors and
8 MiB Direct read window (0 extra FDs, 0 extra Direct memory bytes) to dispatch
all covered layer misses at once across an 8-worker (`QD = 8`, matching PS5's 8
physical Zen 2 cores) zero-copy `preadv` scatter-DMA pool directly into
two-canary-verified `HostVisible | HostCoherent | DeviceLocal` Vulkan cache
banks (93,593 / 93,593 zero-copy bundle transfers, `errno == 0`), eliminating
~143.8 GB of main-thread serial scratch-to-bank `memcpy`, 4-item batch drains,
false 4 MiB file-prefix serialization, and ~280K per-bundle `fstat`/`sysctl`
traps. `QD = 4` (`n2a_zero_copy_gpu_direct_preadv`, **17 / 17**, **128,830.9 ms**,
`LP2` **23.91 tok/s**) and `QD = 12` (`n2c_qd12_adaptive_zero_copy_preadv`,
**17 / 17**, **124,066.3 ms**, `LP2` **25.40 tok/s**, +941.3 ms SMT contention vs
`QD = 8`) bracketed the **`QD = 8`** optimum (**`n2b_qd8_zero_copy_gpu_direct_preadv`**),
which preserved **17 / 17** exact greedy parity, cut 761-token `LP2` prefill from
**39,422.2 ms (19.30 tok/s) to 29,740.9 ms (25.59 tok/s, +32.59%)**, reduced
multi-turn follow-up prefill from **23,794.7 to 18,100.6 ms**, lifted decode
across Cohort A (**15.792 tok/s**), Cohort B (**14.069 tok/s**) and Cohort C
recovery (**13.811 / 15.097 tok/s**), and lowered 17-case suite total by
**-26,758.7 ms** vs `r3b` to **123,125.0 ms** (**-60,044.0 ms / -32.78%** vs
`0_baseline`). Two dynamic-routing refinements on top of `n2b` were screened and
rejected: `n3a_confidence_gated_resident_tail_routing` (**17 / 17**, **123,339.1 ms**,
**+214.1 ms** neutral) showed that 91.9% (24,560 / 26,736) of decode layers
already had resident experts in ranks 5..6 under existing 1.5x ranking, while
`n3b_k4_expert_routing_screen` (`k = 4`, **0 / 17**) cut `LP2` prefill to
**22,391.9 ms** (**33.99 tok/s**) but regressed decode throughput across every
cohort (`R2`/`R4` **20.566 / 19.333 tok/s**, Cohort B **14.069 -> 12.324 tok/s**,
recovery **13.811 / 15.097 -> 9.818 / 12.322 tok/s**) and introduced terminology
hallucination on `LP3`. Finally, **`n4a_elide_unused_rs_rollback_copies`** set
`ctx_params.n_rs_seq = 0` on the non-speculative server context (**17 / 17**,
**122,717.5 ms**, **-407.5 ms** vs `n2b`, freeing **+112 MiB** of PS5 Direct VRAM
upfront and ~180 MB across 6 checkpoint slots while eliminating 168 conv
rollback dispatches + 36 GDN recurrent-state rollback copies per step), and
**`n4b_ple_precast_and_joined_kv_fusion`** (`native/app/ple_precast_fusion.h`,
`native/app/ple_precast_fusion.inc`, enabled by default in
`tools/build_openai_api_server.py`) extended `n4a` by pre-casting immutable PLE
depthwise conv1d tap weights to persistent F32 Vulkan weights and fusing 1-token
adjacent `ple_key + ple_value` Q8_0 matvecs, preserving **17 / 17** exact greedy
parity while lifting exact-prefix decode to **21.795 / 21.846 tok/s**
(**25.290 tok/s** once fully warm; Cohort A mean **15.897**, warm/exact mean
**19.053 tok/s**; Cohort B mean **14.131 tok/s**; Cohort C recovery **13.828 /
15.173 tok/s**; `R0_cold` prefill **4,989.2 ms**) and lowering 17-case suite
total to **122,706.4 ms** (**-60,462.6 ms / -33.01%** vs `0_baseline`). Building
on `n4b`, Phase D1 evaluated two RADV completion and queue-preamble refinements
(`PS5-Vulkan-Inference` `cumulative-gl2-mid-split`, `9b7c45d8…`): `d1_radv_light_eop_and_icache`
retired unobserved queue submissions (`signal_count == 0`) with `BOTTOM_OF_PIPE_TS`
`GCR=0x000`, emitted `GCR=0x200` (`GL2_WB` without `GL2_INV`) on signaled
submissions, and omitted redundant non-waiting `INV_ICACHE` (**17 / 17**,
**122,367.6 ms**, `-338.8 ms`), and **`d1b_radv_mid_split_gl2_retention`**
added an ABI-preserving per-queue `mid_chain_preamble_cs` retaining shared `GL2`
(`INV_SCACHE | INV_VCACHE` without `INV_L2`) across non-waiting consecutive
mid-chain submissions, lowering 17-case suite total to **122,247.0 ms**
(**-459.4 ms** vs `n4b`, **-60,922.0 ms / -33.26%** vs `0_baseline`) with
**17 / 17** exact greedy parity and exact-prefix decode `R2`/`R4` at **22.250 /
22.169 tok/s**. Phase D3 then evaluated three RDNA2/RADV compute-barrier and
shader-prefetch trials on top of `d1b`: `d3a_radv_compute_barrier_gl2_retention`
(**17 / 17**, **122,305.0 ms**) confirmed that `cmd_buffer->qf == RADV_QUEUE_COMPUTE`
alone was a no-op because PS5 `num_compute_queues_on_gfx = 4` maps non-graphics
`queue_family_index == 1` onto `RADV_QUEUE_GENERAL`; **`d3b2_radv_non_gfx_compute_cb_db_and_gl2_elision`**
(`PS5-Vulkan-Inference` `cumulative-compute-gl2`, `50651b28…`) introduced
`radv_cmd_buffer_is_non_graphics_compute()` to elide ~2,000 per-token CB/DB
metadata flushes, `CACHE_FLUSH_AND_INV_TS_EVENT` DRAM EOP polling waits, and
4 MiB shared `GL2` wipes on GPU-internal buffer barriers while honoring
`HOST_WRITE` `INV_L2`, `HOST_READ` `WB_L2`, and non-MEC `<4 KiB` `PKT3_WRITE_DATA`
(`MEM_GRBM`) L2 fencing, improving **17 / 17** benchmark rows with **17 / 17**
exact greedy parity, lifting `R2` / `R4` exact-prefix decode to **24.420 /
24.680 tok/s** (**+12.0% / +13.0%** vs `n4b`), Cohort A mean / warm-exact decode
to **17.354 / 21.179 tok/s**, Cohort B mean decode to **15.188 tok/s**, 761-tok
`LP2` prefill to **29,460.3 ms (25.83 tok/s)**, `LP3`/`LP4` recovery to **14.815 /
16.335 tok/s**, and lowering suite total by **-2,770.2 ms** vs `d1b` to
**119,476.8 ms** (**-63,692.2 ms / -34.77%** vs `0_baseline`); and
`d3c_radv_dedup_compute_l2_prefetch` (**17 / 17**, **119,668.4 ms**, **+191.6 ms**
vs `d3b2`) was excluded because async `DST_NOWHERE` `CP_DMA` shader prefetches
re-warm shader ISA lines displaced from the 4 MiB `GL2` by large matvec weight
reads. In parallel, **`d2_profile_isolated_persistent_shader_cache`** qualified
Blake3 `RADV_PS5_PROFILE_CACHE_ID`-isolated Mesa exclusive single-file database
shader/pipeline caching (`MESA_DISK_CACHE_DATABASE=1`,
`MESA_DISK_CACHE_DATABASE_EXCLUSIVE=1`) across a 5-boot lifecycle protocol on
`n4b` (`0` instances / `0` files when disabled; `0` cross-profile hits under an
alternate profile ID; **157 / 157** warm hits across 5 startup + 74 lazily
compiled `ggml-vulkan` inference pipelines, cutting `R0_cold` prefill `4,989.2 ->
4,180.8 ms` and standalone suite total `122,706.4 -> 121,623.1 ms` with **17 / 17**
parity). Combining `D1B + D3B2 + D2` on `PS5-Vulkan-Inference`
`cumulative-compute-gl2-cache` (`d03eaf7e…`, `profile_cache_id`:
`cumulative-compute-gl2-cache-ace6badbb04ad1aa67730b11`, `scoped_driver_id`:
`befa611ec46791b8bc7c31ac6b95ed8d`) as **`d3b2_d2_radv_compute_gl2_and_shader_cache`**
preserved **17 / 17** exact greedy parity on both cold-populate (**119,646.3 ms**)
and warm-restart runs, achieved **157 / 157 (100%)** warm pipeline cache hits
(`misses = 0, puts_queued = 0`), lowered `R0_cold` prefill to **4,153.5 ms**
(**-835.7 ms / -16.75%** vs `n4b`) and lifted `R0_cold` decode to **12.747 tok/s**
(**+13.17%** vs `n4b`), maintained `R2`/`R4` exact-prefix decode at **24.630 /
24.582 tok/s** (Cohort A mean **17.542**, warm-exact **21.202 tok/s**; Cohort B
follow-up prefill **17,910.2 ms**, mean **15.159 tok/s**; `LP2` **25.77 tok/s**;
`LP3`/`LP4` recovery **14.823 / 16.328 tok/s**), and reduced full 17-request
suite total to **118,421.4 ms** (**-4,285.0 ms** vs `n4b`, **-64,747.6 ms /
-35.35%** vs `0_baseline`). Building on `d3b2_d2`, Stage S1 evaluated two PS5
`gfx1013` Vulkan compute shader refinements via lease-verified SPIR-V
replacements (`--wrap=qwen_app_prepare_shader_code`, warmed into `radv-shader-cache`
with **157 / 157** warm pipeline hits): `s1a_ps5_wave64_moe_q2k_q20_vec_shaders`
replaced 1-token MoE `mul_mat_vec_id_q2_k_f32` (0-LDS register-scale unpacking)
and `mul_mat_vec_id_q2_0_f32` (uniform Wave64 loop + 16-bit packed `qs` loads),
preserving **17 / 17** parity (`id_q2_k_f32 = 1`, `id_q2_0_f32 = 1`) but
measuring neutral (**118,499.6 ms**, `+78.2 ms / +0.066%`) because all 144
1-token MoE decode dispatches stream 443.5 MB total (~1.27 ms/tok on PS5 GDDR6)
and are DRAM-bandwidth bound; whereas **`s1b_ps5_q80_vec_and_matmul_id_active_col_cull`**
(`native/app/ps5_q8_0_vec.comp`, `native/app/ps5_compute_shader_provider.cpp`,
`transform_mul_mm_active_col_cull` in `tools/build_openai_api_server.py`) added
active-warp (`warp_c * WN + tiwc * TN < _ne1`) and active-column (`... + wsic *
WSUBN + cc < _ne1`) culling to the non-`COOPMAT` `MUL_MAT_ID` `buf_a`/`buf_b`
LDS + `dot_product_v2` loop of `mul_mm.comp` (`matmul_id_quant_f32_f16acc`) plus
uniform-Wave64 `Q8_0` `mul_mat_vec` (`mul_mat_vec_q8_0_f32_f32_subgroup_no_shmem`),
preserving **17 / 17** exact greedy parity, accelerating all 15 non-zero prefill
requests (`LP2` 761-token prefill **29,534.7 -> 29,053.5 ms / 26.19 tok/s**,
`-481.2 ms`; Cohort B follow-up prefill **17,910.2 -> 17,662.0 ms**, `-248.2 ms`;
`R3` **10,387.9 -> 10,229.9 ms**; `R4` exact decode **24.747 tok/s**), and
cutting 17-case suite total by **-1,118.7 ms** to **117,302.7 ms**
(**-65,866.3 ms / -35.96%** vs `0_baseline`). Building cumulatively on `s1b`,
Stage M2 eliminated the 48-layer CPU<->GPU MoE synchronization and router-split
round-trips across three measured refinements: **`m2a_uma_stream_load_zero_submit_moe_sync`**
(`native/app/uma_stream_read.h`, `native/app/scheduler_slot_maps.h`,
`native/app/completed_expert_routes.cpp`) replaced 48 per-step
`ggml_backend_tensor_get_async(sel)` and `ggml_backend_tensor_set_async(slot_map)`
staging command-buffer submits with zero-submit UMA reads/writes when route
capture is inactive and added an idle-GPU 32-byte-aligned AVX2
`_mm256_stream_load_si256` (`VMOVNTDQA`) non-temporal burst fast-path to
`ggml_vk_buffer_read_2d` (59,202 direct UMA reads, 0 fallback staged reads,
10,065 direct `slot_map` writes), preserving **17 / 17** exact greedy parity
and **157 / 157** warm shader cache hits while lifting `R2`/`R4` exact decode to
**26.411 / 26.294 tok/s** and cutting suite total by **-1,964.6 ms** to
**115,338.1 ms**; `m2b_fused_topk_moe_single_split_decode` tracked whether
`qwen_app_routing_event_begin()` latched any non-zero residency snapshot since
`qwen_app_route_begin()` (`--wrap=qwen_app_route_begin`,
`--wrap=qwen_app_routing_event_begin`), elided the unlatched identity CPU
`qwen_cache_rank` node so `ggml-vulkan` fused the router into `topk_moe_f32`
(`TOPK_MOE_EARLY_SOFTMAX_NORM`), and reset `vk_ctx->last_total_flops = 0` across
serialized decode split boundaries (`qwen_reset_vk_serialized_flops_cap()` —
uncovering and fixing the `flops_per_submit = last_total_flops / 40` sub-batch
shattering that had broken historical `G1` and `N1B` into ~480 fence stalls per
token), lifting `R2`/`R4` to **29.360 / 29.204 tok/s** (`vk_graph_calls`
`57,508 -> 31,535`) but introducing 1-ULP rounding drift between
`topk_moe.comp`'s stride-64 subgroup softmax / `1.0f / wt_sum` reciprocal
multiply and unfused `soft_max_f32` + `div_f32` (**6 / 17** greedy parity,
`+1,641` extra `LP2` SLRU misses); and **`m2b2_zero_split_exact_gpu_router`**
(enabled by default in `tools/build_openai_api_server.py`) replaced the
unlatched CPU `ggml_map_custom1(qwen_app_route_rank)` split with a zero-cost
`ggml_view_2d` alias that eliminates all 48 per-token CPU `qwen_cache_rank`
scheduler splits and `ffn_moe_probs` readbacks (`vk_graph_calls` `57,508 ->
30,800`, `-26,708` graph splits; `32,466` zero-submit `VMOVNTDQA` UMA reads;
`27,413` serialized FLOPs-cap resets keeping merged ~100-node decode splits in
1 unbroken command buffer) while executing the exact 0-ULP bit-identical GPU
`soft_max_f32 -> argsort_f32 -> div_f32` router shaders — restoring **17 / 17**
exact greedy token parity and **157 / 157** warm shader cache hits, lifting
`R2`/`R4` exact-prefix decode to **27.932 / 27.739 tok/s** (**+13.85% / +12.09%**
vs `s1b`, **+83.65% / +82.39%** vs `2_prefix_reuse`), Cohort A mean / warm-exact
decode to **19.363 / 23.747 tok/s**, Cohort B mean decode to **16.488 tok/s**
(**17,598.7 ms** follow-up prefill), 761-token `LP2` prefill to **28,976.2 ms
(26.26 tok/s)**, `LP3`/`LP4` recovery to **16.074 / 17.866 tok/s**, and cutting
full 17-request suite total by **-3,293.5 ms** vs `s1b` (**-4,412.2 ms** vs
`d3b2_d2`) to **114,009.3 ms** (**-69,159.8 ms / -37.76%** vs `0_baseline`).
Building on `m2b2_zero_split_exact_gpu_router`, four unified-memory MoE/SSD
mechanisms inspired by `AIEngineOnSmallUniMem` were evaluated on live PS5
hardware: (1) widening `prefill_tokens` / `n_ubatch` (`p1_ubatch64` at
**105,396.9 ms**, `LP2` **29.46 tok/s**; `p1_ubatch128` at **97,173.5 ms**,
`LP2` **21,544.7 ms / 35.32 tok/s**, `-11.31 GB` less SSD I/O) accelerated raw
prefill matmuls by deduplicating unique routed experts per layer, but inspection
of all 17 responses showed that `P1-model-source-65225`'s Gated DeltaNet
(`SSM_CONV` / `GDN` / `PLE`) kernels are qualified strictly on `32`-token
sub-batches (`prefill_tokens = 32`): `n_ubatch > 32` caused cross-request GDN
recurrent-state bleed (`R1`'s Tokyo-Hakata Shinkansen tokens leaked into `R3`'s
PS5 architecture answer as `# 東京（山）`) and multi-turn premature-EOS
truncation (`MT2` `47 -> 7` tok, `MT3` `48 -> 3` tok, `MT5` `8 -> 1` tok;
**0 / 17** parity), so `configured_prefill_tokens` remains **`32`** by default
while keeping the `max_batch = 256` / `512`-element MoE array bounds safety fix;
(2) intra-layer GPU shared-expert `shexp` compute + NVMe SSD `preadv` overlap
(`p2_shexp_ssd_overlap`, **17 / 17** parity, **119,900.3 ms**, `+5,891.1 ms`
regression) incurred `418.0 ms` (`54.7 us/layer` across 7,641 miss layers) of
extra Vulkan command-buffer split/fence and `initial_preamble_cs` 4 MiB `GL2`
invalidation overhead plus UMA memory-controller contention exceeding the
~10.5-25 us/layer `shexp` compute; (3) monolithic MoE slot expansion beyond
3,712 (`p4a_slots3968`) hit `backend_abort` because
`qwen_app_model_device_buffer_reserve` enforces `sceKernelAvailableDirectMemorySize
>= Bank2 + 512 MiB` against the ~2.26 GB second post-load physical Direct extent
(making **3,712** the exact 3-bank contiguous physical extent ceiling while the
6-slot multi-allocation Direct Prefix Cache consumes the remaining fragmented
headroom); whereas (4) combining **`p3_ssd_prefix_store`** (12-slot `"QWPXSSD1"`
FNV-1a-verified NVMe SSD tiered/persistent prefix store in
`native/app/qwen_api_optim.h`, refined to zero-hot-path-overhead `100 ms`
`on_server_idle` background persistence via `native/app/openai_server.h`) and
**`p4b_slots3712_hot_prewarm`** (`"QWMOER01"` hot-expert SLRU residency
persistence in `native/app/moe_residency_codec.h` + startup LBA-sorted
sequential `QD=8` zero-copy `preadv` & primary-bundle UMA scatter pre-warming
**3,486-3,491 / 3,712** slots = **5.11 GiB** in **1.74-1.77 s** at **~2.89 GB/s**
+ single-upload `SchedulerSlotMaps::prime_from_sources()`) as
**`p3_p4b_ssd_prefix_and_hot_moe_prewarm`** (enabled by default in
`tools/build_openai_api_server.py`) preserved **17 / 17** 0-ULP bit-exact greedy
parity across all regimes: cutting cold-SSD-prefix `R0_cold` prefill from
**4,073.6 ms** to **3,286.1 ms** (**-19.33%**; **3,144.1 ms / -22.82%** in
standalone `p4b`), lifting `R2`/`R4` exact-prefix decode to **28.917 /
27.928 tok/s** (Cohort A mean **19.642**, warm-exact **24.090 tok/s**), cutting
cold-RAM post-restart `R4_long_exact` (246 tok) prefill from **10,209.9 ms to
84.08 ms** (**121.4x faster**, `ssd_load_ms = 63.83 ms`, `eq = True`) and
`R5_long_shared_prefix` (192-224 shared tok) from **~10,000 ms to
1,967.2-2,738.1 ms** (`ssd_load_ms = 61.3-62.2 ms`, `eq = True`), extending
multi-turn Cohort B reuse from **876 to 972 / 1,344** tokens (**17,598.7 ->
14,177.9 ms** follow-up prefill via 224-token SSD canonical promotion on
`MT1`/`MT6`), and lowering 17-request suite total to **113,025.8 ms**
(cold SSD prefix; **112,860.9 ms** standalone `p4b`) and **108,577.6 ms**
(default warm canonical SSD prefix, **-5,431.7 ms** vs `m2b2`, **-74,591.4 ms /
-40.72%** vs `0_baseline`).
Building cumulatively on `p3_p4b_ssd_prefix_and_hot_moe_prewarm` (using the
strict cold-SSD-prefix control `113,025.8 ms`, `0` shader misses, `876 / 1,344`
reused follow-up tokens), seven lossless compute, graph, and I/O candidates
(`C1`–`C7`) were evaluated on live PS5 silicon and five 0-ULP winners were
integrated as **`c2_c6_wave64_router_qsa_pairs_primary_preadv`** (default in
`tools/build_openai_api_server.py`): (1) **`c2b_dual_exact_fused_topk_moe`**
(`native/app/ps5_topk_moe_exact.comp`, **17 / 17**, **112,394.3 ms**, `-631.5 ms`)
resolved the earlier `m2b` 1-ULP `topk_moe` drift by observing that prefill
already ran upstream `topk_moe.comp` (`clamp_max == +INF = 0x7F800000u`) while
unlatched decode ran unfused `soft_max_f32 + argsort_f32 + sum_rows_f32 +
div_f32`; tagging unlatched decode `ggml_clamp` with `FLT_MAX` (`0x7F7FFFFFu`)
and branching via `floatBitsToUint(clamp_max) != 0x7F800000u` executes exact
upstream warp softmax on prefill and 0-ULP tree-shuffle softmax + tree-shuffle
`sum_rows` + single `OpFDiv` on decode, eliminating 192 dispatches/token and 6
RADV pipelines (`157 -> 151`); (2) **`c3_qsa_single_sentinel_mask`** (**17 / 17**,
**111,925.4 ms**, `-1,100.4 ms` cumulative) simplified QSA selection masking
across all 12 full-attention layers from an 18-node `cumsum`/`dump`/`cast`
dead-slot scatter chain allocating `(n_kv + n_sel)` rows down to a 6-node
single-sentinel `(n_kv + 1)` `ggml_set_rows` scatter (`-144` graph nodes/step,
`-12` pipelines -> `139 / 139` warm RADV cache hits); (3)
**`c4b_exact_decode_pair_joining`** (**17 / 17**, **111,817.8 ms**, `-1,207.9 ms`
cumulative, `R2`/`R4` **30.176 / 30.182 tok/s**) joined all 5 byte-adjacent
same-input resident `Q8_0`/`Q4_0` projection pairs at `n_tokens == 1` (`36x
wqkv+wqkv_gate`, `36x ssm_alpha+ssm_beta`, `12x index_q_proj+index_k_proj`,
`12x wq+wv`, `48x ffn_gate_shexp+ffn_up_shexp` -> single `ggml_swiglu`, `0`
extra VRAM bytes, eliminating 144 matvec dispatches/token on top of 12
`ple_key+ple_value` joins; joining `shexp` at `n_tokens == 32` in `c4` altered
`ggml_vk_guess_split_k` from `7 -> 3` across PS5's 36 CUs and drifted to `0/17`,
so joining is gated strictly on `n_tokens == 1`); (4)
**`c5_ps5_wave64_norm_shaders`** (`native/app/ps5_rms_norm.comp`,
`native/app/ps5_l2_norm.comp`, `native/app/ps5_sum_rows.comp`, **17 / 17**,
**111,590.7 ms**, `-1,435.0 ms` cumulative, `R2` **30.732 tok/s**) expanded the
PS5 Wave64 shader provider from 13 to 18 validated shaders, reducing
`ncols <= 128` norm barriers from `11 -> 2`, specializing `ncols == 2560` RMSNorm
from upstream's 8-block (`4,096`-col) two-pass loop (`11` barriers, `72,244`-byte
SPIR-V exceeding RDNA2's 32 KiB SQC I-cache) to an exact 5-block VGPR-reusing
kernel (`4` barriers, `24,416`-byte SPIR-V), and eliminating all LDS/barriers in
Wave64 `sum_rows_f32`; and (5) **`c6_direct_io_primary_and_wakeup`**
(`native/app/direct_gpu_bundle_io.inc`, **17 / 17**, **109,759.9 ms** trial /
**109,685.2 ms** clean repo build, **`-3,340.5 ms`** vs `p3_p4b` cold SSD prefix)
captured fds `66..68` for all 3 primary `Q2` hot-expert probe files (`bidx`
`0..335`, `512..595`, `1024..2047` covering layers `45..47`, `captured_fds = 69`,
`fallback_bundles = 0` across 95,050+ runtime bundles and `3,491 / 3,712`
startup pre-warm slots = **5.11 GiB in `1,707.7 ms` at `~3.07 GB/s`**) and
replaced 8-worker `notify_all` wakeups with main-thread stripe 0 execution +
selective `min(count - 1, 7)` per-worker CV wakeups + contiguous-LBA stripe
partitioning, cutting 761-token `LP2` prefill by **`-752.4 ms`** (`28,954.6 ->
28,202.2 ms` / **26.98 tok/s**) and lifting Direct-RAM exact decode `R2`/`R4` to
**30.443–30.958 / 30.218 tok/s** (**34.162 tok/s** when all routed experts are
resident; **80,611.8 ms** full 17-request suite with all 12 `"QWPXSSD1"` SSD
prefix slots warm). Two remaining families were isolated and excluded under the
strict `17/17` parity gate: cross-session multi-turn checkpoint reuse past
`pos = 224` (`c7a` `16/17` at `102,709.4 ms`; `c7b` `16/17` at `104,866.5 ms`;
`c7c` `14/17` at `101,674.7 ms`, because `0_baseline` evaluated `MT2` from
`reuse = 236` while evaluating `MT5` from `reuse = 0` canonical-32 chunks,
making `pos = 224` the exact mathematical 0-ULP ceiling), and prefill
macro-batching / unified 64-wide `n_ubatch` (`c1a_macro_batch256_ubatch32`,
**17 / 17**, **109,847.1 ms** neutral with `-16.8 MB` Direct RAM headroom;
`c1b_unified_ubatch64`, `0 / 17`, **104,675.4 ms**, eliminating `R1 -> R3` bleed
via unified `canon_chunk = 64` and lifting `LP2` to **30.29 tok/s**, but causing
multi-turn premature EOS, `+2,067 ms` Cohort B prefill regression, and Cohort C
decode slowdown).
Building cumulatively on `c2_c6_wave64_router_qsa_pairs_primary_preadv` (matched
cold-SSD-prefix control **109,685.2 ms**, `139 / 139` warm RADV shader hits,
`876 / 1,344` reused follow-up tokens), a 10-candidate graph, shader, memory,
and routing campaign (`G1`–`G6`, `D7`–`D9`, `R10`) was evaluated on live PS5
hardware and two additive 0-ULP winners (`G1` + `G4`) were integrated as
**`g1_g4_inplace_rs_and_zero_copy_views`** (default in
`tools/build_openai_api_server.py`): (1) **`g1_gdn_inplace_and_conv_tail`**
(refined to self-targeted `build_rs` in-place `ggml_view_2d` state aliasing in
`transform_graph_inplace_recurrent_state_view`, **17 / 17**, **108,891.7 ms**,
`-793.5 ms`, Cohort A mean / warm-exact **21.326 / 26.572 tok/s**) aliases slot 0
directly via `ggml_view_2d` whenever `n_seqs == 1` and `s_copy_main_host == 0`
while guarding unallocated `s_copy->buffer == nullptr` and `prev_rs_self ==
next_rs_self` graph reuse across `llm_graph_input_rs` and all three
`llm_graph_input_mem_hybrid*` classes (retaining `ggml_cont(ctx0, tail)` in
`build_conv_state_at` so the sealed external shader frame contract never requests
an unadmitted 3D strided `cpy_32` pipeline), eliminating **109 `ggml_get_rows`
dispatches** and **~235 MiB of redundant GDDR6 recurrent/conv state copy traffic
per token**; and (2) **`g4_ple_hc_qsa_zero_copy_fusions`**
(`transform_model_graph_zero_copy_decode_views`, **17 / 17**, **109,443.3 ms**,
`-242.0 ms` standalone; refined in cumulative integration so strided 4-tap PLE
`mul` elision runs strictly on `n_seq_tokens == 1` while multi-token prefill
retains `cpy_transpose_32`) eliminates **444 redundant `GGML_OP_CONT` (`CPY`) GPU
dispatches per decode token** (`192` in `build_hc_mix`, `48` post-SiLU + `192`
4-tap decode views in `build_ple`, and `12` in `build_qsa_sel`). Together,
**`g1_g4_inplace_rs_and_zero_copy_views`** achieved additive gains with **17 / 17**
exact greedy parity and **139 / 139** warm RADV shader hits (`0` misses),
lowering cold-SSD-prefix suite total by **`-963.2 ms` (`-0.88%`)** to
**108,722.1 ms**, lifting Cohort A mean / warm-exact decode to **21.537 /
26.845 tok/s** (`R2` **32.445 tok/s**, `R4` **31.573 tok/s**), Cohort B mean
decode to **17.677 tok/s** (`33,981.3 ms` cohort total), and Cohort C `LP3`/`LP4`
recovery to **17.187 / 19.268 tok/s** (`LP2` **28,208.4 ms / 26.98 tok/s**); in
steady-state 12-slot warm-SSD operation (`1,248 / 1,344` Cohort B follow-up
tokens reused in **3,663.6–3,671.1 ms** once `MT5`'s 448-token canonical snapshot
populates the 12th SSD slot, **86,900.3–87,002.2 ms** suite total), Cohort A mean
/ warm-exact decode reached **22.259–22.273 / 28.657 tok/s**, `R2` reached
**32.723 tok/s**, and 0-miss `R4_long_exact` reached **36.082–36.434 tok/s**
(**`+6.65%`** over `34.162 tok/s`). Eight remaining candidates from the
10-item campaign were verified and excluded: `g2_qsa_kv_row_list_fa`
(**17 / 17**, **109,942.7 ms**, `+257.5 ms` — `fa_mask_opt` 64-token tile
skipping already skips masked KV regions at `n_ctx = 2048` without sparse prefix
compaction), `g3_tiled_transpose_concat` (**17 / 17**, **110,219.0 ms**,
`+533.8 ms` — 4 MiB shared `GL2` already holds the 1.4 MiB `[32, 10240]` input
whereas 4.2 KiB LDS + barrier cut CU occupancy), `g5_lightning_indexer_1d_lds`
(**17 / 17**, **109,943.7 ms**, `+258.4 ms` — Mesa NIR/ACO already constant-folds
2D LDS offsets into `ds_read_b64` immediates), `g6_wave64_gdn_kernel` (**17 / 17**,
**110,074.2 ms**, neutral after subtracting 6 first-seen shader misses — GDN is
118 MiB GDDR6 state-bandwidth bound), `d7` multi-range 2 MiB Direct-memory MoE
slot expansion (physical audit proved `1,073.56 MiB` available Direct memory
minus the `1,066.00 MiB` 6-slot RAM prefix cache leaves only **`7.56 MiB` / `<= 4`
slots** above the mandatory 7,374-page OS Direct reserve floor vs `+393 MiB`
required for 3,968 slots), `d8_zero_prefill_midlayer_flop_splits` (**17 / 17**,
**110,602.1 ms**, `+916.8 ms` — `last_total_flops / 40` initial prefill submit
overlaps Zen 2 CPU command recording with GPU execution),
`d9_spillfree_topk_and_wave64_q4_0_vec` (**17 / 17**, **110,086.5 ms**,
`+401.2 ms` — unrolled `topk_moe_f32.spv` bloated `18,364 -> 59,952 B`,
overflowing RDNA2's 32 KiB SQC I-cache), and
`r10_neartie_logit_bias_and_commit_skip` (**17 / 17**, **109,989.9 ms**,
`+304.6 ms` — decode SLRU hit rate is already `99.42%–99.54%`, leaving `< 15`
parity-safe miss swaps across all 17 requests while aggressive bias sacrifices
output parity).

Building cumulatively on `g1_g4_inplace_rs_and_zero_copy_views` (matched
cold-SSD-prefix control **108,722.1 ms**, `139 / 139` warm RADV shader hits), a
5-proposal driver & driver-engine redesign campaign (`A1`–`A5`) was audited and
benchmarked on live PS5 hardware: Proposals ④ (separate hardware ACE/MEC queue
beyond `libSceAgcDriver.so`'s sole `sceAgcDriverSubmitDcb` entrypoint) and ⑤A
(`v_dot2_f32_f16` on Oberon `CHIP_GFX1013` where `has_accelerated_dot_product ==
false`) were closed by hardware/ABI audit; Trial **`A1`** (`a1_cond_exec_zero_split_gpu_moe`,
hardware PM4 `PKT3_COND_EXEC` 48-layer zero-split GPU speculative MoE chaining)
achieved **17 / 17** bit-exact greedy parity (`0` GPU faults) but measured
**128,322.1 ms** (`+19,600.0 ms / +18.03%`) and was excluded due to `~12.0` miss
bailouts/token (`6,667` bailouts across `557` tokens re-recording ~6x more CPU
command-stream layers) and mandatory per-layer `CS_PARTIAL_FLUSH + WB_L2 +
PFP_SYNC_ME` CP prefetch stalls; Trial **`A2`** (`a2_only_desc_fastwait_spinkick`:
startup-prewarmed `8,192`-set dual-partition persistent `VkDescriptorSet` cache
across all 49 intra-pass splits + `cumulative-compute-gl2-cache-fastwait` `32x
pause` / `50 us` micro-sleep RADV fence pacing + `1.0 ms` unlocked atomic AGC
kick-thread spin-polling in `native/driver/kick_impl32.c`) achieved **17 / 17**
exact parity at **108,674.7 ms** (`-47.4 ms`, `83,050` intra-pass descriptor
resets elided) with faster decode across every cohort (Cohort A **21.701 tok/s**,
warm-exact **27.105 tok/s**, `R2` **32.741 tok/s**, `R4` **31.944 tok/s**, `LP4`
**19.461 tok/s**); and stacking Trial **`A3`** (**`a2_a3_persistent_desc_spinkick_moe3968`**,
expanding the 3-bank Direct-RAM MoE SLRU pool from `3,712 -> 3,968` active slots
`+384 MiB` with `3,731`-slot `1.87 s` startup pre-warm while `DirectBuffer::ensure`
dynamically preserves `1,175.2 MiB >= 1,024 MiB` free OS Direct memory alongside
the 12-slot NVMe SSD prefix store) achieved **17 / 17** exact greedy parity and
lowered cold-SSD-prefix suite total by **`-3,771.8 ms` (`-3.47%`)** to
**104,950.2 ms** (`R0_cold` **3,049.9–3,089.6 ms / 15.071–15.124 tok/s**, Cohort A
mean **22.000 tok/s** cold / **22.702 tok/s** warm, warm-exact **27.355 tok/s**
cold / **29.211 tok/s** warm, `R2` **33.077–33.227 tok/s**, 0-miss warm
`R4_long_exact` **36.731 tok/s**, Cohort B multi-turn **18.477–18.680 tok/s** with
`16,375.0 ms` cold-SSD follow-up prefill, and 761-token `LP2` prefill
**27,308.4 ms / 27.87 tok/s** with `LP3`/`LP4` recovery **17.581–17.588 /
19.280–19.513 tok/s**).

Building cumulatively on `a2_a3_persistent_desc_spinkick_moe3968` (matched
cold-SSD-prefix control **104,950.2 ms**, warm-SSD **86,964.0 ms**, `139 / 139`
warm RADV shader hits), a 6-proposal lossless application-architecture redesign
campaign (`F1`–`F6`) was benchmarked sequentially on live PS5 hardware and three
0-ULP winners (`F1` + `F2` + `F4`) were integrated as
**`f1_f2_f4_wave64_fusion_ub128_async_uma64m`** (default in
`tools/build_openai_api_server.py`): (1) **`f1_wave64_mega_fusion`** (`0x3fc`
bitmask, `native/app/ps5_gdn_inplace.comp`, `native/app/ps5_gdn_gates.comp`,
`native/app/ps5_rms_norm_gated128.comp`, `native/app/ps5_q4_0_vec.comp`,
`native/app/ps5_q2_0_vec.comp`, `native/app/ps5_q2_k_vec.comp`,
`native/app/ps5_f32_vec.comp`, and `native/app/qwen_vk_fused_hooks.inc`,
**17 / 17**, **103,419.5 ms**, **`-1,530.7 ms / -1.46%`**, Cohort A **22.862 tok/s**,
Cohort B **18.897 tok/s**, `LP3`/`LP4` **17.918 / 19.972 tok/s**) replaces the
multi-node `GATED_DELTA_NET + CPY` recurrent state update across all 36 Gated
DeltaNet layers with in-place Wave64 `ps5_gdn_inplace.comp` (`-225 MiB`/token
GDDR6 recurrent-state copy traffic and `-36` `CPY` dispatches/token), fuses the
5-node GDN decay/beta gate chain into `ps5_gdn_gates.comp` and post-GDN
`rms_norm(128) * silu(gate)` into 2-barrier `ps5_rms_norm_gated128.comp`, and
expands the PS5 Wave64 shader provider from `18 -> 25` validated SPIR-V shaders
with uniform-Wave64 `Q4_0`/`Q2_0`/`Q2_K`/`F32` vector matmuls (isolating and
dropping bits `0x001` multi-token `shexp` join and `0x002` `ple_gn`/`ple_cv`
`15/17` FP reassociation drift); (2) **`f2_layer_major_ub128_zero_lmhead`**
(`native/app/qwen_vk_fused_hooks.inc`, `native/app/qwen_api_optim.h`,
`native/app/qwen_api_tail.inc`, **17 / 17**, **94,834.3 ms**, **`-8,585.2 ms`** vs
`F1` and **`-10,115.9 ms / -9.64%`** vs `main`) widens prefill execution from
`n_ubatch = 32` to `n_batch = 256, n_ubatch = 128` (`canon_chunk = 128` in
`"QWPXSSD1"`) so 48-layer MoE routing and NVMe `preadv` barrier transitions run
4x less frequently on long prompts while link-time wrappers around
`ggml_vk_mul_mat`, `ggml_vk_mul_mat_id`, and `ggml_vk_flash_attn` slice
`N > 32` dispatches into exact 32-token canonical tiles in-place (`0` extra GGML
graph nodes, invalidating `prealloc_y` cache state across slices and preserving
heap `dst->data` when `dst->view_src == dst`) and `__wrap_llama_process` +
`transform_model_graph_skip_zero_output_head` elide the 248,320-row LM-head
projection and final norm on intermediate prefill chunks (`n_outputs == 0`),
accelerating 761-token `LP2` prefill from **27,308.4 ms (27.87 tok/s, 47.34 GB
SSD upload) -> 21,834.2–21,903.9 ms (34.74–34.85 tok/s, 37.37 GB SSD upload)**
(**`-5.4 s / +24.8%`**), `R0_cold` prefill `3,049.9–3,089.6 -> 2,683.9–2,701.0 ms`,
`R3_long_retained` prefill `9,537.7 -> 8,300.0–8,339.2 ms`, and Cohort B
cold-SSD follow-up prefill `16,375.0 -> 14,454.0–14,460.3 ms`; and (3)
**`f4_two_gear_uma64m_zero_split`** (`mode = 2`, **17 / 17**, **94,666.7–94,952.5 ms**
trial / **95,061.6–95,101.9 ms** clean repo build cold SSD prefix and
**81,911.1 ms** steady-state warm SSD prefix, **`-5,052.9 ms / -5.81%`** vs
`a2_a3` warm SSD `86,964.0 ms`) enables single-submit async decode tail overlap
(`enable_single_submit_decode_tail` + RAII `DecodeAsyncGuard` fence spin-poll),
raises `ggml_app_transfer_limit` to `64 MiB` for direct AVX2 `VMOVNTDQA` UMA
checkpoint reads (`fallback_staged_reads = 33` startup-only, `0` runtime
checkpoint staging copies vs `1,023`), resets `last_total_flops = 0`
unconditionally (`vk_flop_splits = 24` startup-only, `0` runtime FLOP splits vs
`12,388`), skips `qwen_vk_backend_is_gpu_idle` sync on unchanged `SchedulerSlotMaps`
(`-8,200` `vk_sync_calls`), and expands persistent `VkDescriptorSet` pre-warming
from `8,192 -> 16,384` sets (`137 / 137` warm RADV shader hits, `0` misses),
lifting `R2` / `R4` exact-prefix decode in the 17-request suite to
**34.428–34.664 / 32.578–33.035 tok/s** and 0-miss warm exact decode to
**39.861 / 38.891 tok/s** while retaining `1,038.9 MiB >= 1,024 MiB` free OS
Direct memory and `419.0 MiB >= 264 MiB` free Flexible memory. Three remaining
proposals in the 6-proposal campaign were hardware-tested and excluded: **`F3`**
(`f3_flex_compact_6bank_moe4096`, **17 / 17**, **101,941.3 ms**, `+7,107.0 ms` vs
`F2`) staged prefix slots in Flexible memory and partitioned MoE across two
`24 + 24`-layer 3-bank pools (`4,096` slots), losing unified 48-layer SLRU
capacity sharing and shrinking Direct-RAM prefix capacity from `4 -> 3` slots
(`Cohort B` reuse `876 -> 652`, follow-up prefill `14,457.6 -> 21,286.6 ms`);
**`F5`** (`f5_subbundle_qd_spinkick_io`, **17 / 17**, **95,865.9 ms**,
`+1,199.2 ms` vs `F4`) split misses into 3 sub-bundle `preadv` requests across
7 `PAUSE`-spinning workers, contending on single-FD FreeBSD vnode locks and Zen 2
CPU/L3 cache bandwidth; and **`F6`** (`f6_selfspec_w2_ngram`, **2 / 8** smoke
parity) implemented width-2 self-speculative decode with slot-1 GDN recurrent
state snapshotting and an n-gram drafter, reaching **44.16–45.26 tok/s** on
0-miss `R2`/`R4` when drafts hit, but exhibiting `1–2 ULP` `N = 2` vs `N = 1`
graph-fusion drift (unfused `MUL_MAT_ID_MUL` and `build_hc_mix` `ggml_cont`
`gallocr` buffer shifts) and regressing `LP1_warm_1` by **`+126.9 ms`**
(`1,720.0 -> 1,846.9 ms`) even at `23 / 23 = 100%` draft acceptance (`0`
rollbacks) because `ggml_vk_mul_mat_vec_id` iterates `expert_i1 = 0..1` without
sharing MoE weight bandwidth across the 2 tokens (`0%` GDDR6 MoE bandwidth reuse
whenever the two tokens route to distinct top-6/512 experts) while adding `+240`
dispatches/pass and `+129.1 MiB` `n_rs_seq = 1` Direct VRAM.

Building on `f1_f2_f4_wave64_fusion_ub128_async_uma64m` (`95,101.9 ms` cold SSD /
`81,911.1 ms` warm SSD), six lossless (`0-ULP`, `17 / 17` exact greedy parity)
driver and server proposals were evaluated sequentially on PS5 hardware, and the
two clear winners were combined into **`qw1_qw3_ub256_wave64_gdn_conv_l2`**
(default in `tools/build_openai_api_server.py`, **17 / 17**, **90,121.0 ms**
cold-SSD-prefix [**`-4,980.9 ms / -5.24%`** vs `f1_f2_f4` and **`-14,829.2 ms /
-14.13%`** vs `a2_a3`] and **53,602.9 ms** steady-state 12-slot warm-SSD-prefix
[**`-28,308.2 ms / -34.56%`** vs `f1_f2_f4` `81,911.1 ms`!]): (1)
**`qw1_macro_prefill_ub256`** (`native/app/qwen_api_optim.h`,
`native/app/qwen_api_tail.inc`, `tools/build_openai_api_server.py`) widens
layer-major prefill sub-batching from `n_ubatch = 128 -> 256` (`n_batch = 256,
n_ubatch = 256`, `canon_chunk = 256` in `"QWPXSSD1"`) while preserving canonical
32-token in-place `mul_mat` / `mul_mat_id` / `flash_attn` slicing (`0-ULP`) and
replaces uniform `176 + 2 MiB` Direct-RAM checkpoint allocations (`712.0 MiB`
across 4 slots) with a fixed zero-fragmentation 4-tier `{166, 140, 132, 124} MiB
= 562.0 MiB` Direct-RAM pool (`-150.0 MiB`, storing 0.95 MiB vocabulary logits
inline inside `state_buf` at 64-byte alignment, selecting the smallest fitting
tier via `select_slot_for_bytes`, and relocating resident smaller snapshots out
of larger donor tiers via `relocate_slot_contents` while preserving
`canonical_32` and `ssd_persisted`). Doubling `n_ubatch` cuts 761-token `LP2`
NVMe SSD expert uploads by **`-22.2%`** (`37,370.9 -> 29,059.6 MB`) via 256-token
batch expert deduplication, accelerating cold-SSD `LP2` prefill from
**21,903.9 ms (34.74 tok/s) -> 18,998.8–19,118.4 ms (39.80–40.06 tok/s,
`+14.6% to +15.3%`)**, 246-token `R3_long_retained` prefill from **8,339.2 ->
7,340.3 ms (`-998.9 ms / -12.0%`)**, and Cohort B cold-SSD follow-up prefill from
**14,460.3 -> 13,620.8 ms (`-839.5 ms`, `876 / 1,344` reused including `MT5 = 224`
and `MT6 = 128`)**, while in steady-state warm-SSD serving the pre-allocated
`166 MiB` jumbo tier eliminates the `176 + 2 MiB` Direct-reserve rejection that
previously blocked `R3_long` and 761-token `LP2` SSD exact promotion, cutting
warm-SSD `LP2` prefill from **22,055.3 ms -> 102.7 ms (`214.8x` faster)**,
`R3_long` prefill to **84.7 ms**, and Cohort B warm-SSD follow-up prefill from
**6,121.1 -> 4,917.9 ms (`-1,203.2 ms / -19.7%`, `1,196 / 1,344` reused)** while
retaining `1,026.125 MiB >= 1,024.0 MiB` free Direct memory and `419.0 MiB >=
264.0 MiB` free Flexible memory; and (2) **`qw3_zero_ulp_gdn_conv_silu_dual_l2`**
(`native/app/ps5_gdn_conv_silu_l2_dec1.comp`,
`native/app/ps5_gdn_conv_silu_l2.comp`, `native/app/qwen_vk_fused_hooks.inc`,
**17 / 17**, single-arm **94,692.6 ms** / **`-409.3 ms`**) adds two 0-ULP Wave64
128-thread Gated DeltaNet fused shaders across all 36 GDN layers (30 total
PS5 Wave64 SPIR-V pipelines, `135 / 135` warm RADV shader cache hits, `0`
misses): `ps5_gdn_conv_silu_l2_dec1.comp` fuses 1-token in-place
`conv_states_all` shift + 4-tap explicit `fma()` `ssm_conv` + `precise` `SiLU` +
2-barrier Wave64 `subgroupShuffleXor` dual `(Q, K)` L2-norm (`1.0f / sqrt(...)`,
eliminating 3 `build_conv_state_at` dispatches, 5 shared-memory barriers, and 2
intermediate buffers per GDN layer vs `qwen_conv_norm_spirv`), and
`ps5_gdn_conv_silu_l2.comp` fuses multi-token `dot(vec4, vec4)` `ssm_conv` +
`SiLU` + 2-barrier Wave64 `subgroupShuffleXor` dual `(Q, K)` L2-norm
(`inversesqrt(...)`, collapsing 5 prefill dispatches per GDN layer into 1 and
cutting `vk_max_batch_nodes` `171 -> 166`), lifting 0-miss warm exact-prefix
decode to **41.148–41.367 tok/s (`R2`, `+0.57 to +0.79 tok/s / +1.94%`)** and
**38.700–38.864 tok/s (`R4`, `+0.37 to +0.53 tok/s / +1.39%`)**, Cohort A mean
decode to **22.860 tok/s** cold SSD (**23.581 tok/s** warm SSD), warm-exact mean
to **28.612 tok/s** cold SSD (**30.428 tok/s** warm SSD), Cohort B mean decode to
**18.610 tok/s** cold SSD (**19.336 tok/s** warm SSD), and `LP3` / `LP4` recovery
decode to **18.228 / 19.645 tok/s** (**18.135 / 19.951 tok/s** warm SSD). Four
remaining lossless proposals in the campaign were hardware-tested and excluded:
**Driver ① (`drv1_me_acquire_compute_barriers`)** (`17 / 17`, `95,242.9 ms`,
`+140.9 ms / +0.15%`, 0-miss `40.319 / 38.099 tok/s`, replacing `PFP`-engine
`PKT3_ACQUIRE_MEM` before non-predicated `PKT3_DISPATCH_DIRECT` with `ME`-engine
`ACQUIRE_MEM` proved neutral because `D3B2` already stripped CB/DB EOP waits and
`GL2` invalidations from intra-cmdbuf compute barriers); **Driver ②
(`drv2_compute_cmdbuf_state_reduction`)** (`17 / 17`, `95,085.9 ms`,
`-16.1 ms / -0.02%`, 0-miss `40.174 / 38.016 tok/s`, eliding graphics dynamic
state init on non-gfx compute cmdbufs, fast-returning repeated compute pipeline
binds, tracking compute `SH` registers, and raising `RADV_PS5_CS_INITIAL_DW`
`20 -> 64 KiDW` proved neutral because CPU command recording is already hidden
under `DecodeAsyncGuard` GPU execution); **Qwen ②
(`qw2_adaptive_multilayer_warm_decode`)** (multi-layer warm-gated speculative GPU
`slot_map` chaining via `PKT3_COND_EXEC` skips `ggml-vulkan` completion sync
packets across multi-submit async command buffers causing
`wait_for_fences_failed`, while single-submit serialized `PKT3_COND_EXEC`
[`17 / 17` parity] forfeits `DecodeAsyncGuard` CPU/GPU overlap and costs more
than `< 4 us/layer` zero-submit UMA reads); and **Qwen ④
(`qw4_per_worker_fds_lba_sorted_preadv`)** (`17 / 17`, `95,107.7 ms`,
`+5.7 ms / +0.01%`, `fallback_bundles = 0`, opening `8 x 69` independent per-lane
`O_DIRECT` descriptors with lock-free atomic spin-wake/spin-join and explicit
`(part_idx, file_offset)` sorting proved neutral because `selected` is already
monotonically ordered by `bidx`/LBA and physical NVMe DMA dominates).

## New results

Keep configuration, source/profile provenance, precision, input, output count
and cache condition with every measurement. Collect qualification hashes
separately from observer-free timing. Require actual outputs/routes, positive
source/device retirement and ordinary exit/restoration. Reuse completed cases;
add a distinct refinement or a justified comparison instead of repeating an
unchanged benchmark as a check.
