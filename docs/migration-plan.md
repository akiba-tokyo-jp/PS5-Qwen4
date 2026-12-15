# Migration and implementation plan (`PS5-Qwen-Flash-Next` -> `PS5-Qwen4`)

This roadmap ports and adapts the production PS5 inference stack from
`PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`) and
`PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`) to
`Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`). All four
host engineering phases are implemented and verified offline.

## Phase 1 (Completed): Model acquisition, BF16/I64 provenance & `qwen4_moe` bundle tooling

1. Implemented `tools/qwen4.py` (`prepare` / `download` with multi-chunk TLS
   short-read retry + optional `HF_TOKEN` / `hf_xet` acceleration) and
   `tools/convert_qwen4.py` (`compile-encoders`, `audit-plan`, `convert-bf16`,
   `pack-profile`) for `Qwen/Qwen4-35B-A3B` (33 shards, `56,823,261,808` BF16 +
   `35` exact `I64` PLE hash constants, `1,054` text-lane tensors).
2. Authored `patches/llama/0006-qwen4-moe-vocab-and-hc-norm.patch` supporting
   `Qwen4MoeForConditionalGeneration` (`model_type = "qwen4_moe"`,
   `make_ngram_vocab_size_divisible_by = 512`, `#34461` HC norm device pinning).
3. Implemented `native/qwen4/qwen4_bundle_layout.h` for zero-padding `16 KiB`
   `O_DIRECT`-aligned 40-part (`part-000..039.bin`) expert bundles under both
   Profile A (`"Q4EXQ401"`, `Q4_0`, `1,769,472 B` stride) and Profile B
   (`"Q4EXQ201"`, `Q2_K` + `Q2_0 MSE`, `983,040 B` stride).

## Phase 2 (Completed): Wave64 `gfx1013` shader & graph-hook adaptation

1. **`ps5_rms_norm.comp`**: Added `rms_norm_le256` (`26,608 B`) and unified
   `rms_norm_eq2048_2560` (`29,588 B`), keeping all 35 Wave64 SPIR-V binaries
   strictly below the `32,768 B` RDNA 2 SQC instruction cache ceiling.
2. **`ps5_q4_0_vec.comp` & `ps5_topk_moe_exact.comp`**: Wired `MUL_MAT_ID`
   `Q4_0` Wave64 subgroup shaders (`16,608 B` / `18,180 B`) and 0-ULP single-split
   `topk_moe_f32` decode routing for `n_expert == 256` (`4` logits/lane) with
   unmodified `Top-8` expert selection.
3. **40-layer `LLM_TYPE_35B_A3B`, 32-V-head GDN & 3-way QSA `wq+wk+wv` join**:
   Adapted `transform_model_graph_qwen4_geometry_and_hc_norm` and 3-way zero-copy
   adjacent `Q8_0` QSA projection joining (`qwen4_model_graph.o` & `qwen4_graph.o`
   verified for `x86_64-sie-ps5`).

## Phase 3 (Completed): Direct-RAM MoE cache (`3,456` / `6,144` slots) & `PrefixSlot` re-tiering

1. **MoE Cache & 8-core `O_DIRECT` DMA**: Generalized `direct_gpu_bundle_io.inc`,
   `scheduler_slot_maps.h` (`1,024 B/layer` upload), `moe_residency_codec.h`
   (`"Q4MOER01"`, up to `10,240` entries), `completed_expert_routes.cpp`, and
   SLRU quota gates for `3,456` (`Q4_0`, `33.75%`) and `6,144` (`Q2`, `60.00%`)
   active slots across the 3 Direct-RAM role banks (`<= 1.898 GiB < 1.987 GiB`/bank).
2. **Tiered Prefix Cache (`qwen_api_optim.h`)**: Re-tiered the 4 Direct-RAM
   `PrefixSlot` floors to `{152, 112, 92, 80} MiB` (`436 MiB` total, saving
   `126 MiB` Direct-RAM while fitting full `4,096`-token context + inline FP32
   logits in `slots_[0]`) and isolated the 12-slot NVMe SSD store under `"Q4PXSSD1"`.

## Phase 4 (Completed on Host): Standalone `PPSA99194` SELF builder, Web UI & host verification

1. Implemented `tools/build_qwen4_openai_server.py` and
   `transform_qwen4_candidate_entry`, linking against `PS5-Vulkan-Inference`
   (`cumulative-compute-gl2-cache-fastwait`, 673 lossless driver tables,
   dedicated `ps5-qwen4-cumulative-compute-gl2-cache-fastwait-d60e61b0912be441`
   `RADV_PS5_PROFILE_CACHE_ID`) to emit signed `eboot.bin` SELFs for both
   Profile A and Profile B (`PS5_operations: 0`).
2. Extended `ImmutableRowCache` to cache Qwen4 `256 B` PLE and `4096 B`
   `token_embd` BF16 rows, auto-opened 40-part `O_DIRECT` expert bundles in
   `qwen_api_tail.inc`, and updated `web/` telemetry for `PPSA99194` (`:8087`).
3. Console deployment, numerical parity on hardware, and 17-request HTTP/SSE
   benchmarking remain gated behind explicit owner authorization and fresh
   console observations once shard acquisition and GGUF packing finish.
