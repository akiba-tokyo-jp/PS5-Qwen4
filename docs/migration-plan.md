# Migration and implementation plan (`PS5-Qwen-Flash-Next` -> `PS5-Qwen4`)

This plan ports the production PS5 inference stack from `PS5-Qwen-Flash-Next`
(`33121b844490304ec308f8e9d62b0cdb009335ec`) and `PS5-Vulkan-Inference`
(`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`) to `Qwen/Qwen4-35B-A3B`
(`c93e56b88723044caa5fb44d752795e41f7a0cc8`).

## Phase 1: Model acquisition, BF16/I64 provenance & `qwen4_moe` GGUF bundle tooling

1. Port `tools/fetch_engine.py` and `tools/qwen4.py` (`prepare` / `download` /
   `convert`) for `Qwen/Qwen4-35B-A3B` (33 safetensors shards, `56,823,261,808`
   BF16 + `35` exact `I64` PLE hash tensors, Apache-2.0).
2. Rebase `patches/llama/` (5 patches) and `patches/native-model-io/` (7 patches)
   onto upstream `llama.cpp` `qwen4exp` supporting `Qwen4MoeForConditionalGeneration`
   (`model_type = "qwen4_moe"`, `make_ngram_vocab_size_divisible_by = 512`,
   #34461 HC norm device pinning), keeping bounded owned PLE/expert I/O intact.
3. Build `Gate/Up Q2_K` + `Down Q2_0` (and candidate `IQ2` comparison arm)
   contiguous-LBA routed-expert bundle packer (`10,240` experts x `960 KiB`,
   canary-sealed with `"Q4MOER01"` residency metadata).

## Phase 2: Wave64 `gfx1013` shader & graph-hook adaptation

Adapt the 30 SPIR-V-validated Wave64 compute pipelines (`native/app/ps5_*.comp`
and `native/app/qwen_vk_fused_hooks.inc`) to `Qwen4-35B-A3B` dimensions while
keeping every hot shader `< 32 KiB` SPIR-V (RDNA 2 SQC I-cache budget):

1. **`ps5_topk_moe_exact.comp`**: Specialize for `n_expert = 256` (`4` logits
   per Wave64 lane instead of `8`) and unmodified `n_expert_used = 8` (plus
   optional cache-aware routing arm with explicit disclosure).
2. **`ps5_rms_norm.comp` & resident matvec pair-joining**: Add `ncols == 2048`
   specialization (`hidden_size = 2048`) alongside `ncols <= 128`, and update
   zero-copy adjacent `Q8_0`/`Q4_0` projection pair joins for 40 layers.
3. **5 Fused GDN Wave64 pipelines** (`ps5_gdn_conv_silu_l2_dec1.comp`,
   `ps5_gdn_conv_silu_l2.comp`, `ps5_gdn_inplace.comp`, `ps5_gdn_gates.comp`,
   `ps5_rms_norm_gated128.comp`): Update `linear_num_value_heads` from `48` to
   `32` (`d_inner = 4096`, `conv_dim = 8192`) across `30` GDN layers; `head_dim = 128`
   and `conv_kernel = 4` remain unchanged.
4. **PLE & QSA hooks** (`ple_precast_fusion.inc`, `build_qsa_sel`): Adapt
   `ple_embed_dim = 2048`, `hc_dim = 8192` (`4 x 2048`), and `10` QSA layers
   (`16` query heads, `2` KV heads, `head_dim = 256`, `kpool = 4`, `top_k = 2048`).

## Phase 3: Direct-RAM 3-bank MoE cache (`6,144` slots) & PrefixSlot re-tiering

1. **MoE Cache (`direct_gpu_bundle_io.inc`, `scheduler_slot_maps.h`)**:
   Configure 3 Direct-RAM banks (`2,048` slots x `960 KiB` = `1.875 GiB` per
   bank `<= 1.987 GiB`, `6,144 / 10,240` slots = `60.0%` total model residency)
   with LBA-sorted `O_DIRECT preadv` startup pre-warm and `"Q4MOER01"` persistence.
2. **Tiered Prefix Cache (`qwen_api_optim.h`)**:
   Re-price Direct-RAM `PrefixSlot` tiers around the `-44.4%` smaller GDN F32
   recurrent state (`60.0 MiB` base vs `108.0 MiB`) and 10-layer QSA KV cache,
   evaluating two distinct refinement scopes:
   - **Scope A (`n_ctx = 2048`, expanded slot count / headroom)**
   - **Scope B (`n_ctx = 4096`–`8192` extended context window)**
   while strictly maintaining `>= 1,024 MiB` Direct and `>= 264 MiB` Flexible
   free OS reserves and 12-slot `"Q4PXSSD1"` NVMe SSD prefix persistence.

## Phase 4: Standalone SELF link (`PPSA99194`), host C++20 probes & console qualification

1. Port `tools/build_openai_api_server.py` using the Windows cross-toolchain
   (`llvm-mingw`, `ps5-sdk-radv`, `shaderc-clang64`) and static RADV archive
   from `PS5-Vulkan-Inference` (`cumulative-compute-gl2-cache-fastwait`,
   dedicated Blake3 `RADV_PS5_PROFILE_CACHE_ID`), targeting Title `PPSA99194`
   and port `8087` (`PS5_operations: 0` during build).
2. Pass all offline Python and `clang++` C++20 contract tests (symbol parity,
   673 driver tables, SELF segment audit, namespace isolation from `PPSA99191`).
3. Only under explicit operator authorization and fresh console observations,
   run numerical parity, memory reserve admission, ordinary-close verification,
   and the 17-request HTTP/SSE benchmark suite (reporting cold, retained, and
   exact-prefix `(generated_tokens - 1) * 1000 / decode_ms` separately).
