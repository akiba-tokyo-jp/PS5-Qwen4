# Architecture

The PS5 executes learned `Qwen4-35B-A3B` inference natively on its AMD RDNA 2
(`gfx1013`) GPU and shared 16 GB GDDR6 unified memory. The Windows host
authenticates and prepares model bundles, cross-compiles the native signed SELF
(`eboot.bin` for Title `PPSA99194`), and runs offline contract tests. The PC is
never an inference fallback.

## Inherited & adapted stack (`PS5-Vulkan-Inference` + `PS5-Qwen-Flash-Next`)

```mermaid
flowchart LR
    PC["Windows Host: verify, convert & cross-build"] --> SSD["PS5 NVMe SSD: 40-part Q4EXQ401 bundles + BF16 PLE + O_DIRECT Q4PXSSD1"]
    SSD -->|"8-core O_DIRECT preadv + 40 Dedicated Shadow FDs + Flexible-RAM 4-lane Prefetch"| MOE["3-Bank Direct-RAM MoE Cache (3,535 @ 4K / 2,663 @ 32K trunk + 256 MTP Q4_0 experts)"]
    SSD -->|"128-FD 77-Part Zero-Gap Prewarm + 42.1 MiB Flexible mmap ImmutableRowCache"| PLE["Layer-2 PLE Lookup & Precast Fusion"]
    PFX["Direct-RAM (436–572 MiB inline MTP) + O_DIRECT Q4PXSSD1 Prefix Cache"] <--> VK["Patched llama.cpp qwen4exp + Q8_0/FP16 Flash-Attn + ubatch 512 + 37 Wave64 Pipelines (< 32 KiB each)"]
    MOE --> VK
    PLE --> VK
    VK --> RADV["Static PS5 RADV (cumulative-compute-gl2-cache-fastwait, 673 lossless tables)"]
    RADV --> API["Headless OpenAI & Tool-Calling HTTP/SSE Server (:8087, qwen4-35b-a3b, up to 32K ctx)"]
```

## Exact `Qwen4-35B-A3B` geometry and memory pricing

`Qwen/Qwen4-35B-A3B` uses the `qwen4exp` graph in `llama.cpp` (`56,823,261,808`
BF16 parameters + `35` exact `I64` PLE hash constants across 33 safetensors
shards):

1. **Decoder Backbone (`40` layers, `hidden_size = 2048`, `vocab_size = 248,320`)**:
   - 10 repeating 4-layer macro-blocks: 3 Gated DeltaNet (`linear_attention`)
     layers followed by 1 Qwen Sparse Attention (`full_attention`) layer
     (`30` GDN + `10` QSA).
   - 4-stream Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`,
     `hc_dim = 8192`) with device-pinned HC RMSNorm (`#34461`).
2. **Routed & Shared MoE (`256` routed + `1` shared expert/layer, `interm = 512`)**:
   - `40 x 256 = 10,240` total routed experts (`3,145,728` parameters/expert;
     `32.21B` total routed parameters) with unmodified `Top-8` routing
     (`num_experts_per_tok = 8`) executed in a single 0-ULP Wave64
     `topk_moe_f32` dispatch (`4` logits/lane).
   - **Profile A (`profile_a_q4_0` — Production Target, `4K`–`32K` Context)**:
     `Q4_0` routed experts (`589,824 B`/matrix = `36 x 16 KiB`, `1,769,472 B`
     stride = `108 x 16 KiB`, `0` padding, `"Q4EXQ401"` 40-part bundles,
     `16.875 GiB` on SSD) plus 100% GPU-resident 1-split `blk.40` 1-layer MTP
     (`256` `Q4_0` experts + `Q8_0` matrices, `481.2 MiB`). Three Direct-RAM
     role banks scale dynamically with `context_tokens` (`256..32,768`):
     **`3,535 / 10,240` unified trunk slots (`3,791` total GPU-resident `Q4_0`
     experts)** at `n_ctx = 4,096`, or **`2,663 / 10,240` unified trunk slots
     (`2,919` total GPU-resident `Q4_0` experts)** at `n_ctx = 32,768` (`32K`
     autonomous-agent mode with `Q8_0` KV + `n_ubatch = 512` + single-large `572 MiB` `PrefixSlot`).
   - All resident GPU matrices (`2.35 GiB`) use `Q8_0`, preserving `>= 1,024 MiB`
     Direct and `>= 264 MiB` Flexible free OS reserves while persisting hot SLRU
     slots and cross-layer Co-Activation probabilities across reboots via
     `"Q4MOER01"` and `"Q4COAC01"`.
3. **Gated DeltaNet & `Q8_0` / `FP16` Flash-Attention QSA State (`4K`–`32K` scaling)**:
   - GDN uses `16` key/query heads (`dim = 128`) and `32` value heads
     (`dim = 128`, `d_inner = 4096`, `conv_kernel = 4`). Per-sequence F32
     recurrent state across `30` GDN layers is `60.00 MiB` (`~63.5 MiB` total
     fixed base including conv states), remaining strictly $O(1)$ regardless of
     context length.
   - Both Trunk (`10` QSA layers) and MTP `blk.40` (`1` QSA layer) support
     configurable **`Q8_0` KV caches (`"kv_type": "q8_0"`, default, `~10.6 KiB/tok`
     trunk + `~1.1 KiB/tok` MTP = `~374 MiB` at `32,768` tokens, paired with
     `LLAMA_ATTN_ROT_DISABLE=1` to skip host Hadamard rotations and preserve
     3-way QKV `Q8_0` joins)** or `FP16` KV caches (`"f16"`, `704 MiB` at `32K`)
     with **Vulkan Flash Attention enabled** and `n_ubatch = 512` (`256` on MTP).
   - At `n_ctx <= 4,096`, the 4 Direct-RAM `PrefixSlot` `large_floor`s use
     `{152, 112, 92, 80} MiB` (`436 MiB` total). At `n_ctx = 32,768` (`Q8_0` KV),
     `slots_[0..3]` consolidate automatically to `{572, 0, 0, 0} MiB` by default
     (or `{572, 124, 0, 0} MiB` when `"prefix_multi_slot_32k": true`, packing
     both `ctx_tgt` and `ctx_dft_` MTP states inline inside Direct RAM so
     Flexible RAM consumption is `0 B` and MTP fallback count is `0`), freeing
     `124 MiB` Direct RAM for `+80` extra GPU-resident Trunk MoE slots while
     multi-turn autonomous-agent sessions (`role: "tool"` / `tool_calls`)
     advance `slots_[0]` forward up to `32,160` tokens and reuse `31,360`
     `canonical_32` prefix tokens in **`86.8 ms`**, and `16 KiB`-aligned
     `O_DIRECT` `"Q4PXSSD1"` SSD persistence (`kv_q8` bit-tagged) consumes `0`
     FreeBSD `vm0` kernel buffer-cache pages.
4. **Layer-2 PLE (`ple_layer_ids = [2]`, 77-Part 128-FD Zero-Gap Prewarm)**:
   - `ngram_size = 3`, `heads_per_ngram = 8`, `ple_embed_dim = 2048`,
     `embedding_length_per_layer_input = 128` (`256 B` BF16 rows cached in
     `42.1 MiB` Flexible-RAM `ImmutableRowCache` alongside `4096 B` `token_embd`
     rows, backed by a 128-handle `O_DIRECT` shard FD cache and O(1) 77-part
     zero-gap `StreamingReadPool` batch prewarming in `set_input`),
     `ngram_vocab_size_base = 10,000,000`,
     `make_ngram_vocab_size_divisible_by = 512`, `split_ngram_parts = 128`,
     `ple_conv_kernel_size = 4` (`38.15 GiB` unmodified `BF16`).
