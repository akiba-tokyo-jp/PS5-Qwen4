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
    SSD -->|"8-core O_DIRECT preadv scatter-DMA + 2-lane Shadow Prefetch"| MOE["3-Bank Direct-RAM MoE Cache (3,535 @ 4K / 2,391 @ 32K trunk + 256 MTP Q4_0 experts)"]
    SSD -->|"Bounded owned reads + 42.1 MiB Flexible mmap ImmutableRowCache"| PLE["Layer-2 PLE Lookup & Precast Fusion"]
    PFX["4-Slot Direct-RAM (436–908 MiB) + O_DIRECT Q4PXSSD1 Prefix Cache"] <--> VK["Patched llama.cpp qwen4exp + FP16 Flash-Attn + 37 Wave64 Pipelines (< 32 KiB each)"]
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
     experts)** at `n_ctx = 4,096`, or **`2,391 / 10,240` unified trunk slots
     (`2,647` total GPU-resident `Q4_0` experts)** at `n_ctx = 32,768` (`32K`
     autonomous-agent mode).
   - All resident GPU matrices (`2.35 GiB`) use `Q8_0`, preserving `>= 1,024 MiB`
     Direct and `>= 264 MiB` Flexible free OS reserves while persisting hot SLRU
     slots across reboots via `"Q4MOER01"`.
3. **Gated DeltaNet & `FP16` Flash-Attention QSA State (`4K`–`32K` scaling)**:
   - GDN uses `16` key/query heads (`dim = 128`) and `32` value heads
     (`dim = 128`, `d_inner = 4096`, `conv_kernel = 4`). Per-sequence F32
     recurrent state across `30` GDN layers is `60.00 MiB` (`~63.5 MiB` total
     fixed base including conv states), remaining strictly $O(1)$ regardless of
     context length.
   - Both Trunk (`10` QSA layers, `20.0 KiB/token`) and MTP `blk.40`
     (`2.0 KiB/token`) use lossless **`FP16` KV caches with Vulkan Flash
     Attention enabled** (`80.0 MiB` trunk + `8.0 MiB` MTP at `4,096` tokens;
     `640.0 MiB` trunk + `64.0 MiB` MTP at `32,768` tokens, with zero $O(N^2)$
     KQ score matrix bloat).
   - At `n_ctx <= 4,096`, the 4 Direct-RAM `PrefixSlot` `large_floor`s use
     `{152, 112, 92, 80} MiB` (`436 MiB` total). At `n_ctx = 32,768`,
     `slots_[0..3]` scale automatically to `{712, 68, 64, 64} MiB` (`908 MiB`
     cap) so multi-turn autonomous-agent sessions (`role: "tool"` / `tool_calls`)
     reuse `24K–31K+` `canonical_32` prefix tokens in `~107 ms`, while
     `16 KiB`-aligned `O_DIRECT` `"Q4PXSSD1"` SSD persistence consumes `0`
     FreeBSD `vm0` kernel buffer-cache pages.
4. **Layer-2 PLE (`ple_layer_ids = [2]`)**:
   - `ngram_size = 3`, `heads_per_ngram = 8`, `ple_embed_dim = 2048`,
     `embedding_length_per_layer_input = 128` (`256 B` BF16 rows cached in
     `42.1 MiB` Flexible-RAM `ImmutableRowCache` alongside `4096 B` `token_embd`
     rows), `ngram_vocab_size_base = 10,000,000`,
     `make_ngram_vocab_size_divisible_by = 512`, `split_ngram_parts = 128`,
     `ple_conv_kernel_size = 4` (`38.15 GiB` unmodified `BF16`).
