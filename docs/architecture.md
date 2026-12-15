# Architecture

The PS5 executes learned `Qwen4-35B-A3B` inference natively on its AMD RDNA 2
(`gfx1013`) GPU and shared 16 GB GDDR6 unified memory. The Windows host
authenticates and prepares model bundles, cross-compiles the native signed SELF
(`eboot.bin` for Title `PPSA99194`), and runs offline contract tests. The PC is
never an inference fallback.

## Inherited & adapted stack (`PS5-Vulkan-Inference` + `PS5-Qwen-Flash-Next`)

```mermaid
flowchart LR
    PC["Windows Host: verify, convert & cross-build"] --> SSD["PS5 NVMe SSD: 40-part Q4EXQ401/Q4EXQ201 bundles + BF16 PLE + Q4PXSSD1"]
    SSD -->|"8-core O_DIRECT preadv scatter-DMA"| MOE["3-Bank Direct-RAM MoE Cache (3,456 Q4_0 or 6,144 Q2 slots, <= 1.898 GiB/bank)"]
    SSD -->|"Bounded owned reads + ImmutableRowCache (256B/4096B)"| PLE["Layer-2 PLE Lookup & Precast Fusion"]
    PFX["4-Slot Direct-RAM (436 MiB) + 12-Slot Q4PXSSD1 Prefix Cache"] <--> VK["Patched llama.cpp qwen4exp + 35 Wave64 Pipelines (< 32 KiB each)"]
    MOE --> VK
    PLE --> VK
    VK --> RADV["Static PS5 RADV (cumulative-compute-gl2-cache-fastwait, 673 lossless tables)"]
    RADV --> API["Headless OpenAI HTTP/SSE Server (:8087, qwen4-35b-a3b) & Monitor"]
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
   - **Profile A (`profile_a_q4_0` — Primary Production)**: `Q4_0` routed
     experts (`589,824 B`/matrix = `36 x 16 KiB`, `1,769,472 B` stride = `108 x 16 KiB`,
     `0` padding, `"Q4EXQ401"` 40-part bundles, `16.875 GiB` on SSD). Three
     Direct-RAM role banks hold **`3,456 / 10,240` slots (`33.75%` residency,
     `1.898 GiB < 1.987 GiB < 2.00 GiB` per bank, `5.70 GiB` total)**.
   - **Profile B (`profile_b_q2` — High-Residency Comparison)**: `Gate/Up Q2_K`
     (`344,064 B` = `21 x 16 KiB`) + `Down Q2_0 MSE` (`294,912 B` = `18 x 16 KiB`),
     `983,040 B` stride (`60 x 16 KiB`, `0` padding, `"Q4EXQ201"` 40-part bundles,
     `9.375 GiB` on SSD). Three Direct-RAM role banks hold **`6,144 / 10,240`
     slots (`60.00%` residency, `1.875 GiB` per bank, `5.625 GiB` total)**.
   - Both profiles keep all resident GPU matrices (`2.35 GiB`) in `Q8_0`,
     preserve `>= 1,024 MiB` Direct and `>= 264 MiB` Flexible free OS reserves,
     and persist hot SLRU slots across reboots via `"Q4MOER01"`.
3. **Gated DeltaNet & QSA State (`-44.4%` recurrent state, `-126 MiB` `PrefixSlot` pool)**:
   - GDN uses `16` key/query heads (`dim = 128`) and `32` value heads
     (`dim = 128`, `d_inner = 4096`, `conv_kernel = 4`). Per-sequence F32
     recurrent state across `30` GDN layers is `60.00 MiB` (`62.91 MiB` total
     fixed base including conv states, down from `112.76 MiB`).
   - With `~21.25 KiB/token` across the `10` QSA layers (`85.0 MiB` at `4,096`
     tokens) + `0.95 MiB` inline FP32 logits, full `4,096`-token snapshots take
     `148.9 MiB`. Re-tiering the 4 Direct-RAM `PrefixSlot` `large_floor`s to
     `{152, 112, 92, 80} MiB` (`436 MiB` total vs `562 MiB`) saves `126 MiB`
     Direct-RAM while backing 12 persistent NVMe SSD slots under `"Q4PXSSD1"`.
4. **Layer-2 PLE (`ple_layer_ids = [2]`)**:
   - `ngram_size = 3`, `heads_per_ngram = 8`, `ple_embed_dim = 2048`,
     `embedding_length_per_layer_input = 128` (`256 B` BF16 rows cached in
     `ImmutableRowCache` alongside `4096 B` `token_embd` rows),
     `ngram_vocab_size_base = 10,000,000`, `make_ngram_vocab_size_divisible_by = 512`,
     `split_ngram_parts = 128`, `ple_conv_kernel_size = 4` (`38.15 GiB` unmodified `BF16`).
