# Architecture

The PS5 executes learned `Qwen4-35B-A3B` inference natively on its AMD RDNA 2
(`gfx1013`) GPU and shared 16 GB GDDR6 unified memory. The Windows host
authenticates and prepares model bundles, cross-compiles the native SELF
(`eboot.bin`), and runs offline contract tests. The PC is never an inference
fallback.

## Inherited stack (`PS5-Vulkan-Inference` + `PS5-Qwen-Flash-Next`)

```mermaid
flowchart LR
    PC["Windows Host: verify, convert & cross-build"] --> SSD["PS5 NVMe SSD: Qwen4-35B-A3B bundles + PLE + Q4PXSSD1"]
    SSD -->|"O_DIRECT preadv scatter-DMA"| MOE["3-Bank Direct-RAM MoE Cache (6,144 / 10,240 slots, <= 1.987 GiB/bank)"]
    SSD -->|"Bounded owned reads (no unbounded mmap)"| PLE["Layer-2 PLE Lookup & Precast Fusion"]
    PFX["Tiered Direct-RAM + 12-Slot NVMe Prefix Cache"] <--> VK["Patched llama.cpp qwen4exp + 30 Wave64 Pipelines"]
    MOE --> VK
    PLE --> VK
    VK --> RADV["Static PS5 RADV (cumulative-compute-gl2-cache-fastwait)"]
    RADV --> API["Headless OpenAI HTTP/SSE Server (:8087) & Monitor"]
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
     `hc_dim = 8192`).
2. **Routed & Shared MoE (`256` routed + `1` shared expert/layer, `interm = 512`)**:
   - `40 x 256 = 10,240` total routed experts (`3,145,728` parameters/expert;
     `32.21B` total routed parameters) with top-`8` routing (`num_experts_per_tok = 8`).
   - Under `Gate/Up Q2_K` (`672 KiB`) + `Down Q2_0` (`288 KiB`), each routed
     expert slot occupies **`960 KiB` (`983,040 B`)**.
   - Three Direct-RAM banks (`<= 1.987 GiB < 2.00 GiB` per bank, `2,048` slots
     per bank = `1.875 GiB`/bank, `5.625 GiB` total) hold **`6,144 / 10,240`
     routed experts (`60.0%` residency)** while strictly preserving the
     `>= 1,024 MiB` Direct and `>= 264 MiB` Flexible OS reserve floors.
3. **Gated DeltaNet & QSA State (`-44.4%` recurrent state per slot)**:
   - GDN uses `16` key/query heads (`dim = 128`) and `32` value heads
     (`dim = 128`, `d_inner = 4096`, `conv_kernel = 4`). Per-sequence F32
     recurrent state across `30` GDN layers is `30 x 32 x 128 x 128 x 4 B = 60.0 MiB`
     (down from `108.0 MiB` in 48-layer `Qwen3.8-Flash-Next`).
   - QSA uses `16` query heads, `2` KV heads (`head_dim = 256`, `sigmoid`
     output gate, `partial_rotary_factor = 0.25`, `mrope_section = [11, 11, 10]`)
     and Lightning Indexer (`4` heads, `dim = 128`, `budget = 2048`,
     `compress_ratio = 4`).
4. **Layer-2 PLE (`ple_layer_ids = [2]`)**:
   - `ngram_size = 3`, `heads_per_ngram = 8`, `ple_embed_dim = 2048`,
     `ngram_vocab_size_base = 10,000,000`, `make_ngram_vocab_size_divisible_by = 512`,
     `split_ngram_parts = 128`, `ple_conv_kernel_size = 4`.
   - Unbounded file `mmap` remains prohibited on PS5 unified memory; PLE uses
     the bounded owned-read and precast-fusion lineage from `PS5-Qwen-Flash-Next`.
