# Project status

Status date: **2026-12-18**. All five phases (**Phase 1–5**), all quality-preserving
architectural & Tier-A speculative speedups (**① Native 1-Layer `blk.40` 1-Split GPU
`MTP2` Width-3, `<think>`-Aware Consensus `8/12-gram` Hybrid Width-4, Width-2..4
Zero-Copy `Q8_0` Joins / Wave64 GDN / `blk.40` Pre-FFN Cropping, & Wave64 GPU
`248,320`-Vocab Top-2 Argmax+Margin + `32,768`-Row `Q8_0` MTP Shortlist**, **②
Graduated `W = 8..40` Continuous GPU Multi-Layer Execution with GDN Checkpoint
Deduplication**, and **③ `3,791`-Expert Direct-RAM `Q4_0` Residency (`4K`) /
`2,647`-Expert (`32K`), 2-Lane 4-Row `O_DIRECT` Shadow Router Prefetch, & Zero-`vm0`
`O_DIRECT` `"Q4PXSSD1"` SSD Prefix Persistence**), and **④ `32,768` (`32K`)
Autonomous-Agent Context (`FP16` Trunk/MTP KV + Vulkan Flash Attention + OpenAI
`role: "tool"` / `tool_calls`)** are **complete and verified on live PlayStation 5
hardware (`PPSA99194`, `:8087`)**.

Full sanitized machine-readable qualification receipts are recorded in:

* [`docs/qualification-profile-a-q4_0.json`](qualification-profile-a-q4_0.json) — `n_ctx = 4096` high-cache qualification receipt (`qwen4_q4_0_q8_top8_ub256_wave64`)
* [`docs/qualification-profile-a-32k-agent.json`](qualification-profile-a-32k-agent.json) — `n_ctx = 32768` autonomous-agent multi-turn (`32,411` tokens), `512–1,024`-token 5-prompt distinct long-generation (`4K` vs `32K`), and prompt prefill sweep receipt

## Verified PS5 hardware configuration

| Area | Status / Verified target |
| --- | --- |
| Target title / isolation | Dedicated PS5 Title `PPSA99194` (`PS5 Qwen 4 (35B-A3B)`), port `8087`, runtime `/app0/qwen4-runtime`, 100% isolated from `PPSA99191` (`:8086`), `PPSA99189`, and `PPSA99188` |
| Model pin | `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, `Qwen4MoeForConditionalGeneration` / `qwen4_moe`, `nextn_predict_layers = 1`, Apache-2.0) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`, `qw1_qw3_ub256_wave64_gdn_conv_l2`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless driver tables verified, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Profile A (`profile_a_q4_0`) | Production SELF (`18,686,554 B`, `sha256: 4f13572efd75ecdb69e4ffadf685aac1bb562f825bf3f803521b2d092d778ac4`): `Q4_0` routed experts (`"Q4EXQ401"`, `1,769,472 B` stride), 100% GPU-resident 1-split `blk.40` MTP (`256` `Q4_0` experts + `Q8_0` matrices, `481.2 MiB`, `ImmutableRowCache` `tok_embd` precast + `ps5_mtp_shortlist_q8_0.comp`) with warm-adaptive 2-step `MTP2` (Width-3) + neural-ngram consensus Width-4 PLD + `Q4AM`-aware lossless greedy fallback, configurable `context_tokens` in `[256, 32768]` with `FP16` Trunk/MTP KV caches + Vulkan Flash Attention (`37` Wave64 shaders `< 32 KiB`), `3,535` trunk + `256` MTP = **`3,791` GPU experts** at `4K` (`2,391` trunk + `256` MTP = **`2,647` GPU experts** at `32K`), 2-lane 4-row `FP16` Co-Activation Shadow Router `O_DIRECT` prefetch ring (`52 MiB`), `48 MiB` deduplicated GDN device checkpoint, and OpenAI `role: "tool"` / `tool_calls` compatibility |
| Cache namespaces & safety floors | `"Q4MOER01"` (8-core `preadv` boot prewarm in `1.26–1.81 s`), `"Q4PXSSD1"` (`16 KiB`-aligned `O_DIRECT` SSD prefix persistence using `0` FreeBSD `vm0` kernel pages), `{152, 112, 92, 80} MiB` (`4K`) or `{712, 68, 64, 64} MiB` (`32K`) Direct-RAM `PrefixSlot`s, preserving **`>= 1,080–1,106 MiB` free Direct RAM (`>= 1,024 MiB` floor)** and **`358–380 MiB` free Flexible RAM (`>= 264 MiB` floor)** |
| Guarded policy | All console execution/deployment/validation flags in [`config/development.json`](../config/development.json) remain `false`; CI / GitHub Actions remain disabled (`0` workflows) |

## Measured PlayStation 5 hardware benchmark summary (`n_ctx = 4096` high-cache mode, `temperature = 0`)

| Metric | Profile A + Routes ①–③ + Tier-A (`Q4_0`, `3,791` GPU experts — `4K`) | Profile A Initial Baseline (`d4809fc`, `3,456` slots, No MTP) |
| --- | --- | --- |
| Console package footprint (21 GGUF + 40 bundles) | `75.71 GiB` (`blk.40` quantized `Q4_0`/`Q8_0`) | `76.84 GiB` |
| GPU-resident MoE experts (`n_ctx = 4096`) | **`3,791`** (`3,535 / 10,240` trunk + `256 / 256` `blk.40` MTP) | `3,456 / 10,240` (`33.75%`) |
| Startup to `:8087` ready (warm shader cache) | **`8.3 – 12.2 s`** (`backend 82.9 ms`, `load 5.35–5.41 s`, `ctx 1.34–1.55 s`) | `10.11 s` (`load 4.93 s`, `ctx 1.50 s`) |
| Hot Direct-RAM cache peak decode (`temperature = 0`) | **`83.76 tok/s`** JSON edit (`128`-tok) / **`74.85 – 74.87 tok/s`** Thinking (`48/64`-tok; **`69.76 tok/s`** Probe 1B) / **`50.43 – 54.55 tok/s`** Ja (`64`-tok) | `51.65 tok/s` (`19.36 ms/tok`) |
| 5-Prompt Distinct Long Generation (`512–1,024` tok each, `3,840` tok total) | **`26.19 tok/s` mean (`22.15 – 32.82 tok/s`, weighted `26.10 tok/s`)** | N/A |
| Post-run free memory headroom (`Direct` / `Flexible`) | **`1,080.2 MiB` Direct free** / **`358.0 – 380.0 MiB` Flexible free** | `1.93 GiB` Direct free / `422.0 MiB` Flexible free |

## Measured `32K` (`n_ctx = 32,768`) Autonomous-Agent, Long-Generation, & Prefill benchmarks

Full receipt: [`docs/qualification-profile-a-32k-agent.json`](qualification-profile-a-32k-agent.json).

1. **Prompt Prefill `tok/s` (`n_ubatch = 256`, `FP16` KV + Vulkan Flash Attention)**:
   - **Cold uncached prefill**: `409` tok @ **`39.43 tok/s`** (`10.37 s`) → `1,446` tok @ **`56.28 tok/s`** (`25.69 s`) → `2,917` tok @ **`60.37 tok/s`** (`48.32 s`) → `6,046–9,509` tok @ **`61.29–65.36 tok/s`** (sustaining **`61.88–63.23 tok/s`** even at `31,379` tokens with zero quadratic slowdown).
   - **Direct-RAM `PrefixCache` hit**: `6,076` tok (`6,016` reused + `60` delta) in **`3.16 s`** (**`1,923.44 effective tok/s`**).
   - **NVMe SSD `"Q4PXSSD1"` `O_DIRECT` hit**: `398–1,433` tok restored in **`80.4–93.4 ms`** (**`4,952.8–15,349.4 effective tok/s`**).
2. **5 Distinct Non-Overlapping Prompts × `512–1,024` Generated Tokens (`3,840` tokens total)**:
   - **`n_ctx = 4,096` (`3,535` trunk MoE slots)**: **`26.19 tok/s` arithmetic mean** (`26.10 tok/s` weighted; range **`22.15 – 32.82 tok/s`** across Python asyncio, Japanese UMA essay, Rust lock-free ring buffer, PostgreSQL tuning, and TypeScript agent orchestrator).
   - **`n_ctx = 32,768` (`2,391` trunk MoE slots)**: **`18.13–19.10 tok/s` arithmetic mean** (`18.28–19.15 tok/s` weighted; range **`15.04 – 25.30 tok/s`** on first cold topic pass).
3. **`32K+` Multi-Turn Autonomous Coding Agent Loop (`system` + `user` + `role: "tool"` batches up to `32,411` tokens)**:
   - Step 1 (`9,637` tok): prefill `65.36 tok/s`, decode **`13.25 tok/s`**
   - Step 2 (`16,230` tok, **`9,504` reused**): delta prefill `62.22 tok/s`, decode **`20.41 tok/s`** (`93/94` MTP, `31` Width-4 steps)
   - Step 3 (`24,207` tok, **`16,096` reused**): delta prefill `62.25 tok/s`, decode **`20.52 tok/s`** (`95/95` MTP, `31` Width-4 steps)
   - Step 4 (`31,507` tok, **`24,064` reused**): delta prefill `61.88 tok/s`, decode **`20.12 tok/s`** (`95/95` MTP, `31` Width-4 steps)
   - **Step 5 (`32,411` tok = `32,155` prompt + `256` gen, `24,192` reused)**: delta prefill `61.41 tok/s`, decode **`16.37 tok/s`** (`140/154` MTP = `90.9%`, `50` `MTP2` accepts, exact recall of all module batches from `< 1K` through `> 32K`), preserving **`1,106.0 MiB` free Direct RAM (`>= 1,024 MiB`)** and **`358.0 MiB` free Flexible RAM (`>= 264 MiB`)**.
