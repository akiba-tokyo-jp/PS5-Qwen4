# Project status

Status date: **2026-12-18**. All five phases (**Phase 1–5**), all quality-preserving
architectural & Tier-A speculative speedups (**① Native 1-Layer `blk.40` 1-Split GPU
`MTP2` Width-3, `<think>`-Aware 2-Way `131K` Consensus `8/12/16-gram` Hybrid Width-4,
Width-2..4 Zero-Copy `Q8_0` Joins / Wave64 GDN / `blk.40` Pre-FFN Cropping, & Wave64 GPU
`248,320`-Vocab Top-2 Argmax+Margin + `32,768`-Row `Q8_0` MTP Shortlist**, **②
Graduated `W = 8..40` Continuous GPU Multi-Layer Execution with GDN Checkpoint
Deduplication**, **③ `3,791`-Expert Direct-RAM `Q4_0` Residency (`4K`) /
`2,839`-Expert (`32K`), Flexible-RAM `68.4 MiB` 4-Lane `O_DIRECT` Shadow & Prefill-Overlap
Prefetcher, Decode-Hot & Tail-Aware Two-Tier SLRU Handoff, `"Q4COAC01"` Co-Activation
Persistence, & Zero-`vm0` `O_DIRECT` `"Q4PXSSD1"`
SSD Prefix Persistence**, and **④ `32,768` (`32K`) Autonomous-Agent Context (`Q8_0`
Trunk/MTP KV + `LLAMA_ATTN_ROT_DISABLE=1` + `n_ubatch = 512` + Inline Direct-RAM MTP
`PrefixSlot` `{572, 124} MiB` + OpenAI `role: "tool"` / `tool_calls`)**) are **complete
and verified on live PlayStation 5 hardware (`PPSA99194`, `:8087`)**.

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
| Profile A (`profile_a_q4_0`) | Production SELF (`18,731,754 B`, `sha256: 0dcd6e38381f7468d1180977cf056bd92cab355b2679df6aea5dbf658b7c0f6b`): `Q4_0` routed experts (`"Q4EXQ401"`, `1,769,472 B` stride), 100% GPU-resident 1-split `blk.40` MTP (`256` `Q4_0` experts + `Q8_0` matrices, `481.2 MiB`, `ImmutableRowCache` `tok_embd` precast + backwards-tail `O(1)` sorted `ps5_mtp_shortlist_q8_0.comp`, deferred multi-chunk prefill sync) with warm-adaptive 2-step `MTP2` (Width-3) + 2-way `131K` `tab16_` Boyer-Moore majority consensus Width-4 PLD + `Q4AM`-aware lossless greedy fallback, configurable `context_tokens` in `[256, 32768]`, `prefill_tokens` up to `512` (`n_ubatch = 512`), and `"kv_type"` (`"q8_0"` default with `LLAMA_ATTN_ROT_DISABLE=1` or `"f16"`) + Vulkan Flash Attention (`37` Wave64 shaders `< 32 KiB`), `3,535` trunk + `256` MTP = **`3,791` GPU experts** at `4K` (`2,583` trunk + `256` MTP = **`2,839` GPU experts** at `32K`), Flexible-RAM `68.4 MiB` 4-lane `O_DIRECT` Shadow & Prefill-Overlap prefetch ring (`0 B` Direct RAM) + `"Q4COAC01"` persistent Co-Activation, Decode-Hot & Tail-Aware Two-Tier SLRU Prefill→Decode handoff, `48 MiB` deduplicated GDN device checkpoint, and OpenAI `role: "tool"` / `tool_calls` compatibility |
| Cache namespaces & safety floors | `"Q4MOER01"` (8-core `preadv` boot prewarm in `1.26–1.81 s`), `"Q4COAC01"` (`40 KiB` FNV-1a64 Co-Activation persistence), `"Q4PXSSD1"` (`16 KiB`-aligned `O_DIRECT` SSD prefix persistence with `kv_q8` tag isolation, using `0` FreeBSD `vm0` kernel pages), `{152, 112, 92, 80} MiB` (`4K`) or `{572, 124, 0, 0} MiB` (`32K` inline Direct-RAM `ctx_tgt` + `logits` + `ctx_dft_` MTP state) `PrefixSlot`s, preserving **`1,038.0–1,135.4 MiB` free Direct RAM (`>= 1,024 MiB` floor)** and **`291.0–380.0 MiB` free Flexible RAM (`>= 264 MiB` floor)** |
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

1. **Prompt Prefill `tok/s` (`n_ubatch = 512`, `Q8_0` KV + 4-Lane `O_DIRECT` Next-Layer Overlap + Deferred MTP Sync)**:
   - **Cold uncached prefill**: `414` tok @ **`48.80 tok/s`** (`8.48 s`) → `1,447` tok @ **`96.70 tok/s`** (`14.96 s`, **`+71.8%`** vs `56.28`) → `2,914` tok @ **`104.41 tok/s`** (`27.91 s`, **`+73.0%`** vs `60.37`) → `6,046–9,537` tok @ **`92.69–104.23 tok/s`** (sustaining **`91.89–98.74 tok/s`** delta prefill all the way to `31,378` tokens with `89.3%` prefill prefetch hit rate and `-52.9%` fewer NVMe bundle reads).
   - **Direct-RAM `PrefixCache` hit**: `6,078` tok (`6,048` reused + `30` delta) in **`1.46 s`** (**`4,169.04 effective tok/s`**); at `32,168` prompt tokens (Agent Step 5), **`31,360` tokens restore in `87.6 ms`** (`11.28 s` total Step 5 prefill vs `129.68 s` previously — **`11.5x` faster**).
   - **NVMe SSD `"Q4PXSSD1"` `O_DIRECT` hit**: `398–1,433` tok restored in **`80.4–93.4 ms`** (**`4,952.8–15,349.4 effective tok/s`**).
2. **5 Distinct Non-Overlapping Prompts × `512–1,024` Generated Tokens (`3,840` tokens total)**:
   - **`n_ctx = 4,096` (`3,535` trunk MoE slots)**: **`26.19 tok/s` arithmetic mean** (`26.10 tok/s` weighted; range **`22.15 – 32.82 tok/s`** across Python asyncio, Japanese UMA essay, Rust lock-free ring buffer, PostgreSQL tuning, and TypeScript agent orchestrator).
   - **`n_ctx = 32,768` (`2,583` trunk MoE slots, `Q8_0` KV + 4-lane Shadow Prefetch + Decode-Hot/Tail SLRU Handoff)**: **`20.91 tok/s` arithmetic mean** (`20.68 tok/s` weighted; range **`16.81 – 24.70 tok/s`**, up **`+15.3%`** from `18.13 tok/s` mean and **`+45.6%`** on PostgreSQL `15.04 → 21.90 tok/s`).
3. **`32K+` Multi-Turn Autonomous Coding Agent Loop (`system` + `user` + `role: "tool"` batches up to `32,424` tokens, `0` MTP fallbacks)**:
   - Step 1 (`9,665` tok): prefill **`103.97 tok/s`** (`91.7 s`, down from `145.5 s`), decode **`13.80 tok/s`**
   - Step 2 (`16,230` tok, **`9,664` reused**): delta prefill **`97.89 tok/s`** (`65.8 s`, down from `106.0 s`), decode **`20.09 tok/s`** (`95/95 = 100%` MTP, `31` Width-4 steps, `56` handoff experts restored)
   - Step 3 (`24,207` tok, **`16,096` reused**): delta prefill **`95.02 tok/s`** (`84.0 s`, down from `128.2 s`), decode **`20.39 tok/s`** (`95/95 = 100%` MTP, `31` Width-4 steps, `60` handoff experts restored)
   - Step 4 (`31,507` tok, **`24,064` reused**): delta prefill **`91.42 tok/s`** (`80.0 s`, down from `118.2 s`), decode **`16.89 tok/s`** (`70/78 = 89.7%` MTP, `17` neural `MTP2`, `33` handoff experts restored)
   - **Step 5 (`32,424` tok = `32,168` prompt + `256` gen, `31,360` reused in `87.6 ms`)**: prefill **`11.28 s`** (**`11.5x` faster** than `129.68 s`), decode **`16.72 tok/s`** (`74.92%` MoE hit, `153/164 = 93.3%` MTP, **`57` neural `MTP2` accepts = `2.7x` boost** via backwards-tail shortlist, `56` handoff experts restored, exact recall of early canary `CANARY_EARLY_KEY = 739182` across `32,424` tokens), cutting total 5-turn prefill wall time from **`627.7 s` → `332.8 s` (`1.89x` faster)** while preserving **`1,038.0 MiB` free Direct RAM (`>= 1,024 MiB`)** and **`291.0 MiB` free Flexible RAM (`>= 264 MiB`)**.
