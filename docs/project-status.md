# Project status

Status date: **2026-12-18**. All five phases (**Phase 1–5**) plus all quality-preserving
architectural and multi-token speculative speedups (**① Native 1-Layer `blk.40`
2-Step `MTP2` Width-3, `<think>`-Aware Conflict-Poisoned `8/12-gram` Hybrid
Width-4, Width-2..4 Zero-Copy `Q8_0` Joins / Wave64 GDN / `blk.40` Pre-FFN Row
Cropping, & Wave64 GPU `248,320`-Vocab Top-2 Argmax+Margin Reduction**, **② All-Hit
Layer `W = 40` Continuous GPU Multi-Layer Execution (Width 1–4)**, and **③
`3,719`-Expert Direct-RAM `Q4_0` Residency, Adaptive SLRU (`floor / 2`),
`Q4PXSSD1` MTP Persistence, & Cold-Gated `FP16` Shadow Router `O_DIRECT`
Prefetch**) are **complete and verified on live PlayStation 5 hardware
(`PPSA99194`, `:8087`)**.

Full sanitized machine-readable qualification receipt is recorded in:

* [`docs/qualification-profile-a-q4_0.json`](qualification-profile-a-q4_0.json) — Production target (`qwen4_q4_0_q8_top8_ub256_wave64`, `3,463` trunk slots + `256` GPU-resident `blk.40` MTP experts = **`3,719` GPU-resident `Q4_0` experts**)

## Verified PS5 hardware configuration

| Area | Status / Verified target |
| --- | --- |
| Target title / isolation | Dedicated PS5 Title `PPSA99194` (`PS5 Qwen 4 (35B-A3B)`), port `8087`, runtime `/app0/qwen4-runtime`, 100% isolated from `PPSA99191` (`:8086`), `PPSA99189`, and `PPSA99188` |
| Model pin | `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, `Qwen4MoeForConditionalGeneration` / `qwen4_moe`, `nextn_predict_layers = 1`, Apache-2.0) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`, `qw1_qw3_ub256_wave64_gdn_conv_l2`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless driver tables verified, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Profile A (`profile_a_q4_0`) | Production SELF (`18,581,642 B`, `sha256: d1ab107aa738efcac26657459bd28d81530485af838fe772c99bb97e436fe1cf`): `Q4_0` routed experts (`"Q4EXQ401"`, `1,769,472 B` stride), 100% GPU-resident `blk.40` 1-layer MTP (`256` `Q4_0` experts + `Q8_0` matrices, `481.2 MiB`) with warm-window-adaptive 2-step `MTP2` (Width-3, `96.6%–97.7%` Step-2 acceptance) + `<think>`-aware conflict-poisoned `8/12-gram` hybrid drafting (Width-4, `91.7%–92.0%` precision) + `blk.40` pre-FFN `inp_out_ids` row cropping, Width-2..4 zero-copy strided `Q8_0` projection joins (`-93` `MUL_MAT`/step), 1..4-token in-place Wave64 GDN `conv1d+SiLU+Dual-L2` (`ps5_gdn_conv_silu_l2_dec1.comp`), 0-ULP Wave64 GPU `248,320`-vocab Top-2 Argmax+Margin reduction (`ps5_argmax_margin.comp`, `4,112 B/tok` `"Q4AM"` readback, `-64.0%` UMA bytes, 36 Wave64 shaders `< 32 KiB`), `Q8_0` resident, `BF16` PLE/embd (4-FD parallel `O_DIRECT` + `42.1 MiB` Flexible-RAM `mmap` 4-way `ImmutableRowCache` holding `65,536` PLE + `4,096` embd rows), `3,463` unified 40-layer trunk slots (`floor / 2 = 43` adaptive SLRU + Strata-inspired prefill Probation guard + `O(1)` `2,560`-key decode protection) + `256` MTP experts (**`3,719` GPU-resident `Q4_0` experts**), Direct-memory WB `FP16` multi-token + cross-layer Co-Activation Shadow Router `O_DIRECT` prefetch ring (`52 MiB`), zero-split GPU cache-aware `Top-8` (`n_tokens <= 4`), graduated `W = 8..40` continuous GPU execution |
| Cache namespaces | `"Q4MOER01"` (8-core `preadv` boot prewarm verified at `3.38 GB/s`), `"Q4PXSSD1"` (12-slot NVMe SSD prefix store with backward-compatible `mtp_state` + `mtp_pending_h` persistence), `{152, 112, 92, 80} MiB` Direct-RAM `PrefixSlot`s (`436 MiB` total, `1.015 GiB` Direct-RAM headroom remaining after full MTP + `72 MiB` continuous checkpoint + `52 MiB` shadow prefetch ring) |
| Guarded policy | All console execution/deployment/validation flags in [`config/development.json`](../config/development.json) remain `false`; CI / GitHub Actions remain disabled (`0` workflows) |

## Measured PlayStation 5 hardware benchmark summary (`n_ctx = 4096`, `n_ubatch = 256`, `temperature = 0`)

Profile A with Routes ①–③ (`3,719` GPU-resident `Q4_0` experts + lossless `blk.40` Width-2 MTP + `W = 40` continuous GPU decode) was qualified on PS5 hardware from a clean cold baseline (`prewarmed_slots = 0`, `ssd_hits = 0`), followed by a warm reboot (`Q4MOER01` + `Q4PXSSD1`) and sustained hot-cache decode passes:

| Metric | Profile A + Routes ①–③ (`Q4_0`, `3,719` GPU experts — Production) | Profile A Initial Baseline (`d4809fc`, `3,456` slots, No MTP) |
| --- | --- | --- |
| Console package footprint (21 GGUF + 40 bundles) | `75.71 GiB` (`blk.40` quantized `Q4_0`/`Q8_0`) | `76.84 GiB` |
| GPU-resident MoE experts | **`3,719`** (`3,463 / 10,240` trunk `1.902 GiB`/bank + `256 / 256` `blk.40` MTP) | `3,456 / 10,240` (`33.75%`, `1.898 GiB`/bank) |
| Startup to `:8087` ready (warm shader cache, cold MoE) | **`8,300 – 10,951.1 ms`** (`backend 75.8 ms`, `load 5,388.8 ms`, `ctx 1,543.9 ms`) | `10,112.1 ms` (`backend 84.6 ms`, `load 4,925.6 ms`, `ctx 1,498.7 ms`) |
| Warm-reboot `Q4MOER01` 8-core `preadv` prewarm | `3,463` slots (`6.13 GB`) in **`1,813.4 ms` (`3.38 GB/s`)** (`0` MTP fallbacks via `Q4PXSSD1`) | `3,456` slots (`6.12 GB`) in `1,826.0 ms` (`3.35 GB/s`) |
| Case 1: Cold English JSON (`70` prompt → `96` out) | TTFT `4,561.5 ms`, decode **`16.58 – 17.77 tok/s`** | TTFT `3,917.1 ms`, decode `19.33 tok/s` |
| Case 2: Japanese Turn 1 (`77` prompt → `64 / 128` out) | Cold **`18.86 – 19.54 tok/s`**, Hot **`54.55 tok/s` (64-tok)** / **`33.88 tok/s` (128-tok)** | Cold `21.92 tok/s`, Warm `23.18 tok/s`, Hot `51.65 tok/s` |
| Case 3: Multi-turn Japanese Turn 2 (`PrefixSlot` hit) | TTFT **`1,264.1 – 1,357.8 ms`** (`204` tok + persisted MTP state), decode **`19.74 – 25.92 tok/s`** | TTFT `1,399.1 ms` (`204` tok reused), decode `25.83 tok/s` |
| Case 4: Multi-batch Prefill + Technical Spec (`341` → `128` out) | TTFT `9,363.2 ms`, decode **`22.61 tok/s` (`14.98 s` total)** | TTFT `8,587.0 ms`, decode `21.35 tok/s` |
| Case 5: Qwen 4 Native Thinking (`enable_thinking=true`) | Cold **`31.15 tok/s`**, Hot **`74.85 – 74.87 tok/s` (`13.36 ms/tok`, 48/64-tok)** / **`59.69 tok/s` (128-tok)** | Cold `25.73 tok/s` (`192` out in `10.06 s`) |
| Case 6: Structured JSON Config Edit (`128` out, `ngram-mod`) | Cold **`37.67 – 38.25 tok/s`**, Hot **`77.23 – 81.0 tok/s` (`12.35 – 12.95 ms/tok`, `97.8%` Width-4 acceptance)** | N/A |
| Lossless `blk.40` `MTP` + `MTP2` + `ngram-mod` decode | **`81.3%` cold**, **`88.0%–91.9%` sustained**, **`96.6%–97.7%` `MTP2` (`870/901`)**, **`91.7%–92.0%` `ngram`** (`0` fallbacks) | Not enabled |
| Route ② `W = 8..40` graduated GPU continuous execution | **`630 – 1,695` layer syncs elided/request** (`0` replays on all-hit windows) | `0` (`W = 1` per-layer sync) |
| Post-run free memory headroom (`Direct` / `Flexible`) | **`1.015 GiB` (`1,039.1 MiB`) Direct free** (`4` `PrefixSlot`s + shadow ring) / **`380.0 MiB` Flexible free** (`42.1 MiB` PLE/embd `mmap` active) | `1.93 GiB` Direct free / `422.0 MiB` Flexible free |
| Multilingual prose & mathematical fidelity | **100% lossless greedy verification against `Q4_0` + `Top-8` target** | 100% pure idiomatic English & Japanese |
