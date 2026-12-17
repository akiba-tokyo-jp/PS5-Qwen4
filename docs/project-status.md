# Project status

Status date: **2026-12-17**. All five phases (**Phase 1–5**) plus all three
quality-preserving architectural speedups (**Routes ①–③**: **① Native 1-Layer
`blk.40` GPU-Resident Lossless MTP Speculative Width-2 Decode**, **② All-Hit
Layer `W = 40` Continuous GPU Multi-Layer Execution**, and **③ `3,719`-Expert
Direct-RAM `Q4_0` Residency Expansion & Adaptive Multi-Group Pooling**) are
**complete and verified on live PlayStation 5 hardware (`PPSA99194`, `:8087`)**.

Full sanitized machine-readable qualification receipts are recorded in:

* [`docs/qualification-profile-a-q4_0.json`](qualification-profile-a-q4_0.json) — Primary production target (`qwen4_q4_0_q8_top8_ub256_wave64`, `3,463` trunk slots + `256` GPU-resident `blk.40` MTP experts = **`3,719` GPU-resident `Q4_0` experts**)
* [`docs/qualification-profile-b-q2.json`](qualification-profile-b-q2.json) — High-residency comparison arm (`qwen4_q2_q8_top8_ub256_wave64`, `6,144` slots via `2 x 20`-layer multi-group partitioning)

## Verified PS5 hardware configuration

| Area | Status / Verified target |
| --- | --- |
| Target title / isolation | Dedicated PS5 Title `PPSA99194` (`PS5 Qwen 4 (35B-A3B)`), port `8087`, runtime `/app0/qwen4-runtime`, 100% isolated from `PPSA99191` (`:8086`), `PPSA99189`, and `PPSA99188` |
| Model pin | `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, `Qwen4MoeForConditionalGeneration` / `qwen4_moe`, `nextn_predict_layers = 1`, Apache-2.0) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`, `qw1_qw3_ub256_wave64_gdn_conv_l2`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless driver tables verified, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Profile A (`profile_a_q4_0`) | Primary production SELF (`18,547,130 B`, `sha256: 9df50df61b4b331223e5be16c3725ad83a357c1a85adc9dd47358b86c54acdac`): `Q4_0` routed experts (`"Q4EXQ401"`, `1,769,472 B` stride), 100% GPU-resident `blk.40` 1-layer MTP (`256` `Q4_0` experts + `Q8_0` matrices, `481.2 MiB`), `Q8_0` resident, `BF16` PLE/embd (4-FD parallel `O_DIRECT` + O(1) 4-way `ImmutableRowCache`), `3,463` unified 40-layer trunk slots (`floor / 2 = 43` adaptive SLRU + `16,384`-route decay) + `256` MTP experts (**`3,719` GPU-resident `Q4_0` experts**), zero-split GPU cache-aware `Top-8`, `W = 40` continuous GPU execution |
| Profile B (`profile_b_q2`) | High-residency comparison SELF (`18,547,130 B`, `sha256: 7c2e57125f80439947300731f02451712530dfddfd53e8951c2ddab9ff61e1bc`): `Q2_K` Gate/Up + `Q2_0` Down (`"Q4EXQ201"`, `983,040 B` stride), `Q8_0` resident, `BF16` PLE/embd, `6,144` active slots (`60.00%`, `2 x 20`-layer multi-group pool), `Top-8` |
| Cache namespaces | `"Q4MOER01"` (8-core `preadv` boot prewarm verified at `2.68–3.61 GB/s`), `"Q4PXSSD1"` (12-slot NVMe SSD prefix store with backward-compatible `mtp_state` + `mtp_pending_h` persistence), `{152, 112, 92, 80} MiB` Direct-RAM `PrefixSlot`s (`436 MiB` total, `1.13 GiB` Direct-RAM headroom remaining after full MTP + `72 MiB` continuous checkpoint allocation) |
| Guarded policy | All console execution/deployment/validation flags in [`config/development.json`](../config/development.json) remain `false`; CI / GitHub Actions remain disabled (`0` workflows) |

## Measured PlayStation 5 hardware benchmark summary (`n_ctx = 4096`, `n_ubatch = 256`, `temperature = 0`)

Profile A with Routes ①–③ (`3,719` GPU-resident `Q4_0` experts + lossless `blk.40` Width-2 MTP + `W = 40` continuous GPU decode) was qualified on PS5 hardware from a clean cold baseline (`prewarmed_slots = 0`, `ssd_hits = 0`), followed by a warm reboot (`Q4MOER01` + `Q4PXSSD1`) and sustained hot-cache decode passes:

| Metric | Profile A + Routes ①–③ (`Q4_0`, `3,719` GPU experts — Primary) | Profile A Baseline (`d4809fc`, `3,456` slots, No MTP) | Profile B (`Q2_K` + `Q2_0`, `6,144` slots — Comparison) |
| --- | --- | --- | --- |
| Console package footprint (21 GGUF + 40 bundles) | `75.71 GiB` (`blk.40` quantized `Q4_0`/`Q8_0`) | `76.84 GiB` | `61.84 GiB` |
| GPU-resident MoE experts | **`3,719`** (`3,463 / 10,240` trunk `1.902 GiB`/bank + `256 / 256` `blk.40` MTP) | `3,456 / 10,240` (`33.75%`, `1.898 GiB`/bank) | `6,144 / 10,240` (`60.00%`, `2 x 20`-layer banks) |
| Startup to `:8087` ready (warm shader cache, cold MoE) | **`8,300 – 10,920.9 ms`** (`backend 82.5 ms`, `load 5,344.9 ms`, `ctx 1,553.1 ms`) | `10,112.1 ms` (`backend 84.6 ms`, `load 4,925.6 ms`, `ctx 1,498.7 ms`) | `10,329.5 ms` (`backend 42.7 ms`, `load 4,928.6 ms`, `ctx 1,497.1 ms`) |
| Warm-reboot `Q4MOER01` 8-core `preadv` prewarm | `3,463` slots (`6.13 GB`) in **`1,839.1 – 2,285.2 ms`** (`0` MTP fallbacks via `Q4PXSSD1`) | `3,456` slots (`6.12 GB`) in `1,826.0 ms` (`3.35 GB/s`) | `5,905` slots (`5.80 GB`) in `1,605.9 ms` (`3.61 GB/s`) |
| Case 1: Cold English JSON (`70` prompt → `96` out) | TTFT `4,586.2 ms`, decode **`17.79 tok/s`** | TTFT `3,917.1 ms`, decode `19.33 tok/s` | TTFT `3,942.2 ms`, decode `17.93 tok/s` |
| Case 2: Japanese Turn 1 (`77` prompt → `128` out) | Cold **`18.48 tok/s`**, Warm **`24.27 tok/s`**, Hot **`29.53 tok/s` (128-tok) – `45.73 tok/s` (64-tok)** | Cold `21.92 tok/s`, Warm `23.18 tok/s`, Hot `51.65 tok/s` | Cold `20.45 tok/s` |
| Case 3: Multi-turn Japanese Turn 2 (`PrefixSlot` hit) | TTFT **`1,264.1 – 1,389.2 ms`** (`204` tok + persisted MTP state), decode **`20.62 – 25.92 tok/s`** | TTFT `1,399.1 ms` (`204` tok reused), decode `25.83 tok/s` | TTFT `5,797.0 ms` (`32` tok reused), decode `21.63 tok/s` |
| Case 4: Multi-batch Prefill + Technical Spec (`341` → `128` out) | TTFT `10,317.2 ms`, decode **`19.11 tok/s`** | TTFT `8,587.0 ms`, decode `21.35 tok/s` | TTFT `9,798.1 ms`, decode `20.59 tok/s` |
| Case 5: Qwen 4 Native Thinking (`enable_thinking=true`) | Cold **`27.81 tok/s`**, Hot **`63.86 tok/s` (48-tok)** / **`61.96 tok/s` (64-tok)** / **`49.70 tok/s` (128-tok)** | Cold `25.73 tok/s` (`192` out in `10.06 s`) | Cold `19.46 tok/s` |
| Lossless `blk.40` MTP speculative decode | **`79.61%` cold** (`242/304`), **`82.75%` sustained** (`998/1,206`), **`96.8% – 100.0%` thinking** (`0` fallbacks) | Not enabled | Not enabled |
| Route ② `W = 40` GPU continuous multi-layer execution | **`840 – 1,301` layer syncs elided/request** (`0` replays on all-hit windows) | `0` (`W = 1` per-layer sync) | `0` |
| Post-run free memory headroom (`Direct` / `Flexible`) | **`1.13 GiB` Direct free** (`4` `PrefixSlot`s active) / **`423.0 MiB` Flexible free** | `1.93 GiB` Direct free / `422.0 MiB` Flexible free | `2.04 GiB` Direct free / `423.0 MiB` Flexible free |
| Multilingual prose & mathematical fidelity | **100% lossless greedy verification against `Q4_0` + `Top-8` target (Selected Default)** | 100% pure idiomatic English & Japanese | Minor CJK character drift under 2-bit MoE |
