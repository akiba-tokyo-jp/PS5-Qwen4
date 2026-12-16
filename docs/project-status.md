# Project status

Status date: **2026-12-16**. All five phases (**Phase 1–5**: model acquisition &
`Q4_0`/`Q2` 40-part bundle packer, 35 Wave64 `gfx1013` compute shaders `< 32 KiB`
& 40-layer `LLM_TYPE_35B_A3B` graph hooks, Direct-RAM MoE cache & `-126 MiB`
re-tiered `PrefixSlot`s, signed `PPSA99194` `:8087` `eboot.bin` SELF builder +
673-table driver storage audit, and **live PlayStation 5 hardware qualification
& comparative benchmarking of both Profile A (`Q4_0`) and Profile B (`Q2_K` + `Q2_0`)**)
are **complete and verified**.

Full sanitized machine-readable qualification receipts are recorded in:

* [`docs/qualification-profile-a-q4_0.json`](qualification-profile-a-q4_0.json) — Primary production target (`qwen4_q4_0_q8_top8_ub256_wave64`, `3,456` slots)
* [`docs/qualification-profile-b-q2.json`](qualification-profile-b-q2.json) — High-residency comparison arm (`qwen4_q2_q8_top8_ub256_wave64`, `6,144` slots)

## Verified PS5 hardware configuration

| Area | Status / Verified target |
| --- | --- |
| Target title / isolation | Dedicated PS5 Title `PPSA99194` (`PS5 Qwen 4 (35B-A3B)`), port `8087`, runtime `/app0/qwen4-runtime`, 100% isolated from `PPSA99191` (`:8086`), `PPSA99189`, and `PPSA99188` |
| Model pin | `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, `Qwen4MoeForConditionalGeneration` / `qwen4_moe`, Apache-2.0) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`, `qw1_qw3_ub256_wave64_gdn_conv_l2`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless driver tables verified, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Profile A (`profile_a_q4_0`) | Primary production SELF (`18,487,498 B`, `sha256: 5046544ace1599914119dfdf4d9fea2f5445ef14c7b5ef2d60a8a57b0c50082a`): `Q4_0` routed experts (`"Q4EXQ401"`, `1,769,472 B` stride), `Q8_0` resident, `BF16` PLE/embd (4-FD parallel `O_DIRECT` + O(1) 4-way `ImmutableRowCache`), `3,456` active slots (`33.75%`), zero-split GPU cache-aware `Top-8` |
| Profile B (`profile_b_q2`) | High-residency comparison SELF (`18,487,498 B`, `sha256: df48c208dfae3588f48368570023142a9964b50554a9376a1a7cf3a60aea4222`): `Q2_K` Gate/Up + `Q2_0` Down (`"Q4EXQ201"`, `983,040 B` stride), `Q8_0` resident, `BF16` PLE/embd, `6,144` active slots (`60.00%`), unmodified `Top-8` |
| Cache namespaces | `"Q4MOER01"` (8-core `preadv` boot prewarm verified at `3.35–3.61 GB/s`), `"Q4PXSSD1"` (12-slot NVMe SSD prefix store), `{152, 112, 92, 80} MiB` Direct-RAM `PrefixSlot`s (`436 MiB` total, `> 2.0 GiB` Direct RAM headroom remaining) |
| Guarded policy | All console execution/deployment/validation flags in [`config/development.json`](../config/development.json) remain `false`; CI / GitHub Actions remain disabled (`0` workflows) |

## Measured PlayStation 5 hardware benchmark summary (`n_ctx = 4096`, `n_ubatch = 256`, `temperature = 0`)

Both profiles were qualified on identical PS5 hardware starting from a clean cold baseline (`prewarmed_slots = 0`, `ssd_hits = 0`) across the 5-case OpenAI API / SSE suite, followed by a process reboot to measure `Q4MOER01` boot-time scatter-DMA prewarm:

| Metric | Profile A (`Q4_0`, `3,456` slots — Primary) | Profile B (`Q2_K` + `Q2_0`, `6,144` slots — Comparison) |
| --- | --- | --- |
| Console package footprint (21 GGUF + 40 bundles) | `76.84 GiB` | `61.84 GiB` |
| Direct-RAM MoE residency (`40 x 256 = 10,240` experts) | `3,456 / 10,240` (`33.75%`, `1.898 GiB`/bank) | `6,144 / 10,240` (`60.00%`, `1.875 GiB`/bank) |
| Startup to `:8087` ready (warm shader cache, cold MoE) | `10,112.1 ms` (`backend 84.6 ms`, `load 4,925.6 ms`, `ctx 1,498.7 ms`) | `10,329.5 ms` (`backend 42.7 ms`, `load 4,928.6 ms`, `ctx 1,497.1 ms`) |
| Warm-reboot `Q4MOER01` 8-core `preadv` prewarm | `3,456` slots (`6.12 GB`) in `1,826.0 ms` (**`3.35 GB/s`**) | `5,905` slots (`5.80 GB`) in `1,605.9 ms` (**`3.61 GB/s`**) |
| Case 1: Cold English JSON (`70` prompt → `96` out) | TTFT `3,917.1 ms`, decode **`19.33 tok/s`** | TTFT `3,942.2 ms`, decode **`17.93 tok/s`** |
| Case 2: Japanese SSE Turn 1 (`77` prompt → `128` out) | TTFT `2,782.1 ms` (`1,886.7 ms` warm), decode **`21.92 tok/s`** (**`23.18 tok/s`** warm, **`51.65 tok/s`** hot) | TTFT `2,454.0 ms`, decode **`20.45 tok/s`** |
| Case 3: Multi-turn Japanese Turn 2 (`244–246` prompt) | TTFT `1,399.1 ms` (`204` tok reused in `16.4 ms`), decode **`25.83 tok/s`** | TTFT `5,797.0 ms` (`32` tok reused in `14.5 ms`), decode **`21.63 tok/s`** |
| Case 4: Multi-batch Prefill + Technical Spec (`341` → `128` out) | TTFT `8,587.0 ms`, decode **`21.35 tok/s`** | TTFT `9,798.1 ms`, decode **`20.59 tok/s`** |
| Case 5: Qwen 4 Native Thinking (`enable_thinking=true`, `192` out) | TTFT `2,614.8 ms`, decode **`25.73 tok/s`** | TTFT `2,471.1 ms`, decode **`19.46 tok/s`** |
| Cumulative 5-case MoE cache hit rate | **`89.12%`** (`202,620` hits / `24,747` misses) | **`94.07%`** (`230,545` hits / `14,541` misses) |
| Zero-copy `O_DIRECT preadv` bundles (`fallback` / `errno`) | `24,747` (`43.79 GB`, `fallback = 0`, `errno = 0`) | `14,541` (`14.29 GB`, `fallback = 0`, `errno = 0`) |
| Pre-allocated slot-map reuse rate | `77.23%` (`18,907` reuses / `5,573` uploads) | `82.19%` (`21,304` reuses / `4,616` uploads) |
| Post-run free memory headroom (`Direct` / `Flexible`) | `1.93 GiB` Direct free / `422.0 MiB` Flexible free | `2.04 GiB` Direct free / `423.0 MiB` Flexible free |
| Multilingual prose fidelity | **100% pure idiomatic English & Japanese** (Selected Production Default) | Minor CJK character drift under 2-bit MoE |
