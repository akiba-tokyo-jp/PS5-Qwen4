# PS5 Qwen 4

**[English](#english) | [日本語](#日本語)**

---

## English

Experimental **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B` `@ c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0) native inference runtime and standalone headless **OpenAI-compatible HTTP/SSE & Tool-Calling Agent server** targeting a dedicated **PlayStation 5** title (`PPSA99194`, default port `8087`, model ID `qwen4-35b-a3b`, configurable `context_tokens` up to **`32,768` (`32K`)**).

Built directly on the qualified PS5 runtime and static Vulkan/RADV driver assets developed in:

* **[`akiba-tokyo-jp/PS5-Vulkan-Inference`](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference)** (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, profile `cumulative-compute-gl2-cache-fastwait`, Mesa 26.2.0 `1ba9874f478657ccf6da72ce55f0260164cc0bd0`, dedicated Blake3-isolated `RADV_PS5_PROFILE_CACHE_ID`)
* **[`akiba-tokyo-jp/PS5-Qwen-Flash-Next`](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next)** (`33121b844490304ec308f8e9d62b0cdb009335ec`, selected runtime lineage `qw1_qw3_ub256_wave64_gdn_conv_l2` for `llama.cpp` `qwen4exp`)

Model weights, native binaries, SDKs, and private provenance inputs are supplied separately. Committed console execution and deployment flags in [`config/development.json`](config/development.json) remain disabled (`false`), and automated CI / GitHub Actions remain disabled. Start with the [documentation index](docs/README.md), [project status](docs/project-status.md), and [getting started guide](docs/getting-started.md).

### Why `Qwen4-35B-A3B` Maps Directly onto `PS5-Qwen-Flash-Next`

Both `Qwen3.8-Flash-Next` (`Qwen4ExpForConditionalGeneration`) and `Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`) share the **exact same `llama.cpp` `qwen4exp` operator graph** (3:1 Gated DeltaNet + Qwen Sparse Attention macro-blocks, 4-stream Hyper-Connections, Layer-2 N-gram PLE lookup + dilated depthwise `conv1d`, and 1-layer MTP), while `Qwen4-35B-A3B` compresses total model footprint by **>3x**:

| Architectural dimension | `PS5-Qwen-Flash-Next` (`Qwen3.8-Flash-Next`) | `PS5-Qwen4` (`Qwen4-35B-A3B`) | Impact on PS5 hardware budget |
| --- | --- | --- | --- |
| Layers (`GDN` + `QSA`) | `48` (`36` GDN + `12` QSA) | **`40` (`30` GDN + `10` QSA)** | `-16.7%` layer barriers; `30` GDN layers stay $O(1)$ (`~63.5 MiB`) even at `32K` |
| Hidden size (`n_embd`) & HC (`hc_count x lowrank`) | `2560` (`4 x 320`, `hc_dim = 10240`) | **`2048` (`4 x 256`, `hc_dim = 8192`)** | Unified `ncols == 2048/2560` Wave64 `rms_norm` (`< 30 KiB` SPIR-V) |
| Routed experts (`layers x experts`, `interm`) | `48 x 512 = 24,576` (`640`), top-`10` | **`40 x 256 = 10,240` (`512`), top-`8`** | 0-ULP Wave64 `topk_moe_f32` (`4` logits/lane) & unmodified `Top-8` |
| Direct-RAM MoE residency (`<= 1.987 GiB`/bank) | `3,968 / 24,576` (`16.1%`, `Q2`) | **Profile A (`Q4_0`): `3,535` (`4K`) / `2,663` (`32K`) trunk + `256` MTP (`3,791` / `2,919` GPU experts)** | Zero-padding `16 KiB` `O_DIRECT` aligned slots (`1,769,472 B` = `108 x 16 KiB`) + direct UMA `slot_map` publish |
| `Q8_0`/`FP16` Flash-Attn KV & `PrefixSlot` tiers | `FP32` KV (`4,096` ctx max), `562 MiB` 4-slot | **`Q8_0` (`11.7 KiB/tok`, `LLAMA_ATTN_ROT_DISABLE=1`) or `FP16` KV + Vulkan Flash Attention (`4K`–`32K` ctx, `ubatch 512`)** | `{152,112,92,80} MiB` (`4K`) or `{572,0,0,0} MiB` (`32K` inline MTP, `+80` MoE slots) + zero-`vm0` `O_DIRECT` SSD `"Q4PXSSD1"` |
| Layer-2 PLE table (`ngram_vocab_size_base`, align) | `20,000,000` (`div 128`, `dim 2560`) | **`10,000,000` (`div 512`, `dim 2048`)** | **2.5x smaller NVMe SSD PLE footprint** (`38.15 GiB` exact `BF16`, 128-FD shard cache + 77-part zero-gap prewarm) |
| Native 1-Layer MTP & All-Hit GPU Continuous Decode | Disabled (`n_tokens = 1`, per-layer sync) | **1-split GPU `blk.40` (`Q4_0` + `Q8_0`) Width-2/3/4 (`MTP2` + `MTP3` `93.3%` acc) + 2-Way `131K` Consensus `8/12/16-gram` Width-4 + Per-Layer Cooldown GPU Sub-Windows** | **`83.76 tok/s`** hot JSON edit, **`74.87 tok/s`** Thinking, **`26.19 tok/s`** (`4K`) / **`21.29 tok/s`** (`32K`) 5-prompt `512–1,024`-tok mean, **`92–104.5 tok/s`** `32K` prefill, **`18.01–20.80 tok/s`** at `16K–32.4K` agent ctx |

### Precision & Cache Profiles (`tools/convert_qwen4.py` & `tools/build_qwen4_openai_server.py`)

* **Profile 0 (Numerical Reference)**: Unquantized `BF16` weights + `35` exact `I64` PLE hash constants (`convert-bf16`).
* **Profile A (`profile_a_q4_0` — Production Target, `4K`–`32K` Context)**: `Q4_0` routed experts (`589,824 B`/role, `1,769,472 B` stride = `108 x 16 KiB`, `0` padding, 40 trunk bundle parts `"Q4EXQ401"`, `16.875 GiB`) + **100% GPU-resident 1-split `blk.40` 1-layer MTP (`256` `Q4_0` experts + `Q8_0` matrices, `481.2 MiB`)** + all-`Q8_0` resident GPU matrices (`2.35 GiB`) + unmodified `BF16` Layer-2 PLE & `token_embd` + configurable `Q8_0` (`"kv_type": "q8_0"`, default, with `LLAMA_ATTN_ROT_DISABLE=1`) or `FP16` Trunk/MTP KV caches with Vulkan Flash Attention + `n_ubatch = 512` (`256` on MTP) + unmodified `Top-8` routing (**`3,535` trunk + `256` MTP = `3,791` GPU experts** at `n_ctx = 4,096`; **`2,663` trunk + `256` MTP = `2,919` GPU experts** at `n_ctx = 32,768`).

### Quality-Preserving Speedup & `32K` Autonomous-Agent Architecture (Routes ①–④)

1. **Route ① — Native 1-Layer `blk.40` 1-Split GPU `MTP2` (Width-3) + `MTP3` (Width-4), `<think>`-Aware 2-Way `131K` Consensus `8/12/16-gram` Hybrid (Width-4), & GPU Argmax/Shortlist Turbo**: Keeps all 256 `blk.40` `Q4_0` experts permanently resident in `Vulkan0` Direct-RAM, eliminates CPU Split-0 `ggml_get_rows` via `ImmutableRowCache`-backed `BF16 -> F32` UMA input precast (`1`-split GPU `graph_mtp`), defers `ctx_dft_` multi-chunk prefill synchronization (`kMaxDeferredPrefillTokens = 2048`), adds a `152,395`-row (`148,299` static + up to `4,096` backwards-tail O(1)-bitmask sorted dynamic prompt/output tokens) Wave64 `Q8_0` MTP shortlist kernel (`ps5_mtp_shortlist_q8_0.comp`) while keeping full `248,320`-vocab target verification 100% lossless, adds **3-step neural `MTP3` Width-4 drafting (`304 / 326 = 93.25%` live PS5 accuracy, `437` full 4-token steps = `3.34x` boost)** alongside `NgramModDrafter` 2-way `131,072`-entry `tab16_` Boyer-Moore majority consensus (`90.4%` overall MTP acceptance at `32K`), fuses Width-2..4 zero-copy `Q8_0` joins (`-93` `MUL_MAT`/step) + Wave64 GDN `conv1d+SiLU+Dual-L2` (`-90` dispatches/step), and reduces `248,320`-vocab logits on-GPU to `4,112 B/token` `"Q4AM"` packets (`ps5_argmax_margin.comp`).
2. **Route ② — Per-Layer Cooldown Adaptive Continuous GPU Multi-Layer Execution (`W = 5..40`, Width-Aware) & GDN Checkpoint Deduplication**: Tracks per-layer miss cooldowns (`g_qwen_layer_miss_cooldown`) and batch width (`max_n_ids`) to skip noisy MoE layers as single splits while merging contiguous clean layer runs into continuous `ggml_graph_view` submissions (`all_hit_windows > window_replays`, zero rollback thrashing on Width-4 passes), and deduplicates live-in GDN recurrent/conv checkpoint copies (`72 MiB -> 48 MiB`).
3. **Route ③ — Adaptive Direct-RAM `Q4_0` Residency, Dedicated Shadow `O_DIRECT` FDs + Coherent UMA `slot_map` Direct Publish, 128-FD 77-Part Zero-Gap PLE Prewarm, Flexible-RAM `ImmutableRowCache` (`42.1 MiB`) & `QwenShadowPrefetchRing` (`68.4 MiB`), `"Q4COAC01"` Co-Activation, & Zero-`vm0` `O_DIRECT` `"Q4PXSSD1"` SSD Store**: Opens 40 dedicated independent `O_RDONLY | O_DIRECT` shadow bundle FDs (eliminating FreeBSD vnode lock contention between 4-lane Shadow Prefetch and 12-thread synchronous `preadv`), writes `SchedulerSlotMaps` directly into canary-verified coherent GDDR6 UMA (`0` Vulkan transfer staging submissions), expands `Qwen4MappedSourceReader` FD caching from `8 -> 128` across all 77 PLE shards with O(1) 77-part zero-gap `StreamingReadPool` prewarming (`-13%` PLE row-cache misses), and snapshots Decode-hot + final-chunk tail experts to restore up to `353` evicted core experts across two-tier Probation before Decode token 1.
4. **Route ④ — `32,768` (`32K`) Autonomous-Agent Context (`Q8_0` KV + `n_ubatch = 512` + Single-Large `{572, 0, 0, 0} MiB` Inline MTP `PrefixSlot` + `+80` Extra GPU MoE Slots + OpenAI Tool Calls)**: Scales `context_tokens` dynamically up to `32,768` (`10.6 KiB/tok` Trunk + `1.1 KiB/tok` MTP `Q8_0` KV = `~374 MiB` at `32K` with `LLAMA_ATTN_ROT_DISABLE=1`, `30` GDN layers fixed at `~63.5 MiB`), widens Trunk `n_ubatch` to `512` (`94.8–104.5 tok/s` prefill across `1.4K–31.4K` tokens), normalizes OpenAI `role: "tool"` & `assistant` `tool_calls[].function.arguments` (`8 MiB` HTTP payload limit), and consolidates `32K` `PrefixSlot` Direct RAM to `{572, 0, 0, 0} MiB` by default (opt-in `"prefix_multi_slot_32k": true` for `{572, 124, 0, 0} MiB`), freeing `124 MiB` Direct RAM for **`+80` extra GPU-resident `Q4_0` Trunk MoE slots (`2,663` Trunk + `256` MTP = `2,919` GPU experts)** while restoring `31,360` prefix tokens in **`86.8 ms`** (`0` MTP fallbacks, **`1,024.0 MiB` free Direct RAM** and **`291.0 MiB` free Flexible RAM** at `32,423` tokens).

### Measured PlayStation 5 Hardware Performance (`PPSA99194`, `:8087`, `temperature = 0`)

Sanitized telemetry receipts: [`docs/qualification-profile-a-q4_0.json`](docs/qualification-profile-a-q4_0.json) (`4K`) & [`docs/qualification-profile-a-32k-agent.json`](docs/qualification-profile-a-32k-agent.json) (`32K` Agent, Long-Gen & Prefill).

| Benchmark / Metric | `n_ctx = 4,096` High-Cache Mode (`3,535` trunk + `256` MTP = `3,791` GPU experts) | `n_ctx = 32,768` (`32K`) Autonomous-Agent Mode (`Q8_0` KV, `ubatch = 512`, `2,663` trunk + `256` MTP = `2,919` GPU experts) |
| --- | --- | --- |
| Startup to `:8087` ready & `Q4MOER01` 8-core `preadv` prewarm | **`8.3 – 12.2 s`** (`3,535` slots prewarmed) | **`10.7 – 11.2 s`** (`2,663` trunk + `256` MTP = `2,919` GPU experts) |
| Peak Hot Direct-RAM cache decode (`64–128` tok) | **`83.76 tok/s`** JSON edit / **`74.87 tok/s`** Thinking (`69.76 tok/s` Probe 1B) / **`50.43–54.55 tok/s`** Ja | Same single-binary Wave64 + 1-split `MTP2`/`MTP3` + 2-way `131K` consensus Width-4 pipeline |
| **① 5 Distinct Non-Overlapping Prompts (`512–1,024` tok each, `3,840` tok total)** | **`26.19 tok/s` mean** (`26.10 tok/s` weighted, **`22.15 – 32.82 tok/s`**) | **`21.29 tok/s` mean** (`20.83 tok/s` weighted, **`17.07 – 24.71 tok/s`**, **`+19.3%`** vs initial `17.85 tok/s`) |
| **② `32K+` Multi-Turn Autonomous Agent Decode (`~16K → ~24K → ~31.5K → 32,423` tok)** | Max `4,096` tokens | **`20.80 tok/s`** (`16.2K`, `100%` MTP) → **`20.29 tok/s`** (`24.2K`, `100%` MTP) → **`15.31–17.18 tok/s`** (`31.5K`) → **`18.01–18.39 tok/s`** (`32,423` tok, `256` out, **`+57.8%`** vs initial `11.41 tok/s`, `177/185 = 95.7%` MTP, `54` Width-4 steps, `31,360` tok reused in `86.8 ms`, Step 5 prefill **`11.20 s`** vs `129.7 s`, full `CANARY_EARLY_KEY` recall) |
| **③ Prompt Prefill `tok/s` (Cold Uncached / RAM `PrefixCache` / SSD `Q4PXSSD1`)** | Cold `49–104 tok/s`, SSD `4,952–15,349 tok/s` | **Cold `48.68 tok/s` (`414` tok) → `95.51` (`1.4K`) → `104.50` (`2.9K`) → `92.4–102.5 tok/s` (`6K–31.4K`)** / **RAM Hit `2,404–4,169 tok/s`** (`6,016–6,048` reused) / **SSD Hit `4,953–15,349 tok/s`** |
| Free OS memory headroom at max load (`Direct >= 1,024 MiB` / `Flexible >= 264 MiB`) | **`1,080.2 MiB` Direct** / **`358.0–380.0 MiB` Flexible** | **`1,024.0 MiB` Direct** (exact floor at `32,423` tok; `1,121.4 MiB` up to `24.2K`) / **`291.0 MiB` Flexible** (`0` `vm0` kernel pages consumed) |

### Offline Host Verification (8 Suites, Zero PS5 Traffic)

```powershell
python -B -m unittest -v `
  tests/test_development_policy.py `
  tests/test_driver_inputs.py `
  tests/test_qwen4_contracts.py `
  tests/test_qwen4_phase1.py `
  tests/test_qwen4_phase2_shaders.py `
  tests/test_qwen4_phase3_cache.py `
  tests/test_qwen4_phase4_self_and_server.py `
  tests/test_openai_api_server.py
```

### Repository Map & License

* [`native/app/`](native/app/) & [`native/driver/`](native/driver/) — Headless OpenAI & tool-calling server (`:8087`), `4K`–`32K` `FP16` Flash-Attention inference engine, 37 Wave64 SPIR-V shaders (`< 32 KiB` each), `O_DIRECT` `"Q4PXSSD1"` prefix & `"Q4MOER01"` MoE caches, 8-core zero-copy `O_DIRECT preadv` 40-part bundle DMA, 2-lane shadow prefetch, PLE precast fusion, and static RADV platform bindings
* [`native/qwen4/`](native/qwen4/), [`native/qwen_flash_next/`](native/qwen_flash_next/) & [`patches/`](patches/) — `Qwen4-35B-A3B` dependency lock ([`dependencies.lock.json`](native/qwen4/dependencies.lock.json)), `"Q4EXQ401"` bundle layout contract, and `llama.cpp` (`0006-qwen4-moe-vocab-and-hc-norm.patch`) / GGML Vulkan patches
* [`cmake/`](cmake/), [`tools/`](tools/) & [`tests/`](tests/) — `qwen4.py`, `convert_qwen4.py`, `build_qwen4_openai_server.py` (`PPSA99194` SELF builder), `stage_qwen4_runtime.py` (`--context-tokens 256..32768`), guarded console tools, and 8 Python + C++20 + PS5 ELF/SELF host verification suites
* [`config/`](config/), [`web/`](web/) & [`docs/`](docs/README.md) — Guarded policy (`development.json`), title configuration (`PPSA99194`, port `8087`), `Qwen4-35B-A3B` geometry manifest, `PS5 Qwen 4` browser monitor, and technical documentation

Project-authored code is [MIT licensed](LICENSE); `Qwen/Qwen4-35B-A3B` model weights are released by Qwen under Apache-2.0, and `PS5-Vulkan-Inference` retains its upstream GPL-3.0-or-later / Mesa MIT / LGPL-2.1-or-later terms. Unofficial community research project, unaffiliated with Sony or Alibaba/Qwen.

---

## 日本語

1台の **PlayStation 5** 上で **Qwen4-35B-A3B**（`Qwen/Qwen4-35B-A3B` `@ c93e56b88723044caa5fb44d752795e41f7a0cc8`、Apache-2.0）をネイティブ実行するための実験的推論ランタイムおよびヘッドレス **OpenAI互換・自律エージェント Tool-Call 対応 HTTP/SSE APIサーバー**（専用Title `PPSA99194`、デフォルトポート `8087`、モデルID `qwen4-35b-a3b`、最大コンテキスト **`32,768`（`32K`）トークン** 可変対応）です。

既存のPS5実機検証済み資産である以下2プロジェクトを直接継承して構築されています：

* **[`akiba-tokyo-jp/PS5-Vulkan-Inference`](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference)**（`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`、プロファイル `cumulative-compute-gl2-cache-fastwait`、専用Blake3 `RADV_PS5_PROFILE_CACHE_ID` 分離シェーダキャッシュ）
* **[`akiba-tokyo-jp/PS5-Qwen-Flash-Next`](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next)**（`33121b844490304ec308f8e9d62b0cdb009335ec`、現行ランタイム系統 `qw1_qw3_ub256_wave64_gdn_conv_l2`）

モデル重み・ネイティブバイナリ・SDK・非公開provenance入力はリポジトリに含まれず、[`config/development.json`](config/development.json) の実機通信・デプロイフラグおよびCIはすべて無効（`false`）に固定されています。詳細は [ドキュメント案内](docs/README.md)・[プロジェクトステータス](docs/project-status.md)・[セットアップ手順](docs/getting-started.md) を参照してください。

### `PS5-Qwen4` 実装・実機検証済みアーキテクチャ要点（Phase 1〜5 ＋ 品質保持高速化 ①〜③ ＋ Tier-A ＋ ④ 32K自律エージェント対応）

* **本番量子化・可変コンテキスト Direct-RAM 常駐プロファイル（`profile_a_q4_0`、無変更 `Top-8` ルーティング維持）**：
  * Routed Experts `Q4_0`（1スロット `1,769,472 B` = `108 × 16 KiB`、パディング `0`、40パート `"Q4EXQ401"`、計 `16.875 GiB`）＋ **100% GPU常駐 1-split `blk.40` 1層MTP（`256` `Q4_0` experts ＋ `Q8_0` 行列、`481.2 MiB`）** ＋ GPU常駐重み全 `Q8_0`（`2.35 GiB`）＋ Layer 2 PLE / `token_embd` 無変更 `BF16` ＋ **Trunk/MTP `Q8_0`（`"kv_type": "q8_0"` 標準、`LLAMA_ATTN_ROT_DISABLE=1`、または `"f16"` 可変）KVキャッシュ＆Vulkan Flash Attention ＋ `n_ubatch = 512`**。
  * `qwen4-runtime/app.json` の `"context_tokens"`（`256..32768`）に応じて単一バイナリで自動スケーリング：標準 `4,096`（`4K`）構成では **`3,535` トランク ＋ `256` MTP = 計 `3,791` GPU常駐 `Q4_0` experts**、自律エージェント `32,768`（`32K`）構成では **`2,663` トランク（`+80` スロット増強）＋ `256` MTP = 計 `2,919` GPU常駐 `Q4_0` experts** を配備。
* **品質保持・4大アーキテクチャ機構（①〜④ ＋ 案A〜案E）**：
  1. **① 1-Split GPU `blk.40` `MTP2`（Width-3）＋ `MTP3`（Width-4）・2-Way `131K` 神経-Ngram合意 `8/12/16-gram`（Width-4）・MTP遅延バッチ同期・末尾逆走査 `O(1)` 動的Shortlist＆GPU Argmax縮約**：`ImmutableRowCache` 連携UMA事前キャストでMTPを完全1-split GPU化し、さらに**3ステップ神経ドラフト `MTP3`（Width-4、PS5実測採択率 `304/326 = 93.25%`、4トークン一括確定 `437` ステップ = `3.34倍` 向上）**を新搭載（MTP全体採択率 **`90.4%`**、40層トランク検証パス **`-136回` 削減**）。JSON編集ホット **`83.76 tok/s`**・Thinkingホット **`74.87 tok/s`** を達成。
  2. **② 層別ミス・クールダウン＆バッチ幅連動型 All-Hit GPU連続実行（`W = 5..40`）＋GDNチェックポイント重複排除**：層ごとのミスクールダウン（`g_qwen_layer_miss_cooldown`）とバッチ幅（`max_n_ids`）を追跡し、ミス頻発層を単一Splitで切り離しつつ連続クリーン層のみを自動結合して投機的リプレイ損を排除。
  3. **③ Shadow専用独立 `O_DIRECT` FD（40パート×2系統）＋コヒーレントUMA直接 `slot_map` 転送・128-FD 77シャードPLEゼロギャップ一括プリウォーム・Flexibleメモリ（`42.1 MiB` `ImmutableRowCache` ＋ `68.4 MiB` `QwenShadowPrefetchRing`）・`"Q4COAC01"` 共起行列永続化**：Shadow Prefetch専用FD分離でFreeBSD vnodeロック競合を解消し、`SchedulerSlotMaps` をカナリア検証済みコヒーレントGDDR6 UMAへ直接 `memcpy` 転送（Vulkanステージング転送 `0回`）、さらに77分割PLEシャードすべてを128-FDキャッシュ＆`O(1)` ゼロギャップ一括先読み（PLEキャッシュミス **`-13%` 削減**）。
  4. **④ `32,768`（`32K`）自律エージェント最適化（`Q8_0` Flash-Attn KV ＋ `n_ubatch = 512` ＋ 単一大容量 `{572, 0, 0, 0} MiB` インラインMTP `PrefixSlot` ＋ OpenAI `role: "tool"` / `tool_calls`）**：32K時のDirect-RAM `PrefixSlot` を `{572, 0, 0, 0} MiB`（`"prefix_multi_slot_32k": true` で `{572, 124} MiB` 切替可）へ集約して `124 MiB` を常駐MoEキャッシュへ還元（**`+80` トランクMoEスロット増強**）。`32,167` トークン到達時も **`31,360` トークンを `86.8 ms` で復元**（最終ターンPrefill **`129.7秒 → 11.20秒`**、32.4K生成 **`18.01〜18.39 tok/s`**）します。
* **37本の `gfx1013` Wave64 専用シェーダ（全バイナリ `< 32 KiB` RDNA 2 SQC I-cache収容）**＆**既存タイトル（`PPSA99191`）との完全分離**（専用Title `PPSA99194`・ポート `8087`・`/app0/qwen4-runtime`・`"Q4MOER01"` / `"Q4COAC01"` / `"Q4PXSSD1"` / `"Q4EXQ401"`）。

### PlayStation 5 実機ベンチマーク結果（Title `PPSA99194`, `:8087`, `temperature = 0`）

実機検証テレメトリ詳細：[`docs/qualification-profile-a-q4_0.json`](docs/qualification-profile-a-q4_0.json)（4K） ／ [`docs/qualification-profile-a-32k-agent.json`](docs/qualification-profile-a-32k-agent.json)（32K自律エージェント・長文生成・Prefill）

#### A. 標準 `4K` 高キャッシュ構成 vs 自律エージェント `32K`（`Q8_0` KV + `ubatch=512`）構成の全体比較

| 計測項目 | 標準 `4K` 構成（`n_ctx = 4,096`, `3,535` trunk + `256` MTP = `3,791` GPU experts） | 自律エージェント `32K` 構成（`n_ctx = 32,768`, `Q8_0` KV, `ubatch = 512`, `2,663` trunk + `256` MTP = `2,919` GPU experts） |
| --- | --- | --- |
| `:8087` 起動完了＆`Q4MOER01` 8コア `preadv` ウォーム | **`8.3 〜 12.2 秒`**（`3,535` スロット展開） | **`10.7 〜 11.2 秒`**（`2,663` trunk + `256` MTP = `2,919` GPU experts） |
| ホットキャッシュ最高デコード速度（64〜128 tok） | JSON編集 **`83.76 tok/s`** ／ Thinking **`74.87 tok/s`**（Probe 1B **`69.76 tok/s`**） ／ 日本語64tok **`50.43 〜 54.55 tok/s`** | 同一Wave64＋1-split `MTP2`/`MTP3`＋2-way `131K` 合意Width-4パイプライン搭載 |
| **① 毎回異なる5種プロンプト × `512〜1,024` tok 生成平均（計 `3,840` tok）** | **算術平均 `26.19 tok/s`**（加重 **`26.10 tok/s`**, 範囲 **`22.15 〜 32.82 tok/s`**） | **算術平均 `21.29 tok/s`**（加重 **`20.83 tok/s`**, 範囲 **`17.07 〜 24.71 tok/s`**, 初期32K比 **`+19.3%`**） |
| **② `32K` 超マルチターン自律エージェント生成・応答（最大 `32,424` tok）** | 上限 `4,096` tok | `16.2K` 時 **`20.80 tok/s`** → `24.2K` 時 **`20.29 tok/s`** → `31.5K` 時 **`15.31〜17.18 tok/s`** → **`32,423` tok時 `18.01〜18.39 tok/s`**（初期 `11.41` 比 **`+57.8%`**・MTP採択 **`177/185 = 95.7%`**・Width-4 **`54` 回**・`31,360` tok再利用で最終Prefill **`129.7秒 → 11.20秒`**・初期カナリア `739182` 完全想起） |
| **③ プロンプト読み込み（Prefill）速度** | 未キャッシュ `49〜104 tok/s` ／ SSDヒット `4,953〜15,349 tok/s` | **未キャッシュ `48.68 tok/s`（`414` tok）→ `95.51`（`1.4K`）→ `104.50`（`2.9K`）→ `92.4〜102.5 tok/s`（`6K〜31.4K`）** ／ **RAM `PrefixCache` ヒット実効 `2,404〜4,169 tok/s`** ／ **SSD `O_DIRECT` ヒット実効 `4,953〜15,349 tok/s`** |
| 最大負荷時の空きメモリ余裕（下限 `Direct >= 1,024 MiB` / `Flexible >= 264 MiB`） | Direct空き **`1,080.2 MiB`** ／ Flexible空き **`358.0 〜 380.0 MiB`** | `32,423` tok到達時も Direct空き **`1,024.0 MiB`（厳密下限維持、`24.2K` 時 `1,121.4 MiB`）** ／ Flexible空き **`291.0 MiB`**（`vm0` 消費 `0`） |

#### B. 毎回異なる5種プロンプト（`512〜1,024` トークン生成）の個別実測内訳

| タスク（完全独立の未キャッシュ新規プロンプト） | 生成数 | 標準 `4K` (`3,535` slots) | 自律エージェント `32K` (`Q8_0` KV, `2,663` slots) |
| --- | :---: | :---: | :---: |
| 1. Python `asyncio` ワーカープール＋単体テスト実装 | `768` tok | **`28.27 tok/s`** (MoE hit `94.0%`) | **`22.70 tok/s`** (`MTP3` `105/108 = 97.2%`, Run2 `24.16`) |
| 2. 日本語技術解説（UMA / NVMe / MoE / MTP 設計論） | `768` tok | **`22.78 tok/s`** (MoE hit `95.3%`) | **`19.02 tok/s`** (MoE hit `92.0%`, 旧 `18.48`) |
| 3. Rust Lock-Free SPSC リングバッファ＋テスト実装 | `768` tok | **`22.15 tok/s`** (MoE hit `93.2%`) | **`17.07 tok/s`** (Run2 `18.10`, 旧 `16.00`) |
| 4. PostgreSQL インデックス内部構造＆SQLチューニング | `512` tok | **`24.91 tok/s`** (MoE hit `93.2%`) | **`24.71 tok/s`** (MoE hit `91.3%`, 旧 `15.04`, **`+64.3%`**) |
| 5. TypeScript 自律エージェント実行ループ実装 | `1,024` tok | **`32.82 tok/s`** (MoE hit `95.7%`) | **`22.94 tok/s`** (`MTP3` `123/131 = 93.9%`, 旧 `22.58`) |
