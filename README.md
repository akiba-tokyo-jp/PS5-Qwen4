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
| Direct-RAM MoE residency (`<= 1.987 GiB`/bank) | `3,968 / 24,576` (`16.1%`, `Q2`) | **Profile A (`Q4_0`): `3,535` (`4K`) / `2,583` (`32K`) trunk + `256` MTP (`3,791` / `2,839` GPU experts)** | Zero-padding `16 KiB` `O_DIRECT` aligned slots (`1,769,472 B` = `108 x 16 KiB`) |
| `Q8_0`/`FP16` Flash-Attn KV & `PrefixSlot` tiers | `FP32` KV (`4,096` ctx max), `562 MiB` 4-slot | **`Q8_0` (`11.7 KiB/tok`, `LLAMA_ATTN_ROT_DISABLE=1`) or `FP16` KV + Vulkan Flash Attention (`4K`–`32K` ctx, `ubatch 512`)** | `{152,112,92,80} MiB` (`4K`) or `{572,124,0,0} MiB` (`32K` inline MTP) + zero-`vm0` `O_DIRECT` SSD `"Q4PXSSD1"` |
| Layer-2 PLE table (`ngram_vocab_size_base`, align) | `20,000,000` (`div 128`, `dim 2560`) | **`10,000,000` (`div 512`, `dim 2048`)** | **2.5x smaller NVMe SSD PLE footprint** (`38.15 GiB` exact `BF16`) |
| Native 1-Layer MTP & All-Hit GPU Continuous Decode | Disabled (`n_tokens = 1`, per-layer sync) | **1-split GPU `blk.40` (`Q4_0` + `Q8_0`) Width-2/3 `MTP2` + 2-Way `131K` Consensus `8/12/16-gram` Width-4 + `W = 40` merged GPU graph** | **`83.76 tok/s`** hot JSON edit, **`74.87 tok/s`** Thinking, **`26.19 tok/s`** (`4K`) / **`20.91 tok/s`** (`32K`) 5-prompt `512–1,024`-tok mean, **`91–104.4 tok/s`** `32K` prefill, **`16.72–20.39 tok/s`** at `16K–32.4K` agent ctx |

### Precision & Cache Profiles (`tools/convert_qwen4.py` & `tools/build_qwen4_openai_server.py`)

* **Profile 0 (Numerical Reference)**: Unquantized `BF16` weights + `35` exact `I64` PLE hash constants (`convert-bf16`).
* **Profile A (`profile_a_q4_0` — Production Target, `4K`–`32K` Context)**: `Q4_0` routed experts (`589,824 B`/role, `1,769,472 B` stride = `108 x 16 KiB`, `0` padding, 40 trunk bundle parts `"Q4EXQ401"`, `16.875 GiB`) + **100% GPU-resident 1-split `blk.40` 1-layer MTP (`256` `Q4_0` experts + `Q8_0` matrices, `481.2 MiB`)** + all-`Q8_0` resident GPU matrices (`2.35 GiB`) + unmodified `BF16` Layer-2 PLE & `token_embd` + configurable `Q8_0` (`"kv_type": "q8_0"`, default, with `LLAMA_ATTN_ROT_DISABLE=1`) or `FP16` Trunk/MTP KV caches with Vulkan Flash Attention + `n_ubatch = 512` (`256` on MTP) + unmodified `Top-8` routing (**`3,535` trunk + `256` MTP = `3,791` GPU experts** at `n_ctx = 4,096`; **`2,583` trunk + `256` MTP = `2,839` GPU experts** at `n_ctx = 32,768`).

### Quality-Preserving Speedup & `32K` Autonomous-Agent Architecture (Routes ①–④)

1. **Route ① — Native 1-Layer `blk.40` 1-Split GPU `MTP2` (Width-2/3), `<think>`-Aware 2-Way `131K` Consensus `8/12/16-gram` Hybrid (Width-4), & GPU Argmax/Shortlist Turbo**: Keeps all 256 `blk.40` `Q4_0` experts permanently resident in `Vulkan0` Direct-RAM, eliminates CPU Split-0 `ggml_get_rows` via `ImmutableRowCache`-backed `BF16 -> F32` UMA input precast (`1`-split GPU `graph_mtp`), defers `ctx_dft_` multi-chunk prefill synchronization (`kMaxDeferredPrefillTokens = 2048`), adds a `152,395`-row (`148,299` static + up to `4,096` backwards-tail O(1)-bitmask sorted dynamic prompt/output tokens) Wave64 `Q8_0` MTP shortlist kernel (`ps5_mtp_shortlist_q8_0.comp`, boosting `32.4K` neural `MTP2` accepts `2.7x` while keeping full `248,320`-vocab target verification 100% lossless), upgrades `NgramModDrafter` to 2-way set-associative `131,072`-entry tables + `tab16_` with Boyer-Moore majority recovery (`90.8–91.0%` overall MTP acceptance at `32K`), fuses Width-2..4 zero-copy `Q8_0` joins (`-93` `MUL_MAT`/step) + Wave64 GDN `conv1d+SiLU+Dual-L2` (`-90` dispatches/step), and reduces `248,320`-vocab logits on-GPU to `4,112 B/token` `"Q4AM"` packets (`ps5_argmax_margin.comp`).
2. **Route ② — Graduated All-Hit Continuous GPU Multi-Layer Execution (`W = 8..40`, Width 1–4) & GDN Checkpoint Deduplication**: Deduplicates redundant live-in GDN recurrent/conv checkpoint copies (`72 MiB -> 48 MiB`, freeing `+24` Direct-RAM MoE slots and eliding external `llama_state_seq_get_data_ext` snapshots during continuous windows) and merges up to all 40 trunk layers into continuous `ggml_graph_view` submissions (`40 -> 10 -> 8 -> 1` AIMD sub-windows), kicking 1-layer Shadow Prefetch + parallel pinned ring `memcpy` on continuous-window miss recoveries.
3. **Route ③ — Adaptive Direct-RAM `Q4_0` Residency, Flexible-RAM `ImmutableRowCache` (`42.1 MiB`) & `QwenShadowPrefetchRing` (`68.4 MiB`), 4-Lane `O_DIRECT` Decode/Prefill Overlap, Decode-Hot & Tail-Aware Two-Tier SLRU Handoff, `"Q4COAC01"` Co-Activation Persistence, & Zero-`vm0` `O_DIRECT` `"Q4PXSSD1"` SSD Store**: Moves the 16-slot Shadow Prefetch Ring + `40 MiB` FP16 routers into PS5 Flexible RAM (`0 B` Direct RAM), persists `"Q4COAC01"` cross-layer Co-Activation statistics alongside `"Q4MOER01"` residency, drives 4 concurrent `O_DIRECT` NVMe workers (`kShadowK = 8` decode, `kPrefillK = 16` next-layer prefill overlap with parallel worker `memcpy` hook → **`-52%` total NVMe bundle reads**), snapshots prior-turn Decode-hot experts + final-chunk tail frequencies to restore up to `269` evicted core experts across two-tier Probation before Decode token 1 (skipped automatically on `max_tokens = 1` prefill-only requests), and persists `"Q4PXSSD1"` SSD prefixes via `16 KiB`-aligned `O_DIRECT` (`0` FreeBSD `vm0` kernel pages).
4. **Route ④ — `32,768` (`32K`) Autonomous-Agent Context (`Q8_0` KV + `n_ubatch = 512` + Inline Direct-RAM MTP `PrefixSlot` + OpenAI Tool Calls)**: Scales `context_tokens` dynamically up to `32,768` (`10.6 KiB/tok` Trunk + `1.1 KiB/tok` MTP `Q8_0` KV = `~374 MiB` at `32K` with `LLAMA_ATTN_ROT_DISABLE=1`, `30` GDN layers fixed at `~63.5 MiB`), widens Trunk `n_ubatch` to `512` (`88.6–104.4 tok/s` prefill across `1.4K–31.4K` tokens), normalizes OpenAI `role: "tool"` & `assistant` `tool_calls[].function.arguments` (`8 MiB` HTTP payload limit), and packs both `ctx_tgt` and `ctx_dft_` MTP states inline inside `{572, 124, 0, 0} MiB` Direct-RAM `PrefixSlot`s (`31,360` prefix tokens restored in **`87.6 ms`** with **`0` MTP fallbacks**, preserving **`>= 1,038.0 MiB` free Direct RAM** and **`>= 291.0 MiB` free Flexible RAM** at `32,424` tokens).

### Measured PlayStation 5 Hardware Performance (`PPSA99194`, `:8087`, `temperature = 0`)

Sanitized telemetry receipts: [`docs/qualification-profile-a-q4_0.json`](docs/qualification-profile-a-q4_0.json) (`4K`) & [`docs/qualification-profile-a-32k-agent.json`](docs/qualification-profile-a-32k-agent.json) (`32K` Agent, Long-Gen & Prefill).

| Benchmark / Metric | `n_ctx = 4,096` High-Cache Mode (`3,535` trunk + `256` MTP = `3,791` GPU experts) | `n_ctx = 32,768` (`32K`) Autonomous-Agent Mode (`Q8_0` KV, `ubatch = 512`, `2,583` trunk + `256` MTP = `2,839` GPU experts) |
| --- | --- | --- |
| Startup to `:8087` ready & `Q4MOER01` 8-core `preadv` prewarm | **`8.3 – 12.2 s`** (`3,535` slots prewarmed) | **`10.7 – 11.2 s`** (`2,583` trunk + `256` MTP = `2,839` GPU experts) |
| Peak Hot Direct-RAM cache decode (`64–128` tok) | **`83.76 tok/s`** JSON edit / **`74.87 tok/s`** Thinking (`69.76 tok/s` Probe 1B) / **`50.43–54.55 tok/s`** Ja | Same single-binary Wave64 + 1-split MTP + 2-way `131K` consensus Width-4 pipeline |
| **① 5 Distinct Non-Overlapping Prompts (`512–1,024` tok each, `3,840` tok total)** | **`26.19 tok/s` mean** (`26.10 tok/s` weighted, **`22.15 – 32.82 tok/s`**) | **`20.91 tok/s` mean** (`20.68 tok/s` weighted, **`16.81 – 24.70 tok/s`**, **`+15.3%`** vs `FP16` `18.13 tok/s`) |
| **② `32K+` Multi-Turn Autonomous Agent Decode (`~16K → ~24K → ~31.5K → 32,424` tok)** | Max `4,096` tokens | **`20.09 tok/s`** (`16.2K`, `100%` MTP) → **`20.39 tok/s`** (`24.2K`, `100%` MTP) → **`16.89–17.24 tok/s`** (`31.5K`) → **`16.72–17.32 tok/s`** (`32,424` tok, `256` out, `74.92%` MoE hit, `57` neural `MTP2` accepts, `31,360` tok reused in `87.6 ms`, Step 5 prefill **`11.28 s`** vs `129.7 s`, full `CANARY_EARLY_KEY` recall) |
| **③ Prompt Prefill `tok/s` (Cold Uncached / RAM `PrefixCache` / SSD `Q4PXSSD1`)** | Cold `49–104 tok/s`, SSD `4,952–15,349 tok/s` | **Cold `48.45 tok/s` (`411` tok) → `88.55–96.70` (`1.4K`) → `100.03–104.41` (`2.9K`) → `91.1–104.0 tok/s` (`6K–31.4K`)** / **RAM Hit `4,169.0 tok/s`** (`6,048/6,078` reused in `1.46 s`) / **SSD Hit `4,953–15,349 tok/s`** |
| Free OS memory headroom at max load (`Direct >= 1,024 MiB` / `Flexible >= 264 MiB`) | **`1,080.2 MiB` Direct** / **`358.0–380.0 MiB` Flexible** | **`1,038.0 MiB` Direct** (at `32,424` tok; `1,135.4 MiB` up to `24.2K`) / **`291.0 MiB` Flexible** (`0` `vm0` kernel pages consumed) |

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
  * `qwen4-runtime/app.json` の `"context_tokens"`（`256..32768`）に応じて単一バイナリで自動スケーリング：標準 `4,096`（`4K`）構成では **`3,535` トランク ＋ `256` MTP = 計 `3,791` GPU常駐 `Q4_0` experts**、自律エージェント `32,768`（`32K`）構成では **`2,583` トランク ＋ `256` MTP = 計 `2,839` GPU常駐 `Q4_0` experts** を配備。
* **品質保持・4大アーキテクチャ機構（①〜④）**：
  1. **① 1-Split GPU `blk.40` `MTP2`（Width-2/3）・2-Way `131K` 神経-Ngram合意 `8/12/16-gram`（Width-4）・MTP遅延バッチ同期・末尾逆走査 `O(1)` 動的Shortlist＆GPU Argmax縮約**：`ImmutableRowCache` 連携UMA事前キャストでCPU Split-0を除去してMTPを完全1-split GPU化し、Prefill時の `ctx_dft_` 同期を最大 `2,048` トークン単位へバッチ遅延化、さらに32Kプロンプト末尾から `O(1)` ビットマスクで最新動的トークン最大 `4,096` 件を昇順抽出（32.4K時の神経 `MTP2` 採択数 **`2.7倍` 向上**・MTP全体採択率 **`90.8〜91.0%`**）。JSON編集ホット **`83.76 tok/s`**・Thinkingホット **`74.87 tok/s`** を達成。
  2. **② GDNチェックポイント重複排除＋段階的サブウィンドウ All-Hit GPU連続実行（`W = 8..40`）**：GDN状態退避バッファを `72 MiB → 48 MiB` へ最適化して常駐MoEスロットを拡大し、連続ウィンドウ中の外部 `llama_state_seq_get_data_ext` 呼び出しとCPU↔GPU層同期バリアを省略、ミス回復時にも1層先読み＆並列ピンコピーを起動。
  3. **③ Flexibleメモリ活用（`42.1 MiB` `ImmutableRowCache` ＋ `68.4 MiB` `QwenShadowPrefetchRing`）・4並列 `O_DIRECT` Decode/Prefill先読み・Decodeホット＆末尾優先2段階SLRUハンドオフ・`"Q4COAC01"` 共起行列永続化・`O_DIRECT` `"Q4PXSSD1"` SSD PrefixCache**：Shadow PrefetchリングをFlexible RAMへ移設（Direct RAM消費 `0 B`）しつつ `"Q4COAC01"` 共起統計永続化と4並列 `O_DIRECT` ワーカーにより **NVMe読込総数 `-52%` 削減** を達成。さらに前ターンのDecodeホットエキスパート＆最終チャンク頻度を記録して2段階Probationから最大 `269` エキスパートをDecode開始前に一括復元（`max_tokens=1` 時は自動スキップ）します。
  4. **④ `32,768`（`32K`）自律エージェント最適化（`Q8_0` Flash-Attn KV ＋ `n_ubatch = 512` ＋ インラインMTP格納 `{572, 124} MiB` `PrefixSlot` ＋ OpenAI `role: "tool"` / `tool_calls`）**：`Q8_0` KV（`11.7 KiB/tok`、32K時 `~374 MiB`）と `n_ubatch = 512` により、未キャッシュ・差分Prefill速度を **`88.6〜104.4 tok/s`** へ引き上げ。さらに `{572, 124, 0, 0} MiB` Direct-RAM `PrefixSlot` 内へ `ctx_tgt` と `ctx_dft_`（MTP）状態を両方インライン格納（Flexible RAM消費 `0 B`・MTPフォールバック `0件`）し、`32,168` トークン到達時も **`31,360` トークンを `87.6 ms` で復元**（最終ターンPrefill **`129.7秒 → 11.28秒`、`11.5倍` 高速化**）します。
* **37本の `gfx1013` Wave64 専用シェーダ（全バイナリ `< 32 KiB` RDNA 2 SQC I-cache収容）**＆**既存タイトル（`PPSA99191`）との完全分離**（専用Title `PPSA99194`・ポート `8087`・`/app0/qwen4-runtime`・`"Q4MOER01"` / `"Q4COAC01"` / `"Q4PXSSD1"` / `"Q4EXQ401"`）。

### PlayStation 5 実機ベンチマーク結果（Title `PPSA99194`, `:8087`, `temperature = 0`）

実機検証テレメトリ詳細：[`docs/qualification-profile-a-q4_0.json`](docs/qualification-profile-a-q4_0.json)（4K） ／ [`docs/qualification-profile-a-32k-agent.json`](docs/qualification-profile-a-32k-agent.json)（32K自律エージェント・長文生成・Prefill）

#### A. 標準 `4K` 高キャッシュ構成 vs 自律エージェント `32K`（`Q8_0` KV + `ubatch=512`）構成の全体比較

| 計測項目 | 標準 `4K` 構成（`n_ctx = 4,096`, `3,535` trunk + `256` MTP = `3,791` GPU experts） | 自律エージェント `32K` 構成（`n_ctx = 32,768`, `Q8_0` KV, `ubatch = 512`, `2,583` trunk + `256` MTP = `2,839` GPU experts） |
| --- | --- | --- |
| `:8087` 起動完了＆`Q4MOER01` 8コア `preadv` ウォーム | **`8.3 〜 12.2 秒`**（`3,535` スロット展開） | **`10.7 〜 11.2 秒`**（`2,583` trunk + `256` MTP = `2,839` GPU experts） |
| ホットキャッシュ最高デコード速度（64〜128 tok） | JSON編集 **`83.76 tok/s`** ／ Thinking **`74.87 tok/s`**（Probe 1B **`69.76 tok/s`**） ／ 日本語64tok **`50.43 〜 54.55 tok/s`** | 同一Wave64＋1-split MTP＋2-way `131K` 合意Width-4パイプライン搭載 |
| **① 毎回異なる5種プロンプト × `512〜1,024` tok 生成平均（計 `3,840` tok）** | **算術平均 `26.19 tok/s`**（加重 **`26.10 tok/s`**, 範囲 **`22.15 〜 32.82 tok/s`**） | **算術平均 `20.91 tok/s`**（加重 **`20.68 tok/s`**, 範囲 **`16.81 〜 24.70 tok/s`**, 旧FP16比 **`+15.3%`**） |
| **② `32K` 超マルチターン自律エージェント生成・応答（最大 `32,424` tok）** | 上限 `4,096` tok | `16.2K` 時 **`20.09 tok/s`** → `24.2K` 時 **`20.39 tok/s`** → `31.5K` 時 **`16.89〜17.24 tok/s`** → **`32,424` tok時 `16.72〜17.32 tok/s`**（MoE hit **`74.92%`**・神経 `MTP2` 採択 **`57` 件**・`31,360` tok再利用で最終Prefill **`129.7秒 → 11.28秒`**・初期カナリア `739182` 完全想起） |
| **③ プロンプト読み込み（Prefill）速度** | 未キャッシュ `49〜104 tok/s` ／ SSDヒット `4,953〜15,349 tok/s` | **未キャッシュ `48.45 tok/s`（`411` tok）→ `88.55〜96.70`（`1.4K`）→ `100.03〜104.41`（`2.9K`）→ `91.1〜104.0 tok/s`（`6K〜31.4K`）** ／ **RAM `PrefixCache` ヒット実効 `4,169.0 tok/s`**（`6,048/6,078` 再利用 `1.46 s`） ／ **SSD `O_DIRECT` ヒット実効 `4,953〜15,349 tok/s`** |
| 最大負荷時の空きメモリ余裕（下限 `Direct >= 1,024 MiB` / `Flexible >= 264 MiB`） | Direct空き **`1,080.2 MiB`** ／ Flexible空き **`358.0 〜 380.0 MiB`** | `32,424` tok到達時も Direct空き **`1,038.0 MiB`**（`24.2K` 時 **`1,135.4 MiB`**） ／ Flexible空き **`291.0 MiB`**（`vm0` 消費 `0`） |

#### B. 毎回異なる5種プロンプト（`512〜1,024` トークン生成）の個別実測内訳

| タスク（完全独立の未キャッシュ新規プロンプト） | 生成数 | 標準 `4K` (`3,535` slots) | 自律エージェント `32K` (`Q8_0` KV, `2,583` slots) |
| --- | :---: | :---: | :---: |
| 1. Python `asyncio` ワーカープール＋単体テスト実装 | `768` tok | **`28.27 tok/s`** (MoE hit `94.0%`) | **`22.58 tok/s`** (MoE hit `90.7%`, 旧 `18.54`) |
| 2. 日本語技術解説（UMA / NVMe / MoE / MTP 設計論） | `768` tok | **`22.78 tok/s`** (MoE hit `95.3%`) | **`18.54 tok/s`** (MoE hit `91.6%`, 旧 `18.48`) |
| 3. Rust Lock-Free SPSC リングバッファ＋テスト実装 | `768` tok | **`22.15 tok/s`** (MoE hit `93.2%`) | **`16.81 tok/s`** (MoE hit `89.2%`, 旧 `16.00`) |
| 4. PostgreSQL インデックス内部構造＆SQLチューニング | `512` tok | **`24.91 tok/s`** (MoE hit `93.2%`) | **`21.90 tok/s`** (MoE hit `89.5%`, 旧 `15.04`, **`+45.6%`**) |
| 5. TypeScript 自律エージェント実行ループ実装 | `1,024` tok | **`32.82 tok/s`** (MoE hit `95.7%`) | **`24.70 tok/s`** (MoE hit `92.6%`, 旧 `22.58`) |
