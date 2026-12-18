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
| Direct-RAM MoE residency (`<= 1.987 GiB`/bank) | `3,968 / 24,576` (`16.1%`, `Q2`) | **Profile A (`Q4_0`): `3,535` (`4K`) / `2,391` (`32K`) trunk + `256` MTP (`3,791` / `2,647` GPU experts)** | Zero-padding `16 KiB` `O_DIRECT` aligned slots (`1,769,472 B` = `108 x 16 KiB`) |
| `FP16` Flash-Attn KV & `PrefixSlot` tiers | `FP32` KV (`4,096` ctx max), `562 MiB` 4-slot | **Lossless `FP16` Trunk+MTP KV (`22 KiB/tok`) + Vulkan Flash Attention (`4K`–`32K` ctx)** | `{152,112,92,80} MiB` (`4K`) or `{712,68,64,64} MiB` (`32K`) + zero-`vm0` `O_DIRECT` SSD `"Q4PXSSD1"` |
| Layer-2 PLE table (`ngram_vocab_size_base`, align) | `20,000,000` (`div 128`, `dim 2560`) | **`10,000,000` (`div 512`, `dim 2048`)** | **2.5x smaller NVMe SSD PLE footprint** (`38.15 GiB` exact `BF16`) |
| Native 1-Layer MTP & All-Hit GPU Continuous Decode | Disabled (`n_tokens = 1`, per-layer sync) | **1-split GPU `blk.40` (`Q4_0` + `Q8_0`) Width-2/3 `MTP2` + Consensus `8/12-gram` Width-4 + `W = 40` merged GPU graph** | **`83.76 tok/s`** hot JSON edit, **`74.87 tok/s`** Thinking, **`26.19 tok/s`** (`4K`) / **`18.13–19.10 tok/s`** (`32K`) 5-prompt `512–1,024`-tok mean, **`16.37–20.52 tok/s`** at `16K–32.4K` agent ctx |

### Precision & Cache Profiles (`tools/convert_qwen4.py` & `tools/build_qwen4_openai_server.py`)

* **Profile 0 (Numerical Reference)**: Unquantized `BF16` weights + `35` exact `I64` PLE hash constants (`convert-bf16`).
* **Profile A (`profile_a_q4_0` — Production Target, `4K`–`32K` Context)**: `Q4_0` routed experts (`589,824 B`/role, `1,769,472 B` stride = `108 x 16 KiB`, `0` padding, 40 trunk bundle parts `"Q4EXQ401"`, `16.875 GiB`) + **100% GPU-resident 1-split `blk.40` 1-layer MTP (`256` `Q4_0` experts + `Q8_0` matrices, `481.2 MiB`)** + all-`Q8_0` resident GPU matrices (`2.35 GiB`) + unmodified `BF16` Layer-2 PLE & `token_embd` + lossless `FP16` Trunk/MTP KV caches with Vulkan Flash Attention + unmodified `Top-8` routing (**`3,535` trunk + `256` MTP = `3,791` GPU experts** at `n_ctx = 4,096`; **`2,391` trunk + `256` MTP = `2,647` GPU experts** at `n_ctx = 32,768`).

### Quality-Preserving Speedup & `32K` Autonomous-Agent Architecture (Routes ①–④)

1. **Route ① — Native 1-Layer `blk.40` 1-Split GPU `MTP2` (Width-2/3), `<think>`-Aware Consensus `8/12-gram` Hybrid (Width-4), & GPU Argmax/Shortlist Turbo**: Keeps all 256 `blk.40` `Q4_0` experts permanently resident in `Vulkan0` Direct-RAM, eliminates CPU Split-0 `ggml_get_rows` via `ImmutableRowCache`-backed `BF16 -> F32` UMA input precast (`1`-split GPU `graph_mtp`), adds a `32,768`-row (`32,512` static + `256` dynamic prompt/output tokens) Wave64 `Q8_0` MTP shortlist kernel (`ps5_mtp_shortlist_q8_0.comp`, `-86.9%` draft LM-head bytes while keeping full `248,320`-vocab target verification 100% lossless), fuses Width-2..4 zero-copy `Q8_0` joins (`-93` `MUL_MAT`/step) + Wave64 GDN `conv1d+SiLU+Dual-L2` (`-90` dispatches/step), and reduces `248,320`-vocab logits on-GPU to `4,112 B/token` `"Q4AM"` packets (`ps5_argmax_margin.comp`, decoded losslessly across both MTP and target-only greedy paths).
2. **Route ② — Graduated All-Hit Continuous GPU Multi-Layer Execution (`W = 8..40`, Width 1–4) & GDN Checkpoint Deduplication**: Deduplicates redundant live-in GDN recurrent/conv checkpoint copies (`72 MiB -> 48 MiB`, freeing `+24` Direct-RAM MoE slots and eliding external `llama_state_seq_get_data_ext` snapshots during continuous windows) and merges up to all 40 trunk layers into continuous `ggml_graph_view` submissions (`40 -> 10 -> 8 -> 1` AIMD sub-windows).
3. **Route ③ — Adaptive Direct-RAM `Q4_0` Residency, `42.1 MiB` Flexible-RAM `ImmutableRowCache`, 2-Lane 4-Row `O_DIRECT` Shadow Prefetch, & Zero-`vm0` `O_DIRECT` `"Q4PXSSD1"` SSD Store**: Combines Strata-style prefill Probation admission + `O(1)` `2,560`-key decode protection, `42.1 MiB` Flexible-RAM `mmap` PLE/`token_embd` row caching (`0 B` Direct-RAM used), 2-worker parallel 4-row `FP16` Co-Activation Shadow Router `O_DIRECT` prefetch (`+93.8%` cold prefetch hits), and `16 KiB`-aligned `O_DIRECT` `"Q4PXSSD1"` SSD prefix I/O (`0` FreeBSD `vm0` kernel buffer-cache pages).
4. **Route ④ — `32,768` (`32K`) Autonomous-Agent Context (`FP16` KV + Vulkan Flash Attention + OpenAI Tool Calls)**: Scales `context_tokens` dynamically up to `32,768` (`20 KiB/tok` Trunk + `2 KiB/tok` MTP `FP16` KV = `704 MiB` at `32K`, `30` GDN layers fixed at `~63.5 MiB`), normalizes OpenAI `role: "tool"` & `assistant` `tool_calls[].function.arguments` for Qwen 4's official Jinja `chat_template` (`8 MiB` HTTP payload limit), and protects `canonical_32` `712 MiB` Direct-RAM `PrefixSlot` snapshots across multi-turn agent loops (`24K–31K+` prefix tokens restored in `~107 ms`, preserving **`>= 1,106 MiB` free Direct RAM** and **`>= 358 MiB` free Flexible RAM** at `32,411` tokens).

### Measured PlayStation 5 Hardware Performance (`PPSA99194`, `:8087`, `n_ubatch = 256`, `temperature = 0`)

Sanitized telemetry receipts: [`docs/qualification-profile-a-q4_0.json`](docs/qualification-profile-a-q4_0.json) (`4K`) & [`docs/qualification-profile-a-32k-agent.json`](docs/qualification-profile-a-32k-agent.json) (`32K` Agent, Long-Gen & Prefill).

| Benchmark / Metric | `n_ctx = 4,096` High-Cache Mode (`3,535` trunk + `256` MTP = `3,791` GPU experts) | `n_ctx = 32,768` (`32K`) Autonomous-Agent Mode (`2,391` trunk + `256` MTP = `2,647` GPU experts) |
| --- | --- | --- |
| Startup to `:8087` ready & `Q4MOER01` 8-core `preadv` prewarm | **`8.3 – 12.2 s`** (`3,535` slots prewarmed) | **`12.0 – 12.2 s`** (`2,391` slots prewarmed in **`1.28 s`**) |
| Peak Hot Direct-RAM cache decode (`64–128` tok) | **`83.76 tok/s`** JSON edit / **`74.87 tok/s`** Thinking (`69.76 tok/s` Probe 1B) / **`50.43–54.55 tok/s`** Ja | Same single-binary Wave64 + 1-split MTP + consensus Width-4 pipeline |
| **① 5 Distinct Non-Overlapping Prompts (`512–1,024` tok each, `3,840` tok total)** | **`26.19 tok/s` mean** (`26.10 tok/s` weighted, **`22.15 – 32.82 tok/s`**) | **`18.13 – 19.10 tok/s` mean** (`18.28 – 19.15 tok/s` weighted, **`15.04 – 25.30 tok/s`**) |
| **② `32K+` Multi-Turn Autonomous Agent Decode (`~16K → ~24K → ~31.5K → 32,411` tok)** | Max `4,096` tokens | **`20.41 tok/s`** (`16.2K`) → **`20.52 tok/s`** (`24.2K`) → **`20.12 tok/s`** (`31.5K`) → **`16.37 tok/s`** (`32,411` tok, `256` out, `90.9%` MTP, full recall `0..32K+`) |
| **③ Prompt Prefill `tok/s` (Cold Uncached / RAM `PrefixCache` / SSD `Q4PXSSD1`)** | Cold `39–64 tok/s`, SSD `4,952–15,349 tok/s` | **Cold `39.43 tok/s` (`409` tok) → `56.28` (`1.4K`) → `60.37` (`2.9K`) → `61.3–65.4 tok/s` (`6K–31.4K`)** / **RAM Hit `1,923.4 tok/s`** (`6,016/6,076` reused in `3.16 s`) / **SSD Hit `4,953–15,349 tok/s`** |
| Free OS memory headroom at max load (`Direct >= 1,024 MiB` / `Flexible >= 264 MiB`) | **`1,080.2 MiB` Direct** / **`358.0–380.0 MiB` Flexible** | **`1,106.0 MiB` Direct** (at `32,411` tok) / **`358.0 MiB` Flexible** (`0` `vm0` kernel pages consumed) |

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
  * Routed Experts `Q4_0`（1スロット `1,769,472 B` = `108 × 16 KiB`、パディング `0`、40パート `"Q4EXQ401"`、計 `16.875 GiB`）＋ **100% GPU常駐 1-split `blk.40` 1層MTP（`256` `Q4_0` experts ＋ `Q8_0` 行列、`481.2 MiB`）** ＋ GPU常駐重み全 `Q8_0`（`2.35 GiB`）＋ Layer 2 PLE / `token_embd` 無変更 `BF16` ＋ **Trunk/MTP `FP16` KVキャッシュ＆Vulkan Flash Attention**。
  * `qwen4-runtime/app.json` の `"context_tokens"`（`256..32768`）に応じて単一バイナリで自動スケーリング：標準 `4,096`（`4K`）構成では **`3,535` トランク ＋ `256` MTP = 計 `3,791` GPU常駐 `Q4_0` experts**、自律エージェント `32,768`（`32K`）構成では **`2,391` トランク ＋ `256` MTP = 計 `2,647` GPU常駐 `Q4_0` experts** を配備。
* **品質100%保持・4大アーキテクチャ機構（①〜④）**：
  1. **① 1-Split GPU `blk.40` `MTP2`（Width-2/3）・神経-Ngram合意 `8/12-gram`（Width-4）・`32,768` 語彙 `Q8_0` Shortlist＆GPU Argmax縮約**：`ImmutableRowCache` 連携UMA事前キャストでCPU Split-0を除去してMTPを完全1-split GPU化し、Wave64 `ps5_mtp_shortlist_q8_0.comp`（ドラフトLM head転送 `-86.9%`、ターゲット本体は `248,320` 全語彙で100%ロスレス検証）および `ps5_argmax_margin.comp`（`4,112 B/token` `"Q4AM"` パケット縮約、非MTP経路でも完全復号）を統合。JSON編集ホット **`83.76 tok/s`**・Thinkingホット **`74.87 tok/s`**（Probe 1B **`69.76 tok/s`**）を達成。
  2. **② GDNチェックポイント重複排除＋段階的サブウィンドウ All-Hit GPU連続実行（`W = 8..40`）**：GDN状態退避バッファを `72 MiB → 48 MiB` へ最適化して常駐MoEスロットを拡大し、連続ウィンドウ中の外部 `llama_state_seq_get_data_ext` 呼び出しと1リクエストあたり数百〜千回超のCPU↔GPU層同期バリアを省略。
  3. **③ Flexibleメモリ `42.1 MiB` `ImmutableRowCache`・2並列4行 `O_DIRECT` Shadow Prefetch・カーネルページ消費ゼロ `O_DIRECT` `"Q4PXSSD1"` SSD PrefixCache**：コールド時のShadow Router先読み的中数を `+93.8%` 引き上げるとともに、SSD `PrefixCache` の読み書きも `16 KiB` アライン `O_DIRECT` 化して FreeBSD `vm0` カーネルページキャッシュ消費をゼロ化。
  4. **④ `32,768`（`32K`）自律エージェント対応（`FP16` Flash-Attn KV ＋ OpenAI `role: "tool"` / `tool_calls` ＋ `712 MiB` `canonical_32` PrefixCache保護）**：40層中30層が長さ非依存の線形GDN層（固定 `~63.5 MiB`）、残り10層のQSA＋MTP 1層が `FP16` Flash Attention（`22 KiB/tok`、32K時 `704 MiB`）であるため、32K到達時も二次関数的な速度低下を起こさず高速動作。マルチターンエージェント実行時（`8 MiB` HTTPペイロード対応）も `712 MiB` の `slots_[0]` が `24K〜31K+` トークンの `canonical_32` スナップショットを約 `107 ms` で復元し、追加ツール出力の差分のみを高速Prefillします。
* **37本の `gfx1013` Wave64 専用シェーダ（全バイナリ `< 32 KiB` RDNA 2 SQC I-cache収容）**＆**既存タイトル（`PPSA99191`）との完全分離**（専用Title `PPSA99194`・ポート `8087`・`/app0/qwen4-runtime`・`"Q4MOER01"` / `"Q4PXSSD1"` / `"Q4EXQ401"`）。

### PlayStation 5 実機ベンチマーク結果（Title `PPSA99194`, `:8087`, `n_ubatch = 256`, `temperature = 0`）

実機検証テレメトリ詳細：[`docs/qualification-profile-a-q4_0.json`](docs/qualification-profile-a-q4_0.json)（4K） ／ [`docs/qualification-profile-a-32k-agent.json`](docs/qualification-profile-a-32k-agent.json)（32K自律エージェント・長文生成・Prefill）

#### A. 標準 `4K` 高キャッシュ構成 vs 自律エージェント `32K` 構成の全体比較

| 計測項目 | 標準 `4K` 構成（`n_ctx = 4,096`, `3,535` trunk + `256` MTP = `3,791` GPU experts） | 自律エージェント `32K` 構成（`n_ctx = 32,768`, `2,391` trunk + `256` MTP = `2,647` GPU experts） |
| --- | --- | --- |
| `:8087` 起動完了＆`Q4MOER01` 8コア `preadv` ウォーム | **`8.3 〜 12.2 秒`**（`3,535` スロット展開） | **`12.0 〜 12.2 秒`**（`2,391` スロットを **`1.28 秒`** で展開） |
| ホットキャッシュ最高デコード速度（64〜128 tok） | JSON編集 **`83.76 tok/s`** ／ Thinking **`74.87 tok/s`**（Probe 1B **`69.76 tok/s`**） ／ 日本語64tok **`50.43 〜 54.55 tok/s`** | 同一Wave64＋1-split MTP＋合意Width-4パイプライン搭載 |
| **① 毎回異なる5種プロンプト × `512〜1,024` tok 生成平均（計 `3,840` tok）** | **算術平均 `26.19 tok/s`**（加重 **`26.10 tok/s`**, 範囲 **`22.15 〜 32.82 tok/s`**） | **算術平均 `18.13 〜 19.10 tok/s`**（加重 **`18.28 〜 19.15 tok/s`**, 範囲 **`15.04 〜 25.30 tok/s`**） |
| **② `32K` 超マルチターン自律エージェント生成速度（最大 `32,411` tok）** | 上限 `4,096` tok | `16.2K` 時 **`20.41 tok/s`** → `24.2K` 時 **`20.52 tok/s`** → `31.5K` 時 **`20.12 tok/s`** → **`32,411` tok時 `16.37 tok/s`**（256tok出力・MTP採択 `90.9%`・全バッチ記憶保持確認） |
| **③ プロンプト読み込み（Prefill）速度** | 未キャッシュ `39〜64 tok/s` ／ SSDヒット `4,953〜15,349 tok/s` | **未キャッシュ `39.43 tok/s`（`409` tok）→ `56.28`（`1.4K`）→ `60.37`（`2.9K`）→ `61.3〜65.4 tok/s`（`6K〜31.4K`）** ／ **RAM `PrefixCache` ヒット実効 `1,923.4 tok/s`**（`6,016/6,076` 再利用 `3.16 s`） ／ **SSD `O_DIRECT` ヒット実効 `4,953〜15,349 tok/s`** |
| 最大負荷時の空きメモリ余裕（下限 `Direct >= 1,024 MiB` / `Flexible >= 264 MiB`） | Direct空き **`1,080.2 MiB`** ／ Flexible空き **`358.0 〜 380.0 MiB`** | `32,411` tok到達時も Direct空き **`1,106.0 MiB`** ／ Flexible空き **`358.0 MiB`**（`vm0` 消費 `0`） |

#### B. 毎回異なる5種プロンプト（`512〜1,024` トークン生成）の個別実測内訳

| タスク（完全独立の未キャッシュ新規プロンプト） | 生成数 | 標準 `4K` (`3,535` slots) | 自律エージェント `32K` (`2,391` slots) |
| --- | :---: | :---: | :---: |
| 1. Python `asyncio` ワーカープール＋単体テスト実装 | `768` tok | **`28.27 tok/s`** (MoE hit `94.0%`) | **`18.54 〜 20.68 tok/s`** (MoE hit `88.4〜90.1%`) |
| 2. 日本語技術解説（UMA / NVMe / MoE / MTP 設計論） | `768` tok | **`22.78 tok/s`** (MoE hit `95.3%`) | **`18.44 〜 18.48 tok/s`** (MoE hit `91.1〜91.7%`) |
| 3. Rust Lock-Free SPSC リングバッファ＋テスト実装 | `768` tok | **`22.15 tok/s`** (MoE hit `93.2%`) | **`16.00 〜 16.67 tok/s`** (MoE hit `87.0〜88.4%`) |
| 4. PostgreSQL インデックス内部構造＆SQLチューニング | `512` tok | **`24.91 tok/s`** (MoE hit `93.2%`) | **`14.42 〜 15.04 tok/s`** (MoE hit `87.4〜88.4%`) |
| 5. TypeScript 自律エージェント実行ループ実装 | `1,024` tok | **`32.82 tok/s`** (MoE hit `95.7%`) | **`22.58 〜 25.30 tok/s`** (MoE hit `91.1〜92.5%`) |
