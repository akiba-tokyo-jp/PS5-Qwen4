# PS5 Qwen 4

**[English](#english) | [日本語](#日本語)**

---

## English

Experimental **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B` `@ c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0) native inference runtime and standalone headless **OpenAI-compatible HTTP/SSE server** targeting a dedicated **PlayStation 5** title (`PPSA99194`, default port `8087`, model ID `qwen4-35b-a3b`).

Built directly on the qualified PS5 runtime and static Vulkan/RADV driver assets developed in:

* **[`akiba-tokyo-jp/PS5-Vulkan-Inference`](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference)** (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, profile `cumulative-compute-gl2-cache-fastwait`, Mesa 26.2.0 `1ba9874f478657ccf6da72ce55f0260164cc0bd0`, dedicated Blake3-isolated `RADV_PS5_PROFILE_CACHE_ID`)
* **[`akiba-tokyo-jp/PS5-Qwen-Flash-Next`](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next)** (`33121b844490304ec308f8e9d62b0cdb009335ec`, selected runtime lineage `qw1_qw3_ub256_wave64_gdn_conv_l2` for `llama.cpp` `qwen4exp`)

Model weights, native binaries, SDKs, and private provenance inputs are supplied separately. Committed console execution and deployment flags in [`config/development.json`](config/development.json) remain disabled (`false`), and automated CI / GitHub Actions remain disabled. Start with the [documentation index](docs/README.md), [project status](docs/project-status.md), and [getting started guide](docs/getting-started.md).

### Why `Qwen4-35B-A3B` Maps Directly onto `PS5-Qwen-Flash-Next`

Both `Qwen3.8-Flash-Next` (`Qwen4ExpForConditionalGeneration`) and `Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`) share the **exact same `llama.cpp` `qwen4exp` operator graph** (3:1 Gated DeltaNet + Qwen Sparse Attention macro-blocks, 4-stream Hyper-Connections, Layer-2 N-gram PLE lookup + dilated depthwise `conv1d`, and optional 1-layer MTP), while `Qwen4-35B-A3B` compresses total model footprint by **>3x**:

| Architectural dimension | `PS5-Qwen-Flash-Next` (`Qwen3.8-Flash-Next`) | `PS5-Qwen4` (`Qwen4-35B-A3B`) | Impact on PS5 hardware budget |
| --- | --- | --- | --- |
| Layers (`GDN` + `QSA`) | `48` (`36` GDN + `12` QSA) | **`40` (`30` GDN + `10` QSA)** | `-16.7%` layer barriers & QSA KV footprint |
| Hidden size (`n_embd`) & HC (`hc_count x lowrank`) | `2560` (`4 x 320`, `hc_dim = 10240`) | **`2048` (`4 x 256`, `hc_dim = 8192`)** | Unified `ncols == 2048/2560` Wave64 `rms_norm` (`< 30 KiB` SPIR-V) |
| Routed experts (`layers x experts`, `interm`) | `48 x 512 = 24,576` (`640`), top-`10` | **`40 x 256 = 10,240` (`512`), top-`8`** | 0-ULP Wave64 `topk_moe_f32` (`4` logits/lane) & unmodified `Top-8` |
| Direct-RAM MoE residency (`<= 1.987 GiB`/bank) | `3,968 / 24,576` (`16.1%`, `Q2`) | **Profile A (`Q4_0`): `3,463 / 10,240` trunk + `256 / 256` MTP (`3,719` GPU experts)** | Zero-padding `16 KiB` `O_DIRECT` aligned slots (`1,769,472 B` = `108 x 16 KiB`) |
| GDN value heads (`d_inner`) & `PrefixSlot` tiers | `48` (`6144`), `108.0 MiB` base (`562 MiB` 4-slot) | **`32` (`4096`), `60.0 MiB` base (`436 MiB` 4-slot)** | **`-126 MiB` Direct-RAM saved** (`{152, 112, 92, 80} MiB`, full `4,096` ctx) |
| Layer-2 PLE table (`ngram_vocab_size_base`, align) | `20,000,000` (`div 128`, `dim 2560`) | **`10,000,000` (`div 512`, `dim 2048`)** | **2.5x smaller NVMe SSD PLE footprint** (`38.15 GiB` exact `BF16`) |
| Native 1-Layer MTP & All-Hit GPU Continuous Decode | Disabled (`n_tokens = 1`, per-layer sync) | **100% GPU-resident `blk.40` (`Q4_0` + `Q8_0`) lossless Width-2/3 `MTP2` + `<think>`-aware `8/12-gram` Width-4 + Width-2..4 `Q8_0` joins / Wave64 GDN / GPU Top-2 Argmax + `W = 40` merged GPU graph** | **`74.87 tok/s` (`13.36 ms/tok`)** hot Thinking (`67.32–77.09 tok/s` JSON edit, `54.55 tok/s` Ja 64-tok, `59.69 tok/s` Thinking 128-tok) |

### Precision & Cache Profiles (`tools/convert_qwen4.py` & `tools/build_qwen4_openai_server.py`)

* **Profile 0 (Numerical Reference)**: Unquantized `BF16` weights + `35` exact `I64` PLE hash constants (`convert-bf16`).
* **Profile A (`profile_a_q4_0` — Production Target)**: `Q4_0` routed experts (`589,824 B`/role, `1,769,472 B` stride = `108 x 16 KiB`, `0` padding, 40 trunk bundle parts `"Q4EXQ401"`, `16.875 GiB`) + **100% GPU-resident `blk.40` 1-layer MTP (`256` `Q4_0` experts + `Q8_0` matrices, `481.2 MiB`)** + all-`Q8_0` resident GPU matrices (`2.35 GiB`) + unmodified `BF16` Layer-2 PLE & `token_embd` + quality-preserving `Top-8` routing (`3,463` trunk Direct-RAM slots + `256` `blk.40` MTP experts = **`3,719` total GPU-resident `Q4_0` experts**, `1.902 GiB`/bank).

### Quality-Preserving Speedup Architecture (Routes ①–③)

1. **Route ① — Native 1-Layer `blk.40` Lossless Multi-Step `MTP2` (Width-2/3), `<think>`-Aware `8/12-gram` Hybrid Speculative Decode (Width-4), & Multi-Token GPU Graph/Argmax Turbo**: Quantizes Qwen 4's built-in `blk.40.*` Multi-Token Prediction layer (`Q4_0` routed experts + `Q8_0` dense/shared matrices via pure-Python `pack-quantize-mtp`) and keeps all 256 `blk.40` experts permanently resident in `Vulkan0` Direct-RAM. Extends all 4 resident `Q8_0` projection joins (`wqkv+gate`, `alpha+beta`, `qsa_iq+ik`, 3-way `wq+wk+wv`, `-93` `MUL_MAT` dispatches/step via zero-copy strided views) and in-place Wave64 GDN `conv1d + SiLU + Dual-(Q,K) L2-Norm` (`ps5_gdn_conv_silu_l2_dec1.comp`, `-90` dispatches/step) across `1 <= n_tokens <= 4`, crops `blk.40` pre-FFN rows via `inp_out_ids` (`-22` to `-61 MiB` GDDR6/step), and reduces `248,320`-vocab FP32 logits on-GPU to `4,112 B/token` `"Q4AM"` Top-2 + Margin + IEEE `NaN`/`Inf` packets (`ps5_argmax_margin.comp`, `-64.0%` GPU→CPU UMA readback bytes). Confidence-gated 2-step `MTP2` (**`97.73%` Step-2 acceptance**) verifies 3 tokens per trunk pass, while `<think>`-aware conflict-poisoned `8/12-gram` (`NgramModDrafter`, **`92.00%` precision**) extends structured/JSON/code spans to Width-4 (**`67.32–77.09 tok/s`**) while deferring `<think>...</think>` reasoning spans to `MTP2` (**`74.87 tok/s`** 64-tok, **`59.69 tok/s`** 128-tok).
2. **Route ② — All-Hit Layer Continuous GPU Multi-Layer Execution (`W = 40`, Width 1–4)**: Records strided `n_tokens <= 4` (`128 B`/layer) `topk_moe` expert IDs directly into host-cached UMA (`g_qwen_spec_sel_buf`), snapshots live-in and in-place GDN recurrent/conv spans into a `72 MiB` device buffer (`g_qwen_spec_ckpt_buf`) in `O(N)` graph linear time, and merges up to all 40 trunk layers into a single continuous `ggml_graph_view` submission (`700–1,298` CPU↔GPU layer barriers elided per request, `0` replays on all-hit windows).
3. **Route ③ — Direct-RAM `Q4_0` Residency (`3,719` GPU Experts), Adaptive SLRU (`floor / 2`), `Q4PXSSD1` MTP Persistence, & Cold-Gated Shadow Router `O_DIRECT` Prefetch**: Expands total GPU-resident `Q4_0` experts to **`3,719`** (`3,463` unified 40-layer SLRU trunk slots at `1.902 GiB < 2.00 GiB`/bank + `256` permanently resident `blk.40` `Q4_0` MTP experts), halves per-layer SLRU minimum floor (`43` slots/layer with `16,384`-route decay horizon), persists `mtp_state` + `mtp_pending_h` inside `"Q4PXSSD1"` SSD prefix files for zero-fallback MTP across warm reboots, and overlaps cold multi-miss layers (`fills >= 2`) with a Direct-memory WB `FP16` (`F16C` + `VMOVNTDQA`) next-layer Shadow Router `O_DIRECT` prefetch ring (`0` tracked CPU heap bytes, `0` background NVMe ops once warm) while retaining all 4 `{152, 112, 92, 80} MiB` `PrefixSlot`s (`436 MiB`) and `>= 1.015 GiB` free Direct-RAM headroom.

### Measured PlayStation 5 Hardware Performance (`PPSA99194`, `:8087`, `n_ctx = 4096`, `n_ubatch = 256`)

Full sanitized telemetry receipt: [`docs/qualification-profile-a-q4_0.json`](docs/qualification-profile-a-q4_0.json).

| Metric | Profile A (`Q4_0`, `3,719` GPU experts + MTP + `W=40` — Production) | Profile A Initial Baseline (`d4809fc`, `3,456` slots, `W=1`, No MTP) |
| --- | --- | --- |
| Startup to `:8087` ready (warm shader cache) | **`8.3 – 10.95 s`** (`backend 75.8 ms`, `load 5.39 s`, `ctx 1.54 s`) | `10.11 s` (`backend 84.6 ms`, `load 4.93 s`, `ctx 1.50 s`) |
| Warm-reboot `Q4MOER01` 8-core `preadv` prewarm | `3,463` slots (`6.13 GB`) in **`1.81 s` (`3.38 GB/s`)** | `3,456` slots (`6.12 GB`) in `1.83 s` (`3.35 GB/s`) |
| Cold / Warm Pass 1 sustained decode (`temperature = 0`) | **`16.58 – 30.81 tok/s`** cold (`37.45 – 38.25 tok/s` cold JSON edit, `0` MTP fallbacks) | `19.33 – 25.83 tok/s` cold (`23.18 tok/s` warm Pass 1) |
| Hot Direct-RAM cache decode (`temperature = 0`) | **`74.87 tok/s`** Thinking `64`-tok (**`74.21 tok/s`** `48`-tok; **`59.69 tok/s`** `128`-tok) / **`67.32 – 77.09 tok/s`** JSON edit (`128`-tok) / **`54.55 tok/s`** Ja (`64`-tok; **`32.94 – 33.43 tok/s`** `128`-tok) | `51.65 tok/s` (`19.36 ms/tok`) |
| Multi-turn Japanese Turn 2 TTFT (`PrefixSlot` hit) | **`1,264.1 – 1,391.8 ms`** (`204` tokens restored + persisted MTP state) | `1,399.1 ms` (`204` tokens restored in `16.4 ms`) |
| Lossless `MTP` / `MTP2` / `ngram` acceptance & elided syncs | **`91.88%` overall (`2,420/2,634`) / `97.73%` `MTP2` (`603/617`) / `97.8%` JSON edit** (`630 – 1,298` syncs elided/req) | N/A (`0` MTP, `0` elided layer syncs) |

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

* [`native/app/`](native/app/) & [`native/driver/`](native/driver/) — Headless OpenAI server (`:8087`), inference engine, 36 Wave64 SPIR-V shaders (`< 32 KiB` each), tiered `"Q4PXSSD1"` prefix & `"Q4MOER01"` MoE caches, 8-core zero-copy `O_DIRECT preadv` 40-part bundle DMA, PLE precast fusion, and static RADV platform bindings
* [`native/qwen4/`](native/qwen4/), [`native/qwen_flash_next/`](native/qwen_flash_next/) & [`patches/`](patches/) — `Qwen4-35B-A3B` dependency lock ([`dependencies.lock.json`](native/qwen4/dependencies.lock.json)), `"Q4EXQ401"` bundle layout contract, and `llama.cpp` (`0006-qwen4-moe-vocab-and-hc-norm.patch`) / GGML Vulkan patches
* [`cmake/`](cmake/), [`tools/`](tools/) & [`tests/`](tests/) — `qwen4.py`, `convert_qwen4.py`, `build_qwen4_openai_server.py` (`PPSA99194` SELF builder), `build_openai_api_server.py`, guarded console tools, and 8 Python + C++20 + PS5 ELF/SELF host verification suites
* [`config/`](config/), [`web/`](web/) & [`docs/`](docs/README.md) — Guarded policy (`development.json`), title configuration (`PPSA99194`, port `8087`), `Qwen4-35B-A3B` geometry manifest, `PS5 Qwen 4` browser monitor, and technical documentation

Project-authored code is [MIT licensed](LICENSE); `Qwen/Qwen4-35B-A3B` model weights are released by Qwen under Apache-2.0, and `PS5-Vulkan-Inference` retains its upstream GPL-3.0-or-later / Mesa MIT / LGPL-2.1-or-later terms. Unofficial community research project, unaffiliated with Sony or Alibaba/Qwen.

---

## 日本語

1台の **PlayStation 5** 上で **Qwen4-35B-A3B**（`Qwen/Qwen4-35B-A3B` `@ c93e56b88723044caa5fb44d752795e41f7a0cc8`、Apache-2.0）をネイティブ実行するための実験的推論ランタイムおよびヘッドレス **OpenAI互換 HTTP/SSE APIサーバー**（専用Title `PPSA99194`、デフォルトポート `8087`、モデルID `qwen4-35b-a3b`）です。

既存のPS5実機検証済み資産である以下2プロジェクトを直接継承して構築されています：

* **[`akiba-tokyo-jp/PS5-Vulkan-Inference`](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference)**（`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`、プロファイル `cumulative-compute-gl2-cache-fastwait`、専用Blake3 `RADV_PS5_PROFILE_CACHE_ID` 分離シェーダキャッシュ）
* **[`akiba-tokyo-jp/PS5-Qwen-Flash-Next`](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next)**（`33121b844490304ec308f8e9d62b0cdb009335ec`、現行ランタイム系統 `qw1_qw3_ub256_wave64_gdn_conv_l2`）

モデル重み・ネイティブバイナリ・SDK・非公開provenance入力はリポジトリに含まれず、[`config/development.json`](config/development.json) の実機通信・デプロイフラグおよびCIはすべて無効（`false`）に固定されています。詳細は [ドキュメント案内](docs/README.md)・[プロジェクトステータス](docs/project-status.md)・[セットアップ手順](docs/getting-started.md) を参照してください。

### `PS5-Qwen4` 実装・実機検証済みアーキテクチャ要点（Phase 1〜5 ＋ 品質保持高速化 ①〜③ 完了）

* **本番量子化・Direct-RAM常駐プロファイル（`profile_a_q4_0`、無変更 `Top-8` ルーティング維持）**：
  * Routed Experts `Q4_0`（1スロット `1,769,472 B` = `108 × 16 KiB`、パディング `0`、40パート `"Q4EXQ401"`、計 `16.875 GiB`）＋ **100% GPU常駐 `blk.40` 1層MTP（`256` `Q4_0` experts ＋ `Q8_0` 行列、`481.2 MiB`）** ＋ GPU常駐重み全 `Q8_0`（`2.35 GiB`）＋ Layer 2 PLE / `token_embd` 無変更 `BF16`。トランク **`3,463` スロット ＋ MTP常駐 `256` experts = 計 `3,719` GPU常駐 `Q4_0` experts（各バンク `1.902 GiB < 2.00 GiB`）**。
* **品質100%保持・3大アーキテクチャ高速化（①〜③）**：
  1. **① Qwen 4 ネイティブ 1層 `MTP2`（`blk.40.*` ロスレス Width-2/3）・`<think>` 対応 `8/12-gram` ハイブリッド投機デコード（Width-4）・マルチトークンGPU融合＆GPU Top-2 Argmax縮約**：`blk.40` 全256エキスパートをGPU Direct-RAMに完全常駐させ、全4種の常駐 `Q8_0` 射影結合（ゼロコピーviewによる `1..4` トークン化で `-93` `MUL_MAT`/step）・in-place Wave64 GDN `conv1d + SiLU + Dual-L2`（`ps5_gdn_conv_silu_l2_dec1.comp` の `1..4` トークン対応で `-90` dispatch/step）・`blk.40` FFN前 `inp_out_ids` 行クロップ（`-22 〜 -61 MiB` GDDR6/step）・`248,320` 語彙FP32ロジットのGPU上 `4,112 B/token` `"Q4AM"` Top-2＋マージン縮約（`ps5_argmax_margin.comp`、GPU→CPU UMA読み戻し `-64.0%`）を統合。2ステップ `MTP2`（**`97.73%` 採択**）と `<think>...</think>` 推論区間自動退避付き `8/12-gram`（精度 **`92.00%`**）により、`n_ctx = 4,096` と品質100%を維持したまま Thinking **`74.87 tok/s`**（64tok・128tok **`59.69 tok/s`**）・JSON編集 **`67.32 〜 77.09 tok/s`** を達成。
  2. **② All-Hitレイヤー GPU連続実行（`W = 40`、Width 1〜4対応）**：最大4トークン分の `topk_moe` ストライド `ids`（`128 B`/層）をHostCached UMA（`g_qwen_spec_sel_buf`）へ直接記録し、`O(N)` グラフ走査＋`72 MiB` GPUチェックポイント（`g_qwen_spec_ckpt_buf`）により全40層を単一 `ggml_graph_view` として連続実行（1リクエストあたり **`700 〜 1,298` 回のCPU↔GPU層同期バリアを省略**）。
  3. **③ Direct-RAM `Q4_0` 常駐拡張（`3,719` GPU experts）・適応型SLRU・`Q4PXSSD1` MTP永続化・コールド限定 Shadow Router `O_DIRECT` 非同期先読み**：全40層統合SLRU層フロア半減（`43` スロット/層、`16,384` ルート減衰周期）＋ `"Q4PXSSD1"` SSD Prefix MTP状態永続化に加え、コールド多ミス層（`fills >= 2`）ではDirectメモリ直割り当てのWB `FP16`（`F16C` + `VMOVNTDQA`）次層Shadow Router非同期 `O_DIRECT` 先読みリング（CPU管理ヒープ消費 `0 B`、ウォーム時は背景NVMe I/O `0`）がGPU演算とSSD転送を重ね合わせ、4つの `PrefixSlot`（`436 MiB`）と **`1.015 GiB` 以上のDirect-RAM空き余裕**を維持。
* **36本の `gfx1013` Wave64 専用シェーダ（全バイナリ `< 32 KiB` RDNA 2 SQC I-cache収容）**＆**既存タイトル（`PPSA99191`）との完全分離**（専用Title `PPSA99194`・ポート `8087`・`/app0/qwen4-runtime`・`"Q4MOER01"` / `"Q4PXSSD1"` / `"Q4EXQ401"`）。

### PlayStation 5 実機ベンチマーク結果（Title `PPSA99194`, `:8087`, `n_ctx = 4096`, `n_ubatch = 256`）

実機検証テレメトリ詳細：[`docs/qualification-profile-a-q4_0.json`](docs/qualification-profile-a-q4_0.json)

| 計測項目 | Profile A（`Q4_0`, `3,719` GPU experts ＋ ①〜③＋微調整適用 / 本番） | Profile A 初期ベースライン（`d4809fc`, `3,456` スロット） |
| --- | --- | --- |
| 実機パッケージ容量（21 GGUF + 40 バンドル） | `75.71 GiB`（`blk.40` `Q4_0`/`Q8_0` 量子化済） | `76.84 GiB`（常駐率 `33.75%`） |
| `:8087` 起動完了時間（シェーダキャッシュ温時） | **`8.3 〜 10.95 秒`**（`load 5.39 s`, `ctx 1.54 s`） | `10.11 秒`（`load 4.93 s`, `ctx 1.50 s`） |
| 再起動時 `Q4MOER01` 8コア `preadv` 事前ウォーム | `3,463` スロット（`6.13 GB`）を **`1.81 秒`（`3.38 GB/s`）** で展開 | `3,456` スロット（`6.12 GB`）を `1.83 秒`（`3.35 GB/s`）で展開 |
| コールド／ウォーム初回デコード速度（`temperature = 0`） | コールド **`16.58 〜 30.81 tok/s`**（JSON編集コールド **`37.45 〜 38.25 tok/s`**、MTP fallback `0`） | コールド `19.33 〜 25.83 tok/s`／ウォーム初回 `23.18 tok/s` |
| ホットキャッシュ時デコード最高速度（`temperature = 0`） | Thinking **`74.87 tok/s`**（64tok・48tok **`74.21 tok/s`**・128tok **`59.69 tok/s`**）／JSON編集 **`67.32 〜 77.09 tok/s`**（128tok）／日本語64tok **`54.55 tok/s`**（128tok **`32.94 〜 33.43 tok/s`**） | `51.65 tok/s`（`19.36 ms/tok`） |
| 日本語マルチターン Turn 2 TTFT（Prefix再利用） | **`1,264.1 〜 1,391.8 ms`**（`204` トークン＋SSD永続化MTP状態を復元） | `1,399.1 ms`（`204` トークンを `16.4 ms` で復元） |
| ロスレス MTP / MTP2 / N-gram 採択率 ／ 層同期省略数 | **全体 `91.88%`（`2,420/2,634`）・`MTP2` `97.73%`（`603/617`）・JSON編集 `97.8%`** ／ **`630 〜 1,298` 回/req 省略** | 非搭載（`0` 回） |
| 日本語・推論品質特性 | **全ケースで `Q4_0` + `Top-8` と数学的厳密一致（ロスレスMTP検証）** | 自然な日本語・技術推論を維持 |
