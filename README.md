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
| Direct-RAM MoE residency (`<= 1.987 GiB`/bank) | `3,968 / 24,576` (`16.1%`, `Q2`) | **Profile A (`Q4_0`): `3,463 / 10,240` trunk + `256 / 256` MTP (`3,719` GPU experts)**<br>**Profile B (`Q2_K`/`Q2_0`): `6,144 / 10,240` (`60.00%`, `2 x 20`-layer banks)** | Zero-padding `16 KiB` `O_DIRECT` aligned slots (`1,769,472 B` / `983,040 B`) |
| GDN value heads (`d_inner`) & `PrefixSlot` tiers | `48` (`6144`), `108.0 MiB` base (`562 MiB` 4-slot) | **`32` (`4096`), `60.0 MiB` base (`436 MiB` 4-slot)** | **`-126 MiB` Direct-RAM saved** (`{152, 112, 92, 80} MiB`, full `4,096` ctx) |
| Layer-2 PLE table (`ngram_vocab_size_base`, align) | `20,000,000` (`div 128`, `dim 2560`) | **`10,000,000` (`div 512`, `dim 2048`)** | **2.5x smaller NVMe SSD PLE footprint** (`38.15 GiB` exact `BF16`) |
| Native 1-Layer MTP & All-Hit GPU Continuous Decode | Disabled (`n_tokens = 1`, per-layer sync) | **100% GPU-resident `blk.40` (`Q4_0` + `Q8_0`, `481.2 MiB`) lossless Width-2 MTP + `W = 40` merged GPU graph** | **`63.86 tok/s` (`15.66 ms/tok`)** hot (`61.96 tok/s` 64-tok, `49.70 tok/s` 128-tok) |

### Precision & Cache Profiles (`tools/convert_qwen4.py` & `tools/build_qwen4_openai_server.py`)

* **Profile 0 (Numerical Reference)**: Unquantized `BF16` weights + `35` exact `I64` PLE hash constants (`convert-bf16`).
* **Profile A (`profile_a_q4_0` — Primary Production Target)**: `Q4_0` routed experts (`589,824 B`/role, `1,769,472 B` stride = `108 x 16 KiB`, `0` padding, 40 trunk bundle parts `"Q4EXQ401"`, `16.875 GiB`) + **100% GPU-resident `blk.40` 1-layer MTP (`256` `Q4_0` experts + `Q8_0` matrices, `481.2 MiB`)** + all-`Q8_0` resident GPU matrices (`2.35 GiB`) + unmodified `BF16` Layer-2 PLE & `token_embd` + quality-preserving `Top-8` routing (`3,463` trunk Direct-RAM slots + `256` `blk.40` MTP experts = **`3,719` total GPU-resident `Q4_0` experts**, `1.902 GiB`/bank).
* **Profile B (`profile_b_q2` — High-Residency Comparison Arm)**: `Gate/Up Q2_K` (`344,064 B`) + `Down Q2_0 MSE` (`294,912 B`) routed experts (`983,040 B` stride = `60 x 16 KiB`, `0` padding, 40 bundle parts `"Q4EXQ201"`, `9.375 GiB`) + all-`Q8_0` resident + unmodified `BF16` PLE & `token_embd` + unmodified `Top-8` routing (`6,144` Direct-RAM slots = `60.00%` via automatic `2 x 20`-layer multi-group partitioning).

### Quality-Preserving Speedup Architecture (Routes ①–③)

1. **Route ① — Native 1-Layer `blk.40` Lossless MTP Speculative Width-2 Decode**: Quantizes Qwen 4's built-in `blk.40.*` Multi-Token Prediction layer (`Q4_0` routed experts + `Q8_0` dense/shared matrices via pure-Python `pack-quantize-mtp`) and keeps all 256 `blk.40` experts permanently resident in `Vulkan0` Direct-RAM. Target verification runs Width-2 (`n_tokens = 2`) with `n_tokens <= 2` joined `shexp_gate_up` dispatches, AVX2 8-wide greedy argmax, single-command-buffer batched `vkCmdCopyBuffer` recurrent state checkpoint/rollback (`qwen_checkpoint_trial_select(2u)`), and zero-waste 2-token rejection recovery (`76.8%–100.0%` lossless greedy acceptance on PS5).
2. **Route ② — All-Hit Layer Continuous GPU Multi-Layer Execution (`W = 40`)**: Records strided `n_tokens <= 2` `topk_moe` expert IDs directly into host-cached UMA (`g_qwen_spec_sel_buf`), snapshots live-in and in-place GDN recurrent/conv spans into a `72 MiB` device buffer (`g_qwen_spec_ckpt_buf`) in `O(N)` graph linear time, and merges up to all 40 trunk layers into a single continuous `ggml_graph_view` submission (`840–1,301` CPU↔GPU layer barriers elided per request, `0` replays on all-hit windows).
3. **Route ③ — Direct-RAM `Q4_0` Residency Expansion (`3,719` GPU Experts), Adaptive SLRU Layer-Floor (`floor / 2`), & `Q4PXSSD1` MTP Persistence**: Expands total GPU-resident `Q4_0` experts from `3,456` to **`3,719`** (`3,463` unified 40-layer SLRU trunk slots at `1.902 GiB < 2.00 GiB`/bank + `256` permanently resident `blk.40` `Q4_0` MTP experts), halves per-layer SLRU minimum floor (`43` slots/layer with `16,384`-route decay horizon so high-entropy deep layers borrow ~`1,720` floating slots for `+87.3%` faster 128-token Thinking decode), persists `mtp_state` + `mtp_pending_h` inside `"Q4PXSSD1"` SSD prefix files for zero-fallback Width-2 MTP across warm reboots, and preserves all 4 `{152, 112, 92, 80} MiB` Direct-RAM `PrefixSlot`s (`436 MiB`) plus `1.13 GiB` free Direct-RAM headroom.

### Measured PlayStation 5 Hardware Performance (`PPSA99194`, `:8087`, `n_ctx = 4096`, `n_ubatch = 256`)

Full sanitized telemetry receipts: [`docs/qualification-profile-a-q4_0.json`](docs/qualification-profile-a-q4_0.json) and [`docs/qualification-profile-b-q2.json`](docs/qualification-profile-b-q2.json).

| Metric | Profile A (`Q4_0`, `3,719` GPU experts + MTP + `W=40` — Primary) | Profile A Baseline (`d4809fc`, `3,456` slots, `W=1`, No MTP) | Profile B (`Q2_K` + `Q2_0`, `6,144` slots — Comparison) |
| --- | --- | --- | --- |
| Startup to `:8087` ready (warm shader cache) | **`8.4 – 10.86 s`** (`backend 88.2 ms`, `load 5.36 s`, `ctx 1.49 s`) | `10.11 s` (`backend 84.6 ms`, `load 4.93 s`, `ctx 1.50 s`) | `10.33 s` (`backend 42.7 ms`, `load 4.93 s`, `ctx 1.50 s`) |
| Warm-reboot `Q4MOER01` 8-core `preadv` prewarm | `3,463` slots (`6.13 GB`) in **`1.84 s` (`3.33 GB/s`)** | `3,456` slots (`6.12 GB`) in `1.83 s` (`3.35 GB/s`) | `5,905` slots (`5.80 GB`) in `1.61 s` (`3.61 GB/s`) |
| Cold / Warm Pass 1 sustained decode (`temperature = 0`) | **`17.79 – 27.81 tok/s`** cold (`24.27 – 25.92 tok/s` warm, `0` MTP fallbacks) | `19.33 – 25.83 tok/s` cold (`23.18 tok/s` warm Pass 1) | `17.93 – 21.63 tok/s` cold |
| Hot Direct-RAM cache decode (`temperature = 0`) | **`63.86 tok/s` (`15.66 ms/tok`)** (`48`-tok; **`61.96 tok/s`** `64`-tok; **`49.70 tok/s`** `128`-tok) | `51.65 tok/s` (`19.36 ms/tok`) | — |
| Multi-turn Japanese Turn 2 TTFT (`PrefixSlot` hit) | **`1,264.1 – 1,389.2 ms`** (`204` tokens restored + persisted MTP state) | `1,399.1 ms` (`204` tokens restored in `16.4 ms`) | `5,797.0 ms` (`32` shared prefix tokens restored) |
| Lossless `blk.40` MTP acceptance & elided layer syncs | **`79.61%` cold / `82.75%` sustained / `96.8% – 100.0%` thinking** (`840 – 1,301` syncs elided/req) | N/A (`0` MTP, `0` elided layer syncs) | N/A |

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

* [`native/app/`](native/app/) & [`native/driver/`](native/driver/) — Headless OpenAI server (`:8087`), inference engine, 35 Wave64 SPIR-V shaders (`< 32 KiB` each), tiered `"Q4PXSSD1"` prefix & `"Q4MOER01"` MoE caches, 8-core zero-copy `O_DIRECT preadv` 40-part bundle DMA, PLE precast fusion, and static RADV platform bindings
* [`native/qwen4/`](native/qwen4/), [`native/qwen_flash_next/`](native/qwen_flash_next/) & [`patches/`](patches/) — `Qwen4-35B-A3B` dependency lock ([`dependencies.lock.json`](native/qwen4/dependencies.lock.json)), `"Q4EXQ401"`/`"Q4EXQ201"` bundle layout contract, and `llama.cpp` (`0006-qwen4-moe-vocab-and-hc-norm.patch`) / GGML Vulkan patches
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

* **2つの量子化・Direct-RAM常駐プロファイル（無変更 `Top-8` ルーティング維持）**：
  * **Profile A（`profile_a_q4_0` / 推奨本番ターゲット）**：Routed Experts `Q4_0`（1スロット `1,769,472 B` = `108 × 16 KiB`、パディング `0`、40パート `"Q4EXQ401"`、計 `16.875 GiB`）＋ **100% GPU常駐 `blk.40` 1層MTP（`256` `Q4_0` experts ＋ `Q8_0` 行列、`481.2 MiB`）** ＋ GPU常駐重み全 `Q8_0`（`2.35 GiB`）＋ Layer 2 PLE / `token_embd` 無変更 `BF16`。トランク **`3,463` スロット ＋ MTP常駐 `256` experts = 計 `3,719` GPU常駐 `Q4_0` experts（各バンク `1.902 GiB < 2.00 GiB`）**。
  * **Profile B（`profile_b_q2` / 高常駐比較アーム）**：Routed Experts `Gate/Up Q2_K + Down Q2_0 MSE`（1スロット `983,040 B` = `60 × 16 KiB`、パディング `0`、40パート `"Q4EXQ201"`、計 `9.375 GiB`）＋ GPU常駐重み全 `Q8_0` ＋ PLE / `token_embd` 無変更 `BF16`。`2 × 20` 層マルチグループ分割により **`6,144 / 10,240` スロット（常駐率 `60.00%`）**。
* **品質100%保持・3大アーキテクチャ高速化（①〜③）**：
  1. **① Qwen 4 ネイティブ 1層 MTP（`blk.40.*` ロスレス投機的 Width-2 デコード）**：`blk.40` 全256エキスパートをGPU Direct-RAMに完全常駐させ、Width-2（`n_tokens = 2`）厳密検証・単一コマンドバッファ一括 `vkCmdCopyBuffer` 再帰状態ロールバック（`qwen_checkpoint_trial_select(2u)`）・`n_tokens <= 2` 共有エキスパート `gate+up` 結合・2トークン同時棄却リカバリを実装（コールド5ケース採択率 **`79.61%`**、連続ベンチ累積 **`82.75%`**、Thinking推論時 **`96.8% 〜 100.0%`**）。
  2. **② All-Hitレイヤー GPU連続実行（`W = 40`）**：`topk_moe` のストライド `ids` をHostCached UMA（`g_qwen_spec_sel_buf`）へ直接記録し、`O(N)` グラフ走査＋`72 MiB` GPUチェックポイント（`g_qwen_spec_ckpt_buf`）により最大40層すべてを単一 `ggml_graph_view` として連続実行（1リクエストあたり **`840 〜 1,301` 回のCPU↔GPU層同期バリアを省略**）。
  3. **③ Direct-RAM `Q4_0` 常駐拡張（`3,719` GPU experts）＆適応型SLRU層フロア・`Q4PXSSD1` MTP永続化**：全40層統合SLRUプールにおいて各層最低保証フロアを半減（`43` スロット/層、`16,384` ルート減衰周期）して約 `1,720` の浮動スロットを深層高エントロピー層へ融通（128トークン長文Thinking速度 **`+87.3%` 向上**）し、さらに `"Q4PXSSD1"` SSD Prefixファイル末尾へ `mtp_state` / `mtp_pending_h` を後方互換永続化することでアプリ再起動直後の初回リクエストからフォールバック `0` で Width-2 MTP を即稼働。4つの `PrefixSlot`（`436 MiB`）と **`1.13 GiB` のDirect-RAM空き余裕**を維持。
* **35本の `gfx1013` Wave64 専用シェーダ（全バイナリ `< 32 KiB` RDNA 2 SQC I-cache収容）**＆**既存タイトル（`PPSA99191`）との完全分離**（専用Title `PPSA99194`・ポート `8087`・`/app0/qwen4-runtime`・`"Q4MOER01"` / `"Q4PXSSD1"` / `"Q4EXQ401"`）。

### PlayStation 5 実機ベンチマーク結果（Title `PPSA99194`, `:8087`, `n_ctx = 4096`, `n_ubatch = 256`）

実機検証テレメトリ詳細：[`docs/qualification-profile-a-q4_0.json`](docs/qualification-profile-a-q4_0.json)・[`docs/qualification-profile-b-q2.json`](docs/qualification-profile-b-q2.json)

| 計測項目 | Profile A（`Q4_0`, `3,719` GPU experts ＋ ①〜③適用 / 推奨本番） | Profile A 旧ベースライン（`d4809fc`, `3,456` スロット） | Profile B（`Q2_K` + `Q2_0`, `6,144` スロット / 比較アーム） |
| --- | --- | --- | --- |
| 実機パッケージ容量（21 GGUF + 40 バンドル） | `75.71 GiB`（`blk.40` `Q4_0`/`Q8_0` 量子化済） | `76.84 GiB`（常駐率 `33.75%`） | `61.84 GiB`（常駐率 `60.00%`） |
| `:8087` 起動完了時間（シェーダキャッシュ温時） | **`8.4 〜 10.86 秒`**（`load 5.36 s`, `ctx 1.49 s`） | `10.11 秒`（`load 4.93 s`, `ctx 1.50 s`） | `10.33 秒`（`load 4.93 s`, `ctx 1.50 s`） |
| 再起動時 `Q4MOER01` 8コア `preadv` 事前ウォーム | `3,463` スロット（`6.13 GB`）を **`1.84 秒`（`3.33 GB/s`）** で展開 | `3,456` スロット（`6.12 GB`）を `1.83 秒`（`3.35 GB/s`）で展開 | `5,905` スロット（`5.80 GB`）を `1.61 秒`（`3.61 GB/s`）で展開 |
| コールド／ウォーム初回デコード速度（`temperature = 0`） | コールド **`17.79 〜 27.81 tok/s`**／ウォーム初回 **`24.27 〜 25.92 tok/s`**（MTP fallback `0`） | コールド `19.33 〜 25.83 tok/s`／ウォーム初回 `23.18 tok/s` | コールド `17.93 〜 21.63 tok/s` |
| ホットキャッシュ時デコード最高速度（`temperature = 0`） | **`63.86 tok/s`（`15.66 ms/tok`）**（64tok時 **`61.96 tok/s`**、128tok時 **`49.70 tok/s`**） | `51.65 tok/s`（`19.36 ms/tok`） | — |
| 日本語マルチターン Turn 2 TTFT（Prefix再利用） | **`1,264.1 〜 1,389.2 ms`**（`204` トークン＋SSD永続化MTP状態を復元） | `1,399.1 ms`（`204` トークンを `16.4 ms` で復元） | `5,797.0 ms`（`32` 共通トークンを `14.5 ms` で復元） |
| ロスレス MTP 採択率 ／ GPU連続実行の層同期省略数 | **`79.61%`（連続 `82.75%`・Thinking `96.8% 〜 100.0%`）** ／ **`840 〜 1,301` 回/req 省略** | 非搭載（`0` 回） | 非搭載 |
| 日本語・推論品質特性 | **全ケースで `Q4_0` + `Top-8` と数学的厳密一致（ロスレスMTP検証）** | 自然な日本語・技術推論を維持 | 2-bit MoE 特有の簡体字混入が一部発生 |
