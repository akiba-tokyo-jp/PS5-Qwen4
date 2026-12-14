# PS5 Qwen 4

**[English](#english) | [日本語](#日本語)**

---

## English

Experimental **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B` `@ c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0) native inference runtime and standalone headless **OpenAI-compatible HTTP/SSE server** targeting a dedicated **PlayStation 5** title (`PPSA99194`, default port `8087`).

Built directly on the qualified PS5 runtime and static Vulkan/RADV driver assets developed in:

* **[`akiba-tokyo-jp/PS5-Vulkan-Inference`](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference)** (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, profile `cumulative-compute-gl2-cache-fastwait`, Mesa 26.2.0 `1ba9874f478657ccf6da72ce55f0260164cc0bd0`, Blake3-isolated `RADV_PS5_PROFILE_CACHE_ID`)
* **[`akiba-tokyo-jp/PS5-Qwen-Flash-Next`](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next)** (`33121b844490304ec308f8e9d62b0cdb009335ec`, selected runtime arm `qw1_qw3_ub256_wave64_gdn_conv_l2` for `llama.cpp` `qwen4exp`)

Model weights, native binaries, SDKs, and private provenance inputs are supplied separately. Committed console execution and deployment flags in [`config/development.json`](config/development.json) remain disabled (`false`), and automated CI / GitHub Actions remain disabled. Start with the [documentation index](docs/README.md) and [migration plan](docs/migration-plan.md).

### Why `Qwen4-35B-A3B` Maps Directly onto `PS5-Qwen-Flash-Next`

Both `Qwen3.8-Flash-Next` (`Qwen4ExpForConditionalGeneration`) and `Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`) share the **exact same `llama.cpp` `qwen4exp` operator graph** (3:1 Gated DeltaNet + Qwen Sparse Attention macro-blocks, 4-stream Hyper-Connections, Layer-2 N-gram PLE lookup + dilated depthwise `conv1d`, and optional 1-layer MTP), while `Qwen4-35B-A3B` compresses total model footprint by **>3x**:

| Architectural dimension | `PS5-Qwen-Flash-Next` (`Qwen3.8-Flash-Next`) | `PS5-Qwen4` (`Qwen4-35B-A3B`) | Impact on PS5 hardware budget |
| --- | --- | --- | --- |
| Layers (`GDN` + `QSA`) | `48` (`36` GDN + `12` QSA) | **`40` (`30` GDN + `10` QSA)** | `-16.7%` layer barriers & QSA KV footprint |
| Hidden size (`n_embd`) & HC (`hc_count x lowrank`) | `2560` (`4 x 320`, `hc_dim = 10240`) | **`2048` (`4 x 256`, `hc_dim = 8192`)** | Specialized `ncols == 2048` Wave64 `rms_norm` |
| Routed experts (`layers x experts`, `interm`) | `48 x 512 = 24,576` (`640`), top-`10` | **`40 x 256 = 10,240` (`512`), top-`8`** | `3.15M` vs `4.92M` params/expert (`960 KiB` slot in `Q2_K`/`Q2_0`) |
| 3-bank Direct-RAM MoE residency (`<= 1.987 GiB`/bank) | `3,968 / 24,576` slots (**`16.1%`**) | **`6,144 / 10,240` slots (`60.0%`+)** | **3.7x higher GDDR6 expert residency**, drastic SSD miss reduction |
| GDN value heads (`d_inner`) & F32 recurrent state | `48` (`6144`), `108.0 MiB`/slot | **`32` (`4096`), `60.0 MiB`/slot** | **`-44.4%` Direct-RAM `PrefixSlot` state**, unlocking more slots or larger `n_ctx` |
| Layer-2 PLE table (`ngram_vocab_size_base`, align) | `20,000,000` (`div 128`, `dim 2560`) | **`10,000,000` (`div 512`, `dim 2048`)** | **2.5x smaller NVMe SSD PLE footprint** (`~20.5B` vs `~51.2B` params) |

### Offline Host Verification

Run host policy, driver-input, OpenAI server builder (including C++20 contract probes when `clang++` is available), and `Qwen4-35B-A3B` geometry checks with Python 3.11+ (zero PS5 traffic):

```powershell
python -B -m unittest discover -s tests -p test_development_policy.py -v
python -B -m unittest discover -s tests -p test_driver_inputs.py -v
python -B -m unittest discover -s tests -p test_openai_api_server.py -v
python -B -m unittest discover -s tests -p test_qwen4_contracts.py -v
```

### Repository Map & License

* [`native/app/`](native/app/) & [`native/driver/`](native/driver/) — Headless OpenAI server, inference engine, 30 Wave64 compute shaders (`ps5_*.comp`), tiered prefix/expert caches, zero-copy `O_DIRECT preadv` bundle I/O, PLE fusion, and static RADV platform bindings imported from `PS5-Qwen-Flash-Next`
* [`native/qwen4/`](native/qwen4/), [`native/qwen_flash_next/`](native/qwen_flash_next/) & [`patches/`](patches/) — `Qwen4-35B-A3B` dependency pins ([`dependencies.lock.json`](native/qwen4/dependencies.lock.json)), baseline lock metadata, and `llama.cpp` / GGML Vulkan patches
* [`cmake/`](cmake/), [`tools/`](tools/) & [`tests/`](tests/) — PS5 cross-toolchain CMake definitions, `build.py` / `build_openai_api_server.py` builders, guarded console tools, and Python + C++20 host unit tests
* [`config/`](config/), [`web/`](web/) & [`docs/`](docs/README.md) — Guarded policy (`development.json`), title configuration (`PPSA99194`, port `8087`), `Qwen4-35B-A3B` geometry manifest, browser monitor, and technical documentation

Project-authored code is [MIT licensed](LICENSE); `Qwen/Qwen4-35B-A3B` model weights are released by Qwen under Apache-2.0, and `PS5-Vulkan-Inference` retains its upstream GPL-3.0-or-later / Mesa MIT / LGPL-2.1-or-later terms. Unofficial community research project, unaffiliated with Sony or Alibaba/Qwen.

---

## 日本語

1台の **PlayStation 5** 上で **Qwen4-35B-A3B**（`Qwen/Qwen4-35B-A3B` `@ c93e56b88723044caa5fb44d752795e41f7a0cc8`、Apache-2.0）をネイティブ実行するための実験的推論ランタイムおよびヘッドレス **OpenAI互換 HTTP/SSE APIサーバー**（専用Title `PPSA99194`、デフォルトポート `8087`）です。

既存のPS5実機検証済み資産である以下2プロジェクトを直接継承して構築します：

* **[`akiba-tokyo-jp/PS5-Vulkan-Inference`](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference)**（`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`、プロファイル `cumulative-compute-gl2-cache-fastwait`、Blake3 `RADV_PS5_PROFILE_CACHE_ID` 分離シェーダキャッシュ）
* **[`akiba-tokyo-jp/PS5-Qwen-Flash-Next`](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next)**（`33121b844490304ec308f8e9d62b0cdb009335ec`、現行ランタイム構成 `qw1_qw3_ub256_wave64_gdn_conv_l2`）

モデル重み・ネイティブバイナリ・SDK・非公開provenance入力はリポジトリに含まれず、[`config/development.json`](config/development.json) の実機通信・デプロイフラグおよびCIはすべて無効（`false`）に固定されています。詳細は [ドキュメント案内](docs/README.md) と [移行・構築計画](docs/migration-plan.md) を参照してください。

### `PS5-Qwen-Flash-Next` から `Qwen4-35B-A3B` への継承優位性

`Qwen3.8-Flash-Next` と `Qwen4-35B-A3B` はどちらも `llama.cpp` 上で同一の **`qwen4exp` グラフ構造**（3:1 Gated DeltaNet ＋ QSAスパースアテンション、4ストリーム Hyper-Connections、Layer 2 PLE n-gram辞書＋膨張Depthwise畳み込み）を共有しつつ、モデル規模がPS5の16 GB GDDR6統合メモリに劇的にフィットします：

* **GDDR6 MoE常駐率 16.1% -> 60.0%超へ向上**：総Routed Expert数が `24,576` 個（48層×512）から **`10,240` 個（40層×256）** に半減し、1 Expertあたりのサイズも `960 KiB`（Gate/Up `Q2_K` + Down `Q2_0`）へ縮小するため、同じ3バンクDirect-RAM枠（各 `<= 1.987 GiB`）に **6,144スロット以上（全Expertの60%以上）** を常駐可能。ゼロコピー `O_DIRECT preadv` ストリーミングのSSDミス頻度が激減します。
* **GDN再帰状態 `-44.4%` 縮小**：GDN層が `36 -> 30` 層、Value Headが `48 -> 32` に縮小することで、F32再帰状態が `108 MiB -> 60 MiB`/スロットへ軽量化し、Direct-RAM Prefixキャッシュの多スロット化または `n_ctx` 拡張（`2048 -> 4096+`）の余地が生まれます。
* **Wave64専用シェーダ資産の直結**：30本のSPIR-V検証済みWave64パイプライン（5種融合GDNシェーダ、256-expert 4要素/レーン化 `ps5_topk_moe_exact.comp`、`ncols == 2048` 特化 `ps5_rms_norm.comp` 等）を寸法適応のみで再利用できます。
* **既存環境との完全分離**：専用Title `PPSA99194`・ポート `8087`・専用キャッシュ識別子（`Q4MOER01` / `Q4PXSSD1`）により、稼働中の `PPSA99191`（`PS5-Qwen-Flash-Next`）の資産やキャッシュを一切汚染しません。
