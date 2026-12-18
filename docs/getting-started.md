# Getting started

This repository is a research source release for `Qwen4-35B-A3B` (`PPSA99194`,
port `8087`) on PlayStation 5. You can run all 8 offline policy, geometry,
Wave64 shader, Direct-RAM cache, OpenAI HTTP/SSE server, and SELF builder test
suites on Windows with Python 3.11+ without contacting a PS5 console.

## 1. Run all 8 offline host test suites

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

## 2. Model inspection, conversion, and 40-part expert bundle packing

Choose an external data directory outside Git (`$Qwen4Cache`, `$UpstreamLlama`,
and `$Ps5Workspace` below are user-supplied paths outside the repository):

```powershell
$Qwen4Cache = "<path-to-qwen4-cache>"
$UpstreamLlama = "<path-to-pinned-llama.cpp>"

# 1. Inspect metadata, tokenizer-compat/, and all 33 safetensors shard headers
python tools/qwen4.py prepare --cache $Qwen4Cache --jobs 4

# 2. Zero-RAM GGUF tensor layout audit and Profile 0 / A memory pricing
python tools/convert_qwen4.py audit-plan --cache $Qwen4Cache --upstream $UpstreamLlama --fetch-i64-constants

# 3. Compile and self-test native C quantizers (Q4_0, Q8_0)
python tools/convert_qwen4.py compile-encoders --out "$Qwen4Cache/host-encoders"

# 4. Download all 33 shards (~113.65 GB; set HF_TOKEN for authenticated throughput)
python tools/qwen4.py download --cache $Qwen4Cache --jobs 8

# 5. Convert Profile 0 (unquantized BF16 reference) and pack Profile A (Q4_0 + Q8_0 + 1-layer blk.40 MTP)
python tools/convert_qwen4.py convert-bf16 --cache $Qwen4Cache --upstream $UpstreamLlama --out "$Qwen4Cache/converted-bf16"

python tools/convert_qwen4.py pack-profile `
  --original-bf16 "$Qwen4Cache/converted-bf16" `
  --upstream $UpstreamLlama `
  --encoders-receipt "$Qwen4Cache/host-encoders/encoders-receipt.json" `
  --profile q4_0_q8_resident `
  --out "$Qwen4Cache/profile-a-q4-q8"
```

## 3. Build standalone signed PS5 `eboot.bin` SELF (`PPSA99194`, `:8087`)

```powershell
$Ps5Workspace = "<path-to-ps5-toolchain-workspace>"
$ProvenanceDir = "<path-to-retained-provenance>"
$DriverRoot = "<path-to-PS5-Vulkan-Inference>"
$DriverManifest = "<path-to-selected-driver-manifest.private.json>"

python tools/build_qwen4_openai_server.py `
  --provenance $ProvenanceDir `
  --workspace $Ps5Workspace `
  --llama-src $UpstreamLlama `
  --driver-root $DriverRoot `
  --driver-manifest $DriverManifest `
  --profile profile_a_q4_0 `
  --out "$Qwen4Cache/build-selfs"
```

This produces the signed `eboot.bin` SELF and build receipt (`PS5_operations: 0`,
673 lossless driver tables verified) for Profile A (`3,535` trunk slots + `256`
`blk.40` MTP experts at `n_ctx = 4096`; `2,391` trunk slots + `256` `blk.40` MTP
experts at `n_ctx = 32768`, `qwen4_q4_0_q8_top8_ub256_wave64`).

To stage a runtime tree outside the repository (configured for either standard
`4096` or autonomous-agent `32768` context tokens in `qwen4-runtime/app.json`):

```powershell
python tools/stage_qwen4_runtime.py `
  --eboot "$Qwen4Cache/build-selfs/eboot-qwen4_q4_0_q8_top8_ub256_wave64.bin" `
  --packed-profile "$Qwen4Cache/profile-a-q4-q8" `
  --profile profile_a_q4_0 `
  --context-tokens 32768 `
  --stage-dir "$Qwen4Cache/staged-ppsa99194-profile-a"
```

## 4. Windows native cross-toolchain layout

| Input | Expected location under `$Ps5Workspace` |
| --- | --- |
| Cross compiler | `toolchain/llvm-mingw-20261006-ucrt-x86_64/bin` |
| Host compiler/runtime | `toolchain/msys-clang64/clang64/bin` |
| PS5 payload SDK | `toolchain/ps5-sdk-radv/ps5-payload-sdk` |
| CMake / Ninja | `toolchain/pydeps/cmake/data/bin` / `toolchain/pydeps/bin` |
| Shader compiler | `toolchain/shaderc-clang64/clang64/bin` |
| Vulkan headers | `toolchain/Vulkan-Headers/include` |
| Selected driver source | Local `PS5-Vulkan-Inference` checkout (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`) |
| Driver archive/manifest | `cumulative-compute-gl2-cache-fastwait` private build manifest |

All committed console execution/deployment flags in [`config/development.json`](../config/development.json) remain `false`.
