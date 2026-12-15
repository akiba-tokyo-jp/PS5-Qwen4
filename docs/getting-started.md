# Getting started

This repository is a research source release for `Qwen4-35B-A3B` on PS5. You
can run offline policy, geometry, and Phase 1 conversion/packing contract tests
on Windows with Python 3.11+ without contacting a PS5 or downloading full model
weights.

## 1. Run offline host checks

```powershell
python -B -m unittest discover -s tests -p test_development_policy.py -v
python -B -m unittest discover -s tests -p test_driver_inputs.py -v
python -B -m unittest discover -s tests -p test_openai_api_server.py -v
python -B -m unittest discover -s tests -p test_qwen4_contracts.py -v
python -B -m unittest discover -s tests -p test_qwen4_phase1.py -v
```

## 2. Phase 1: Metadata inspection, layout audit, and conversion profiles

Choose a spacious data directory outside Git (`$Qwen4Cache` below is a placeholder):

```powershell
$Qwen4Cache = "D:/PS5-AI/qwen4-35b-a3b"
$UpstreamLlama = "D:/PS5-AI/qwen-flash-next/upstream/llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569"

# 1. Inspect metadata, tokenizer-compat/, and all 33 safetensors shard headers (no full weight download)
python tools/qwen4.py prepare --cache $Qwen4Cache --jobs 4

# 2. Zero-RAM GGUF tensor layout audit and Profile 0 / A / B memory pricing (range-reads 280 B of I64 PLE constants)
python tools/convert_qwen4.py audit-plan --cache $Qwen4Cache --upstream $UpstreamLlama --fetch-i64-constants

# 3. Build and self-test native C quantizers (Q4_0, Q8_0, Q2_K, Q2_0)
python tools/convert_qwen4.py compile-encoders --out "$Qwen4Cache/host-encoders"
```

When you explicitly intend to download all 33 shards (`~113.65 GB`) and produce
Profile 0 (`BF16` reference) and Profile A (`Q4_0` routed experts + `Q8_0`
resident + `BF16` PLE/embeddings, unmodified `top-8`):

```powershell
python tools/qwen4.py download --cache $Qwen4Cache --jobs 4
python tools/convert_qwen4.py convert-bf16 --cache $Qwen4Cache --upstream $UpstreamLlama --out "$Qwen4Cache/converted-bf16"
python tools/convert_qwen4.py pack-profile `
  --original-bf16 "$Qwen4Cache/converted-bf16" `
  --upstream $UpstreamLlama `
  --encoders-receipt "$Qwen4Cache/host-encoders/encoders-receipt.json" `
  --profile q4_0_q8_resident `
  --out "$Qwen4Cache/profile-a-q4-q8"
```

## 3. Windows native cross-toolchain layout (shared with `PS5-Qwen-Flash-Next`)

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
