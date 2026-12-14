# Getting started

This repository is a research source scaffold for `Qwen4-35B-A3B` on PS5. You
can run offline policy and geometry contract tests on Windows with Python 3.11+
without a PS5, model weights, or an SDK.

## 1. Run offline host checks

```powershell
python -B -m unittest discover -s tests -p "test_*.py" -v
```

These checks verify guarded console defaults (`config/development.json`),
console-operation blocking before network/build/filesystem side effects,
dependency lockfile integrity against `PS5-Vulkan-Inference` and
`PS5-Qwen-Flash-Next`, and exact `Qwen4-35B-A3B` MoE/GDN/QSA/PLE memory pricing.

## 2. Windows native cross-toolchain layout (shared with `PS5-Qwen-Flash-Next`)

Native builders reuse the exact Windows workspace layout established by
`PS5-Qwen-Flash-Next` and `PS5-Vulkan-Inference` (no Docker required):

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

All committed console execution/deployment flags remain `false`.
