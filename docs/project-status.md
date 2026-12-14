# Project status

Status date: **2026-12-15**. Host scaffold and geometry contract baseline only;
zero PS5 console operations have executed from this repository.

## Baseline configuration

| Area | Selected baseline target |
| --- | --- |
| Target title / isolation | Dedicated PS5 Title `PPSA99194` (`PS5 Qwen 4`), port `8087`, isolated from `PPSA99191` (`PS5 Qwen Flash Next`, port `8086`) |
| Model pin | `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, `Qwen4MoeForConditionalGeneration` / `qwen4_moe`, Apache-2.0) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`, `qw1_qw3_ub256_wave64_gdn_conv_l2`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`) |
| Guarded policy | All console execution/deployment/validation flags in [`config/development.json`](../config/development.json) are `false`; CI is disabled |
