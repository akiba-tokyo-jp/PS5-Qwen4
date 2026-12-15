# Project status

Status date: **2026-12-15**. All four host implementation phases (**Phase 1–4**:
model acquisition & `Q4_0`/`Q2` 40-part bundle packer, 35 Wave64 `gfx1013`
compute shaders `< 32 KiB` & 40-layer `LLM_TYPE_35B_A3B` graph hooks, Direct-RAM
MoE cache & `-126 MiB` re-tiered `PrefixSlot`s, and standalone signed `PPSA99194`
`:8087` `eboot.bin` SELF builder + 673-table driver storage audit) are complete
and verified on the Windows host with **zero PS5 console operations**.

## Current configuration & completed host milestones

| Area | Status / Verified target |
| --- | --- |
| Target title / isolation | Dedicated PS5 Title `PPSA99194` (`PS5 Qwen 4`), port `8087`, runtime `/app0/qwen4-runtime`, isolated from `PPSA99191` (`:8086`) |
| Model pin | `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, `Qwen4MoeForConditionalGeneration` / `qwen4_moe`, Apache-2.0) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`, `qw1_qw3_ub256_wave64_gdn_conv_l2`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless driver tables verified) |
| Profile A (`profile_a_q4_0`) | Primary production SELF (`qwen4_q4_0_q8_top8_ub256_wave64`): `Q4_0` routed experts (`"Q4EXQ401"`, `1,769,472 B` stride), `Q8_0` resident, `BF16` PLE/embd, `3,456` active slots (`33.75%`), unmodified `Top-8` |
| Profile B (`profile_b_q2`) | High-residency comparison SELF (`qwen4_q2_q8_top8_ub256_wave64`): `Q2_K` Gate/Up + `Q2_0` Down (`"Q4EXQ201"`, `983,040 B` stride), `Q8_0` resident, `BF16` PLE/embd, `6,144` active slots (`60.00%`), unmodified `Top-8` |
| Cache namespaces | `"Q4MOER01"` (up to `10,240` SLRU entries), `"Q4PXSSD1"` (12-slot NVMe SSD prefix store), `{152, 112, 92, 80} MiB` Direct-RAM `PrefixSlot`s (`436 MiB` total) |
| Guarded policy | All console execution/deployment/validation flags in [`config/development.json`](../config/development.json) remain `false`; CI / GitHub Actions remain disabled |
