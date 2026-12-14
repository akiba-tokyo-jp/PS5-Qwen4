# Project instructions

Write documentation, diagrams, comments, program messages and new commit/PR
descriptions in English. Keep conversation in the owner's language. Preserve
technical identifiers and third-party legal notices.

## Current baseline and lineage

Read [current status](docs/project-status.md), [architecture](docs/architecture.md),
and [migration plan](docs/migration-plan.md) before modifying runtime or build files.

`main` targets dedicated PS5 Title `PPSA99194` (`PS5 Qwen 4`, default port `8087`,
model `qwen4-35b-a3b` from `Qwen/Qwen4-35B-A3B` `@ c93e56b88723044caa5fb44d752795e41f7a0cc8`),
inheriting the qualified runtime architecture of
[`akiba-tokyo-jp/PS5-Qwen-Flash-Next`](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next)
(`33121b844490304ec308f8e9d62b0cdb009335ec`, `qw1_qw3_ub256_wave64_gdn_conv_l2`)
and the static RADV Vulkan driver profile of
[`akiba-tokyo-jp/PS5-Vulkan-Inference`](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference)
(`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`).

Dedicated Title `PPSA99194`, port `8087`, magic headers (`"Q4MOER01"`, `"Q4PXSSD1"`),
and profile cache namespace keep `PS5-Qwen4` completely isolated from
`PS5-Qwen-Flash-Next` (`PPSA99191`, port `8086`).

AMPR/APR/PFS, Kraken, and unbounded file-`mmap` designs remain closed as failed
historical paths inherited from `PS5-Qwen-Flash-Next`. Do not reopen them.

## Native integration invariants

* No reboot/recovery. Use one console IO owner and fresh observations for each
  changed scope.
* Preserve source-worker, lease, FD and GPU completion; ordinary close; original
  identity/deadline/canary checks and reserves (`>= 1,024 MiB` Direct / `>= 264 MiB`
  Flexible OS floors; page floors `1154/7374`). Never force uncertain release.
* Preserve completed-model cohorts and consumed-window cursors. Low free pages
  or a refused launch cannot create a new actual read owner.
* Use `PS5-Vulkan-Inference`. Read its instructions and driver integration
  contract before any driver build or relink. Record source/profile/relink
  provenance in [`dependencies.lock.json`](native/qwen4/dependencies.lock.json).
  Persistent shader/pipeline caches stay off by default and are permitted only
  when isolated under a dedicated Blake3 `RADV_PS5_PROFILE_CACHE_ID`
  (`MESA_DISK_CACHE_DATABASE_EXCLUSIVE=1`).
* Separate hardware constraints from application policies. Price changed
  application resources; never call a policy bound a hardware impossibility.
* Keep committed execution/deployment/validation flags in
  [`config/development.json`](config/development.json) disabled (`false`), and
  keep GitHub Actions / CI disabled (`make ci` and `.github/workflows` are
  prohibited).

## Measurement and continuation

Use `(generated_tokens - 1) * 1000 / decode_ms`, separately for cold, retained,
and exact-prefix regimes. Keep TTFT, prefill, and whole-request latency separate.
Never combine unmatched percentages, relabel host checks as native results, or
infer broad quality from short tasks. Disclose precision, routing,
output-selection changes, and full F32/BF16 differences.

Assess at least two meaningful refinement scopes per optimization family before
closing improvement work. Reuse completed checks/cases; do not rerun unchanged
negatives as checks. Preserve old receipts rather than overwrite them. Tests
must verify a material changed contract.
