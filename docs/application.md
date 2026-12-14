# Application and monitor

The source contains a standalone headless OpenAI-compatible HTTP/SSE server, a
native session frontend, a single-owner llama.cpp adapter and read-only
browser/TV monitors. [Current status](project-status.md) describes the selected
configuration and completed validation scope. This page is an
interface/ownership guide, not a claim that a service is currently running.

## Request ownership

`native/app/session.h` gives one owner thread the engine. The frontend serializes
`begin`, `advance` and cancellation; other threads queue requests. Concurrent
generation is rejected. Input validation and context/output bounds are checked
before model processing. The real frontend renders the pinned chat template;
model token bytes must survive incomplete UTF-8 boundaries.

Request resets and exact-prefix reuse are explicit. Retained expert weights do
not imply retained KV/recurrent request state. Disconnect cancellation occurs
at a synchronous boundary, not by releasing uncertain in-flight GPU resources.

## HTTP interface

| Route | Purpose |
| --- | --- |
| `GET /api/status` | Read-only session/monitor and prefix-cache snapshot |
| `POST /api/generate` | Legacy external client generation request |
| `POST /api/cancel` | External client cancellation request |
| `GET /health` | OpenAI server liveness, model ID, `n_ctx` and queue state |
| `GET /v1/models` | OpenAI model-list endpoint (`qwen3.8-flash-next`) |
| `POST /v1/chat/completions` | OpenAI chat completions (JSON and `stream: true` SSE) |
| `POST /v1/completions` | OpenAI text completions (JSON and `stream: true` SSE) |

`native/app/openai_server.h`, `native/app/qwen_api_optim.h` and
`native/app/qwen_api_tail.inc` provide the standalone headless OpenAI-compatible
server built by `tools/build_openai_api_server.py` (no controller or chat UI
required). All inference executes on one dedicated worker thread so
thread-affine resident expert caching stays valid across turns, while a 4-tier
(`{166, 140, 132, 124} MiB = 562.0 MiB`) `ModelCheckpoint` cache in PS5 Direct
memory (1 GiB reserve floor, inline `state_buf` logits, canonical-preserving
donor relocation, canonical 32-token boundary and `kpool`-aligned
turn-end capture) backed by a 12-slot FNV-1a-verified `"QWPXSSD1"` NVMe SSD
persistent/tiered prefix store (`canon_chunk = 256`, `100 ms` `on_server_idle`
background persistence)
reuses exact, shared-prefix and multi-turn sequence state even across process
restarts. At startup (when `moe-residency.bin` `"QWMOER01"` exists and
`expert_cache_prewarm_enabled` is active), the server pre-warms hot SLRU MoE
experts across both `part-000..065` and the 3 primary `Q2` hot-expert probe
files (69 captured descriptors total, `fallback_bundles = 0`) via LBA-sorted
parallel zero-copy `preadv` and primes all 48 trunk `slot_map`s in one transfer via
`SchedulerSlotMaps::prime_from_sources()`.
Steady-state token generation omits the validation-only per-token stage observer
(journal `write`/`fsync` and boundary-memory probes), coalesces `DriverLifecycle`
idle/epoch-retirement/journal-`fsync` boundaries to one RAII
`RequestGpuBoundary` per HTTP request (preserving immediate
`qwen_native_driver_retain` fault protection), pipelines Vulkan submissions
during multi-token (`>= 4`) prefill batches while keeping 1-token decode
serialized (`native/app/vk_prefill_pipeline.h`), dispatches layer-wide QD=8
zero-copy `O_DIRECT` `preadv` scatter DMA directly from the admitted bundle
descriptors into two-canary-verified `HostVisible | HostCoherent | DeviceLocal`
Vulkan expert-cache banks (`native/app/direct_gpu_bundle_io.h`,
`native/app/direct_gpu_bundle_io.inc`), elides unused speculative recurrent
rollback slots (`ctx_params.n_rs_seq = 0`, freeing +112 MiB Direct VRAM) while
pre-casting immutable PLE conv1d tap weights to F32 and fusing 1-token adjacent
`ple_key + ple_value` Q8_0 matvecs (`native/app/ple_precast_fusion.h`,
`native/app/ple_precast_fusion.inc`), aliases self-targeted `build_rs` recurrent
and conv state rows in-place via `ggml_view_2d` while eliding 444 redundant
`GGML_OP_CONT` copies per decode token across `build_hc_mix`, `build_ple` and
`build_qsa_sel`, bypasses inactive route-capture
mutex locks in `completed_expert_routes.cpp`, and skips MoE miss-delivery
scaffolding and 512-entry slot-map rescans on all-cache-hit layers while
retaining startup and HTTP lifecycle stage reporting. Startup guards
`argv[1]` against `SceLncUtil` Title-ID strings (falling back to
`/app0/qwen-runtime/app.json`) and unlinks stale `O_EXCL` report/driver journals
before initialization so in-place process restarts succeed cleanly.

Generation supports both non-streaming JSON responses (including OpenAI `usage`
and per-request `timings`) and `stream: true` server-sent events. In the
headless OpenAI server (`native/app/openai_server.h`), concurrent HTTP requests
are serialized through an internal FIFO job queue onto the single inference
worker thread, and streamed deltas are flushed strictly on valid UTF-8
codepoint boundaries (`stream_options.include_usage` is also supported). In the
legacy monitor adapter (`native/app/http_app.cpp`), token payloads are
base64-encoded, concurrent generation receives HTTP 409, and media/tool inputs
are rejected without quarantining a healthy model.

The browser monitor has no chat input or operation controls. It polls only
status and renders text through `textContent`; external clients use the POST
routes. This development transport is not a public hosted API or an authenticated
internet deployment. Host demos bind loopback; remote exposure is not part of
the documented quick start.

## Observability

The status snapshot can report identity, UTC source, request state, generated
tokens, TTFT, decode rate and completed expert-cache counters, while the OpenAI
server's `/api/status` additionally exposes `runtime.arm`, self-sizing Direct +
12-slot NVMe SSD `prefix_cache` hit/capture/Direct-memory/SSD metrics, 3,968-slot
startup `moe_prewarm` telemetry, `vk_desc_cache` persistent descriptor-set
counters, and cumulative `expert_cache` hits/misses/bytes.
Unknown hardware values remain unavailable. Native CPU-use clock units and GPU
utilization are not qualified counters; the interface must not invent them.

During a request, the monitor uses a rolling rate; after completion it reports
the session decode average. Benchmark reports use
`(generated_tokens - 1) * 1000 / decode_ms`. TTFT/prefill are separate. Page advice
is not measured SSD traffic, and cumulative cache counters are not device utilization.

The clock identifies its source and calibration uncertainty. Application-local
UTC anchoring does not write the console system clock. Browser-local timezone
rendering is separate from the monotonic timing used for metrics.

The native TV renderer uses fixed VideoOut buffers and checks flip completion
before reuse. Display-only validation does not initialize a model/Vulkan backend.
A successful first-frame/API-stub test is not a fresh physical TV observation.
The headless OpenAI server and selected-profile timing cases do not requalify TV
behavior simply by completing inference.

## Host preview and native builds

`tools/build_preview.py` builds the explicit synthetic demo and cross-compiles
application objects. Its demo banner distinguishes synthetic output from Qwen
inference. It supplies no measured PS5 hardware utilization.

`tools/build_openai_api_server.py` builds and signs the standalone headless
OpenAI-compatible PS5 SELF (`eboot.bin`, default arm
`qw1_qw3_ub256_wave64_gdn_conv_l2`) from retained native provenance receipts
without contacting a console (`PS5_operations: 0`). It compiles the server entry
(`n_batch = 256, n_ubatch = 256`, `n_rs_seq = 0`, 4-tier `562 MiB` Direct-RAM +
12-slot `"QWPXSSD1"` NVMe SSD prefix store with `100 ms` idle persistence,
`"QWMOER01"` hot-expert startup pre-warm, 30-pipeline PS5 Wave64 compute/GDN
fusion telemetry), recompiles
`native/app/completed_expert_routes.cpp` (lock-free inactive bypass), the MoE
cache fast-path (`SchedulerSlotMaps::try_skip_unchanged` +
`prime_from_sources()`, 69-FD zero-copy `preadv` GPU Direct bank scatter DMA with
selective `<= 8`-lane wakeup & contiguous-LBA striping, and
idle-GPU `VMOVNTDQA` UMA sync), 18 SPIR-V-validated PS5 `gfx1013` Wave64 compute
shaders (`mul_mm` active-column cull, `ps5_q8_0_vec.comp`,
`ps5_topk_moe_exact.comp`, `ps5_rms_norm.comp`, `ps5_l2_norm.comp`,
`ps5_sum_rows.comp`), and the P1 model/llama graphs (persistent F32 PLE
conv1d tap cache, 6-node `(n_kv + 1)` single-sentinel QSA mask, 156-per-token
adjacent resident `Q8_0`/`Q4_0` decode projection joins, and 0-ULP `FLT_MAX`-tagged
fused `topk_moe_f32` decode router), verifies defined external symbol
parity and 673 lossless driver tables,
and emits a build receipt outside the repository. Both builders require the
selected Windows toolchain, SDK and pinned upstream source; see
[getting started](getting-started.md) for parameterized commands.

Native linking connects the actual allocator/lifecycle/static-dispatch provider.
Compilation, packaging, model admission, numerical checks and ordinary resource
retirement are separate milestones. [Native validation](native-validation.md)
preserves those gates. [Performance](performance.md) describes the completed
short-task evidence and its quality limits.

The previous development narrative is preserved in
[the pre-cleanup revision](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next/blob/ba28680ddd86f2bb3d892755a5981fe30593b96b/docs/application.md).
Its acquisition/inference-pending statements are historical, not current status.
