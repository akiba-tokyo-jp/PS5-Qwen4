# Contributing

Start with [AGENTS.md](AGENTS.md), [documentation](docs/README.md),
[current status](docs/project-status.md), and [architecture](docs/architecture.md).

## Scope and repository hygiene

Write documentation, comments, program messages, and commit/PR descriptions in
English. Preserve technical identifiers and third-party legal notices.

Do not include model weights, SDKs, native binaries, credentials, private
captures, or machine-specific manifests in Git. GitHub Actions and automated CI
workflows are strictly disabled.

## Host checks

Run offline host checks with Python 3.11+ (zero console traffic):

```powershell
python -B -m unittest discover -s tests -p "test_*.py" -v
```

Host compilation, geometry audits, and stub checks do not constitute PS5
inference or performance evidence.

## Native work and measurement

A source commit does not authorize console deployment. Keep all committed flags
in [`config/development.json`](config/development.json) set to `false`. Preserve
one IO owner, ordinary close, OS memory reserve floors, and exact provenance
against `PS5-Vulkan-Inference` and `PS5-Qwen-Flash-Next`.

Report cold, retained, and exact-prefix decode rates separately via
`(generated_tokens - 1) * 1000 / decode_ms`, separated from TTFT, prefill, and
end-to-end request latency.
