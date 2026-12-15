#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stage the isolated PS5-Qwen4 (Title PPSA99194, :8087) runtime payload layout on the host.

Assembles an external staging directory matching `/app0/` for Title `PPSA99194`:
  <stage-dir>/eboot.bin
  <stage-dir>/qwen4-runtime/app.json
  <stage-dir>/qwen4-runtime/development.json
  <stage-dir>/qwen4-runtime/web/{index.html,app.js,style.css}
  <stage-dir>/qwen4-runtime/stage-receipt.json
and optionally links/copies packed GGUF splits + 40-part expert bundles when `--packed-profile` is supplied.

Zero PS5 console network connections or deployments occur in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import build_openai_api_server as base
import build_qwen4_openai_server as q4_builder

PS5_PROSPERO_SELF_MAGIC = bytes.fromhex("5414f5ee")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def stage_qwen4_runtime_tree(
    *,
    eboot_path: Path,
    stage_dir: Path,
    profile_name: str = "profile_a_q4_0",
    context_tokens: int = 4096,
    prefill_tokens: int = 256,
    packed_profile_dir: Path | None = None,
) -> dict:
    """Assemble a verified host staging directory for PS5 Title PPSA99194 (/app0/qwen4-runtime)."""
    if profile_name not in base.QWEN4_PROFILES:
        raise ValueError(f"Unknown Qwen4 profile: {profile_name}")
    if context_tokens < 256 or context_tokens > 4096:
        raise ValueError(f"context_tokens must be in [256, 4096], got {context_tokens}")
    if prefill_tokens < 1 or prefill_tokens > 256:
        raise ValueError(f"prefill_tokens must be in [1, 256], got {prefill_tokens}")

    app_cfg, _, lock_cfg = q4_builder.validate_qwen4_repo_isolation_contracts()
    eboot = eboot_path.resolve()
    if not eboot.is_file():
        raise FileNotFoundError(f"Signed eboot.bin not found: {eboot}")
    magic = eboot.read_bytes()[:4]
    if magic != PS5_PROSPERO_SELF_MAGIC:
        raise ValueError(f"File is not a signed PS5 Prospero SELF (expected 5414f5ee, got {magic.hex()})")

    stage = stage_dir.resolve()
    if ROOT in stage.parents or stage == ROOT:
        raise ValueError("Staging directory must reside outside the Git repository")

    prof = base.QWEN4_PROFILES[profile_name]
    rt_dir = stage / "qwen4-runtime"
    web_dir = rt_dir / "web"
    model_dir = rt_dir / "model"
    bundles_dir = model_dir / "expert-bundles"
    for d in (stage, rt_dir, web_dir, model_dir, bundles_dir):
        d.mkdir(parents=True, exist_ok=True)

    staged_eboot = stage / "eboot.bin"
    shutil.copy2(eboot, staged_eboot)
    eboot_sha = _sha256_file(staged_eboot)

    profile_cache_id = (
        lock_cfg.get("ps5_vulkan_inference", {}).get("profile_cache_id") or base.QWEN4_DEFAULT_PROFILE_CACHE_ID
    )
    staged_app = dict(app_cfg)
    staged_app.update({
        "profile": profile_name,
        "arm": prof["arm"],
        "context_tokens": context_tokens,
        "prefill_tokens": prefill_tokens,
        "expert_cache_slots": int(prof["max_active_slots"]),
        "expert_bundles_dir": "/app0/qwen4-runtime/model/expert-bundles",
        "prefix_cache_ssd_enabled": True,
        "expert_cache_prewarm_enabled": True,
        "shader_cache_enabled": True,
        "shader_cache_profile_id": profile_cache_id,
    })
    (rt_dir / "app.json").write_text(json.dumps(staged_app, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "config/development.json", rt_dir / "development.json")

    web_files: list[str] = []
    for asset in ("index.html", "app.js", "style.css"):
        src = ROOT / "web" / asset
        dst = web_dir / asset
        shutil.copy2(src, dst)
        web_files.append(asset)

    packed_bundle_parts = 0
    model_receipt_present = False
    if packed_profile_dir is not None:
        pdir = packed_profile_dir.resolve()
        rec_cand = pdir / "model-receipt.json"
        if rec_cand.is_file():
            shutil.copy2(rec_cand, model_dir / "model-receipt.json")
            model_receipt_present = True
        src_bdir = pdir / "expert-bundles"
        if src_bdir.is_dir():
            for il in range(40):
                part = src_bdir / f"part-{il:03d}.bin"
                if part.is_file():
                    shutil.copy2(part, bundles_dir / part.name)
                    packed_bundle_parts += 1

    receipt = {
        "schema": "ps5-qwen4-staged-runtime-v1",
        "title_id": staged_app["title_id"],
        "model_id": staged_app["model_id"],
        "port": staged_app["port"],
        "profile": profile_name,
        "arm": prof["arm"],
        "expert_cache_slots": int(prof["max_active_slots"]),
        "expert_slot_stride_bytes": int(prof["slot_stride_bytes"]),
        "bundle_magic": prof["bundle_magic"],
        "moe_residency_magic": "Q4MOER01",
        "ssd_prefix_magic": "Q4PXSSD1",
        "eboot_bytes": staged_eboot.stat().st_size,
        "eboot_sha256": eboot_sha,
        "web_assets": web_files,
        "model_receipt_present": model_receipt_present,
        "bundle_parts_staged": packed_bundle_parts,
        "console_operations_enabled": False,
        "PS5_operations": 0,
    }
    (rt_dir / "stage-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eboot", type=Path, required=True, help="Signed PS5 eboot.bin path")
    parser.add_argument("--out", type=Path, required=True, help="Output staging directory outside Git")
    parser.add_argument(
        "--profile",
        choices=("profile_a_q4_0", "profile_b_q2"),
        default="profile_a_q4_0",
        help="Qwen4 runtime profile (default: profile_a_q4_0)",
    )
    parser.add_argument("--context-tokens", type=int, default=4096, help="Context window [256, 4096]")
    parser.add_argument("--prefill-tokens", type=int, default=256, help="Layer-major ubatch width [1, 256]")
    parser.add_argument("--packed-profile", type=Path, default=None, help="Optional packed GGUF/bundle directory")
    args = parser.parse_args()

    rec = stage_qwen4_runtime_tree(
        eboot_path=args.eboot,
        stage_dir=args.out,
        profile_name=args.profile,
        context_tokens=args.context_tokens,
        prefill_tokens=args.prefill_tokens,
        packed_profile_dir=args.packed_profile,
    )
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
