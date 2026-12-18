#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stage the isolated PS5-Qwen4 (Title PPSA99194, :8087) runtime payload layout on the host.

Assembles an external staging directory matching `/app0/` for Title `PPSA99194`:
  <stage-dir>/.ps5-ai-title
  <stage-dir>/sce_sys/param.json
  <stage-dir>/eboot.bin
  <stage-dir>/qwen4-runtime/app.json
  <stage-dir>/qwen4-runtime/development.json
  <stage-dir>/qwen4-runtime/web/{index.html,app.js,style.css}
  <stage-dir>/qwen4-runtime/stage-receipt.json
and optionally hard-links/copies packed GGUF splits + 40-part expert bundles + external shader storage.

Zero PS5 console network connections or deployments occur in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import build_openai_api_server as base
import build_qwen4_openai_server as q4_builder

PS5_PROSPERO_SELF_MAGIC = bytes.fromhex("5414f5ee")
EXPECTED_SHADER_STORAGE_SHA256 = "b960fd796148d06166fe950eabb800f3959ba4bbdf121431271c3376719d7524"
EXPECTED_SHADER_STORAGE_BYTES = 8258588
EXPECTED_SHADER_REGISTRY_SHA256 = "2364c5b8144f2aa0b601eb06ea447172a8f5086dfb8388d185e8e23d25c51005"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _sanitize_model_receipt(raw_receipt: dict) -> dict:
    """Strip host filesystem paths before staging model-receipt.json for PS5 /app0."""
    clean = dict(raw_receipt)
    for key in ("original_bf16_receipt", "encoders_receipt"):
        if isinstance(clean.get(key), dict):
            sub = dict(clean[key])
            if "path" in sub:
                sub["name"] = Path(str(sub.pop("path"))).name
            clean[key] = sub
    clean_files = []
    for item in clean.get("files", []):
        row = dict(item)
        row["path"] = Path(str(row["path"])).name
        clean_files.append(row)
    clean["files"] = clean_files
    return clean


def _build_qwen4_param_json() -> dict:
    return {
        "titleId": "PPSA99194",
        "conceptId": "99194",
        "contentId": "IV0000-PPSA99194_00-PS5QWEN435BA3B01",
        "contentVersion": "01.000.000",
        "masterVersion": "01.00",
        "applicationCategoryType": 0,
        "applicationDrmType": "free",
        "contentBadgeType": 1,
        "ageLevel": {"default": 0},
        "attribute": 0,
        "attribute2": 0,
        "attribute3": 0,
        "gameIntent": {
            "permittedIntents": [
                {"intentType": "launchActivity"},
            ]
        },
        "localizedParameters": {
            "defaultLanguage": "en-US",
            "en-US": {"titleName": "PS5 Qwen 4 (35B-A3B)"},
            "ja-JP": {"titleName": "PS5 Qwen 4 (35B-A3B)"},
        },
        "amm": {
            "multimapVaRangeInGib": 512,
            "pagetableMemorySizeInMib": 256,
            "vaRangeInGib": 512,
        },
        "kernel": {
            "cpuPageTableSize": 268435456,
            "gpuPageTableSize": 268435456,
        },
    }


def _build_live_console_development_policy(
    *,
    eboot_bytes: int,
    eboot_sha256: str,
    model_receipt_bytes: int,
    model_receipt_sha256: str,
    shader_storage_sha256: str,
    shader_storage_bytes: int,
    run_id: str,
) -> dict:
    shader_app0_path = f"/app0/qwen4-runtime/shader-storage-{shader_storage_sha256}.bin"
    return {
        "phase": "ps5-qwen4-live-openai-server",
        "title_id": "PPSA99194",
        "port": 8087,
        "console_operations_enabled": True,
        "deployment_enabled": False,
        "console_validation_enabled": True,
        "validation_deployment_enabled": True,
        "allowed_modes": ["headless-openai-server", "first-generation-validation"],
        "native_first_generation_validation": {
            "schema": "ps5-qwen4-first-generation-v1",
            "original_revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
            "CPU_matrix_fallback_enabled": False,
            "file_backed_model_mmap_enabled": False,
            "candidate_SELF_bytes": eboot_bytes,
            "candidate_SELF_sha256": eboot_sha256,
            "model_receipt_bytes": model_receipt_bytes,
            "model_receipt_sha256": model_receipt_sha256,
            "run_id": run_id,
            "allow_app0_model_device_translation": True,
        },
        "native_shader_storage": {
            "schema": "ps5-qwen-shader-storage-policy-v1",
            "enabled": True,
            "verify_all_original_assets_before_Vulkan": False,
            "model_and_shader_precision_unchanged": True,
            "persistent_caches_enabled": False,
            "shader_count": 1527,
            "original_bytes": 38712204,
            "stored_bytes": shader_storage_bytes,
            "lookup_entries": 382,
            "registry_sha256": EXPECTED_SHADER_REGISTRY_SHA256,
            "external_file": {
                "schema": "ps5-qwen-external-shader-file-policy-v1",
                "path": shader_app0_path,
                "bytes": shader_storage_bytes,
                "sha256": shader_storage_sha256,
                "input_window_bytes": 49152,
                "single_read_only_descriptor": True,
                "new_model_source_window": False,
            },
            "prior_native_CPU": {
                "report_sha256": "e4b465cc6d8249c2df54ff65e24cb2d2a4a4b31678fa0059553a8b37f62eea22",
                "all_original_assets_completed_on_this_boot": True,
                "same_encoded_resources_and_per_use_decoder_in_current_SELF": True,
                "current_module_input_full_SHA256_required": True,
            },
        },
        "native_resident_Direct_tables": {
            "schema": "ps5-qwen-resident-Direct-tables-v1",
            "enabled": True,
            "CPU_Direct_type": 12,
            "virtual_alignment_bytes": 16384,
            "physical_alignment_bytes": 65536,
            "maximum_mapping_bytes": 9486336,
            "original_tables": 673,
            "original_table_bytes": 9471408,
            "same_virtual_addresses": True,
            "exclusive_NOBITS_audits_required": True,
            "all_original_SHA256_and_readonly_protection_required": True,
            "physical_backing_retained_until_ordinary_OS_close": True,
            "automatic_retries": 0,
        },
        "native_resident_postloader_integrity": {
            "schema": "ps5-qwen-postloader-SELF-integrity-v1",
            "enabled": True,
            "full_current_SELF_SHA256_required": True,
            "maximum_read_window_bytes": 1048576,
            "additional_VM_pages": 19,
            "maximum_passes": 1,
            "GPU_before_completion": False,
            "automatic_retries": 0,
            "cache_recovery_assumed_before_measurement": False,
        },
        "native_source_schedule": {
            "schema": "ps5-qwen-file-range-source-policy-v1",
            "enabled": True,
            "maximum_outstanding_reads": 2,
            "source_window_bytes": 8388608,
            "region_bytes": 1073741824,
            "boundary_margin_bytes": 4194304,
            "coalesce_adjacent_original_bytes": True,
            "unchanged_memory_precision_driver_and_cache_policy": True,
            "require_kernel_target_before_metadata": True,
            "startup_integrity_direct": True,
            "require_kernel_target_after_virtual_probe": True,
        },
        "native_prefill": {
            "schema": "ps5-qwen-bounded-prefill-v1",
            "tokens": 32,
            "all_prompt_outputs_requested": True,
            "generated_token_batch_tokens": 1,
        },
        "native_expert_routes": {
            "schema": "ps5-qwen-completed-expert-routes-policy-v1",
            "enabled": True,
            "maximum_records": 4608,
            "require_complete_40_layer_processes": True,
            "additional_GPU_downloads": 0,
        },
        "native_direct_frame_evidence": {
            "schema": "ps5-qwen-direct-frame-evidence-v2",
            "enabled": True,
            "window_bytes": 1048576,
            "exact_original_BMP_bytes": 8294454,
            "deadline_seconds": 8,
            "require_owned_new_file": True,
            "metadata_ABI": "native_descriptor",
            "exclusive_creator_UID": 1,
        },
        "native_resident_OS_reserve": {
            "schema": "ps5-qwen-postload-next-context-v3",
            "enabled": True,
            "activation_after_original_context_and_positive_completion": False,
            "original_GPU_initialization_and_context_floors_unchanged": False,
            "measured_component_screen_pages": 64,
            "component_observations": {
                "Direct_metadata": 17,
                "idle": 2,
                "context_interval": 41,
                "context_margin": 2,
                "selected_rounding": 2,
            },
            "selected_extra_formula": "max(observed_kernel_minimum,observed_OS_reserved_pages)+64",
            "current_boot_OS_reserved_pages": 206,
            "current_boot_kernel_minimum_pages": 898,
            "original_precision_and_full_F32_comparison_required": True,
            "universal_peak_bound_established": False,
            "original_wait_and_retirement_guards": True,
            "automatic_retries": 0,
            "OS_reserve_counter_unchanged": True,
            "kernel_minimum_threshold_preserved": True,
            "original_additive_application_reserve_replaced": True,
            "observed_refused_prefix_free_pages": 1106,
            "observed_refused_C2_free_pages": 1030,
            "selected_post_context_free_pages": 962,
            "original_GPU_initialization_and_model_load_floors_unchanged": True,
            "activation_after_model_and_positive_upload_retirement": True,
            "selected_context_entry_pages": 1005,
            "measured_context_allowance_pages": 43,
            "observed_before_context_refusal_pages": 1162,
            "observed_original_context_entry_pages": 1197,
        },
        "native_resident_context_reuse": {
            "schema": "ps5-qwen-resident-context-reuse-v1",
            "enabled": True,
            "original_contexts": 1,
            "empty_expert_cache_before_independent_request": False,
            "request_state_still_empty": True,
            "original_memory_reset_required": True,
            "preserve_cumulative_counters": True,
            "retain_all_original_bank_allocations": True,
            "GPU_or_ordinary_floor_changes": 0,
            "all_original_precision_and_complete_F32_comparison_required": True,
            "automatic_retries": 0,
        },
        "native_resident_CPU_metadata": {
            "schema": "ps5-qwen-CPU-metadata-21-v1",
            "enabled": True,
            "sampled_Direct_metadata_pages": 17,
            "sampled_idle_pages": 2,
            "selected_extra_pages": 2,
            "selected_CPU_minimum_extra_pages": 21,
            "GPU_floor_unchanged": True,
            "exit_before_original_GPU_price": True,
            "universal_peak_bound_established": False,
            "automatic_retries": 0,
        },
        "native_resident_incremental_tables": {
            "schema": "ps5-qwen-resident-incremental-tables-v1",
            "enabled": True,
            "maximum_new_output_pages": 1,
            "sampled_Direct_metadata_pages": 17,
            "sampled_idle_pages": 2,
            "per_operation_extra_pages": 20,
            "all_original_SHA256_required": True,
            "GPU_before_complete": False,
        },
        "native_resident_main_SELF": {
            "schema": "ps5-qwen-main-SELF-small-window-v1",
            "enabled": True,
            "window_bytes": 65536,
            "sampled_Direct_metadata_pages": 17,
            "sampled_idle_pages": 2,
            "selected_extra_pages": 2,
            "CPU_floor": "kernel_minimum_plus_21",
            "GPU_and_ordinary_floor_unchanged": True,
            "whole_SHA_bound_to_current_launch": True,
            "automatic_retries": 0,
        },
        "native_resident_CPU_table_pricing": {
            "schema": "ps5-qwen-CPU-table-metadata-v1",
            "enabled": True,
            "CPU_base_extra_pages": 21,
            "output_extra_pages": 20,
            "new_scratch_extra_pages": 19,
            "original_GPU_floor_changes": 0,
            "all_original_tables_and_SHA256_required": True,
            "original_readonly_protection_required": True,
            "backing_retained_until_ordinary_OS_close": True,
            "automatic_retries": 0,
        },
        "native_resident_GPU_load_copy": {
            "schema": "ps5-qwen-resident-GPU-load-copy-v1",
            "enabled": True,
            "maximum_staging_bytes": 67108864,
            "fixture_must_pass_before_model": True,
            "original_fence_wait_reset_and_cleanup": True,
            "disabled_after_model_load": True,
            "automatic_retries": 0,
        },
        "native_indexed_vector_fixture": {
            "schema": "ps5-qwen-indexed-fixture-admission-v1",
            "enabled": True,
            "require_non_dyadic_F32": True,
            "post_fixture_kernel_target_pages": 2974,
        },
        "native_bf16_indexed_vector": {
            "schema": "ps5-qwen-BF16-indexed-vector-v1",
            "enabled": True,
            "decode_only": True,
            "maximum_tokens": 1,
            "original_shape_fixture_required": True,
            "weights_BF16": True,
            "activations_F32": True,
            "accumulation_F32": True,
        },
    }


def stage_qwen4_runtime_tree(
    *,
    eboot_path: Path,
    stage_dir: Path,
    profile_name: str = "profile_a_q4_0",
    context_tokens: int = 4096,
    prefill_tokens: int = 512,
    kv_type: str = "q8_0",
    packed_profile_dir: Path | None = None,
    shader_storage_path: Path | None = None,
    libc_prx_path: Path | None = None,
    icon_png_path: Path | None = None,
    enable_live_console_policy: bool = False,
) -> dict:
    """Assemble a verified host staging directory for PS5 Title PPSA99194 (/app0/qwen4-runtime)."""
    if profile_name not in base.QWEN4_PROFILES:
        raise ValueError(f"Unknown Qwen4 profile: {profile_name}")
    if context_tokens < 256 or context_tokens > 32768:
        raise ValueError(f"context_tokens must be in [256, 32768], got {context_tokens}")
    if prefill_tokens < 1 or prefill_tokens > 512:
        raise ValueError(f"prefill_tokens must be in [1, 512], got {prefill_tokens}")
    if kv_type not in ("q8_0", "f16"):
        raise ValueError(f"kv_type must be 'q8_0' or 'f16', got {kv_type!r}")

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
    sce_sys_dir = stage / "sce_sys"
    rt_dir = stage / "qwen4-runtime"
    web_dir = rt_dir / "web"
    model_dir = rt_dir / "model"
    bundles_dir = model_dir / "expert-bundles"
    for d in (stage, sce_sys_dir, rt_dir, web_dir, model_dir, bundles_dir):
        d.mkdir(parents=True, exist_ok=True)

    (stage / ".ps5-ai-title").write_text("ps5-ai-native-title-v1\nPPSA99194\n", encoding="utf-8", newline="\n")
    (sce_sys_dir / "param.json").write_text(
        json.dumps(_build_qwen4_param_json(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    staged_eboot = stage / "eboot.bin"
    shutil.copy2(eboot, staged_eboot)
    eboot_sha = _sha256_file(staged_eboot)
    eboot_bytes = staged_eboot.stat().st_size

    libc_staged = False
    if libc_prx_path is not None:
        lprx = libc_prx_path.resolve()
        if not lprx.is_file():
            raise FileNotFoundError(f"libc.prx not found: {lprx}")
        mod_dir = stage / "sce_module"
        mod_dir.mkdir(parents=True, exist_ok=True)
        _link_or_copy(lprx, mod_dir / "libc.prx")
        libc_staged = True

    icon_staged = False
    if icon_png_path is not None:
        ipng = icon_png_path.resolve()
        if not ipng.is_file():
            raise FileNotFoundError(f"icon0.png not found: {ipng}")
        _link_or_copy(ipng, sce_sys_dir / "icon0.png")
        icon_staged = True

    shader_storage_staged = False
    shader_sha = ""
    shader_bytes = 0
    if shader_storage_path is not None:
        sp = shader_storage_path.resolve()
        if not sp.is_file():
            raise FileNotFoundError(f"External shader storage not found: {sp}")
        shader_sha = _sha256_file(sp)
        shader_bytes = sp.stat().st_size
        if shader_sha != EXPECTED_SHADER_STORAGE_SHA256 or shader_bytes != EXPECTED_SHADER_STORAGE_BYTES:
            raise ValueError(
                f"External shader storage mismatch: got {shader_bytes} B / {shader_sha}, "
                f"expected {EXPECTED_SHADER_STORAGE_BYTES} B / {EXPECTED_SHADER_STORAGE_SHA256}"
            )
        _link_or_copy(sp, rt_dir / f"shader-storage-{shader_sha}.bin")
        shader_storage_staged = True

    profile_cache_id = (
        lock_cfg.get("ps5_vulkan_inference", {}).get("profile_cache_id") or base.QWEN4_DEFAULT_PROFILE_CACHE_ID
    )
    staged_app = dict(app_cfg)
    staged_app.update({
        "profile": profile_name,
        "arm": prof["arm"],
        "context_tokens": context_tokens,
        "prefill_tokens": prefill_tokens,
        "kv_type": kv_type,
        "expert_cache_slots": int(prof["max_active_slots"]),
        "expert_bundles_dir": "/app0/qwen4-runtime/model/expert-bundles",
        "prefix_cache_ssd_enabled": True,
        "expert_cache_prewarm_enabled": True,
        "shader_cache_enabled": True,
        "shader_cache_profile_id": profile_cache_id,
    })
    (rt_dir / "app.json").write_text(json.dumps(staged_app, indent=2) + "\n", encoding="utf-8", newline="\n")

    web_files: list[str] = []
    for asset in ("index.html", "app.js", "style.css"):
        src = ROOT / "web" / asset
        dst = web_dir / asset
        shutil.copy2(src, dst)
        web_files.append(asset)

    gguf_splits_staged = 0
    packed_bundle_parts = 0
    model_receipt_present = False
    model_receipt_sha = ""
    model_receipt_bytes = 0
    if packed_profile_dir is not None:
        pdir = packed_profile_dir.resolve()
        rec_cand = pdir / "model-receipt.json"
        if not rec_cand.is_file():
            rec_cand = pdir / "model-receipt.private.json"
        if rec_cand.is_file():
            sanitized = _sanitize_model_receipt(json.loads(rec_cand.read_text(encoding="utf-8")))
            dst_rec = model_dir / "model-receipt.json"
            dst_rec.write_text(json.dumps(sanitized, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
            model_receipt_present = True
            model_receipt_sha = _sha256_file(dst_rec)
            model_receipt_bytes = dst_rec.stat().st_size
            for fitem in sanitized.get("files", []):
                gsrc = pdir / fitem["path"]
                if gsrc.is_file():
                    _link_or_copy(gsrc, model_dir / gsrc.name)
                    gguf_splits_staged += 1
        src_bdir = pdir / "expert-bundles"
        if not src_bdir.is_dir():
            src_bdir = pdir / "bundles"
        if src_bdir.is_dir():
            bman = src_bdir / "bundle-manifest.json"
            if bman.is_file():
                shutil.copy2(bman, bundles_dir / "bundle-manifest.json")
            for il in range(41):
                part = src_bdir / f"part-{il:03d}.bin"
                if part.is_file():
                    _link_or_copy(part, bundles_dir / part.name)
                    packed_bundle_parts += 1

    run_id = ""
    if enable_live_console_policy:
        if not model_receipt_present or not shader_storage_staged:
            raise ValueError(
                "--enable-live-console-policy requires both --packed-profile (with model receipt) and --shader-storage"
            )
        run_id = secrets.token_hex(16)
        live_policy = _build_live_console_development_policy(
            eboot_bytes=eboot_bytes,
            eboot_sha256=eboot_sha,
            model_receipt_bytes=model_receipt_bytes,
            model_receipt_sha256=model_receipt_sha,
            shader_storage_sha256=shader_sha,
            shader_storage_bytes=shader_bytes,
            run_id=run_id,
        )
        (rt_dir / "development.json").write_text(
            json.dumps(live_policy, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    else:
        shutil.copy2(ROOT / "config/development.json", rt_dir / "development.json")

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
        "eboot_bytes": eboot_bytes,
        "eboot_sha256": eboot_sha,
        "web_assets": web_files,
        "model_receipt_present": model_receipt_present,
        "model_receipt_bytes": model_receipt_bytes,
        "model_receipt_sha256": model_receipt_sha,
        "gguf_splits_staged": gguf_splits_staged,
        "bundle_parts_staged": packed_bundle_parts,
        "shader_storage_staged": shader_storage_staged,
        "libc_prx_staged": libc_staged,
        "icon_png_staged": icon_staged,
        "run_id": run_id,
        "console_operations_enabled": bool(enable_live_console_policy),
        "PS5_operations": 0,
    }
    (rt_dir / "stage-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eboot", type=Path, required=True, help="Signed PS5 eboot.bin path")
    parser.add_argument("--out", type=Path, required=True, help="Output staging directory outside Git")
    parser.add_argument(
        "--profile",
        choices=("profile_a_q4_0",),
        default="profile_a_q4_0",
        help="Qwen4 runtime profile (default: profile_a_q4_0)",
    )
    parser.add_argument("--context-tokens", type=int, default=4096, help="Context window [256, 32768]")
    parser.add_argument("--prefill-tokens", type=int, default=512, help="Layer-major ubatch width [1, 512]")
    parser.add_argument("--kv-type", choices=("q8_0", "f16"), default="q8_0", help="KV cache precision (default: q8_0)")
    parser.add_argument("--packed-profile", type=Path, default=None, help="Optional packed GGUF/bundle directory")
    parser.add_argument("--shader-storage", type=Path, default=None, help="Optional external shader-storage-*.bin")
    parser.add_argument("--libc-prx", type=Path, default=None, help="Optional sce_module/libc.prx")
    parser.add_argument("--icon-png", type=Path, default=None, help="Optional sce_sys/icon0.png")
    parser.add_argument(
        "--enable-live-console-policy",
        action="store_true",
        help="Write live console runtime development.json in external staging dir (never inside Git)",
    )
    args = parser.parse_args()

    rec = stage_qwen4_runtime_tree(
        eboot_path=args.eboot,
        stage_dir=args.out,
        profile_name=args.profile,
        context_tokens=args.context_tokens,
        prefill_tokens=args.prefill_tokens,
        kv_type=args.kv_type,
        packed_profile_dir=args.packed_profile,
        shader_storage_path=args.shader_storage,
        libc_prx_path=args.libc_prx,
        icon_png_path=args.icon_png,
        enable_live_console_policy=args.enable_live_console_policy,
    )
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
