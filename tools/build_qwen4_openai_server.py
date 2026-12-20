#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build standalone PS5-Qwen4 (Title PPSA99194, :8087, qwen4-35b-a3b) OpenAI HTTP/SSE server SELF.

Supports:
  --profile profile_a_q4_0 : Production target (Q4_0 routed experts + 1-layer blk.40 MTP + Q8_0 resident, Top-8)

Zero PS5 console network connections or deployments occur in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import additional_shader_source
import build_openai_api_server as base
import checkpoint_trial_source
from driver_inputs import validate_driver
from driver_table_storage import audit_linked_storage
from native_driver import overlay_cold_tables_archive
import resident_shader_integrity

API_OVERLAY_HEADERS = (
    "bootstrap_journal_path.h",
    "first_generation_policy.h",
    "model_cpu_budget.h",
    "model_receipt.h",
    "resident_shader_integrity.h",
    "openai_server.h",
    "qwen_api_optim.h",
    "qwen4_mtp_vocab_mask.h",
    "llama_engine.h",
    "model_identity_namespace.h",
    "checkpoint_device_pool_trial.h",
    "completed_expert_routes.h",
    "decode_prefill_protection.h",
    "indexed_probation_policy.h",
    "device_buffer_budget.h",
    "immutable_row_cache.h",
    "predictive_model_geometry.h",
    "resident_weight_retention.h",
    "scheduler_slot_maps.h",
    "uma_stream_read.h",
    "vk_prefill_pipeline.h",
    "direct_gpu_bundle_io.h",
    "direct_gpu_bundle_io.inc",
    "ple_precast_fusion.h",
    "ple_precast_fusion.inc",
    "moe_residency_codec.h",
    "resident_output_q8_cache_reset.h",
    "resident_output_q8_profile.h",
    "resident_small_rows.inc",
    "expert_routing_experiment.h",
    "expert_routing_policy.h",
    "qwen_vk_fused_hooks.inc",
)


def generate_qwen4_mapped_source_reader_header(mapped_source_h_text: str) -> str:
    """Derive Qwen4MappedSourceReader with O(1) range_hint_ lookup and 256B/4096B ImmutableRowCache."""
    begin = mapped_source_h_text.index("class MappedSourceReader {")
    end = mapped_source_h_text.index("\n// The native provider allocates exactly one aligned window.", begin)
    body = re.sub(r"\bMappedSourceReader\b", "Qwen4MappedSourceReader", mapped_source_h_text[begin:end])

    range_decl = "    struct Range { std::uintptr_t at; std::uint64_t bytes, offset; std::size_t file, owner; };"
    body = base._require_replace(body, range_decl, "", "qwen4_reader_orig_range_decl")
    body, count = re.subn(r"std::find_if\(ranges_\.begin\(\),\s*ranges_\.end\(\),", "candidate_range(", body)
    if count != 9:
        raise ValueError(f"Expected 9 range lookup sites in mapped_source.h, found {count}")

    helper = "\n".join([
        "class Qwen4MappedSourceReader {",
        "    struct Range { std::uintptr_t at; std::uint64_t bytes, offset; std::size_t file, owner; };",
        "    mutable std::atomic<std::size_t> range_hint_{SIZE_MAX};",
        "    mutable std::atomic<std::uint64_t> range_lookups_{0}, range_hint_hits_{0};",
        "    template <class Predicate>",
        "    std::vector<Range>::const_iterator candidate_range(Predicate matches) const {",
        "        range_lookups_.fetch_add(1, std::memory_order_relaxed);",
        "        if (Q2_reader_candidate_mode.load(std::memory_order_relaxed) == 1) {",
        "            const auto index = range_hint_.load(std::memory_order_relaxed);",
        "            if (index < ranges_.size() && matches(ranges_[index])) {",
        "                range_hint_hits_.fetch_add(1, std::memory_order_relaxed);",
        "                return ranges_.cbegin() + index;",
        "            }",
        "        }",
        "        const auto result = std::find_if(ranges_.cbegin(), ranges_.cend(), matches);",
        "        if (result != ranges_.cend()) {",
        "            range_hint_.store(std::size_t(result - ranges_.cbegin()), std::memory_order_relaxed);",
        "        }",
        "        return result;",
        "    }",
        "    qwen_app::ImmutableRowCache row_cache_;",
        "    bool row_cache_selected_ = true;",
    ])
    body = base._require_replace(body, "class Qwen4MappedSourceReader {", helper, "qwen4_reader_class_head")
    body = base._require_replace(
        body,
        "public:\n",
        "\n".join([
            "public:",
            "    std::array<std::uint64_t, 3> candidate_stats() const {",
            "        return {range_hint_hits_.load(std::memory_order_relaxed), range_lookups_.load(std::memory_order_relaxed), 0};",
            "    }",
            "    void select_row_cache(bool enabled, bool clear) {",
            "        require_completed_window();",
            "        if (clear) row_cache_.clear();",
            "        row_cache_selected_ = enabled;",
            "    }",
            "    std::array<std::uint64_t, 2> row_cache_stats() const { return row_cache_.stats(); }",
            '#include "resident_small_rows.inc"',
            "",
        ]),
        "qwen4_reader_public_methods",
    )
    body = base._require_replace(
        body,
        "        ranges_ = std::move(kept); ++stats_.retired_ranges;",
        "        range_hint_.store(SIZE_MAX, std::memory_order_relaxed);\n        ranges_ = std::move(kept); ++stats_.retired_ranges;",
        "qwen4_reader_reset_hint_on_unmap",
    )
    body = base._require_replace(
        body,
        "    std::array<Handle, 8> handles_{};",
        "    std::array<Handle, 128> handles_{};",
        "qwen4_reader_expand_fd_handle_cache_128",
    )
    return "\n".join([
        "// SPDX-License-Identifier: MIT",
        "#pragma once",
        "#include <atomic>",
        '#include "mapped_source.h"',
        '#include "immutable_row_cache.h"',
        "#define QWEN_IMMUTABLE_ROW_CACHE 1",
        "namespace qwen_app {",
        "inline std::atomic<unsigned> Q2_reader_candidate_mode{1};",
        body,
        "} // namespace qwen_app",
        "",
    ])


def validate_qwen4_repo_isolation_contracts() -> tuple[dict, dict, dict]:
    """Verify committed PS5-Qwen4 config and dependency lock isolation before building."""
    app_cfg = json.loads((ROOT / "config/app.json").read_text(encoding="utf-8"))
    geom_cfg = json.loads((ROOT / "config/qwen4_geometry.json").read_text(encoding="utf-8"))
    lock_cfg = json.loads((ROOT / "native/qwen4/dependencies.lock.json").read_text(encoding="utf-8"))
    dev_cfg = json.loads((ROOT / "config/development.json").read_text(encoding="utf-8"))

    if app_cfg.get("title_id") != base.QWEN4_TITLE_ID or app_cfg.get("title_id") == "PPSA99191":
        raise ValueError(f"Expected isolated Title ID {base.QWEN4_TITLE_ID}, got {app_cfg.get('title_id')}")
    if app_cfg.get("port") != base.QWEN4_DEFAULT_PORT or app_cfg.get("port") == 8086:
        raise ValueError(f"Expected isolated port {base.QWEN4_DEFAULT_PORT}, got {app_cfg.get('port')}")
    if app_cfg.get("model_id") != base.QWEN4_MODEL_ID:
        raise ValueError(f"Expected model_id {base.QWEN4_MODEL_ID}, got {app_cfg.get('model_id')}")

    layout = geom_cfg.get("ps5_cache_layout_targets", {})
    if layout.get("moe_residency_magic") != "Q4MOER01" or layout.get("ssd_prefix_magic") != "Q4PXSSD1":
        raise ValueError("Qwen4 cache magic headers must remain isolated (Q4MOER01 / Q4PXSSD1)")

    for flag in (
        "console_operations_enabled",
        "deployment_enabled",
        "console_validation_enabled",
        "validation_deployment_enabled",
    ):
        if dev_cfg.get(flag) is not False:
            raise ValueError(f"Committed config/development.json flag {flag} must remain False")

    return app_cfg, geom_cfg, lock_cfg


def build_qwen4_selfs(
    *,
    provenance_dir: Path,
    workspace_dir: Path,
    llama_src_dir: Path,
    out_dir: Path,
    profiles: list[str],
    app_include_dir: Path | None = None,
    cache_provenance_dir: Path | None = None,
    graph_provenance_dir: Path | None = None,
    driver_root: Path | None = None,
    driver_manifest: Path | None = None,
    driver_archive: Path | None = None,
    owner_object: Path | None = None,
    identities_object: Path | None = None,
    arm_override: str | None = None,
) -> list[dict]:
    """Compile, link, audit 673 driver tables, and sign PS5-Qwen4 eboot.bin SELFs on the host."""
    if not profiles:
        raise ValueError("At least one Qwen4 profile must be requested")
    for p in profiles:
        if p not in base.QWEN4_PROFILES:
            raise ValueError(f"Unknown Qwen4 profile: {p}")
    if arm_override and len(profiles) != 1:
        raise ValueError("--arm override requires a single --profile target")

    app_cfg, geom_cfg, lock_cfg = validate_qwen4_repo_isolation_contracts()
    locked_profile_cache_id = (
        lock_cfg.get("ps5_vulkan_inference", {}).get("profile_cache_id") or base.QWEN4_DEFAULT_PROFILE_CACHE_ID
    )
    if locked_profile_cache_id == base.DEFAULT_PROFILE_CACHE_ID:
        raise ValueError("PS5-Qwen4 profile_cache_id must not collide with PS5-Qwen-Flash-Next")

    prov = provenance_dir.resolve()
    workspace = workspace_dir.resolve()
    llama_src = llama_src_dir.resolve()
    out_dir = out_dir.resolve()
    if ROOT in out_dir.parents or out_dir == ROOT:
        raise ValueError("Build output directory must reside outside the Git repository")
    app_inc = (app_include_dir or (ROOT / "native/app")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    msys_bin = workspace / "toolchain/msys-clang64/clang64/bin"
    shaderc_bin = workspace / "toolchain/shaderc-clang64/clang64/bin"
    llvm_bin = workspace / "toolchain/llvm-mingw-20261006-ucrt-x86_64/bin"
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(msys_bin), str(shaderc_bin), str(llvm_bin), env.get("PATH", "")])

    seb = json.loads((prov / "selected-entry-build.private.json").read_text(encoding="utf-8"))
    reb = json.loads((prov / "current-native-rebuild.private.json").read_text(encoding="utf-8"))
    ret = json.loads((prov / "retained-relink-inputs.private.json").read_text(encoding="utf-8"))
    orig_link_rec = json.loads((prov / "native-link.receipt.private.json").read_text(encoding="utf-8"))

    remap: dict[str, str] = {}
    for item in ret:
        if isinstance(item, dict) and "original_path" in item and "path" in item:
            remap[item["original_path"]] = item["path"]
            remap[item["original_path"].replace("\\", "/")] = item["path"]

    api_overlay = out_dir / "api_headers"
    if api_overlay.exists():
        shutil.rmtree(api_overlay)
    api_overlay.mkdir(parents=True, exist_ok=True)
    for header_name in API_OVERLAY_HEADERS:
        shutil.copy2(app_inc / header_name, api_overlay / header_name)

    p1_dir = prov / "P1-entry-source-65235"
    vfs_src = p1_dir / "selected-view.private.json"
    vfs_out: Path | None = None
    if vfs_src.is_file():
        vfs_rewritten = base.rewrite_vfs_overlay(
            json.loads(vfs_src.read_text(encoding="utf-8")),
            app_inc,
            p1_dir,
        )
        vfs_out = out_dir / "selected-view.overlay.json"
        vfs_out.write_text(json.dumps(vfs_rewritten, indent=2) + "\n", encoding="utf-8")

    nm_exe = llvm_bin / "llvm-nm.exe"
    ar_exe = llvm_bin / "llvm-ar.exe"
    sdk_root = workspace / "toolchain/ps5-sdk-radv/ps5-payload-sdk"
    sdk_inc = sdk_root / "target/include"

    app_cxx_base = [
        str(llvm_bin / "clang++.exe"),
        "--no-default-config",
        "--target=x86_64-sie-ps5",
        "-fno-stack-protector",
        "-fno-plt",
        "-femulated-tls",
        "-fdenormal-fp-math=ieee",
        "-fPIC",
        "-std=c++17",
        "-O1",
        "-DNDEBUG",
        "-fvisibility-nodllstorageclass=default",
        "-fexceptions",
        "-fcxx-exceptions",
        "-frtti",
        "-nostdinc++",
        "-isystem",
        str(sdk_inc / "c++/v1"),
        "-isystem",
        str(sdk_inc),
        "-DQWEN_NATIVE_PLATFORM=1",
        "-DQWEN4_NATIVE_TITLE=1",
        "-I",
        str(api_overlay),
        "-I",
        str(app_inc),
        "-I",
        str(llama_src / "include"),
        "-I",
        str(llama_src / "ggml/include"),
        "-I",
        str(llama_src / "common"),
        "-I",
        str(llama_src / "vendor/hash"),
        "-I",
        str(llama_src / "src"),
        "-I",
        str(llama_src / "vendor"),
        "-I",
        str(llama_src / "vendor/nlohmann"),
        "-I",
        str(llama_src / "vendor/cpp-httplib"),
    ]

    # 0a. Qwen4 startup.o (accepts ps5-qwen4-app-v1 + headless-openai-server + :8087 + /app0/qwen4-runtime).
    startup_obj = out_dir / "qwen4_api_startup.o"
    res_st = subprocess.run(
        [*app_cxx_base, "-c", str(app_inc / "startup.cpp"), "-o", str(startup_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    if res_st.returncode != 0:
        raise RuntimeError(f"Qwen4 startup.cpp compile failed ({res_st.returncode}):\n{res_st.stderr[-3000:]}")
    orig_startup_path = Path(
        next(
            v
            for k, v in remap.items()
            if "faf1b0481fd3a1c7-startup-5d35a1482afb3b4d8f59.o" in v
            or "faf1b0481fd3a1c7-startup-5d35a1482afb3b4d8f59.o" in k
        )
    )
    miss_st = base._defined_external_symbols(nm_exe, orig_startup_path, env) - base._defined_external_symbols(
        nm_exe, startup_obj, env
    )
    if miss_st:
        raise RuntimeError(f"Qwen4 startup object missing required symbols: {sorted(miss_st)}")

    # 0b. Qwen4 preinit bootstrap journal object (/app0/qwen4-runtime/entry-b* before main()).
    # Copy source into out_dir so same-directory #include "bootstrap_journal_path.h" resolves api_overlay first.
    bootstrap_src = prov / "R1-source-513952a2b79853db/native-bootstrap-completed-stage.private.cpp"
    bootstrap_cpp = out_dir / "qwen4_api_bootstrap.private.cpp"
    bootstrap_cpp.write_text(bootstrap_src.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    bootstrap_obj = out_dir / "qwen4_api_bootstrap.o"
    res_bs = subprocess.run(
        [*app_cxx_base, "-I", str(bootstrap_src.parent), "-c", str(bootstrap_cpp), "-o", str(bootstrap_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    if res_bs.returncode != 0:
        raise RuntimeError(f"Qwen4 bootstrap compile failed ({res_bs.returncode}):\n{res_bs.stderr[-3000:]}")
    if b"/app0/qwen4-runtime/entry-b" not in bootstrap_obj.read_bytes():
        raise RuntimeError("Compiled bootstrap_obj is missing /app0/qwen4-runtime/entry-b prefix")
    orig_bootstrap_path = Path(
        next(
            v
            for k, v in remap.items()
            if "cf76573079bc82eb-native-bootstrap-boot-qualified.o" in v
            or "cf76573079bc82eb-native-bootstrap-boot-qualified.o" in k
        )
    )
    miss_bs = base._defined_external_symbols(nm_exe, orig_bootstrap_path, env) - base._defined_external_symbols(
        nm_exe, bootstrap_obj, env
    )
    if miss_bs:
        raise RuntimeError(f"Qwen4 bootstrap object missing required symbols: {sorted(miss_bs)}")

    # 0c. Qwen4 external shader session object (/app0/qwen4-runtime/shader-storage-<sha>.bin).
    shader_session_cpp = out_dir / "qwen4_api_shader_file_session.private.cpp"
    shader_session_cpp.write_text(
        resident_shader_integrity.session_source((app_inc / "shader_file_session.cpp").read_text(encoding="utf-8")),
        encoding="utf-8",
        newline="\n",
    )
    shader_session_obj = out_dir / "qwen4_api_shader_session.o"
    res_ss = subprocess.run(
        [*app_cxx_base, "-c", str(shader_session_cpp), "-o", str(shader_session_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    if res_ss.returncode != 0:
        raise RuntimeError(f"Qwen4 shader session compile failed ({res_ss.returncode}):\n{res_ss.stderr[-3000:]}")
    orig_shader_session_path = Path(
        next(
            v
            for k, v in remap.items()
            if "a4a1f0ff1a7056db-budget6.o" in v or "a4a1f0ff1a7056db-budget6.o" in k
        )
    )
    miss_ss = base._defined_external_symbols(nm_exe, orig_shader_session_path, env) - base._defined_external_symbols(
        nm_exe, shader_session_obj, env
    )
    if miss_ss:
        raise RuntimeError(f"Qwen4 shader session object missing required symbols: {sorted(miss_ss)}")

    # 0c1b. Qwen4 shader_assets object (admits 672 MiB two-context MTP CPU heap cap).
    shader_assets_cpp = out_dir / "qwen4_api_shader_assets.private.cpp"
    shader_assets_src = additional_shader_source.transform(
        (app_inc / "shader_assets.cpp").read_text(encoding="utf-8")
    ).replace('#include "../thirdparty/zlib/zlib.h"', '#include "zlib.h"')
    shader_assets_cpp.write_text(shader_assets_src, encoding="utf-8", newline="\n")
    shader_assets_obj = out_dir / "qwen4_api_shader_assets.o"
    res_sa = subprocess.run(
        [
            *app_cxx_base,
            "-I",
            str(ROOT / "native/thirdparty/zlib"),
            "-c",
            str(shader_assets_cpp),
            "-o",
            str(shader_assets_obj),
        ],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    if res_sa.returncode != 0:
        raise RuntimeError(f"Qwen4 shader assets compile failed ({res_sa.returncode}):\n{res_sa.stderr[-3000:]}")
    orig_shader_assets_path = Path(
        next(
            v
            for k, v in remap.items()
            if "6c25ab61460a459e-budget5.o" in v or "6c25ab61460a459e-budget5.o" in k
        )
    )
    miss_sa = base._defined_external_symbols(nm_exe, orig_shader_assets_path, env) - base._defined_external_symbols(
        nm_exe, shader_assets_obj, env
    )
    if miss_sa:
        raise RuntimeError(f"Qwen4 shader assets object missing required symbols: {sorted(miss_sa)}")

    # 0c2. Qwen4 mapped_source owner object (7.00 GiB post-load device budget, 256B/4096B row cache, no legacy Q2 probe files).
    qwen4_reader_hdr = out_dir / "qwen4_mapped_source_reader.private.h"
    qwen4_reader_hdr.write_text(
        generate_qwen4_mapped_source_reader_header((app_inc / "mapped_source.h").read_text(encoding="utf-8")),
        encoding="utf-8",
        newline="\n",
    )
    qwen4_owner_cpp = out_dir / "qwen4_api_mapped_source.private.cpp"
    qwen4_owner_cpp.write_text(
        (app_inc / "qwen4_mapped_source.cpp").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    qwen4_owner_obj = out_dir / "qwen4_api_owner.o"
    cc_owner = [
        str(llvm_bin / "clang++.exe"),
        "--no-default-config",
        "--target=x86_64-sie-ps5",
        "-fno-stack-protector",
        "-fno-plt",
        "-femulated-tls",
        "-fdenormal-fp-math=ieee",
        "-fPIC",
        "-std=c++17",
        "-O1",
        "-DNDEBUG",
        "-fvisibility-nodllstorageclass=default",
        "-fexceptions",
        "-fcxx-exceptions",
        "-frtti",
        "-nostdinc++",
        "-isystem",
        str(sdk_inc / "c++/v1"),
        "-isystem",
        str(sdk_inc),
        "-DQWEN_NATIVE_PLATFORM=1",
        "-DQWEN4_NATIVE_TITLE=1",
        "-I",
        str(out_dir),
        "-I",
        str(api_overlay),
        "-I",
        str(p1_dir),
        "-I",
        str(app_inc),
        "-I",
        str(llama_src / "include"),
        "-I",
        str(llama_src / "ggml/include"),
        "-I",
        str(llama_src / "common"),
        "-I",
        str(llama_src / "vendor/hash"),
        "-I",
        str(llama_src / "src"),
        "-I",
        str(llama_src / "vendor"),
        "-I",
        str(llama_src / "vendor/nlohmann"),
        "-I",
        str(llama_src / "vendor/cpp-httplib"),
        "-c",
        str(qwen4_owner_cpp),
        "-o",
        str(qwen4_owner_obj),
    ]
    res_ow = subprocess.run(
        cc_owner,
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    if res_ow.returncode != 0:
        raise RuntimeError(f"Qwen4 mapped_source owner compile failed ({res_ow.returncode}):\n{res_ow.stderr[-4000:]}")
    if b"qwen-Q2-bundle-probe-" in qwen4_owner_obj.read_bytes() or b"qwen-full-bundles-" in qwen4_owner_obj.read_bytes():
        raise RuntimeError("Compiled qwen4_owner_obj still references legacy Qwen3.8 bundle paths")

    # 0d. Qwen4 libllama archive overlay with tokenizer.ggml.pre == "qwen4" (ignore_merges = true).
    orig_libllama_path = Path(
        next(
            v
            for k, v in remap.items()
            if "5068d29839697c48-libllama.a" in v or "5068d29839697c48-libllama.a" in k
        )
    )
    vocab_work_dir = out_dir / "llama_vocab_overlay"
    vocab_work_dir.mkdir(parents=True, exist_ok=True)
    vocab_src_text = (llama_src / "src/llama-vocab.cpp").read_text(encoding="utf-8")
    if 'tokenizer_pre == "qwen4"' not in vocab_src_text:
        old_q35_vocab = (
            "            } else if (\n"
            '                    tokenizer_pre == "qwen35") {\n'
            "                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;\n"
            "                clean_spaces = false;"
        )
        new_q4_vocab = (
            old_q35_vocab
            + "\n            } else if (\n"
            '                    tokenizer_pre == "qwen4") {\n'
            "                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;\n"
            "                ignore_merges = true;\n"
            "                clean_spaces = false;"
        )
        vocab_src_text = base._require_replace(vocab_src_text, old_q35_vocab, new_q4_vocab, "qwen4_vocab_pre_tokenizer")
    patched_vocab_cpp = vocab_work_dir / "qwen4_llama_vocab.private.cpp"
    patched_vocab_cpp.write_text(vocab_src_text, encoding="utf-8", newline="\n")
    patched_vocab_obj = vocab_work_dir / "llama-vocab.cpp.o"
    cc_vocab = [
        str(llvm_bin / "clang++.exe"),
        "--no-default-config",
        "--target=x86_64-sie-ps5",
        "-DGGML_USE_CPU",
        "-DGGML_USE_VULKAN",
        "-fno-stack-protector",
        "-fno-plt",
        "-femulated-tls",
        "-fdenormal-fp-math=ieee",
        "-fvisibility-nodllstorageclass=default",
        "-isysroot",
        str(sdk_root),
        "-nostdinc++",
        "-isystem",
        str(sdk_inc / "c++/v1"),
        "-isystem",
        str(sdk_inc),
        "-std=c++17",
        "-fexceptions",
        "-fcxx-exceptions",
        "-frtti",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-I",
        str(llama_src / "src"),
        "-I",
        str(llama_src / "include"),
        "-I",
        str(llama_src / "ggml/include"),
        "-c",
        str(patched_vocab_cpp),
        "-o",
        str(patched_vocab_obj),
    ]
    res_voc = subprocess.run(
        cc_vocab, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180
    )
    if res_voc.returncode != 0:
        raise RuntimeError(f"Qwen4 llama-vocab.cpp compile failed ({res_voc.returncode}):\n{res_voc.stderr[-3000:]}")
    if b"qwen4\x00" not in patched_vocab_obj.read_bytes():
        raise RuntimeError("Compiled llama-vocab.cpp.o is missing 'qwen4' pre-tokenizer literal")
    orig_vocab_extract = vocab_work_dir / "orig-llama-vocab.cpp.o"
    res_ext = subprocess.run(
        [str(ar_exe), "p", str(orig_libllama_path), "llama-vocab.cpp.o"],
        env=env,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    if res_ext.returncode != 0 or not res_ext.stdout:
        raise RuntimeError("Failed to extract baseline llama-vocab.cpp.o from libllama.a")
    orig_vocab_extract.write_bytes(res_ext.stdout)
    miss_voc = base._defined_external_symbols(nm_exe, orig_vocab_extract, env) - base._defined_external_symbols(
        nm_exe, patched_vocab_obj, env
    )
    if miss_voc:
        raise RuntimeError(f"Patched llama-vocab.cpp.o missing required symbols: {sorted(miss_voc)}")
    qwen4_libllama = out_dir / "libllama.qwen4.a"
    shutil.copy2(orig_libllama_path, qwen4_libllama)
    res_ar = subprocess.run(
        [str(ar_exe), "r", str(qwen4_libllama), str(patched_vocab_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=300,
    )
    if res_ar.returncode != 0:
        raise RuntimeError(f"llvm-ar replacement of llama-vocab.cpp.o failed: {res_ar.stderr}")

    # 0e. Qwen4 llama-context.o (1-layer MTP head graph_max_nodes pricing + non-overlapping sched/reserve reset + zero-submit UMA readback).
    ctx_src_text = checkpoint_trial_source.transform(
        (llama_src / "src/llama-context.cpp").read_text(encoding="utf-8"), True
    ).replace('#include "checkpoint_device_trial.h"', '#include "checkpoint_device_pool_trial.h"')
    ctx_src_text = base._require_replace(
        ctx_src_text,
        '#include "llama-context.h"',
        '#include "llama-context.h"\nextern "C" bool qwen_completed_routes_is_active() noexcept;',
        "qwen4_ctx_completed_routes_extern_decl",
    )
    ctx_src_text = base._require_replace(
        ctx_src_text,
        "ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft)",
        "qwen_checkpoint_trial::allocate(mbuf_cur,buft)",
        "qwen4_ctx_pooled_checkpoint_alloc",
    )
    ctx_src_text = base._require_replace(
        ctx_src_text,
        "void llama_context::sched_new(size_t max_nodes, bool parallel) {",
        "void llama_context::sched_new(size_t max_nodes, bool parallel) {\n    sched.reset();",
        "qwen4_ctx_sched_reset_before_new",
    )
    ctx_src_text = base._require_replace(
        ctx_src_text,
        "    gf_res_reserve.reset(new llm_graph_result(max_nodes));\n    gf_res_prev_active = nullptr;",
        "    gf_res_prev_active = nullptr;\n    gf_res_reserve.reset();\n    gf_res_reserve.reset(new llm_graph_result(max_nodes));",
        "qwen4_ctx_gf_reserve_reset_before_new",
    )
    ctx_src_text = base._require_replace(
        ctx_src_text,
        "uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {",
        "uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {\n"
        "    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.arch == LLM_ARCH_QWEN4EXP &&\n"
        "        cparams.n_seq_max == 1 && !cparams.training && model.loras.empty()) {\n"
        "        return std::max<uint32_t>(n_tokens * 40u, 2048u);\n"
        "    }",
        "qwen4_ctx_mtp_graph_max_nodes",
    )
    ctx_src_text = base._require_replace(
        ctx_src_text,
        "                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));",
        "                if (t_logits->ne[0] < n_vocab && t_logits->ne[1] == n_outputs) {\n"
        "                    const size_t row_bytes = static_cast<size_t>(t_logits->ne[0]) * sizeof(float);\n"
        "                    if (!qwen_completed_routes_is_active()) {\n"
        "                        ggml_backend_tensor_get_2d(\n"
        "                            t_logits, logits_out, 0,\n"
        "                            row_bytes, static_cast<size_t>(n_outputs), row_bytes, static_cast<size_t>(n_vocab) * sizeof(float));\n"
        "                    } else {\n"
        "                        ggml_backend_tensor_get_2d_async(\n"
        "                            backend_res, t_logits, logits_out, 0,\n"
        "                            row_bytes, static_cast<size_t>(n_outputs), row_bytes, static_cast<size_t>(n_vocab) * sizeof(float));\n"
        "                    }\n"
        "                } else if (!qwen_completed_routes_is_active()) {\n"
        "                    ggml_backend_tensor_get(t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));\n"
        "                } else {\n"
        "                    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));\n"
        "                }",
        "qwen4_ctx_compact_gpu_argmax_readback",
    )
    ctx_src_text = base._require_replace(
        ctx_src_text,
        "                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);\n"
        "                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));",
        "                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);\n"
        "                if (!qwen_completed_routes_is_active()) {\n"
        "                    ggml_backend_tensor_get(t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));\n"
        "                } else {\n"
        "                    ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));\n"
        "                }",
        "qwen4_ctx_direct_uma_nextn_readback",
    )
    patched_ctx_cpp = vocab_work_dir / "qwen4_llama_context.private.cpp"
    patched_ctx_cpp.write_text(ctx_src_text, encoding="utf-8", newline="\n")
    llama_context_obj = out_dir / "qwen4_api_context.o"
    cc_ctx = [
        *[a for a in cc_vocab if a not in (str(patched_vocab_cpp), str(patched_vocab_obj))],
    ]
    # Strip trailing -c -o left after filtering paths and append include + -c/-o cleanly
    cc_ctx_clean: list[str] = []
    idx_c = 0
    while idx_c < len(cc_vocab):
        if cc_vocab[idx_c] in ("-c", "-o"):
            idx_c += 2
            continue
        cc_ctx_clean.append(cc_vocab[idx_c])
        idx_c += 1
    cc_ctx_clean.extend([
        "-I",
        str(api_overlay),
        "-I",
        str(app_inc),
        "-c",
        str(patched_ctx_cpp),
        "-o",
        str(llama_context_obj),
    ])
    res_ctx = subprocess.run(
        cc_ctx_clean, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=240
    )
    if res_ctx.returncode != 0:
        raise RuntimeError(f"Qwen4 llama-context.cpp compile failed ({res_ctx.returncode}):\n{res_ctx.stderr[-3000:]}")
    orig_ctx_path = Path(
        next(
            v
            for k, v in remap.items()
            if "308f364d82dca861-context.o" in v or "308f364d82dca861-context.o" in k
        )
    )
    miss_ctx = base._defined_external_symbols(nm_exe, orig_ctx_path, env) - base._defined_external_symbols(
        nm_exe, llama_context_obj, env
    )
    if miss_ctx:
        raise RuntimeError(f"Qwen4 llama-context.o missing required symbols: {sorted(miss_ctx)}")

    # 1. Shared Qwen4 route-capture object (auto-detects 40-layer / top-8 / 256-expert geometry).
    capture_cpp = app_inc / "completed_expert_routes.cpp"
    capture_obj = out_dir / "qwen4_api_capture.o"
    cc_cap = base.build_route_capture_compile_command(seb["commands"][1], capture_cpp, capture_obj, app_inc, llama_src)
    cc_cap[1:1] = ["-DQWEN4_NATIVE_TITLE=1"]
    res_cap = subprocess.run(cc_cap, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
    if res_cap.returncode != 0:
        raise RuntimeError(f"Route-capture compile failed ({res_cap.returncode}):\n{res_cap.stderr[-4000:]}")
    orig_cap_path = Path(
        next(v for k, v in remap.items() if "58b802f609c8221b-capture.o" in v or "58b802f609c8221b-capture.o" in k)
    )
    miss_cap = base._defined_external_symbols(nm_exe, orig_cap_path, env) - base._defined_external_symbols(
        nm_exe, capture_obj, env
    )
    if miss_cap:
        raise RuntimeError(f"Route-capture object missing required symbols: {sorted(miss_cap)}")

    # 2. Shared Qwen4 40-layer model_graph.o (LLM_TYPE_35B_A3B, #34461 HC norm, 32-V-head Wave64 GDN, 3-way QKV join).
    p1_model_dir = prov / "P1-model-source-65225"
    p1_providers = json.loads(next(p1_model_dir.glob("canonical-P1-providers*.json")).read_text(encoding="utf-8"))
    p1_post_trunk_src = next((p1_model_dir / "graph").glob("*-qwen4exp.post-trunk.cpp"))
    p1_source_view_json = next((p1_model_dir / "graph").glob("source-view*.json"))
    post_trunk_out = out_dir / "qwen4_api_qwen4exp.post-trunk.cpp"
    post_trunk_out.write_text(
        base.transform_model_graph_multitoken_mtp_turbo(
            base.transform_model_graph_skip_zero_output_head(
                base.transform_model_graph_wave64_gdn_fusion(
                    base.transform_model_graph_zero_copy_decode_views(
                        base.transform_model_graph_qsa_and_decode_pairs(
                            base.transform_model_graph_ple_fusion(
                                base.transform_model_graph_qwen4_geometry_and_hc_norm(
                                    p1_post_trunk_src.read_text(encoding="utf-8")
                                )
                            )
                        )
                    )
                )
            )
        ),
        encoding="utf-8",
        newline="\n",
    )
    mg_vfs = base.rewrite_vfs_overlay(
        json.loads(p1_source_view_json.read_text(encoding="utf-8")),
        app_inc,
        p1_model_dir / "graph",
    )
    for root_entry in mg_vfs.get("roots", []):
        if "qwen4exp.post-trunk.cpp" in root_entry.get("name", ""):
            root_entry["external-contents"] = post_trunk_out.resolve().as_posix()
    mg_vfs_out = out_dir / "model-graph-source-view.overlay.json"
    mg_vfs_out.write_text(json.dumps(mg_vfs, indent=2) + "\n", encoding="utf-8")
    model_graph_obj = out_dir / "qwen4_api_model_graph.o"
    cc_mg = base.build_model_graph_compile_command(
        p1_providers["graph_command"], model_graph_obj, app_inc, api_overlay, mg_vfs_out
    )
    cc_mg[1:1] = ["-DQWEN4_NATIVE_TITLE=1"]
    res_mg = subprocess.run(cc_mg, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
    if res_mg.returncode != 0:
        raise RuntimeError(f"Model graph compile failed ({res_mg.returncode}):\n{res_mg.stderr[-4000:]}")
    orig_mg_path = Path(
        next(v for k, v in remap.items() if "P1-bd7f0537af692d66-model_graph.o" in v or "P1-bd7f0537af692d66-model_graph.o" in k)
    )
    miss_mg = base._defined_external_symbols(nm_exe, orig_mg_path, env) - base._defined_external_symbols(
        nm_exe, model_graph_obj, env
    )
    if miss_mg:
        raise RuntimeError(f"Model graph object missing required symbols: {sorted(miss_mg)}")

    # 3. Shared PS5 gfx1013 Wave64 compute shaders (30 main + 5 fused GDN, all < 32 KiB SQC I-cache).
    shader_loc_path = Path(
        next(
            item["path"]
            for item in ret
            if isinstance(item, dict) and Path(item.get("original_path", "")).name == "shader-locations.o"
        )
    )
    ps5_shader_objs = base.build_ps5_compute_shader_objects(
        workspace, llama_src, app_inc, shader_loc_path, out_dir, env
    )
    base.build_ps5_gdn_fused_spv_header(workspace, app_inc, out_dir, env)

    # 4. Shared Vulkan buffers & UMA 64 MiB stream-read + 16,384 persistent VkDescriptorSet cache object.
    vk_override = next(
        x
        for x in orig_link_rec["bounded_model_source_overrides"]["objects"]
        if x.get("source") == "ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp"
    )
    vk_buf_base = base.reconstruct_completed_upload_vk_buffers_source(
        llama_src,
        ROOT / "patches/native-model-io/0003-ggml-vulkan-buffers.patch",
        vk_override["actual_source"]["sha256"],
    )
    vk_buffers_cpp_out = out_dir / "qwen4_api_vulkan_buffers.private.cpp"
    vk_buffers_cpp_out.write_text(
        base.transform_vk_buffers_uma_stream_read(vk_buf_base),
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "ggml-vulkan-shaders.hpp").write_text("#pragma once\n", encoding="utf-8", newline="\n")
    vk_buffers_obj = out_dir / "qwen4_api_vulkan_buffers.o"
    cc_vk_buf = base.build_vk_buffers_compile_command(
        vk_override["command"], vk_buffers_cpp_out, vk_buffers_obj, app_inc, api_overlay, out_dir
    )
    cc_vk_buf[1:1] = ["-DQWEN4_NATIVE_TITLE=1"]
    res_vk_buf = subprocess.run(
        cc_vk_buf, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180
    )
    if res_vk_buf.returncode != 0:
        raise RuntimeError(f"Vulkan buffers compile failed ({res_vk_buf.returncode}):\n{res_vk_buf.stderr[-4000:]}")
    orig_vk_buf_path = Path(
        next(
            v
            for k, v in remap.items()
            if "c740a85da42629f1-vulkan-completed-upload.o" in v or "c740a85da42629f1-vulkan-completed-upload.o" in k
        )
    )
    miss_vk_buf = base._defined_external_symbols(nm_exe, orig_vk_buf_path, env) - base._defined_external_symbols(
        nm_exe, vk_buffers_obj, env
    )
    if miss_vk_buf:
        raise RuntimeError(f"Vulkan buffers object missing required symbols: {sorted(miss_vk_buf)}")

    # 5. Shared 256-expert single-split 0-ULP decode router + in-place recurrent state llama-graph.o.
    graph_prov = (
        graph_provenance_dir.resolve()
        if graph_provenance_dir
        else (prov.parent.parent / "performance-20261102/G1-current-graph-64020").resolve()
    )
    graph_rec = json.loads((graph_prov / "result.private.json").read_text(encoding="utf-8"))
    graph_src_bytes = (graph_prov / "graph.private.cpp").read_bytes()
    graph_src_sha = hashlib.sha256(graph_src_bytes).hexdigest()
    if graph_src_sha != graph_rec["source"]["sha256"]:
        raise RuntimeError(
            f"Retained llama-graph source SHA-256 mismatch: expected {graph_rec['source']['sha256']}, got {graph_src_sha}"
        )
    llama_graph_cpp_out = out_dir / "qwen4_api_llama_graph.private.cpp"
    llama_graph_cpp_out.write_text(
        base.transform_graph_inplace_recurrent_state_view(
            base.transform_graph_single_split_decode_router(graph_src_bytes.decode("utf-8"))
        ),
        encoding="utf-8",
        newline="\n",
    )
    llama_graph_obj = out_dir / "qwen4_api_graph.o"
    cc_lg = base.build_llama_graph_compile_command(
        graph_rec["command"], llama_graph_cpp_out, llama_graph_obj, app_inc, api_overlay
    )
    cc_lg[1:1] = ["-DQWEN4_NATIVE_TITLE=1"]
    res_lg = subprocess.run(cc_lg, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
    if res_lg.returncode != 0:
        raise RuntimeError(f"Llama graph compile failed ({res_lg.returncode}):\n{res_lg.stderr[-4000:]}")
    orig_lg_path = Path(
        next(v for k, v in remap.items() if "e8152b929e539b9c-graph.o" in v or "e8152b929e539b9c-graph.o" in k)
    )
    miss_lg = base._defined_external_symbols(nm_exe, orig_lg_path, env) - base._defined_external_symbols(
        nm_exe, llama_graph_obj, env
    )
    if miss_lg:
        raise RuntimeError(f"Llama graph object missing required symbols: {sorted(miss_lg)}")

    # 6. Shared pinned PS5-Vulkan-Inference (9c4bcc0e..., cumulative-compute-gl2-cache-fastwait) driver overlay.
    driver_archive_override: Path | None = None
    changed_driver_members: list[str] = []
    if (driver_root is None) != (driver_manifest is None):
        raise ValueError("--driver-root and --driver-manifest must be supplied together")
    if driver_archive is not None and driver_root is not None:
        raise ValueError("--driver-archive cannot be combined with --driver-root/--driver-manifest")
    if driver_archive is not None:
        driver_archive_override = driver_archive.resolve()
        if not driver_archive_override.is_file():
            raise FileNotFoundError(f"Driver archive not found: {driver_archive_override}")
    if driver_root is not None and driver_manifest is not None:
        drv_root = driver_root.resolve()
        selected_drv = validate_driver(drv_root, driver_manifest.resolve(), lock_cfg["ps5_vulkan_inference"])
        orig_cold_tables = Path(
            next(
                v
                for k, v in remap.items()
                if "b427b2134d4e447a-libvulkan-cold-tables.a" in v or "b427b2134d4e447a-libvulkan-cold-tables.a" in k
            )
        )
        platform_obj: Path | None = None
        npr_path = prov / "native-platform.receipt.private.json"
        mesa_src_dir = drv_root / "vendor/PS5_Mesa"
        mesa_bld_dir = drv_root / "build/gpu_probe/radv-ps5-windows"
        if npr_path.is_file() and mesa_src_dir.is_dir() and mesa_bld_dir.is_dir():
            npr = json.loads(npr_path.read_text(encoding="utf-8"))
            plat_cmd_raw = npr.get("compile_command") or npr.get("command")
            if plat_cmd_raw:
                platform_obj = out_dir / "radv_ps5_platform_native.o"
                cc_plat = base.build_native_platform_compile_command(
                    plat_cmd_raw,
                    ROOT / "native/driver/radv_ps5_platform_native.c",
                    platform_obj,
                    ROOT / "native/driver",
                    mesa_src_dir,
                )
                res_plat = subprocess.run(
                    cc_plat,
                    cwd=str(mesa_bld_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    stdin=subprocess.DEVNULL,
                    timeout=180,
                )
                if res_plat.returncode != 0:
                    raise RuntimeError(
                        f"Native platform compile failed ({res_plat.returncode}):\n{res_plat.stderr[-4000:]}"
                    )
        driver_archive_override, changed_driver_members = overlay_cold_tables_archive(
            orig_cold_tables,
            Path(selected_drv["archive_path"]),
            selected_drv["changed_members"],
            llvm_bin / "llvm-ar.exe",
            out_dir,
            native_platform_object=platform_obj,
            env=env,
        )

    # 7. Prepare shared MoE cache base source + VFS overlay.
    cache_prov = (
        cache_provenance_dir.resolve()
        if cache_provenance_dir
        else (prov.parent.parent / "performance-20261102/selected-cache-original-overlay-object-65094").resolve()
    )
    cache_rec = json.loads((cache_prov / "result.private.json").read_text(encoding="utf-8"))
    cache_vfs_rewritten = base.rewrite_vfs_overlay(
        json.loads((cache_prov / "selected-view.private.json").read_text(encoding="utf-8")),
        app_inc,
        cache_prov,
    )
    cache_vfs_out = out_dir / "cache-selected-view.overlay.json"
    cache_vfs_out.write_text(json.dumps(cache_vfs_rewritten, indent=2) + "\n", encoding="utf-8")
    pre_slots_cache_cpp = base.transform_cache_wide_batch_and_hot_prewarm(
        base.transform_cache_zero_submit_moe_sync(
            base.transform_cache_direct_bundle_io(
                base.transform_cache_all_hit_fastpath((cache_prov / "cache.private.cpp").read_text(encoding="utf-8"))
            )
        ),
        max_batch=512,
    )
    orig_cache_path = Path(
        next(v for k, v in remap.items() if "9ff5e9628df23bea-cache.o" in v or "9ff5e9628df23bea-cache.o" in k)
    )
    orig_cache_syms = base._defined_external_symbols(nm_exe, orig_cache_path, env)

    cand_cpp_text = (p1_dir / "candidate-entry.private.cpp").read_text(encoding="utf-8")
    tail_inc_text = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
    objcopy = llvm_bin / "llvm-objcopy.exe"
    native_tool = prov / "ps5-native-tool.exe"
    stub_dir = prov / "import-stubs"

    receipts: list[dict] = []
    for idx, profile_name in enumerate(profiles):
        prof = base.QWEN4_PROFILES[profile_name]
        arm = arm_override or str(prof["arm"])
        slot_cap = int(prof["max_active_slots"])
        slot_stride = int(prof["slot_stride_bytes"])

        entry_cpp = out_dir / f"qwen4_entry_{profile_name}.private.cpp"
        entry_cpp.write_text(
            base.transform_qwen4_candidate_entry(
                cand_cpp_text,
                tail_inc_text,
                profile_name=profile_name,
                arm_name=arm,
                profile_cache_id=locked_profile_cache_id,
            ),
            encoding="utf-8",
            newline="\n",
        )
        entry_obj = out_dir / f"qwen4_entry_{profile_name}.o"
        cc_entry = base.build_compile_command(
            seb["commands"][1], entry_cpp, entry_obj, app_inc, api_overlay, llama_src, vfs_out
        )
        cc_entry[1:1] = ["-DQWEN4_NATIVE_TITLE=1"]
        res_entry = subprocess.run(
            cc_entry, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180
        )
        if res_entry.returncode != 0:
            raise RuntimeError(
                f"Entry compile failed for {profile_name} ({res_entry.returncode}):\n{res_entry.stderr[-4000:]}"
            )

        cache_cpp = out_dir / f"qwen4_cache_{profile_name}.private.cpp"
        cache_cpp.write_text(
            base.transform_cache_multigroup_and_continuous_decode(
                base.transform_cache_expanded_moe_slots(
                    pre_slots_cache_cpp, max_active_slots=slot_cap, min_active_slots=2048
                ),
                max_active_slots=slot_cap,
                min_active_slots=2048,
            ),
            encoding="utf-8",
            newline="\n",
        )
        cache_obj = out_dir / f"qwen4_cache_{profile_name}.o"
        cc_cache = base.build_cache_compile_command(
            cache_rec["command"], cache_cpp, cache_obj, app_inc, api_overlay, cache_vfs_out
        )
        cc_cache[1:1] = ["-DQWEN4_NATIVE_TITLE=1"]
        res_cache = subprocess.run(
            cc_cache, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180
        )
        if res_cache.returncode != 0:
            raise RuntimeError(
                f"MoE cache compile failed for {profile_name} ({res_cache.returncode}):\n{res_cache.stderr[-4000:]}"
            )
        miss_cache = orig_cache_syms - base._defined_external_symbols(nm_exe, cache_obj, env)
        if miss_cache:
            raise RuntimeError(f"MoE cache object missing required symbols ({profile_name}): {sorted(miss_cache)}")

        pie_elf = out_dir / f"qwen4-native-{profile_name}.pie.elf"
        ld = base.build_link_command(
            reb["link_command"],
            entry_obj,
            pie_elf,
            remap,
            owner_obj=owner_object.resolve() if owner_object else qwen4_owner_obj,
            identities_obj=identities_object.resolve() if identities_object else None,
            capture_obj=capture_obj,
            cache_obj=cache_obj,
            model_graph_obj=model_graph_obj,
            driver_archive=driver_archive_override,
            ps5_shader_objects=ps5_shader_objs,
            vk_buffers_obj=vk_buffers_obj,
            llama_graph_obj=llama_graph_obj,
            startup_obj=startup_obj,
            bootstrap_obj=bootstrap_obj,
            shader_session_obj=shader_session_obj,
            shader_assets_obj=shader_assets_obj,
            llama_context_obj=llama_context_obj,
            llama_archive=qwen4_libllama,
        )
        res_ld = subprocess.run(ld, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)
        if res_ld.returncode != 0:
            raise RuntimeError(f"Link failed for {profile_name} ({res_ld.returncode}):\n{res_ld.stderr[-4000:]}")
        pie_raw = pie_elf.read_bytes()
        for req_bytes, req_lbl in (
            (b"qwen4\x00", "qwen4 pre-tokenizer"),
            (b"/app0/qwen4-runtime/entry-b", "qwen4 preinit bootstrap journal path"),
            (b"/app0/qwen4-runtime/shader-storage-", "qwen4 external shader storage path"),
            (b"ps5-qwen4-first-generation-v1", "qwen4 first-generation policy schema"),
            (b"ps5-qwen4-profile-conversion-v1", "qwen4 profile conversion receipt schema"),
            (b"Q4MOER01", "qwen4 MoE residency codec magic"),
            (b"Q4PXSSD1", "qwen4 SSD prefix cache magic"),
        ):
            if req_bytes not in pie_raw:
                raise RuntimeError(f"Linked PIE ELF for {profile_name} missing required {req_lbl}")
        del pie_raw

        drv_geom = audit_linked_storage(pie_elf, orig_link_rec["lossless_driver_tables"])
        if not drv_geom.get("passed"):
            raise RuntimeError(f"Driver table storage audit failed for {profile_name}: {drv_geom}")

        app_elf = out_dir / f"application-{profile_name}.pie.elf"
        eboot_elf = out_dir / f"eboot-{profile_name}.elf"
        eboot_arm_bin = out_dir / f"eboot-{arm}.bin"
        steps = [
            ("strip", [str(objcopy), "--strip-debug", str(pie_elf), str(app_elf)]),
            (
                "convert",
                [str(native_tool), "link", "--in", str(app_elf), "--out", str(eboot_elf)]
                + [x for stub in base.IMPORT_STUBS for x in ("--stub", str(stub_dir / stub))],
            ),
            ("sign", [str(native_tool), "self", "--sign", "--in", str(eboot_elf), "--out", str(eboot_arm_bin)]),
            ("inspect", [str(native_tool), "self", "--inspect", "--file", str(eboot_arm_bin)]),
        ]
        inspect_stdout = ""
        for step_name, cmd in steps:
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
            if res.returncode != 0:
                raise RuntimeError(
                    f"SELF step {step_name} failed for {profile_name} ({res.returncode}):\n{res.stderr[-2000:]}"
                )
            if step_name == "inspect":
                inspect_stdout = res.stdout.strip()

        eboot_bytes = eboot_arm_bin.read_bytes()
        sha256 = hashlib.sha256(eboot_bytes).hexdigest()
        if idx == 0:
            shutil.copy2(eboot_arm_bin, out_dir / "eboot.bin")

        summary = {
            "schema": "ps5-qwen4-openai-api-build-receipt-v1",
            "title_id": app_cfg["title_id"],
            "model_id": app_cfg["model_id"],
            "port": app_cfg["port"],
            "profile": profile_name,
            "arm": arm,
            "profile_cache_id": locked_profile_cache_id,
            "max_active_moe_slots": slot_cap,
            "expert_slot_stride_bytes": slot_stride,
            "bundle_magic": prof["bundle_magic"],
            "moe_residency_magic": "Q4MOER01",
            "ssd_prefix_magic": "Q4PXSSD1",
            "prefix_slot_large_floors_mib": [152, 112, 92, 80],
            "pie_elf_bytes": pie_elf.stat().st_size,
            "eboot_bytes": len(eboot_bytes),
            "eboot_sha256": sha256,
            "eboot_path": str(eboot_arm_bin),
            "self_inspect_ok": bool(inspect_stdout),
            "driver_tables": drv_geom["table_count"],
            "driver_pool_sha256": drv_geom["actual_linked_pool_SHA256"],
            "changed_driver_members": changed_driver_members,
            "PS5_operations": 0,
        }
        (out_dir / f"receipt-{arm}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        receipts.append(summary)

    return receipts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", type=Path, required=True, help="Retained native build provenance directory")
    parser.add_argument("--workspace", type=Path, required=True, help="PS5 toolchain workspace root")
    parser.add_argument("--llama-src", type=Path, required=True, help="Pinned upstream llama.cpp directory")
    parser.add_argument("--out", type=Path, required=True, help="Build output directory outside the Git repository")
    parser.add_argument(
        "--profile",
        choices=("profile_a_q4_0",),
        default="profile_a_q4_0",
        help="Qwen4 precision/cache profile to build (default: profile_a_q4_0)",
    )
    parser.add_argument("--app-include", type=Path, default=ROOT / "native/app", help="native/app header directory")
    parser.add_argument("--cache-provenance", type=Path, default=None, help="Optional cache provenance override")
    parser.add_argument("--graph-provenance", type=Path, default=None, help="Optional llama-graph provenance override")
    parser.add_argument("--driver-root", type=Path, default=None, help="Pinned PS5-Vulkan-Inference checkout root")
    parser.add_argument("--driver-manifest", type=Path, default=None, help="Selected driver manifest.private.json")
    parser.add_argument("--driver-archive", type=Path, default=None, help="Optional pre-overlaid driver archive")
    parser.add_argument("--owner-object", type=Path, default=None, help="Optional override owner.o")
    parser.add_argument("--identities-object", type=Path, default=None, help="Optional override identities.o")
    parser.add_argument("--arm", default=None, help="Optional arm identifier override (single profile only)")
    args = parser.parse_args()

    profiles = [args.profile]
    receipts = build_qwen4_selfs(
        provenance_dir=args.provenance,
        workspace_dir=args.workspace,
        llama_src_dir=args.llama_src,
        out_dir=args.out,
        profiles=profiles,
        app_include_dir=args.app_include,
        cache_provenance_dir=args.cache_provenance,
        graph_provenance_dir=args.graph_provenance,
        driver_root=args.driver_root,
        driver_manifest=args.driver_manifest,
        driver_archive=args.driver_archive,
        owner_object=args.owner_object,
        identities_object=args.identities_object,
        arm_override=args.arm,
    )
    for rec in receipts:
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
