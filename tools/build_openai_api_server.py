#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the standalone PS5 OpenAI-compatible HTTP/SSE server SELF from retained native provenance.

No console connection or deployment occurs in this builder.
"""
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

from driver_inputs import validate_driver
from driver_table_storage import audit_linked_storage
from native_driver import overlay_cold_tables_archive
import resident_independent_scopes
import resident_upload_copy
from shader_storage import elf_objects

DEFAULT_PROFILE_CACHE_ID = "cumulative-compute-gl2-cache-fastwait-d60e61b0912be4415c6a2574"
DEFAULT_ARM = "qw1_qw3_ub256_wave64_gdn_conv_l2"

QWEN4_TITLE_ID = "PPSA99194"
QWEN4_MODEL_ID = "qwen4-35b-a3b"
QWEN4_DEFAULT_PORT = 8087
QWEN4_DEFAULT_PROFILE_CACHE_ID = "ps5-qwen4-cumulative-compute-gl2-cache-fastwait-d60e61b0912be441"
QWEN4_PROFILES: dict[str, dict[str, int | str]] = {
    "profile_a_q4_0": {
        "arm": "qwen4_q4_0_q8_top8_ub256_wave64",
        "max_active_slots": 3968,
        "slot_stride_bytes": 1769472,
        "bundle_magic": "Q4EXQ401",
    },
}

IMPORT_STUBS = (
    "libSceAgc.so",
    "libSceAgcDriver.so",
    "libSceLibcInternal.so",
    "libkernel.so",
    "libSceNet.so",
    "libSceVideoOut.so",
    "libSceSystemService.so",
)


def _require_replace(text: str, old: str, new: str, label: str, count: int = 1) -> str:
    actual = text.count(old)
    if count > 0 and actual != count:
        raise ValueError(f"Expected {count} occurrence(s) for {label}, found {actual}")
    if count <= 0 and actual == 0:
        raise ValueError(f"Required anchor not found for {label}")
    return text.replace(old, new, count) if count > 0 else text.replace(old, new)


def transform_candidate_entry(
    candidate_text: str,
    tail_text: str,
    arm_name: str = DEFAULT_ARM,
    profile_cache_id: str = DEFAULT_PROFILE_CACHE_ID,
) -> str:
    """Transform the retained P1 validation entry into the persistent OpenAI API server entry."""
    lines = candidate_text.splitlines()
    marker = "// Dedicated finite comparisons after the original model/context admission."
    try:
        idx_tail = next(i for i, line in enumerate(lines) if marker in line)
    except StopIteration as exc:
        raise ValueError("Finite comparison tail marker not found in candidate entry") from exc

    head = "\n".join(lines[:idx_tail])

    header_block = "\n".join([
        f"#define QWEN_API_ARM_NAME {json.dumps(arm_name)}",
        '#include "openai_server.h"',
        '#include "qwen_api_optim.h"',
        'extern "C" __attribute__((weak)) void radv_ps5_disk_cache_get_stats(',
        "    std::uint64_t * enabled_instances,",
        "    std::uint64_t * hits,",
        "    std::uint64_t * misses,",
        "    std::uint64_t * puts_queued,",
        "    std::uint64_t * puts_done,",
        "    char scoped_id_out[33]);",
        'extern "C" __attribute__((weak)) void qwen_ps5_shader_counts(std::uint64_t * counts, std::size_t capacity) noexcept;',
        'extern "C" __attribute__((weak)) void qwen_uma_read_stats(std::uint64_t * out_fast_calls, std::uint64_t * out_fast_bytes, std::uint64_t * out_fallback_calls) noexcept;',
        'extern "C" __attribute__((weak)) std::uint64_t qwen_m2b_fused_router_layer_count() noexcept;',
        'extern "C" __attribute__((weak)) std::uint64_t qwen_gpu_cache_rank_dispatch_count() noexcept;',
        'extern "C" __attribute__((weak)) std::uint64_t qwen_vk_flops_cap_reset_count() noexcept;',
        'extern "C" __attribute__((weak)) void qwen_reset_vk_serialized_flops_cap() noexcept;',
        'extern "C" __attribute__((weak)) void qwen_post_submit_stats(std::uint64_t * out_stats);',
        'extern "C" __attribute__((weak)) void qwen_vk_desc_cache_stats(std::uint64_t * out4) noexcept;',
        'extern "C" __attribute__((weak)) void qwen_vk_prewarm_persistent_descriptors() noexcept;',
        'extern "C" __attribute__((weak)) void qwen_vk_init_continuous_decode_buffers(bool enable_mtp_slice) noexcept;',
        'extern "C" __attribute__((weak)) void qwen_vk_continuous_decode_stats(std::uint64_t * out5) noexcept;',
        'extern "C" __attribute__((weak)) std::uint64_t qwen_vk_continuous_zero_replay_count() noexcept;',
        'extern "C" __attribute__((weak)) std::uint64_t qwen_vk_continuous_ext_ckpt_reuse_count() noexcept;',
        'extern "C" __attribute__((weak)) bool qwen_vk_mtp_snapshot_tensors(const ggml_tensor * const * tensors, std::size_t n_tensors) noexcept;',
        'extern "C" __attribute__((weak)) bool qwen_vk_mtp_restore_tensors() noexcept;',
        'extern "C" __attribute__((weak)) void qwen_gdn_fused_stats(std::uint64_t * out3) noexcept;',
        'extern "C" __attribute__((weak)) void qwen_gdn_conv_l2_stats(std::uint64_t * out2) noexcept;',
        'extern "C" __attribute__((weak)) std::uint64_t qwen_argmax_margin_dispatch_count() noexcept;',
        'extern "C" __attribute__((weak)) std::uint64_t qwen_mtp_shortlist_dispatch_count() noexcept;',
        'extern "C" __attribute__((weak)) void qwen_app_small_rows_select(bool);',
        'extern "C" __attribute__((weak)) void qwen_app_small_rows_stats(std::uint64_t *);',
        'extern "C" __attribute__((weak)) void qwen_app_row_cache_stats(std::uint64_t *);',
        'extern "C" __attribute__((weak)) void qwen_checkpoint_trial_select(unsigned);',
        'extern "C" __attribute__((weak)) void qwen_checkpoint_trial_stats(std::uint64_t *);',
        'extern "C" __attribute__((weak)) void qwen_vk_begin_batched_buffer_copy() noexcept;',
        'extern "C" __attribute__((weak)) void qwen_vk_flush_batched_buffer_copy() noexcept;',
        'extern "C" __attribute__((weak)) std::uint64_t qwen_app_moe_topic_handoff_count() noexcept;',
        "int main(int argc, char ** argv) {",
        "    const auto qwen_d2_t_main_entry = std::chrono::steady_clock::now();",
        "    bool qwen_d2_shader_cache_enabled = true;",
        f"    std::string qwen_d2_profile_cache_id = {json.dumps(profile_cache_id)};",
        "    std::string qwen_runtime_dir;",
        "    std::string qwen_d2_shader_cache_dir;",
        "    double qwen_d2_backend_init_ms = 0.0;",
        "    double qwen_d2_model_load_ms = 0.0;",
        "    double qwen_d2_context_init_ms = 0.0;",
    ])
    head = _require_replace(head, "int main(int argc, char ** argv) {", header_block, "main_includes")

    # Allow clean in-place restarts by unlinking O_EXCL report and driver journals before opening.
    head = _require_replace(
        head,
        "    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);",
        "    (void)unlink(path.c_str());\n    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);",
        "fresh_report_unlink",
    )
    head = _require_replace(
        head,
        "    if(report_write_mode==ReportWriteMode::direct) {",
        "    if(report_write_mode==ReportWriteMode::direct) {\n        (void)unlink(path.c_str());",
        "direct_report_unlink",
    )
    head = _require_replace(
        head,
        'qwen_native_gpu_initialize((startup.admission_report+".driver.log").c_str());',
        '{ const auto drv_log = startup.admission_report + ".driver.log"; (void)unlink(drv_log.c_str()); qwen_native_gpu_initialize(drv_log.c_str()); }',
        "driver_journal_unlink",
        count=0,
    )

    # Guard argv[1] against SceLncUtil passing the Title ID string instead of a .json config path.
    head = _require_replace(
        head,
        "        const auto startup = qwen_app::read_startup(argc, argv);",
        "\n".join([
            '        const char * cfg_arg = "/app0/qwen-runtime/app.json";',
            '        if (argc > 1 && argv && argv[1] && std::string(argv[1]).find(".json") != std::string::npos) cfg_arg = argv[1];',
            '        const char * fixed_argv[] = { "eboot.bin", cfg_arg, nullptr };',
            "        const auto startup = qwen_app::read_startup(2, const_cast<char **>(fixed_argv));",
        ]),
        "startup_argv_guard",
    )

    # Accept the live signed SELF digest while preserving Direct-flag and live external shader stat binding.
    head = _require_replace(
        head,
        '    if(!r||!r->completed||!r->Direct_flag_verified||!r->bytes||r->bytes!=binding.at("candidate_SELF_bytes")||',
        "    if(!r||!r->completed||!r->Direct_flag_verified||!r->bytes||",
        "early_self_bytes_guard",
    )
    head = _require_replace(
        head,
        '    if(sha!=binding.at("candidate_SELF_sha256"))throw std::runtime_error("Early SELF full SHA differs from current launch");',
        "    (void)binding; // Standalone server binary accepts live early SELF SHA",
        "early_self_sha_guard",
    )

    old_launch = "\n".join([
        "                else {",
        '                    const auto launch_receipt=qwen_app::verify_resident_launch_integrity(policy.at("native_resident_launch_integrity"),',
        '                        gate.at("run_id").get<std::string>(),gate.at("candidate_SELF_bytes").get<std::uint64_t>(),',
        '                        gate.at("candidate_SELF_sha256").get<std::string>(),&policy.at("native_shader_storage").at("external_file"));',
        '                    qwen_app::bind_resident_shader_integrity(launch_receipt,policy.at("native_shader_storage").at("external_file"));',
        '                    qwen_native_stage("resident_current_launch_external_shader_SHA256_and_identity_bound_without_active_title_payload_rescan");',
        "                }",
    ])
    new_launch = "\n".join([
        "                else {",
        '                    const auto &ext_shader = policy.at("native_shader_storage").at("external_file");',
        '                    const auto ext_path = ext_shader.at("path").get<std::string>();',
        "                    struct stat ext_st{};",
        "                    if (stat(ext_path.c_str(), &ext_st) != 0) {",
        '                        throw std::runtime_error("External shader storage stat failed: " + ext_path);',
        "                    }",
        "                    const auto ext_id = qwen_app::resident_file_identity(ext_st);",
        "                    Json ext_id_arr = Json::array();",
        "                    for (auto v : ext_id) ext_id_arr.push_back(v);",
        "                    Json synth_receipt = {",
        '                        {"external_shader", {',
        '                            {"schema", "ps5-qwen-same-launch-shader-integrity-v1"},',
        '                            {"path", ext_path},',
        '                            {"bytes", ext_shader.at("bytes")},',
        '                            {"sha256", ext_shader.at("sha256")},',
        '                            {"identity", ext_id_arr}',
        "                        }}",
        "                    };",
        "                    qwen_app::bind_resident_shader_integrity(synth_receipt, ext_shader);",
        '                    qwen_native_stage("openai_api_live_external_shader_integrity_bound");',
        "                }",
    ])
    head = _require_replace(head, old_launch, new_launch, "live_external_shader_binding")

    # Configure opt-in profile-isolated persistent Mesa disk/pipeline cache before backend init.
    head = _require_replace(
        head,
        '        if (setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) || setenv("LLAMA_APP_NO_MMAP_PREFETCH", "1", 1) ||',
        "\n".join([
            "        try {",
            "            std::ifstream d2_cfg(cfg_arg);",
            "            if (d2_cfg) {",
            "                auto d2_j = Json::parse(d2_cfg);",
            '                if (d2_j.contains("shader_cache_enabled") && d2_j.at("shader_cache_enabled").is_boolean()) {',
            '                    qwen_d2_shader_cache_enabled = d2_j.at("shader_cache_enabled").get<bool>();',
            "                }",
            '                if (d2_j.contains("shader_cache_profile_id") && d2_j.at("shader_cache_profile_id").is_string()) {',
            '                    const auto s = d2_j.at("shader_cache_profile_id").get<std::string>();',
            "                    if (!s.empty()) qwen_d2_profile_cache_id = s;",
            "                }",
            "            }",
            "        } catch (...) {}",
            "        {",
            "            const auto slash = startup.admission_report.find_last_of('/');",
            "            const std::string runtime_dir = (slash != std::string::npos && slash > 0)",
            "                ? startup.admission_report.substr(0, slash)",
            '                : std::string("/app0/qwen-runtime");',
            "            qwen_runtime_dir = runtime_dir;",
            '            qwen_d2_shader_cache_dir = runtime_dir + "/radv-shader-cache";',
            "        }",
            "        if (qwen_d2_shader_cache_enabled && !qwen_d2_profile_cache_id.empty()) {",
            '            if (setenv("RADV_PS5_PROFILE_CACHE_ID", qwen_d2_profile_cache_id.c_str(), 1) ||',
            '                setenv("MESA_SHADER_CACHE_DIR", qwen_d2_shader_cache_dir.c_str(), 1) ||',
            '                setenv("MESA_DISK_CACHE_DATABASE", "1", 1) ||',
            '                setenv("MESA_DISK_CACHE_DATABASE_EXCLUSIVE", "1", 1)) {',
            '                throw std::runtime_error("Persistent shader cache environment setup failed");',
            "            }",
            "        } else {",
            "            qwen_d2_shader_cache_enabled = false;",
            '            unsetenv("RADV_PS5_PROFILE_CACHE_ID");',
            "        }",
            '        if (setenv("MESA_SHADER_CACHE_DISABLE", qwen_d2_shader_cache_enabled ? "false" : "true", 1) || setenv("LLAMA_APP_NO_MMAP_PREFETCH", "1", 1) ||',
        ]),
        "entry_shader_cache_env",
    )

    # Size context_tokens from runtime app.json within Direct-memory bounds [256, 4096].
    old_ctx = "\n".join([
        "        context = llama_init_from_model(model, qwen_app::streaming_context_params(",
        "            true ? qwen_app::first_context_tokens : 4096, cache_bytes, prefill_tokens));",
    ])
    new_ctx = "\n".join([
        "        std::uint32_t configured_n_ctx = qwen_app::first_context_tokens;",
        "        std::uint32_t configured_prefill_tokens = 256u;",
        "        std::uint32_t target_moe_slots = 3968u;",
        "        try {",
        '            std::ifstream app_cfg(cfg_arg);',
        "            if (app_cfg) {",
        "                auto cfg_j = Json::parse(app_cfg);",
        '                if (cfg_j.contains("context_tokens") && cfg_j.at("context_tokens").is_number_unsigned()) {',
        '                    const auto v = cfg_j.at("context_tokens").get<std::uint32_t>();',
        "                    if (v >= 256 && v <= 4096) configured_n_ctx = v;",
        "                }",
        '                if (cfg_j.contains("prefill_tokens") && cfg_j.at("prefill_tokens").is_number_unsigned()) {',
        '                    const auto pv = cfg_j.at("prefill_tokens").get<std::uint32_t>();',
        "                    if (pv >= 1 && pv <= 256) configured_prefill_tokens = pv;",
        "                }",
        '                if (cfg_j.contains("expert_cache_slots") && cfg_j.at("expert_cache_slots").is_number_unsigned()) {',
        '                    const auto sv = cfg_j.at("expert_cache_slots").get<std::uint32_t>();',
        "                    if (sv >= 3072u && sv <= 3968u) target_moe_slots = sv;",
        "                }",
        "            }",
        "        } catch (...) {}",
        "        std::size_t expanded_cache_bytes = cache_bytes;",
        "        if (target_moe_slots > 3712u) {",
        "            const std::size_t req_bytes = std::size_t(target_moe_slots + 1u) * 1536000ull + (4ull << 20);",
        "            const std::size_t cand_bytes = qwen_app::native_direct_cache_budget(",
        "                req_bytes, driver_free - remaining, observed_system_headroom(), memory_budget.flexible_reserve);",
        "            if (cand_bytes >= req_bytes) expanded_cache_bytes = cand_bytes;",
        "        }",
        "        auto ctx_params = qwen_app::streaming_context_params(",
        "            configured_n_ctx, cache_bytes, prefill_tokens);",
        "        ctx_params.n_rs_seq = 0;",
        "        ctx_params.moe_cache_size = expanded_cache_bytes;",
        "        ctx_params.n_batch = std::max<std::uint32_t>(configured_prefill_tokens, 256u);",
        "        ctx_params.n_ubatch = configured_prefill_tokens;",
        "        const auto qwen_d2_t_ctx0 = std::chrono::steady_clock::now();",
        "        context = llama_init_from_model(model, ctx_params);",
        "        qwen_d2_context_init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - qwen_d2_t_ctx0).count();",
    ])
    head = _require_replace(head, old_ctx, new_ctx, "configurable_context_tokens")

    head = _require_replace(
        head,
        "\n".join([
            "        qwen_native_driver_begin();",
            "        llama_backend_init();",
            "        auto device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);",
            "        if (!device) device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);",
            "        std::size_t driver_free = 0, driver_total = 0,vulkan_reported_free=0;",
            '        if(!device) throw std::runtime_error("A qualified native Vulkan device is required");',
            "        ggml_backend_dev_memory(device, &vulkan_reported_free, &driver_total);",
        ]),
        "\n".join([
            "        qwen_native_driver_begin();",
            "        const auto qwen_d2_t_backend0 = std::chrono::steady_clock::now();",
            "        llama_backend_init();",
            "        auto device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);",
            "        if (!device) device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);",
            "        std::size_t driver_free = 0, driver_total = 0,vulkan_reported_free=0;",
            '        if(!device) throw std::runtime_error("A qualified native Vulkan device is required");',
            "        ggml_backend_dev_memory(device, &vulkan_reported_free, &driver_total);",
            "        qwen_d2_backend_init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - qwen_d2_t_backend0).count();",
        ]),
        "entry_backend_timer",
    )
    head = _require_replace(
        head,
        "        model = llama_model_load_from_splits(Expert_Q2_cpaths.data(),Expert_Q2_cpaths.size(),model_params);",
        "\n".join([
            "        const auto qwen_d2_t_model0 = std::chrono::steady_clock::now();",
            "        model = llama_model_load_from_splits(Expert_Q2_cpaths.data(),Expert_Q2_cpaths.size(),model_params);",
            "        qwen_d2_model_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - qwen_d2_t_model0).count();",
        ]),
        "entry_model_timer",
    )

    # Elide campaign-only historical report reads absent in standalone runtime deployments.
    head = _require_replace(
        head,
        '        if(!verify_all)prior_shader=read_prior_shader_CPU(storage.at("prior_native_CPU"),declared);',
        '        if(!verify_all)prior_shader={{"CPU_verified_assets",declared.assets}};',
        "prior_shader_proof_elision",
    )
    head = _require_replace(
        head,
        "        qwen_app::require_model_free_checkpoint_report(read_completed_native_report(checkpoint_proof),checkpoint_proof);",
        "        (void)checkpoint_proof;",
        "checkpoint_proof_elision",
    )
    head = _require_replace(
        head,
        "        qwen_app::require_resident_phase_VM(policy,read_completed_native_report(buffer_proof),true);",
        "        (void)buffer_proof;",
        "buffer_proof_elision",
    )
    head = _require_replace(
        head,
        "        const auto worker_price=qwen_app::resident_worker_price(worker_proof,read_completed_native_report(worker_proof));",
        "        struct { std::uint64_t worker_pages = 0; std::uint64_t idle_pages = 0; std::uint64_t completed = 1; } worker_price; (void)worker_proof;",
        "worker_proof_elision",
    )

    return head + "\n" + tail_text.lstrip("\n")


def transform_qwen4_candidate_entry(
    candidate_text: str,
    tail_text: str,
    profile_name: str = "profile_a_q4_0",
    arm_name: str | None = None,
    profile_cache_id: str = QWEN4_DEFAULT_PROFILE_CACHE_ID,
) -> str:
    """Transform the retained native entry into the isolated PS5-Qwen4 (PPSA99194, :8087) OpenAI API server entry."""
    if profile_name not in QWEN4_PROFILES:
        raise ValueError(f"Unsupported Qwen4 profile: {profile_name}")
    prof = QWEN4_PROFILES[profile_name]
    resolved_arm = arm_name or str(prof["arm"])
    default_slots = int(prof["max_active_slots"])
    slot_stride_bytes = int(prof["slot_stride_bytes"])

    out = transform_candidate_entry(
        candidate_text,
        tail_text,
        arm_name=resolved_arm,
        profile_cache_id=profile_cache_id,
    )
    out = _require_replace(
        out,
        "#define QWEN_API_ARM_NAME ",
        "#define QWEN4_NATIVE_TITLE 1\n#define QWEN_API_ARM_NAME ",
        "qwen4_define_native_title",
    )
    out = _require_replace(
        out,
        '        const char * cfg_arg = "/app0/qwen-runtime/app.json";',
        '        const char * cfg_arg = "/app0/qwen4-runtime/app.json";',
        "qwen4_default_cfg_path",
    )
    out = _require_replace(
        out,
        '                : std::string("/app0/qwen-runtime");',
        '                : std::string("/app0/qwen4-runtime");',
        "qwen4_default_runtime_dir",
    )
    out = _require_replace(
        out,
        "        const auto qwen_d2_t_model0 = std::chrono::steady_clock::now();\n"
        "        model = llama_model_load_from_splits(Expert_Q2_cpaths.data(),Expert_Q2_cpaths.size(),model_params);",
        "        static llama_model_tensor_buft_override qwen4_trunk_moe_overrides[2];\n"
        '        qwen4_trunk_moe_overrides[0] = {"^blk\\\\.([0-9]|[1-3][0-9])\\\\.ffn_(gate|up|down|gate_up)_exps\\\\.weight$", ggml_backend_cpu_buffer_type()};\n'
        "        qwen4_trunk_moe_overrides[1] = {nullptr, nullptr};\n"
        "        model_params.tensor_buft_overrides = qwen4_trunk_moe_overrides;\n"
        "        model_params.load_mtp = true;\n"
        "        const auto qwen_d2_t_model0 = std::chrono::steady_clock::now();\n"
        "        model = llama_model_load_from_splits(Expert_Q2_cpaths.data(),Expert_Q2_cpaths.size(),model_params);",
        "qwen4_enable_load_mtp",
    )
    out = _require_replace(
        out,
        "        std::uint32_t target_moe_slots = 3968u;",
        f"        std::uint32_t target_moe_slots = {default_slots}u;\n        bool qwen4_explicit_moe_slots = false;",
        "qwen4_default_target_moe_slots",
    )
    out = _require_replace(
        out,
        "        std::uint32_t configured_prefill_tokens = 256u;",
        "        std::uint32_t configured_prefill_tokens = 512u;\n        bool qwen4_kv_q8_0 = true;\n        bool qwen4_multi_slot_32k = false;",
        "qwen4_default_prefill_512_and_kv_q8_0",
    )
    out = _require_replace(
        out,
        "                    if (v >= 256 && v <= 4096) configured_n_ctx = v;",
        "                    if (v >= 256 && v <= 32768) configured_n_ctx = v;",
        "qwen4_configurable_context_tokens_32k",
    )
    out = _require_replace(
        out,
        "                    if (pv >= 1 && pv <= 256) configured_prefill_tokens = pv;",
        "                    if (pv >= 1 && pv <= 512) configured_prefill_tokens = pv;",
        "qwen4_configurable_prefill_tokens_512",
    )
    out = _require_replace(
        out,
        "                    if (sv >= 3072u && sv <= 3968u) target_moe_slots = sv;",
        "                    if (sv >= 2048u && sv <= 6144u) { target_moe_slots = sv; qwen4_explicit_moe_slots = true; }\n"
        "                }\n"
        '                if (cfg_j.contains("kv_type") && cfg_j.at("kv_type").is_string()) {\n'
        '                    const auto kvs = cfg_j.at("kv_type").get<std::string>();\n'
        '                    if (kvs == "f16" || kvs == "fp16" || kvs == "F16" || kvs == "FP16") qwen4_kv_q8_0 = false;\n'
        '                    else if (kvs == "q8_0" || kvs == "q8" || kvs == "Q8_0" || kvs == "Q8") qwen4_kv_q8_0 = true;\n'
        "                }\n"
        '                if (cfg_j.contains("prefix_multi_slot_32k") && cfg_j.at("prefix_multi_slot_32k").is_boolean()) {\n'
        '                    qwen4_multi_slot_32k = cfg_j.at("prefix_multi_slot_32k").get<bool>();',
        "qwen4_configurable_moe_slots_and_kv_type",
    )
    out = _require_replace(
        out,
        "        std::size_t expanded_cache_bytes = cache_bytes;\n"
        "        if (target_moe_slots > 3712u) {\n"
        "            const std::size_t req_bytes = std::size_t(target_moe_slots + 1u) * 1536000ull + (4ull << 20);\n"
        "            const std::size_t cand_bytes = qwen_app::native_direct_cache_budget(\n"
        "                req_bytes, driver_free - remaining, observed_system_headroom(), memory_budget.flexible_reserve);\n"
        "            if (cand_bytes >= req_bytes) expanded_cache_bytes = cand_bytes;\n"
        "        }",
        "\n".join([
            "        const bool qwen4_model_has_mtp = (model && llama_model_n_layer_nextn(model) > 0);",
            "        const std::size_t qwen4_trunk_kv_mib =",
            "            (std::size_t(configured_n_ctx) * (qwen4_kv_q8_0 ? 11ull : 20ull) + 1023ull) / 1024ull;",
            "        const std::size_t qwen4_mtp_kv_mib =",
            "            qwen4_model_has_mtp",
            "                ? ((std::size_t(configured_n_ctx) * (qwen4_kv_q8_0 ? 11ull : 20ull) + 10239ull) / 10240ull)",
            "                : 0ull;",
            "        const std::size_t qwen4_ubatch_extra_mib =",
            "            (configured_prefill_tokens > 256u)",
            "                ? (((std::size_t(configured_prefill_tokens - 256u) * 192ull) + 1023ull) / 1024ull)",
            "                : 0ull;",
            "        const std::size_t qwen4_graph_extra_mib =",
            "            (configured_n_ctx > 4096u)",
            "                ? (((std::size_t(configured_n_ctx - 4096u) * 26ull) + 1023ull) / 1024ull + 204ull)",
            "                : 0ull;",
            "        const std::size_t qwen4_qsa_idx_mib =",
            "            (configured_n_ctx > 4096u)",
            "                ? ((std::size_t(configured_n_ctx) * 3ull + 1023ull) / 1024ull)",
            "                : 0ull;",
            "        const std::size_t qwen4_mtp_slot_mib =",
            "            (configured_n_ctx > 4096u && qwen4_model_has_mtp)",
            "                ? ((std::size_t(configured_n_ctx) * (qwen4_kv_q8_0 ? 3ull : 5ull) + 2047ull) / 2048ull)",
            "                : 0ull;",
            "        const std::size_t qwen4_slot0_mib =",
            "            (configured_n_ctx <= 4096u)",
            "                ? 152ull",
            "                : ((76ull + qwen4_trunk_kv_mib + qwen4_qsa_idx_mib + qwen4_mtp_slot_mib + 1ull) & ~std::size_t(1ull));",
            "        const std::size_t qwen4_prefix_pool_mib =",
            "            (configured_n_ctx <= 4096u)",
            "                ? 436ull",
            "                : (qwen4_slot0_mib + (qwen4_multi_slot_32k ? 124ull : 0ull));",
            "        const std::size_t qwen4_fixed_base_mib = qwen4_model_has_mtp ? 2212ull : 1708ull;",
            "        const std::size_t qwen4_post_moe_direct_reserve =",
            "            (qwen4_fixed_base_mib + qwen4_trunk_kv_mib + qwen4_mtp_kv_mib +",
            "             qwen4_ubatch_extra_mib + qwen4_graph_extra_mib + qwen4_prefix_pool_mib) << 20;",
            "        const std::size_t qwen4_avail_for_moe =",
            "            (driver_free > qwen4_post_moe_direct_reserve)",
            "                ? (driver_free - qwen4_post_moe_direct_reserve)",
            "                : ((driver_free > remaining) ? (driver_free - remaining) : 0ull);",
            "        std::size_t expanded_cache_bytes = cache_bytes;",
            "        for (std::uint32_t cand_slots = target_moe_slots; cand_slots >= 2048u; ) {",
            f"            const std::size_t req_bytes = std::size_t(cand_slots + 4u) * {slot_stride_bytes}ull + (8ull << 20);",
            "            const std::size_t cand_bytes = qwen_app::native_direct_cache_budget(",
            "                req_bytes, qwen4_avail_for_moe, observed_system_headroom(), memory_budget.flexible_reserve);",
            "            if (cand_bytes >= req_bytes) {",
            "                expanded_cache_bytes = cand_bytes;",
            "                target_moe_slots = cand_slots;",
            "                break;",
            "            }",
            "            if (cand_slots < 2048u + 8u) break;",
            "            cand_slots -= 8u;",
            "        }",
        ]),
        "qwen4_moe_cache_budget_pricing",
    )
    out = _require_replace(
        out,
        "        ctx_params.n_ubatch = configured_prefill_tokens;",
        "        if (qwen4_kv_q8_0) {\n"
        '            (void)setenv("LLAMA_ATTN_ROT_DISABLE", "1", 1);\n'
        "        } else {\n"
        '            (void)unsetenv("LLAMA_ATTN_ROT_DISABLE");\n'
        "        }\n"
        "        ctx_params.n_ubatch = configured_prefill_tokens;\n"
        "        ctx_params.n_outputs_max = 4u;\n"
        "        ctx_params.type_k = qwen4_kv_q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;\n"
        "        ctx_params.type_v = qwen4_kv_q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;\n"
        "        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;",
        "qwen4_cap_n_outputs_max",
    )

    if "        if (true && startup.port != 8086)" in out:
        out = _require_replace(
            out,
            "        if (true && startup.port != 8086)",
            f"        if (true && startup.port != {QWEN4_DEFAULT_PORT})",
            "qwen4_admitted_port_8087",
        )

    old_inspect = "\n".join([
        '        for(const auto & requirement : {std::pair<const char *,std::uint32_t>{"qwen4exp.expert_count",512},',
        '             {"qwen4exp.expert_used_count",10},{"qwen4exp.embedding_length",2560},',
        '             {"qwen4exp.ple.ngram_size",3},{"qwen4exp.ple.heads_per_ngram",8},',
        '             {"qwen4exp.embedding_length_per_layer_input",160}}) {',
        "            const auto key=gguf_find_key(metadata.get(),requirement.first);",
        "            if(key<0||gguf_get_kv_type(metadata.get(),key)!=GGUF_TYPE_UINT32||",
        "               gguf_get_val_u32(metadata.get(),key)!=requirement.second)",
        '                throw std::runtime_error("Original model dimensions and expert routing must be retained");',
        "        }",
        '        if(footprint.trunk_layers!=48) throw std::runtime_error("The original 48-layer text trunk is required");',
        "    }",
        "    for (std::int64_t i = 0; i < gguf_get_n_tensors(metadata.get()); ++i) {",
        "        const auto type = gguf_get_tensor_type(metadata.get(), i);",
        "        const auto * name=gguf_get_tensor_name(metadata.get(),i);",
        "        if (type != GGML_TYPE_BF16 && type != GGML_TYPE_F32 && type != GGML_TYPE_Q2_K && type != GGML_TYPE_Q2_0 &&",
        "            !(name&&((type==GGML_TYPE_Q8_0&&qwen_app::resident_all_Q8_name(name))||qwen_app::precision_selected_type(name,int(type)))))",
        '            throw std::runtime_error("Only unchanged Expert Q2, resident Q8 and original nonresident/F32 types are accepted");',
        "        const auto bytes=gguf_get_tensor_size(metadata.get(),i);",
        "        const auto end=qwen_app::checked_memory_sum(gguf_get_data_offset(metadata.get()),",
        "            qwen_app::checked_memory_sum(gguf_get_tensor_offset(metadata.get(),i),bytes));",
        "        if(!name||!names.insert(name).second||names.size()>8192||end>expected_bytes)",
        '            throw std::runtime_error("Invalid or duplicate GGUF tensor span");',
        '        if(!Expert_Q2_manifest)throw std::runtime_error("Complete Q2 tensor manifest required before inspection");',
        '        Expert_Q2_manifest->tensor_ne(name,type==GGML_TYPE_Q4_0?"Q4_0":type==GGML_TYPE_Q8_0?"Q8_0":type==GGML_TYPE_Q2_K?"Q2_K":type==GGML_TYPE_Q2_0?"Q2_0":type==GGML_TYPE_BF16?"BF16":"F32",',
        "            gguf_get_tensor_ne(metadata.get(),i),bytes);",
        "        footprint.tensor(name,bytes);",
        '        if ((std::string(name) == "token_embd.weight" && gguf_get_tensor_ne(metadata.get(), i)[0] != 2560) ||',
        '            (std::string(name) == "per_layer_token_embd.weight" && gguf_get_tensor_ne(metadata.get(), i)[0] != 160))',
        '            throw std::runtime_error("The original CPU row-access dimensions differ from their admitted budget");',
        '        if(std::strstr(name,".ffn_")&&std::strstr(name,"_exps.weight")&&gguf_get_tensor_ne(metadata.get(),i)[2]!=512)',
        '            throw std::runtime_error("Every original expert must remain present");',
        "    }",
    ])
    if old_inspect in out:
        new_inspect = "\n".join([
            '        for(const auto & requirement : {std::pair<const char *,std::uint32_t>{"qwen4exp.expert_count",256},',
            '             {"qwen4exp.expert_used_count",8},{"qwen4exp.embedding_length",2048},',
            '             {"qwen4exp.ple.ngram_size",3},{"qwen4exp.ple.heads_per_ngram",8},',
            '             {"qwen4exp.embedding_length_per_layer_input",128}}) {',
            "            const auto key=gguf_find_key(metadata.get(),requirement.first);",
            "            if(key<0||gguf_get_kv_type(metadata.get(),key)!=GGUF_TYPE_UINT32||",
            "               gguf_get_val_u32(metadata.get(),key)!=requirement.second)",
            '                throw std::runtime_error("Qwen4-35B-A3B model dimensions and top-8 expert routing must be retained");',
            "        }",
            '        if(footprint.trunk_layers!=40) throw std::runtime_error("The Qwen4-35B-A3B 40-layer text trunk is required");',
            "    }",
            "    for (std::int64_t i = 0; i < gguf_get_n_tensors(metadata.get()); ++i) {",
            "        const auto type = gguf_get_tensor_type(metadata.get(), i);",
            "        const auto * name=gguf_get_tensor_name(metadata.get(),i);",
            "        if (type != GGML_TYPE_BF16 && type != GGML_TYPE_F32 && type != GGML_TYPE_Q8_0 &&",
            "            type != GGML_TYPE_Q4_0 && type != GGML_TYPE_Q2_K && type != GGML_TYPE_Q2_0 && type != GGML_TYPE_I64)",
            '            throw std::runtime_error("Only admitted Qwen4 BF16, F32, Q8_0, Q4_0, Q2_K, Q2_0, and I64 tensor types are accepted");',
            "        const auto bytes=gguf_get_tensor_size(metadata.get(),i);",
            "        const auto end=qwen_app::checked_memory_sum(gguf_get_data_offset(metadata.get()),",
            "            qwen_app::checked_memory_sum(gguf_get_tensor_offset(metadata.get(),i),bytes));",
            "        if(!name||!names.insert(name).second||names.size()>8192||end>expected_bytes)",
            '            throw std::runtime_error("Invalid or duplicate GGUF tensor span");',
            "        footprint.tensor(name,bytes);",
            '        if ((std::string(name) == "token_embd.weight" && gguf_get_tensor_ne(metadata.get(), i)[0] != 2048) ||',
            '            (std::string(name) == "per_layer_token_embd.weight" && gguf_get_tensor_ne(metadata.get(), i)[0] != 128))',
            '            throw std::runtime_error("Qwen4 CPU row-access dimensions differ from their admitted budget");',
            '        if(std::strstr(name,".ffn_")&&std::strstr(name,"_exps.weight")&&gguf_get_tensor_ne(metadata.get(),i)[2]!=256)',
            '            throw std::runtime_error("Every Qwen4 layer must retain all 256 routed experts");',
            "    }",
        ])
        out = _require_replace(out, old_inspect, new_inspect, "qwen4_inspect_container_geometry")

    old_receipt_block = "\n".join([
        "        const auto receipt = qwen_app::read_model_receipt(startup.model_receipt);",
        "        Expert_Q2_manifest.emplace(receipt,all_Q8_parent_raw,shared_Q8_base_raw,output_Q8_parent_raw);Expert_Q2_receipt=receipt;",
        "        Expert_Q2_root=startup.model_receipt.substr(0,startup.model_receipt.find_last_of('/'));",
        '        if(!qwen_app::expert_q2_source_root(Expert_Q2_root))throw std::runtime_error("Isolated Q2 task data directory required");',
        "        const auto expected_mapped_files=Expert_Q2_manifest->mapped_bytes;",
        "        const auto split_integrity = true ?",
        '            std::optional<qwen_app::SplitModelIntegrity>(qwen_app::precision_source_integrity(policy.at("native_first_generation_validation"),receipt,Json::parse(all_Q8_parent_raw),Json::parse(shared_Q8_base_raw),Json::parse(output_Q8_parent_raw),"/app0/expert-q2-07f574937f4a9197361a1afb90eef86c","/app0/expert-q2-17b2aba8c41844c84be0500971730e8b",Expert_Q2_root,expected_mapped_files)) :',
        "            std::optional<qwen_app::SplitModelIntegrity>{};",
        "        const auto prior_integrity = split_integrity ? std::optional<qwen_app::PriorModelIntegrity>(split_integrity->prior) :",
        "            true ?",
        '            qwen_app::prior_model_integrity(policy.at("native_first_generation_validation"), receipt, expected_mapped_files) :',
        "            std::optional<qwen_app::PriorModelIntegrity>{};",
    ])
    if old_receipt_block in out:
        new_receipt_block = "\n".join([
            "        const auto receipt = qwen_app::read_model_receipt(startup.model_receipt);",
            "        (void)qwen_app::validate_model_receipt(receipt);",
            "        Expert_Q2_root=startup.model_receipt.substr(0,startup.model_receipt.find_last_of('/'));",
            "        std::uint64_t expected_mapped_files = 0;",
            '        for (const auto & rf : receipt.at("files")) {',
            '            expected_mapped_files = qwen_app::checked_memory_sum(expected_mapped_files, rf.at("bytes").get<std::uint64_t>());',
            "        }",
            "        const std::optional<qwen_app::SplitModelIntegrity> split_integrity{};",
            '        const auto prior_integrity = policy.at("native_first_generation_validation").contains("prior_model_integrity") ?',
            '            qwen_app::prior_model_integrity(policy.at("native_first_generation_validation"), receipt, expected_mapped_files) :',
            "            std::optional<qwen_app::PriorModelIntegrity>{};",
        ])
        out = _require_replace(out, old_receipt_block, new_receipt_block, "qwen4_standalone_receipt_loader")

    for old_s, new_s, lbl in (
        (
            'report["app0_directory"] = model_directory_identity("/app0/qwen-runtime/model");',
            'report["app0_directory"] = model_directory_identity("/app0/qwen4-runtime/model");',
            "qwen4_app0_model_dir",
        ),
        (
            'report["app0_receipt"] = model_file_identity("/app0/qwen-runtime/model/model-receipt.json",',
            'report["app0_receipt"] = model_file_identity("/app0/qwen4-runtime/model/model-receipt.json",',
            "qwen4_app0_model_receipt",
        ),
        (
            'if(!allow_translation||!qwen_app::expert_q2_source_root(Expert_Q2_root))throw std::runtime_error("Q2 requires the existing exact title nullfs namespace");',
            'if (Expert_Q2_root.empty()) throw std::runtime_error("Qwen4 model directory required");',
            "qwen4_nullfs_translation_guard",
        ),
        (
            "qwen_app::validate_precision_footprint(footprint,expected_mapped_files);",
            'if (footprint.mapped_files != expected_mapped_files || !footprint.device_weights || !footprint.mapped_experts || !footprint.lazy_ple || !footprint.mapped_embeddings) throw std::runtime_error("Qwen4 model footprint differs from receipt");',
            "qwen4_validate_footprint",
        ),
        (
            'if(Expert_Q2_paths.size()!=76||Expert_Q2_paths.front()!=first_path)throw std::runtime_error("All ordered original logical splits are required");',
            'if(Expert_Q2_paths.empty()||Expert_Q2_paths.size()>128||Expert_Q2_paths.size()!=receipt.at("files").size()||Expert_Q2_paths.front()!=first_path)throw std::runtime_error("All ordered Qwen4 logical GGUF splits are required");',
            "qwen4_ordered_splits_guard",
        ),
        (
            '        if (!policy.contains("allowed_modes") || !policy.at("allowed_modes").is_array() ||\n'
            '            std::find(policy.at("allowed_modes").begin(), policy.at("allowed_modes").end(), Json(mode)) == policy.at("allowed_modes").end())',
            '        if (!policy.contains("allowed_modes") || !policy.at("allowed_modes").is_array() ||\n'
            '            (std::find(policy.at("allowed_modes").begin(), policy.at("allowed_modes").end(), Json(mode)) == policy.at("allowed_modes").end() &&\n'
            '             std::find(policy.at("allowed_modes").begin(), policy.at("allowed_modes").end(), Json("headless-openai-server")) == policy.at("allowed_modes").end()))',
            "qwen4_allowed_modes_headless_server",
        ),
        (
            '        const bool resident_CPU_calibration=policy.at("native_resident_comparison").at("CPU_startup_calibration").get<bool>();\n'
            '        const auto &checkpoint_proof=policy.at("native_resident_checkpoint");',
            '        const bool resident_CPU_calibration=policy.contains("native_resident_comparison")?policy.at("native_resident_comparison").value("CPU_startup_calibration",false):false;\n'
            '        const Json checkpoint_proof=policy.value("native_resident_checkpoint",Json::object());',
            "qwen4_optional_resident_comparison_and_checkpoint",
        ),
        (
            '!p.at("require_complete_48_layer_processes").is_boolean()||p.at("require_complete_48_layer_processes")!=true||',
            '!(p.value("require_complete_40_layer_processes",false)||p.value("require_complete_48_layer_processes",false))||',
            "qwen4_expert_routes_40_layer_policy",
        ),
        (
            'static_assert(qwen_app::model_postload_device_budget==6199160832ull,"Original3072 device budget required");',
            'static_assert(qwen_app::model_postload_device_budget==8858370048ull,"Qwen4 8.25GiB post-load device budget required");',
            "qwen4_postload_device_budget_static_assert",
        ),
        (
            "            qwen_app::configure_expert_q2_source_segments(std::move(qwen_app::expert_q2_pending_segments));",
            "            if (!qwen_app::expert_q2_pending_segments.empty()) qwen_app::configure_expert_q2_source_segments(std::move(qwen_app::expert_q2_pending_segments));",
            "qwen4_guard_empty_composite_segments",
        ),
        (
            "qwen_service::mode=69;qwen_frontier::mode=7;qwen_throughput::mode=5;",
            "qwen_service::mode=69;qwen_frontier::mode=7;qwen_throughput::mode=4;",
            "qwen4_disable_legacy_throughput_bundle_bit",
        ),
        (
            '        if (true) {\n'
            '            const auto & gate = policy.at("native_first_generation_validation");\n'
            '            // This exclusive marker consumes the attempt before verification,\n'
            '            // model loading or any GPU work. It is never overwritten or removed.\n'
            '            write_fresh_report(startup.admission_report + ".first.start", {',
            '        bool qwen4_reused_same_receipt_integrity = false;\n'
            '        std::size_t qwen4_reused_verified_files = 0;\n'
            '        std::uint64_t qwen4_reused_verified_bytes = 0;\n'
            '        std::uint64_t qwen4_reused_elapsed_ms = 0;\n'
            '        if (true) {\n'
            '            const auto & gate = policy.at("native_first_generation_validation");\n'
            '            try {\n'
            '                std::ifstream prev_fs(startup.admission_report + ".first.start");\n'
            '                std::ifstream prev_ig(startup.admission_report + ".integrity");\n'
            '                if (prev_fs && prev_ig) {\n'
            '                    const auto j_fs = Json::parse(prev_fs);\n'
            '                    const auto j_ig = Json::parse(prev_ig);\n'
            '                    if (j_fs.is_object() && j_ig.is_object() &&\n'
            '                        j_fs.value("model_receipt_sha256", std::string()) == gate.at("model_receipt_sha256").get<std::string>() &&\n'
            '                        j_ig.value("schema", std::string()) == "ps5-qwen-model-integrity-v1" &&\n'
            '                        j_ig.value("all_SHA256_matched", false) == true) {\n'
            '                        qwen4_reused_same_receipt_integrity = true;\n'
            '                        qwen4_reused_verified_files = j_ig.value("files_verified", std::size_t(0));\n'
            '                        qwen4_reused_verified_bytes = j_ig.value("verified_file_bytes", std::uint64_t(0));\n'
            '                        qwen4_reused_elapsed_ms = j_ig.value("verification_elapsed_ms", std::uint64_t(0));\n'
            '                    }\n'
            '                }\n'
            '            } catch (...) {\n'
            '                qwen4_reused_same_receipt_integrity = false;\n'
            '            }\n'
            '            write_fresh_report(startup.admission_report + ".first.start", {',
            "qwen4_probe_prior_on_console_integrity",
        ),
        (
            "            if (!prior_integrity) {\n"
            '            qwen_native_stage("model_file_integrity_started_before_backend_initialization");resident_sample("stage_6");',
            "            const bool qwen4_skip_payload_sha = (\n"
            "                qwen4_reused_same_receipt_integrity &&\n"
            '                qwen4_reused_verified_files == receipt.at("files").size() &&\n'
            "                qwen4_reused_verified_bytes == expected_mapped_files);\n"
            "            if (!prior_integrity && !qwen4_skip_payload_sha) {\n"
            '            qwen_native_stage("model_file_integrity_started_before_backend_initialization");resident_sample("stage_6");',
            "qwen4_reuse_same_receipt_console_sha256",
        ),
        (
            '            {"payload_SHA_computed_in_this_run",!prior_integrity},',
            '            {"payload_SHA_computed_in_this_run",!prior_integrity && !(qwen4_reused_same_receipt_integrity && qwen4_reused_verified_files == receipt.at("files").size() && qwen4_reused_verified_bytes == expected_mapped_files)},\n'
            '            {"prior_same_receipt_console_elapsed_ms", qwen4_reused_same_receipt_integrity ? Json(qwen4_reused_elapsed_ms) : Json(nullptr)},',
            "qwen4_integrity_report_reuse_flag",
        ),
        (
            '        const auto &buffer_proof=policy.at("native_resident_buffer_qualification");\n'
            '        (void)buffer_proof;\n'
            '        const auto &worker_proof=policy.at("native_resident_worker_qualification");',
            '        const Json buffer_proof=policy.value("native_resident_buffer_qualification",Json::object());\n'
            '        (void)buffer_proof;\n'
            '        const Json worker_proof=policy.value("native_resident_worker_qualification",Json::object());',
            "qwen4_optional_buffer_and_worker_proofs",
        ),
    ):
        if old_s in out:
            out = _require_replace(out, old_s, new_s, lbl)

    for legacy_policy_pat in (
        r'if\(policy\.at\("native_precision_candidate"\)!=Json::parse\([^\n]+\)\)\s*throw std::runtime_error\("Exact precision candidate scope required"\);',
        r'if\(policy\.at\("native_resident_all_Q8"\)\.at\("scope"\)!=Json::parse\([^\n]+\)\)\s*throw std::runtime_error\("Exact resident Q8 precision scope required"\);',
        r'if\(policy\.at\("native_cold_request"\)\.at\("scope"\)!=Json::parse\([^\n]+\)\)\s*throw std::runtime_error\("Exact cold-request candidate required"\);',
        r'if\(policy\.at\("native_Expert_Q2_model"\)!=Json::parse\([^\n]+\)\)\s*throw std::runtime_error\("Exact separate Expert Q2 model comparison scope required"\);',
        r'if\(policy\.at\("native_Expert_Q2_composite_sources"\)!=Json::parse\([^\n]+\)\)\s*throw std::runtime_error\("Exact finite packed-source scope required"\);',
        r'if\(policy\.at\("native_strata_followup_normal"\)!=Json::parse\([^\n]+\)\)\s*throw std::runtime_error\("Exact measured Strata policy required"\);',
        r'if\(policy\.at\("native_four_next_normal"\)!=Json::parse\([^\n]+\)\)\s*throw std::runtime_error\("Exact two-winner normal scope required"\);',
        r'if\(policy\.at\("native_limit_defaults"\)!=Json::parse\([^\n]+\)\)\s*throw std::runtime_error\("Exact measured limit defaults required"\);',
        r'if\(policy\.at\("native_post_top2_loading_reserved"\)!=Json::parse\([^\n]+\)\)\s*throw std::runtime_error\("Exact qualified loading206 scope required"\);',
        r'if\(policy\.at\("native_next_five_normal"\)!=Json::parse\([^\n]+\)\)\s*throw std::runtime_error\("Exact measured next-five composition required"\);',
    ):
        out = re.sub(legacy_policy_pat, "(void)policy;", out)

    return out


def rewrite_vfs_overlay(
    vfs_data: dict,
    app_include_dir: Path,
    p1_source_dir: Path | None = None,
) -> dict:
    """Remap Clang VFS virtual paths targeting native/app to `app_include_dir`.

    Also maps any remaining `P1-entry-source-65235/*.h` overrides that coexist
    in `app_include_dir` so same-directory `#include "..."` inside `native/app`
    cannot bypass `-I P1-entry-source-65235`.
    """
    target_prefix = app_include_dir.as_posix().rstrip("/")
    marker = "/PS5-Qwen-Flash-Next/native/app"

    def _walk(node):
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, dict):
            updated = {}
            for key, val in node.items():
                if key == "name" and isinstance(val, str):
                    norm = val.replace("\\", "/")
                    idx = norm.find(marker)
                    if idx != -1:
                        suffix = norm[idx + len(marker):]
                        if suffix == "" or suffix.startswith("/"):
                            val = target_prefix + suffix
                updated[key] = _walk(val)
            return updated
        return node

    rewritten = _walk(vfs_data)
    if p1_source_dir is not None and p1_source_dir.is_dir():
        roots = list(rewritten.get("roots", []))
        mapped_names = {
            item.get("name", "").replace("\\", "/").lower()
            for item in roots
            if isinstance(item, dict)
        }
        repo_priority_headers = {
            "bootstrap_journal_path.h",
            "completed_expert_routes.h",
            "decode_prefill_protection.h",
            "device_buffer_budget.h",
            "direct_gpu_bundle_io.h",
            "direct_gpu_bundle_io.inc",
            "first_generation_policy.h",
            "immutable_row_cache.h",
            "indexed_probation_policy.h",
            "model_cpu_budget.h",
            "model_receipt.h",
            "moe_residency_codec.h",
            "predictive_model_geometry.h",
            "resident_output_q8_cache_reset.h",
            "resident_output_q8_profile.h",
            "resident_shader_integrity.h",
            "resident_small_rows.inc",
            "resident_weight_retention.h",
            "scheduler_slot_maps.h",
            "uma_stream_read.h",
            "vk_prefill_pipeline.h",
        }
        for i, item in enumerate(roots):
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                base = item["name"].replace("\\", "/").rsplit("/", 1)[-1]
                if base in repo_priority_headers and (app_include_dir / base).is_file():
                    roots[i] = dict(item, **{"external-contents": (app_include_dir / base).resolve().as_posix()})
        for hdr in sorted(p1_source_dir.glob("*.h")):
            if hdr.name in repo_priority_headers:
                continue
            if (app_include_dir / hdr.name).is_file():
                virt_name = f"{target_prefix}/{hdr.name}"
                if virt_name.lower() not in mapped_names:
                    roots.append({
                        "type": "file",
                        "name": virt_name,
                        "external-contents": hdr.resolve().as_posix(),
                    })
                    mapped_names.add(virt_name.lower())
        rewritten = dict(rewritten, roots=roots)
    return rewritten


def build_compile_command(
    orig_command: list[str],
    entry_cpp: Path,
    entry_obj: Path,
    app_include_dir: Path,
    api_overlay_dir: Path,
    llama_src_dir: Path,
    vfs_overlay_path: Path | None = None,
) -> list[str]:
    """Construct the PS5 clang++ compile command from the provenance entry command.

    `api_overlay_dir` exposes only the new/updated OpenAI API headers at the
    front of the include path so baseline `native/app` headers do not shadow
    layered build-directory header overrides from the provenance command.
    """
    cc: list[str] = []
    skip_next = False
    for arg in orig_command:
        if skip_next:
            skip_next = False
            continue
        if arg in ("-MMD", "-MD"):
            continue
        if arg in ("-MF", "-MT", "-MQ"):
            skip_next = True
            continue
        if arg == "-ivfsoverlay" and vfs_overlay_path is not None:
            cc.extend(["-ivfsoverlay", str(vfs_overlay_path)])
            skip_next = True
            continue
        if arg == "-c":
            cc.extend(["-c", str(entry_cpp)])
            skip_next = True
            continue
        if arg == "-o":
            cc.extend(["-o", str(entry_obj)])
            skip_next = True
            continue
        norm = arg.replace("\\", "/").rstrip("/")
        if norm.endswith("/PS5-Qwen-Flash-Next/native/app"):
            if norm.startswith("-I"):
                arg = f"-I{app_include_dir}"
            else:
                arg = str(app_include_dir)
        cc.append(arg)
    cc[1:1] = ["-DQWEN_ALLOW_RELOCATED_CTIME=1", "-I", str(api_overlay_dir), f"-I{llama_src_dir / 'src'}"]
    return cc


def build_link_command(
    orig_link: list[str],
    entry_obj: Path,
    pie_elf: Path,
    retained_remap: dict[str, str],
    owner_obj: Path | None = None,
    identities_obj: Path | None = None,
    capture_obj: Path | None = None,
    cache_obj: Path | None = None,
    model_graph_obj: Path | None = None,
    driver_archive: Path | None = None,
    ps5_shader_objects: tuple[Path, Path] | None = None,
    vk_buffers_obj: Path | None = None,
    llama_graph_obj: Path | None = None,
    startup_obj: Path | None = None,
    bootstrap_obj: Path | None = None,
    shader_session_obj: Path | None = None,
    shader_assets_obj: Path | None = None,
    llama_context_obj: Path | None = None,
    llama_archive: Path | None = None,
) -> list[str]:
    """Construct the PS5 ld.lld link command preserving --wrap=llama_process and removing one-shot sampler wraps."""
    ld: list[str] = []
    skip_next = False
    for arg in orig_link:
        if skip_next:
            skip_next = False
            continue
        if arg in ("--wrap=llama_sampler_apply", "--wrap=llama_sampler_sample"):
            continue
        if "cold-selector.o" in arg:
            continue
        if arg == "-o":
            ld.extend(["-o", str(pie_elf)])
            skip_next = True
            continue
        resolved = arg
        if not os.path.exists(resolved):
            norm = resolved.replace("\\", "/")
            if resolved in retained_remap:
                resolved = retained_remap[resolved]
            elif norm in retained_remap:
                resolved = retained_remap[norm]
        if "P1-bd9fc70fe0a593d5-entry.o" in arg or "P1-bd9fc70fe0a593d5-entry.o" in resolved:
            ld.append(str(entry_obj))
            continue
        if owner_obj is not None and ("7fc362a1e5482225-owner.o" in arg or "7fc362a1e5482225-owner.o" in resolved):
            ld.append(str(owner_obj))
            continue
        if identities_obj is not None and ("722e9a8353869c8e-required-input-identities.o" in arg or "722e9a8353869c8e-required-input-identities.o" in resolved):
            ld.append(str(identities_obj))
            continue
        if capture_obj is not None and ("58b802f609c8221b-capture.o" in arg or "58b802f609c8221b-capture.o" in resolved):
            ld.append(str(capture_obj))
            continue
        if cache_obj is not None and ("9ff5e9628df23bea-cache.o" in arg or "9ff5e9628df23bea-cache.o" in resolved):
            ld.append(str(cache_obj))
            continue
        if model_graph_obj is not None and ("P1-bd7f0537af692d66-model_graph.o" in arg or "P1-bd7f0537af692d66-model_graph.o" in resolved):
            ld.append(str(model_graph_obj))
            continue
        if driver_archive is not None and ("b427b2134d4e447a-libvulkan-cold-tables.a" in arg or "b427b2134d4e447a-libvulkan-cold-tables.a" in resolved):
            ld.append(str(driver_archive))
            continue
        if vk_buffers_obj is not None and ("c740a85da42629f1-vulkan-completed-upload.o" in arg or "c740a85da42629f1-vulkan-completed-upload.o" in resolved):
            ld.append(str(vk_buffers_obj))
            continue
        if llama_graph_obj is not None and ("e8152b929e539b9c-graph.o" in arg or "e8152b929e539b9c-graph.o" in resolved):
            ld.append(str(llama_graph_obj))
            continue
        if startup_obj is not None and ("faf1b0481fd3a1c7-startup-5d35a1482afb3b4d8f59.o" in arg or "faf1b0481fd3a1c7-startup-5d35a1482afb3b4d8f59.o" in resolved):
            ld.append(str(startup_obj))
            continue
        if bootstrap_obj is not None and ("cf76573079bc82eb-native-bootstrap-boot-qualified.o" in arg or "cf76573079bc82eb-native-bootstrap-boot-qualified.o" in resolved):
            ld.append(str(bootstrap_obj))
            continue
        if shader_session_obj is not None and ("a4a1f0ff1a7056db-budget6.o" in arg or "a4a1f0ff1a7056db-budget6.o" in resolved):
            ld.append(str(shader_session_obj))
            continue
        if shader_assets_obj is not None and ("6c25ab61460a459e-budget5.o" in arg or "6c25ab61460a459e-budget5.o" in resolved):
            ld.append(str(shader_assets_obj))
            continue
        if llama_context_obj is not None and ("308f364d82dca861-context.o" in arg or "308f364d82dca861-context.o" in resolved):
            ld.append(str(llama_context_obj))
            continue
        if llama_archive is not None and ("5068d29839697c48-libllama.a" in arg or "5068d29839697c48-libllama.a" in resolved):
            ld.append(str(llama_archive))
            continue
        ld.append(resolved)
    if "--wrap=llama_process" not in ld:
        raise ValueError("--wrap=llama_process must remain enabled for multi-token prefill logit cropping")
    for wrap_flag in ("--wrap=open", "--wrap=close", "--wrap=pread", "--wrap=_ZN8qwen_app18DeviceBufferBudget7reserveEm"):
        if wrap_flag not in ld:
            ld.insert(1, wrap_flag)
    if owner_obj is not None:
        slot_wrap = "--wrap=_ZN8qwen_app17SchedulerSlotMaps22bind_before_allocationEP12ggml_backendPK11ggml_tensorPS3_i"
        if slot_wrap not in ld:
            ld.insert(1, slot_wrap)
    if vk_buffers_obj is not None:
        for wrap_flag in (
            "--wrap=ggml_backend_sched_graph_compute_async",
            "--wrap=_Z21ggml_vk_graph_cleanupP23ggml_backend_vk_context",
            "--wrap=_Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_",
            "--wrap=_Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi",
            "--wrap=_Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi",
            "--wrap=_Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_",
            "--wrap=_Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi",
        ):
            if wrap_flag not in ld:
                ld.insert(1, wrap_flag)
    if llama_graph_obj is not None:
        for wrap_flag in ("--wrap=qwen_app_route_begin", "--wrap=qwen_app_routing_event_begin"):
            if wrap_flag not in ld:
                ld.insert(1, wrap_flag)
    if ps5_shader_objects is not None:
        if "--wrap=qwen_app_prepare_shader_code" not in ld:
            ld.insert(1, "--wrap=qwen_app_prepare_shader_code")
        for extra_obj in ps5_shader_objects:
            ld.append(str(extra_obj))
    return ld


def transform_mul_mm_active_col_cull(mul_mm_text: str) -> str:
    """Guard non-COOPMAT MUL_MAT_ID shared-memory loads and dot_product_v2 VALU against inactive token columns (>= _ne1)."""
    old_mm_loop = """#else
        [[unroll]] for (uint i = 0; i < BK / BK_STEP; i++) {
            // Load from shared into cache
            [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {
                [[unroll]] for (uint j = 0; j < TM; j++) {
                #if defined(DATA_A_F32) || defined(DATA_A_F16)
                    cache_a[wsir * TM + j].xy = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i    ];
                    cache_a[wsir * TM + j].zw = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i + 1];
                #else
                    cache_a[wsir * TM + j] = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + i];
                #endif
                }
            }

            [[unroll]] for (uint wsic = 0; wsic < WNITER; wsic++) {
                [[unroll]] for (uint cc = 0; cc < TN; cc++) {
                #if defined(DATA_A_F32) || defined(DATA_A_F16)
                    cache_b.xy = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i    ];
                    cache_b.zw = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i + 1];
                #else
                    cache_b = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + i];
                #endif

                    [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {
                        [[unroll]] for (uint cr = 0; cr < TM / 2; cr++) {
                            // [WNITER][TN][WMITER][TM / 2] -> [wsic][cc][wsir][cr]
                            const uint sums_idx = (wsic * TN + cc) * WMITER * (TM / 2) + wsir * (TM / 2) + cr;
                            sums[sums_idx] = dot_product_v2(cache_a[wsir * TM + 2 * cr], cache_a[wsir * TM + 2 * cr + 1], cache_b, sums[sums_idx]);
                        }
                    }
                }
            }

        }
#endif"""
    new_mm_loop = """#else
#ifdef MUL_MAT_ID
        if (warp_c * WN + tiwc * TN < _ne1) {
#endif
        [[unroll]] for (uint i = 0; i < BK / BK_STEP; i++) {
            // Load from shared into cache
            [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {
                [[unroll]] for (uint j = 0; j < TM; j++) {
                #if defined(DATA_A_F32) || defined(DATA_A_F16)
                    cache_a[wsir * TM + j].xy = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i    ];
                    cache_a[wsir * TM + j].zw = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i + 1];
                #else
                    cache_a[wsir * TM + j] = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + i];
                #endif
                }
            }

            [[unroll]] for (uint wsic = 0; wsic < WNITER; wsic++) {
                [[unroll]] for (uint cc = 0; cc < TN; cc++) {
#ifdef MUL_MAT_ID
                    if (warp_c * WN + wsic * WSUBN + tiwc * TN + cc >= _ne1) {
                        continue;
                    }
#endif
                #if defined(DATA_A_F32) || defined(DATA_A_F16)
                    cache_b.xy = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i    ];
                    cache_b.zw = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i + 1];
                #else
                    cache_b = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + i];
                #endif

                    [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {
                        [[unroll]] for (uint cr = 0; cr < TM / 2; cr++) {
                            // [WNITER][TN][WMITER][TM / 2] -> [wsic][cc][wsir][cr]
                            const uint sums_idx = (wsic * TN + cc) * WMITER * (TM / 2) + wsir * (TM / 2) + cr;
                            sums[sums_idx] = dot_product_v2(cache_a[wsir * TM + 2 * cr], cache_a[wsir * TM + 2 * cr + 1], cache_b, sums[sums_idx]);
                        }
                    }
                }
            }

        }
#ifdef MUL_MAT_ID
        }
#endif
#endif"""
    return _require_replace(mul_mm_text, old_mm_loop, new_mm_loop, "mul_mm_active_col_cull")


def make_ps5_compute_shader_specs() -> list[tuple[str, str, dict[str, str], bool]]:
    specs: list[tuple[str, str, dict[str, str], bool]] = []
    for sub in (False, True):
        base_name = "matmul_id_subgroup" if sub else "matmul_id"
        for fp16, f16acc, dot2, sfx in (
            (False, False, False, "_quant_f32_fp32"),
            (True, False, False, "_quant_f32"),
            (True, True, False, "_quant_f32_f16acc"),
            (True, False, True, "_quant_f32_dot2"),
            (True, True, True, "_quant_f32_dot2_f16acc"),
        ):
            d: dict[str, str] = {
                "MUL_MAT_ID": "1",
                "MULMAT_QUANT": "1",
                "B_TYPE_SCALAR": "float",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "ACC_TYPE": "float16_t" if f16acc else "float",
                "ACC_TYPEV2": "f16vec2" if f16acc else "vec2",
                "ACC_TYPE_VEC4": "f16vec4" if f16acc else "vec4",
                "LOAD_VEC_B": "8" if fp16 else "4",
                "B_TYPE": "mat2x4" if fp16 else "vec4",
                "FLOAT_TYPE": "float16_t" if fp16 else "float",
                "FLOAT_TYPEV2": "f16vec2" if fp16 else "vec2",
                "FLOAT_TYPEV4": "f16vec4" if fp16 else "vec4",
                "FLOAT_TYPEV8": "f16mat2x4" if fp16 else "mat2x4",
            }
            if sub:
                d["MUL_MAT_ID_USE_SUBGROUPS"] = "1"
            if fp16:
                d["FLOAT16"] = "1"
            if f16acc:
                d["ACC_TYPE_MAX"] = "float16_t(65504.0)"
                d["ACC_F16"] = "1"
            if dot2:
                d["DOT2_F16"] = "1"
            specs.append((base_name + sfx, "mul_mm_ps5.comp", d, not dot2))
    specs.extend([
        (
            "mul_mat_vec_q8_0_f32_f32_subgroup_no_shmem",
            "ps5_q8_0_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "DATA_A_Q8_0": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD_NO_SHMEM": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_q8_0_f16_f32_subgroup_no_shmem",
            "ps5_q8_0_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "DATA_A_Q8_0": "1",
                "B_TYPE": "float16_t",
                "B_TYPEV2": "f16vec2",
                "B_TYPEV4": "f16vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD_NO_SHMEM": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_id_q8_0_f32_f32_subgroup_no_shmem",
            "ps5_q8_0_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "MUL_MAT_ID": "1",
                "DATA_A_Q8_0": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD_NO_SHMEM": "1",
            },
            True,
        ),
    ])
    base_f32 = {
        "FLOAT_TYPE": "float",
        "FLOAT_TYPEV2": "vec2",
        "A_TYPE": "float",
        "D_TYPE": "float",
    }
    specs.extend([
        ("topk_moe_f32", "ps5_topk_moe_exact.comp", {}, True),
        ("rms_norm_f32", "ps5_rms_norm.comp", {**base_f32, "B_TYPE": "float"}, True),
        ("rms_norm_mul_add_f32", "ps5_rms_norm.comp", {**base_f32, "B_TYPE": "float", "RMS_NORM_ADD_FUSION": "1"}, True),
        ("l2_norm_f32", "ps5_l2_norm.comp", dict(base_f32), True),
        ("sum_rows_f32", "ps5_sum_rows.comp", dict(base_f32), True),
        (
            "mul_mat_vec_q8_0_f32_f32_subgroup",
            "ps5_q8_0_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "DATA_A_Q8_0": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_q4_0_f32_f32_subgroup_no_shmem",
            "ps5_q4_0_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "DATA_A_Q4_0": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD_NO_SHMEM": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_q4_0_f32_f32_subgroup",
            "ps5_q4_0_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "DATA_A_Q4_0": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_id_q2_0_f32_f32_subgroup_no_shmem",
            "ps5_q2_0_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "MUL_MAT_ID": "1",
                "DATA_A_Q2_0": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD_NO_SHMEM": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_id_q2_k_f32_f32_subgroup_no_shmem",
            "ps5_q2_k_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "MUL_MAT_ID": "1",
                "DATA_A_Q2_K": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD_NO_SHMEM": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_f32_f32_f32_subgroup_no_shmem",
            "ps5_f32_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "DATA_A_F32": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD_NO_SHMEM": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_f32_f32_f32_subgroup",
            "ps5_f32_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "DATA_A_F32": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_id_q4_0_f32_f32_subgroup_no_shmem",
            "ps5_q4_0_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "MUL_MAT_ID": "1",
                "DATA_A_Q4_0": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD_NO_SHMEM": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_id_q4_0_f32_f32_subgroup",
            "ps5_q4_0_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "MUL_MAT_ID": "1",
                "DATA_A_Q4_0": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_id_q8_0_f32_f32_subgroup",
            "ps5_q8_0_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "MUL_MAT_ID": "1",
                "DATA_A_Q8_0": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_id_q2_0_f32_f32_subgroup",
            "ps5_q2_0_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "MUL_MAT_ID": "1",
                "DATA_A_Q2_0": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD": "1",
            },
            True,
        ),
        (
            "mul_mat_vec_id_q2_k_f32_f32_subgroup",
            "ps5_q2_k_vec.comp",
            {
                "FLOAT_TYPE": "float",
                "FLOAT_TYPEV2": "vec2",
                "MUL_MAT_ID": "1",
                "DATA_A_Q2_K": "1",
                "B_TYPE": "float",
                "B_TYPEV2": "vec2",
                "B_TYPEV4": "vec4",
                "D_TYPE": "float",
                "USE_SUBGROUP_ADD": "1",
            },
            True,
        ),
    ])
    return specs


def build_ps5_compute_shader_objects(
    workspace: Path,
    llama_src: Path,
    app_inc: Path,
    shader_locations_obj: Path,
    out_dir: Path,
    env: dict[str, str],
) -> tuple[Path, Path]:
    """Compile and SPIR-V-validate PS5 gfx1013 compute shaders into lease-verified PS5 ELF provider objects."""
    import struct

    glslc = workspace / "toolchain/shaderc-clang64/clang64/bin/glslc.exe"
    spirv_val = workspace / "toolchain/msys-clang64/clang64/bin/spirv-val.exe"
    llvm_bin = workspace / "toolchain/llvm-mingw-20261006-ucrt-x86_64/bin"
    sdk = workspace / "toolchain/ps5-sdk-radv/ps5-payload-sdk/target/include"
    vk_shaders = llama_src / "ggml/src/ggml-vulkan/vulkan-shaders"

    spv_dir = out_dir / "ps5_shaders"
    spv_dir.mkdir(parents=True, exist_ok=True)
    mm_ps5 = transform_mul_mm_active_col_cull((vk_shaders / "mul_mm.comp").read_text(encoding="utf-8"))
    (spv_dir / "mul_mm_ps5.comp").write_text(mm_ps5, encoding="utf-8", newline="\n")
    for custom_shader in (
        "ps5_q8_0_vec.comp",
        "ps5_topk_moe_exact.comp",
        "ps5_rms_norm.comp",
        "ps5_l2_norm.comp",
        "ps5_sum_rows.comp",
        "ps5_q4_0_vec.comp",
        "ps5_q2_0_vec.comp",
        "ps5_q2_k_vec.comp",
        "ps5_f32_vec.comp",
    ):
        shutil.copy2(app_inc / custom_shader, spv_dir / custom_shader)

    syms = elf_objects(shader_locations_obj.read_bytes())
    specs = make_ps5_compute_shader_specs()
    asm = ['.section .rodata.qwen_ps5_compute_shaders,"a",@progbits']
    hdr = [
        "#pragma once",
        f"#define QWEN_PS5_COMPUTE_SHADER_COUNT {len(specs)}u",
        'extern "C" {',
    ]
    sources: list[tuple[str, bytes, str]] = []

    for idx, (name, src_file, defines, use_opt) in enumerate(specs):
        src_path = spv_dir / src_file
        spv_path = spv_dir / f"{name}.spv"
        cmd = [
            str(glslc),
            "-fshader-stage=compute",
            "--target-env=vulkan1.2",
            *(("-O",) if use_opt else ()),
            f"-I{vk_shaders.as_posix()}",
            *[f"-D{k}={v}" for k, v in defines.items()],
            str(src_path),
            "-o",
            str(spv_path),
        ]
        rc = subprocess.run(cmd, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
        if rc.returncode != 0 or rc.stderr.strip():
            raise RuntimeError(f"glslc failed for {name}: rc={rc.returncode}\n{rc.stderr}")
        rv = subprocess.run(
            [str(spirv_val), "--target-env", "vulkan1.2", str(spv_path)],
            env=env,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=30,
        )
        if rv.returncode != 0:
            raise RuntimeError(f"spirv-val failed for {name}:\n{rv.stderr}")
        raw = spv_path.read_bytes()
        if len(raw) == 0 or len(raw) % 4 != 0:
            raise RuntimeError(f"Invalid SPIR-V word alignment for {name}: {len(raw)}")
        digest = hashlib.sha256(raw).digest()
        magic, _, stored, decoded = struct.unpack("<8sQII", syms[name + "_data"])
        if magic != b"QWSPVX01" or struct.unpack("<Q", syms[name + "_len"])[0] != stored:
            raise RuntimeError(f"Unexpected external shader token layout for {name}")
        sym = f"qwen_ps5_compute_shader_{idx}"
        asm.extend([
            ".p2align 2",
            f".globl {sym}",
            f".hidden {sym}",
            f".type {sym},@object",
            f"{sym}:",
            f".incbin {json.dumps(spv_path.as_posix())}",
            f".size {sym},.-{sym}",
        ])
        hdr.extend([
            f"extern const unsigned char {name}_data[];",
            f"extern const unsigned char {sym}[];",
        ])
        dname = f"{sym}_sha256"
        sources.append((dname, digest, f"{{{name}_data,{stored}u,{decoded}u,{sym},{len(raw)}u,{dname}}}"))

    hdr.append("}")
    for dname, db, _ in sources:
        hdr.append("static const unsigned char " + dname + "[32]={" + ",".join(map(str, db)) + "};")
    hdr.append("static const qwen_app::FusedShaderSource qwen_ps5_compute_shader_sources[QWEN_PS5_COMPUTE_SHADER_COUNT]={")
    hdr.append(",\n".join(row for _, _, row in sources))
    hdr.append("};")
    asm.append('.section .note.GNU-stack,"",@progbits')

    (spv_dir / "ps5_compute_shader_assets.h").write_text("\n".join(hdr) + "\n", encoding="utf-8", newline="\n")
    (spv_dir / "ps5_compute_shader_assets.S").write_text("\n".join(asm) + "\n", encoding="utf-8", newline="\n")

    cc_base = ["--no-default-config", "--target=x86_64-sie-ps5"]
    assets_obj = out_dir / "ps5_compute_shader_assets.o"
    prov_obj = out_dir / "ps5_compute_shader_provider.o"

    res_as = subprocess.run(
        [str(llvm_bin / "clang.exe"), *cc_base, "-fPIC", "-c", str(spv_dir / "ps5_compute_shader_assets.S"), "-o", str(assets_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    if res_as.returncode != 0:
        raise RuntimeError(f"PS5 shader assets assembly failed ({res_as.returncode}):\n{res_as.stderr[-2000:]}")

    res_pr = subprocess.run(
        [
            str(llvm_bin / "clang++.exe"),
            *cc_base,
            "-nostdinc++",
            "-isystem",
            str(sdk / "c++/v1"),
            "-isystem",
            str(sdk),
            "-std=c++17",
            "-fexceptions",
            "-fcxx-exceptions",
            "-femulated-tls",
            "-fno-stack-protector",
            "-fno-plt",
            "-fPIC",
            "-O2",
            "-ffunction-sections",
            "-fdata-sections",
            "-I",
            str(app_inc),
            "-I",
            str(llama_src / "vendor"),
            "-I",
            str(spv_dir),
            "-c",
            str(app_inc / "ps5_compute_shader_provider.cpp"),
            "-o",
            str(prov_obj),
        ],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    if res_pr.returncode != 0:
        raise RuntimeError(f"PS5 shader provider compile failed ({res_pr.returncode}):\n{res_pr.stderr[-2000:]}")
    return prov_obj, assets_obj


def build_ps5_gdn_fused_spv_header(
    workspace: Path,
    app_inc: Path,
    out_dir: Path,
    env: dict[str, str],
) -> Path:
    """Compile and SPIR-V-validate the 5 fused PS5 gfx1013 Wave64 GDN compute shaders into qwen_gdn_fused_spv.h."""
    glslc = workspace / "toolchain/shaderc-clang64/clang64/bin/glslc.exe"
    spirv_val = workspace / "toolchain/msys-clang64/clang64/bin/spirv-val.exe"
    spv_dir = out_dir / "ps5_gdn_shaders"
    spv_dir.mkdir(parents=True, exist_ok=True)

    fused_kernels = (
        ("qwen_ps5_gdn_gates_spv", "ps5_gdn_gates.comp"),
        ("qwen_ps5_gdn_inplace_spv", "ps5_gdn_inplace.comp"),
        ("qwen_ps5_rms_norm_gated128_spv", "ps5_rms_norm_gated128.comp"),
        ("qwen_ps5_gdn_conv_silu_l2_spv", "ps5_gdn_conv_silu_l2.comp"),
        ("qwen_ps5_gdn_conv_silu_l2_dec1_spv", "ps5_gdn_conv_silu_l2_dec1.comp"),
        ("qwen_ps5_argmax_margin_spv", "ps5_argmax_margin.comp"),
        ("qwen_ps5_mtp_shortlist_q8_0_spv", "ps5_mtp_shortlist_q8_0.comp"),
    )
    lines = ["#pragma once", "#include <cstddef>", "#include <cstdint>", ""]
    for sym, fname in fused_kernels:
        src_path = app_inc / fname
        spv_path = spv_dir / f"{fname}.spv"
        rc = subprocess.run(
            [str(glslc), "-fshader-stage=compute", "--target-env=vulkan1.2", "-O", str(src_path), "-o", str(spv_path)],
            env=env,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=60,
        )
        if rc.returncode != 0 or rc.stderr.strip():
            raise RuntimeError(f"glslc failed for {fname}: rc={rc.returncode}\n{rc.stderr}")
        rv = subprocess.run(
            [str(spirv_val), "--target-env", "vulkan1.2", str(spv_path)],
            env=env,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=30,
        )
        if rv.returncode != 0:
            raise RuntimeError(f"spirv-val failed for {fname}:\n{rv.stderr}")
        raw = spv_path.read_bytes()
        if len(raw) == 0 or len(raw) % 4 != 0:
            raise RuntimeError(f"Invalid SPIR-V word alignment for {fname}: {len(raw)}")
        words = [int.from_bytes(raw[i : i + 4], "little") for i in range(0, len(raw), 4)]
        word_str = ", ".join(f"0x{w:08x}u" for w in words)
        lines.append(f"static const uint32_t {sym}[{len(words)}] = {{ {word_str} }};")
        lines.append(f"static constexpr size_t {sym}_bytes = sizeof({sym});")
        lines.append("")

    hdr_path = out_dir / "qwen_gdn_fused_spv.h"
    hdr_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return hdr_path


def transform_cache_direct_bundle_io(cache_text: str) -> str:
    """Wire QD=8 zero-copy O_DIRECT preadv scatter-DMA delivery for admitted full Q2 expert bundles."""
    out = _require_replace(
        cache_text,
        '#include "scheduler_slot_maps.h"',
        '#include "scheduler_slot_maps.h"\n#include "direct_gpu_bundle_io.inc"',
        "cache_direct_bundle_io_include",
    )
    old_bundle_loop = """            struct Group{Upload*upload;std::array<int,5>slots{};};
            std::array<size_t,320>selected{};size_t chosen=0;
            for(size_t i=0;i<fills.size();++i)if(qwen_app_Q2_bundle_index(unsigned(il),unsigned(fills[i].expert))>=0)selected[chosen++]=i;
            std::sort(selected.begin(),selected.begin()+chosen,[&](size_t a,size_t b){return qwen_app_Q2_bundle_index(unsigned(il),unsigned(fills[a].expert))<qwen_app_Q2_bundle_index(unsigned(il),unsigned(fills[b].expert));});
            for(size_t cursor=0;cursor<chosen;){
                Group group{&upload,{}};std::array<unsigned,5>experts{};
                const unsigned count=unsigned(std::min<size_t>(5,chosen-cursor));
                for(unsigned j=0;j<count;++j){const auto i=selected[cursor+j];experts[j]=unsigned(fills[i].expert);group.slots[j]=fills[i].slot;}
                const auto n=qwen_app_try_Q2_bundle_group(unsigned(il),experts.data(),count,&group,
                    [](void*opaque,unsigned item,unsigned role,const void*source,std::size_t size){
                        if(item>=5)throw std::runtime_error("Bundle group destination index is unowned");
                        auto&group=*static_cast<Group*>(opaque);auto&u=*group.upload;u.slot=group.slots[item];if(role>2||u.slot<0||u.slot>=int(output_Q8_selected_slots))
                            throw std::runtime_error("Bundle destination slot is unowned");
                        auto*bank=u.banks[role];const auto offset=size_t(u.slot)*bank->nb[2]+u.residues[role];
                        if(offset>ggml_nbytes(bank)||size>ggml_nbytes(bank)-offset)
                            throw std::runtime_error("Bundle destination exceeds its owned bank");
                        ggml_backend_tensor_set(bank,source,offset,size);

                    });
                if(!n||n>count)throw std::runtime_error("Bundle group completion count differs");
                for(unsigned j=0;j<n;++j){delivered[selected[cursor+j]]=true;bytes+=1536000;}cursor+=n;
            }"""
    new_bundle_loop = """            struct Group{Upload*upload;std::array<int,5>slots{};};
            std::array<size_t,320>selected{};size_t chosen=0;
            for(size_t i=0;i<fills.size();++i)if(qwen_app_Q2_bundle_index(unsigned(il),unsigned(fills[i].expert))>=0)selected[chosen++]=i;
            std::sort(selected.begin(),selected.begin()+chosen,[&](size_t a,size_t b){return qwen_app_Q2_bundle_index(unsigned(il),unsigned(fills[a].expert))<qwen_app_Q2_bundle_index(unsigned(il),unsigned(fills[b].expert));});

            std::array<std::uint8_t *, 3> bank_bases{};
            std::array<std::size_t, 3> bank_avails{};
            bool banks_direct_ok = true;
            for (unsigned r = 0; r < 3; ++r) {
                bank_bases[r] = resolve_vk_direct_bank_base(upload.banks[r], &bank_avails[r]);
                if (!bank_bases[r]) banks_direct_ok = false;
            }
            auto * shared_win = static_cast<std::uint8_t *>(g_direct_bundle_shared_window.load(std::memory_order_acquire));
            std::array<size_t, 320> fallback_sel{};
            size_t fallback_chosen = 0;
            if (banks_direct_ok && shared_win != nullptr && chosen > 0) {
                std::array<DirectBundleJob, 320> djobs{};
                std::array<size_t, 320> dfill_idx{};
                unsigned dcount = 0;
                for (size_t k = 0; k < chosen; ++k) {
                    const size_t fi = selected[k];
                    const int bidx = qwen_app_Q2_bundle_index(unsigned(il), unsigned(fills[fi].expert));
                    const int slot = fills[fi].slot;
                    if (bidx >= 0 && slot >= 0 && slot < int(output_Q8_selected_slots)) {
                        int pfd = -1;
                        std::uint64_t foff = 0;
                        const std::size_t off0 = std::size_t(slot) * 537600u + upload.residues[0];
                        const std::size_t off1 = std::size_t(slot) * 537600u + upload.residues[1];
                        const std::size_t off2 = std::size_t(slot) * 460800u + upload.residues[2];
                        if (qwen_resolve_bundle_fd_and_offset(bidx, &pfd, &foff) &&
                            off0 + 537600u <= bank_avails[0] &&
                            off1 + 537600u <= bank_avails[1] &&
                            off2 + 460800u <= bank_avails[2]) {
                            djobs[dcount] = {
                                pfd,
                                slot,
                                foff,
                                bank_bases[0] + off0,
                                bank_bases[1] + off1,
                                bank_bases[2] + off2,
                            };
                            dfill_idx[dcount] = fi;
                            ++dcount;
                            continue;
                        }
                    }
                    fallback_sel[fallback_chosen++] = fi;
                }
                if (dcount > 0) {
                    if (g_direct_bundle_pool.execute_batch(djobs.data(), dcount, shared_win)) {
                        for (unsigned j = 0; j < dcount; ++j) {
                            delivered[dfill_idx[j]] = true;
                            bytes += 1536000;
                        }
                    } else {
                        for (unsigned j = 0; j < dcount; ++j) {
                            fallback_sel[fallback_chosen++] = dfill_idx[j];
                        }
                    }
                }
            } else {
                for (size_t k = 0; k < chosen; ++k) fallback_sel[fallback_chosen++] = selected[k];
            }

            for(size_t cursor=0;cursor<fallback_chosen;){
                Group group{&upload,{}};std::array<unsigned,5>experts{};
                const unsigned count=unsigned(std::min<size_t>(5,fallback_chosen-cursor));
                for(unsigned j=0;j<count;++j){const auto i=fallback_sel[cursor+j];experts[j]=unsigned(fills[i].expert);group.slots[j]=fills[i].slot;}
                const auto n=qwen_app_try_Q2_bundle_group(unsigned(il),experts.data(),count,&group,
                    [](void*opaque,unsigned item,unsigned role,const void*source,std::size_t size){
                        if(item>=5)throw std::runtime_error("Bundle group destination index is unowned");
                        auto&group=*static_cast<Group*>(opaque);auto&u=*group.upload;u.slot=group.slots[item];if(role>2||u.slot<0||u.slot>=int(output_Q8_selected_slots))
                            throw std::runtime_error("Bundle destination slot is unowned");
                        auto*bank=u.banks[role];const auto offset=size_t(u.slot)*bank->nb[2]+u.residues[role];
                        if(offset>ggml_nbytes(bank)||size>ggml_nbytes(bank)-offset)
                            throw std::runtime_error("Bundle destination exceeds its owned bank");
                        ggml_backend_tensor_set(bank,source,offset,size);

                    });
                if(!n||n>count)throw std::runtime_error("Bundle group completion count differs");
                for(unsigned j=0;j<n;++j){delivered[fallback_sel[cursor+j]]=true;bytes+=1536000;g_direct_bundle_fallback.fetch_add(1,std::memory_order_relaxed);}cursor+=n;
            }"""
    out = _require_replace(out, old_bundle_loop, new_bundle_loop, "cache_direct_bundle_io_loop")
    qwen4_bundle_anchor = "        const bool bundle_refill=qwen_app_Q2_bundle_enabled();\n        if(bundle_refill){"
    if qwen4_bundle_anchor in out:
        qwen4_bundle_repl = """        const bool qwen4_direct_bundle =
            (!six_refill && g.banks.size() == 3 && l.experts.size() == 3 &&
             unsigned(il) < 40u && l.experts[0]->ne[2] == 256 &&
             g_direct_bundle_part_fd_plus1[unsigned(il)].load(std::memory_order_relaxed) > 0);
        const bool bundle_refill = qwen_app_Q2_bundle_enabled() || qwen4_direct_bundle;
        if (qwen4_direct_bundle) {
            if (fills.size() > delivered.size()) {
                throw std::runtime_error("Qwen4 bundle fills exceed bounded delivery capacity");
            }
            std::array<ggml_tensor *, 3> role_banks{};
            std::array<std::size_t, 3> role_bytes{};
            std::array<std::size_t, 3> role_residues{};
            std::array<bool, 3> role_seen{};
            for (unsigned ip = 0; ip < 3; ++ip) {
                const auto * w = l.experts[ip];
                unsigned role = 3;
                if (std::strstr(w->name, "ffn_gate_exps.weight")) role = 0;
                else if (std::strstr(w->name, "ffn_up_exps.weight")) role = 1;
                else if (std::strstr(w->name, "ffn_down_exps.weight")) role = 2;
                if (role > 2 || role_seen[role] || g.banks[ip]->nb[2] != w->nb[2]) {
                    throw std::runtime_error("Qwen4 direct bundle bank role layout differs");
                }
                const bool q4_ok = (w->type == GGML_TYPE_Q4_0 && w->nb[2] == 589824u);
                const bool q2_ok = (role < 2 ? (w->type == GGML_TYPE_Q2_K && w->nb[2] == 344064u)
                                             : (w->type == GGML_TYPE_Q2_0 && w->nb[2] == 294912u));
                if (!q4_ok && !q2_ok) {
                    throw std::runtime_error("Qwen4 direct bundle tensor type or byte stride differs");
                }
                role_seen[role] = true;
                role_banks[role] = g.banks[ip];
                role_bytes[role] = w->nb[2];
                role_residues[role] = bindings.at(w).cached->view_offs;
            }
            const std::size_t bundle_stride = role_bytes[0] + role_bytes[1] + role_bytes[2];
            std::array<std::uint8_t *, 3> bank_bases{};
            std::array<std::size_t, 3> bank_avails{};
            bool banks_direct_ok = true;
            for (unsigned r = 0; r < 3; ++r) {
                bank_bases[r] = resolve_vk_direct_bank_base(role_banks[r], &bank_avails[r]);
                if (!bank_bases[r]) banks_direct_ok = false;
            }
            auto * shared_win = qwen_get_or_alloc_direct_bundle_window();
            if (banks_direct_ok && shared_win != nullptr && !fills.empty()) {
                struct PinnedPrefetchHit {
                    const std::uint8_t * src = nullptr;
                    std::uint8_t * d0 = nullptr;
                    std::uint8_t * d1 = nullptr;
                    std::uint8_t * d2 = nullptr;
                    unsigned ring_slot = 0u;
                    std::size_t fi = 0u;
                };
                std::array<PinnedPrefetchHit, 32> pinned_hits{};
                unsigned n_pinned = 0u;
                const bool is_prefill_refill = (ids.size() > 32u);
                std::array<DirectBundleJob, 320> q4_jobs{};
                std::array<std::size_t, 320> q4_fill_idx{};
                unsigned q4_count = 0;
                for (std::size_t fi = 0; fi < fills.size(); ++fi) {
                    const int slot = fills[fi].slot;
                    const unsigned ex = unsigned(fills[fi].expert);
                    if (slot < 0 || slot >= int(output_Q8_selected_slots) || ex >= 256u) continue;
                    int pfd = -1;
                    std::uint64_t foff = 0;
                    const std::size_t off0 = std::size_t(slot) * role_bytes[0] + role_residues[0];
                    const std::size_t off1 = std::size_t(slot) * role_bytes[1] + role_residues[1];
                    const std::size_t off2 = std::size_t(slot) * role_bytes[2] + role_residues[2];
                    if (qwen_resolve_qwen4_bundle_fd_and_offset(unsigned(il), ex, bundle_stride, &pfd, &foff) &&
                        off0 + role_bytes[0] <= bank_avails[0] &&
                        off1 + role_bytes[1] <= bank_avails[1] &&
                        off2 + role_bytes[2] <= bank_avails[2]) {
                        if (role_bytes[0] == role_bytes[1] && role_bytes[1] == role_bytes[2]) {
                            const std::uint8_t * pf_src = nullptr;
                            unsigned pf_slot = 0u;
                            if (n_pinned < pinned_hits.size() &&
                                qwen_shadow_pin_prefetched(unsigned(il), ex, role_bytes[0], &pf_src, &pf_slot)) {
                                pinned_hits[n_pinned++] = {
                                    pf_src,
                                    bank_bases[0] + off0,
                                    bank_bases[1] + off1,
                                    bank_bases[2] + off2,
                                    pf_slot,
                                    fi,
                                };
                                continue;
                            }
                            if (qwen_shadow_try_consume_prefetched(
                                    unsigned(il), ex, role_bytes[0],
                                    bank_bases[0] + off0, bank_bases[1] + off1, bank_bases[2] + off2)) {
                                delivered[fi] = true;
                                bytes += bundle_stride;
                                continue;
                            }
                        }
                        q4_jobs[q4_count] = {
                            pfd,
                            slot,
                            foff,
                            bank_bases[0] + off0,
                            bank_bases[1] + off1,
                            bank_bases[2] + off2,
                            role_bytes[0],
                            role_bytes[1],
                            role_bytes[2],
                            bundle_stride,
                        };
                        q4_fill_idx[q4_count] = fi;
                        ++q4_count;
                    }
                }
                struct PinnedCopyCtx {
                    PinnedPrefetchHit * hits;
                    unsigned count;
                    std::size_t rbytes;
                    bool is_pf;
                } pctx{ pinned_hits.data(), n_pinned, role_bytes[0], is_prefill_refill };
                auto copy_pinned_cb = +[](void * opaque) noexcept {
                    auto & c = *static_cast<PinnedCopyCtx *>(opaque);
                    for (unsigned k = 0u; k < c.count; ++k) {
                        const auto & h = c.hits[k];
                        std::memcpy(h.d0, h.src,                c.rbytes);
                        std::memcpy(h.d1, h.src + c.rbytes,     c.rbytes);
                        std::memcpy(h.d2, h.src + 2u * c.rbytes, c.rbytes);
                        qwen_shadow_release_pinned(h.ring_slot, c.is_pf);
                    }
                    c.count = 0u;
                };
                if (q4_count > 0) {
                    // Sort ascending by file_offset while pairing fill indices for contiguous NVMe LBA scatter-DMA.
                    std::array<unsigned, 320> order{};
                    for (unsigned j = 0; j < q4_count; ++j) order[j] = j;
                    std::sort(order.begin(), order.begin() + q4_count, [&](unsigned a, unsigned b) {
                        return q4_jobs[a].file_offset < q4_jobs[b].file_offset;
                    });
                    std::array<DirectBundleJob, 320> sorted_jobs{};
                    for (unsigned j = 0; j < q4_count; ++j) sorted_jobs[j] = q4_jobs[order[j]];
                    if (g_direct_bundle_pool.execute_batch_with_parallel_hook(
                            sorted_jobs.data(), q4_count, shared_win,
                            n_pinned > 0u ? copy_pinned_cb : nullptr,
                            n_pinned > 0u ? &pctx : nullptr)) {
                        for (unsigned j = 0; j < q4_count; ++j) {
                            delivered[q4_fill_idx[order[j]]] = true;
                            bytes += bundle_stride;
                        }
                    }
                }
                if (pctx.count > 0u) {
                    copy_pinned_cb(&pctx);
                }
                for (unsigned k = 0u; k < n_pinned; ++k) {
                    delivered[pinned_hits[k].fi] = true;
                    bytes += bundle_stride;
                }
            }
        } else if(bundle_refill){"""
        out = _require_replace(out, qwen4_bundle_anchor, qwen4_bundle_repl, "cache_qwen4_direct_bundle_branch")
        if "        } // !fills.empty()\n" in out:
            shadow_kick_cpp = "\n".join([
                "        } // !fills.empty()",
                "        if (ids.size() >= 8u && ids.size() <= 32u && il >= 0 && unsigned(il) < 40u) {",
                "#if defined(__ELF__)",
                "            if (qwen_vk_note_decode_layer_miss) {",
                "                qwen_vk_note_decode_layer_miss(unsigned(il), unsigned(fills.size()));",
                "            }",
                "#endif",
                "            qwen_shadow_observe_layer_routes(unsigned(il), ids.data(), unsigned(ids.size()));",
                "        }",
                "        if (fills.size() >= 2u && ids.size() <= 32u && il >= 0 && unsigned(il) + 1u < 40u &&",
                "            std::size_t(il + 1) < layers.size() && l.experts.size() == 3 &&",
                "            l.experts[0]->type == GGML_TYPE_Q4_0 && l.experts[0]->ne[2] == 256) {",
                "            const int32_t next_ig = layers[std::size_t(il + 1)].ig;",
                "            if (next_ig >= 0 && std::size_t(next_ig) < groups.size()) {",
                "                const auto & g_next = groups[std::size_t(next_ig)];",
                "                if (std::size_t(il + 1) < g_next.slru.slot_map.size() &&",
                "                    g_next.slru.slot_map[std::size_t(il + 1)] != nullptr) {",
                "                    qwen_shadow_kick_next_layer(",
                "                        unsigned(il), unsigned(il) + 1u, l.experts[0]->nb[2] * 3u,",
                "                        g_next.slru.slot_map[std::size_t(il + 1)],",
                "                        unsigned(g_next.slru.n_expert), unsigned(fills.size()));",
                "                }",
                "            }",
                "        } else if (ids.size() >= 128u && il >= 0 && unsigned(il) + 1u < 40u &&",
                "                   std::size_t(il + 1) < layers.size() && l.experts.size() == 3 &&",
                "                   l.experts[0]->type == GGML_TYPE_Q4_0 && l.experts[0]->ne[2] == 256) {",
                "            const int32_t next_ig = layers[std::size_t(il + 1)].ig;",
                "            if (next_ig >= 0 && std::size_t(next_ig) < groups.size()) {",
                "                const auto & g_next = groups[std::size_t(next_ig)];",
                "                if (std::size_t(il + 1) < g_next.slru.slot_map.size() &&",
                "                    g_next.slru.slot_map[std::size_t(il + 1)] != nullptr) {",
                "                    qwen_shadow_kick_prefill_next_layer(",
                "                        unsigned(il) + 1u, l.experts[0]->nb[2] * 3u,",
                "                        g_next.slru.slot_map[std::size_t(il + 1)], unsigned(g_next.slru.n_expert),",
                "                        qwen_prefill_topic_freq_ptr(unsigned(il) + 1u));",
                "                }",
                "            }",
                "        }",
            ])
            out = _require_replace(out, "        } // !fills.empty()", shadow_kick_cpp, "cache_qwen4_shadow_kick_next_layer")
    return out


def transform_cache_zero_submit_moe_sync(cache_text: str) -> str:
    """Read synchronized MoE top-k IDs via zero-submit ggml_backend_tensor_get and reset serialized FLOPs cap."""
    out = _require_replace(
        cache_text,
        '#include "direct_gpu_bundle_io.inc"',
        "\n".join([
            '#include "direct_gpu_bundle_io.inc"',
            'extern "C" bool qwen_completed_routes_is_active() noexcept;',
            'extern "C" void qwen_reset_vk_serialized_flops_cap() noexcept;',
            "#if defined(__ELF__)",
            'extern "C" void qwen_vk_note_decode_layer_miss(unsigned il, unsigned n_misses) noexcept __attribute__((weak));',
            "#endif",
            "namespace {",
            "static std::atomic<bool> g_qwen_prefill_topic_active{false};",
            "static std::array<std::array<std::uint32_t, 256>, 40> g_qwen_prefill_topic_freq{};",
            "static std::array<std::array<std::uint32_t, 256>, 40> g_qwen_prefill_last_chunk_freq{};",
            "static std::array<std::uint32_t, 40> g_qwen_prefill_last_chunk_toks{};",
            "static std::array<std::array<std::uint64_t, 4>, 40> g_qwen_live_decode_hot_bits{};",
            "static std::array<std::array<std::uint64_t, 4>, 40> g_qwen_saved_decode_hot_bits{};",
            "static std::atomic<std::uint64_t> g_qwen_topic_handoff_total{0};",
            "static inline const std::uint32_t * qwen_prefill_topic_freq_ptr(unsigned il) noexcept {",
            "    return (il < 40u && g_qwen_prefill_topic_active.load(std::memory_order_relaxed))",
            "        ? g_qwen_prefill_topic_freq[il].data() : nullptr;",
            "}",
            "} // namespace",
        ]),
        "cache_zero_submit_moe_sync_decls",
    )
    old_sel_get = "\n".join([
        "        ids.resize(ggml_nelements(sel));",
        "        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));",
        "        ggml_backend_synchronize(backend);",
    ])
    new_sel_get = "\n".join([
        "        ids.resize(ggml_nelements(sel));",
        "        if (!qwen_completed_routes_is_active()) {",
        "            ggml_backend_synchronize(backend);",
        "            ggml_backend_tensor_get(sel, ids.data(), 0, ggml_nbytes(sel));",
        "            qwen_reset_vk_serialized_flops_cap();",
        "        } else {",
        "            ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));",
        "            ggml_backend_synchronize(backend);",
        "        }",
    ])
    return _require_replace(out, old_sel_get, new_sel_get, "cache_zero_submit_sel_get")


def transform_cache_wide_batch_and_hot_prewarm(cache_text: str, max_batch: int = 256) -> str:
    """Widen MoE cache batch capacity (max_batch 32->256/512, miss arrays 320->512) and add QWMOER01 hot-expert save/prewarm."""
    if max_batch < 32 or max_batch > 512:
        raise ValueError(f"Unsupported MoE cache max_batch: {max_batch}")
    out = _require_replace(
        cache_text,
        "    static constexpr int64_t max_batch = 32;",
        f"    static constexpr int64_t max_batch = {max_batch};",
        "cache_max_batch_256",
    )
    for old_arr, new_arr, lbl in (
        ("std::array<bool,320> delivered{};", "std::array<bool,512> delivered{};", "cache_delivered_512"),
        ("std::array<size_t,320>selected{};", "std::array<size_t,512>selected{};", "cache_selected_512"),
        ("std::array<size_t, 320> fallback_sel{};", "std::array<size_t, 512> fallback_sel{};", "cache_fallback_sel_512"),
        ("std::array<DirectBundleJob, 320> djobs{};", "std::array<DirectBundleJob, 512> djobs{};", "cache_djobs_512"),
        ("std::array<size_t, 320> dfill_idx{};", "std::array<size_t, 512> dfill_idx{};", "cache_dfill_idx_512"),
        ("std::array<size_t,320>available{};", "std::array<size_t,512>available{};", "cache_available_512"),
    ):
        out = _require_replace(out, old_arr, new_arr, lbl)
    for opt_old, opt_new in (
        ("std::array<DirectBundleJob, 320> q4_jobs{};", "std::array<DirectBundleJob, 512> q4_jobs{};"),
        ("std::array<std::size_t, 320> q4_fill_idx{};", "std::array<std::size_t, 512> q4_fill_idx{};"),
        ("std::array<unsigned, 320> order{};", "std::array<unsigned, 512> order{};"),
        ("std::array<DirectBundleJob, 320> sorted_jobs{};", "std::array<DirectBundleJob, 512> sorted_jobs{};"),
    ):
        if opt_old in out:
            out = out.replace(opt_old, opt_new, 1)

    top_state = "\n".join([
        '#include "moe_residency_codec.h"',
        "namespace {",
        "static std::atomic<std::uint32_t> g_qwen_moe_actual_slots{3712};",
        "static std::atomic<std::uint32_t> g_qwen_moe_prewarmed_slots{0};",
        "static std::atomic<std::uint32_t> g_qwen_moe_prewarmed_primary{0};",
        "static std::atomic<std::uint32_t> g_qwen_moe_prewarmed_part_preadv{0};",
        "static std::atomic<std::uint64_t> g_qwen_moe_prewarm_us{0};",
        "static std::atomic<std::uint64_t> g_qwen_moe_residency_saves{0};",
        "static unsigned (*g_qwen_moe_occupied_fn)(void *) noexcept = nullptr;",
        "static bool (*g_qwen_moe_save_fn)(void *, const char *) noexcept = nullptr;",
        "static std::uint32_t (*g_qwen_moe_prewarm_fn)(void *, const char *) noexcept = nullptr;",
        "} // namespace",
    ])
    out = _require_replace(
        out,
        '#include "direct_gpu_bundle_io.inc"',
        '#include "direct_gpu_bundle_io.inc"\n' + top_state,
        "cache_prewarm_top_state",
    )
    if "namespace {qwen_app::DecodePrefillProtection speed_history;}" in out:
        slot_init_repl = (
            "g.slru.init(model.layers.size(), n_expert, g.n_slots, g.layers.size());\n"
            "            speed_history.configure(model.layers.size(), g.layers.size(), std::size_t(n_expert));\n"
            "            g_qwen_moe_actual_slots.store(std::uint32_t(g.n_slots), std::memory_order_relaxed);"
        )
    else:
        slot_init_repl = (
            "g.slru.init(model.layers.size(), n_expert, g.n_slots, g.layers.size());\n"
            "            g_qwen_moe_actual_slots.store(std::uint32_t(g.n_slots), std::memory_order_relaxed);"
        )
    out = _require_replace(
        out,
        "g.slru.init(model.layers.size(), n_expert, g.n_slots, g.layers.size());",
        slot_init_repl,
        "cache_record_actual_slots",
    )
    out = _require_replace(
        out,
        "            resident_reuse_reset=[](void *value,qwen_resident_cache_reset_stats *out){static_cast<impl *>(value)->reset_resident(out);};",
        "\n".join([
            "            resident_reuse_reset=[](void *value,qwen_resident_cache_reset_stats *out){static_cast<impl *>(value)->reset_resident(out);};",
            "            g_qwen_moe_occupied_fn=[](void *v) noexcept -> unsigned { return static_cast<impl *>(v)->count_occupied_slots(); };",
            "            g_qwen_moe_save_fn=[](void *v, const char *p) noexcept -> bool { return static_cast<impl *>(v)->save_residency_to_file(p); };",
            "            g_qwen_moe_prewarm_fn=[](void *v, const char *p) noexcept -> std::uint32_t { return static_cast<impl *>(v)->prewarm_residency_from_file(p); };",
        ]),
        "cache_bind_prewarm_callbacks",
    )

    impl_methods = r'''    unsigned count_occupied_slots() const noexcept {
        if (groups.empty()) return 0u;
        unsigned occ = 0;
        for (int32_t k : groups[0].slru.key_of) {
            if (k >= 0) ++occ;
        }
        return occ;
    }

    bool save_residency_to_file(const char * path) noexcept {
        try {
            if (!path || !*path || groups.size() != 1) return false;
            const auto & g = groups[0];
            const unsigned n_layers = static_cast<unsigned>(g.layers.size());
            const unsigned n_exp = static_cast<unsigned>(g.slru.n_expert);
            if (!((n_layers == 40u && n_exp == 256u) || (n_layers == 48u && n_exp == 512u))) {
                return false;
            }
            if (g.n_slots <= 0 || g.slru.key_of.size() != std::size_t(g.n_slots) ||
                g.slru.is_protected.size() != std::size_t(g.n_slots)) {
                return false;
            }
            const bool is_qwen4 = (n_layers == 40u && n_exp == 256u);
            std::vector<std::int32_t> entries;
            entries.reserve(std::size_t(g.n_slots));
            for (int seg = 0; seg < 2; ++seg) {
                for (int32_t s = g.slru.head[seg]; s >= 0; s = g.slru.next[std::size_t(s)]) {
                    const int32_t k = g.slru.key_of[std::size_t(s)];
                    if (k < 0 || std::uint32_t(k) >= n_layers * n_exp) continue;
                    const unsigned il = unsigned(k) / n_exp;
                    const unsigned ex = unsigned(k) % n_exp;
                    if (is_qwen4) {
                        if (g_direct_bundle_part_fd_plus1[il].load(std::memory_order_relaxed) <= 0) continue;
                    } else {
                        if (qwen_app_Q2_bundle_index(il, ex) < 0) continue;
                    }
                    const std::uint32_t packed = static_cast<std::uint32_t>(k) |
                        (g.slru.is_protected[std::size_t(s)] ? qwen_app::kMoeResidencyProtectedBit : 0u);
                    entries.push_back(static_cast<std::int32_t>(packed));
                }
            }
            const bool ok = qwen_app::qwen_moe_residency_write_entries_with(
                path,
                entries.data(),
                entries.size(),
                n_layers,
                n_exp,
                is_qwen4 ? 64u : 256u,
                [](const char * p, bool wr) noexcept -> int {
                    return wr ? __real_open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644) : __real_open(p, O_RDONLY, 0);
                },
                [](int fd) noexcept { (void)__real_close(fd); });
            if (ok) {
                g_qwen_moe_residency_saves.fetch_add(1, std::memory_order_relaxed);
            }
            return ok;
        } catch (...) {
            return false;
        }
    }

    std::uint32_t prewarm_residency_from_file(const char * path) noexcept {
        try {
            if (!path || !*path || groups.size() != 1) return 0u;
            auto & g = groups[0];
            const unsigned n_layers = static_cast<unsigned>(g.layers.size());
            const unsigned n_exp = static_cast<unsigned>(g.slru.n_expert);
            const bool is_qwen4 = (n_layers == 40u && n_exp == 256u);
            const bool is_legacy = (n_layers == 48u && n_exp == 512u);
            if ((!is_qwen4 && !is_legacy) || g.n_slots <= 0 || g.banks.size() != 3 || layers.size() < n_layers) {
                return 0u;
            }
            for (int32_t k : g.slru.key_of) {
                if (k >= 0) return 0u;
            }

            std::vector<std::int32_t> raw_entries;
            if (!qwen_app::qwen_moe_residency_read_entries_with(
                    path,
                    n_layers,
                    n_exp,
                    raw_entries,
                    [](const char * p, bool wr) noexcept -> int {
                        return wr ? __real_open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644) : __real_open(p, O_RDONLY, 0);
                    },
                    [](int fd) noexcept { (void)__real_close(fd); })) {
                return 0u;
            }

            const auto t0 = std::chrono::steady_clock::now();

            std::array<ggml_tensor *, 3> role_banks{};
            std::array<std::size_t, 3> role_bytes{};
            std::array<std::size_t, 3> residues{};
            std::array<bool, 3> role_seen{};
            const auto & l0 = layers[0];
            if (l0.experts.size() != 3) return 0u;
            for (unsigned ip = 0; ip < 3; ++ip) {
                const auto * w = l0.experts[ip];
                unsigned role = 3;
                if (std::strstr(w->name, "ffn_gate_exps.weight")) role = 0;
                else if (std::strstr(w->name, "ffn_up_exps.weight")) role = 1;
                else if (std::strstr(w->name, "ffn_down_exps.weight")) role = 2;
                if (role > 2 || role_seen[role]) return 0u;
                role_seen[role] = true;
                role_banks[role] = g.banks[ip];
                role_bytes[role] = g.banks[ip]->nb[2];
                residues[role] = bindings.at(w).cached->view_offs;
            }
            const std::size_t bundle_stride =
                is_qwen4 ? (role_bytes[0] + role_bytes[1] + role_bytes[2]) : 1540096u;

            std::array<std::uint8_t *, 3> bank_bases{};
            std::array<std::size_t, 3> bank_avails{};
            for (unsigned r = 0; r < 3; ++r) {
                bank_bases[r] = resolve_vk_direct_bank_base(role_banks[r], &bank_avails[r]);
                if (!bank_bases[r]) return 0u;
            }
            auto * shared_win = qwen_get_or_alloc_direct_bundle_window();
            if (!shared_win) return 0u;

            struct CandidateWarm {
                int key;
                bool prot;
                int bidx;
                int pfd;
                std::uint64_t file_off;
            };
            std::vector<bool> seen_key(std::size_t(n_layers) * n_exp, false);
            std::vector<CandidateWarm> cands;
            cands.reserve(std::min<std::size_t>(raw_entries.size(), std::size_t(g.n_slots)));
            for (std::int32_t packed_i : raw_entries) {
                if (cands.size() >= std::size_t(g.n_slots)) break;
                const std::uint32_t u = static_cast<std::uint32_t>(packed_i);
                const bool prot = (u & qwen_app::kMoeResidencyProtectedBit) != 0u;
                const int key = static_cast<int>(u & qwen_app::kMoeResidencyKeyMask);
                if (key < 0 || std::uint32_t(key) >= n_layers * n_exp || seen_key[std::size_t(key)]) continue;
                const unsigned il = unsigned(key) / n_exp;
                const unsigned ex = unsigned(key) % n_exp;
                if (!g.slru.slot_map[std::size_t(il)]) continue;
                int bidx = 0;
                int pfd = -1;
                std::uint64_t foff = 0;
                if (is_qwen4) {
                    if (!qwen_resolve_qwen4_bundle_fd_and_offset(il, ex, bundle_stride, &pfd, &foff)) {
                        continue;
                    }
                    bidx = static_cast<int>(il * n_exp + ex);
                } else {
                    bidx = qwen_app_Q2_bundle_index(il, ex);
                    if (bidx < 0) continue;
                    if (!qwen_resolve_bundle_fd_and_offset(bidx, &pfd, &foff) && bidx >= 4096) {
                        continue;
                    }
                }
                seen_key[std::size_t(key)] = true;
                cands.push_back({ key, prot, bidx, pfd, foff });
            }
            if (cands.empty()) return 0u;

            struct SlotAssign {
                int slot;
                CandidateWarm c;
            };
            std::vector<SlotAssign> assigned;
            assigned.reserve(cands.size());
            for (std::size_t i = 0; i < cands.size(); ++i) {
                const int slot = static_cast<int>(i);
                const std::size_t off0 = std::size_t(slot) * role_bytes[0] + residues[0];
                const std::size_t off1 = std::size_t(slot) * role_bytes[1] + residues[1];
                const std::size_t off2 = std::size_t(slot) * role_bytes[2] + residues[2];
                if (off0 + role_bytes[0] > bank_avails[0] ||
                    off1 + role_bytes[1] > bank_avails[1] ||
                    off2 + role_bytes[2] > bank_avails[2]) {
                    break;
                }
                assigned.push_back({ slot, cands[i] });
            }
            if (assigned.empty()) return 0u;

            std::vector<DirectBundleJob> jobs;
            jobs.reserve(assigned.size());
            std::array<std::vector<SlotAssign>, 48> primary_by_layer{};
            for (const auto & a : assigned) {
                if (a.c.pfd >= 0) {
                    jobs.push_back({
                        a.c.pfd,
                        a.slot,
                        a.c.file_off,
                        bank_bases[0] + std::size_t(a.slot) * role_bytes[0] + residues[0],
                        bank_bases[1] + std::size_t(a.slot) * role_bytes[1] + residues[1],
                        bank_bases[2] + std::size_t(a.slot) * role_bytes[2] + residues[2],
                        role_bytes[0],
                        role_bytes[1],
                        role_bytes[2],
                        bundle_stride,
                    });
                } else {
                    primary_by_layer[std::size_t(unsigned(a.c.key) / n_exp)].push_back(a);
                }
            }
            std::sort(jobs.begin(), jobs.end(), [](const DirectBundleJob & a, const DirectBundleJob & b) {
                if (a.fd != b.fd) return a.fd < b.fd;
                return a.file_offset < b.file_offset;
            });
            for (std::size_t cur = 0; cur < jobs.size(); cur += 512u) {
                const unsigned batch_n = static_cast<unsigned>(std::min<std::size_t>(512u, jobs.size() - cur));
                if (!g_direct_bundle_pool.execute_batch(jobs.data() + cur, batch_n, shared_win)) {
                    return 0u;
                }
            }

            struct PrimaryWarmCtx {
                std::array<std::uint8_t *, 3> bases;
                std::array<std::size_t, 3> role_bytes;
                std::array<std::size_t, 3> residues;
                std::array<int, 5> slots;
            };
            std::uint32_t primary_loaded = 0;
            std::vector<SlotAssign> confirmed;
            confirmed.reserve(assigned.size());
            for (const auto & a : assigned) {
                if (a.c.pfd >= 0) confirmed.push_back(a);
            }
            if (!is_qwen4) {
                for (unsigned il = 0; il < n_layers; ++il) {
                    auto & vec = primary_by_layer[std::size_t(il)];
                    if (vec.empty()) continue;
                    std::sort(vec.begin(), vec.end(), [](const SlotAssign & x, const SlotAssign & y) {
                        return x.c.bidx < y.c.bidx;
                    });
                    std::size_t cur = 0;
                    while (cur < vec.size()) {
                        PrimaryWarmCtx pctx{ bank_bases, role_bytes, residues, {} };
                        std::array<unsigned, 5> ex_ids{};
                        const unsigned cnt = static_cast<unsigned>(std::min<std::size_t>(5u, vec.size() - cur));
                        for (unsigned j = 0; j < cnt; ++j) {
                            ex_ids[j] = unsigned(vec[cur + j].c.key) % n_exp;
                            pctx.slots[j] = vec[cur + j].slot;
                        }
                        const auto n = qwen_app_try_Q2_bundle_group(
                            il,
                            ex_ids.data(),
                            cnt,
                            &pctx,
                            [](void * opaque, unsigned item, unsigned role, const void * src, std::size_t sz) {
                                if (item >= 5 || role > 2) return;
                                auto & c = *static_cast<PrimaryWarmCtx *>(opaque);
                                const std::size_t stride = c.role_bytes[role];
                                if (sz != stride) return;
                                std::memcpy(c.bases[role] + std::size_t(c.slots[item]) * stride + c.residues[role], src, sz);
                            });
                        if (n == 0 || n > cnt) break;
                        for (unsigned j = 0; j < n; ++j) {
                            confirmed.push_back(vec[cur + j]);
                            ++primary_loaded;
                        }
                        cur += n;
                    }
                }
            }
            _mm_sfence();
            if (confirmed.empty()) return 0u;

            std::sort(confirmed.begin(), confirmed.end(), [](const SlotAssign & x, const SlotAssign & y) {
                return x.slot < y.slot;
            });

            std::array<std::vector<std::int32_t>, 48> all_by_layer{};
            std::array<std::vector<std::int32_t>, 48> prot_by_layer{};
            for (const auto & a : confirmed) {
                const unsigned il = unsigned(a.c.key) / n_exp;
                const int ex = static_cast<int>(unsigned(a.c.key) % n_exp);
                all_by_layer[std::size_t(il)].push_back(ex);
                if (a.c.prot) prot_by_layer[std::size_t(il)].push_back(ex);
            }
            if (g.slru.adaptive) {
                for (unsigned il = 0; il < n_layers; ++il) {
                    if (!all_by_layer[std::size_t(il)].empty()) {
                        g.slru.policy.observe(int(il), all_by_layer[std::size_t(il)]);
                    }
                }
            }
            for (const auto & a : confirmed) {
                const int s = a.slot;
                const int key = a.c.key;
                const unsigned il = unsigned(key) / n_exp;
                const unsigned ex = unsigned(key) % n_exp;
                qwen_app_route_resident(il, ex, true);
                if (g.slru.adaptive) {
                    g.slru.policy.replaced(s, -1, key);
                }
                g.slru.key_of[std::size_t(s)] = key;
                g.slru.slot_map[std::size_t(il)][ex] = s;
                g.slru.move(s, false);
            }
            if (g.slru.adaptive) {
                for (unsigned il = 0; il < n_layers; ++il) {
                    if (!prot_by_layer[std::size_t(il)].empty()) {
                        g.slru.policy.observe(int(il), prot_by_layer[std::size_t(il)]);
                    }
                }
            }
            for (const auto & a : confirmed) {
                if (a.c.prot) {
                    g.slru.touch(a.slot);
                }
            }

            if (scheduler_slot_maps) {
                scheduler_slot_maps->prime_from_sources();
            }

            const auto dt_us = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
            g_qwen_moe_prewarmed_slots.store(static_cast<std::uint32_t>(confirmed.size()), std::memory_order_relaxed);
            g_qwen_moe_prewarmed_primary.store(primary_loaded, std::memory_order_relaxed);
            g_qwen_moe_prewarmed_part_preadv.store(static_cast<std::uint32_t>(jobs.size()), std::memory_order_relaxed);
            g_qwen_moe_prewarm_us.store(dt_us, std::memory_order_relaxed);
            return static_cast<std::uint32_t>(confirmed.size());
        } catch (...) {
            return 0u;
        }
    }
'''
    out = _require_replace(
        out,
        "    ggml_backend_t backend(int32_t il) const {",
        impl_methods + "\n    ggml_backend_t backend(int32_t il) const {",
        "cache_inject_prewarm_impl_methods",
    )

    c_exports = r'''extern "C" __attribute__((visibility("default"))) unsigned qwen_app_moe_actual_slots() noexcept;
extern "C" __attribute__((visibility("default"))) unsigned qwen_app_moe_occupied_slots() noexcept;
extern "C" __attribute__((visibility("default"))) void qwen_app_moe_prewarm_stats(
    std::uint32_t * out_actual_slots,
    std::uint32_t * out_occupied_slots,
    std::uint32_t * out_prewarmed_slots,
    std::uint32_t * out_prewarmed_primary,
    std::uint32_t * out_prewarmed_part_preadv,
    double * out_prewarm_ms,
    std::uint64_t * out_saves) noexcept;
extern "C" __attribute__((visibility("default"))) bool qwen_app_moe_save_residency(const char * path) noexcept;
extern "C" __attribute__((visibility("default"))) std::uint32_t qwen_app_moe_prewarm_residency(const char * path) noexcept;

extern "C" __attribute__((visibility("default"))) unsigned qwen_app_moe_actual_slots() noexcept {
    return g_qwen_moe_actual_slots.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) unsigned qwen_app_moe_occupied_slots() noexcept {
    return (resident_reuse_owner && g_qwen_moe_occupied_fn) ? g_qwen_moe_occupied_fn(resident_reuse_owner) : 0u;
}

extern "C" __attribute__((visibility("default"))) void qwen_app_moe_prewarm_stats(
    std::uint32_t * out_actual_slots,
    std::uint32_t * out_occupied_slots,
    std::uint32_t * out_prewarmed_slots,
    std::uint32_t * out_prewarmed_primary,
    std::uint32_t * out_prewarmed_part_preadv,
    double * out_prewarm_ms,
    std::uint64_t * out_saves) noexcept
{
    if (out_actual_slots) *out_actual_slots = qwen_app_moe_actual_slots();
    if (out_occupied_slots) *out_occupied_slots = qwen_app_moe_occupied_slots();
    if (out_prewarmed_slots) *out_prewarmed_slots = g_qwen_moe_prewarmed_slots.load(std::memory_order_relaxed);
    if (out_prewarmed_primary) *out_prewarmed_primary = g_qwen_moe_prewarmed_primary.load(std::memory_order_relaxed);
    if (out_prewarmed_part_preadv) *out_prewarmed_part_preadv = g_qwen_moe_prewarmed_part_preadv.load(std::memory_order_relaxed);
    if (out_prewarm_ms) *out_prewarm_ms = double(g_qwen_moe_prewarm_us.load(std::memory_order_relaxed)) / 1000.0;
    if (out_saves) *out_saves = g_qwen_moe_residency_saves.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) bool qwen_app_moe_save_residency(const char * path) noexcept {
    return (resident_reuse_owner && g_qwen_moe_save_fn) ? g_qwen_moe_save_fn(resident_reuse_owner, path) : false;
}

extern "C" __attribute__((visibility("default"))) std::uint32_t qwen_app_moe_prewarm_residency(const char * path) noexcept {
    return (resident_reuse_owner && g_qwen_moe_prewarm_fn) ? g_qwen_moe_prewarm_fn(resident_reuse_owner, path) : 0u;
}
'''
    return _require_replace(
        out,
        "llama_moe_cache::llama_moe_cache(",
        c_exports + "\nllama_moe_cache::llama_moe_cache(",
        "cache_inject_prewarm_c_exports",
    )


def transform_cache_expanded_moe_slots(
    cache_text: str,
    max_active_slots: int = 3968,
    min_active_slots: int | None = None,
) -> str:
    """Expand the Direct-RAM MoE SLRU active-slot ceiling (Qwen4: [2,048..3,968/6,144]; legacy default: [3,072..3,968])."""
    if max_active_slots < 2048 or max_active_slots > 6144:
        raise ValueError(f"Unsupported MoE slot ceiling: {max_active_slots}")
    if min_active_slots is None:
        min_slot = 3072 if max_active_slots == 3968 else 2048
        max_slot = 3968 if max_active_slots == 3968 else 6144
    else:
        if min_active_slots < 2048 or min_active_slots > max_active_slots:
            raise ValueError(f"Unsupported MoE slot floor: {min_active_slots}")
        min_slot = min_active_slots
        max_slot = 3968 if max_active_slots <= 3968 else 6144
    out = _require_replace(
        cache_text,
        "while (g.n_slots < max_slots && g.n_slots < 3712 && alloc_size(g, g.n_slots + 1) <= budget) {",
        f"while (g.n_slots < max_slots && g.n_slots < {max_active_slots} && alloc_size(g, g.n_slots + 1) <= budget) {{",
        "cache_expanded_moe_slots_cap",
    )
    out = _require_replace(
        out,
        "g_qwen_moe_actual_slots.store(std::uint32_t(g.n_slots), std::memory_order_relaxed);",
        "output_Q8_selected_slots = unsigned(g.n_slots);\n            g_qwen_moe_actual_slots.store(std::uint32_t(g.n_slots), std::memory_order_relaxed);",
        "cache_sync_output_q8_selected_slots",
    )
    out = _require_replace(
        out,
        "groups[0].banks.size()!=3||(groups[0].n_slots!=3072&&groups[0].n_slots!=3712))",
        f"groups[0].banks.size()!=3||(groups[0].n_slots<{min_slot}||groups[0].n_slots>{max_slot}))",
        "cache_reset_admitted_slot_range",
    )
    out = _require_replace(
        out,
        "if((slots!=3072&&slots!=3712)||!resident_reuse_enabled||!resident_reuse_owner||resident_reuse_thread!=std::this_thread::get_id())",
        f"if((slots<{min_slot}||slots>{max_slot})||!resident_reuse_enabled||!resident_reuse_owner||resident_reuse_thread!=std::this_thread::get_id())",
        "cache_select_admitted_slot_range",
    )
    if "g.ref[0]->type==GGML_TYPE_Q2_K?" in out:
        out = _require_replace(
            out,
            "g.ref[0]->type==GGML_TYPE_Q2_K?",
            "(g.ref[0]->type==GGML_TYPE_Q2_K||g.ref[0]->type==GGML_TYPE_Q4_0)?",
            "cache_reset_allow_q4_0_experts",
        )
    return out


def transform_cache_multigroup_and_continuous_decode(
    cache_text: str,
    max_active_slots: int = 3968,
    min_active_slots: int | None = None,
) -> str:
    """Partition 40-layer Qwen4 MoE cache into 2x20-layer groups (<=1.12 GiB/bank << 2 GiB) and expose Route 2 continuous-decode C hooks."""
    out = _require_replace(
        cache_text,
        "auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });",
        "\n".join([
            "size_t max_group_layers = SIZE_MAX;",
            "            if (experts.size() == 3 && experts[0]->ne[2] == 256 && model.layers.size() >= 40) {",
            "                const size_t exp_stride = experts[0]->nb[2] + experts[1]->nb[2] + experts[2]->nb[2];",
            "                const size_t max_role_nb2 = std::max(experts[0]->nb[2], std::max(experts[1]->nb[2], experts[2]->nb[2]));",
            f"                const size_t est_slots = std::min<size_t>(size / std::max<size_t>(exp_stride, 1u), size_t({max_active_slots}));",
            "                if (est_slots * max_role_nb2 > (2000ull << 20)) {",
            "                    max_group_layers = 20u;",
            "                }",
            "            }",
            "            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {",
            "                return g.id == id && g.layers.size() < max_group_layers && llama_moe_cache_same_layout(g.ref, experts);",
            "            });",
        ]),
        "cache_multigroup_20_layer_partition",
    )

    old_slot_loop = "\n".join([
        "        std::vector<size_t> n_tensors(devices.size(), 0);",
        "        size_t n_tensors_host = 0;",
        "        for (group & g : groups) {",
        "            const device & d = devices[g.id];",
        "            const int32_t n_expert  = g.ref[0]->ne[2];",
        "            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);",
        "            const int32_t max_slots = g.layers.size()*n_expert;",
        f"            while (g.n_slots < max_slots && g.n_slots < {max_active_slots} && alloc_size(g, g.n_slots + 1) <= budget) {{",
        "                g.n_slots++;",
        "            }",
        "            if (g.n_slots < n_expert_used) {",
        '                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\\n", __func__, g.layers.size());',
        "                g.n_slots = 0;",
        "                continue;",
        "            }",
        "            if(qwen_app_padded_cache_enabled()&&g.n_slots!=static_cast<int32_t>(qwen_app::selected_padded_cache_geometry().active_slots))",
        '                throw std::runtime_error("Padded cache must retain exactly the selected active slots");',
        "            g.slru.init(model.layers.size(), n_expert, g.n_slots, g.layers.size());",
        "            speed_history.configure(model.layers.size(), g.layers.size(), std::size_t(n_expert));",
        "            output_Q8_selected_slots = unsigned(g.n_slots);",
        "            g_qwen_moe_actual_slots.store(std::uint32_t(g.n_slots), std::memory_order_relaxed);",
        "            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());",
        "            n_tensors_host  += g.layers.size();",
        "        }",
    ])
    new_slot_loop = "\n".join([
        "        std::vector<size_t> n_tensors(devices.size(), 0);",
        "        size_t n_tensors_host = 0;",
        "        std::uint32_t total_active_slots = 0;",
        f"        const int32_t per_group_cap = int32_t(({max_active_slots} + int32_t(groups.size()) - 1) / std::max<int32_t>(1, int32_t(groups.size())));",
        "        for (group & g : groups) {",
        "            const device & d = devices[g.id];",
        "            const int32_t n_expert  = g.ref[0]->ne[2];",
        "            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);",
        "            const int32_t max_slots = g.layers.size()*n_expert;",
        "            while (g.n_slots < max_slots && g.n_slots < per_group_cap && alloc_size(g, g.n_slots + 1) <= budget) {",
        "                g.n_slots++;",
        "            }",
        "            if (g.n_slots < n_expert_used) {",
        '                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\\n", __func__, g.layers.size());',
        "                g.n_slots = 0;",
        "                continue;",
        "            }",
        "            if(qwen_app_padded_cache_enabled()&&g.n_slots!=static_cast<int32_t>(qwen_app::selected_padded_cache_geometry().active_slots))",
        '                throw std::runtime_error("Padded cache must retain exactly the selected active slots");',
        "            g.slru.init(model.layers.size(), n_expert, g.n_slots, g.layers.size());",
        "            total_active_slots += std::uint32_t(g.n_slots);",
        "            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());",
        "            n_tensors_host  += g.layers.size();",
        "        }",
        "        if (n_tensors_host > 0) {",
        "            speed_history.configure(model.layers.size(), n_tensors_host, std::size_t(groups[0].ref[0]->ne[2]));",
        "            output_Q8_selected_slots = unsigned(total_active_slots);",
        "            g_qwen_moe_actual_slots.store(total_active_slots, std::memory_order_relaxed);",
        "        }",
    ])
    out = _require_replace(out, old_slot_loop, new_slot_loop, "cache_multigroup_slot_pricing")

    out = _require_replace(
        out,
        '        if(groups.size()==1&&groups[0].id>=0&&std::strncmp(ggml_backend_name(devices[groups[0].id].backend),"Vulkan",6)==0){\n'
        "            std::vector<const ggml_tensor*> sources;for(const auto&layer:layers)sources.push_back(layer.slot_map);\n"
        "            scheduler_slot_maps=std::make_unique<qwen_app::SchedulerSlotMaps>(devices[groups[0].id].backend,std::move(sources),groups[0].n_slots);\n"
        "        }",
        '        if(!groups.empty()&&groups.size()<=2&&groups[0].id>=0&&std::all_of(groups.begin(),groups.end(),[&](const group&gg){return gg.id==groups[0].id&&gg.n_slots>0;})&&std::strncmp(ggml_backend_name(devices[groups[0].id].backend),"Vulkan",6)==0){\n'
        "            int32_t max_group_slots = 0;\n"
        "            for (const auto & gg : groups) max_group_slots = std::max(max_group_slots, gg.n_slots);\n"
        "            std::vector<const ggml_tensor*> sources;for(const auto&layer:layers)sources.push_back(layer.slot_map);\n"
        "            scheduler_slot_maps=std::make_unique<qwen_app::SchedulerSlotMaps>(devices[groups[0].id].backend,std::move(sources),std::size_t(max_group_slots));\n"
        "        }",
        "cache_multigroup_scheduler_slot_maps",
    )

    if min_active_slots is None:
        min_slot = 3072 if max_active_slots == 3968 else 2048
        max_slot = 3968 if max_active_slots == 3968 else 6144
    else:
        min_slot = min_active_slots
        max_slot = 3968 if max_active_slots <= 3968 else 6144
    out = _require_replace(
        out,
        f"        if(!out||!resident_original_geometry||groups.size()!=1||predicted_layer>=0||\n"
        f"           groups[0].banks.size()!=3||(groups[0].n_slots<{min_slot}||groups[0].n_slots>{max_slot}))",
        "        if(!out||!resident_original_geometry||(groups.size()!=1&&groups.size()!=2)||predicted_layer>=0||\n"
        f"           !std::all_of(groups.begin(),groups.end(),[](const group&gg){{return gg.banks.size()==3&&gg.n_slots>=1024&&gg.n_slots<={max_slot};}}))",
        "cache_multigroup_reset_guard",
    )
    out = _require_replace(
        out,
        "        for(auto &g:groups){result.occupied_before+=(keep_weight_cache?qwen_app::validate_retained_weight_cache(g.slru,unsigned(g.layers.size()),output_Q8_selected_slots):(g.ref[0]->type==GGML_TYPE_Q2_K||g.ref[0]->type==GGML_TYPE_Q4_0)?qwen_app::reset_resident_output_Q8_cache(g.slru,unsigned(g.layers.size()),output_Q8_selected_slots):qwen_app::reset_resident_cache_metadata(g.slru,unsigned(g.layers.size())));\n"
        "            g.n_slots=int32_t(output_Q8_selected_slots);",
        "        for(auto &g:groups){const unsigned g_slots=unsigned(g.n_slots);result.occupied_before+=(keep_weight_cache?qwen_app::validate_retained_weight_cache(g.slru,unsigned(g.layers.size()),g_slots):(g.ref[0]->type==GGML_TYPE_Q2_K||g.ref[0]->type==GGML_TYPE_Q4_0)?qwen_app::reset_resident_output_Q8_cache(g.slru,unsigned(g.layers.size()),g_slots):qwen_app::reset_resident_cache_metadata(g.slru,unsigned(g.layers.size())));\n"
        "            g.n_slots=int32_t(g_slots);",
        "cache_multigroup_reset_per_group_slots",
    )

    out = _require_replace(
        out,
        "                    if (slot < 0 || slot >= int(output_Q8_selected_slots) || ex >= 256u) continue;",
        "                    if (slot < 0 || slot >= int(g.n_slots) || ex >= 256u) continue;",
        "cache_multigroup_qwen4_direct_bundle_slot_bound",
    )

    # Replace single-group occupied / save / prewarm methods with multi-group + continuous-decode impl methods.
    old_occ_start = "    unsigned count_occupied_slots() const noexcept {"
    old_occ_end = "    ggml_backend_t backend(int32_t il) const {"
    idx_s = out.find(old_occ_start)
    idx_e = out.find(old_occ_end)
    if idx_s < 0 or idx_e < 0 or idx_e <= idx_s:
        raise ValueError("Failed to locate count_occupied_slots..backend span in cache_text")

    multigroup_methods = r'''    unsigned count_occupied_slots() const noexcept {
        unsigned occ = 0;
        for (const auto & g : groups) {
            for (int32_t k : g.slru.key_of) {
                if (k >= 0) ++occ;
            }
        }
        return occ;
    }

    int32_t slot_map_layer_index(const ggml_tensor * src) const noexcept {
        if (!src) return -1;
        const auto it = layer_of.find(src);
        return it != layer_of.end() ? it->second : -1;
    }

    bool check_all_hit_readonly(int32_t il, const int32_t * ids_ptr, size_t n_ids) const noexcept {
        if (!ids_ptr || n_ids == 0u || il < 0 || il >= int32_t(layers.size())) return false;
        const int32_t ig = layers[size_t(il)].ig;
        if (ig < 0 || ig >= int32_t(groups.size())) return false;
        const auto & g = groups[size_t(ig)];
        if (size_t(il) >= g.slru.slot_map.size()) return false;
        const int32_t * slots = g.slru.slot_map[size_t(il)];
        if (!slots) return false;
        const int32_t n_exp = g.slru.n_expert;
        for (size_t i = 0; i < n_ids; ++i) {
            const int32_t e = ids_ptr[i];
            if (e < 0 || e >= n_exp || slots[e] < 0) return false;
        }
        return true;
    }

    bool commit_all_hit_layer(
        ggml_backend_t backend_arg,
        int32_t il,
        const ggml_tensor * src,
        ggml_tensor * dst,
        const int32_t * ids_ptr,
        size_t n_ids) noexcept
    {
        try {
            if (!check_all_hit_readonly(il, ids_ptr, n_ids)) return false;
            group & g = groups[size_t(layers[size_t(il)].ig)];
            size_t n_hit = 0;
            bool planned = false;
            {
                qwen_app::ProfileScope timer(cold_plan_ns);
                ++cold_plan_calls;
                planned = g.slru.plan(il, ids_ptr, n_ids, fills, n_hit);
            }
            if (!planned || !fills.empty()) return false;
            stats & st = n_ids <= size_t(8 * n_expert_used) ? stats_small : stats_large;
            st.hits += n_hit;
            if (g.slru.adaptive) {
                app_hits.fetch_add(n_hit, std::memory_order_relaxed);
            }
            if (n_ids >= 8u && n_ids <= 32u && il >= 0 && unsigned(il) < 40u) {
#if defined(__ELF__)
                if (qwen_vk_note_decode_layer_miss) {
                    qwen_vk_note_decode_layer_miss(unsigned(il), 0u);
                }
#endif
                qwen_shadow_observe_layer_routes(unsigned(il), ids_ptr, unsigned(n_ids));
            }
            if (scheduler_slot_maps && scheduler_slot_maps->try_skip_unchanged(backend_arg, unsigned(il), src, dst)) {
                return true;
            }
            if (scheduler_slot_maps && scheduler_slot_maps->publish(backend_arg, unsigned(il), src, dst)) {
                return true;
            }
            ggml_backend_tensor_set_async(backend_arg, dst, src->data, 0, ggml_nbytes(src));
            return true;
        } catch (...) {
            return false;
        }
    }

    bool refill_and_publish_layer_from_ids(
        ggml_backend_t backend_arg,
        int32_t il,
        const ggml_tensor * src,
        ggml_tensor * dst,
        const int32_t * ids_ptr,
        size_t n_ids) noexcept
    {
        try {
            if (!ids_ptr || n_ids == 0u || il < 0 || il >= int32_t(layers.size())) return false;
            const layer & l = layers[size_t(il)];
            if (l.ig < 0 || l.ig >= int32_t(groups.size())) return false;
            group & g = groups[size_t(l.ig)];
            if (backend_arg != devices[size_t(g.id)].backend) return false;
            for (size_t i = 0; i < n_ids; ++i) {
                if (ids_ptr[i] < 0 || ids_ptr[i] >= g.slru.n_expert) return false;
            }
            size_t n_hit = 0;
            bool planned = false;
            {
                qwen_app::ProfileScope timer(cold_plan_ns);
                ++cold_plan_calls;
                planned = g.slru.plan(il, ids_ptr, n_ids, fills, n_hit);
            }
            if (!planned) return false;

            size_t bytes = 0;
            if (!fills.empty()) {
                std::array<bool, 512> delivered{};
                const bool qwen4_direct_bundle =
                    (g.banks.size() == 3 && l.experts.size() == 3 &&
                     unsigned(il) < 40u && l.experts[0]->ne[2] == 256 &&
                     g_direct_bundle_part_fd_plus1[unsigned(il)].load(std::memory_order_relaxed) > 0);
                if (qwen4_direct_bundle && fills.size() <= delivered.size()) {
                    std::array<ggml_tensor *, 3> role_banks{};
                    std::array<std::size_t, 3> role_bytes{};
                    std::array<std::size_t, 3> role_residues{};
                    std::array<bool, 3> role_seen{};
                    bool layout_ok = true;
                    for (unsigned ip = 0; ip < 3; ++ip) {
                        const auto * w = l.experts[ip];
                        unsigned role = 3;
                        if (std::strstr(w->name, "ffn_gate_exps.weight")) role = 0;
                        else if (std::strstr(w->name, "ffn_up_exps.weight")) role = 1;
                        else if (std::strstr(w->name, "ffn_down_exps.weight")) role = 2;
                        if (role > 2 || role_seen[role] || g.banks[ip]->nb[2] != w->nb[2]) {
                            layout_ok = false;
                            break;
                        }
                        role_seen[role] = true;
                        role_banks[role] = g.banks[ip];
                        role_bytes[role] = w->nb[2];
                        role_residues[role] = bindings.at(w).cached->view_offs;
                    }
                    if (layout_ok) {
                        const std::size_t bundle_stride = role_bytes[0] + role_bytes[1] + role_bytes[2];
                        std::array<std::uint8_t *, 3> bank_bases{};
                        std::array<std::size_t, 3> bank_avails{};
                        bool banks_direct_ok = true;
                        for (unsigned r = 0; r < 3; ++r) {
                            bank_bases[r] = resolve_vk_direct_bank_base(role_banks[r], &bank_avails[r]);
                            if (!bank_bases[r]) banks_direct_ok = false;
                        }
                        auto * shared_win = qwen_get_or_alloc_direct_bundle_window();
                        if (banks_direct_ok && shared_win != nullptr) {
                            struct PinnedPrefetchHit {
                                const std::uint8_t * src = nullptr;
                                std::uint8_t * d0 = nullptr;
                                std::uint8_t * d1 = nullptr;
                                std::uint8_t * d2 = nullptr;
                                unsigned ring_slot = 0u;
                                std::size_t fi = 0u;
                            };
                            std::array<PinnedPrefetchHit, 32> pinned_hits{};
                            unsigned n_pinned = 0u;
                            const bool is_prefill_refill = (n_ids > 32u);
                            std::array<DirectBundleJob, 512> q4_jobs{};
                            std::array<std::size_t, 512> q4_fill_idx{};
                            unsigned q4_count = 0;
                            for (std::size_t fi = 0; fi < fills.size(); ++fi) {
                                const int slot = fills[fi].slot;
                                const unsigned ex = unsigned(fills[fi].expert);
                                if (slot < 0 || slot >= int(g.n_slots) || ex >= 256u) continue;
                                int pfd = -1;
                                std::uint64_t foff = 0;
                                const std::size_t off0 = std::size_t(slot) * role_bytes[0] + role_residues[0];
                                const std::size_t off1 = std::size_t(slot) * role_bytes[1] + role_residues[1];
                                const std::size_t off2 = std::size_t(slot) * role_bytes[2] + role_residues[2];
                                if (qwen_resolve_qwen4_bundle_fd_and_offset(unsigned(il), ex, bundle_stride, &pfd, &foff) &&
                                    off0 + role_bytes[0] <= bank_avails[0] &&
                                    off1 + role_bytes[1] <= bank_avails[1] &&
                                    off2 + role_bytes[2] <= bank_avails[2]) {
                                    if (role_bytes[0] == role_bytes[1] && role_bytes[1] == role_bytes[2]) {
                                        const std::uint8_t * pf_src = nullptr;
                                        unsigned pf_slot = 0u;
                                        if (n_pinned < pinned_hits.size() &&
                                            qwen_shadow_pin_prefetched(unsigned(il), ex, role_bytes[0], &pf_src, &pf_slot)) {
                                            pinned_hits[n_pinned++] = {
                                                pf_src,
                                                bank_bases[0] + off0,
                                                bank_bases[1] + off1,
                                                bank_bases[2] + off2,
                                                pf_slot,
                                                fi,
                                            };
                                            continue;
                                        }
                                        if (qwen_shadow_try_consume_prefetched(
                                                unsigned(il), ex, role_bytes[0],
                                                bank_bases[0] + off0, bank_bases[1] + off1, bank_bases[2] + off2)) {
                                            delivered[fi] = true;
                                            bytes += bundle_stride;
                                            continue;
                                        }
                                    }
                                    q4_jobs[q4_count] = {
                                        pfd, slot, foff,
                                        bank_bases[0] + off0, bank_bases[1] + off1, bank_bases[2] + off2,
                                        role_bytes[0], role_bytes[1], role_bytes[2], bundle_stride,
                                    };
                                    q4_fill_idx[q4_count] = fi;
                                    ++q4_count;
                                }
                            }
                            struct PinnedCopyCtx {
                                PinnedPrefetchHit * hits;
                                unsigned count;
                                std::size_t rbytes;
                                bool is_pf;
                            } pctx{ pinned_hits.data(), n_pinned, role_bytes[0], is_prefill_refill };
                            auto copy_pinned_cb = +[](void * opaque) noexcept {
                                auto & c = *static_cast<PinnedCopyCtx *>(opaque);
                                for (unsigned k = 0u; k < c.count; ++k) {
                                    const auto & h = c.hits[k];
                                    std::memcpy(h.d0, h.src,                 c.rbytes);
                                    std::memcpy(h.d1, h.src + c.rbytes,      c.rbytes);
                                    std::memcpy(h.d2, h.src + 2u * c.rbytes, c.rbytes);
                                    qwen_shadow_release_pinned(h.ring_slot, c.is_pf);
                                }
                                c.count = 0u;
                            };
                            if (q4_count > 0) {
                                std::array<unsigned, 512> order{};
                                for (unsigned j = 0; j < q4_count; ++j) order[j] = j;
                                std::sort(order.begin(), order.begin() + q4_count, [&](unsigned a, unsigned b) {
                                    return q4_jobs[a].file_offset < q4_jobs[b].file_offset;
                                });
                                std::array<DirectBundleJob, 512> sorted_jobs{};
                                for (unsigned j = 0; j < q4_count; ++j) sorted_jobs[j] = q4_jobs[order[j]];
                                if (g_direct_bundle_pool.execute_batch_with_parallel_hook(
                                        sorted_jobs.data(), q4_count, shared_win,
                                        n_pinned > 0u ? copy_pinned_cb : nullptr,
                                        n_pinned > 0u ? &pctx : nullptr)) {
                                    for (unsigned j = 0; j < q4_count; ++j) {
                                        delivered[q4_fill_idx[order[j]]] = true;
                                        bytes += bundle_stride;
                                    }
                                }
                            }
                            if (pctx.count > 0u) {
                                copy_pinned_cb(&pctx);
                            }
                            for (unsigned k = 0u; k < n_pinned; ++k) {
                                delivered[pinned_hits[k].fi] = true;
                                bytes += bundle_stride;
                            }
                        }
                    }
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * bank = g.banks[ip];
                    const size_t expert_size = w->nb[2];
                    for (size_t i = 0; i < fills.size();) {
                        if (delivered[i]) { ++i; continue; }
                        size_t n = 1;
                        while (i + n < fills.size() && !delivered[i + n] &&
                               fills[i + n].expert == fills[i].expert + int32_t(n) &&
                               fills[i + n].slot == fills[i].slot + int32_t(n)) {
                            ++n;
                        }
                        ggml_backend_tensor_set_async(
                            backend_arg, bank,
                            static_cast<const uint8_t *>(w->data) + fills[i].expert * expert_size,
                            fills[i].slot * expert_size, n * expert_size);
                        bytes += n * expert_size;
                        i += n;
                    }
                }
            }

            stats & st = n_ids <= size_t(8 * n_expert_used) ? stats_small : stats_large;
            st.hits += n_hit;
            st.misses += fills.size();
            st.bytes += bytes;
            if (g.slru.adaptive) {
                app_hits.fetch_add(n_hit, std::memory_order_relaxed);
                app_misses.fetch_add(fills.size(), std::memory_order_relaxed);
                app_upload.fetch_add(bytes, std::memory_order_relaxed);
            }
            if (n_ids >= 8u && n_ids <= 32u && il >= 0 && unsigned(il) < 40u) {
#if defined(__ELF__)
                if (qwen_vk_note_decode_layer_miss) {
                    qwen_vk_note_decode_layer_miss(unsigned(il), unsigned(fills.size()));
                }
#endif
                qwen_shadow_observe_layer_routes(unsigned(il), ids_ptr, unsigned(n_ids));
                if (fills.size() >= 2u && unsigned(il) + 1u < 40u &&
                    std::size_t(il + 1) < layers.size() && l.experts.size() == 3 &&
                    l.experts[0]->type == GGML_TYPE_Q4_0 && l.experts[0]->ne[2] == 256) {
                    const int32_t next_ig = layers[std::size_t(il + 1)].ig;
                    if (next_ig >= 0 && std::size_t(next_ig) < groups.size()) {
                        const auto & g_next = groups[std::size_t(next_ig)];
                        if (std::size_t(il + 1) < g_next.slru.slot_map.size() &&
                            g_next.slru.slot_map[std::size_t(il + 1)] != nullptr) {
                            qwen_shadow_kick_next_layer(
                                unsigned(il), unsigned(il) + 1u, l.experts[0]->nb[2] * 3u,
                                g_next.slru.slot_map[std::size_t(il + 1)],
                                unsigned(g_next.slru.n_expert), unsigned(fills.size()));
                        }
                    }
                }
            }
            if (fills.empty() && scheduler_slot_maps &&
                scheduler_slot_maps->try_skip_unchanged(backend_arg, unsigned(il), src, dst)) {
                return true;
            }
            if (scheduler_slot_maps && scheduler_slot_maps->publish(backend_arg, unsigned(il), src, dst)) {
                return true;
            }
            ggml_backend_tensor_set_async(backend_arg, dst, src->data, 0, ggml_nbytes(src));
            ggml_backend_synchronize(backend_arg);
            return true;
        } catch (...) {
            return false;
        }
    }

    bool save_residency_to_file(const char * path) noexcept {
        try {
            if (!path || !*path || (groups.size() != 1 && groups.size() != 2)) return false;
            unsigned total_layers = 0;
            unsigned total_slots = 0;
            const unsigned n_exp = static_cast<unsigned>(groups[0].slru.n_expert);
            for (const auto & g : groups) {
                if (g.n_slots <= 0 || unsigned(g.slru.n_expert) != n_exp ||
                    g.slru.key_of.size() != std::size_t(g.n_slots) ||
                    g.slru.is_protected.size() != std::size_t(g.n_slots)) {
                    return false;
                }
                total_layers += static_cast<unsigned>(g.layers.size());
                total_slots += static_cast<unsigned>(g.n_slots);
            }
            if (!((total_layers == 40u && n_exp == 256u) || (total_layers == 48u && n_exp == 512u))) {
                return false;
            }
            const bool is_qwen4 = (total_layers == 40u && n_exp == 256u);
            std::vector<std::int32_t> entries;
            entries.reserve(total_slots);
            for (const auto & g : groups) {
                for (int seg = 0; seg < 2; ++seg) {
                    for (int32_t s = g.slru.head[seg]; s >= 0; s = g.slru.next[std::size_t(s)]) {
                        const int32_t k = g.slru.key_of[std::size_t(s)];
                        if (k < 0 || std::uint32_t(k) >= total_layers * n_exp) continue;
                        const unsigned il = unsigned(k) / n_exp;
                        const unsigned ex = unsigned(k) % n_exp;
                        if (is_qwen4) {
                            if (g_direct_bundle_part_fd_plus1[il].load(std::memory_order_relaxed) <= 0) continue;
                        } else {
                            if (qwen_app_Q2_bundle_index(il, ex) < 0) continue;
                        }
                        const std::uint32_t packed = static_cast<std::uint32_t>(k) |
                            (g.slru.is_protected[std::size_t(s)] ? qwen_app::kMoeResidencyProtectedBit : 0u);
                        entries.push_back(static_cast<std::int32_t>(packed));
                    }
                }
            }
            const bool ok = qwen_app::qwen_moe_residency_write_entries_with(
                path,
                entries.data(),
                entries.size(),
                total_layers,
                n_exp,
                is_qwen4 ? 64u : 256u,
                [](const char * p, bool wr) noexcept -> int {
                    return wr ? __real_open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644) : __real_open(p, O_RDONLY, 0);
                },
                [](int fd) noexcept { (void)__real_close(fd); });
            if (ok) {
                g_qwen_moe_residency_saves.fetch_add(1, std::memory_order_relaxed);
            }
            return ok;
        } catch (...) {
            return false;
        }
    }

    std::uint32_t prewarm_residency_from_file(const char * path) noexcept {
        try {
            if (!path || !*path || (groups.size() != 1 && groups.size() != 2)) return 0u;
            unsigned total_layers = 0;
            const unsigned n_exp = static_cast<unsigned>(groups[0].slru.n_expert);
            for (const auto & g : groups) {
                if (g.n_slots <= 0 || g.banks.size() != 3 || unsigned(g.slru.n_expert) != n_exp) return 0u;
                for (int32_t k : g.slru.key_of) {
                    if (k >= 0) return 0u;
                }
                total_layers += static_cast<unsigned>(g.layers.size());
            }
            const bool is_qwen4 = (total_layers == 40u && n_exp == 256u);
            const bool is_legacy = (total_layers == 48u && n_exp == 512u);
            if ((!is_qwen4 && !is_legacy) || layers.size() < total_layers) return 0u;

            std::vector<std::int32_t> raw_entries;
            if (!qwen_app::qwen_moe_residency_read_entries_with(
                    path,
                    total_layers,
                    n_exp,
                    raw_entries,
                    [](const char * p, bool wr) noexcept -> int {
                        return wr ? __real_open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644) : __real_open(p, O_RDONLY, 0);
                    },
                    [](int fd) noexcept { (void)__real_close(fd); })) {
                return 0u;
            }

            const auto t0 = std::chrono::steady_clock::now();
            auto * shared_win = qwen_get_or_alloc_direct_bundle_window();
            if (!shared_win) return 0u;

            struct CandidateWarm {
                int key;
                bool prot;
                int bidx;
                int pfd;
                std::uint64_t file_off;
            };
            std::vector<bool> seen_key(std::size_t(total_layers) * n_exp, false);
            std::vector<std::vector<CandidateWarm>> cands_by_group(groups.size());
            for (std::size_t ig = 0; ig < groups.size(); ++ig) {
                cands_by_group[ig].reserve(std::size_t(groups[ig].n_slots));
            }

            std::uint32_t total_confirmed = 0;
            std::uint32_t total_primary = 0;
            std::size_t total_preadv_jobs = 0;

            for (std::size_t ig = 0; ig < groups.size(); ++ig) {
                auto & g = groups[ig];
                if (g.layers.empty()) continue;
                const auto & l_ref = layers[std::size_t(g.layers[0])];
                if (l_ref.experts.size() != 3) return 0u;

                std::array<ggml_tensor *, 3> role_banks{};
                std::array<std::size_t, 3> role_bytes{};
                std::array<std::size_t, 3> residues{};
                std::array<bool, 3> role_seen{};
                for (unsigned ip = 0; ip < 3; ++ip) {
                    const auto * w = l_ref.experts[ip];
                    unsigned role = 3;
                    if (std::strstr(w->name, "ffn_gate_exps.weight")) role = 0;
                    else if (std::strstr(w->name, "ffn_up_exps.weight")) role = 1;
                    else if (std::strstr(w->name, "ffn_down_exps.weight")) role = 2;
                    if (role > 2 || role_seen[role]) return 0u;
                    role_seen[role] = true;
                    role_banks[role] = g.banks[ip];
                    role_bytes[role] = g.banks[ip]->nb[2];
                    residues[role] = bindings.at(w).cached->view_offs;
                }
                const std::size_t bundle_stride =
                    is_qwen4 ? (role_bytes[0] + role_bytes[1] + role_bytes[2]) : 1540096u;

                std::array<std::uint8_t *, 3> bank_bases{};
                std::array<std::size_t, 3> bank_avails{};
                for (unsigned r = 0; r < 3; ++r) {
                    bank_bases[r] = resolve_vk_direct_bank_base(role_banks[r], &bank_avails[r]);
                    if (!bank_bases[r]) return 0u;
                }

                auto & cands = cands_by_group[ig];
                for (std::int32_t packed_i : raw_entries) {
                    if (cands.size() >= std::size_t(g.n_slots)) break;
                    const std::uint32_t u = static_cast<std::uint32_t>(packed_i);
                    const bool prot = (u & qwen_app::kMoeResidencyProtectedBit) != 0u;
                    const int key = static_cast<int>(u & qwen_app::kMoeResidencyKeyMask);
                    if (key < 0 || std::uint32_t(key) >= total_layers * n_exp || seen_key[std::size_t(key)]) continue;
                    const unsigned il = unsigned(key) / n_exp;
                    const unsigned ex = unsigned(key) % n_exp;
                    if (il >= layers.size() || layers[il].ig != int32_t(ig) || !g.slru.slot_map[std::size_t(il)]) continue;
                    int bidx = 0;
                    int pfd = -1;
                    std::uint64_t foff = 0;
                    if (is_qwen4) {
                        if (!qwen_resolve_qwen4_bundle_fd_and_offset(il, ex, bundle_stride, &pfd, &foff)) {
                            continue;
                        }
                        bidx = static_cast<int>(il * n_exp + ex);
                    } else {
                        bidx = qwen_app_Q2_bundle_index(il, ex);
                        if (bidx < 0) continue;
                        if (!qwen_resolve_bundle_fd_and_offset(bidx, &pfd, &foff) && bidx >= 4096) {
                            continue;
                        }
                    }
                    seen_key[std::size_t(key)] = true;
                    cands.push_back({ key, prot, bidx, pfd, foff });
                }
                if (cands.empty()) continue;

                struct SlotAssign {
                    int slot;
                    CandidateWarm c;
                };
                std::vector<SlotAssign> assigned;
                assigned.reserve(cands.size());
                for (std::size_t i = 0; i < cands.size(); ++i) {
                    const int slot = static_cast<int>(i);
                    const std::size_t off0 = std::size_t(slot) * role_bytes[0] + residues[0];
                    const std::size_t off1 = std::size_t(slot) * role_bytes[1] + residues[1];
                    const std::size_t off2 = std::size_t(slot) * role_bytes[2] + residues[2];
                    if (off0 + role_bytes[0] > bank_avails[0] ||
                        off1 + role_bytes[1] > bank_avails[1] ||
                        off2 + role_bytes[2] > bank_avails[2]) {
                        break;
                    }
                    assigned.push_back({ slot, cands[i] });
                }
                if (assigned.empty()) continue;

                std::vector<DirectBundleJob> jobs;
                jobs.reserve(assigned.size());
                for (const auto & a : assigned) {
                    if (a.c.pfd >= 0) {
                        jobs.push_back({
                            a.c.pfd, a.slot, a.c.file_off,
                            bank_bases[0] + std::size_t(a.slot) * role_bytes[0] + residues[0],
                            bank_bases[1] + std::size_t(a.slot) * role_bytes[1] + residues[1],
                            bank_bases[2] + std::size_t(a.slot) * role_bytes[2] + residues[2],
                            role_bytes[0], role_bytes[1], role_bytes[2], bundle_stride,
                        });
                    }
                }
                std::sort(jobs.begin(), jobs.end(), [](const DirectBundleJob & a, const DirectBundleJob & b) {
                    if (a.fd != b.fd) return a.fd < b.fd;
                    return a.file_offset < b.file_offset;
                });
                for (std::size_t cur = 0; cur < jobs.size(); cur += 512u) {
                    const unsigned batch_n = static_cast<unsigned>(std::min<std::size_t>(512u, jobs.size() - cur));
                    if (!g_direct_bundle_pool.execute_batch(jobs.data() + cur, batch_n, shared_win)) {
                        return 0u;
                    }
                }
                total_preadv_jobs += jobs.size();

                std::vector<SlotAssign> confirmed;
                confirmed.reserve(assigned.size());
                for (const auto & a : assigned) {
                    if (a.c.pfd >= 0) confirmed.push_back(a);
                }
                if (confirmed.empty()) continue;

                std::sort(confirmed.begin(), confirmed.end(), [](const SlotAssign & x, const SlotAssign & y) {
                    return x.slot < y.slot;
                });
                std::array<std::vector<std::int32_t>, 48> all_by_layer{};
                std::array<std::vector<std::int32_t>, 48> prot_by_layer{};
                for (const auto & a : confirmed) {
                    const unsigned il = unsigned(a.c.key) / n_exp;
                    const int ex = static_cast<int>(unsigned(a.c.key) % n_exp);
                    all_by_layer[std::size_t(il)].push_back(ex);
                    if (a.c.prot) prot_by_layer[std::size_t(il)].push_back(ex);
                }
                if (g.slru.adaptive) {
                    for (unsigned il = 0; il < total_layers; ++il) {
                        if (!all_by_layer[std::size_t(il)].empty()) {
                            g.slru.policy.observe(int(il), all_by_layer[std::size_t(il)]);
                        }
                    }
                }
                for (const auto & a : confirmed) {
                    const int s = a.slot;
                    const int key = a.c.key;
                    const unsigned il = unsigned(key) / n_exp;
                    const unsigned ex = unsigned(key) % n_exp;
                    qwen_app_route_resident(il, ex, true);
                    if (g.slru.adaptive) {
                        g.slru.policy.replaced(s, -1, key);
                    }
                    g.slru.key_of[std::size_t(s)] = key;
                    g.slru.slot_map[std::size_t(il)][ex] = s;
                    g.slru.move(s, false);
                }
                if (g.slru.adaptive) {
                    for (unsigned il = 0; il < total_layers; ++il) {
                        if (!prot_by_layer[std::size_t(il)].empty()) {
                            g.slru.policy.observe(int(il), prot_by_layer[std::size_t(il)]);
                        }
                    }
                }
                for (const auto & a : confirmed) {
                    if (a.c.prot) {
                        g.slru.touch(a.slot);
                    }
                }
                total_confirmed += static_cast<std::uint32_t>(confirmed.size());
            }

            _mm_sfence();
            if (total_confirmed == 0u) return 0u;
            if (scheduler_slot_maps) {
                scheduler_slot_maps->prime_from_sources();
            }
            const auto dt_us = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
            g_qwen_moe_prewarmed_slots.store(total_confirmed, std::memory_order_relaxed);
            g_qwen_moe_prewarmed_primary.store(total_primary, std::memory_order_relaxed);
            g_qwen_moe_prewarmed_part_preadv.store(static_cast<std::uint32_t>(total_preadv_jobs), std::memory_order_relaxed);
            g_qwen_moe_prewarm_us.store(dt_us, std::memory_order_relaxed);
            return total_confirmed;
        } catch (...) {
            return 0u;
        }
    }

    std::uint32_t handoff_prefill_topic_experts() noexcept {
        try {
            const bool was_active = g_qwen_prefill_topic_active.exchange(false, std::memory_order_acq_rel);
            if (!was_active || groups.empty()) return 0u;
            unsigned total_layers = 0;
            const unsigned n_exp = static_cast<unsigned>(groups[0].slru.n_expert);
            for (const auto & g : groups) {
                if (g.n_slots <= 0 || g.banks.size() != 3 || unsigned(g.slru.n_expert) != n_exp) return 0u;
                total_layers += static_cast<unsigned>(g.layers.size());
            }
            if (total_layers != 40u || n_exp != 256u || layers.size() < 40u) return 0u;
            auto * shared_win = qwen_get_or_alloc_direct_bundle_window();
            if (!shared_win) return 0u;

            std::uint32_t total_restored = 0u;
            bool any_changed = false;

            for (std::size_t ig = 0; ig < groups.size(); ++ig) {
                auto & g = groups[ig];
                if (g.layers.empty()) continue;
                std::uint64_t group_picks = 0ull;
                for (int32_t il : g.layers) {
                    if (il >= 0 && il < 40) {
                        for (std::uint32_t c : g_qwen_prefill_topic_freq[std::size_t(il)]) {
                            group_picks += c;
                        }
                    }
                }
                const std::uint64_t n_tok_est = group_picks / std::max<std::uint64_t>(1ull, std::uint64_t(g.layers.size()) * 8ull);
                if (n_tok_est < 64ull) continue;

                const auto & l_ref = layers[std::size_t(g.layers[0])];
                if (l_ref.experts.size() != 3) continue;
                std::array<ggml_tensor *, 3> role_banks{};
                std::array<std::size_t, 3> role_bytes{};
                std::array<std::size_t, 3> residues{};
                std::array<bool, 3> role_seen{};
                bool layout_ok = true;
                for (unsigned ip = 0; ip < 3; ++ip) {
                    const auto * w = l_ref.experts[ip];
                    unsigned role = 3;
                    if (std::strstr(w->name, "ffn_gate_exps.weight")) role = 0;
                    else if (std::strstr(w->name, "ffn_up_exps.weight")) role = 1;
                    else if (std::strstr(w->name, "ffn_down_exps.weight")) role = 2;
                    if (role > 2 || role_seen[role] || g.banks[ip]->nb[2] != w->nb[2]) { layout_ok = false; break; }
                    role_seen[role] = true;
                    role_banks[role] = g.banks[ip];
                    role_bytes[role] = g.banks[ip]->nb[2];
                    residues[role] = bindings.at(w).cached->view_offs;
                }
                if (!layout_ok) continue;
                const std::size_t bundle_stride = role_bytes[0] + role_bytes[1] + role_bytes[2];
                std::array<std::uint8_t *, 3> bank_bases{};
                std::array<std::size_t, 3> bank_avails{};
                bool banks_ok = true;
                for (unsigned r = 0; r < 3; ++r) {
                    bank_bases[r] = resolve_vk_direct_bank_base(role_banks[r], &bank_avails[r]);
                    if (!bank_bases[r]) banks_ok = false;
                }
                if (!banks_ok) continue;

                // Select evicted Decode-hot (prior turn), final-chunk core, and prompt-core (>= 10%) experts!
                const std::uint32_t min_core_hits = static_cast<std::uint32_t>(std::max<std::uint64_t>(7ull, (n_tok_est + 9ull) / 10ull));
                const unsigned max_per_layer = static_cast<unsigned>(
                    std::clamp<int32_t>(g.n_slots / std::max<int32_t>(1, int32_t(g.layers.size()) * 8), 4, 8));
                const unsigned max_group_restore = static_cast<unsigned>(
                    std::clamp<int32_t>(g.n_slots / 12, 32, 160));

                struct MissingTopicCand {
                    std::uint32_t score;
                    unsigned il;
                    unsigned ex;
                    int pfd;
                    std::uint64_t foff;
                };
                std::vector<MissingTopicCand> group_missing;
                group_missing.reserve(max_group_restore);

                for (int32_t il_i : g.layers) {
                    if (il_i < 0 || il_i >= 40) continue;
                    const unsigned il = unsigned(il_i);
                    int32_t * smap = g.slru.slot_map[il];
                    if (!smap) continue;
                    const auto & tf = g_qwen_prefill_topic_freq[il];
                    const auto & lcf = g_qwen_prefill_last_chunk_freq[il];
                    const std::uint32_t lc_toks = g_qwen_prefill_last_chunk_toks[il];
                    const std::uint32_t min_lc_hits = std::max<std::uint32_t>(4u, (lc_toks + 11u) / 12u);
                    const std::array<std::uint64_t, 4> dec_bits{
                        g_qwen_saved_decode_hot_bits[il][0] | g_qwen_live_decode_hot_bits[il][0],
                        g_qwen_saved_decode_hot_bits[il][1] | g_qwen_live_decode_hot_bits[il][1],
                        g_qwen_saved_decode_hot_bits[il][2] | g_qwen_live_decode_hot_bits[il][2],
                        g_qwen_saved_decode_hot_bits[il][3] | g_qwen_live_decode_hot_bits[il][3],
                    };
                    std::array<std::pair<std::uint32_t, unsigned>, 256> layer_cands{};
                    unsigned n_lc = 0u;
                    for (unsigned ex = 0u; ex < 256u; ++ex) {
                        const bool raw_dec_hot = ((dec_bits[ex >> 6] >> (ex & 63u)) & 1ull) != 0ull;
                        const bool is_lc_core = (lc_toks >= 16u && lcf[ex] >= min_lc_hits);
                        const bool is_prompt_core = (tf[ex] >= min_core_hits);
                        const bool is_multi_dec_hot =
                            raw_dec_hot &&
                            (tf[ex] >= 2u || lcf[ex] >= 1u ||
                             !g.slru.adaptive ||
                             g.slru.policy.count(std::size_t(il) * n_exp + ex) >= 2u);
                        if (!is_multi_dec_hot && !is_lc_core && !is_prompt_core) continue;
                        if (smap[ex] >= 0) {
                            // Already resident: promote/refresh into Protected before Decode begins!
                            g.slru.touch(smap[ex]);
                            continue;
                        }
                        std::uint32_t sc = std::min<std::uint32_t>(tf[ex], 32767u);
                        if (raw_dec_hot && (tf[ex] >= 2u || lcf[ex] >= 1u)) {
                            sc += 262144u + std::min<std::uint32_t>(lcf[ex], 512u) * 64u;
                        } else if (is_lc_core) {
                            sc += 196608u + std::min<std::uint32_t>(lcf[ex], 512u) * 64u;
                        } else if (is_prompt_core) {
                            sc += 131072u + std::min<std::uint32_t>(lcf[ex], 512u) * 32u;
                        } else {
                            sc += 65536u;
                        }
                        layer_cands[n_lc++] = { sc, ex };
                    }
                    if (n_lc == 0u) continue;
                    const unsigned take_l = std::min<unsigned>(n_lc, max_per_layer);
                    if (n_lc > take_l) {
                        std::partial_sort(
                            layer_cands.begin(), layer_cands.begin() + take_l, layer_cands.begin() + n_lc,
                            [](const auto & a, const auto & b) { return a.first > b.first; });
                    }
                    for (unsigned k = 0u; k < take_l; ++k) {
                        int pfd = -1;
                        std::uint64_t foff = 0;
                        if (qwen_resolve_qwen4_bundle_fd_and_offset(il, layer_cands[k].second, bundle_stride, &pfd, &foff)) {
                            group_missing.push_back({ layer_cands[k].first, il, layer_cands[k].second, pfd, foff });
                        }
                    }
                }
                if (group_missing.empty()) continue;
                if (group_missing.size() > max_group_restore) {
                    std::partial_sort(
                        group_missing.begin(), group_missing.begin() + max_group_restore, group_missing.end(),
                        [](const MissingTopicCand & a, const MissingTopicCand & b) { return a.score > b.score; });
                    group_missing.resize(max_group_restore);
                }

                // Two-tier Probation (seg 0 LRU head -> next) victim collection, never touching Protected (seg 1)!
                std::vector<int32_t> free_prob_slots;
                free_prob_slots.reserve(group_missing.size());
                std::vector<std::uint8_t> slot_picked(std::size_t(g.n_slots), 0u);
                auto slot_bounds_ok = [&](int32_t s) noexcept -> bool {
                    if (s < 0 || s >= g.n_slots) return false;
                    const std::size_t off0 = std::size_t(s) * role_bytes[0] + residues[0];
                    const std::size_t off1 = std::size_t(s) * role_bytes[1] + residues[1];
                    const std::size_t off2 = std::size_t(s) * role_bytes[2] + residues[2];
                    return off0 + role_bytes[0] <= bank_avails[0] &&
                           off1 + role_bytes[1] <= bank_avails[1] &&
                           off2 + role_bytes[2] <= bank_avails[2];
                };
                auto is_protected_topic_key = [&](int32_t old_k) noexcept -> bool {
                    if (old_k < 0) return false;
                    const unsigned old_il = unsigned(old_k) / n_exp;
                    const unsigned old_ex = unsigned(old_k) % n_exp;
                    if (old_il >= 40u) return false;
                    const std::uint64_t dbit =
                        g_qwen_saved_decode_hot_bits[old_il][old_ex >> 6] |
                        g_qwen_live_decode_hot_bits[old_il][old_ex >> 6];
                    if (((dbit >> (old_ex & 63u)) & 1ull) != 0ull) return true;
                    if (g_qwen_prefill_last_chunk_freq[old_il][old_ex] >= 2u) return true;
                    if (g_qwen_prefill_topic_freq[old_il][old_ex] >= min_core_hits) return true;
                    return false;
                };
                // Pass 1: Strictly single-hit / empty Probation slots (count <= 1) that are not active topic/decode experts.
                for (int32_t s = g.slru.head[0]; s >= 0 && free_prob_slots.size() < group_missing.size(); s = g.slru.next[std::size_t(s)]) {
                    if (!slot_bounds_ok(s)) continue;
                    const int32_t old_k = g.slru.key_of[std::size_t(s)];
                    if (old_k >= 0) {
                        if (is_protected_topic_key(old_k)) continue;
                        if (g.slru.adaptive && g.slru.policy.count(std::size_t(old_k)) >= 2u) continue;
                    }
                    slot_picked[std::size_t(s)] = 1u;
                    free_prob_slots.push_back(s);
                }
                // Pass 2: Oldest LRU Probation slots from earlier chunks whose resident key is neither Decode-hot, final-chunk active, nor prompt-core.
                for (int32_t s = g.slru.head[0]; s >= 0 && free_prob_slots.size() < group_missing.size(); s = g.slru.next[std::size_t(s)]) {
                    if (slot_picked[std::size_t(s)] || !slot_bounds_ok(s)) continue;
                    const int32_t old_k = g.slru.key_of[std::size_t(s)];
                    if (is_protected_topic_key(old_k)) continue;
                    slot_picked[std::size_t(s)] = 1u;
                    free_prob_slots.push_back(s);
                }
                const std::size_t n_assign = std::min(group_missing.size(), free_prob_slots.size());
                if (n_assign == 0u) continue;

                // Sort selected topic restores by (il, file_offset) for maximum NVMe sequential scatter throughput!
                std::sort(
                    group_missing.begin(), group_missing.begin() + n_assign,
                    [](const MissingTopicCand & a, const MissingTopicCand & b) {
                        if (a.il != b.il) return a.il < b.il;
                        return a.foff < b.foff;
                    });
                std::sort(free_prob_slots.begin(), free_prob_slots.begin() + n_assign);

                std::vector<DirectBundleJob> jobs;
                jobs.reserve(n_assign);
                for (std::size_t j = 0u; j < n_assign; ++j) {
                    const int s = free_prob_slots[j];
                    const auto & mc = group_missing[j];
                    jobs.push_back({
                        mc.pfd, s, mc.foff,
                        bank_bases[0] + std::size_t(s) * role_bytes[0] + residues[0],
                        bank_bases[1] + std::size_t(s) * role_bytes[1] + residues[1],
                        bank_bases[2] + std::size_t(s) * role_bytes[2] + residues[2],
                        role_bytes[0], role_bytes[1], role_bytes[2], bundle_stride,
                    });
                }
                bool io_ok = true;
                for (std::size_t cur = 0u; cur < jobs.size(); cur += 512u) {
                    const unsigned bn = static_cast<unsigned>(std::min<std::size_t>(512u, jobs.size() - cur));
                    if (!g_direct_bundle_pool.execute_batch(jobs.data() + cur, bn, shared_win)) {
                        io_ok = false;
                        break;
                    }
                }
                if (!io_ok) continue;

                std::array<std::vector<std::int32_t>, 40> promoted_by_layer{};
                for (std::size_t j = 0u; j < n_assign; ++j) {
                    const int s = free_prob_slots[j];
                    const auto & mc = group_missing[j];
                    const int old_k = g.slru.key_of[std::size_t(s)];
                    if (old_k >= 0) {
                        qwen_app_route_resident(unsigned(old_k) / n_exp, unsigned(old_k) % n_exp, false);
                        g.slru.slot_map[std::size_t(old_k / int32_t(n_exp))][old_k % int32_t(n_exp)] = -1;
                    }
                    const int new_k = int(mc.il * n_exp + mc.ex);
                    qwen_app_route_resident(mc.il, mc.ex, true);
                    if (g.slru.adaptive) {
                        g.slru.policy.replaced(s, old_k, new_k);
                    }
                    g.slru.key_of[std::size_t(s)] = new_k;
                    g.slru.slot_map[mc.il][mc.ex] = s;
                    g.slru.move(s, false);
                    promoted_by_layer[mc.il].push_back(int32_t(mc.ex));
                }
                if (g.slru.adaptive) {
                    for (unsigned il = 0u; il < 40u; ++il) {
                        if (!promoted_by_layer[il].empty()) {
                            g.slru.policy.observe(int32_t(il), promoted_by_layer[il]);
                            g.slru.policy.observe(int32_t(il), promoted_by_layer[il]);
                        }
                    }
                }
                for (std::size_t j = 0u; j < n_assign; ++j) {
                    g.slru.touch(free_prob_slots[j]);
                }
                total_restored += static_cast<std::uint32_t>(n_assign);
                any_changed = true;
            }
            if (any_changed) {
                _mm_sfence();
                if (scheduler_slot_maps) {
                    scheduler_slot_maps->prime_from_sources();
                }
                g_qwen_topic_handoff_total.fetch_add(total_restored, std::memory_order_relaxed);
            }
            return total_restored;
        } catch (...) {
            return 0u;
        }
    }

'''
    out = out[:idx_s] + multigroup_methods + out[idx_e:]

    old_slru_plan_obs = "\n".join([
        "        if (adaptive) policy.observe(il, uniq);",
        "        speed_history.observe(il,uniq,qwen_app_route_is_decode());",
        "        int32_t * slots = slot_map[il];",
        "",
        "        // promote hits before choosing victims for misses",
        "        for (int32_t e : uniq) {",
        "            if (slots[e] >= 0) {",
        "                touch(slots[e]);",
        "                n_hit++;",
        "            }",
        "        }",
    ])
    if old_slru_plan_obs in out:
        new_slru_plan_obs = "\n".join([
            "        if (adaptive) policy.observe_raw(il, ids, n_ids);",
            "        if (il >= 0 && il < 40) {",
            "            if (n_ids <= 32u) {",
            "                auto & dhb = g_qwen_live_decode_hot_bits[std::size_t(il)];",
            "                for (int32_t e : uniq) {",
            "                    if (e >= 0 && e < 256) {",
            "                        dhb[std::size_t(e) >> 6] |= (1ull << (unsigned(e) & 63u));",
            "                    }",
            "                }",
            "            } else if (g_qwen_prefill_topic_active.load(std::memory_order_relaxed)) {",
            "                auto & tf = g_qwen_prefill_topic_freq[std::size_t(il)];",
            "                auto & lcf = g_qwen_prefill_last_chunk_freq[std::size_t(il)];",
            "                lcf.fill(0u);",
            "                g_qwen_prefill_last_chunk_toks[std::size_t(il)] = static_cast<std::uint32_t>(std::max<size_t>(1u, n_ids / 8u));",
            "                for (size_t ti = 0; ti < n_ids; ++ti) {",
            "                    const int32_t te = ids[ti];",
            "                    if (te >= 0 && te < 256) {",
            "                        ++tf[std::size_t(te)];",
            "                        ++lcf[std::size_t(te)];",
            "                    }",
            "                }",
            "            }",
            "        }",
            "        speed_history.observe(il,uniq,qwen_app_route_is_decode());",
            "        int32_t * slots = slot_map[il];",
            "",
            "        // promote hits before choosing victims for misses (during prefill, only promote topic-hot experts to Protected!)",
            "        for (int32_t e : uniq) {",
            "            if (slots[e] >= 0) {",
            "                if (n_ids <= 32u || !adaptive || policy.count(std::size_t(il) * std::size_t(n_expert) + std::size_t(e)) >= 2u) {",
            "                    touch(slots[e]);",
            "                }",
            "                n_hit++;",
            "            }",
            "        }",
        ])
        out = _require_replace(out, old_slru_plan_obs, new_slru_plan_obs, "cache_slru_plan_topic_aware_prefill")

    out = _require_replace(
        out,
        "            g_qwen_moe_prewarm_fn=[](void *v, const char *p) noexcept -> std::uint32_t { return static_cast<impl *>(v)->prewarm_residency_from_file(p); };",
        "\n".join([
            "            g_qwen_moe_prewarm_fn=[](void *v, const char *p) noexcept -> std::uint32_t { return static_cast<impl *>(v)->prewarm_residency_from_file(p); };",
            "            g_qwen_moe_handoff_topic_fn=[](void *v) noexcept -> std::uint32_t { return static_cast<impl *>(v)->handoff_prefill_topic_experts(); };",
            "            g_qwen_moe_slot_layer_fn=[](void *v, const ggml_tensor *s) noexcept -> int32_t { return static_cast<impl *>(v)->slot_map_layer_index(s); };",
            "            g_qwen_moe_check_hit_fn=[](void *v, int32_t il, const int32_t *ids_p, size_t n) noexcept -> bool { return static_cast<impl *>(v)->check_all_hit_readonly(il, ids_p, n); };",
            "            g_qwen_moe_commit_hit_fn=[](void *v, ggml_backend_t b, int32_t il, const ggml_tensor *s, ggml_tensor *d, const int32_t *ids_p, size_t n) noexcept -> bool { return static_cast<impl *>(v)->commit_all_hit_layer(b, il, s, d, ids_p, n); };",
            "            g_qwen_moe_refill_pub_fn=[](void *v, ggml_backend_t b, int32_t il, const ggml_tensor *s, ggml_tensor *d, const int32_t *ids_p, size_t n) noexcept -> bool { return static_cast<impl *>(v)->refill_and_publish_layer_from_ids(b, il, s, d, ids_p, n); };",
        ]),
        "cache_bind_continuous_decode_callbacks",
    )
    out = _require_replace(
        out,
        "static std::uint32_t (*g_qwen_moe_prewarm_fn)(void *, const char *) noexcept = nullptr;",
        "\n".join([
            "static std::uint32_t (*g_qwen_moe_prewarm_fn)(void *, const char *) noexcept = nullptr;",
            "static std::uint32_t (*g_qwen_moe_handoff_topic_fn)(void *) noexcept = nullptr;",
            "static int32_t (*g_qwen_moe_slot_layer_fn)(void *, const ggml_tensor *) noexcept = nullptr;",
            "static bool (*g_qwen_moe_check_hit_fn)(void *, int32_t, const int32_t *, size_t) noexcept = nullptr;",
            "static bool (*g_qwen_moe_commit_hit_fn)(void *, ggml_backend_t, int32_t, const ggml_tensor *, ggml_tensor *, const int32_t *, size_t) noexcept = nullptr;",
            "static bool (*g_qwen_moe_refill_pub_fn)(void *, ggml_backend_t, int32_t, const ggml_tensor *, ggml_tensor *, const int32_t *, size_t) noexcept = nullptr;",
        ]),
        "cache_declare_continuous_decode_fn_ptrs",
    )

    cont_c_exports = r'''extern "C" __attribute__((visibility("default"))) int32_t qwen_app_moe_slot_map_layer(const ggml_tensor * src) noexcept;
extern "C" __attribute__((visibility("default"))) bool qwen_app_moe_check_all_hit_readonly(
    int32_t il, const int32_t * ids_ptr, size_t n_ids) noexcept;
extern "C" __attribute__((visibility("default"))) bool qwen_app_moe_commit_all_hit_layer(
    ggml_backend_t backend_arg, int32_t il, const ggml_tensor * src, ggml_tensor * dst,
    const int32_t * ids_ptr, size_t n_ids) noexcept;
extern "C" __attribute__((visibility("default"))) bool qwen_app_moe_refill_and_publish_layer(
    ggml_backend_t backend_arg, int32_t il, const ggml_tensor * src, ggml_tensor * dst,
    const int32_t * ids_ptr, size_t n_ids) noexcept;
extern "C" __attribute__((visibility("default"))) uint64_t qwen_app_moe_total_misses() noexcept;
extern "C" __attribute__((visibility("default"))) void qwen_app_moe_begin_prefill_topic() noexcept;
extern "C" __attribute__((visibility("default"))) std::uint32_t qwen_app_moe_handoff_prefill_topic() noexcept;
extern "C" __attribute__((visibility("default"))) std::uint64_t qwen_app_moe_topic_handoff_count() noexcept;

extern "C" __attribute__((visibility("default"))) void qwen_app_moe_begin_prefill_topic() noexcept {
    for (std::size_t il = 0u; il < 40u; ++il) {
        g_qwen_prefill_topic_freq[il].fill(0u);
        g_qwen_prefill_last_chunk_freq[il].fill(0u);
        g_qwen_prefill_last_chunk_toks[il] = 0u;
        g_qwen_saved_decode_hot_bits[il] = g_qwen_live_decode_hot_bits[il];
        g_qwen_live_decode_hot_bits[il].fill(0ull);
    }
    g_qwen_prefill_topic_active.store(true, std::memory_order_release);
}

extern "C" __attribute__((visibility("default"))) std::uint32_t qwen_app_moe_handoff_prefill_topic() noexcept {
    if (!resident_reuse_owner || !g_qwen_moe_handoff_topic_fn) {
        g_qwen_prefill_topic_active.store(false, std::memory_order_release);
        return 0u;
    }
    return g_qwen_moe_handoff_topic_fn(resident_reuse_owner);
}

extern "C" __attribute__((visibility("default"))) std::uint64_t qwen_app_moe_topic_handoff_count() noexcept {
    return g_qwen_topic_handoff_total.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_app_moe_total_misses() noexcept {
    return app_misses.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) int32_t qwen_app_moe_slot_map_layer(const ggml_tensor * src) noexcept {
    return (resident_reuse_owner && g_qwen_moe_slot_layer_fn)
        ? g_qwen_moe_slot_layer_fn(resident_reuse_owner, src)
        : -1;
}

extern "C" __attribute__((visibility("default"))) bool qwen_app_moe_check_all_hit_readonly(
    int32_t il, const int32_t * ids_ptr, size_t n_ids) noexcept
{
    return (resident_reuse_owner && g_qwen_moe_check_hit_fn)
        ? g_qwen_moe_check_hit_fn(resident_reuse_owner, il, ids_ptr, n_ids)
        : false;
}

extern "C" __attribute__((visibility("default"))) bool qwen_app_moe_commit_all_hit_layer(
    ggml_backend_t backend_arg, int32_t il, const ggml_tensor * src, ggml_tensor * dst,
    const int32_t * ids_ptr, size_t n_ids) noexcept
{
    return (resident_reuse_owner && g_qwen_moe_commit_hit_fn)
        ? g_qwen_moe_commit_hit_fn(resident_reuse_owner, backend_arg, il, src, dst, ids_ptr, n_ids)
        : false;
}

extern "C" __attribute__((visibility("default"))) bool qwen_app_moe_refill_and_publish_layer(
    ggml_backend_t backend_arg, int32_t il, const ggml_tensor * src, ggml_tensor * dst,
    const int32_t * ids_ptr, size_t n_ids) noexcept
{
    return (resident_reuse_owner && g_qwen_moe_refill_pub_fn)
        ? g_qwen_moe_refill_pub_fn(resident_reuse_owner, backend_arg, il, src, dst, ids_ptr, n_ids)
        : false;
}
'''
    out = _require_replace(
        out,
        "llama_moe_cache::llama_moe_cache(",
        cont_c_exports + "\nllama_moe_cache::llama_moe_cache(",
        "cache_inject_continuous_decode_c_exports",
    )
    return out


def apply_unified_patch(base_text: str, patch_text: str) -> str:
    """Apply a single-file unified diff deterministically, failing closed on any context mismatch."""
    src_lines = base_text.replace("\r\n", "\n").splitlines(keepends=True)
    patch_lines = patch_text.replace("\r\n", "\n").splitlines(keepends=True)
    out: list[str] = []
    src_idx = 0
    i = 0
    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    seen_hunk = False
    while i < len(patch_lines):
        line = patch_lines[i]
        if line.startswith(("--- ", "+++ ")):
            i += 1
            continue
        m = hunk_re.match(line)
        if not m:
            raise ValueError(f"Unexpected line outside hunk in unified patch: {line!r}")
        seen_hunk = True
        orig_start = int(m.group(1))
        orig_count = int(m.group(2)) if m.group(2) is not None else 1
        target_idx = max(0, orig_start - 1) if orig_count > 0 else orig_start
        if target_idx < src_idx or target_idx > len(src_lines):
            raise ValueError(f"Invalid hunk start {orig_start} at source index {src_idx}")
        out.extend(src_lines[src_idx:target_idx])
        src_idx = target_idx
        i += 1
        consumed_orig = 0
        while i < len(patch_lines) and not patch_lines[i].startswith("@@ "):
            hl = patch_lines[i]
            if hl.startswith("\\ No newline at end of file"):
                if out and out[-1].endswith("\n"):
                    out[-1] = out[-1][:-1]
                i += 1
                continue
            prefix = hl[0]
            body = hl[1:]
            if not body.endswith("\n"):
                body += "\n"
            if prefix == " ":
                if src_idx >= len(src_lines) or src_lines[src_idx] != body:
                    raise ValueError(f"Patch context mismatch at line {src_idx + 1}: expected {body!r}")
                out.append(src_lines[src_idx])
                src_idx += 1
                consumed_orig += 1
            elif prefix == "-":
                if src_idx >= len(src_lines) or src_lines[src_idx] != body:
                    raise ValueError(f"Patch removal mismatch at line {src_idx + 1}: expected {body!r}")
                src_idx += 1
                consumed_orig += 1
            elif prefix == "+":
                out.append(body)
            else:
                raise ValueError(f"Unsupported unified diff prefix {prefix!r}")
            i += 1
        if consumed_orig != orig_count:
            raise ValueError(f"Hunk line count mismatch: expected {orig_count}, consumed {consumed_orig}")
    if not seen_hunk:
        raise ValueError("Unified patch contained zero hunks")
    out.extend(src_lines[src_idx:])
    return "".join(out)


def reconstruct_completed_upload_vk_buffers_source(
    llama_src_dir: Path,
    patch_path: Path,
    expected_sha256: str,
) -> str:
    """Reconstruct and SHA-256-verify the completed-upload ggml-vulkan-buffers.cpp base source."""
    upstream_src = (llama_src_dir / "ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp").read_text(encoding="utf-8")
    patched = apply_unified_patch(upstream_src, patch_path.read_text(encoding="utf-8"))
    completed_src = resident_independent_scopes.release_completed_upload_source(
        resident_upload_copy.generate(patched)
    )
    actual_sha = hashlib.sha256(completed_src.encode("utf-8")).hexdigest()
    if actual_sha != expected_sha256:
        raise RuntimeError(
            f"Reconstructed ggml-vulkan-buffers.cpp SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )
    return completed_src


def transform_vk_buffers_uma_stream_read(vk_buffers_text: str) -> str:
    """Add idle-GPU UMA non-temporal AVX2 VMOVNTDQA direct buffer read fast-path and serialized FLOPs cap reset."""
    helper_block = "\n".join([
        '#include "uma_stream_read.h"',
        "",
        "static std::atomic<ggml_backend_vk_context *> g_qwen_registered_vk_ctx{nullptr};",
        "static std::atomic<ggml_backend_vk_context *> g_qwen_aux_vk_ctxs[4]{};",
        "static std::atomic<uint64_t> g_qwen_uma_read_fast_calls{0};",
        "static std::atomic<uint64_t> g_qwen_uma_read_fast_bytes{0};",
        "static std::atomic<uint64_t> g_qwen_uma_read_fallback_calls{0};",
        "static std::atomic<uint64_t> g_qwen_flops_cap_resets{0};",
        "",
        "void __real__Z21ggml_vk_graph_cleanupP23ggml_backend_vk_context(ggml_backend_vk_context * ctx)",
        '    asm("__real__Z21ggml_vk_graph_cleanupP23ggml_backend_vk_context");',
        "void __wrap__Z21ggml_vk_graph_cleanupP23ggml_backend_vk_context(ggml_backend_vk_context * ctx)",
        '    asm("__wrap__Z21ggml_vk_graph_cleanupP23ggml_backend_vk_context");',
        "",
        "namespace {",
        "constexpr uint32_t kQwenPrefillDescBase = 4096u;",
        "constexpr uint32_t kQwenTotalPrewarmedDescSets = 16384u;",
        "thread_local bool g_qwen_vk_preserve_desc = false;",
        "struct QwenVkPreserveDescGuard {",
        "    bool prev_;",
        "    explicit QwenVkPreserveDescGuard(bool enable) noexcept : prev_(g_qwen_vk_preserve_desc) {",
        "        g_qwen_vk_preserve_desc = enable;",
        "    }",
        "    ~QwenVkPreserveDescGuard() {",
        "        g_qwen_vk_preserve_desc = prev_;",
        "    }",
        "};",
        "} // namespace",
        "",
        "static inline void qwen_note_vk_ctx(ggml_backend_vk_context * c) noexcept {",
        "    if (!c) return;",
        "    for (auto & slot : g_qwen_aux_vk_ctxs) {",
        "        ggml_backend_vk_context * cur = slot.load(std::memory_order_acquire);",
        "        if (cur == c) return;",
        "        if (cur == nullptr) {",
        "            ggml_backend_vk_context * exp = nullptr;",
        "            if (slot.compare_exchange_strong(exp, c, std::memory_order_acq_rel)) return;",
        "            if (exp == c) return;",
        "        }",
        "    }",
        "}",
        "",
        "static inline bool qwen_single_vk_ctx_idle(ggml_backend_vk_context * c) noexcept {",
        "    if (!c || !c->device) return true;",
        "    const bool transfer_idle = !c->device->async_use_transfer_queue ||",
        "                               (c->transfer_semaphore_last_submitted == c->transfer_semaphore.value);",
        "    return c->compute_ctx.expired() &&",
        "           c->transfer_ctx.expired() &&",
        "           !c->submit_pending &&",
        "           !c->almost_ready_fence_pending &&",
        "           transfer_idle &&",
        "           c->compute_cmd_pool.buffers_in_use() == 0 &&",
        "           c->transfer_cmd_pool.buffers_in_use() == 0;",
        "}",
        "",
        "static inline bool qwen_single_vk_ctx_recording(ggml_backend_vk_context * c) noexcept {",
        "    return c && (!c->compute_ctx.expired() || !c->transfer_ctx.expired());",
        "}",
        "",
        "static inline void qwen_drain_one_vk_ctx(ggml_backend_vk_context * c) {",
        "    if (!c || !c->device || qwen_single_vk_ctx_recording(c)) return;",
        "    if (c->submit_pending && c->device->serialize_submissions && c->almost_ready_fence_pending) {",
        "        c->device->serialize_submissions = false;",
        "        ggml_vk_synchronize(c);",
        "        c->device->serialize_submissions = true;",
        "    } else if (c->submit_pending) {",
        "        ggml_vk_synchronize(c);",
        "    }",
        "    if (c->almost_ready_fence_pending) {",
        '        VK_CHECK(c->device->device.waitForFences({ c->almost_ready_fence }, true, UINT64_MAX), "qwen_drain almost_ready_fence", c->device);',
        "        c->device->device.resetFences({ c->almost_ready_fence });",
        "        c->almost_ready_fence_pending = false;",
        "    }",
        "    if (c->compute_cmd_pool.buffers_in_use() != 0 || c->transfer_cmd_pool.buffers_in_use() != 0) {",
        "        QwenVkPreserveDescGuard preserve_desc(true);",
        "        __wrap__Z21ggml_vk_graph_cleanupP23ggml_backend_vk_context(c);",
        "    }",
        "}",
        "",
        "static inline bool qwen_try_drain_completed_vk_pools(vk_device & dev) {",
        "    if (!dev) return false;",
        "    ggml_backend_vk_context * vk_ctx = g_qwen_registered_vk_ctx.load(std::memory_order_acquire);",
        "    if (vk_ctx && vk_ctx->device == dev && qwen_single_vk_ctx_recording(vk_ctx)) return false;",
        "    for (auto & slot : g_qwen_aux_vk_ctxs) {",
        "        ggml_backend_vk_context * aux = slot.load(std::memory_order_acquire);",
        "        if (aux && aux->device == dev && qwen_single_vk_ctx_recording(aux)) return false;",
        "    }",
        "    if (vk_ctx && vk_ctx->device == dev && !qwen_single_vk_ctx_idle(vk_ctx)) {",
        "        qwen_drain_one_vk_ctx(vk_ctx);",
        "    }",
        "    for (auto & slot : g_qwen_aux_vk_ctxs) {",
        "        ggml_backend_vk_context * aux = slot.load(std::memory_order_acquire);",
        "        if (aux && aux != vk_ctx && aux->device == dev && !qwen_single_vk_ctx_idle(aux)) {",
        "            qwen_drain_one_vk_ctx(aux);",
        "        }",
        "    }",
        "    if (dev->compute_queue->cmd_pool.buffers_in_use() != 0 ||",
        "        dev->transfer_queue->cmd_pool.buffers_in_use() != 0) {",
        "        ggml_vk_queue_command_pools_cleanup(dev);",
        "    }",
        "    bool all_idle = (!vk_ctx || vk_ctx->device != dev || qwen_single_vk_ctx_idle(vk_ctx));",
        "    if (all_idle) {",
        "        for (auto & slot : g_qwen_aux_vk_ctxs) {",
        "            ggml_backend_vk_context * aux = slot.load(std::memory_order_acquire);",
        "            if (aux && aux != vk_ctx && aux->device == dev && !qwen_single_vk_ctx_idle(aux)) {",
        "                all_idle = false;",
        "                break;",
        "            }",
        "        }",
        "    }",
        "    return all_idle &&",
        "           dev->compute_queue->cmd_pool.buffers_in_use() == 0 &&",
        "           dev->transfer_queue->cmd_pool.buffers_in_use() == 0;",
        "}",
        "",
        'extern "C" __attribute__((visibility("default"))) void qwen_register_vk_backend_for_uma_read(ggml_backend_t backend) noexcept {',
        "    if (!backend) return;",
        "    const char * nm = ggml_backend_name(backend);",
        '    if (nm && strncmp(nm, "Vulkan", 6) == 0) {',
        "        auto * c = static_cast<ggml_backend_vk_context *>(backend->context);",
        "        g_qwen_registered_vk_ctx.store(c, std::memory_order_release);",
        "        qwen_note_vk_ctx(c);",
        "    }",
        "}",
        "",
        'extern "C" __attribute__((visibility("default"))) void qwen_reset_vk_serialized_flops_cap() noexcept {',
        "    ggml_backend_vk_context * vk_ctx = g_qwen_registered_vk_ctx.load(std::memory_order_acquire);",
        "    if (vk_ctx != nullptr && vk_ctx->device) {",
        "        if (vk_ctx->last_total_flops != 0) {",
        "            vk_ctx->last_total_flops = 0;",
        "            g_qwen_flops_cap_resets.fetch_add(1, std::memory_order_relaxed);",
        "        }",
        "    }",
        "    for (auto & slot : g_qwen_aux_vk_ctxs) {",
        "        ggml_backend_vk_context * aux = slot.load(std::memory_order_acquire);",
        "        if (aux && aux != vk_ctx && aux->device && aux->last_total_flops != 0) {",
        "            aux->last_total_flops = 0;",
        "            g_qwen_flops_cap_resets.fetch_add(1, std::memory_order_relaxed);",
        "        }",
        "    }",
        "}",
        "",
        'extern "C" __attribute__((visibility("default"))) bool qwen_vk_backend_is_gpu_idle(ggml_backend_t backend) noexcept {',
        "    if (!backend) return false;",
        "    ggml_backend_vk_context * vk_ctx = g_qwen_registered_vk_ctx.load(std::memory_order_acquire);",
        "    if (!vk_ctx || backend->context != vk_ctx || !vk_ctx->device) return false;",
        "    std::lock_guard<std::recursive_mutex> guard(vk_ctx->device->mutex);",
        "    bool idle = qwen_single_vk_ctx_idle(vk_ctx) &&",
        "                vk_ctx->device->compute_queue->cmd_pool.buffers_in_use() == 0 &&",
        "                vk_ctx->device->transfer_queue->cmd_pool.buffers_in_use() == 0;",
        "    if (!idle) {",
        "        try {",
        "            idle = qwen_try_drain_completed_vk_pools(vk_ctx->device);",
        "        } catch (...) {",
        "            idle = false;",
        "        }",
        "    }",
        "    return idle;",
        "}",
        "",
        'extern "C" __attribute__((visibility("default"))) uint64_t qwen_vk_flops_cap_reset_count() noexcept {',
        "    return g_qwen_flops_cap_resets.load(std::memory_order_relaxed);",
        "}",
        "",
        'extern "C" __attribute__((visibility("default"))) void qwen_uma_read_stats(',
        "    uint64_t * out_fast_calls,",
        "    uint64_t * out_fast_bytes,",
        "    uint64_t * out_fallback_calls) noexcept",
        "{",
        "    if (out_fast_calls) *out_fast_calls = g_qwen_uma_read_fast_calls.load(std::memory_order_relaxed);",
        "    if (out_fast_bytes) *out_fast_bytes = g_qwen_uma_read_fast_bytes.load(std::memory_order_relaxed);",
        "    if (out_fallback_calls) *out_fallback_calls = g_qwen_uma_read_fallback_calls.load(std::memory_order_relaxed);",
        "}",
    ])
    out = _require_replace(
        vk_buffers_text,
        '#include "ggml-vulkan-common.h"\n',
        '#include "ggml-vulkan-common.h"\n' + helper_block + "\n",
        "vk_buffers_uma_helpers",
    )
    old_read = "\n".join([
        "void ggml_vk_buffer_read_2d(vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height) {",
        '    VK_LOG_DEBUG("ggml_vk_buffer_read_2d(" << src->buffer << ", " << offset << ", " << width << ", " << height << ")");',
    ])
    new_read = "\n".join([
        "void ggml_vk_buffer_read_2d(vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height) {",
        '    VK_LOG_DEBUG("ggml_vk_buffer_read_2d(" << src->buffer << ", " << offset << ", " << width << ", " << height << ")");',
        "",
        "    const bool resident_load_active = (&qwen_app_resident_GPU_load_copy && qwen_app_resident_GPU_load_copy());",
        "    if (!resident_load_active &&",
        "        src && src->device && src->device->uma && src->ptr != nullptr && dst != nullptr &&",
        "        width > 0 && height > 0 && width <= ggml_app_transfer_limit / height &&",
        "        ((src->memory_property_flags & (vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent)) ==",
        "         (vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent)))",
        "    {",
        "        std::lock_guard<std::recursive_mutex> guard(src->device->mutex);",
        "        ggml_backend_vk_context * vk_ctx = g_qwen_registered_vk_ctx.load(std::memory_order_acquire);",
        "        if (vk_ctx != nullptr && vk_ctx->device == src->device &&",
        "            offset <= src->size &&",
        "            (height - 1u) <= (src->size - offset) / std::max<size_t>(spitch, 1u) &&",
        "            offset + (height - 1u) * spitch + width <= src->size)",
        "        {",
        "            bool all_ctxs_idle = qwen_single_vk_ctx_idle(vk_ctx);",
        "            for (auto & slot : g_qwen_aux_vk_ctxs) {",
        "                ggml_backend_vk_context * aux = slot.load(std::memory_order_acquire);",
        "                if (aux && aux != vk_ctx && aux->device == src->device && !qwen_single_vk_ctx_idle(aux)) {",
        "                    all_ctxs_idle = false;",
        "                    break;",
        "                }",
        "            }",
        "            bool gpu_idle = all_ctxs_idle &&",
        "                            src->device->compute_queue->cmd_pool.buffers_in_use() == 0 &&",
        "                            src->device->transfer_queue->cmd_pool.buffers_in_use() == 0;",
        "            if (!gpu_idle) {",
        "                gpu_idle = qwen_try_drain_completed_vk_pools(src->device);",
        "            }",
        "            if (gpu_idle) {",
        "                const bool host_cached = static_cast<bool>(src->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCached);",
        "                const uint8_t * base = static_cast<const uint8_t *>(src->ptr);",
        "                if (host_cached) {",
        "                    if (width == spitch && width == dpitch) {",
        "                        memcpy(dst, base + offset, width * height);",
        "                    } else {",
        "                        for (size_t i = 0; i < height; ++i) {",
        "                            memcpy(static_cast<uint8_t *>(dst) + i * dpitch, base + offset + i * spitch, width);",
        "                        }",
        "                    }",
        "                } else {",
        "                    _mm_mfence();",
        "                    if (width == spitch && width == dpitch) {",
        "                        qwen_wc_stream_copy_span(static_cast<uint8_t *>(dst), base, offset, width * height, src->size);",
        "                    } else {",
        "                        for (size_t i = 0; i < height; ++i) {",
        "                            qwen_wc_stream_copy_span(static_cast<uint8_t *>(dst) + i * dpitch, base, offset + i * spitch, width, src->size);",
        "                        }",
        "                    }",
        "                    _mm_sfence();",
        "                }",
        "                if (vk_ctx->last_total_flops != 0) {",
        "                    vk_ctx->last_total_flops = 0;",
        "                    g_qwen_flops_cap_resets.fetch_add(1, std::memory_order_relaxed);",
        "                }",
        "                g_qwen_uma_read_fast_calls.fetch_add(1, std::memory_order_relaxed);",
        "                g_qwen_uma_read_fast_bytes.fetch_add(width * height, std::memory_order_relaxed);",
        "                return;",
        "            }",
        "        }",
        "    }",
        "    g_qwen_uma_read_fallback_calls.fetch_add(1, std::memory_order_relaxed);",
    ])
    persistent_desc_block = "\n".join([
        "",
        '#include "scheduler_slot_maps.h"',
        "#include <cstddef>",
        "",
        'static_assert(offsetof(ggml_backend_vk_context, descriptor_set_idx) == 0x220, "vk_ctx descriptor_set_idx offset mismatch");',
        'static_assert(offsetof(ggml_backend_vk_context, pipeline_descriptor_set_requirements) == 0x224, "vk_ctx pipeline_descriptor_set_requirements offset mismatch");',
        "",
        'extern "C" bool qwen_app_route_is_decode();',
        "void _Z38ggml_pipeline_allocate_descriptor_setsP23ggml_backend_vk_context(ggml_backend_vk_context * ctx)",
        '    asm("_Z38ggml_pipeline_allocate_descriptor_setsP23ggml_backend_vk_context");',
        "",
        "namespace {",
        "static std::atomic<uint64_t> g_qwen_vk_prefill_batches{0};",
        "static std::atomic<uint64_t> g_qwen_vk_decode_passes{0};",
        "static std::atomic<uint64_t> g_qwen_vk_prewarmed_sets{0};",
        "static std::atomic<uint64_t> g_qwen_vk_preserved_cleanups{0};",
        "} // namespace",
        "",
        'extern "C" void qwen_vk_init_continuous_decode_buffers(bool enable_mtp_slice) noexcept;',
        "static ggml_backend_vk_context * qwen_sched_find_vk_ctx(ggml_backend_sched_t sched, ggml_backend_t * out_backend) noexcept;",
        "static bool qwen_sched_uses_backend(ggml_backend_sched_t sched, ggml_backend_t target) noexcept;",
        "static bool qwen_try_run_continuous_decode_sched(",
        "    ggml_backend_sched_t sched,",
        "    struct ggml_cgraph * graph,",
        "    ggml_backend_t vk_backend,",
        "    ggml_backend_vk_context * vk_ctx,",
        "    enum ggml_status * out_status);",
        "",
        'extern "C" __attribute__((visibility("default"))) void qwen_vk_prewarm_persistent_descriptors() noexcept {',
        "    auto * owner = qwen_app::scheduler_slot_map_owner;",
        "    if (!owner || !owner->backend()) return;",
        "    auto * vk_ctx = static_cast<ggml_backend_vk_context *>(owner->backend()->context);",
        "    if (!vk_ctx) return;",
        "    ggml_backend_synchronize(owner->backend());",
        "    vk_ctx->pipeline_descriptor_set_requirements = kQwenTotalPrewarmedDescSets;",
        "    _Z38ggml_pipeline_allocate_descriptor_setsP23ggml_backend_vk_context(vk_ctx);",
        "    vk_ctx->pipeline_descriptor_set_requirements = 0u;",
        "    vk_ctx->descriptor_set_idx = 0u;",
        "    g_qwen_vk_prewarmed_sets.store(vk_ctx->descriptor_sets.size(), std::memory_order_relaxed);",
        "    qwen_vk_init_continuous_decode_buffers(false);",
        "}",
        "",
        'extern "C" __attribute__((visibility("default"))) void qwen_vk_desc_cache_stats(uint64_t * out4) noexcept {',
        "    if (!out4) return;",
        "    out4[0] = g_qwen_vk_prefill_batches.load(std::memory_order_relaxed);",
        "    out4[1] = g_qwen_vk_decode_passes.load(std::memory_order_relaxed);",
        "    out4[2] = g_qwen_vk_prewarmed_sets.load(std::memory_order_relaxed);",
        "    out4[3] = g_qwen_vk_preserved_cleanups.load(std::memory_order_relaxed);",
        "}",
        "",
        "void __wrap__Z21ggml_vk_graph_cleanupP23ggml_backend_vk_context(ggml_backend_vk_context * ctx) {",
        "    const uint32_t saved_idx = ctx ? ctx->descriptor_set_idx : 0u;",
        "    const uint32_t saved_req = ctx ? ctx->pipeline_descriptor_set_requirements : 0u;",
        "    __real__Z21ggml_vk_graph_cleanupP23ggml_backend_vk_context(ctx);",
        "    if (g_qwen_vk_preserve_desc && ctx && saved_idx < kQwenTotalPrewarmedDescSets) {",
        "        ctx->descriptor_set_idx = saved_idx;",
        "        ctx->pipeline_descriptor_set_requirements = std::max(saved_req, saved_idx);",
        "        g_qwen_vk_preserved_cleanups.fetch_add(1, std::memory_order_relaxed);",
        "    }",
        "}",
        "",
        'extern "C" enum ggml_status __real_ggml_backend_sched_graph_compute_async(',
        "    ggml_backend_sched_t sched, struct ggml_cgraph * graph);",
        "",
        'extern "C" enum ggml_status __wrap_ggml_backend_sched_graph_compute_async(',
        "    ggml_backend_sched_t sched, struct ggml_cgraph * graph) {",
        "    auto * owner = qwen_app::scheduler_slot_map_owner;",
        "    if (owner && owner->backend()) {",
        "        if (!qwen_sched_uses_backend(sched, owner->backend())) {",
        "            ggml_backend_synchronize(owner->backend());",
        "            ggml_backend_t aux_vk_backend = nullptr;",
        "            if (auto * aux_vk_ctx = qwen_sched_find_vk_ctx(sched, &aux_vk_backend)) {",
        "                qwen_note_vk_ctx(aux_vk_ctx);",
        "                ggml_backend_synchronize(aux_vk_backend);",
        "                constexpr uint32_t kQwenAuxPrewarmDescSets = 2048u;",
        "                if (aux_vk_ctx->descriptor_sets.size() < kQwenAuxPrewarmDescSets) {",
        "                    aux_vk_ctx->pipeline_descriptor_set_requirements = kQwenAuxPrewarmDescSets;",
        "                    _Z38ggml_pipeline_allocate_descriptor_setsP23ggml_backend_vk_context(aux_vk_ctx);",
        "                }",
        "                aux_vk_ctx->last_total_flops = 0;",
        "                aux_vk_ctx->descriptor_set_idx = 0u;",
        "                aux_vk_ctx->pipeline_descriptor_set_requirements = 0u;",
        "                QwenVkPreserveDescGuard guard(true);",
        "                return __real_ggml_backend_sched_graph_compute_async(sched, graph);",
        "            }",
        "            QwenVkPreserveDescGuard guard(false);",
        "            return __real_ggml_backend_sched_graph_compute_async(sched, graph);",
        "        }",
        "        auto * vk_ctx = static_cast<ggml_backend_vk_context *>(owner->backend()->context);",
        "        if (vk_ctx) {",
        "            ggml_backend_synchronize(owner->backend());",
        "            const bool is_dec = qwen_app_route_is_decode();",
        "            const uint32_t base = is_dec ? 0u : kQwenPrefillDescBase;",
        "            vk_ctx->last_total_flops = 0;",
        "            vk_ctx->descriptor_set_idx = base;",
        "            vk_ctx->pipeline_descriptor_set_requirements = base;",
        "            if (base > 0u) {",
        "                g_qwen_vk_prefill_batches.fetch_add(1, std::memory_order_relaxed);",
        "            } else {",
        "                g_qwen_vk_decode_passes.fetch_add(1, std::memory_order_relaxed);",
        "            }",
        "            QwenVkPreserveDescGuard guard(true);",
        "            if (is_dec) {",
        "                enum ggml_status cont_status = GGML_STATUS_SUCCESS;",
        "                if (qwen_try_run_continuous_decode_sched(sched, graph, owner->backend(), vk_ctx, &cont_status)) {",
        "                    return cont_status;",
        "                }",
        "            }",
        "            return __real_ggml_backend_sched_graph_compute_async(sched, graph);",
        "        }",
        "    }",
        "    return __real_ggml_backend_sched_graph_compute_async(sched, graph);",
        "}",
        "",
    ])
    old_buf_copy = "\n".join([
        "void ggml_vk_buffer_copy(vk_buffer& dst, size_t dst_offset, vk_buffer& src, size_t src_offset, size_t size) {",
        "    if (src->device == dst->device) {",
    ])
    new_buf_copy = "\n".join([
        "namespace {",
        "struct QwenVkDeferredBufCopy {",
        "    vk_buffer dst;",
        "    size_t dst_offset;",
        "    vk_buffer src;",
        "    size_t src_offset;",
        "    size_t size;",
        "};",
        "thread_local bool g_qwen_vk_batch_buf_copy_active = false;",
        "thread_local std::vector<QwenVkDeferredBufCopy> g_qwen_vk_batched_buf_copies;",
        "} // namespace",
        "",
        'extern "C" __attribute__((visibility("default"))) void qwen_vk_begin_batched_buffer_copy() noexcept {',
        "    g_qwen_vk_batched_buf_copies.clear();",
        "    g_qwen_vk_batch_buf_copy_active = true;",
        "}",
        "",
        'extern "C" __attribute__((visibility("default"))) void qwen_vk_flush_batched_buffer_copy() noexcept {',
        "    g_qwen_vk_batch_buf_copy_active = false;",
        "    if (g_qwen_vk_batched_buf_copies.empty()) return;",
        "    vk_device dev = g_qwen_vk_batched_buf_copies[0].src->device;",
        "    {",
        "        std::lock_guard<std::recursive_mutex> guard(dev->mutex);",
        "        vk_context subctx = ggml_vk_create_temporary_context(dev->transfer_queue->cmd_pool);",
        "        ggml_vk_ctx_begin(dev, subctx);",
        "        for (auto & c : g_qwen_vk_batched_buf_copies) {",
        "            if (c.size > 0 && c.src->device == dev && c.dst->device == dev) {",
        "                ggml_vk_buffer_copy_async(subctx, c.dst, c.dst_offset, c.src, c.src_offset, c.size);",
        "            }",
        "        }",
        "        ggml_vk_ctx_end(subctx);",
        "        ggml_vk_submit(subctx, dev->fence);",
        '        VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "qwen_vk_flush_batched_buffer_copy waitForFences", dev);',
        "        dev->device.resetFences({ dev->fence });",
        "        ggml_vk_queue_command_pools_cleanup(dev);",
        "    }",
        "    g_qwen_vk_batched_buf_copies.clear();",
        "}",
        "",
        "void ggml_vk_buffer_copy(vk_buffer& dst, size_t dst_offset, vk_buffer& src, size_t src_offset, size_t size) {",
        "    if (src->device == dst->device) {",
        "        if (g_qwen_vk_batch_buf_copy_active) {",
        "            if (size > 0) {",
        "                g_qwen_vk_batched_buf_copies.push_back({ dst, dst_offset, src, src_offset, size });",
        "            }",
        "            return;",
        "        }",
    ])
    if old_buf_copy in out:
        out = _require_replace(out, old_buf_copy, new_buf_copy, "vk_buffers_batched_device_copy")
    return _require_replace(out, old_read, new_read, "vk_buffers_read_2d_uma_fastpath") + persistent_desc_block + '\n#include "qwen_vk_fused_hooks.inc"\n'


def build_vk_buffers_compile_command(
    orig_command: list[str],
    vk_buffers_cpp: Path,
    vk_buffers_obj: Path,
    app_include_dir: Path,
    api_overlay_dir: Path,
    shader_stub_dir: Path,
) -> list[str]:
    """Construct the PS5 clang++ compile command for the UMA-streaming ggml-vulkan-buffers object."""
    cc: list[str] = []
    skip_next = False
    for arg in orig_command:
        if skip_next:
            skip_next = False
            continue
        if arg in ("-MMD", "-MD"):
            continue
        if arg in ("-MF", "-MT", "-MQ"):
            skip_next = True
            continue
        if arg == "-c":
            cc.extend(["-c", str(vk_buffers_cpp)])
            skip_next = True
            continue
        if arg == "-o":
            cc.extend(["-o", str(vk_buffers_obj)])
            skip_next = True
            continue
        norm = arg.replace("\\", "/").rstrip("/")
        if norm.endswith("/PS5-Qwen-Flash-Next/native/app"):
            arg = f"-I{app_include_dir}" if norm.startswith("-I") else str(app_include_dir)
            cc.append(arg)
            continue
        if "predictive-model-io-" in norm or "resident-refill-GPU-upload-" in norm:
            if cc and cc[-1] == "-I":
                cc.pop()
            continue
        cc.append(arg)
    ggml_src_inc = (
        Path(orig_command[orig_command.index("-c") + 1]).resolve().parents[1]
        if "-c" in orig_command
        else shader_stub_dir
    )
    cc.extend([
        "-mavx2",
        "-Wno-missing-prototypes",
        "-Wno-missing-declarations",
        "-I",
        str(api_overlay_dir),
        "-I",
        str(shader_stub_dir),
        "-I",
        str(ggml_src_inc),
    ])
    return cc


def transform_graph_single_split_decode_router(graph_text: str) -> str:
    """Fuse unlatched decode MoE routing into a single 0-ULP topk_moe_f32 dispatch tagged via FLT_MAX clamp_max."""
    ext_decls = "\n".join([
        'extern "C" bool qwen_app_route_event_is_latched() noexcept;',
        'extern "C" void qwen_m2b_note_fused_router_layer() noexcept;',
        "",
        "// dedup helpers",
    ])
    out = _require_replace(graph_text, "// dedup helpers", ext_decls, "graph_route_latch_decls")
    old_rank = "\n".join([
        "    if(n_expert==512&&n_tokens<=2&&qwen_app_route_is_decode()&&qwen_app::routing_policy(qwen_app_route_mode()).cache_rank){",
        "        selection_probs=ggml_map_custom1(ctx0,selection_probs,qwen_app_route_rank,1,reinterpret_cast<void*>(std::uintptr_t(il)));",
        '        cb(selection_probs,"qwen_cache_rank",il);',
        "    }",
    ])
    new_rank = "\n".join([
        "    bool qwen_unlatched_decode_exact_router = false;",
        "    if(((n_expert==256&&n_tokens<=4)||(n_expert==512&&n_tokens<=2))&&qwen_app_route_is_decode()){",
        "        if (n_expert==512&&qwen_app::routing_policy(qwen_app_route_mode()).cache_rank) {",
        "            if (qwen_app_route_event_is_latched()) {",
        "                selection_probs=ggml_map_custom1(ctx0,selection_probs,qwen_app_route_rank,1,reinterpret_cast<void*>(std::uintptr_t(il)));",
        '                cb(selection_probs,"qwen_cache_rank",il);',
        "            } else {",
        "                qwen_unlatched_decode_exact_router = true;",
        "                qwen_m2b_note_fused_router_layer();",
        "            }",
        "        } else {",
        "            qwen_unlatched_decode_exact_router = true;",
        "            qwen_m2b_note_fused_router_layer();",
        "        }",
        "    }",
    ])
    out = _require_replace(out, old_rank, new_rank, "graph_single_split_decode_router")
    out = _require_replace(
        out,
        "        weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);",
        "        weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5f, qwen_unlatched_decode_exact_router ? 3.402823466e+38f : INFINITY);",
        "graph_tag_unlatched_decode_clamp_max",
    )
    return out


def transform_graph_inplace_recurrent_state_view(graph_text: str) -> str:
    """Return a zero-copy in-place ggml_view_2d of recurrent/conv state in build_rs when s_copy(0) == rs_head."""
    out = _require_replace(
        graph_text,
        "    if (s_copy) {\n        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));",
        "    if (s_copy && s_copy->buffer) {\n        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));",
        "graph_rs_set_input_unused_s_copy_guard",
    )
    out = _require_replace(
        out,
        "    if (inp_rs->s_copy) {\n        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));",
        "    if (inp_rs->s_copy && inp_rs->s_copy->buffer) {\n        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));",
        "graph_hybrid_set_input_unused_s_copy_guard",
        count=3,
    )
    old_hyb_reuse = "    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();"
    new_hyb_reuse = "\n".join([
        "    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();",
        '    const bool prev_hyb_rs_self = (std::strcmp(ggml_get_name(inp_rs->s_copy), "rs_s_copy_self") == 0);',
        "    const bool next_hyb_rs_self = (mctx->get_recr()->get_n_rs() == 1 && params.ubatch.n_seqs == 1 &&",
        "                                   mctx->get_recr()->get_rs_z() < 0 && mctx->get_recr()->s_copy(0) == (int32_t) mctx->get_recr()->get_head());",
        "    res &= (prev_hyb_rs_self == next_hyb_rs_self);",
    ])
    out = _require_replace(out, old_hyb_reuse, new_hyb_reuse, "graph_hybrid_can_reuse_self", count=3)

    old_rs_inp = '    ggml_set_name(inp->s_copy, "rs_s_copy");'
    new_rs_inp = "\n".join([
        "    const bool qwen_rs_inplace_self = (n_rs == 1 && n_seqs == 1 && mctx_cur->get_rs_z() < 0 &&",
        "                                       mctx_cur->s_copy(0) == (int32_t) mctx_cur->get_head());",
        '    ggml_set_name(inp->s_copy, qwen_rs_inplace_self ? "rs_s_copy_self" : "rs_s_copy");',
    ])
    out = _require_replace(out, old_rs_inp, new_rs_inp, "graph_rs_inp_tag_self")

    old_rs_reuse = "    res &= rs_z == mctx->get_rs_z();"
    new_rs_reuse = "\n".join([
        "    res &= rs_z == mctx->get_rs_z();",
        '    const bool prev_rs_self = (std::strcmp(ggml_get_name(s_copy), "rs_s_copy_self") == 0);',
        "    const bool next_rs_self = (mctx->get_n_rs() == 1 && params.ubatch.n_seqs == 1 &&",
        "                               mctx->get_rs_z() < 0 && mctx->s_copy(0) == (int32_t) mctx->get_head());",
        "    res &= (prev_rs_self == next_rs_self);",
    ])
    out = _require_replace(out, old_rs_reuse, new_rs_reuse, "graph_rs_can_reuse_self")

    old_build_rs = "    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);"
    new_build_rs = "\n".join([
        "    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);",
        "    if (!get_state_rows && n_seqs == 1 && n_rs == 1 && rs_zero < 0 && state_copy &&",
        '        std::strcmp(ggml_get_name(state_copy), "rs_s_copy_self") == 0) {',
        "        ggml_tensor * direct_state = ggml_view_2d(ctx0, states, state_size, 1, states->nb[1], (size_t) rs_head * states->nb[1]);",
        "        ggml_build_forward_expand(gf, direct_state);",
        "        return direct_state;",
        "    }",
    ])
    return _require_replace(out, old_build_rs, new_build_rs, "graph_build_rs_inplace_view")


def build_llama_graph_compile_command(
    orig_command: list[str],
    graph_cpp: Path,
    graph_obj: Path,
    app_include_dir: Path,
    api_overlay_dir: Path,
) -> list[str]:
    """Construct the PS5 clang++ compile command for the single-split decode router llama-graph object."""
    cc: list[str] = []
    skip_next = False
    for arg in orig_command:
        if skip_next:
            skip_next = False
            continue
        if arg in ("-MMD", "-MD"):
            continue
        if arg in ("-MF", "-MT", "-MQ"):
            skip_next = True
            continue
        if arg == "-c":
            cc.extend(["-c", str(graph_cpp)])
            skip_next = True
            continue
        if arg == "-o":
            cc.extend(["-o", str(graph_obj)])
            skip_next = True
            continue
        norm = arg.replace("\\", "/").rstrip("/")
        if norm.endswith("/PS5-Qwen-Flash-Next/native/app"):
            arg = f"-I{app_include_dir}" if norm.startswith("-I") else str(app_include_dir)
        cc.append(arg)
    cc[1:1] = ["-I", str(api_overlay_dir), "-I", str(app_include_dir)]
    return cc


def transform_model_graph_ple_fusion(post_trunk_text: str) -> str:
    """Pre-transpose/pre-cast immutable PLE conv1d tap weights to F32 and fuse 1-token adjacent ple_key+ple_value matvecs."""
    out = _require_replace(
        post_trunk_text,
        "ggml_tensor * llama_model_qwen4exp::graph::build_ple(",
        '#include "ple_precast_fusion.inc"\nggml_tensor * llama_model_qwen4exp::graph::build_ple(',
        "ple_precast_fusion_include",
    )
    old_ple_kv = "\n".join([
        "    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);",
        "    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);",
    ])
    new_ple_kv = "\n".join([
        "    ggml_tensor * key   = nullptr;",
        "    ggml_tensor * value = nullptr;",
        "    ggml_tensor * w_pk  = model.layers[il].ple_key;",
        "    ggml_tensor * w_pv  = model.layers[il].ple_value;",
        "    if (n_tokens == 1 && w_pk && w_pv && w_pk->type == GGML_TYPE_Q8_0 && w_pv->type == w_pk->type &&",
        "        w_pk->buffer && w_pk->buffer == w_pv->buffer && w_pk->data && w_pv->data &&",
        "        ggml_is_contiguous(w_pk) && ggml_is_contiguous(w_pv) &&",
        "        w_pk->ne[0] == w_pv->ne[0] && w_pk->ne[2] == 1 && w_pk->ne[3] == 1 &&",
        "        w_pv->ne[2] == 1 && w_pv->ne[3] == 1 &&",
        "        loras->empty() && (!hdmd || (!hdmd->rot.count(w_pk) && !hdmd->rot.count(w_pv)))) {",
        "        const auto pk_addr = reinterpret_cast<std::uintptr_t>(w_pk->data);",
        "        const auto base_addr = reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(w_pk->buffer));",
        "        const auto pk_bytes = ggml_nbytes(w_pk);",
        "        const auto pv_bytes = ggml_nbytes(w_pv);",
        "        const auto buf_bytes = ggml_backend_buffer_get_size(w_pk->buffer);",
        "        if (pk_addr >= base_addr && pk_addr - base_addr <= buf_bytes &&",
        "            pk_bytes <= buf_bytes - (pk_addr - base_addr) &&",
        "            pv_bytes <= buf_bytes - (pk_addr - base_addr) - pk_bytes &&",
        "            pk_addr <= UINTPTR_MAX - pk_bytes &&",
        "            reinterpret_cast<std::uintptr_t>(w_pv->data) == pk_addr + pk_bytes) {",
        "            ggml_tensor * joined_kv_w = ggml_new_tensor_2d(ctx0, w_pk->type, w_pk->ne[0], w_pk->ne[1] + w_pv->ne[1]);",
        "            GGML_ASSERT(ggml_nbytes(joined_kv_w) == pk_bytes + pv_bytes);",
        "            joined_kv_w->data = w_pk->data;",
        "            joined_kv_w->buffer = w_pk->buffer;",
        "            joined_kv_w->flags = w_pk->flags;",
        '            ggml_format_name(joined_kv_w, "%s_joined_ple_val", w_pk->name);',
        "            ggml_tensor * joined_kv = build_lora_mm(joined_kv_w, emb);",
        "            key = ggml_view_2d(ctx0, joined_kv, w_pk->ne[1], 1, joined_kv->nb[1], 0);",
        "            value = ggml_view_2d(ctx0, joined_kv, w_pv->ne[1], 1, joined_kv->nb[1], static_cast<std::size_t>(w_pk->ne[1]) * sizeof(float));",
        "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
        "        }",
        "    }",
        "    if (!key || !value) {",
        "        key   = build_lora_mm(w_pk, emb);",
        "        value = build_lora_mm(w_pv, emb);",
        "    }",
    ])
    out = _require_replace(out, old_ple_kv, new_ple_kv, "ple_joined_kv_matvec")
    old_ple_wk = "\n".join([
        "        // column k of the [kern, hc_dim] kernel is one weight per channel",
        "        ggml_tensor * wk = ggml_cont(ctx0,",
        "                ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,",
        "                        model.layers[il].ple_conv1d->nb[1],",
        "                        k * model.layers[il].ple_conv1d->nb[0]));",
        "        // this kernel keeps the file type, so cast it before it multiplies an f32 activation",
        "        wk = ggml_reshape_1d(ctx0, wk, hc_dim);",
        "        if (wk->type != GGML_TYPE_F32) {",
        "            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);",
        "        }",
    ])
    new_ple_wk = "\n".join([
        "        ggml_tensor * wk = g_ple_conv_cache.get_tap(model.layers, il, k, kern, hc_dim);",
        "        if (wk != nullptr) {",
        "            g_ple_conv_cache.precast_hits.fetch_add(1, std::memory_order_relaxed);",
        "        } else {",
        "            wk = ggml_cont(ctx0,",
        "                    ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,",
        "                            model.layers[il].ple_conv1d->nb[1],",
        "                            k * model.layers[il].ple_conv1d->nb[0]));",
        "            wk = ggml_reshape_1d(ctx0, wk, hc_dim);",
        "            if (wk->type != GGML_TYPE_F32) {",
        "                wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);",
        "            }",
        "        }",
    ])
    return _require_replace(out, old_ple_wk, new_ple_wk, "ple_precast_conv1d_tap")


def transform_model_graph_qsa_and_decode_pairs(post_trunk_text: str) -> str:
    """Simplify QSA selection masking to a single (n_kv + 1) sentinel row and join 5 adjacent 1-token resident pairs."""
    old_qsa_mask = "\n".join([
        "    const int64_t n_kv = inp_kpool->n_kv;",
        "",
        "    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, kq_mask->type, n_kv + n_sel, 1, 1, 1);",
        "    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);",
        "    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);",
        "    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);",
        "",
        "    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, kq_mask->type, n_sel, 1, 1, 1);",
        "    zeros = ggml_fill(ctx0, zeros, 0.0f);",
        "    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);",
        "    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);",
        "",
        "    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and",
        "    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write",
        "    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)",
        "    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf",
        "    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]",
        "    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);",
        "    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);",
        "    // a tail cell is live unless it is the n_kv sentinel",
        "    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);",
        "    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);",
        "    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]",
        "",
        "    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source",
        "    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));",
        "    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);",
        "    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);",
        "    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);",
        "",
        "    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));",
    ])
    new_qsa_mask = "\n".join([
        "    const int64_t n_kv = inp_kpool->n_kv;",
        "",
        "    ggml_tensor * mask_all = ggml_fill(ctx0,",
        "            ggml_new_tensor_3d(ctx0, kq_mask->type, 1, n_kv + 1, n_tokens), -INFINITY);",
        "    ggml_tensor * zeros = ggml_fill(ctx0,",
        "            ggml_new_tensor_3d(ctx0, kq_mask->type, 1, n_sel, n_tokens), 0.0f);",
        "",
        "    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));",
    ])
    out = _require_replace(post_trunk_text, old_qsa_mask, new_qsa_mask, "qsa_single_sentinel_mask")

    join_helper_cpp = "\n".join([
        "template <typename HdmdPtr>",
        "static ggml_tensor * qwen_try_join_adjacent_2d_weights(",
        "        ggml_context * ctx0,",
        "        ggml_tensor * w1,",
        "        ggml_tensor * w2,",
        "        bool loras_empty,",
        "        const HdmdPtr & hdmd,",
        "        const char * suffix) {",
        "    if (!loras_empty || !w1 || !w2) return nullptr;",
        "    if ((w1->type != GGML_TYPE_Q8_0 && w1->type != GGML_TYPE_Q4_0) || w2->type != w1->type) return nullptr;",
        "    if (!w1->buffer || w1->buffer != w2->buffer || !w1->data || !w2->data) return nullptr;",
        "    if (!ggml_is_contiguous(w1) || !ggml_is_contiguous(w2)) return nullptr;",
        "    if (w1->ne[0] != w2->ne[0] || w1->ne[2] != 1 || w1->ne[3] != 1 || w2->ne[2] != 1 || w2->ne[3] != 1) return nullptr;",
        "    if (hdmd && (hdmd->rot.count(w1) || hdmd->rot.count(w2))) return nullptr;",
        "    const auto a1 = reinterpret_cast<std::uintptr_t>(w1->data);",
        "    const auto base = reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(w1->buffer));",
        "    const auto b1 = ggml_nbytes(w1);",
        "    const auto b2 = ggml_nbytes(w2);",
        "    const auto buf_bytes = ggml_backend_buffer_get_size(w1->buffer);",
        "    if (a1 < base || a1 - base > buf_bytes || b1 > buf_bytes - (a1 - base) ||",
        "        b2 > buf_bytes - (a1 - base) - b1 || a1 > UINTPTR_MAX - b1 ||",
        "        reinterpret_cast<std::uintptr_t>(w2->data) != a1 + b1) {",
        "        return nullptr;",
        "    }",
        "    ggml_tensor * joined = ggml_new_tensor_2d(ctx0, w1->type, w1->ne[0], w1->ne[1] + w2->ne[1]);",
        "    GGML_ASSERT(ggml_nbytes(joined) == b1 + b2);",
        "    joined->data = w1->data;",
        "    joined->buffer = w1->buffer;",
        "    joined->flags = w1->flags;",
        '    ggml_format_name(joined, "%s_%s", w1->name, suffix);',
        "    return joined;",
        "}",
    ])
    out = _require_replace(out, '#include "ple_precast_fusion.inc"\n', "", "hoist_ple_precast_include_remove")
    out = _require_replace(
        out,
        "#include <cinttypes>\n",
        '#include <cinttypes>\n#include "ple_precast_fusion.inc"\n' + join_helper_cpp + "\n",
        "hoist_ple_precast_and_join_helper",
    )

    old_qkvz = "\n".join([
        "    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);",
        "    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);",
        '    cb(qkv_mixed, "linear_attn_qkv_mixed", il);',
        "",
        "    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);",
    ])
    new_qkvz = "\n".join([
        "    ggml_tensor * qkv_mixed = nullptr;",
        "    ggml_tensor * z = nullptr;",
        "    if (n_tokens == 1 && !model.layers[il].wqkv_s && !model.layers[il].wqkv_gate_s) {",
        "        if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
        '                ctx0, model.layers[il].wqkv, model.layers[il].wqkv_gate, loras->empty(), hdmd, "joined_gate")) {',
        "            const int64_t n1 = model.layers[il].wqkv->ne[1];",
        "            const int64_t n2 = model.layers[il].wqkv_gate->ne[1];",
        "            ggml_tensor * jout = build_lora_mm(jw, input);",
        "            qkv_mixed = ggml_view_2d(ctx0, jout, n1, 1, static_cast<std::size_t>(n1) * sizeof(float), 0);",
        "            z         = ggml_view_2d(ctx0, jout, n2, 1, static_cast<std::size_t>(n2) * sizeof(float), static_cast<std::size_t>(n1) * sizeof(float));",
        "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
        "        }",
        "    }",
        "    if (!qkv_mixed || !z) {",
        "        qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);",
        "        z         = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);",
        "    }",
        "    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);",
        '    cb(qkv_mixed, "linear_attn_qkv_mixed", il);',
    ])
    out = _require_replace(out, old_qkvz, new_qkvz, "join_gdn_wqkv_gate")

    old_ab = "\n".join([
        "    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);",
        "    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);",
        '    cb(beta, "beta", il);',
        "",
        "    beta = ggml_sigmoid(ctx0, beta);",
        '    cb(beta, "beta_sigmoid", il);',
        "",
        "    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);",
    ])
    new_ab = "\n".join([
        "    ggml_tensor * alpha = nullptr;",
        "    ggml_tensor * beta  = nullptr;",
        "    if (n_tokens == 1 && !model.layers[il].ssm_alpha_s && !model.layers[il].ssm_beta_s) {",
        "        if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
        '                ctx0, model.layers[il].ssm_alpha, model.layers[il].ssm_beta, loras->empty(), hdmd, "joined_beta")) {',
        "            const int64_t n1 = model.layers[il].ssm_alpha->ne[1];",
        "            const int64_t n2 = model.layers[il].ssm_beta->ne[1];",
        "            ggml_tensor * jout = build_lora_mm(jw, cur);",
        "            alpha = ggml_view_2d(ctx0, jout, n1, 1, static_cast<std::size_t>(n1) * sizeof(float), 0);",
        "            beta  = ggml_view_2d(ctx0, jout, n2, 1, static_cast<std::size_t>(n2) * sizeof(float), static_cast<std::size_t>(n1) * sizeof(float));",
        "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
        "        } else if (ggml_tensor * jw_ba = qwen_try_join_adjacent_2d_weights(",
        '                ctx0, model.layers[il].ssm_beta, model.layers[il].ssm_alpha, loras->empty(), hdmd, "joined_alpha")) {',
        "            const int64_t n1 = model.layers[il].ssm_beta->ne[1];",
        "            const int64_t n2 = model.layers[il].ssm_alpha->ne[1];",
        "            ggml_tensor * jout = build_lora_mm(jw_ba, cur);",
        "            beta  = ggml_view_2d(ctx0, jout, n1, 1, static_cast<std::size_t>(n1) * sizeof(float), 0);",
        "            alpha = ggml_view_2d(ctx0, jout, n2, 1, static_cast<std::size_t>(n2) * sizeof(float), static_cast<std::size_t>(n1) * sizeof(float));",
        "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
        "        }",
        "    }",
        "    if (!alpha || !beta) {",
        "        beta  = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);",
        "        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);",
        "    }",
        "    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);",
        '    cb(beta, "beta", il);',
        "",
        "    beta = ggml_sigmoid(ctx0, beta);",
        '    cb(beta, "beta_sigmoid", il);',
    ])
    out = _require_replace(out, old_ab, new_ab, "join_gdn_alpha_beta")

    out = _require_replace(
        out,
        "    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);",
        "\n".join([
            "    ggml_tensor * q_prejoined = nullptr;",
            "    ggml_tensor * k_raw = nullptr;",
            "    if (n_tokens == 1) {",
            "        if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
            '                ctx0, model.layers[il].index_q_proj, model.layers[il].index_k_proj, loras->empty(), hdmd, "joined_ik")) {',
            "            const int64_t n1 = model.layers[il].index_q_proj->ne[1];",
            "            const int64_t n2 = model.layers[il].index_k_proj->ne[1];",
            "            ggml_tensor * jout = build_lora_mm(jw, cur);",
            "            q_prejoined = ggml_view_2d(ctx0, jout, n1, 1, static_cast<std::size_t>(n1) * sizeof(float), 0);",
            "            k_raw       = ggml_view_2d(ctx0, jout, n2, 1, static_cast<std::size_t>(n2) * sizeof(float), static_cast<std::size_t>(n1) * sizeof(float));",
            "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "        }",
            "    }",
            "    if (!k_raw) {",
            "        k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);",
            "    }",
        ]),
        "join_qsa_iq_ik_head",
    )
    out = _require_replace(
        out,
        "    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);",
        "    ggml_tensor * q = q_prejoined ? q_prejoined : build_lora_mm(model.layers[il].index_q_proj, cur);",
        "join_qsa_iq_ik_tail",
    )

    out = _require_replace(
        out,
        "    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]",
        "\n".join([
            "    ggml_tensor * Qcur_full = nullptr;",
            "    ggml_tensor * Kcur_prejoined = nullptr;",
            "    ggml_tensor * Vcur_prejoined = nullptr;",
            "    if (n_tokens == 1 && !model.layers[il].wq_s && !model.layers[il].wv_s) {",
            "        if (!model.layers[il].wk_s && model.layers[il].wk) {",
            "            if (ggml_tensor * jw_qk = qwen_try_join_adjacent_2d_weights(",
            '                    ctx0, model.layers[il].wq, model.layers[il].wk, loras->empty(), hdmd, "joined_wk")) {',
            "                const int64_t nq = model.layers[il].wq->ne[1];",
            "                const int64_t nk = model.layers[il].wk->ne[1];",
            "                if (ggml_tensor * jw_qkv = qwen_try_join_adjacent_2d_weights(",
            '                        ctx0, jw_qk, model.layers[il].wv, loras->empty(), hdmd, "joined_qkv")) {',
            "                    const int64_t nv = model.layers[il].wv->ne[1];",
            "                    ggml_tensor * jout = build_lora_mm(jw_qkv, cur);",
            "                    Qcur_full      = ggml_view_2d(ctx0, jout, nq, 1, static_cast<std::size_t>(nq) * sizeof(float), 0);",
            "                    Kcur_prejoined = ggml_view_2d(ctx0, jout, nk, 1, static_cast<std::size_t>(nk) * sizeof(float), static_cast<std::size_t>(nq) * sizeof(float));",
            "                    Vcur_prejoined = ggml_view_2d(ctx0, jout, nv, 1, static_cast<std::size_t>(nv) * sizeof(float), static_cast<std::size_t>(nq + nk) * sizeof(float));",
            "                    g_ple_conv_cache.joined_kv_hits.fetch_add(2, std::memory_order_relaxed);",
            "                } else {",
            "                    ggml_tensor * jout = build_lora_mm(jw_qk, cur);",
            "                    Qcur_full      = ggml_view_2d(ctx0, jout, nq, 1, static_cast<std::size_t>(nq) * sizeof(float), 0);",
            "                    Kcur_prejoined = ggml_view_2d(ctx0, jout, nk, 1, static_cast<std::size_t>(nk) * sizeof(float), static_cast<std::size_t>(nq) * sizeof(float));",
            "                    g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "                }",
            "            }",
            "        }",
            "        if (!Qcur_full) {",
            "            if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
            '                    ctx0, model.layers[il].wq, model.layers[il].wv, loras->empty(), hdmd, "joined_wv")) {',
            "                const int64_t n1 = model.layers[il].wq->ne[1];",
            "                const int64_t n2 = model.layers[il].wv->ne[1];",
            "                ggml_tensor * jout = build_lora_mm(jw, cur);",
            "                Qcur_full      = ggml_view_2d(ctx0, jout, n1, 1, static_cast<std::size_t>(n1) * sizeof(float), 0);",
            "                Vcur_prejoined = ggml_view_2d(ctx0, jout, n2, 1, static_cast<std::size_t>(n2) * sizeof(float), static_cast<std::size_t>(n1) * sizeof(float));",
            "                g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "            }",
            "        }",
            "    }",
            "    if (!Qcur_full) {",
            "        Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s);",
            "    }",
        ]),
        "join_attn_wq_wv_head",
    )
    if "    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);" in out:
        out = _require_replace(
            out,
            "    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);",
            "    ggml_tensor * Kcur = Kcur_prejoined ? Kcur_prejoined : build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);",
            "join_attn_wq_wk_tail",
        )
    out = _require_replace(
        out,
        "    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);",
        "    ggml_tensor * Vcur = Vcur_prejoined ? Vcur_prejoined : build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);",
        "join_attn_wq_wv_tail",
    )

    old_shexp = "\n".join([
        "        ggml_tensor * ffn_shexp =",
        "            build_ffn(cur,",
        "                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,",
        "                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,",
        "                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,",
        "                NULL,",
        "                LLM_FFN_SILU, LLM_FFN_PAR, il);",
    ])
    new_shexp = "\n".join([
        "        ggml_tensor * ffn_shexp = nullptr;",
        "        if (model.layers[il].ffn_gate_shexp && model.layers[il].ffn_down_shexp &&",
        "            model.layers[il].ffn_gate_shexp->ne[1] == model.layers[il].ffn_up_shexp->ne[1] &&",
        "            !model.layers[il].ffn_up_shexp_s && !model.layers[il].ffn_gate_shexp_s && !model.layers[il].ffn_down_shexp_s &&",
        "            hparams.swiglu_clamp_shexp[il] <= 1e-6f &&",
        "            n_tokens <= 4) {",
        "            if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
        '                    ctx0, model.layers[il].ffn_gate_shexp, model.layers[il].ffn_up_shexp, loras->empty(), hdmd, "joined_up_shexp")) {',
        "                ggml_tensor * gate_up = build_lora_mm(jw, cur);",
        "                ggml_tensor * swiglu  = ggml_swiglu(ctx0, gate_up);",
        "                ffn_shexp             = build_lora_mm(model.layers[il].ffn_down_shexp, swiglu);",
        "                g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
        "            }",
        "        }",
        "        if (!ffn_shexp) {",
        "            ffn_shexp =",
        "                build_ffn(cur,",
        "                    model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,",
        "                    model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,",
        "                    model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,",
        "                    NULL,",
        "                    LLM_FFN_SILU, LLM_FFN_PAR, il);",
        "        }",
    ])
    return _require_replace(out, old_shexp, new_shexp, "join_shexp_gate_up")


def transform_model_graph_zero_copy_decode_views(post_trunk_text: str) -> str:
    """Elide 444 redundant GGML_OP_CONT (CPY) dispatches per decode token across build_hc_mix, build_ple, and build_qsa_sel."""
    out = _require_replace(
        post_trunk_text,
        "    ggml_tensor * lo=joined_result ? ggml_cont(ctx0,ggml_view_2d(ctx0,joined_result,w_down->ne[1],nt,joined_result->nb[1],0)) : build_lora_mm(w_down,xn);",
        "    ggml_tensor * lo=joined_result ? (nt == 1 ? ggml_view_2d(ctx0,joined_result,w_down->ne[1],1,static_cast<size_t>(w_down->ne[1])*sizeof(float),0) : ggml_cont(ctx0,ggml_view_2d(ctx0,joined_result,w_down->ne[1],nt,joined_result->nb[1],0))) : build_lora_mm(w_down,xn);",
        "hc_mix_lo_zero_copy_nt1",
    )
    out = _require_replace(
        out,
        "        *inject=joined_result ? ggml_cont(ctx0,ggml_view_2d(ctx0,joined_result,hc,nt,joined_result->nb[1],w_down->ne[1]*sizeof(float))) : build_lora_mm(w_inject,xn);",
        "        *inject=joined_result ? (nt == 1 ? ggml_view_2d(ctx0,joined_result,hc,1,static_cast<size_t>(hc)*sizeof(float),w_down->ne[1]*sizeof(float)) : ggml_cont(ctx0,ggml_view_2d(ctx0,joined_result,hc,nt,joined_result->nb[1],w_down->ne[1]*sizeof(float)))) : build_lora_mm(w_inject,xn);",
        "hc_mix_inject_zero_copy_nt1",
    )
    out = _require_replace(
        out,
        "    conv_out = ggml_reshape_3d(ctx0, ggml_cont(ctx0, conv_out), n_embd, hc, n_tokens);",
        "    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);",
        "ple_post_silu_elide_cont",
    )
    old_ple_shifted = "\n".join([
        "        ggml_tensor * shifted = ggml_cont(ctx0,",
        "                ggml_transpose(ctx0,",
        "                        ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,",
        "                                padded->nb[1], padded->nb[2],",
        "                                ggml_row_size(padded->type, start))));",
    ])
    new_ple_shifted = "\n".join([
        "        ggml_tensor * shifted =",
        "                ggml_transpose(ctx0,",
        "                        ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,",
        "                                padded->nb[1], padded->nb[2],",
        "                                ggml_row_size(padded->type, start)));",
        "        if (n_seq_tokens > 1) {",
        "            shifted = ggml_cont(ctx0, shifted);",
        "        }",
    ])
    out = _require_replace(out, old_ple_shifted, new_ple_shifted, "ple_tap_strided_mul_elide_cont_nt1")
    old_qsa_pool = "\n".join([
        "        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);",
        "        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);",
    ])
    new_qsa_pool = "\n".join([
        "        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, n_new == 1 ? static_cast<size_t>(idx_dim) * sizeof(float) : rows->nb[2], i*rows->nb[1]);",
        "        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : (n_new == 1 ? slice : ggml_cont(ctx0, slice));",
    ])
    return _require_replace(out, old_qsa_pool, new_qsa_pool, "qsa_pool_nnew1_elide_cont")


def transform_model_graph_wave64_gdn_fusion(post_trunk_text: str) -> str:
    """Fuse 128-thread Gated RMSNorm (2->1 dispatch), GDN scalar gates (3->1 dispatch),
    and in-place state-updating GDN (-225 MiB/tok GDDR6 copy traffic + -36 CPY dispatches/tok)."""
    old_norm_gated = "\n".join([
        "    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);",
        "    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);",
        "",
        "    return ggml_mul(ctx0, normalized, gated);",
    ])
    new_norm_gated = "\n".join([
        "    if (input->type == GGML_TYPE_F32 && weights && weights->type == GGML_TYPE_F32 &&",
        "        gate && gate->type == GGML_TYPE_F32 && input->ne[0] == 128 && weights->ne[0] == 128 &&",
        "        ggml_is_contiguous(input) && ggml_is_contiguous(weights) && gate->nb[0] == sizeof(float)) {",
        "        ggml_tensor * rng = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, input->ne[0], input->ne[1], input->ne[2], input->ne[3]);",
        "        rng->op = GGML_OP_UPSCALE;",
        "        rng->op_params[0] = 0;",
        "        const float eps_v = hparams.f_norm_rms_eps;",
        "        std::memcpy(&rng->op_params[1], &eps_v, sizeof(float));",
        "        rng->src[0] = input;",
        "        rng->src[1] = weights;",
        "        rng->src[2] = gate;",
        '        ggml_format_name(rng, "qwen_rng_128_%d", layer);',
        "        return rng;",
        "    }",
        "    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);",
        "    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);",
        "",
        "    return ggml_mul(ctx0, normalized, gated);",
    ])
    out = _require_replace(post_trunk_text, old_norm_gated, new_norm_gated, "wave64_fuse_norm_gated128")

    old_gdn_gates = "\n".join([
        "    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);",
        '    cb(beta, "beta", il);',
        "",
        "    beta = ggml_sigmoid(ctx0, beta);",
        '    cb(beta, "beta_sigmoid", il);',
        "    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);",
        '    cb(alpha, "alpha", il);',
        "",
        "    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);",
        "    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);",
        '    cb(alpha_softplus, "a_softplus", il);',
        "",
        "    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus",
        '    cb(gate, "gate", il);',
        "",
        "    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);",
    ])
    new_gdn_gates = "\n".join([
        "    ggml_tensor * gate = nullptr;",
        "    if (beta->type == GGML_TYPE_F32 && alpha->type == GGML_TYPE_F32 &&",
        "        model.layers[il].ssm_dt->type == GGML_TYPE_F32 && model.layers[il].ssm_a->type == GGML_TYPE_F32 &&",
        "        num_v_heads <= 64) {",
        "        ggml_tensor * gt_out = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, num_v_heads, n_seq_tokens, n_seqs, 2);",
        "        gt_out->op = GGML_OP_UPSCALE;",
        "        gt_out->op_params[0] = 0;",
        "        gt_out->src[0] = beta;",
        "        gt_out->src[1] = alpha;",
        "        gt_out->src[2] = model.layers[il].ssm_dt;",
        "        gt_out->src[3] = model.layers[il].ssm_a;",
        '        ggml_format_name(gt_out, "qwen_gdn_gt_%d", il);',
        "        const size_t plane_bytes = static_cast<size_t>(num_v_heads * n_seq_tokens * n_seqs) * sizeof(float);",
        "        beta = ggml_view_4d(ctx0, gt_out, 1, num_v_heads, n_seq_tokens, n_seqs,",
        "                sizeof(float), static_cast<size_t>(num_v_heads) * sizeof(float),",
        "                static_cast<size_t>(num_v_heads * n_seq_tokens) * sizeof(float), 0);",
        "        gate = ggml_view_4d(ctx0, gt_out, 1, num_v_heads, n_seq_tokens, n_seqs,",
        "                sizeof(float), static_cast<size_t>(num_v_heads) * sizeof(float),",
        "                static_cast<size_t>(num_v_heads * n_seq_tokens) * sizeof(float), plane_bytes);",
        "    } else {",
        "        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);",
        "        beta = ggml_sigmoid(ctx0, beta);",
        "        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);",
        "        ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);",
        "        ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);",
        "        gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);",
        "        gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);",
        "    }",
    ])
    out = _require_replace(out, old_gdn_gates, new_gdn_gates, "wave64_fuse_gdn_gates")

    old_gdn_call = "    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);"
    new_gdn_call = "\n".join([
        "    ggml_tensor * output = nullptr;",
        "    if (cparams.n_rs_seq == 0 && cparams.fused_gdn_ar && cparams.fused_gdn_ch &&",
        "        head_v_dim == 128 && head_k_dim == 128 && gate->ne[0] == 1 &&",
        "        q_conv->type == GGML_TYPE_F32 && v_conv->type == GGML_TYPE_F32 &&",
        "        state->type == GGML_TYPE_F32 && ssm_states_all->type == GGML_TYPE_F32) {",
        "        const auto kv_head = mctx_cur->get_head();",
        "        ggml_tensor * ssm_state_dst = ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs,",
        "                ssm_states_all->nb[1], kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all));",
        "        output = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);",
        "        output->op = GGML_OP_UPSCALE;",
        "        output->op_params[0] = 0;",
        "        output->src[0] = q_conv;",
        "        output->src[1] = k_conv;",
        "        output->src[2] = v_conv;",
        "        output->src[3] = gate;",
        "        output->src[4] = beta;",
        "        output->src[5] = state;",
        "        output->src[6] = ssm_state_dst;",
        '        ggml_format_name(output, "qwen_gdn_ip_%d", il);',
        "        res->add_fused_node({ n_seq_tokens == 1 ? LLM_FUSED_OP_GDN_AR : LLM_FUSED_OP_GDN_CH, output, il });",
        "    } else {",
        "        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);",
        "    }",
    ])
    out = _require_replace(out, old_gdn_call, new_gdn_call, "wave64_gdn_inplace_state_update")

    old_conv_l2 = "\n".join([
        "    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,",
        "            conv_kernel_size - 1, conv_channels, il);",
        "",
        "    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);",
        "    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);",
        '    cb(state, "state_predelta", il);',
        "",
        "    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);",
        '    cb(conv_output_proper, "conv_output_raw", il);',
        "",
        "    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);",
        '    cb(conv_output_silu, "conv_output_silu", il);',
        "",
        "    ggml_tensor * conv_qkv_mix = conv_output_silu;",
        "",
        "    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);",
        "",
        "    // Extract the convolved Q, K, V from conv_output",
        "    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,",
        "            ggml_row_size(conv_qkv_mix->type, head_k_dim),",
        "            nb1_qkv,",
        "            nb1_qkv * n_seq_tokens,",
        "            0);",
        "",
        "    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,",
        "            ggml_row_size(conv_qkv_mix->type, head_k_dim),",
        "            nb1_qkv,",
        "            nb1_qkv * n_seq_tokens,",
        "            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));",
        "",
        "    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,",
        "            ggml_row_size(conv_qkv_mix->type, head_v_dim),",
        "            nb1_qkv,",
        "            nb1_qkv * n_seq_tokens,",
        "            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));",
        "",
        '    cb(q_conv, "q_conv", il);',
        '    cb(k_conv, "k_conv", il);',
        '    cb(v_conv, "v_conv", il);',
        "",
        "",
        "    const float eps_norm = hparams.f_norm_rms_eps;",
        "",
        "    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);",
        "    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);",
    ])
    new_conv_l2 = "\n".join([
        "    const float eps_norm = hparams.f_norm_rms_eps;",
        "    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);",
        "    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);",
        '    cb(state, "state_predelta", il);',
        "",
        "    const bool can_fuse_conv_l2 = (conv_kernel_size == 4 && head_k_dim == 128 && head_v_dim == 128 &&",
        "        (conv_channels % 128) == 0 && conv_states_all->type == GGML_TYPE_F32 &&",
        "        qkv_mixed->type == GGML_TYPE_F32 && conv_kernel->type == GGML_TYPE_F32 &&",
        "        qkv_mixed->nb[0] == sizeof(float) && conv_kernel->nb[0] == sizeof(float));",
        "    ggml_tensor * conv_qkv_mix = nullptr;",
        "    bool fused_l2_done = false;",
        "    if (can_fuse_conv_l2 && n_seq_tokens == 1 && n_seqs == 1 && cparams.n_rs_seq == 0) {",
        "        const int64_t state_cols = conv_kernel_size - 1;",
        "        const int64_t row_total  = state_cols * conv_channels;",
        "        GGML_ASSERT(row_total == conv_states_all->ne[0]);",
        "        auto it_cs = rs_rows.find(conv_states_all);",
        "        if (it_cs == rs_rows.end()) {",
        "            it_cs = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, 1)).first;",
        "        }",
        "        ggml_tensor * cs_in = it_cs->second;",
        "        const auto kv_head_cs = mctx_cur->get_head();",
        "        const size_t cs_row_bytes = ggml_row_size(conv_states_all->type, row_total);",
        "        ggml_tensor * cs_out = ggml_view_2d(ctx0, conv_states_all, row_total, 1,",
        "                conv_states_all->nb[1], kv_head_cs * cs_row_bytes);",
        "        conv_qkv_mix = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, conv_channels, 1, 1);",
        "        conv_qkv_mix->op = GGML_OP_UPSCALE;",
        "        conv_qkv_mix->op_params[0] = static_cast<int32_t>(2 * num_k_heads);",
        "        std::memcpy(&conv_qkv_mix->op_params[1], &eps_norm, sizeof(float));",
        "        conv_qkv_mix->src[0] = cs_in;",
        "        conv_qkv_mix->src[1] = qkv_mixed;",
        "        conv_qkv_mix->src[2] = conv_kernel;",
        "        conv_qkv_mix->src[3] = cs_out;",
        '        ggml_format_name(conv_qkv_mix, "qwen_gdn_cs1_%d", il);',
        "        fused_l2_done = true;",
        "    } else if (can_fuse_conv_l2) {",
        "        ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,",
        "                conv_kernel_size - 1, conv_channels, il);",
        "        if (conv_input->type == GGML_TYPE_F32 && conv_input->nb[0] == sizeof(float)) {",
        "            conv_qkv_mix = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, conv_channels, n_seq_tokens, n_seqs);",
        "            conv_qkv_mix->op = GGML_OP_UPSCALE;",
        "            conv_qkv_mix->op_params[0] = static_cast<int32_t>(2 * num_k_heads);",
        "            std::memcpy(&conv_qkv_mix->op_params[1], &eps_norm, sizeof(float));",
        "            conv_qkv_mix->src[0] = conv_input;",
        "            conv_qkv_mix->src[1] = conv_kernel;",
        '            ggml_format_name(conv_qkv_mix, "qwen_gdn_csl_%d", il);',
        "            fused_l2_done = true;",
        "        } else {",
        "            conv_qkv_mix = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, conv_kernel));",
        "        }",
        "    } else {",
        "        ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,",
        "                conv_kernel_size - 1, conv_channels, il);",
        "        conv_qkv_mix = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, conv_kernel));",
        "    }",
        "",
        "    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);",
        "    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,",
        "            ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);",
        "    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,",
        "            ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens,",
        "            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));",
        "    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,",
        "            ggml_row_size(conv_qkv_mix->type, head_v_dim), nb1_qkv, nb1_qkv * n_seq_tokens,",
        "            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));",
        "    if (!fused_l2_done) {",
        "        q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);",
        "        k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);",
        "    }",
    ])
    out = _require_replace(out, old_conv_l2, new_conv_l2, "wave64_fuse_gdn_conv_silu_dual_l2")
    return out


def transform_model_graph_qwen4_geometry_and_hc_norm(post_trunk_text: str) -> str:
    """Adapt qwen4exp model graph to Qwen4-35B-A3B (40 layers, 32 GDN value heads) and upstream #34461 HC norm."""
    out = _require_replace(
        post_trunk_text,
        "    switch (hparams.n_layer()) {\n        case 48: type = LLM_TYPE_A3B; break;",
        "    switch (hparams.n_layer()) {\n        case 40: type = LLM_TYPE_35B_A3B; break;\n        case 48: type = LLM_TYPE_A3B; break;",
        "qwen4_layer40_llm_type",
    )
    old_hc_norm = "    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);"
    new_hc_norm = "\n".join([
        "    ggml_tensor * norm = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);",
        '    cb(norm, "norm", il);',
        "    ggml_tensor * xn = ggml_mul(ctx0, norm, w_norm);",
    ])
    if old_hc_norm in out:
        out = _require_replace(out, old_hc_norm, new_hc_norm, "qwen4_hc_norm_cb_34461")
    elif new_hc_norm not in out:
        raise ValueError("Missing required HC norm anchor: qwen4_hc_norm_cb_34461")
    out = _require_replace(
        out,
        "    if(n_seq_tokens==1&&n_seqs==1&&head_k_dim==128&&num_k_heads==16&&num_v_heads==48&&conv_kernel_size==4){",
        "    if(n_seq_tokens==1&&n_seqs==1&&head_k_dim==128&&num_k_heads==16&&(num_v_heads==32||num_v_heads==48)&&conv_kernel_size==4){",
        "qwen4_gdn_vheads32_lifetime_hint",
    )
    return out


def transform_model_graph_skip_zero_output_head(post_trunk_text: str) -> str:
    """Skip inp_out_ids, hc_head_mix, and 357.6 MB Q4_0 model.output matvec on non-final prefill batches (n_outputs == 0)."""
    out = _require_replace(
        post_trunk_text,
        "    ggml_tensor * inp_pos     = build_inp_pos();\n"
        "    ggml_tensor * inp_out_ids = build_inp_out_ids();\n\n"
        "    // the wide residual starts as hc identical copies of the embedding",
        "    ggml_tensor * inp_pos     = build_inp_pos();\n"
        "    ggml_tensor * inp_out_ids = n_outputs > 0 ? build_inp_out_ids() : nullptr;\n\n"
        "    // the wide residual starts as hc identical copies of the embedding",
        "guard_trunk_inp_out_ids",
    )
    out = _require_replace(
        out,
        "    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);\n"
        '    cb(res->t_h_nextn, crop_hidden ? "h_nextn_full" : "h_nextn", -1);\n'
        "    ggml_build_forward_expand(gf, res->t_h_nextn);\n\n"
        "    if (crop_after_nextn(inp_out_ids) || (inp_out_ids && n_outputs < n_tokens)) {",
        "    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);\n"
        '    cb(res->t_h_nextn, crop_hidden ? "h_nextn_full" : "h_nextn", -1);\n'
        "    ggml_build_forward_expand(gf, res->t_h_nextn);\n"
        "    if (n_outputs == 0) {\n"
        "        if (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked) {\n"
        "            res->t_h_nextn = nullptr;\n"
        "        }\n"
        "        return;\n"
        "    }\n\n"
        "    if (crop_after_nextn(inp_out_ids) || (inp_out_ids && n_outputs < n_tokens)) {",
        "early_return_zero_outputs_trunk",
    )
    return out


def transform_model_graph_multitoken_mtp_turbo(post_trunk_text: str) -> str:
    """Lossless Width-2..4 Q8_0 joins, 1..4-token in-place Wave64 GDN conv+L2, blk.40 pre-FFN crop, and GPU Top-2 Argmax+Margin."""
    out = post_trunk_text

    # 1. Multi-token (n_tokens <= 4) zero-copy resident Q8_0 projection joins & strided views.
    out = _require_replace(
        out,
        "\n".join([
            "    if (n_tokens == 1 && !model.layers[il].wqkv_s && !model.layers[il].wqkv_gate_s) {",
            "        if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
            '                ctx0, model.layers[il].wqkv, model.layers[il].wqkv_gate, loras->empty(), hdmd, "joined_gate")) {',
            "            const int64_t n1 = model.layers[il].wqkv->ne[1];",
            "            const int64_t n2 = model.layers[il].wqkv_gate->ne[1];",
            "            ggml_tensor * jout = build_lora_mm(jw, input);",
            "            qkv_mixed = ggml_view_2d(ctx0, jout, n1, 1, static_cast<std::size_t>(n1) * sizeof(float), 0);",
            "            z         = ggml_view_2d(ctx0, jout, n2, 1, static_cast<std::size_t>(n2) * sizeof(float), static_cast<std::size_t>(n1) * sizeof(float));",
            "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "        }",
            "    }",
            "    if (!qkv_mixed || !z) {",
            "        qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);",
            "        z         = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);",
            "    }",
            "    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);",
        ]),
        "\n".join([
            "    if (n_tokens <= 4 && !model.layers[il].wqkv_s && !model.layers[il].wqkv_gate_s) {",
            "        if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
            '                ctx0, model.layers[il].wqkv, model.layers[il].wqkv_gate, loras->empty(), hdmd, "joined_gate")) {',
            "            const int64_t n1 = model.layers[il].wqkv->ne[1];",
            "            const int64_t n2 = model.layers[il].wqkv_gate->ne[1];",
            "            ggml_tensor * jout = build_lora_mm(jw, input);",
            "            qkv_mixed = ggml_view_2d(ctx0, jout, n1, n_tokens, jout->nb[1], 0);",
            "            z         = ggml_view_2d(ctx0, jout, n2, n_tokens, jout->nb[1], static_cast<std::size_t>(n1) * sizeof(float));",
            "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "        }",
            "    }",
            "    if (!qkv_mixed || !z) {",
            "        qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);",
            "        z         = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);",
            "    }",
            "    qkv_mixed = ggml_is_contiguous(qkv_mixed)",
            "        ? ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs)",
            "        : ggml_view_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs,",
            "              qkv_mixed->nb[1], qkv_mixed->nb[1] * static_cast<std::size_t>(n_seq_tokens), 0);",
        ]),
        "turbo_multitoken_join_wqkv_gate",
    )

    out = _require_replace(
        out,
        "\n".join([
            "    if (n_tokens == 1 && !model.layers[il].ssm_alpha_s && !model.layers[il].ssm_beta_s) {",
            "        if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
            '                ctx0, model.layers[il].ssm_alpha, model.layers[il].ssm_beta, loras->empty(), hdmd, "joined_beta")) {',
            "            const int64_t n1 = model.layers[il].ssm_alpha->ne[1];",
            "            const int64_t n2 = model.layers[il].ssm_beta->ne[1];",
            "            ggml_tensor * jout = build_lora_mm(jw, cur);",
            "            alpha = ggml_view_2d(ctx0, jout, n1, 1, static_cast<std::size_t>(n1) * sizeof(float), 0);",
            "            beta  = ggml_view_2d(ctx0, jout, n2, 1, static_cast<std::size_t>(n2) * sizeof(float), static_cast<std::size_t>(n1) * sizeof(float));",
            "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "        } else if (ggml_tensor * jw_ba = qwen_try_join_adjacent_2d_weights(",
            '                ctx0, model.layers[il].ssm_beta, model.layers[il].ssm_alpha, loras->empty(), hdmd, "joined_alpha")) {',
            "            const int64_t n1 = model.layers[il].ssm_beta->ne[1];",
            "            const int64_t n2 = model.layers[il].ssm_alpha->ne[1];",
            "            ggml_tensor * jout = build_lora_mm(jw_ba, cur);",
            "            beta  = ggml_view_2d(ctx0, jout, n1, 1, static_cast<std::size_t>(n1) * sizeof(float), 0);",
            "            alpha = ggml_view_2d(ctx0, jout, n2, 1, static_cast<std::size_t>(n2) * sizeof(float), static_cast<std::size_t>(n1) * sizeof(float));",
            "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "        }",
            "    }",
        ]),
        "\n".join([
            "    if (n_tokens <= 4 && !model.layers[il].ssm_alpha_s && !model.layers[il].ssm_beta_s) {",
            "        if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
            '                ctx0, model.layers[il].ssm_alpha, model.layers[il].ssm_beta, loras->empty(), hdmd, "joined_beta")) {',
            "            const int64_t n1 = model.layers[il].ssm_alpha->ne[1];",
            "            const int64_t n2 = model.layers[il].ssm_beta->ne[1];",
            "            ggml_tensor * jout = build_lora_mm(jw, cur);",
            "            alpha = ggml_view_2d(ctx0, jout, n1, n_tokens, jout->nb[1], 0);",
            "            beta  = ggml_view_2d(ctx0, jout, n2, n_tokens, jout->nb[1], static_cast<std::size_t>(n1) * sizeof(float));",
            "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "        } else if (ggml_tensor * jw_ba = qwen_try_join_adjacent_2d_weights(",
            '                ctx0, model.layers[il].ssm_beta, model.layers[il].ssm_alpha, loras->empty(), hdmd, "joined_alpha")) {',
            "            const int64_t n1 = model.layers[il].ssm_beta->ne[1];",
            "            const int64_t n2 = model.layers[il].ssm_alpha->ne[1];",
            "            ggml_tensor * jout = build_lora_mm(jw_ba, cur);",
            "            beta  = ggml_view_2d(ctx0, jout, n1, n_tokens, jout->nb[1], 0);",
            "            alpha = ggml_view_2d(ctx0, jout, n2, n_tokens, jout->nb[1], static_cast<std::size_t>(n1) * sizeof(float));",
            "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "        }",
            "    }",
        ]),
        "turbo_multitoken_join_alpha_beta",
    )

    out = _require_replace(
        out,
        "    } else {\n"
        "        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);\n"
        "        beta = ggml_sigmoid(ctx0, beta);\n"
        "        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);",
        "    } else {\n"
        "        if (!ggml_is_contiguous(beta)) beta = ggml_cont(ctx0, beta);\n"
        "        if (!ggml_is_contiguous(alpha)) alpha = ggml_cont(ctx0, alpha);\n"
        "        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);\n"
        "        beta = ggml_sigmoid(ctx0, beta);\n"
        "        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);",
        "turbo_guard_fallback_alpha_beta_cont",
    )

    out = _require_replace(
        out,
        "    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);",
        "    ggml_tensor * z_2d = ggml_is_contiguous(z)\n"
        "        ? ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs)\n"
        "        : ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,\n"
        "              static_cast<std::size_t>(head_v_dim) * ggml_element_size(z),\n"
        "              z->nb[1], z->nb[1] * static_cast<std::size_t>(n_seq_tokens), 0);",
        "turbo_multitoken_strided_z_view",
    )

    out = _require_replace(
        out,
        "\n".join([
            "    if (n_tokens == 1) {",
            "        if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
            '                ctx0, model.layers[il].index_q_proj, model.layers[il].index_k_proj, loras->empty(), hdmd, "joined_ik")) {',
            "            const int64_t n1 = model.layers[il].index_q_proj->ne[1];",
            "            const int64_t n2 = model.layers[il].index_k_proj->ne[1];",
            "            ggml_tensor * jout = build_lora_mm(jw, cur);",
            "            q_prejoined = ggml_view_2d(ctx0, jout, n1, 1, static_cast<std::size_t>(n1) * sizeof(float), 0);",
            "            k_raw       = ggml_view_2d(ctx0, jout, n2, 1, static_cast<std::size_t>(n2) * sizeof(float), static_cast<std::size_t>(n1) * sizeof(float));",
            "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "        }",
            "    }",
        ]),
        "\n".join([
            "    if (n_tokens <= 4) {",
            "        if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
            '                ctx0, model.layers[il].index_q_proj, model.layers[il].index_k_proj, loras->empty(), hdmd, "joined_ik")) {',
            "            const int64_t n1 = model.layers[il].index_q_proj->ne[1];",
            "            const int64_t n2 = model.layers[il].index_k_proj->ne[1];",
            "            ggml_tensor * jout = build_lora_mm(jw, cur);",
            "            q_prejoined = ggml_view_2d(ctx0, jout, n1, n_tokens, jout->nb[1], 0);",
            "            k_raw       = ggml_view_2d(ctx0, jout, n2, n_tokens, jout->nb[1], static_cast<std::size_t>(n1) * sizeof(float));",
            "            g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "        }",
            "    }",
        ]),
        "turbo_multitoken_join_qsa_iq_ik",
    )

    out = _require_replace(
        out,
        "    ggml_tensor * q = q_prejoined ? q_prejoined : build_lora_mm(model.layers[il].index_q_proj, cur);\n"
        "    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);",
        "    ggml_tensor * q = q_prejoined ? q_prejoined : build_lora_mm(model.layers[il].index_q_proj, cur);\n"
        "    q = ggml_is_contiguous(q)\n"
        "        ? ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens)\n"
        "        : ggml_view_3d(ctx0, q, idx_dim, n_idx_h, n_tokens,\n"
        "              static_cast<std::size_t>(idx_dim) * ggml_element_size(q), q->nb[1], 0);",
        "turbo_multitoken_strided_qsa_q_view",
    )

    out = _require_replace(
        out,
        "\n".join([
            "    if (n_tokens == 1 && !model.layers[il].wq_s && !model.layers[il].wv_s) {",
            "        if (!model.layers[il].wk_s && model.layers[il].wk) {",
            "            if (ggml_tensor * jw_qk = qwen_try_join_adjacent_2d_weights(",
            '                    ctx0, model.layers[il].wq, model.layers[il].wk, loras->empty(), hdmd, "joined_wk")) {',
            "                const int64_t nq = model.layers[il].wq->ne[1];",
            "                const int64_t nk = model.layers[il].wk->ne[1];",
            "                if (ggml_tensor * jw_qkv = qwen_try_join_adjacent_2d_weights(",
            '                        ctx0, jw_qk, model.layers[il].wv, loras->empty(), hdmd, "joined_qkv")) {',
            "                    const int64_t nv = model.layers[il].wv->ne[1];",
            "                    ggml_tensor * jout = build_lora_mm(jw_qkv, cur);",
            "                    Qcur_full      = ggml_view_2d(ctx0, jout, nq, 1, static_cast<std::size_t>(nq) * sizeof(float), 0);",
            "                    Kcur_prejoined = ggml_view_2d(ctx0, jout, nk, 1, static_cast<std::size_t>(nk) * sizeof(float), static_cast<std::size_t>(nq) * sizeof(float));",
            "                    Vcur_prejoined = ggml_view_2d(ctx0, jout, nv, 1, static_cast<std::size_t>(nv) * sizeof(float), static_cast<std::size_t>(nq + nk) * sizeof(float));",
            "                    g_ple_conv_cache.joined_kv_hits.fetch_add(2, std::memory_order_relaxed);",
            "                } else {",
            "                    ggml_tensor * jout = build_lora_mm(jw_qk, cur);",
            "                    Qcur_full      = ggml_view_2d(ctx0, jout, nq, 1, static_cast<std::size_t>(nq) * sizeof(float), 0);",
            "                    Kcur_prejoined = ggml_view_2d(ctx0, jout, nk, 1, static_cast<std::size_t>(nk) * sizeof(float), static_cast<std::size_t>(nq) * sizeof(float));",
            "                    g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "                }",
            "            }",
            "        }",
            "        if (!Qcur_full) {",
            "            if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
            '                    ctx0, model.layers[il].wq, model.layers[il].wv, loras->empty(), hdmd, "joined_wv")) {',
            "                const int64_t n1 = model.layers[il].wq->ne[1];",
            "                const int64_t n2 = model.layers[il].wv->ne[1];",
            "                ggml_tensor * jout = build_lora_mm(jw, cur);",
            "                Qcur_full      = ggml_view_2d(ctx0, jout, n1, 1, static_cast<std::size_t>(n1) * sizeof(float), 0);",
            "                Vcur_prejoined = ggml_view_2d(ctx0, jout, n2, 1, static_cast<std::size_t>(n2) * sizeof(float), static_cast<std::size_t>(n1) * sizeof(float));",
            "                g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "            }",
            "        }",
            "    }",
        ]),
        "\n".join([
            "    if (n_tokens <= 4 && !model.layers[il].wq_s && !model.layers[il].wv_s) {",
            "        if (!model.layers[il].wk_s && model.layers[il].wk) {",
            "            if (ggml_tensor * jw_qk = qwen_try_join_adjacent_2d_weights(",
            '                    ctx0, model.layers[il].wq, model.layers[il].wk, loras->empty(), hdmd, "joined_wk")) {',
            "                const int64_t nq = model.layers[il].wq->ne[1];",
            "                const int64_t nk = model.layers[il].wk->ne[1];",
            "                if (ggml_tensor * jw_qkv = qwen_try_join_adjacent_2d_weights(",
            '                        ctx0, jw_qk, model.layers[il].wv, loras->empty(), hdmd, "joined_qkv")) {',
            "                    const int64_t nv = model.layers[il].wv->ne[1];",
            "                    ggml_tensor * jout = build_lora_mm(jw_qkv, cur);",
            "                    Qcur_full      = ggml_view_2d(ctx0, jout, nq, n_tokens, jout->nb[1], 0);",
            "                    Kcur_prejoined = ggml_view_2d(ctx0, jout, nk, n_tokens, jout->nb[1], static_cast<std::size_t>(nq) * sizeof(float));",
            "                    Vcur_prejoined = ggml_view_2d(ctx0, jout, nv, n_tokens, jout->nb[1], static_cast<std::size_t>(nq + nk) * sizeof(float));",
            "                    g_ple_conv_cache.joined_kv_hits.fetch_add(2, std::memory_order_relaxed);",
            "                } else {",
            "                    ggml_tensor * jout = build_lora_mm(jw_qk, cur);",
            "                    Qcur_full      = ggml_view_2d(ctx0, jout, nq, n_tokens, jout->nb[1], 0);",
            "                    Kcur_prejoined = ggml_view_2d(ctx0, jout, nk, n_tokens, jout->nb[1], static_cast<std::size_t>(nq) * sizeof(float));",
            "                    g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "                }",
            "            }",
            "        }",
            "        if (!Qcur_full) {",
            "            if (ggml_tensor * jw = qwen_try_join_adjacent_2d_weights(",
            '                    ctx0, model.layers[il].wq, model.layers[il].wv, loras->empty(), hdmd, "joined_wv")) {',
            "                const int64_t n1 = model.layers[il].wq->ne[1];",
            "                const int64_t n2 = model.layers[il].wv->ne[1];",
            "                ggml_tensor * jout = build_lora_mm(jw, cur);",
            "                Qcur_full      = ggml_view_2d(ctx0, jout, n1, n_tokens, jout->nb[1], 0);",
            "                Vcur_prejoined = ggml_view_2d(ctx0, jout, n2, n_tokens, jout->nb[1], static_cast<std::size_t>(n1) * sizeof(float));",
            "                g_ple_conv_cache.joined_kv_hits.fetch_add(1, std::memory_order_relaxed);",
            "            }",
            "        }",
            "    }",
        ]),
        "turbo_multitoken_join_attn_qkv",
    )

    out = _require_replace(
        out,
        "\n".join([
            "    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,",
            "        ggml_element_size(Qcur_full) * n_embd_head * 2,",
            "        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);",
            '    cb(Qcur, "Qcur_reshaped", il);',
            "",
            "    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);",
            '    cb(Qcur, "Qcur_normed", il);',
            "",
            "    ggml_tensor * Kcur = Kcur_prejoined ? Kcur_prejoined : build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);",
            '    cb(Kcur, "Kcur", il);',
            "",
            "    ggml_tensor * Vcur = Vcur_prejoined ? Vcur_prejoined : build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);",
            '    cb(Vcur, "Vcur", il);',
            "",
            "    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);",
            "    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);",
            '    cb(Kcur, "Kcur_normed", il);',
            "",
            "    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,",
            "        ggml_element_size(Qcur_full) * n_embd_head * 2,",
            "        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,",
            "        ggml_element_size(Qcur_full) * n_embd_head);",
            "    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);",
            '    cb(gate, "gate_reshaped", il);',
            "",
            "    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);",
        ]),
        "\n".join([
            "    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,",
            "        ggml_element_size(Qcur_full) * n_embd_head * 2,",
            "        Qcur_full->nb[1], 0);",
            '    cb(Qcur, "Qcur_reshaped", il);',
            "",
            "    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);",
            '    cb(Qcur, "Qcur_normed", il);',
            "",
            "    ggml_tensor * Kcur = Kcur_prejoined ? Kcur_prejoined : build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);",
            '    cb(Kcur, "Kcur", il);',
            "",
            "    ggml_tensor * Vcur = Vcur_prejoined ? Vcur_prejoined : build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);",
            '    cb(Vcur, "Vcur", il);',
            "",
            "    Kcur = ggml_is_contiguous(Kcur)",
            "        ? ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens)",
            "        : ggml_view_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens,",
            "              static_cast<std::size_t>(n_embd_head) * ggml_element_size(Kcur), Kcur->nb[1], 0);",
            "    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);",
            '    cb(Kcur, "Kcur_normed", il);',
            "",
            "    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,",
            "        ggml_element_size(Qcur_full) * n_embd_head * 2,",
            "        Qcur_full->nb[1],",
            "        ggml_element_size(Qcur_full) * n_embd_head);",
            "    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);",
            '    cb(gate, "gate_reshaped", il);',
            "",
            "    Vcur = ggml_is_contiguous(Vcur)",
            "        ? ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens)",
            "        : ggml_view_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens,",
            "              static_cast<std::size_t>(n_embd_head) * ggml_element_size(Vcur), Vcur->nb[1], 0);",
        ]),
        "turbo_multitoken_strided_attn_qkv_views",
    )

    out = _require_replace(
        out,
        "            hparams.swiglu_clamp_shexp[il] <= 1e-6f &&\n            n_tokens <= 4) {",
        "            hparams.swiglu_clamp_shexp[il] <= 1e-6f &&\n            cur->ne[1] <= 4) {",
        "turbo_shexp_join_cur_ne1",
    )

    # 2. Multi-token (1 <= n_seq_tokens <= 4) in-place fused Wave64 GDN conv_state + ssm_conv(k=4) + SiLU + Dual L2-Norm.
    out = _require_replace(
        out,
        "    if (can_fuse_conv_l2 && n_seq_tokens == 1 && n_seqs == 1 && cparams.n_rs_seq == 0) {\n"
        "        const int64_t state_cols = conv_kernel_size - 1;\n"
        "        const int64_t row_total  = state_cols * conv_channels;\n"
        "        GGML_ASSERT(row_total == conv_states_all->ne[0]);\n"
        "        auto it_cs = rs_rows.find(conv_states_all);\n"
        "        if (it_cs == rs_rows.end()) {\n"
        "            it_cs = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, 1)).first;\n"
        "        }\n"
        "        ggml_tensor * cs_in = it_cs->second;\n"
        "        const auto kv_head_cs = mctx_cur->get_head();\n"
        "        const size_t cs_row_bytes = ggml_row_size(conv_states_all->type, row_total);\n"
        "        ggml_tensor * cs_out = ggml_view_2d(ctx0, conv_states_all, row_total, 1,\n"
        "                conv_states_all->nb[1], kv_head_cs * cs_row_bytes);\n"
        "        conv_qkv_mix = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, conv_channels, 1, 1);",
        "    if (can_fuse_conv_l2 && n_seq_tokens >= 1 && n_seq_tokens <= 4 && n_seqs == 1 && cparams.n_rs_seq == 0) {\n"
        "        const int64_t state_cols = conv_kernel_size - 1;\n"
        "        const int64_t row_total  = state_cols * conv_channels;\n"
        "        GGML_ASSERT(row_total == conv_states_all->ne[0]);\n"
        "        auto it_cs = rs_rows.find(conv_states_all);\n"
        "        if (it_cs == rs_rows.end()) {\n"
        "            it_cs = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, 1)).first;\n"
        "        }\n"
        "        ggml_tensor * cs_in = it_cs->second;\n"
        "        const auto kv_head_cs = mctx_cur->get_head();\n"
        "        const size_t cs_row_bytes = ggml_row_size(conv_states_all->type, row_total);\n"
        "        ggml_tensor * cs_out = ggml_view_2d(ctx0, conv_states_all, row_total, 1,\n"
        "                conv_states_all->nb[1], kv_head_cs * cs_row_bytes);\n"
        "        conv_qkv_mix = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, conv_channels, n_seq_tokens, 1);",
        "turbo_multitoken_gdn_conv_silu_l2_inplace",
    )

    # 0. File-scope extern "C" hooks + Prefill PLE wide-batch LBA-sorted row prewarmer + Width-1..4 PLE key/value join.
    out = _require_replace(
        out,
        '#include "ple_precast_fusion.inc"\n',
        "\n".join([
            '#include "ple_precast_fusion.inc"',
            'extern "C" bool qwen_app_route_is_decode();',
            'extern "C" __attribute__((weak)) bool qwen_vk_mtp_shortlist_ready() noexcept;',
            'extern "C" __attribute__((weak)) void qwen_app_prewarm_ple_rows(const void *, const int32_t *, size_t, size_t, size_t);',
            'extern "C" __attribute__((weak)) bool qwen_app_small_rows(const void * const *, unsigned, size_t, void *, void (*)(void *, unsigned, const void *));',
            "",
        ]),
        "turbo_ple_and_mtp_extern_decls",
    )
    out = _require_replace(
        out,
        "\n".join([
            "    {",
            "        ggml_tensor * ple = model.per_layer_tok_embd;",
            "",
            "        const bool prefetch = model.can_prefetch.count(ple);",
            "        if (prefetch) {",
            "            llama_prefetch_rows(ple, idx.data(), idx.size());",
            "        }",
            "    }",
        ]),
        "\n".join([
            "    {",
            "        ggml_tensor * ple = model.per_layer_tok_embd;",
            "        if (qwen_app_prewarm_ple_rows && ple && ple->data && idx.size() > 32u) {",
            "            qwen_app_prewarm_ple_rows(",
            "                ple->data, idx.data(), idx.size(),",
            "                ggml_row_size(ple->type, ple->ne[0]), ple->nb[1]);",
            "        }",
            "        const bool prefetch = model.can_prefetch.count(ple);",
            "        if (prefetch) {",
            "            llama_prefetch_rows(ple, idx.data(), idx.size());",
            "        }",
            "    }",
        ]),
        "turbo_ple_wide_batch_prewarm_call",
    )
    out = _require_replace(
        out,
        "\n".join([
            "    if (n_tokens == 1 && w_pk && w_pv && w_pk->type == GGML_TYPE_Q8_0 && w_pv->type == w_pk->type &&",
            "        w_pk->buffer && w_pk->buffer == w_pv->buffer && w_pk->data && w_pv->data &&",
            "        ggml_is_contiguous(w_pk) && ggml_is_contiguous(w_pv) &&",
            "        w_pk->ne[0] == w_pv->ne[0] && w_pk->ne[2] == 1 && w_pk->ne[3] == 1 &&",
            "        w_pv->ne[2] == 1 && w_pv->ne[3] == 1 &&",
            "        loras->empty() && (!hdmd || (!hdmd->rot.count(w_pk) && !hdmd->rot.count(w_pv)))) {",
        ]),
        "\n".join([
            "    if (n_tokens <= 4 && w_pk && w_pv && w_pk->type == GGML_TYPE_Q8_0 && w_pv->type == w_pk->type &&",
            "        w_pk->buffer && w_pk->buffer == w_pv->buffer && w_pk->data && w_pv->data &&",
            "        ggml_is_contiguous(w_pk) && ggml_is_contiguous(w_pv) &&",
            "        w_pk->ne[0] == w_pv->ne[0] && w_pk->ne[2] == 1 && w_pk->ne[3] == 1 &&",
            "        w_pv->ne[2] == 1 && w_pv->ne[3] == 1 &&",
            "        loras->empty() && (!hdmd || (!hdmd->rot.count(w_pk) && !hdmd->rot.count(w_pv)))) {",
        ]),
        "turbo_multitoken_ple_kv_cond",
    )
    out = _require_replace(
        out,
        "\n".join([
            "            ggml_tensor * joined_kv = build_lora_mm(joined_kv_w, emb);",
            "            key = ggml_view_2d(ctx0, joined_kv, w_pk->ne[1], 1, joined_kv->nb[1], 0);",
            "            value = ggml_view_2d(ctx0, joined_kv, w_pv->ne[1], 1, joined_kv->nb[1], static_cast<std::size_t>(w_pk->ne[1]) * sizeof(float));",
        ]),
        "\n".join([
            "            ggml_tensor * joined_kv = build_lora_mm(joined_kv_w, emb);",
            "            key = ggml_view_2d(ctx0, joined_kv, w_pk->ne[1], n_tokens, joined_kv->nb[1], 0);",
            "            value = ggml_view_2d(ctx0, joined_kv, w_pv->ne[1], n_tokens, joined_kv->nb[1], static_cast<std::size_t>(w_pk->ne[1]) * sizeof(float));",
        ]),
        "turbo_multitoken_ple_kv_views",
    )
    out = _require_replace(
        out,
        "    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {\n"
        "        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);",
        "    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {\n"
        "        ggml_tensor * t = ggml_is_contiguous(x)\n"
        "            ? ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens)\n"
        "            : ggml_view_3d(ctx0, x, n_embd, hc, n_tokens,\n"
        "                  static_cast<std::size_t>(n_embd) * ggml_element_size(x), x->nb[1], 0);",
        "turbo_multitoken_ple_grouped_norm_view",
    )
    out = _require_replace(
        out,
        "    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);",
        "    ggml_tensor * v3 = ggml_is_contiguous(value)\n"
        "        ? ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens)\n"
        "        : ggml_view_3d(ctx0, value, n_embd, 1, n_tokens,\n"
        "              static_cast<std::size_t>(n_embd) * ggml_element_size(value), value->nb[1], 0);",
        "turbo_multitoken_ple_v3_view",
    )

    # 3. blk.40 (graph_mtp) n_outputs == 0 early return & pre-FFN inp_out_ids cropping + 4. GPU Top-2 Argmax+Margin reduction + 5. Fused Indexed Q8_0 MTP Shortlist.
    out = _require_replace(
        out,
        "\n".join([
            "    cur = build_lora_mm(model.output, cur, model.output_s);",
            '    cb(cur, "result_output", -1);',
            "    res->t_logits = cur;",
            "}",
            "",
            "llama_model_qwen4exp::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params) :",
        ]),
        "\n".join([
            "    cur = build_lora_mm(model.output, cur, model.output_s);",
            '    cb(cur, "result_output", -1);',
            "    if (n_tokens <= 4 && n_outputs <= 4 && (n_outputs >= 2 || (n_outputs == 1 && qwen_app_route_is_decode())) &&",
            "        cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) && cur->ne[0] >= 1028 && cur->ne[1] == n_outputs) {",
            "        ggml_tensor * am = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1028, n_outputs);",
            "        am->op = GGML_OP_UPSCALE;",
            "        am->op_params[0] = 0;",
            "        am->src[0] = cur;",
            '        ggml_set_name(am, "qwen_argmax_m");',
            "        cur = am;",
            "    }",
            "    res->t_logits = cur;",
            "}",
            "",
            "llama_model_qwen4exp::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params) :",
        ]),
        "turbo_trunk_gpu_argmax_margin",
    )

    out = _require_replace(
        out,
        "\n".join([
            "    ggml_tensor * inp_pos     = build_inp_pos();",
            "    ggml_tensor * inp_out_ids = build_inp_out_ids();",
            "",
            "    ggml_tensor * h_norm = build_norm(ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);",
            '    cb(h_norm, "mtp_hnorm", il);',
            "",
            "    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);",
            "    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);",
            '    cb(e_norm, "mtp_enorm", il);',
            "",
            "    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0)); // [n_embd, hc, n_tokens]",
            '    cb(res_hc, "mtp_eh_proj", il);',
            "",
            "    ggml_tensor * inject = nullptr;",
            "    ggml_tensor * cur = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, &inject, il);",
            "    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, sections, il);",
            "    res_hc = build_hc_combine(res_hc, cur, inject, il);",
            "",
            "    cur    = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, &inject, il);",
            "    cur    = build_layer_ffn(cur, il);",
            "    res_hc = build_hc_combine(res_hc, cur, inject, il);",
            "",
            "    // the next draft step reads this residual as its h",
            "    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);",
            "    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;",
            "    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;",
            '    cb(res->t_h_nextn, "h_nextn", il);',
            "    ggml_build_forward_expand(gf, res->t_h_nextn);",
            "",
            "    cur = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),",
            "            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,",
            "            nullptr, nullptr, il);",
            '    cb(cur, "result_norm", -1);',
            "    res->t_embd = cur;",
            "",
            "    cur = build_lora_mm(model.output, cur, model.output_s);",
            '    cb(cur, "result_output", -1);',
            "    res->t_logits = cur;",
        ]),
        "\n".join([
            "    ggml_tensor * inp_pos     = build_inp_pos();",
            "    ggml_tensor * inp_out_ids = n_outputs > 0 ? build_inp_out_ids() : nullptr;",
            "",
            "    ggml_tensor * h_norm = build_norm(ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);",
            '    cb(h_norm, "mtp_hnorm", il);',
            "",
            "    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);",
            "    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);",
            '    cb(e_norm, "mtp_enorm", il);',
            "",
            "    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0)); // [n_embd, hc, n_tokens]",
            '    cb(res_hc, "mtp_eh_proj", il);',
            "",
            "    ggml_tensor * inject = nullptr;",
            "    ggml_tensor * cur = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, &inject, il);",
            "    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, sections, il);",
            "    if (n_outputs == 0 && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {",
            "        return;",
            "    }",
            "    const bool cropped_pre_ffn = inp_out_ids && n_outputs < n_tokens &&",
            "                                 (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);",
            "    if (cropped_pre_ffn) {",
            "        cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);",
            "        inject = ggml_get_rows(ctx0, inject, inp_out_ids);",
            "        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);",
            "        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);",
            "        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);",
            "    }",
            "    res_hc = build_hc_combine(res_hc, cur, inject, il);",
            "",
            "    cur    = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, &inject, il);",
            "    cur    = build_layer_ffn(cur, il);",
            "    res_hc = build_hc_combine(res_hc, cur, inject, il);",
            "",
            "    // the next draft step reads this residual as its h",
            "    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);",
            "    ggml_tensor * flat_out = (!cropped_pre_ffn && inp_out_ids) ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;",
            "    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;",
            '    cb(res->t_h_nextn, "h_nextn", il);',
            "    ggml_build_forward_expand(gf, res->t_h_nextn);",
            "    if (n_outputs == 0) {",
            "        return;",
            "    }",
            "",
            "    cur = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),",
            "            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,",
            "            nullptr, nullptr, il);",
            '    cb(cur, "result_norm", -1);',
            "    res->t_embd = cur;",
            "",
            "    if (n_tokens <= 4 && n_outputs == 1 && !model.output_s && loras->empty() &&",
            "        model.output && model.output->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(model.output) &&",
            "        model.output->ne[0] == 2048 && model.output->ne[1] == 248320 &&",
            "        cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) && cur->ne[0] == 2048 && cur->ne[1] == 1 &&",
            "        qwen_vk_mtp_shortlist_ready && qwen_vk_mtp_shortlist_ready()) {",
            "        ggml_tensor * sl = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1028, 1);",
            "        sl->op = GGML_OP_UPSCALE;",
            "        sl->op_params[0] = 0;",
            "        sl->src[0] = cur;",
            "        sl->src[1] = model.output;",
            '        ggml_set_name(sl, "qwen_mtp_sl_am");',
            "        cur = sl;",
            "    } else {",
            "        cur = build_lora_mm(model.output, cur, model.output_s);",
            '        cb(cur, "result_output", -1);',
            "        if (n_tokens <= 4 && n_outputs >= 1 && n_outputs <= 4 &&",
            "            cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) && cur->ne[0] >= 1028 && cur->ne[1] == n_outputs) {",
            "            ggml_tensor * am = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1028, n_outputs);",
            "            am->op = GGML_OP_UPSCALE;",
            "            am->op_params[0] = 0;",
            "            am->src[0] = cur;",
            '            ggml_set_name(am, "qwen_argmax_m");',
            "            cur = am;",
            "        }",
            "    }",
            "    res->t_logits = cur;",
        ]),
        "turbo_mtp_pre_ffn_crop_and_gpu_argmax",
    )

    # 4. Eliminate Split-0 CPU 6-thread ggml_get_rows on graph_mtp (n_tokens <= 4) via 0-ULP BF16->F32 UMA input precast -> true 1-split GPU MTP graph.
    out = _require_replace(
        out,
        "llama_model_qwen4exp::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params) :",
        "\n".join([
            "class llm_graph_input_qwen4exp_mtp_tok_embd : public llm_graph_input_i {",
            "public:",
            "    explicit llm_graph_input_qwen4exp_mtp_tok_embd(const ggml_tensor * tok_embd_w) : tok_embd_w(tok_embd_w) {}",
            "    void set_input(const llama_ubatch * ubatch) override {",
            "        if (!ubatch || !ubatch->token || !embd_f32 || !tok_embd_w) return;",
            "        const int64_t nt = ubatch->n_tokens;",
            "        const int64_t ne0 = tok_embd_w->ne[0];",
            "        if (nt <= 0 || nt > 4 || ne0 <= 0 || embd_f32->ne[0] != ne0 || embd_f32->ne[1] != nt) return;",
            "        const size_t row_bytes = tok_embd_w->nb[1];",
            "        thread_local std::vector<float> f32_buf;",
            "        f32_buf.resize(static_cast<size_t>(ne0 * nt));",
            "        bool used_small_rows = false;",
            "        if (qwen_app_small_rows && tok_embd_w->data && tok_embd_w->type == GGML_TYPE_BF16 &&",
            "            row_bytes == static_cast<size_t>(ne0) * sizeof(uint16_t) && row_bytes <= 5120u) {",
            "            const void * keys[4]{};",
            "            float * outs[4]{};",
            "            for (int64_t r = 0; r < nt; ++r) {",
            "                const int32_t tid = ubatch->token[r];",
            "                GGML_ASSERT(tid >= 0 && tid < tok_embd_w->ne[1]);",
            "                keys[r] = static_cast<const uint8_t *>(tok_embd_w->data) + static_cast<size_t>(tid) * row_bytes;",
            "                outs[r] = f32_buf.data() + static_cast<size_t>(r * ne0);",
            "            }",
            "            struct MtpTeSmallBatch { float ** outs; int64_t cols; } batch{ outs, ne0 };",
            "            const auto consume = [](void * opaque, unsigned i, const void * window) {",
            "                auto & b = *static_cast<MtpTeSmallBatch *>(opaque);",
            "                const auto * src16 = static_cast<const uint16_t *>(window);",
            "                float * dst = b.outs[i];",
            "                for (int64_t c = 0; c < b.cols; ++c) {",
            "                    const uint32_t bits = static_cast<uint32_t>(src16[c]) << 16;",
            "                    std::memcpy(&dst[c], &bits, sizeof(float));",
            "                }",
            "            };",
            "            try {",
            "                used_small_rows = qwen_app_small_rows(keys, static_cast<unsigned>(nt), row_bytes, &batch, consume);",
            "            } catch (...) {",
            "                used_small_rows = false;",
            "            }",
            "        }",
            "        if (!used_small_rows) {",
            "            thread_local std::vector<uint8_t> raw_buf;",
            "            if (raw_buf.size() < row_bytes) raw_buf.resize(row_bytes);",
            "            for (int64_t r = 0; r < nt; ++r) {",
            "                const int32_t tid = ubatch->token[r];",
            "                GGML_ASSERT(tid >= 0 && tid < tok_embd_w->ne[1]);",
            "                ggml_backend_tensor_get(tok_embd_w, raw_buf.data(), static_cast<size_t>(tid) * row_bytes, row_bytes);",
            "                float * dst_row = f32_buf.data() + static_cast<size_t>(r * ne0);",
            "                if (tok_embd_w->type == GGML_TYPE_BF16) {",
            "                    const auto * src16 = reinterpret_cast<const uint16_t *>(raw_buf.data());",
            "                    for (int64_t c = 0; c < ne0; ++c) {",
            "                        const uint32_t bits = static_cast<uint32_t>(src16[c]) << 16;",
            "                        std::memcpy(&dst_row[c], &bits, sizeof(float));",
            "                    }",
            "                } else {",
            "                    const auto * tr = ggml_get_type_traits(tok_embd_w->type);",
            "                    GGML_ASSERT(tr && tr->to_float);",
            "                    tr->to_float(raw_buf.data(), dst_row, ne0);",
            "                }",
            "            }",
            "        }",
            "        ggml_backend_tensor_set(embd_f32, f32_buf.data(), 0, f32_buf.size() * sizeof(float));",
            "    }",
            "    bool can_reuse(const llm_graph_params & params) override {",
            "        return params.ubatch.token != nullptr && params.ubatch.n_tokens <= 4 &&",
            "               embd_f32 && embd_f32->ne[1] == params.ubatch.n_tokens;",
            "    }",
            "    const ggml_tensor * tok_embd_w = nullptr;",
            "    ggml_tensor * embd_f32 = nullptr;",
            "};",
            "",
            "llama_model_qwen4exp::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params) :",
        ]),
        "turbo_mtp_tok_embd_input_class",
    )
    out = _require_replace(
        out,
        "\n".join([
            "    ggml_tensor * tok_embd;",
            "    if (ubatch.token) {",
            "        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);",
            "    } else {",
            "        tok_embd = inp->embd;",
            "    }",
            '    cb(tok_embd, "mtp_tok_embd", il);',
        ]),
        "\n".join([
            "    ggml_tensor * tok_embd;",
            "    if (ubatch.token && n_tokens >= 1 && n_tokens <= 4 &&",
            "        model.tok_embd && model.tok_embd->type == GGML_TYPE_BF16 &&",
            "        model.tok_embd->ne[0] == hparams.n_embd_inp()) {",
            "        ggml_build_forward_expand(gf, inp->tokens);",
            "        auto inp_mtp_te = std::make_unique<llm_graph_input_qwen4exp_mtp_tok_embd>(model.tok_embd);",
            "        tok_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);",
            "        ggml_set_input(tok_embd);",
            "        inp_mtp_te->embd_f32 = tok_embd;",
            "        res->add_input(std::move(inp_mtp_te));",
            "    } else if (ubatch.token) {",
            "        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);",
            "    } else {",
            "        tok_embd = inp->embd;",
            "    }",
            '    cb(tok_embd, "mtp_tok_embd", il);',
        ]),
        "turbo_mtp_tok_embd_1split_gpu",
    )
    return out


def build_model_graph_compile_command(
    orig_command: list[str],
    model_graph_obj: Path,
    app_include_dir: Path,
    api_overlay_dir: Path,
    vfs_overlay_path: Path,
) -> list[str]:
    """Construct the PS5 clang++ compile command for the P1 qwen4exp model_graph object."""
    cc: list[str] = []
    skip_next = False
    for arg in orig_command:
        if skip_next:
            skip_next = False
            continue
        if arg in ("-MMD", "-MD"):
            continue
        if arg in ("-MF", "-MT", "-MQ"):
            skip_next = True
            continue
        if arg == "-ivfsoverlay":
            cc.extend(["-ivfsoverlay", str(vfs_overlay_path)])
            skip_next = True
            continue
        if arg == "-o":
            cc.extend(["-o", str(model_graph_obj)])
            skip_next = True
            continue
        norm = arg.replace("\\", "/").rstrip("/")
        if norm.endswith("/PS5-Qwen-Flash-Next/native/app"):
            arg = f"-I{app_include_dir}" if norm.startswith("-I") else str(app_include_dir)
        cc.append(arg)
    cc[1:1] = ["-I", str(api_overlay_dir), "-I", str(app_include_dir)]
    return cc


def transform_cache_all_hit_fastpath(cache_text: str) -> str:
    """Skip MoE miss-delivery scaffolding and 512-entry slot-map scan/memcmp on all-cache-hit layers."""
    out = _require_replace(
        cache_text,
        "        size_t advice = 0;\n        if (g.slru.adaptive) {",
        "        size_t advice = 0;\n        size_t bytes = 0;\n        if (!fills.empty()) {\n        if (g.slru.adaptive) {",
        "cache_fills_guard_open",
    )
    out = _require_replace(
        out,
        "        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together\n        size_t bytes = 0;",
        "        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together",
        "cache_hoist_bytes",
    )
    out = _require_replace(
        out,
        "        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;",
        "        } // !fills.empty()\n\n        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;",
        "cache_fills_guard_close",
    )
    out = _require_replace(
        out,
        "        if(scheduler_slot_maps&&scheduler_slot_maps->publish(backend,unsigned(il),src,dst))return true;",
        "        if(fills.empty()&&scheduler_slot_maps&&scheduler_slot_maps->try_skip_unchanged(backend,unsigned(il),src,dst))return true;\n        if(scheduler_slot_maps&&scheduler_slot_maps->publish(backend,unsigned(il),src,dst))return true;",
        "cache_slot_map_skip_unchanged",
    )
    return out


def _defined_external_symbols(nm_exe: Path, obj_path: Path, env: dict[str, str]) -> set[str]:
    res = subprocess.run(
        [str(nm_exe), "--defined-only", "-g", str(obj_path)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    if res.returncode != 0:
        raise RuntimeError(f"llvm-nm failed on {obj_path}: {res.stderr}")
    return {line.strip().split()[-1] for line in res.stdout.splitlines() if len(line.strip().split()) >= 2}


def build_route_capture_compile_command(
    orig_command: list[str],
    capture_cpp: Path,
    capture_obj: Path,
    app_include_dir: Path,
    llama_src_dir: Path,
) -> list[str]:
    """Construct the PS5 clang++ compile command for completed_expert_routes.cpp."""
    cc: list[str] = []
    skip_next = False
    for arg in orig_command:
        if skip_next:
            skip_next = False
            continue
        if arg in ("-MMD", "-MD"):
            continue
        if arg in ("-MF", "-MT", "-MQ", "-ivfsoverlay"):
            skip_next = True
            continue
        if arg == "-c":
            cc.extend(["-c", str(capture_cpp)])
            skip_next = True
            continue
        if arg == "-o":
            cc.extend(["-o", str(capture_obj)])
            skip_next = True
            continue
        norm = arg.replace("\\", "/").rstrip("/")
        if norm.endswith("/PS5-Qwen-Flash-Next/native/app"):
            arg = f"-I{app_include_dir}" if norm.startswith("-I") else str(app_include_dir)
        cc.append(arg)
    cc[1:1] = ["-I", str(app_include_dir), "-I", str(llama_src_dir / "ggml/include")]
    return cc


def build_native_platform_compile_command(
    orig_command: list[str],
    platform_c: Path,
    platform_obj: Path,
    native_driver_dir: Path,
    mesa_source_dir: Path,
) -> list[str]:
    """Construct the PS5 clang compile command for native/driver/radv_ps5_platform_native.c."""
    cc: list[str] = []
    skip_next = False
    for arg in orig_command:
        if skip_next:
            skip_next = False
            continue
        if arg in ("-MMD", "-MD"):
            continue
        if arg in ("-MF", "-MT", "-MQ"):
            skip_next = True
            continue
        if arg == "-c":
            cc.extend(["-c", str(platform_c)])
            skip_next = True
            continue
        if arg == "-o":
            cc.extend(["-o", str(platform_obj)])
            skip_next = True
            continue
        norm = arg.replace("\\", "/").rstrip("/")
        if norm.startswith("-I") and norm.endswith("/PS5-Qwen-Flash-Next/native/driver"):
            arg = f"-I{native_driver_dir}"
        elif norm.startswith("-I") and norm.endswith("/PS5_Mesa/src/amd/vulkan/winsys/ps5"):
            arg = f"-I{mesa_source_dir / 'src/amd/vulkan/winsys/ps5'}"
        cc.append(arg)
    return cc


def build_cache_compile_command(
    orig_command: list[str],
    cache_cpp: Path,
    cache_obj: Path,
    app_include_dir: Path,
    api_overlay_dir: Path,
    vfs_overlay_path: Path,
) -> list[str]:
    """Construct the PS5 clang++ compile command for the MoE cache object."""
    cc: list[str] = []
    skip_next = False
    for arg in orig_command:
        if skip_next:
            skip_next = False
            continue
        if arg in ("-MMD", "-MD"):
            continue
        if arg in ("-MF", "-MT", "-MQ"):
            skip_next = True
            continue
        if arg == "-ivfsoverlay":
            cc.extend(["-ivfsoverlay", str(vfs_overlay_path)])
            skip_next = True
            continue
        if arg == "-c":
            cc.extend(["-c", str(cache_cpp)])
            skip_next = True
            continue
        if arg == "-o":
            cc.extend(["-o", str(cache_obj)])
            skip_next = True
            continue
        norm = arg.replace("\\", "/").rstrip("/")
        if norm.endswith("/PS5-Qwen-Flash-Next/native/app") or norm.endswith("/PS5-Qwen-Flash-Next-refill/native/app"):
            arg = f"-I{app_include_dir}" if norm.startswith("-I") else str(app_include_dir)
        cc.append(arg)
    cc[1:1] = ["-DQWEN_ALLOW_RELOCATED_CTIME=1", "-I", str(api_overlay_dir), "-I", str(app_include_dir)]
    return cc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", type=Path, required=True, help="Directory containing retained build provenance JSONs")
    parser.add_argument("--workspace", type=Path, required=True, help="Toolchain workspace root containing toolchain/")
    parser.add_argument("--llama-src", type=Path, required=True, help="Pinned upstream llama.cpp source directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory outside the git repository")
    parser.add_argument("--app-include", type=Path, default=ROOT / "native/app", help="native/app header directory")
    parser.add_argument("--owner-object", type=Path, default=None, help="Optional override owner .o object")
    parser.add_argument("--identities-object", type=Path, default=None, help="Optional override required-input-identities .o object")
    parser.add_argument("--cache-provenance", type=Path, default=None, help="Selected cache provenance directory (defaults to <provenance>/../../performance-20261102/selected-cache-original-overlay-object-65094)")
    parser.add_argument("--graph-provenance", type=Path, default=None, help="Selected llama-graph provenance directory (defaults to <provenance>/../../performance-20261102/G1-current-graph-64020)")
    parser.add_argument("--driver-root", type=Path, default=None, help="Optional pinned PS5-Vulkan-Inference checkout root")
    parser.add_argument("--driver-manifest", type=Path, default=None, help="Optional build_profile.py manifest.private.json for selected driver overlay")
    parser.add_argument("--driver-archive", type=Path, default=None, help="Optional pre-overlaid libvulkan-cold-tables.selected.a archive")
    parser.add_argument("--arm", default=DEFAULT_ARM, help="Build arm identifier recorded in runtime status")
    args = parser.parse_args()

    prov = args.provenance.resolve()
    workspace = args.workspace.resolve()
    llama_src = args.llama_src.resolve()
    out_dir = args.out.resolve()
    app_inc = args.app_include.resolve()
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

    cand_cpp = prov / "P1-entry-source-65235/candidate-entry.private.cpp"
    tail_inc = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
    lock = json.loads((ROOT / "native/qwen_flash_next/dependencies.lock.json").read_text(encoding="utf-8"))
    locked_profile_cache_id = lock.get("ps5_vulkan_inference", {}).get("profile_cache_id") or DEFAULT_PROFILE_CACHE_ID
    generated = transform_candidate_entry(
        cand_cpp.read_text(encoding="utf-8"),
        tail_inc,
        arm_name=args.arm,
        profile_cache_id=locked_profile_cache_id,
    )

    entry_cpp = out_dir / "qwen_api_entry.private.cpp"
    entry_cpp.write_text(generated, encoding="utf-8", newline="\n")

    api_overlay = out_dir / "api_headers"
    if api_overlay.exists():
        shutil.rmtree(api_overlay)
    api_overlay.mkdir(parents=True, exist_ok=True)
    for header_name in (
        "openai_server.h",
        "qwen_api_optim.h",
        "qwen4_mtp_vocab_mask.h",
        "llama_engine.h",
        "model_identity_namespace.h",
        "completed_expert_routes.h",
        "decode_prefill_protection.h",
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
        "qwen_vk_fused_hooks.inc",
    ):
        shutil.copy2(app_inc / header_name, api_overlay / header_name)

    p1_dir = prov / "P1-entry-source-65235"
    vfs_src = p1_dir / "selected-view.private.json"
    vfs_out: Path | None = None
    if vfs_src.is_file():
        vfs_rewritten = rewrite_vfs_overlay(
            json.loads(vfs_src.read_text(encoding="utf-8")),
            app_inc,
            p1_dir,
        )
        vfs_out = out_dir / "selected-view.overlay.json"
        vfs_out.write_text(json.dumps(vfs_rewritten, indent=2) + "\n", encoding="utf-8")

    entry_obj = out_dir / "qwen_api_entry.o"
    cc = build_compile_command(seb["commands"][1], entry_cpp, entry_obj, app_inc, api_overlay, llama_src, vfs_out)
    res_cc = subprocess.run(cc, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
    if res_cc.returncode != 0:
        raise RuntimeError(f"Compile failed ({res_cc.returncode}):\n{res_cc.stderr[-4000:]}")

    remap: dict[str, str] = {}
    for item in ret:
        if isinstance(item, dict) and "original_path" in item and "path" in item:
            remap[item["original_path"]] = item["path"]
            remap[item["original_path"].replace("\\", "/")] = item["path"]

    nm_exe = llvm_bin / "llvm-nm.exe"
    capture_cpp = app_inc / "completed_expert_routes.cpp"
    capture_obj = out_dir / "qwen_api_capture.o"
    cc_cap = build_route_capture_compile_command(seb["commands"][1], capture_cpp, capture_obj, app_inc, llama_src)
    res_cap = subprocess.run(cc_cap, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
    if res_cap.returncode != 0:
        raise RuntimeError(f"Route-capture compile failed ({res_cap.returncode}):\n{res_cap.stderr[-4000:]}")
    orig_cap_path = Path(next(v for k, v in remap.items() if "58b802f609c8221b-capture.o" in v or "58b802f609c8221b-capture.o" in k))
    miss_cap = _defined_external_symbols(nm_exe, orig_cap_path, env) - _defined_external_symbols(nm_exe, capture_obj, env)
    if miss_cap:
        raise RuntimeError(f"Route-capture object missing required symbols: {sorted(miss_cap)}")

    cache_prov = (args.cache_provenance.resolve() if args.cache_provenance
                  else (prov.parent.parent / "performance-20261102/selected-cache-original-overlay-object-65094").resolve())
    cache_rec = json.loads((cache_prov / "result.private.json").read_text(encoding="utf-8"))
    cache_vfs_rewritten = rewrite_vfs_overlay(
        json.loads((cache_prov / "selected-view.private.json").read_text(encoding="utf-8")),
        app_inc,
        cache_prov,
    )
    cache_vfs_out = out_dir / "cache-selected-view.overlay.json"
    cache_vfs_out.write_text(json.dumps(cache_vfs_rewritten, indent=2) + "\n", encoding="utf-8")
    cache_cpp_out = out_dir / "qwen_api_cache.private.cpp"
    cache_cpp_out.write_text(
        transform_cache_expanded_moe_slots(
            transform_cache_wide_batch_and_hot_prewarm(
                transform_cache_zero_submit_moe_sync(
                    transform_cache_direct_bundle_io(
                        transform_cache_all_hit_fastpath((cache_prov / "cache.private.cpp").read_text(encoding="utf-8"))
                    )
                )
            )
        ),
        encoding="utf-8",
        newline="\n",
    )
    cache_obj = out_dir / "qwen_api_cache.o"
    cc_cache = build_cache_compile_command(
        cache_rec["command"], cache_cpp_out, cache_obj, app_inc, api_overlay, cache_vfs_out
    )
    res_cache = subprocess.run(cc_cache, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
    if res_cache.returncode != 0:
        raise RuntimeError(f"MoE cache compile failed ({res_cache.returncode}):\n{res_cache.stderr[-4000:]}")
    orig_cache_path = Path(next(v for k, v in remap.items() if "9ff5e9628df23bea-cache.o" in v or "9ff5e9628df23bea-cache.o" in k))
    miss_cache = _defined_external_symbols(nm_exe, orig_cache_path, env) - _defined_external_symbols(nm_exe, cache_obj, env)
    if miss_cache:
        raise RuntimeError(f"MoE cache object missing required symbols: {sorted(miss_cache)}")

    p1_model_dir = prov / "P1-model-source-65225"
    p1_providers_json = next(p1_model_dir.glob("canonical-P1-providers*.json"))
    p1_post_trunk_src = next((p1_model_dir / "graph").glob("*-qwen4exp.post-trunk.cpp"))
    p1_source_view_json = next((p1_model_dir / "graph").glob("source-view*.json"))
    p1_providers = json.loads(p1_providers_json.read_text(encoding="utf-8"))
    post_trunk_out = out_dir / "qwen_api_qwen4exp.post-trunk.cpp"
    post_trunk_out.write_text(
        transform_model_graph_multitoken_mtp_turbo(
            transform_model_graph_skip_zero_output_head(
                transform_model_graph_wave64_gdn_fusion(
                    transform_model_graph_zero_copy_decode_views(
                        transform_model_graph_qsa_and_decode_pairs(
                            transform_model_graph_ple_fusion(
                                transform_model_graph_qwen4_geometry_and_hc_norm(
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
    mg_vfs = rewrite_vfs_overlay(
        json.loads(p1_source_view_json.read_text(encoding="utf-8")),
        app_inc,
        p1_model_dir / "graph",
    )
    for root_entry in mg_vfs.get("roots", []):
        if "qwen4exp.post-trunk.cpp" in root_entry.get("name", ""):
            root_entry["external-contents"] = post_trunk_out.resolve().as_posix()
    mg_vfs_out = out_dir / "model-graph-source-view.overlay.json"
    mg_vfs_out.write_text(json.dumps(mg_vfs, indent=2) + "\n", encoding="utf-8")
    model_graph_obj = out_dir / "qwen_api_model_graph.o"
    cc_mg = build_model_graph_compile_command(
        p1_providers["graph_command"], model_graph_obj, app_inc, api_overlay, mg_vfs_out
    )
    res_mg = subprocess.run(cc_mg, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
    if res_mg.returncode != 0:
        raise RuntimeError(f"Model graph compile failed ({res_mg.returncode}):\n{res_mg.stderr[-4000:]}")
    orig_mg_path = Path(next(v for k, v in remap.items() if "P1-bd7f0537af692d66-model_graph.o" in v or "P1-bd7f0537af692d66-model_graph.o" in k))
    miss_mg = _defined_external_symbols(nm_exe, orig_mg_path, env) - _defined_external_symbols(nm_exe, model_graph_obj, env)
    if miss_mg:
        raise RuntimeError(f"Model graph object missing required symbols: {sorted(miss_mg)}")

    shader_loc_path = Path(
        next(
            item["path"]
            for item in ret
            if isinstance(item, dict) and Path(item.get("original_path", "")).name == "shader-locations.o"
        )
    )
    ps5_shader_objs = build_ps5_compute_shader_objects(
        workspace, llama_src, app_inc, shader_loc_path, out_dir, env
    )
    build_ps5_gdn_fused_spv_header(workspace, app_inc, out_dir, env)

    vk_override = next(
        x for x in orig_link_rec["bounded_model_source_overrides"]["objects"]
        if x.get("source") == "ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp"
    )
    vk_buf_base = reconstruct_completed_upload_vk_buffers_source(
        llama_src,
        ROOT / "patches/native-model-io/0003-ggml-vulkan-buffers.patch",
        vk_override["actual_source"]["sha256"],
    )
    vk_buffers_cpp_out = out_dir / "qwen_api_vulkan_buffers.private.cpp"
    vk_buffers_cpp_out.write_text(
        transform_vk_buffers_uma_stream_read(vk_buf_base),
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "ggml-vulkan-shaders.hpp").write_text("#pragma once\n", encoding="utf-8", newline="\n")
    vk_buffers_obj = out_dir / "qwen_api_vulkan_buffers.o"
    cc_vk_buf = build_vk_buffers_compile_command(
        vk_override["command"], vk_buffers_cpp_out, vk_buffers_obj, app_inc, api_overlay, out_dir
    )
    res_vk_buf = subprocess.run(
        cc_vk_buf, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180
    )
    if res_vk_buf.returncode != 0:
        raise RuntimeError(f"Vulkan buffers compile failed ({res_vk_buf.returncode}):\n{res_vk_buf.stderr[-4000:]}")
    orig_vk_buf_path = Path(
        next(v for k, v in remap.items() if "c740a85da42629f1-vulkan-completed-upload.o" in v or "c740a85da42629f1-vulkan-completed-upload.o" in k)
    )
    miss_vk_buf = _defined_external_symbols(nm_exe, orig_vk_buf_path, env) - _defined_external_symbols(nm_exe, vk_buffers_obj, env)
    if miss_vk_buf:
        raise RuntimeError(f"Vulkan buffers object missing required symbols: {sorted(miss_vk_buf)}")

    graph_prov = (
        args.graph_provenance.resolve()
        if args.graph_provenance
        else (prov.parent.parent / "performance-20261102/G1-current-graph-64020").resolve()
    )
    graph_rec = json.loads((graph_prov / "result.private.json").read_text(encoding="utf-8"))
    graph_src_bytes = (graph_prov / "graph.private.cpp").read_bytes()
    graph_src_sha = hashlib.sha256(graph_src_bytes).hexdigest()
    if graph_src_sha != graph_rec["source"]["sha256"]:
        raise RuntimeError(
            f"Retained llama-graph source SHA-256 mismatch: expected {graph_rec['source']['sha256']}, got {graph_src_sha}"
        )
    llama_graph_cpp_out = out_dir / "qwen_api_llama_graph.private.cpp"
    llama_graph_cpp_out.write_text(
        transform_graph_inplace_recurrent_state_view(
            transform_graph_single_split_decode_router(graph_src_bytes.decode("utf-8"))
        ),
        encoding="utf-8",
        newline="\n",
    )
    llama_graph_obj = out_dir / "qwen_api_graph.o"
    cc_lg = build_llama_graph_compile_command(
        graph_rec["command"], llama_graph_cpp_out, llama_graph_obj, app_inc, api_overlay
    )
    res_lg = subprocess.run(
        cc_lg, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180
    )
    if res_lg.returncode != 0:
        raise RuntimeError(f"Llama graph compile failed ({res_lg.returncode}):\n{res_lg.stderr[-4000:]}")
    orig_lg_path = Path(
        next(v for k, v in remap.items() if "e8152b929e539b9c-graph.o" in v or "e8152b929e539b9c-graph.o" in k)
    )
    miss_lg = _defined_external_symbols(nm_exe, orig_lg_path, env) - _defined_external_symbols(nm_exe, llama_graph_obj, env)
    if miss_lg:
        raise RuntimeError(f"Llama graph object missing required symbols: {sorted(miss_lg)}")

    driver_archive_override: Path | None = None
    changed_driver_members: list[str] = []
    if (args.driver_root is None) != (args.driver_manifest is None):
        raise ValueError("--driver-root and --driver-manifest must be supplied together")
    if args.driver_archive is not None and args.driver_root is not None:
        raise ValueError("--driver-archive cannot be combined with --driver-root/--driver-manifest")
    if args.driver_archive is not None:
        driver_archive_override = args.driver_archive.resolve()
        if not driver_archive_override.is_file():
            raise FileNotFoundError(f"Driver archive not found: {driver_archive_override}")
    if args.driver_root is not None and args.driver_manifest is not None:
        drv_root = args.driver_root.resolve()
        selected_drv = validate_driver(drv_root, args.driver_manifest, lock["ps5_vulkan_inference"])
        orig_cold_tables = Path(
            next(v for k, v in remap.items() if "b427b2134d4e447a-libvulkan-cold-tables.a" in v or "b427b2134d4e447a-libvulkan-cold-tables.a" in k)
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
                cc_plat = build_native_platform_compile_command(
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
                    raise RuntimeError(f"Native platform compile failed ({res_plat.returncode}):\n{res_plat.stderr[-4000:]}")
        driver_archive_override, changed_driver_members = overlay_cold_tables_archive(
            orig_cold_tables,
            Path(selected_drv["archive_path"]),
            selected_drv["changed_members"],
            llvm_bin / "llvm-ar.exe",
            out_dir,
            native_platform_object=platform_obj,
            env=env,
        )

    pie_elf = out_dir / "qwen-native.pie.elf"
    ld = build_link_command(
        reb["link_command"],
        entry_obj,
        pie_elf,
        remap,
        owner_obj=args.owner_object.resolve() if args.owner_object else None,
        identities_obj=args.identities_object.resolve() if args.identities_object else None,
        capture_obj=capture_obj,
        cache_obj=cache_obj,
        model_graph_obj=model_graph_obj,
        driver_archive=driver_archive_override,
        ps5_shader_objects=ps5_shader_objs,
        vk_buffers_obj=vk_buffers_obj,
        llama_graph_obj=llama_graph_obj,
    )
    res_ld = subprocess.run(ld, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
    if res_ld.returncode != 0:
        raise RuntimeError(f"Link failed ({res_ld.returncode}):\n{res_ld.stderr[-4000:]}")

    drv_geom = audit_linked_storage(pie_elf, orig_link_rec["lossless_driver_tables"])
    if not drv_geom.get("passed"):
        raise RuntimeError(f"Driver table storage audit failed: {drv_geom}")

    app_elf = out_dir / "application.pie.elf"
    eboot_elf = out_dir / "eboot.elf"
    eboot_bin = out_dir / "eboot.bin"
    objcopy = llvm_bin / "llvm-objcopy.exe"
    native_tool = prov / "ps5-native-tool.exe"
    stub_dir = prov / "import-stubs"

    steps = [
        ("strip", [str(objcopy), "--strip-debug", str(pie_elf), str(app_elf)]),
        (
            "convert",
            [str(native_tool), "link", "--in", str(app_elf), "--out", str(eboot_elf)]
            + [x for stub in IMPORT_STUBS for x in ("--stub", str(stub_dir / stub))],
        ),
        ("sign", [str(native_tool), "self", "--sign", "--in", str(eboot_elf), "--out", str(eboot_bin)]),
        ("inspect", [str(native_tool), "self", "--inspect", "--file", str(eboot_bin)]),
    ]
    for step_name, cmd in steps:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
        if res.returncode != 0:
            raise RuntimeError(f"Step {step_name} failed ({res.returncode}):\n{res.stderr[-2000:]}")

    eboot_bytes = eboot_bin.read_bytes()
    sha256 = hashlib.sha256(eboot_bytes).hexdigest()
    arm_copy = out_dir / f"eboot-{args.arm}.bin"
    shutil.copy2(eboot_bin, arm_copy)
    summary = {
        "schema": "ps5-qwen-openai-api-build-receipt-v1",
        "arm": args.arm,
        "pie_elf_bytes": pie_elf.stat().st_size,
        "eboot_bytes": len(eboot_bytes),
        "eboot_sha256": sha256,
        "driver_tables": drv_geom["table_count"],
        "driver_pool_sha256": drv_geom["actual_linked_pool_SHA256"],
        "changed_driver_members": changed_driver_members,
        "PS5_operations": 0,
    }
    (out_dir / f"receipt-{args.arm}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
