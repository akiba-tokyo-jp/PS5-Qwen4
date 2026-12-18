# SPDX-License-Identifier: MIT
"""Phase 4 verification suite for PS5-Qwen4 (Title PPSA99194, :8087) OpenAI API server, Web UI, and signed SELF build."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import build_openai_api_server as builder
import build_qwen4_openai_server as q4_builder
import stage_qwen4_runtime as q4_stager

NL = "\n"
PS5_PROSPERO_SELF_MAGIC = bytes.fromhex("5414f5ee")


def _load_local_host_paths() -> dict[str, str]:
    cfg = ROOT / ".local/host-paths.private.json"
    if cfg.is_file():
        return json.loads(cfg.read_text(encoding="utf-8"))
    return {}


def _find_clangxx(host_paths: dict[str, str]) -> Path | None:
    env_cc = os.environ.get("CXX")
    if env_cc and Path(env_cc).is_file():
        return Path(env_cc)
    tc = host_paths.get("toolchain_dir")
    if tc:
        cand = Path(tc) / "llvm-mingw-20261006-ucrt-x86_64/bin/clang++.exe"
        if cand.is_file():
            return cand
    found = shutil.which("clang++")
    return Path(found) if found else None


SYNTHETIC_QWEN4_CANDIDATE = NL.join([
    '#include "session.h"',
    "void write_fresh(const std::string & path) {",
    "    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);",
    "    if(report_write_mode==ReportWriteMode::direct) {",
    "    }",
    "}",
    "void inspect_stub() {",
    "    if (first) {",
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
    "}",
    "void check_self() {",
    '    if(!r||!r->completed||!r->Direct_flag_verified||!r->bytes||r->bytes!=binding.at("candidate_SELF_bytes")||',
    "        false) return;",
    '    if(sha!=binding.at("candidate_SELF_sha256"))throw std::runtime_error("Early SELF full SHA differs from current launch");',
    "}",
    "int main(int argc, char ** argv) {",
    "        const auto startup = qwen_app::read_startup(argc, argv);",
    "        if (true && startup.port != 8086)",
    '            throw std::runtime_error("port");',
    '        if (setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) || setenv("LLAMA_APP_NO_MMAP_PREFETCH", "1", 1) || false) throw std::runtime_error("cache");',
    '        qwen_native_gpu_initialize((startup.admission_report+".driver.log").c_str());',
    "        qwen_native_driver_begin();",
    "        llama_backend_init();",
    "        auto device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);",
    "        if (!device) device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);",
    "        std::size_t driver_free = 0, driver_total = 0,vulkan_reported_free=0;",
    '        if(!device) throw std::runtime_error("A qualified native Vulkan device is required");',
    "        ggml_backend_dev_memory(device, &vulkan_reported_free, &driver_total);",
    '        if(!verify_all)prior_shader=read_prior_shader_CPU(storage.at("prior_native_CPU"),declared);',
    "        if (false) {",
    "                } else",
    "                else {",
    '                    const auto launch_receipt=qwen_app::verify_resident_launch_integrity(policy.at("native_resident_launch_integrity"),',
    '                        gate.at("run_id").get<std::string>(),gate.at("candidate_SELF_bytes").get<std::uint64_t>(),',
    '                        gate.at("candidate_SELF_sha256").get<std::string>(),&policy.at("native_shader_storage").at("external_file"));',
    '                    qwen_app::bind_resident_shader_integrity(launch_receipt,policy.at("native_shader_storage").at("external_file"));',
    '                    qwen_native_stage("resident_current_launch_external_shader_SHA256_and_identity_bound_without_active_title_payload_rescan");',
    "                }",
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
    '        report["app0_directory"] = model_directory_identity("/app0/qwen-runtime/model");',
    '        report["app0_receipt"] = model_file_identity("/app0/qwen-runtime/model/model-receipt.json", 123);',
    '        if(!allow_translation||!qwen_app::expert_q2_source_root(Expert_Q2_root))throw std::runtime_error("Q2 requires the existing exact title nullfs namespace");',
    "        qwen_app::validate_precision_footprint(footprint,expected_mapped_files);",
    "        qwen_app::require_model_free_checkpoint_report(read_completed_native_report(checkpoint_proof),checkpoint_proof);",
    "        qwen_app::require_resident_phase_VM(policy,read_completed_native_report(buffer_proof),true);",
    "        const auto worker_price=qwen_app::resident_worker_price(worker_proof,read_completed_native_report(worker_proof));",
    '        if(Expert_Q2_paths.size()!=76||Expert_Q2_paths.front()!=first_path)throw std::runtime_error("All ordered original logical splits are required");',
    "        model = llama_model_load_from_splits(Expert_Q2_cpaths.data(),Expert_Q2_cpaths.size(),model_params);",
    "        context = llama_init_from_model(model, qwen_app::streaming_context_params(",
    "            true ? qwen_app::first_context_tokens : 4096, cache_bytes, prefill_tokens));",
    "    // Dedicated finite comparisons after the original model/context admission.",
    "    run_old_finite_campaign();",
    "}",
])


class Qwen4Phase4SelfAndServerTests(unittest.TestCase):
    def test_qwen4_isolation_contracts_and_web_ui_branding(self) -> None:
        app_cfg, geom_cfg, lock_cfg = q4_builder.validate_qwen4_repo_isolation_contracts()
        self.assertEqual(app_cfg["title_id"], "PPSA99194")
        self.assertEqual(app_cfg["port"], 8087)
        self.assertEqual(app_cfg["model_id"], "qwen4-35b-a3b")
        self.assertNotEqual(
            lock_cfg["ps5_vulkan_inference"]["profile_cache_id"],
            builder.DEFAULT_PROFILE_CACHE_ID,
        )

        index_html = (ROOT / "web/index.html").read_text(encoding="utf-8")
        app_js = (ROOT / "web/app.js").read_text(encoding="utf-8")
        self.assertIn("PS5 Qwen 4", index_html)
        self.assertIn("PPSA99194", index_html)
        self.assertIn(":8087", index_html)
        self.assertIn("qwen4-35b-a3b", app_js)
        self.assertIn("preadv_zero_copy_bundles", app_js)

    def test_transform_qwen4_candidate_entry_profile_a_and_fail_closed(self) -> None:
        tail = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")

        out_a = builder.transform_qwen4_candidate_entry(
            SYNTHETIC_QWEN4_CANDIDATE,
            tail,
            profile_name="profile_a_q4_0",
        )
        self.assertIn("#define QWEN4_NATIVE_TITLE 1", out_a)
        self.assertIn('#define QWEN_API_ARM_NAME "qwen4_q4_0_q8_top8_ub256_wave64"', out_a)
        self.assertIn('/app0/qwen4-runtime/app.json', out_a)
        self.assertIn("startup.port != 8087", out_a)
        self.assertNotIn("startup.port != 8086", out_a)
        self.assertIn('{"qwen4exp.expert_count",256}', out_a)
        self.assertIn('{"qwen4exp.expert_used_count",8}', out_a)
        self.assertIn('{"qwen4exp.embedding_length",2048}', out_a)
        self.assertIn('{"qwen4exp.embedding_length_per_layer_input",128}', out_a)
        self.assertIn("footprint.trunk_layers!=40", out_a)
        self.assertIn("type != GGML_TYPE_Q4_0", out_a)
        self.assertIn("std::uint32_t target_moe_slots = 3968u;", out_a)
        self.assertIn("* 1769472ull + (8ull << 20)", out_a)
        self.assertIn("model_params.load_mtp = true;", out_a)
        self.assertIn("qwen4_trunk_moe_overrides", out_a)
        self.assertIn("struct Qwen4DirectBundleFdOwner", out_a)
        self.assertIn("qwen_app_route_begin(5u);", out_a)
        self.assertIn("v >= 256 && v <= 32768", out_a)
        self.assertIn("pv >= 1 && pv <= 512", out_a)
        self.assertIn("configured_prefill_tokens = 512u;", out_a)
        self.assertIn("ctx_params.type_k = qwen4_kv_q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;", out_a)
        self.assertIn('setenv("LLAMA_ATTN_ROT_DISABLE", "1", 1)', out_a)
        self.assertIn("ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;", out_a)
        self.assertNotIn("Expert_Q2_paths.size()!=76", out_a)

        with self.assertRaises(ValueError):
            builder.transform_qwen4_candidate_entry(SYNTHETIC_QWEN4_CANDIDATE, tail, profile_name="unknown_profile")

    def test_qwen4_scheduler_slot_map_wrap_budget_and_qualification_receipt_hygiene(self) -> None:
        ld = builder.build_link_command(
            ["ld.lld", "--wrap=llama_process", "P1-bd9fc70fe0a593d5-entry.o", "7fc362a1e5482225-owner.o", "-o", "old.elf"],
            entry_obj=Path("qwen4_entry.o"),
            pie_elf=Path("qwen4.pie.elf"),
            retained_remap={},
            owner_obj=Path("qwen4_api_owner.o"),
        )
        self.assertIn(
            "--wrap=_ZN8qwen_app17SchedulerSlotMaps22bind_before_allocationEP12ggml_backendPK11ggml_tensorPS3_i",
            ld,
        )
        self.assertIn("qwen4_api_owner.o", ld)

        mapped_src = (ROOT / "native/app/qwen4_mapped_source.cpp").read_text(encoding="utf-8")
        self.assertIn(
            "__wrap__ZN8qwen_app17SchedulerSlotMaps22bind_before_allocationEP12ggml_backendPK11ggml_tensorPS3_i",
            mapped_src,
        )
        self.assertNotIn("/app0/qwen-Q2-bundle-probe-", mapped_src)

        budget_hdr = (ROOT / "native/app/device_buffer_budget.h").read_text(encoding="utf-8")
        self.assertIn("8858370048ull", budget_hdr)

        for fname, expected_profile, min_expected_slots in (
            ("qualification-profile-a-q4_0.json", "profile_a_q4_0", 3456),
        ):
            qpath = ROOT / "docs" / fname
            self.assertTrue(qpath.is_file(), f"Missing committed qualification report {fname}")
            raw = qpath.read_text(encoding="utf-8")
            self.assertNotRegex(raw, r"\b(?:192\.168|10\.\d+|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b")
            self.assertNotIn("/data/ai/", raw)
            self.assertNotIn("C:\\Users", raw)
            self.assertNotIn("D:\\PS5-AI", raw)
            data = json.loads(raw)
            self.assertEqual(data["schema"], "ps5-qwen4-live-qualification-v1")
            self.assertEqual(data["profile"], expected_profile)
            self.assertEqual(data["title_id"], "PPSA99194")
            self.assertEqual(data["port"], 8087)
            self.assertEqual(data["model_id"], "qwen4-35b-a3b")
            self.assertTrue(data["health_ok"])
            self.assertTrue(data["web_ui_ok"])
            counters = data["final_runtime_counters"]
            self.assertEqual(counters["requests_served"], 5)
            self.assertGreaterEqual(counters["moe_prewarm"]["active_slots"], min_expected_slots)
            self.assertEqual(counters["direct_bundle_io"]["captured_fds"], 40)
            self.assertEqual(counters["direct_bundle_io"]["fallback_bundles"], 0)
            self.assertEqual(counters["direct_bundle_io"]["first_preadv_errno"], 0)

    def test_stage_qwen4_runtime_tree_and_repo_boundary_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_eboot = td_path / "signed_eboot.bin"
            fake_eboot.write_bytes(PS5_PROSPERO_SELF_MAGIC + b"\x00" * 128)

            stage_out = td_path / "staged_ppsa99194"
            rec = q4_stager.stage_qwen4_runtime_tree(
                eboot_path=fake_eboot,
                stage_dir=stage_out,
                profile_name="profile_a_q4_0",
                context_tokens=4096,
                prefill_tokens=256,
            )
            self.assertEqual(rec["title_id"], "PPSA99194")
            self.assertEqual(rec["port"], 8087)
            self.assertEqual(rec["expert_cache_slots"], 3968)
            self.assertEqual(rec["PS5_operations"], 0)
            self.assertIs(rec["console_operations_enabled"], False)
            self.assertTrue((stage_out / ".ps5-ai-title").is_file())
            self.assertTrue((stage_out / "sce_sys/param.json").is_file())
            param_j = json.loads((stage_out / "sce_sys/param.json").read_text(encoding="utf-8"))
            self.assertEqual(param_j["titleId"], "PPSA99194")
            self.assertEqual(len(param_j["contentId"]), 36)
            self.assertEqual(param_j["amm"]["vaRangeInGib"], 512)
            self.assertEqual(param_j["amm"]["pagetableMemorySizeInMib"], 256)
            self.assertEqual(param_j["kernel"]["cpuPageTableSize"], 268435456)
            self.assertEqual(param_j["kernel"]["gpuPageTableSize"], 268435456)
            self.assertTrue((stage_out / "eboot.bin").is_file())
            self.assertTrue((stage_out / "qwen4-runtime/app.json").is_file())
            self.assertTrue((stage_out / "qwen4-runtime/development.json").is_file())
            self.assertTrue((stage_out / "qwen4-runtime/web/index.html").is_file())

            # Test packed-profile hardlink staging + host-path sanitization in model-receipt.json.
            fake_packed = td_path / "packed_profile_a"
            (fake_packed / "bundles").mkdir(parents=True)
            fake_split = fake_packed / "qwen4-35b-a3b-bf16-00001-of-00001.gguf"
            fake_split.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64)
            split_sha = q4_stager._sha256_file(fake_split)
            for il in range(40):
                (fake_packed / "bundles" / f"part-{il:03d}.bin").write_bytes(b"\x00" * 64)
            (fake_packed / "bundles/bundle-manifest.json").write_text(
                json.dumps({"schema": "ps5-qwen4-expert-bundles-v1", "bundle_magic": "Q4EXQ401"}) + "\n",
                encoding="utf-8",
            )
            (fake_packed / "model-receipt.private.json").write_text(
                json.dumps({
                    "schema": "ps5-qwen4-profile-conversion-v1",
                    "profile": "q4_0_q8_resident",
                    "bundle_magic": "Q4EXQ401",
                    "original_bf16_receipt": {"path": "D:\\secret\\host\\model-receipt.json", "bytes": 100, "sha256": "a" * 64},
                    "encoders_receipt": {"path": "D:\\secret\\host\\encoders.json", "bytes": 200, "sha256": "b" * 64},
                    "ple_conv1d_preserved_bf16": True,
                    "ple_and_token_embd_preserved_bf16": True,
                    "resident_matrices_format": "Q8_0",
                    "routed_experts_format": "Q4_0",
                    "files": [{"path": fake_split.name, "bytes": fake_split.stat().st_size, "sha256": split_sha}],
                    "bundle_parts": 40,
                    "total_bundle_bytes": 40 * 64,
                    "learned_inference_performed": False,
                    "completed": True,
                }) + "\n",
                encoding="utf-8",
            )
            stage_packed = td_path / "staged_packed"
            rec2 = q4_stager.stage_qwen4_runtime_tree(
                eboot_path=fake_eboot,
                stage_dir=stage_packed,
                profile_name="profile_a_q4_0",
                context_tokens=32768,
                packed_profile_dir=fake_packed,
            )
            staged_app_j = json.loads((stage_packed / "qwen4-runtime/app.json").read_text(encoding="utf-8"))
            self.assertEqual(staged_app_j["context_tokens"], 32768)
            self.assertTrue(rec2["model_receipt_present"])
            self.assertEqual(rec2["gguf_splits_staged"], 1)
            self.assertEqual(rec2["bundle_parts_staged"], 40)
            staged_rec_txt = (stage_packed / "qwen4-runtime/model/model-receipt.json").read_text(encoding="utf-8")
            self.assertNotIn("D:\\secret", staged_rec_txt)
            self.assertNotIn("D:/secret", staged_rec_txt)

            # Refuses staging inside the Git repository and refuses non-SELF files.
            with self.assertRaises(ValueError):
                q4_stager.stage_qwen4_runtime_tree(eboot_path=fake_eboot, stage_dir=ROOT / ".local/bad_stage")
            bad_eboot = td_path / "bad.bin"
            bad_eboot.write_bytes(b"ELF\x00" * 8)
            with self.assertRaises(ValueError):
                q4_stager.stage_qwen4_runtime_tree(eboot_path=bad_eboot, stage_dir=td_path / "bad_out")

    def test_cpp20_immutable_row_cache_qwen4_rows_and_openai_http_server(self) -> None:
        host_paths = _load_local_host_paths()
        clangxx = _find_clangxx(host_paths)
        if clangxx is None:
            self.skipTest("clang++ not found on host")
        llama_src_cand = None
        fn_dir = host_paths.get("flash_next_cache_dir")
        if fn_dir:
            cand = Path(fn_dir) / "upstream/llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569"
            if cand.is_dir():
                llama_src_cand = cand
        if llama_src_cand is None:
            self.skipTest("Pinned upstream llama.cpp headers not available for OpenAI HTTP server C++20 probe")

        env = os.environ.copy()
        env["PATH"] = str(clangxx.parent) + os.pathsep + env.get("PATH", "")

        cpp_src = r"""
#define QWEN4_NATIVE_TITLE 1
#include "qwen4_mapped_source_reader.private.h"
#include "streaming_read_pool.h"
#include "bootstrap_journal_path.h"
#include "expert_routing_policy.h"
#include "first_generation_policy.h"
#include "immutable_row_cache.h"
#include "mapped_source.h"
#include "model_receipt.h"
#include "openai_server.h"
#include "startup.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" bool qwen_native_faulted() { return false; }
extern "C" [[noreturn]] void ggml_abort(const char *, int, const char *, ...) { std::abort(); }

int main() {
    // 0. Qwen4 bootstrap_journal_path, startup.cpp, model_receipt.h, and first_generation_policy.h checks.
    {
        char jpath[160]{};
        if (!qwen_app::bootstrap_journal_path(jpath, sizeof(jpath), 1797280000, 12345, 777, ".stages")) return 2;
        if (std::string(jpath).find("/app0/qwen4-runtime/entry-b1797280000-12345-777.stages") != 0) return 3;

        nlohmann::json valid_rec = {
            {"schema", "ps5-qwen4-profile-conversion-v1"},
            {"profile", "q4_0_q8_resident"},
            {"bundle_magic", "Q4EXQ401"},
            {"ple_conv1d_preserved_bf16", true},
            {"ple_and_token_embd_preserved_bf16", true},
            {"resident_matrices_format", "Q8_0"},
            {"bundle_parts", 40},
            {"learned_inference_performed", false},
            {"completed", true},
            {"files", {{{"path", "qwen4-35b-a3b-bf16-00001-of-00021.gguf"}, {"bytes", 40ull << 30}, {"sha256", std::string(64, 'a')}}}}
        };
        if (qwen_app::validate_model_receipt(valid_rec) != (40ull << 30)) return 4;

        nlohmann::json valid_pol = {
            {"native_first_generation_validation", {
                {"schema", "ps5-qwen4-first-generation-v1"},
                {"original_revision", "c93e56b88723044caa5fb44d752795e41f7a0cc8"},
                {"CPU_matrix_fallback_enabled", false},
                {"file_backed_model_mmap_enabled", false},
                {"candidate_SELF_bytes", 22000000},
                {"candidate_SELF_sha256", std::string(64, 'b')},
                {"model_receipt_bytes", 4096},
                {"model_receipt_sha256", std::string(64, 'c')},
                {"run_id", std::string(32, 'd')}
            }}
        };
        qwen_app::require_first_generation_policy(valid_pol, false);

        const char * argv_test[] = {"eboot.bin", QWEN4_REPO_APP_JSON, nullptr};
        const auto st = qwen_app::read_startup(2, const_cast<char **>(argv_test));
        if (!st.first_generation_validation || st.native_display || st.port != 8087 ||
            st.admission_report != "/app0/qwen4-runtime/plan-api-live.json") return 5;
    }
    // 1. ImmutableRowCache: O(1) 4-way set-associative Qwen4 256B PLE (16,384 slots) + 4096B token_embd (1,024 slots)
    //    and 256-expert Top-8 cache_rank routing policy (mode 5u).
    {
        const auto rp = qwen_app::routing_policy(5u);
        if (rp.experts != 8u || !rp.cache_rank || rp.sharing) return 9;
        std::array<float, 256> src_scores{}, dst_scores{};
        std::array<unsigned char, 256> res_mask{};
        for (std::size_t i = 0; i < 256; ++i) {
            src_scores[i] = float(i + 1) / 256.0f;
            res_mask[i] = (i % 2 == 0) ? 1u : 0u;
        }
        qwen_app::cache_rank_scores(src_scores.data(), dst_scores.data(), res_mask.data(), 256, 1.20f);
        if (std::abs(dst_scores[0] - src_scores[0] * 1.20f) > 1e-6f || dst_scores[1] != src_scores[1]) return 9;

        qwen_app::ImmutableRowCache rc;
        static_assert(qwen_app::ImmutableRowCache::payload_bytes == 320ull * 65536ull + 5120ull * 4096ull);
        std::array<unsigned char, 256> ple_row{};
        std::array<unsigned char, 4096> emb_row{};
        for (std::size_t i = 0; i < ple_row.size(); ++i) ple_row[i] = static_cast<unsigned char>((i * 7 + 3) & 0xFF);
        for (std::size_t i = 0; i < emb_row.size(); ++i) emb_row[i] = static_cast<unsigned char>((i * 11 + 5) & 0xFF);

        if (rc.get(0, 16384, 256) != nullptr) return 10;
        rc.put(0, 16384, 256, ple_row.data());
        const auto * got_ple = static_cast<const unsigned char *>(rc.get(0, 16384, 256));
        if (!got_ple || std::memcmp(got_ple, ple_row.data(), 256) != 0) return 11;

        if (rc.get(1, 32768, 4096) != nullptr) return 12;
        rc.put(1, 32768, 4096, emb_row.data());
        const auto * got_emb = static_cast<const unsigned char *>(rc.get(1, 32768, 4096));
        if (!got_emb || std::memcmp(got_emb, emb_row.data(), 4096) != 0) return 13;

        bool threw_bad = false;
        try { rc.put(0, 0, 128, ple_row.data()); } catch (const std::invalid_argument &) { threw_bad = true; }
        if (!threw_bad) return 14;

        const auto st = rc.stats();
        if (st[0] != 2u || st[1] != 2u) return 15;

        // Verify expanded capacity (> 1,024 PLE rows and > 32 Embedding rows retained simultaneously).
        rc.clear();
        for (std::size_t k = 0; k < 1536; ++k) {
            ple_row[0] = static_cast<unsigned char>(k & 0xFF);
            ple_row[1] = static_cast<unsigned char>((k >> 8) & 0xFF);
            rc.put(2, k * 256ull, 256, ple_row.data());
        }
        std::size_t retained_ple = 0;
        for (std::size_t k = 0; k < 1536; ++k) {
            const auto * p = static_cast<const unsigned char *>(rc.get(2, k * 256ull, 256));
            if (p && p[0] == static_cast<unsigned char>(k & 0xFF) && p[1] == static_cast<unsigned char>((k >> 8) & 0xFF)) {
                ++retained_ple;
            }
        }
        if (retained_ple < 1400u) return 16;

        for (std::size_t k = 0; k < 192; ++k) {
            emb_row[0] = static_cast<unsigned char>(k & 0xFF);
            rc.put(1, k * 4096ull, 4096, emb_row.data());
        }
        std::size_t retained_emb = 0;
        for (std::size_t k = 0; k < 192; ++k) {
            const auto * p = static_cast<const unsigned char *>(rc.get(1, k * 4096ull, 4096));
            if (p && p[0] == static_cast<unsigned char>(k & 0xFF)) {
                ++retained_emb;
            }
        }
        if (retained_emb < 170u) return 17;

        // 1b. Single 39.06 GiB PLE shard 4-lane parallel upload_small_rows + zero-syscall cache hit verification.
        struct FakeOps final : qwen_app::SourceReadOps {
            qwen_app::SourceIdentity id{1, 99, 0100444, 0, 0, 40ull << 30, 1, 0, 1, 0};
            std::atomic<unsigned> reads{0}, identities{0}, headrooms{0}, lane_mask{0};
            qwen_app::SourceIdentity identity(int fd) override {
                if (fd != 7) throw std::runtime_error("bad fd");
                identities.fetch_add(1, std::memory_order_relaxed);
                return id;
            }
            int open_direct(const std::string &) override { return 7; }
            bool close_file(int fd) override { return fd == 7; }
            std::int64_t read_at(int fd, void * target, std::size_t bytes, std::uint64_t offset) override {
                if (fd != 7) return -1;
                reads.fetch_add(1, std::memory_order_relaxed);
                auto * p = static_cast<unsigned char *>(target);
                for (std::size_t b = 0; b < bytes; ++b) {
                    p[b] = static_cast<unsigned char>(((offset + b) >> 8) * 13u + 7u);
                }
                return static_cast<std::int64_t>(bytes);
            }
            std::uint64_t system_headroom() override {
                headrooms.fetch_add(1, std::memory_order_relaxed);
                return 512ull << 20;
            }
        } fops;

        std::vector<unsigned char> raw_win((8u << 20) + 16384u, 0);
        const auto raw_addr = reinterpret_cast<std::uintptr_t>(raw_win.data());
        const auto aligned_addr = (raw_addr + 16383u) & ~std::uintptr_t(16383u);
        void * win_ptr = reinterpret_cast<void *>(aligned_addr);

        qwen_app::Qwen4MappedSourceReader qreader(
            {{"ple-00002.gguf", 40ull << 30, fops.id}},
            fops,
            win_ptr);
        const std::uintptr_t base_va = 0x100000000ULL;
        qreader.register_mapping(base_va, 40ull << 30, 7);

        qwen_app::StreamingReadPool pool([&](unsigned lane, const qwen_app::BoundedReadRequest & req) {
            fops.lane_mask.fetch_or(1u << lane, std::memory_order_relaxed);
            return fops.read_at(req.fd, req.target, req.bytes, req.offset);
        });
        pool.start();

        std::array<std::uintptr_t, 8> addrs{};
        for (unsigned i = 0; i < 8; ++i) {
            // Span 0 GiB .. 35 GiB inside the single 40 GiB PLE shard (> 1 GiB apart).
            addrs[i] = base_va + (std::uint64_t(i) * (5ull << 30)) + 256ull * i;
        }
        std::array<std::array<unsigned char, 256>, 8> got1{}, got2{};
        std::array<std::uint64_t, 5> cnt{};
        const bool ok1 = qreader.upload_small_rows(
            addrs, 8, 256,
            [&](const auto & reqs, unsigned n, const auto & leases, const auto & before, const auto & use) {
                std::array<qwen_app::BoundedReadRequest, 12> jobs{};
                for (unsigned j = 0; j < n; ++j) jobs[j] = {reqs[j].fd, reqs[j].target, reqs[j].bytes, reqs[j].offset};
                pool.run(jobs.data(), n, leases, before, use);
            },
            [&](unsigned idx, const void * row) {
                std::memcpy(got1[idx].data(), row, 256);
            },
            cnt);
        if (!ok1 || fops.reads.load() != 8u || fops.lane_mask.load() == 0u) {
            pool.stop_completed();
            return 18;
        }
        const unsigned id_before_hit = fops.identities.load();
        const unsigned hr_before_hit = fops.headrooms.load();
        const bool ok2 = qreader.upload_small_rows(
            addrs, 8, 256,
            [&](const auto &, unsigned, const auto &, const auto &, const auto &) {
                throw std::runtime_error("should not read on 100% cache hit");
            },
            [&](unsigned idx, const void * row) {
                std::memcpy(got2[idx].data(), row, 256);
            },
            cnt);
        pool.stop_completed();
        qreader.before_unmap(base_va, 40ull << 30);
        qreader.after_unmap(base_va, 40ull << 30);
        qreader.close_completed();
        if (!ok2 || got1 != got2 || fops.reads.load() != 8u ||
            fops.identities.load() != id_before_hit ||
            fops.headrooms.load() != hr_before_hit) {
            return 19;
        }
    }

    // 2. OpenAI-compatible HTTP/SSE server for qwen4-35b-a3b (PPSA99194 namespace, UTF-8 streaming SSE, multi-turn prefix).
    {
        std::atomic<bool> stop_flag{false};
        std::atomic<int> ready_port{0};
        const std::string chat_tmpl =
            "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

        httplib::Server port_probe;
        const int port = port_probe.bind_to_any_port("127.0.0.1");
        port_probe.stop();
        if (port <= 0) return 20;

        std::string observed_prefix;
        std::thread srv_thr([&]() {
            qwen_api::serve_openai_api(
                "127.0.0.1",
                port,
                "qwen4-35b-a3b",
                chat_tmpl,
                4096u,
                [&](const std::shared_ptr<qwen_api::ApiJob> & job,
                    const std::function<void(const std::string &)> & on_piece) {
                    observed_prefix = job->req.rendered_prefix;
                    job->metrics.prompt_tokens = 12;
                    job->metrics.generated_tokens = 3;
                    job->metrics.ttft_ms = 18.5;
                    job->metrics.decode_ms = 20.0;
                    job->metrics.decode_tokens_per_second = 100.0;
                    job->metrics.total_ms = 38.5;
                    // Split Japanese UTF-8 "完了" (E5 AE 8C / E4 BA 86) across chunk boundaries!
                    const std::string u8 = "Qwen4\xE5\xAE\x8C\xE4\xBA\x86";
                    on_piece(u8.substr(0, 6)); // ends mid-codepoint (\xE5)
                    on_piece(u8.substr(6, 3)); // completes \xE5\xAE\x8C and starts \xE4
                    on_piece(u8.substr(9));    // completes \xE4\xBA\x86
                    job->finish_reason = "stop";
                    job->ok = true;
                },
                [&](const qwen_api::Json & info) {
                    ready_port.store(info.at("port").get<int>(), std::memory_order_release);
                },
                [](const char *) {},
                []() -> qwen_api::Json {
                    return {
                        {"title_id", "PPSA99194"},
                        {"moe_residency_magic", "Q4MOER01"},
                        {"prefix_ssd_magic", "Q4PXSSD1"}
                    };
                },
                []() { return false; },
                &stop_flag);
        });

        for (int wait_i = 0; wait_i < 100 && ready_port.load(std::memory_order_acquire) == 0; ++wait_i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (ready_port.load() != port) {
            stop_flag.store(true);
            if (srv_thr.joinable()) srv_thr.join();
            return 21;
        }

        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(5);
        cli.set_read_timeout(10);

        auto r_health = cli.Get("/health");
        if (!r_health || r_health->status != 200) { stop_flag.store(true); srv_thr.join(); return 22; }
        auto j_health = qwen_api::Json::parse(r_health->body);
        if (j_health.at("model") != "qwen4-35b-a3b" || j_health.at("n_ctx") != 4096) {
            stop_flag.store(true); srv_thr.join(); return 23;
        }

        auto r_status = cli.Get("/api/status");
        if (!r_status || r_status->status != 200) { stop_flag.store(true); srv_thr.join(); return 24; }
        auto j_status = qwen_api::Json::parse(r_status->body);
        if (j_status.at("runtime").at("title_id") != "PPSA99194" ||
            j_status.at("runtime").at("moe_residency_magic") != "Q4MOER01" ||
            j_status.at("runtime").at("prefix_ssd_magic") != "Q4PXSSD1") {
            stop_flag.store(true); srv_thr.join(); return 25;
        }

        auto r_miss_model = cli.Get("/v1/models/qwen3.8-flash-next");
        if (!r_miss_model || r_miss_model->status != 404) {
            stop_flag.store(true); srv_thr.join(); return 26;
        }
        auto r_ok_model = cli.Get("/v1/models/qwen4-35b-a3b");
        if (!r_ok_model || r_ok_model->status != 200) {
            stop_flag.store(true); srv_thr.join(); return 27;
        }

        // Streaming SSE multi-turn chat request with split UTF-8 codepoints.
        qwen_api::Json req_body = {
            {"model", "qwen4-35b-a3b"},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}},
            {"messages", {
                {{"role", "system"}, {"content", "You are Qwen4 on PS5."}},
                {{"role", "user"}, {"content", "Status?"}}
            }}
        };
        auto r_sse = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
        if (!r_sse || r_sse->status != 200) {
            stop_flag.store(true); srv_thr.join(); return 28;
        }
        if (observed_prefix.find("<|im_start|>system\nYou are Qwen4 on PS5.<|im_end|>\n") != 0) {
            stop_flag.store(true); srv_thr.join(); return 29;
        }
        if (r_sse->body.find("data: [DONE]\n\n") == std::string::npos ||
            r_sse->body.find("Qwen4\xE5\xAE\x8C\xE4\xBA\x86") == std::string::npos &&
            r_sse->body.find("\xE5\xAE\x8C") == std::string::npos) {
            stop_flag.store(true); srv_thr.join(); return 30;
        }

        stop_flag.store(true);
        srv_thr.join();
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            (td_path / "qwen4_mapped_source_reader.private.h").write_text(
                q4_builder.generate_qwen4_mapped_source_reader_header(
                    (ROOT / "native/app/mapped_source.h").read_text(encoding="utf-8")
                ),
                encoding="utf-8",
            )
            src_file = td_path / "phase4_server_probe.cpp"
            exe_file = td_path / "phase4_server_probe.exe"
            src_file.write_text(cpp_src, encoding="utf-8")

            win_defs = ["-D_WIN32_WINNT=0x0A00"] if os.name == "nt" else []
            link_libs = ["-lws2_32"] if os.name == "nt" else ["-pthread"]
            comp = subprocess.run(
                [
                    str(clangxx),
                    "-std=c++20",
                    "-O1",
                    *win_defs,
                    f'-DQWEN4_REPO_APP_JSON="{(ROOT / "config/app.json").as_posix()}"',
                    f"-I{td_path}",
                    f"-I{ROOT / 'native/app'}",
                    f"-I{ROOT / 'native/qwen_flash_next'}",
                    f"-I{llama_src_cand / 'ggml/include'}",
                    f"-I{llama_src_cand / 'include'}",
                    f"-I{llama_src_cand / 'common'}",
                    f"-I{llama_src_cand / 'vendor'}",
                    f"-I{llama_src_cand / 'vendor/cpp-httplib'}",
                    str(src_file),
                    str(ROOT / "native/app/startup.cpp"),
                    str(ROOT / "native/app/chat_prompt.cpp"),
                    str(llama_src_cand / "vendor/cpp-httplib/httplib.cpp"),
                    str(llama_src_cand / "common/jinja/lexer.cpp"),
                    str(llama_src_cand / "common/jinja/parser.cpp"),
                    str(llama_src_cand / "common/jinja/runtime.cpp"),
                    str(llama_src_cand / "common/jinja/value.cpp"),
                    str(llama_src_cand / "common/jinja/string.cpp"),
                    str(llama_src_cand / "common/json.cpp"),
                    str(llama_src_cand / "common/unicode.cpp"),
                    *link_libs,
                    "-o",
                    str(exe_file),
                ],
                env=env,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=120,
            )
            self.assertEqual(comp.returncode, 0, f"clang++ server probe compile failed:\n{comp.stderr[-3000:]}")

            run = subprocess.run(
                [str(exe_file)],
                env=env,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=60,
            )
            self.assertEqual(run.returncode, 0, f"Phase 4 server probe failed (rc={run.returncode}):\n{run.stderr}")

    def test_ps5_qwen4_full_self_build_driver_673_tables_and_non_interference(self) -> None:
        host_paths = _load_local_host_paths()
        ws_str = host_paths.get("ps5_workspace")
        fn_str = host_paths.get("flash_next_cache_dir")
        drv_str = host_paths.get("driver_root")
        drv_prof_str = host_paths.get("driver_selected_profile_dir")
        if not (ws_str and fn_str and drv_str and drv_prof_str):
            self.skipTest("Local PS5 toolchain / driver paths not configured in .local/host-paths.private.json")

        ws = Path(ws_str)
        fn_cache = Path(fn_str)
        prov = fn_cache / "current/provenance"
        llama_src = fn_cache / "upstream/llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569"
        drv_root = Path(drv_str)
        drv_manifest = Path(drv_prof_str) / "manifest.private.json"
        if not (ws.is_dir() and prov.is_dir() and llama_src.is_dir() and drv_root.is_dir() and drv_manifest.is_file()):
            self.skipTest("Required PS5 toolchain / provenance / driver files missing on host")

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "qwen4_self_verify"
            receipts = q4_builder.build_qwen4_selfs(
                provenance_dir=prov,
                workspace_dir=ws,
                llama_src_dir=llama_src,
                out_dir=out_dir,
                profiles=["profile_a_q4_0"],
                driver_root=drv_root,
                driver_manifest=drv_manifest,
            )
            self.assertEqual(len(receipts), 1)
            for rec in receipts:
                self.assertEqual(rec["PS5_operations"], 0)
                self.assertEqual(rec["title_id"], "PPSA99194")
                self.assertEqual(rec["port"], 8087)
                self.assertEqual(rec["model_id"], "qwen4-35b-a3b")
                self.assertEqual(rec["driver_tables"], 673)
                self.assertEqual(rec["moe_residency_magic"], "Q4MOER01")
                self.assertEqual(rec["ssd_prefix_magic"], "Q4PXSSD1")
                self.assertTrue(rec["self_inspect_ok"])
                eboot_path = Path(rec["eboot_path"])
                self.assertTrue(eboot_path.is_file())
                self.assertEqual(eboot_path.read_bytes()[:4], PS5_PROSPERO_SELF_MAGIC)
            self.assertEqual(receipts[0]["max_active_moe_slots"], 3968)


if __name__ == "__main__":
    unittest.main()
