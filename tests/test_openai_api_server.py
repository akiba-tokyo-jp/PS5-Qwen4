# SPDX-License-Identifier: MIT
"""Host tests for the PS5 OpenAI-compatible API server builder and namespace guard."""
from __future__ import annotations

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

NL = chr(10)

SYNTHETIC_CANDIDATE = NL.join([
    '#include "session.h"',
    "void write_fresh(const std::string & path) {",
    "    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);",
    "    if(report_write_mode==ReportWriteMode::direct) {",
    "    }",
    "}",
    "void check_self() {",
    '    if(!r||!r->completed||!r->Direct_flag_verified||!r->bytes||r->bytes!=binding.at("candidate_SELF_bytes")||',
    "        false) return;",
    '    if(sha!=binding.at("candidate_SELF_sha256"))throw std::runtime_error("Early SELF full SHA differs from current launch");',
    "}",
    "int main(int argc, char ** argv) {",
    "        const auto startup = qwen_app::read_startup(argc, argv);",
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
    "        qwen_app::require_model_free_checkpoint_report(read_completed_native_report(checkpoint_proof),checkpoint_proof);",
    "        qwen_app::require_resident_phase_VM(policy,read_completed_native_report(buffer_proof),true);",
    "        const auto worker_price=qwen_app::resident_worker_price(worker_proof,read_completed_native_report(worker_proof));",
    "        model = llama_model_load_from_splits(Expert_Q2_cpaths.data(),Expert_Q2_cpaths.size(),model_params);",
    "        context = llama_init_from_model(model, qwen_app::streaming_context_params(",
    "            true ? qwen_app::first_context_tokens : 4096, cache_bytes, prefill_tokens));",
    "    // Dedicated finite comparisons after the original model/context admission.",
    "    run_old_finite_campaign();",
    "}",
])


def find_host_clangxx() -> str | None:
    env_cc = os.environ.get("CXX")
    if env_cc and Path(env_cc).is_file():
        return env_cc
    found = shutil.which("clang++")
    if found:
        return found
    toolchain = Path.home() / "ps5-ai/toolchain/llvm-mingw-20261006-ucrt-x86_64/bin/clang++.exe"
    if toolchain.is_file():
        return str(toolchain)
    return None


class OpenAiApiServerBuilderTests(unittest.TestCase):
    def test_transform_candidate_entry_applies_all_production_safeguards(self) -> None:
        real_tail = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
        out_default = builder.transform_candidate_entry(SYNTHETIC_CANDIDATE, real_tail)
        self.assertIn('#define QWEN_API_ARM_NAME "qw1_qw3_ub256_wave64_gdn_conv_l2"', out_default)
        self.assertIn("std::uint32_t target_moe_slots = 3968u;", out_default)
        self.assertIn("ctx_params.moe_cache_size = expanded_cache_bytes;", out_default)
        self.assertIn("qwen_vk_prewarm_persistent_descriptors()", out_default)
        self.assertIn("qwen_api_opt::enable_single_submit_decode_tail();", out_default)
        self.assertIn('"vk_desc_cache"', out_default)
        self.assertIn('"gdn_wave64_fusion"', out_default)
        self.assertIn('"gdn_conv_silu_l2_dec1_dispatches"', out_default)
        self.assertIn('"gdn_conv_silu_l2_batch_dispatches"', out_default)
        self.assertIn('"decode_async_overlap"', out_default)
        self.assertIn("qwen_api_opt::DecodeAsyncGuard decode_async_guard;", out_default)
        self.assertIn("std::uint32_t configured_prefill_tokens = 256u;", out_default)
        self.assertIn("ctx_params.n_batch = std::max<std::uint32_t>(configured_prefill_tokens, 256u);", out_default)
        self.assertIn("ctx_params.n_ubatch = configured_prefill_tokens;", out_default)
        self.assertIn(
            "PrefixCacheHelper::set_engine_prefill_tokens(\n                *engine, std::max<std::uint32_t>(configured_prefill_tokens, 256u));",
            out_default,
        )
        self.assertIn(
            "qwen_p3_ssd_prefix_dir, qwen_p3_ssd_prefix_enabled, n_ctx_live, configured_prefill_tokens, false);",
            out_default,
        )
        self.assertIn('"topk_moe_f32"', out_default)
        self.assertIn('"rms_norm_f32"', out_default)
        self.assertIn('"rms_norm_mul_add_f32"', out_default)
        self.assertIn('"l2_norm_f32"', out_default)
        self.assertIn('"sum_rows_f32"', out_default)
        self.assertIn('"moe_prewarm"', out_default)
        self.assertIn('"ssd_enabled"', out_default)
        self.assertIn("on_server_idle", out_default)
        self.assertIn('"RADV_PS5_PROFILE_CACHE_ID"', out_default)
        self.assertIn('"MESA_DISK_CACHE_DATABASE_EXCLUSIVE"', out_default)
        self.assertIn('"shader_cache"', out_default)
        self.assertIn('"ps5_compute_shaders"', out_default)
        self.assertIn('"m2a_uma_sync"', out_default)
        self.assertIn('"m2b_fused_rank"', out_default)
        self.assertIn("qwen_reset_vk_serialized_flops_cap()", out_default)
        self.assertIn('"startup_timings"', out_default)
        self.assertNotIn("engine->set_stage_observer(observed_inference_stage)", out_default)
        self.assertIn("struct RequestGpuBoundary", out_default)
        self.assertIn("ctx_params.n_rs_seq = 0;", out_default)
        self.assertIn('"vk_prefill_pipeline"', out_default)
        self.assertIn('"ple_fusion"', out_default)
        self.assertIn('"direct_bundle_io"', out_default)
        self.assertIn("engine->set_gpu_boundaries(noop_gpu_boundary, noop_gpu_boundary,", out_default)
        self.assertIn("request_gpu_boundary.complete();", out_default)
        out = builder.transform_candidate_entry(SYNTHETIC_CANDIDATE, real_tail, arm_name="2_prefix_reuse")

        self.assertIn('#define QWEN_API_ARM_NAME "2_prefix_reuse"', out)
        self.assertIn('#include "openai_server.h"', out)
        self.assertIn('#include "qwen_api_optim.h"', out)
        self.assertNotIn("O_EXCL", out)
        self.assertIn("O_TRUNC", out)
        self.assertIn('startup.admission_report + ".driver.log"', out)
        self.assertIn('/app0/qwen-runtime/app.json', out)
        self.assertIn('find(".json")', out)
        self.assertEqual(out.count("std::ifstream app_cfg(cfg_arg);"), 2)
        self.assertNotIn('std::ifstream app_cfg("/app0/qwen-runtime/app.json")', out)
        self.assertIn("std::mutex runtime_status_mutex;", out)
        self.assertIn("StatusPublishGuard", out)
        self.assertIn('"turn_end_captures"', out)
        self.assertIn('"turn_end_hits"', out)
        self.assertIn('"slot_count_valid"', out)
        self.assertIn('"turn_slot_tokens"', out)
        self.assertIn("prefix_cache.capture_turn_end(*engine, generated_ids, n_ctx_live)", out)
        self.assertIn('openai_api_live_external_shader_integrity_bound', out)
        self.assertIn('v >= 256 && v <= 4096', out)
        self.assertNotIn('run_old_finite_campaign', out)
        self.assertIn('qwen_api::serve_openai_api(', out)

    def test_transform_candidate_entry_fails_closed_when_anchor_missing(self) -> None:
        broken = SYNTHETIC_CANDIDATE.replace("O_EXCL", "O_APPEND")
        with self.assertRaises(ValueError):
            builder.transform_candidate_entry(broken, "}")

    def test_rewrite_vfs_overlay_remaps_app_and_coexisting_p1_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app_inc = tmp_path / "repo_app"
            p1_dir = tmp_path / "p1"
            app_inc.mkdir()
            p1_dir.mkdir()
            (app_inc / "system_memory.h").write_text("// base", encoding="utf-8")
            (p1_dir / "system_memory.h").write_text("// p1 override", encoding="utf-8")
            (app_inc / "scheduler_slot_maps.h").write_text("// repo priority", encoding="utf-8")
            (p1_dir / "scheduler_slot_maps.h").write_text("// stale p1 copy", encoding="utf-8")
            (p1_dir / "only_p1.h").write_text("// p1 only", encoding="utf-8")

            vfs_in = {
                "version": 0,
                "roots": [
                    {
                        "type": "file",
                        "name": "C:/old/ws/PS5-Qwen-Flash-Next/native/app/device_buffer_budget.h",
                        "external-contents": str((p1_dir / "only_p1.h").resolve()),
                    },
                    {
                        "type": "file",
                        "name": "C:/old/ws/PS5-Qwen-Flash-Next/native/app/scheduler_slot_maps.h",
                        "external-contents": str((p1_dir / "scheduler_slot_maps.h").resolve()),
                    },
                ],
            }
            rewritten = builder.rewrite_vfs_overlay(vfs_in, app_inc, p1_dir)
            names = {entry["name"]: entry["external-contents"] for entry in rewritten["roots"]}
            prefix = app_inc.as_posix().rstrip("/")
            self.assertIn(f"{prefix}/device_buffer_budget.h", names)
            self.assertIn(f"{prefix}/system_memory.h", names)
            self.assertEqual(names[f"{prefix}/system_memory.h"], (p1_dir / "system_memory.h").resolve().as_posix())
            self.assertEqual(
                names[f"{prefix}/scheduler_slot_maps.h"],
                (app_inc / "scheduler_slot_maps.h").resolve().as_posix(),
            )
            self.assertNotIn(f"{prefix}/only_p1.h", names)

    def test_compile_and_link_command_rewrites(self) -> None:
        orig_cc = [
            "clang++.exe",
            "--target=x86_64-sie-ps5",
            "-ivfsoverlay",
            "D:/prov/old-vfs.json",
            "-MMD",
            "-MF",
            "out.d",
            "-IC:/old/PS5-Qwen-Flash-Next/native/app",
            "-c",
            "old_entry.cpp",
            "-o",
            "old_entry.o",
        ]
        cc = builder.build_compile_command(
            orig_cc,
            Path("D:/out/new_entry.cpp"),
            Path("D:/out/new_entry.o"),
            Path("D:/repo/native/app"),
            Path("D:/out/api_headers"),
            Path("D:/llama"),
            Path("D:/out/new-vfs.json"),
        )
        self.assertIn("-DQWEN_ALLOW_RELOCATED_CTIME=1", cc)
        self.assertNotIn("-MMD", cc)
        self.assertNotIn("-MF", cc)
        self.assertIn(str(Path("D:/out/new-vfs.json")), cc)
        self.assertIn(f"-I{Path('D:/repo/native/app')}", cc)

        orig_ld = [
            "ld.lld.exe",
            "--wrap=llama_process",
            "--wrap=llama_sampler_apply",
            "--wrap=llama_sampler_sample",
            "D:/old/cold-selector.o",
            "D:/old/P1-bd9fc70fe0a593d5-entry.o",
            "D:/old/7fc362a1e5482225-owner.o",
            "D:/old/722e9a8353869c8e-required-input-identities.o",
            "D:/old/58b802f609c8221b-capture.o",
            "D:/old/9ff5e9628df23bea-cache.o",
            "D:/old/P1-bd7f0537af692d66-model_graph.o",
            "D:/old/b427b2134d4e447a-libvulkan-cold-tables.a",
            "C:/missing/retained_lib.a",
            "-o",
            "D:/old/pie.elf",
        ]
        ld = builder.build_link_command(
            orig_ld,
            Path("D:/out/entry.o"),
            Path("D:/out/pie.elf"),
            {"C:/missing/retained_lib.a": "D:/retained/retained_lib.a"},
            owner_obj=Path("D:/out/owner.o"),
            identities_obj=Path("D:/out/ids.o"),
            capture_obj=Path("D:/out/capture.o"),
            cache_obj=Path("D:/out/cache.o"),
            model_graph_obj=Path("D:/out/model_graph.o"),
            driver_archive=Path("D:/out/libvulkan-cold-tables.selected.a"),
        )
        self.assertIn("--wrap=llama_process", ld)
        self.assertIn("--wrap=open", ld)
        self.assertIn("--wrap=close", ld)
        self.assertIn("--wrap=pread", ld)
        self.assertNotIn("--wrap=llama_sampler_apply", ld)
        self.assertNotIn("--wrap=llama_sampler_sample", ld)
        self.assertFalse(any("cold-selector.o" in item for item in ld))
        self.assertIn(str(Path("D:/out/entry.o")), ld)
        self.assertIn(str(Path("D:/out/owner.o")), ld)
        self.assertIn(str(Path("D:/out/ids.o")), ld)
        self.assertIn(str(Path("D:/out/capture.o")), ld)
        self.assertIn(str(Path("D:/out/cache.o")), ld)
        self.assertIn(str(Path("D:/out/model_graph.o")), ld)
        self.assertIn(str(Path("D:/out/libvulkan-cold-tables.selected.a")), ld)
        self.assertIn("D:/retained/retained_lib.a", ld)

        plat_cc = builder.build_native_platform_compile_command(
            [
                "clang.exe",
                "--target=x86_64-sie-ps5",
                "-MD",
                "-MQ",
                "target.o",
                "-MF",
                "target.d",
                "-Iold/PS5-Qwen-Flash-Next/native/driver",
                "-Iold/PS5_Mesa/src/amd/vulkan/winsys/ps5",
                "-c",
                "old_platform.c",
                "-o",
                "old_platform.o",
            ],
            Path("D:/repo/native/driver/radv_ps5_platform_native.c"),
            Path("D:/out/radv_ps5_platform_native.o"),
            Path("D:/repo/native/driver"),
            Path("D:/mesa"),
        )
        self.assertNotIn("-MD", plat_cc)
        self.assertNotIn("-MF", plat_cc)
        self.assertIn(f"-I{Path('D:/repo/native/driver')}", plat_cc)
        self.assertIn(f"-I{Path('D:/mesa/src/amd/vulkan/winsys/ps5')}", plat_cc)
        self.assertIn(str(Path("D:/out/radv_ps5_platform_native.o")), plat_cc)

    def test_transform_cache_all_hit_fastpath_and_fail_closed(self) -> None:
        synthetic_cache = NL.join([
            "        size_t advice = 0;",
            "        if (g.slru.adaptive) {",
            "            advice += 1;",
            "        }",
            "        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together",
            "        size_t bytes = 0;",
            "        bytes += 64;",
            "        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;",
            "        if(scheduler_slot_maps&&scheduler_slot_maps->publish(backend,unsigned(il),src,dst))return true;",
        ])
        out = builder.transform_cache_all_hit_fastpath(synthetic_cache)
        self.assertIn("if (!fills.empty()) {", out)
        self.assertIn("} // !fills.empty()", out)
        self.assertIn("try_skip_unchanged(backend,unsigned(il),src,dst)", out)
        with self.assertRaises(ValueError):
            builder.transform_cache_all_hit_fastpath(synthetic_cache.replace("size_t advice = 0;", "size_t bad = 0;"))

        synthetic_bundle_cache = NL.join([
            '#include "scheduler_slot_maps.h"',
            "            struct Group{Upload*upload;std::array<int,5>slots{};};",
            "            std::array<size_t,320>selected{};size_t chosen=0;",
            "            for(size_t i=0;i<fills.size();++i)if(qwen_app_Q2_bundle_index(unsigned(il),unsigned(fills[i].expert))>=0)selected[chosen++]=i;",
            "            std::sort(selected.begin(),selected.begin()+chosen,[&](size_t a,size_t b){return qwen_app_Q2_bundle_index(unsigned(il),unsigned(fills[a].expert))<qwen_app_Q2_bundle_index(unsigned(il),unsigned(fills[b].expert));});",
            "            for(size_t cursor=0;cursor<chosen;){",
            "                Group group{&upload,{}};std::array<unsigned,5>experts{};",
            "                const unsigned count=unsigned(std::min<size_t>(5,chosen-cursor));",
            "                for(unsigned j=0;j<count;++j){const auto i=selected[cursor+j];experts[j]=unsigned(fills[i].expert);group.slots[j]=fills[i].slot;}",
            "                const auto n=qwen_app_try_Q2_bundle_group(unsigned(il),experts.data(),count,&group,",
            "                    [](void*opaque,unsigned item,unsigned role,const void*source,std::size_t size){",
            '                        if(item>=5)throw std::runtime_error("Bundle group destination index is unowned");',
            "                        auto&group=*static_cast<Group*>(opaque);auto&u=*group.upload;u.slot=group.slots[item];if(role>2||u.slot<0||u.slot>=int(output_Q8_selected_slots))",
            '                            throw std::runtime_error("Bundle destination slot is unowned");',
            "                        auto*bank=u.banks[role];const auto offset=size_t(u.slot)*bank->nb[2]+u.residues[role];",
            "                        if(offset>ggml_nbytes(bank)||size>ggml_nbytes(bank)-offset)",
            '                            throw std::runtime_error("Bundle destination exceeds its owned bank");',
            "                        ggml_backend_tensor_set(bank,source,offset,size);",
            "",
            "                    });",
            '                if(!n||n>count)throw std::runtime_error("Bundle group completion count differs");',
            "                for(unsigned j=0;j<n;++j){delivered[selected[cursor+j]]=true;bytes+=1536000;}cursor+=n;",
            "            }",
        ])
        out_dio = builder.transform_cache_direct_bundle_io(synthetic_bundle_cache)
        self.assertIn('#include "direct_gpu_bundle_io.inc"', out_dio)
        self.assertIn("qwen_resolve_bundle_fd_and_offset(bidx, &pfd, &foff)", out_dio)
        self.assertIn("g_direct_bundle_pool.execute_batch", out_dio)
        with self.assertRaises(ValueError):
            builder.transform_cache_direct_bundle_io(synthetic_bundle_cache.replace("Group{", "Broken{"))

    def test_model_identity_namespace_default_and_relocated_ctime_modes(self) -> None:
        clangxx = find_host_clangxx()
        if not clangxx:
            self.skipTest("Host clang++ not available")

        env = os.environ.copy()
        clang_dir = str(Path(clangxx).parent)
        env["PATH"] = clang_dir + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            default_exe = tmp_path / "min_default.exe"
            r_def = subprocess.run(
                [
                    clangxx,
                    "-std=c++20",
                    f"-I{ROOT / 'native/app'}",
                    f"-I{ROOT / 'native/qwen_flash_next'}",
                    str(ROOT / "tests/model_identity_namespace.cpp"),
                    "-o",
                    str(default_exe),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_def.returncode, 0, r_def.stderr)
            run_def = subprocess.run([str(default_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(run_def.returncode, 0, run_def.stderr)

            reloc_cpp = tmp_path / "min_reloc.cpp"
            reloc_cpp.write_text(
                NL.join([
                    '#include "model_identity_namespace.h"',
                    "#include <stdexcept>",
                    "using namespace qwen_app;",
                    "int main() {",
                    "    const SourceIdentity dir{10, 100, 0040755, 1, 0, 0, 4096, 1700000000, 1700000000, 0};",
                    "    const SourceIdentity rec{10, 101, 0100644, 1, 0, 0, 8192, 1700000000, 1700000000, 0};",
                    "    auto m_dir = dir; auto m_rec = rec;",
                    "    m_dir[0] = m_rec[0] = 20;",
                    "    m_dir[8] += 500; m_dir[9] += 99;",
                    "    m_rec[8] += 500; m_rec[9] += 99;",
                    "    ModelIdentityNamespace ok(dir, m_dir, rec, m_rec, true);",
                    "    if (!ok.matches(m_rec, rec)) return 1;",
                    "    auto bad_size = m_rec; bad_size[6] += 1;",
                    "    if (ok.matches(bad_size, rec)) return 2;",
                    "    auto bad_mtime = m_rec; bad_mtime[7] += 1;",
                    "    if (ok.matches(bad_mtime, rec)) return 3;",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            reloc_exe = tmp_path / "min_reloc.exe"
            r_rel = subprocess.run(
                [
                    clangxx,
                    "-std=c++20",
                    "-DQWEN_ALLOW_RELOCATED_CTIME=1",
                    f"-I{ROOT / 'native/app'}",
                    f"-I{ROOT / 'native/qwen_flash_next'}",
                    str(reloc_cpp),
                    "-o",
                    str(reloc_exe),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_rel.returncode, 0, r_rel.stderr)
            run_rel = subprocess.run([str(reloc_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(run_rel.returncode, 0, f"rc={run_rel.returncode} stderr={run_rel.stderr}")

    def test_multislot_prefix_cache_host_contracts(self) -> None:
        clangxx = find_host_clangxx()
        if not clangxx:
            self.skipTest("Host clang++ not available")

        env = os.environ.copy()
        clang_dir = str(Path(clangxx).parent)
        env["PATH"] = clang_dir + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "llama.h").write_text(
                NL.join([
                    "#pragma once",
                    "#include <cstddef>",
                    "#include <cstdint>",
                    "using llama_token = int32_t;",
                    "using llama_pos = int32_t;",
                    "using llama_seq_id = int32_t;",
                    "using ggml_backend_buffer_type_t = void *;",
                    "constexpr llama_token LLAMA_TOKEN_NULL = -1;",
                    "constexpr uint32_t LLAMA_STATE_SEQ_FLAGS_NONE = 0;",
                    "struct llama_model {};",
                    "struct llama_context {};",
                    "struct llama_vocab {};",
                    "struct llama_sampler {};",
                    "struct llama_memory_i {};",
                    "using llama_memory_t = llama_memory_i *;",
                    "struct llama_token_data { llama_token id; float logit; float p; };",
                    "struct llama_model_params {};",
                    "struct llama_context_params {};",
                    "enum llama_process_type { LLAMA_PROCESS_TYPE_DECODE = 0 };",
                    "int32_t llama_tokenize(const llama_vocab *, const char *, int32_t, llama_token *, int32_t, bool, bool);",
                    "size_t llama_state_seq_get_size_ext(llama_context *, llama_seq_id, uint32_t);",
                    "size_t llama_state_seq_get_data_ext(llama_context *, uint8_t *, size_t, llama_seq_id, uint32_t);",
                    "size_t llama_state_seq_set_data_ext(llama_context *, const uint8_t *, size_t, llama_seq_id, uint32_t);",
                    "int32_t llama_vocab_n_tokens(const llama_vocab *);",
                    "llama_memory_t llama_get_memory(const llama_context *);",
                    "llama_pos llama_memory_seq_pos_min(llama_memory_t, llama_seq_id);",
                    "llama_pos llama_memory_seq_pos_max(llama_memory_t, llama_seq_id);",
                    "void llama_memory_clear(llama_memory_t, bool);",
                    "void llama_sampler_reset(llama_sampler *);",
                    "void llama_synchronize(llama_context *);",
                    "uint32_t llama_n_ctx(const llama_context *);",
                ]),
                encoding="utf-8",
            )
            (tmp_path / "llama-batch.h").write_text(
                NL.join([
                    "#pragma once",
                    '#include "llama.h"',
                    "#include <vector>",
                    "struct llama_batch_ext { std::vector<llama_token> tokens; };",
                    "bool llama_batch_ext_set_output_logits(llama_batch_ext *, int32_t, bool);",
                ]),
                encoding="utf-8",
            )
            probe_cpp = tmp_path / "multislot_probe.cpp"
            probe_cpp.write_text(
                NL.join([
                    "#define QWEN_API_OPTIM_NO_WRAP 1",
                    '#include "qwen_api_optim.h"',
                    "int32_t llama_tokenize(const llama_vocab *, const char *, int32_t, llama_token *, int32_t, bool, bool) { return 0; }",
                    "size_t llama_state_seq_get_size_ext(llama_context *, llama_seq_id, uint32_t) { return 0; }",
                    "size_t llama_state_seq_get_data_ext(llama_context *, uint8_t *, size_t, llama_seq_id, uint32_t) { return 0; }",
                    "size_t llama_state_seq_set_data_ext(llama_context *, const uint8_t *, size_t, llama_seq_id, uint32_t) { return 0; }",
                    "int32_t llama_vocab_n_tokens(const llama_vocab *) { return 16; }",
                    "llama_memory_t llama_get_memory(const llama_context *) { return nullptr; }",
                    "llama_pos llama_memory_seq_pos_min(llama_memory_t, llama_seq_id) { return -1; }",
                    "llama_pos llama_memory_seq_pos_max(llama_memory_t, llama_seq_id) { return -1; }",
                    "void llama_memory_clear(llama_memory_t, bool) {}",
                    "void llama_sampler_reset(llama_sampler *) {}",
                    "void llama_synchronize(llama_context *) {}",
                    "uint32_t llama_n_ctx(const llama_context *) { return 2048; }",
                    "int main() {",
                    "    static_assert(qwen_app::PrefixCacheHelper::kMaxSlots == 4);",
                    "    if (qwen_app::PrefixCacheHelper::is_kpool_aligned(0)) return 1;",
                    "    if (qwen_app::PrefixCacheHelper::is_kpool_aligned(33)) return 2;",
                    "    if (!qwen_app::PrefixCacheHelper::is_kpool_aligned(32)) return 3;",
                    "    qwen_api_opt::DirectBuffer small_buf;",
                    "    if (small_buf.ensure(0)) return 4;",
                    "    if (!small_buf.ensure(1024)) return 5;",
                    "    if (small_buf.capacity() != (2u << 20)) return 6;",
                    "    qwen_api_opt::DirectBuffer large_buf;",
                    "    if (!large_buf.ensure(65u << 20)) return 7;",
                    "    if (large_buf.capacity() != (176u << 20)) return 8;",
                    "    qwen_api_opt::DirectBuffer capped_buf;",
                    "    capped_buf.set_large_sizing(124u << 20);",
                    "    if (capped_buf.ensure(125u << 20)) return 14;",
                    "    qwen_app::PrefixCacheHelper cache;",
                    "    if (cache.slots_[0].state_buf.large_floor() != (152u << 20)) return 15;",
                    "    if (cache.slots_[1].state_buf.large_floor() != (112u << 20)) return 16;",
                    "    if (cache.slots_[2].state_buf.large_floor() != (92u << 20)) return 17;",
                    "    if (cache.slots_[3].state_buf.large_floor() != (80u << 20)) return 18;",
                    "    cache.slots_[0].valid = true; cache.slots_[0].kind = 1; cache.slots_[0].last_used = 10; cache.slots_[0].tokens = {1, 2, 3, 4};",
                    "    cache.slots_[1].valid = true; cache.slots_[1].kind = 1; cache.slots_[1].last_used = 25; cache.slots_[1].tokens = {1, 2, 3, 4, 5, 6, 7, 8};",
                    "    cache.slots_[2].valid = true; cache.slots_[2].kind = 3; cache.slots_[2].last_used = 30; cache.slots_[2].tokens.resize(40, 7);",
                    "    cache.active_full_idx_ = 1; cache.active_turn_idx_ = 2;",
                    "    if (cache.valid_slot_count() != 3) return 9;",
                    "    if (cache.latest_slot_tokens_of_kind(1) != 8) return 10;",
                    "    if (cache.latest_slot_tokens_of_kind(3) != 40) return 11;",
                    "    cache.slots_[2].invalidate();",
                    "    if (cache.slots_[2].valid || cache.slots_[2].kind != 0 || cache.slots_[2].canonical_32) return 12;",
                    "    // Verify inline logits and canonical-preserving donor-to-smaller-victim relocation.",
                    "    cache.clear();",
                    "    auto & donor = cache.slots_[0];",
                    "    auto & victim = cache.slots_[3];",
                    "    if (!donor.state_buf.ensure(4096u, 0)) return 19;",
                    "    donor.valid = true; donor.kind = 2; donor.canonical_32 = true; donor.ssd_persisted = true;",
                    "    donor.last_used = 77; donor.min_pos = 0; donor.max_pos = 31; donor.tokens = {11, 22, 33, 44};",
                    "    donor.state_size = 1000u; donor.logits_offset = 1024u; donor.logits_count = 4u; donor.has_logits = true;",
                    "    std::memset(donor.state_buf.data(), 0x5a, donor.state_size);",
                    "    auto * dlg = reinterpret_cast<float *>(donor.logits_data());",
                    "    dlg[0] = 1.5f; dlg[1] = -2.0f; dlg[2] = 3.25f; dlg[3] = 4.75f;",
                    "    if (!donor.has_inline_logits() || donor.total_used_bytes() != 1040u) return 20;",
                    "    if (!qwen_app::PrefixCacheHelper::relocate_slot_contents(donor, victim)) return 21;",
                    "    if (donor.valid || !victim.valid || !victim.canonical_32 || !victim.ssd_persisted || victim.last_used != 77) return 22;",
                    "    if (!victim.has_inline_logits() || victim.total_used_bytes() != 1040u || victim.tokens.size() != 4) return 23;",
                    "    const auto * vlg = reinterpret_cast<const float *>(victim.logits_data());",
                    "    if (vlg[0] != 1.5f || vlg[3] != 4.75f || victim.state_buf.data()[999] != 0x5a) return 24;",
                    "    cache.clear();",
                    "    if (cache.valid_slot_count() != 0 || cache.active_full_idx_ != -1 || cache.active_turn_idx_ != -1) return 13;",
                    "    // Verify NgramModDrafter 3/4-gram Prompt Lookup Decoding + conflict-poisoning + MTP shortlist mask popcount.",
                    "    std::uint32_t pop = 0u;",
                    "    for (std::uint32_t w : qwen_api_opt::kQwen4MtpBaseVocabMask) pop += static_cast<std::uint32_t>(__builtin_popcount(w));",
                    "    if (pop != qwen_api_opt::kQwen4MtpBaseActiveCount || pop != 148299u) return 25;",
                    "    qwen_api_opt::NgramModDrafter pld;",
                    "    pld.configure_think_tokens(9001, 9002);",
                    "    const llama_token prompt_seq[] = { 101, 202, 303, 404, 505, 606, 777, 101, 202, 303 };",
                    "    pld.seed(prompt_seq, 10u, 16u);",
                    "    llama_token ext[2]{ -1, -1 };",
                    "    // Unambiguous 3-gram [101,202,303] -> 404 consensus with MTP1 d_1=404 extends via 4-gram [101,202,303,404] -> 505, 606.",
                    "    if (pld.draft_extensions(404, 3.3f, 2u, ext) != 2u || ext[0] != 505 || ext[1] != 606) return 26;",
                    "    // Ambiguous continuation poisons [101,202,303].",
                    "    pld.on_emitted(999);",
                    "    pld.on_emitted(101); pld.on_emitted(202); pld.on_emitted(303);",
                    "    if (pld.draft_extensions(404, 4.0f, 2u, ext) != 0u) return 27;",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_exe = tmp_path / "multislot_probe.exe"
            r_cc = subprocess.run(
                [
                    clangxx,
                    "-std=c++20",
                    f"-I{tmp_path}",
                    f"-I{ROOT / 'native/app'}",
                    f"-I{ROOT / 'native/qwen_flash_next'}",
                    str(probe_cpp),
                    "-o",
                    str(probe_exe),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)
            r_run = subprocess.run([str(probe_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run.returncode, 0, f"rc={r_run.returncode} stderr={r_run.stderr}")

    def test_all_hit_layer_fastpath_host_contracts(self) -> None:
        clangxx = find_host_clangxx()
        if not clangxx:
            self.skipTest("Host clang++ not available")

        env = os.environ.copy()
        clang_dir = str(Path(clangxx).parent)
        env["PATH"] = clang_dir + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "ggml.h").write_text(
                NL.join([
                    "#pragma once",
                    "#include <cstddef>",
                    "#include <cstdint>",
                    "enum ggml_type { GGML_TYPE_F32 = 0, GGML_TYPE_I32 = 1 };",
                    "enum ggml_op { GGML_OP_NONE = 0, GGML_OP_RESHAPE = 1 };",
                    "enum ggml_status { GGML_STATUS_SUCCESS = 0, GGML_STATUS_FAILED = 1 };",
                    "struct ggml_context { int dummy; };",
                    "using ggml_backend_t = void *;",
                    "using ggml_backend_buffer_t = void *;",
                    "struct ggml_tensor {",
                    "    ggml_type type = GGML_TYPE_I32;",
                    "    ggml_op op = GGML_OP_NONE;",
                    "    int64_t ne[4]{512, 1, 1, 1};",
                    "    ggml_tensor * src[2]{nullptr, nullptr};",
                    "    ggml_tensor * view_src = nullptr;",
                    "    size_t view_offs = 0;",
                    "    ggml_backend_buffer_t buffer = nullptr;",
                    "    void * data = nullptr;",
                    "    const char * name = \"\";",
                    "};",
                    "struct ggml_init_params { size_t mem_size; void * mem_buffer; bool no_alloc; };",
                    "inline size_t ggml_tensor_overhead() { return sizeof(ggml_tensor); }",
                    "inline int64_t ggml_nelements(const ggml_tensor * t) { return t->ne[0]*t->ne[1]*t->ne[2]*t->ne[3]; }",
                    "inline bool ggml_is_contiguous(const ggml_tensor *) { return true; }",
                    "inline const char * ggml_get_name(const ggml_tensor * t) { return t->name; }",
                    "ggml_context * ggml_init(ggml_init_params);",
                    "void ggml_free(ggml_context *);",
                    "ggml_tensor * ggml_new_tensor_1d(ggml_context *, ggml_type, int64_t);",
                    "ggml_tensor * ggml_view_1d(ggml_context *, ggml_tensor *, int64_t, size_t);",
                ]),
                encoding="utf-8",
            )
            (tmp_path / "ggml-backend.h").write_text(
                NL.join([
                    "#pragma once",
                    '#include "ggml.h"',
                    "ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(ggml_context *, ggml_backend_t);",
                    "size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t);",
                    "void ggml_backend_buffer_free(ggml_backend_buffer_t);",
                    "const char * ggml_backend_name(ggml_backend_t);",
                    "void ggml_backend_synchronize(ggml_backend_t);",
                    "void ggml_backend_tensor_set(ggml_tensor *, const void *, size_t, size_t);",
                    "void ggml_backend_tensor_set_async(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t);",
                    "void ggml_backend_tensor_get(const ggml_tensor *, void *, size_t, size_t);",
                    "ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t, ggml_tensor *, void *);",
                ]),
                encoding="utf-8",
            )
            (tmp_path / "ggml-alloc.h").write_text("#pragma once\n", encoding="utf-8")
            probe_cpp = tmp_path / "stage2b_probe.cpp"
            probe_cpp.write_text(
                NL.join([
                    '#include "scheduler_slot_maps.h"',
                    '#include "completed_expert_routes.h"',
                    "#include <cstring>",
                    "#include <vector>",
                    "static std::vector<uint8_t> g_dev(8192, 0);",
                    "static std::vector<ggml_tensor *> g_tensors;",
                    "static unsigned g_async_sets = 0, g_sync_sets = 0, g_backend_syncs = 0, g_real_gets = 0, g_real_syncs = 0;",
                    "ggml_context * ggml_init(ggml_init_params) { return new ggml_context{1}; }",
                    "void ggml_free(ggml_context * c) { for (auto * t : g_tensors) delete t; g_tensors.clear(); delete c; }",
                    "ggml_tensor * ggml_new_tensor_1d(ggml_context *, ggml_type tp, int64_t n) {",
                    "    auto * t = new ggml_tensor(); t->type = tp; t->ne[0] = n; g_tensors.push_back(t); return t;",
                    "}",
                    "ggml_tensor * ggml_view_1d(ggml_context *, ggml_tensor * base, int64_t n, size_t offs) {",
                    "    auto * t = new ggml_tensor(); t->type = base->type; t->ne[0] = n; t->view_src = base; t->view_offs = offs;",
                    "    t->data = g_dev.data() + offs; g_tensors.push_back(t); return t;",
                    "}",
                    "ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(ggml_context *, ggml_backend_t) {",
                    "    if (!g_tensors.empty()) { g_tensors[0]->data = g_dev.data(); g_tensors[0]->buffer = g_dev.data(); }",
                    "    for (size_t i = 1; i < g_tensors.size(); ++i) { g_tensors[i]->buffer = g_dev.data(); g_tensors[i]->data = g_dev.data() + g_tensors[i]->view_offs; }",
                    "    return g_dev.data();",
                    "}",
                    "size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t) { return g_dev.size(); }",
                    "void ggml_backend_buffer_free(ggml_backend_buffer_t) {}",
                    "const char * ggml_backend_name(ggml_backend_t) { return \"MockCPU\"; }",
                    "void ggml_backend_synchronize(ggml_backend_t) { ++g_backend_syncs; }",
                    "void ggml_backend_tensor_set(ggml_tensor * t, const void * src, size_t offs, size_t n) { ++g_sync_sets; std::memcpy((uint8_t *)t->data + offs, src, n); }",
                    "void ggml_backend_tensor_set_async(ggml_backend_t, ggml_tensor * t, const void * src, size_t offs, size_t n) { ++g_async_sets; std::memcpy((uint8_t *)t->data + offs, src, n); }",
                    "void ggml_backend_tensor_get(const ggml_tensor * t, void * dst, size_t offs, size_t n) { std::memcpy(dst, (const uint8_t *)t->data + offs, n); }",
                    "ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t b, ggml_tensor * t, void * addr) { t->buffer = b; t->data = addr; return GGML_STATUS_SUCCESS; }",
                    'extern "C" void __real_ggml_backend_tensor_get_async(ggml_backend_t, const ggml_tensor *, void *, size_t, size_t) { ++g_real_gets; }',
                    'extern "C" void __real_ggml_backend_synchronize(ggml_backend_t) { ++g_real_syncs; }',
                    'extern "C" void __wrap_ggml_backend_tensor_get_async(ggml_backend_t, const ggml_tensor *, void *, size_t, size_t);',
                    'extern "C" void __wrap_ggml_backend_synchronize(ggml_backend_t);',
                    "int main() {",
                    "    int dummy_backend = 1;",
                    "    std::array<int32_t, 512> host_map{}; host_map.fill(-1); host_map[3] = 12;",
                    "    ggml_tensor src{}, dst{}; src.data = host_map.data();",
                    "    qwen_app::scheduler_slot_map_reuse.store(true);",
                    "    qwen_app::SchedulerSlotMaps maps(&dummy_backend, {&src}, 3712);",
                    "    if (g_sync_sets != 1 || g_async_sets != 0) return 1;",
                    "    if (!maps.bind_before_allocation(&dummy_backend, &src, &dst, 0)) return 1;",
                    "    if (maps.try_skip_unchanged(&dummy_backend, 0, &src, &dst)) return 2;",
                    "    if (!maps.publish(&dummy_backend, 0, &src, &dst) || g_async_sets != 0 || g_backend_syncs != 1 || g_sync_sets != 2) return 3;",
                    "    const auto reused_before = qwen_app::scheduler_slot_map_counts[2];",
                    "    if (!maps.try_skip_unchanged(&dummy_backend, 0, &src, &dst) || g_sync_sets != 2) return 4;",
                    "    if (qwen_app::scheduler_slot_map_counts[2] != reused_before + 1) return 5;",
                    "    maps.verify_completed();",
                    "    if (qwen_completed_routes_is_active()) return 10;",
                    "    int32_t ids[10]{0,1,2,3,4,5,6,7,8,9};",
                    "    ggml_tensor topk_base{}, topk{}; topk_base.ne[0]=10; topk_base.ne[1]=1;",
                    "    topk.op = GGML_OP_RESHAPE; topk.ne[0]=10; topk.src[0]=&topk_base; topk.name=\"ffn_moe_topk-0 (reshaped)\";",
                    "    __wrap_ggml_backend_tensor_get_async(&dummy_backend, &topk, ids, 0, sizeof(ids));",
                    "    __wrap_ggml_backend_synchronize(&dummy_backend);",
                    "    if (g_real_gets != 1 || g_real_syncs != 1 || qwen_app::completed_expert_routes_pending()) return 6;",
                    "    qwen_app::begin_completed_expert_routes();",
                    "    if (!qwen_completed_routes_is_active()) return 11;",
                    "    __wrap_ggml_backend_tensor_get_async(&dummy_backend, &topk, ids, 0, sizeof(ids));",
                    "    if (!qwen_app::completed_expert_routes_pending()) return 7;",
                    "    __wrap_ggml_backend_synchronize(&dummy_backend);",
                    "    if (qwen_app::completed_expert_routes_pending()) return 8;",
                    "    qwen_app::quarantine_completed_expert_routes();",
                    "    if (qwen_completed_routes_is_active()) return 12;",
                    "    __wrap_ggml_backend_tensor_get_async(&dummy_backend, &topk, ids, 0, sizeof(ids));",
                    "    if (g_real_gets != 3) return 9;",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_exe = tmp_path / "stage2b_probe.exe"
            r_cc = subprocess.run(
                [
                    clangxx,
                    "-std=c++20",
                    f"-I{tmp_path}",
                    f"-I{ROOT / 'native/app'}",
                    str(probe_cpp),
                    str(ROOT / "native/app/completed_expert_routes.cpp"),
                    "-o",
                    str(probe_exe),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)
            r_run = subprocess.run([str(probe_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run.returncode, 0, f"rc={r_run.returncode} stderr={r_run.stderr}")

    def test_request_gpu_boundary_complete_and_idempotent_retain_on_exception(self) -> None:
        clangxx = find_host_clangxx()
        if not clangxx:
            self.skipTest("Host clang++ not available")

        tail_src = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
        start = tail_src.index("struct RequestGpuBoundary {")
        end = tail_src.index("} request_gpu_boundary;", start) + len("}")
        boundary_struct = tail_src[start:end] + ";"

        env = os.environ.copy()
        clang_dir = str(Path(clangxx).parent)
        env["PATH"] = clang_dir + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probe_cpp = tmp_path / "req_boundary_probe.cpp"
            probe_cpp.write_text(
                NL.join([
                    '#include "driver_lifecycle.h"',
                    "#include <memory>",
                    "#include <stdexcept>",
                    "static int g_retire_calls = 0, g_ops_retains = 0, g_checkpoints = 0, g_waits = 0;",
                    "static int g_begin_entries = 0, g_complete_entries = 0, g_retain_entries = 0;",
                    "static std::uint64_t g_epoch = 0;",
                    "static std::unique_ptr<qwen_app::DriverLifecycle> g_drv;",
                    "static int op_open_log(const char *) { return 0; }",
                    "static std::int32_t fake_agc(std::uint32_t) { return 0; }",
                    "static bool op_platform_init() { return g_drv->initialize_agc(8, fake_agc) == 0; }",
                    "static int op_prepare() { return 0; }",
                    "static int op_owner_ready() { return 1; }",
                    "static void op_snapshot(ps5_ai_arena_stats * s) { *s = {}; }",
                    "static int op_kick_snapshot(ps5_ai_arena_kick_stats * k) {",
                    "    *k = {}; k->initialized = 1; k->thread_started = 1; k->log_healthy = 1;",
                    "    k->requested_epoch = g_epoch; k->completed_epoch = g_epoch; return 0;",
                    "}",
                    "static int op_retire_quiet(std::uint64_t) { ++g_retire_calls; return 1; }",
                    "static bool op_checkpoint() { ++g_checkpoints; return true; }",
                    "static void op_retain() { ++g_ops_retains; }",
                    "static int op_wait_idle(std::uintptr_t) { ++g_waits; return 0; }",
                    "static void op_stage(const char *) {}",
                    "static void reset_ready_driver() {",
                    "    g_retire_calls = g_ops_retains = g_checkpoints = g_waits = 0;",
                    "    g_begin_entries = g_complete_entries = g_retain_entries = 0;",
                    "    g_epoch = 0;",
                    "    g_drv = std::make_unique<qwen_app::DriverLifecycle>(qwen_app::DriverOperations{",
                    "        op_open_log, op_platform_init, op_prepare, op_owner_ready, op_snapshot,",
                    "        op_kick_snapshot, op_retire_quiet, op_checkpoint, op_retain, op_wait_idle, op_stage});",
                    "    g_drv->initialize(\"test.driver.log\");",
                    "    g_drv->begin_work(); g_drv->register_device(0x1234u); g_drv->complete_work();",
                    "    g_checkpoints = 0; g_waits = 0;",
                    "}",
                    "static void qwen_native_driver_begin() { ++g_begin_entries; g_drv->begin_work(); }",
                    "static void qwen_native_driver_complete() { ++g_complete_entries; g_drv->complete_work(); }",
                    "static void qwen_native_driver_retain() noexcept { ++g_retain_entries; g_drv->retain_fault(); }",
                    boundary_struct,
                    "int main() {",
                    "    // Case 1: normal multi-batch request completes once and never triggers retain.",
                    "    reset_ready_driver();",
                    "    {",
                    "        RequestGpuBoundary b;",
                    "        g_drv->before_submit(); ++g_epoch; g_drv->after_submit();",
                    "        g_drv->before_submit(); ++g_epoch; g_drv->after_submit();",
                    "        b.complete();",
                    "    }",
                    "    if (g_begin_entries != 1 || g_complete_entries != 1 || g_retain_entries != 0 ||",
                    "        g_ops_retains != 0 || g_retire_calls != 1 || g_checkpoints != 1 || g_waits != 1 || g_drv->faulted()) return 1;",
                    "    // Case 2: direct exception without inner retain — ~RequestGpuBoundary() itself must trigger retain.",
                    "    reset_ready_driver();",
                    "    try {",
                    "        RequestGpuBoundary b;",
                    "        g_drv->before_submit(); ++g_epoch; g_drv->after_submit();",
                    "        throw std::runtime_error(\"direct_boom\");",
                    "    } catch (const std::runtime_error &) {}",
                    "    if (g_begin_entries != 1 || g_complete_entries != 0 || g_retain_entries != 1 ||",
                    "        g_ops_retains != 1 || !g_drv->faulted()) return 2;",
                    "    // Case 3: inner ScopedGpuBoundary retain + outer ~RequestGpuBoundary() — 2 raw entries, 1 underlying ops.retain.",
                    "    reset_ready_driver();",
                    "    try {",
                    "        RequestGpuBoundary b;",
                    "        qwen_native_driver_retain();",
                    "        throw std::runtime_error(\"nested_boom\");",
                    "    } catch (const std::runtime_error &) {}",
                    "    if (g_begin_entries != 1 || g_complete_entries != 0 || g_retain_entries != 2 ||",
                    "        g_ops_retains != 1 || !g_drv->faulted()) return 3;",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_exe = tmp_path / "req_boundary_probe.exe"
            r_cc = subprocess.run(
                [
                    clangxx,
                    "-std=c++20",
                    f"-I{ROOT / 'native/app'}",
                    str(probe_cpp),
                    str(ROOT / "native/app/driver_lifecycle.cpp"),
                    "-o",
                    str(probe_exe),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)
            r_run = subprocess.run([str(probe_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run.returncode, 0, f"rc={r_run.returncode} stderr={r_run.stderr}")

    def test_vk_prefill_pipeline_canary_binding_and_raii_prefill_guard(self) -> None:
        clangxx = find_host_clangxx()
        if not clangxx:
            self.skipTest("Host clang++ not available")

        optim_src = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        pg_start = optim_src.index("inline std::atomic<bool> in_prefill{false};")
        pg_end = optim_src.index("inline std::uint64_t query_available_direct_bytes()", pg_start)
        pg_code = optim_src[pg_start:pg_end]

        env = os.environ.copy()
        clang_dir = str(Path(clangxx).parent)
        env["PATH"] = clang_dir + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probe_cpp = tmp_path / "vk_prefill_probe.cpp"
            probe_cpp.write_text(
                NL.join([
                    '#include "vk_prefill_pipeline.h"',
                    "#include <cstring>",
                    "#include <stdexcept>",
                    "namespace qwen_api_opt {",
                    pg_code,
                    "}",
                    "int main() {",
                    "    alignas(16) std::uint8_t fake_vk_dev[0x500]{};",
                    "    alignas(16) std::uint8_t fake_ctx[0x40]{};",
                    "    alignas(16) std::uint8_t fake_backend[0x100]{};",
                    "    void * p_dev = fake_vk_dev;",
                    "    void * p_ctx = fake_ctx;",
                    "    std::memcpy(fake_ctx + 0x18, &p_dev, sizeof(p_dev));",
                    "    std::memcpy(fake_backend + 0x90, &p_ctx, sizeof(p_ctx));",
                    "    std::uint64_t bad_suballoc = 1024ULL;",
                    "    std::uint32_t max_nodes = 1u;",
                    "    fake_vk_dev[0x448] = 1u;",
                    "    std::memcpy(fake_vk_dev + 0x390, &bad_suballoc, sizeof(bad_suballoc));",
                    "    std::memcpy(fake_vk_dev + 0x3f4, &max_nodes, sizeof(max_nodes));",
                    "    // 1. Suballocation-size canary mismatch must refuse binding.",
                    "    qwen_app::try_bind_vk_serialize_flag(fake_backend);",
                    "    if (qwen_app::g_vk_serialize_submissions_ptr.load() != nullptr) return 1;",
                    "    // 2. max_nodes_per_submit canary mismatch must refuse binding.",
                    "    std::uint64_t ok_suballoc = 2147483648ULL;",
                    "    std::uint32_t bad_nodes = 256u;",
                    "    std::memcpy(fake_vk_dev + 0x390, &ok_suballoc, sizeof(ok_suballoc));",
                    "    std::memcpy(fake_vk_dev + 0x3f4, &bad_nodes, sizeof(bad_nodes));",
                    "    qwen_app::try_bind_vk_serialize_flag(fake_backend);",
                    "    if (qwen_app::g_vk_serialize_submissions_ptr.load() != nullptr) return 2;",
                    "    // 2b. Third canary (serialize_submissions == 0) and null/misaligned pointers must refuse binding.",
                    "    std::memcpy(fake_vk_dev + 0x3f4, &max_nodes, sizeof(max_nodes));",
                    "    fake_vk_dev[0x448] = 0u;",
                    "    qwen_app::try_bind_vk_serialize_flag(fake_backend);",
                    "    if (qwen_app::g_vk_serialize_submissions_ptr.load() != nullptr) return 8;",
                    "    fake_vk_dev[0x448] = 1u;",
                    "    void * misaligned_dev = fake_vk_dev + 1;",
                    "    std::memcpy(fake_ctx + 0x18, &misaligned_dev, sizeof(misaligned_dev));",
                    "    qwen_app::try_bind_vk_serialize_flag(fake_backend);",
                    "    if (qwen_app::g_vk_serialize_submissions_ptr.load() != nullptr) return 9;",
                    "    void * null_ctx = nullptr;",
                    "    std::memcpy(fake_backend + 0x90, &null_ctx, sizeof(null_ctx));",
                    "    qwen_app::try_bind_vk_serialize_flag(fake_backend);",
                    "    if (qwen_app::g_vk_serialize_submissions_ptr.load() != nullptr) return 10;",
                    "    std::memcpy(fake_ctx + 0x18, &p_dev, sizeof(p_dev));",
                    "    std::memcpy(fake_backend + 0x90, &p_ctx, sizeof(p_ctx));",
                    "    // 3. Exact three-canary match binds flag.",
                    "    qwen_app::try_bind_vk_serialize_flag(fake_backend);",
                    "    if (qwen_app::g_vk_serialize_submissions_ptr.load() != fake_vk_dev + 0x448) return 3;",
                    "    // 4. Small batch (<4 tokens) keeps serialize_submissions == 1.",
                    "    { qwen_api_opt::PrefillGuard pg(2); if (fake_vk_dev[0x448] != 1u || !qwen_api_opt::in_prefill.load()) return 4; }",
                    "    if (qwen_api_opt::in_prefill.load() || qwen_app::g_vk_prefill_pipelined_batches.load() != 0) return 5;",
                    "    // 5. Multi-token batch (>=4) toggles to 0 and restores 1 even on exception unwinding.",
                    "    try {",
                    "        qwen_api_opt::PrefillGuard pg(32);",
                    "        if (fake_vk_dev[0x448] != 0u || !qwen_api_opt::in_prefill.load()) return 6;",
                    "        throw std::runtime_error(\"prefill_err\");",
                    "    } catch (const std::runtime_error &) {}",
                    "    if (fake_vk_dev[0x448] != 1u || qwen_api_opt::in_prefill.load() || qwen_app::g_vk_prefill_pipelined_batches.load() != 1) return 7;",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_exe = tmp_path / "vk_prefill_probe.exe"
            r_cc = subprocess.run(
                [clangxx, "-std=c++20", f"-I{ROOT / 'native/app'}", str(probe_cpp), "-o", str(probe_exe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)
            r_run = subprocess.run([str(probe_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run.returncode, 0, f"rc={r_run.returncode} stderr={r_run.stderr}")

    def test_direct_gpu_bundle_io_host_contracts(self) -> None:
        clangxx = find_host_clangxx()
        if not clangxx:
            self.skipTest("Host clang++ not available")

        env = os.environ.copy()
        clang_dir = str(Path(clangxx).parent)
        env["PATH"] = clang_dir + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probe_cpp = tmp_path / "direct_bundle_io_probe.cpp"
            probe_cpp.write_text(
                NL.join([
                    "#include <cstddef>",
                    "#include <cstdint>",
                    "#include <cstring>",
                    "#include <memory>",
                    "#include <vector>",
                    "struct ggml_backend_buffer;",
                    "struct ggml_tensor {",
                    "    ggml_tensor * view_src = nullptr;",
                    "    std::size_t view_offs = 0;",
                    "    ggml_backend_buffer * buffer = nullptr;",
                    "    void * data = nullptr;",
                    "    std::size_t nbytes = 0;",
                    "};",
                    "static const char * g_mock_buf_name = \"Vulkan0\";",
                    "static bool g_tamper_canary = false;",
                    "static std::uint8_t * g_backing_mem = nullptr;",
                    "const char * ggml_backend_buffer_name(ggml_backend_buffer *) { return g_mock_buf_name; }",
                    "std::size_t ggml_nbytes(const ggml_tensor * t) { return t->nbytes; }",
                    "void ggml_backend_tensor_get(const ggml_tensor * t, void * dst, std::size_t off, std::size_t sz) {",
                    "    const auto t_off = reinterpret_cast<std::uintptr_t>(t->data) - 0x1000u;",
                    "    std::memcpy(dst, g_backing_mem + t_off + off, sz);",
                    "}",
                    "void ggml_backend_tensor_set(ggml_tensor * t, const void * src, std::size_t off, std::size_t sz) {",
                    "    const auto t_off = reinterpret_cast<std::uintptr_t>(t->data) - 0x1000u;",
                    "    std::memcpy(g_backing_mem + t_off + off, src, sz);",
                    "    if (g_tamper_canary && *static_cast<const std::uint8_t *>(src) != 0x42u) g_backing_mem[t_off + off] ^= 0xffu;",
                    "}",
                    '#include "direct_gpu_bundle_io.inc"',
                    "static int g_next_fake_fd = 10;",
                    "static bool g_reject_preadv = false;",
                    "extern \"C\" int __real_open(const char *, int, ...) { return g_next_fake_fd++; }",
                    "extern \"C\" int __real_close(int) { return 0; }",
                    "extern \"C\" ssize_t __real_pread(int fd, void * buf, std::size_t nbyte, qwen_io_off_t offset) {",
                    "    auto * dst = static_cast<std::uint8_t *>(buf);",
                    "    const std::uint8_t tag = static_cast<std::uint8_t>((fd & 0x0f) ^ ((offset / 1540096) & 0xff));",
                    "    std::memset(dst, tag, nbyte);",
                    "    return static_cast<ssize_t>(nbyte);",
                    "}",
                    "#if !defined(__unix__) && !defined(__APPLE__)",
                    "extern \"C\" ssize_t qwen_host_preadv(int fd, const struct iovec * iov, int iovcnt, qwen_io_off_t offset) {",
                    "    if (g_reject_preadv) { errno = EINVAL; return -1; }",
                    "    ssize_t total = 0;",
                    "    for (int i = 0; i < iovcnt; ++i) {",
                    "        const std::uint8_t tag = static_cast<std::uint8_t>(((fd + i) & 0xff) ^ ((offset / 1540096) & 0xff));",
                    "        std::memset(iov[i].iov_base, tag, iov[i].iov_len);",
                    "        total += static_cast<ssize_t>(iov[i].iov_len);",
                    "    }",
                    "    return total;",
                    "}",
                    "#endif",
                    "int main() {",
                    "    // 1. First O_DIRECT open is retained across temporary second open + close.",
                    "    const int fd0_a = __wrap_open(\"/app0/qwen-full-bundles-abc/part-000.bin\", O_DIRECT);",
                    "    const int fd0_b = __wrap_open(\"/app0/qwen-full-bundles-abc/part-000.bin\", O_DIRECT);",
                    "    __wrap_close(fd0_b);",
                    "    std::vector<std::uint8_t> win_alloc((8u << 20) + 16384u, 0);",
                    "    auto * shared_win = reinterpret_cast<std::uint8_t *>((reinterpret_cast<std::uintptr_t>(win_alloc.data()) + 16383u) & ~std::uintptr_t(16383u));",
                    "    __wrap_pread(fd0_a, shared_win, 16384u, 0);",
                    "    QwenDirectBundleIoStats st{};",
                    "    qwen_direct_bundle_io_stats(&st);",
                    "    if (st.captured_fds != 1u || !st.has_shared_window) return 1;",
                    "    // 2. Bank canary validation: non-Vulkan, missing HostVisible, and tampered canary must fail closed.",
                    "    std::vector<std::uint8_t> backing(32u << 20, 0x42u);",
                    "    g_backing_mem = backing.data();",
                    "    auto dev_buf = std::make_shared<VkBufferStructPrefixMirror>();",
                    "    dev_buf->memory_property_flags = 0x7u;",
                    "    dev_buf->ptr = backing.data();",
                    "    dev_buf->size = backing.size();",
                    "    VkBufferContextPrefixMirror vk_bctx{{}, dev_buf};",
                    "    GgmlBackendBufferPrefixMirror raw_buf{};",
                    "    raw_buf.context = &vk_bctx;",
                    "    raw_buf.size = backing.size();",
                    "    ggml_tensor bank{};",
                    "    bank.buffer = reinterpret_cast<ggml_backend_buffer *>(&raw_buf);",
                    "    bank.data = reinterpret_cast<void *>(static_cast<std::uintptr_t>(0x1000u + 4096u));",
                    "    bank.nbytes = 24u << 20;",
                    "    g_mock_buf_name = \"CPU\";",
                    "    if (resolve_vk_direct_bank_base(&bank, nullptr) != nullptr) return 2;",
                    "    g_mock_buf_name = \"Vulkan0\";",
                    "    dev_buf->memory_property_flags = 0x1u;",
                    "    if (resolve_vk_direct_bank_base(&bank, nullptr) != nullptr) return 3;",
                    "    dev_buf->memory_property_flags = 0x7u;",
                    "    g_tamper_canary = true;",
                    "    if (resolve_vk_direct_bank_base(&bank, nullptr) != nullptr) return 4;",
                    "    g_tamper_canary = false;",
                    "    std::size_t avail = 0;",
                    "    std::uint8_t * base = resolve_vk_direct_bank_base(&bank, &avail);",
                    "    if (base != backing.data() + 4096u || avail != bank.nbytes) return 5;",
                    "    if (base[bank.nbytes - 16u] != 0x42u) return 6; // Sentinel tail restored.",
                    "    // 3. Single-item and 16-item QD=8 concurrent zero-copy preadv scatter.",
                    "    std::vector<std::uint8_t> d0(16 * 537600u), d1(16 * 537600u), d2(16 * 460800u);",
                    "    DirectBundleJob jobs[16]{};",
                    "    for (unsigned i = 0; i < 16; ++i) {",
                    "        jobs[i] = { fd0_a, int(i), std::uint64_t(i) * 1540096ULL,",
                    "                    d0.data() + i * 537600u, d1.data() + i * 537600u, d2.data() + i * 460800u };",
                    "    }",
                    "    if (!g_direct_bundle_pool.execute_batch(jobs, 1, shared_win)) return 7;",
                    "    if (!g_direct_bundle_pool.execute_batch(jobs, 16, shared_win)) return 8;",
                    "    for (unsigned i = 0; i < 16; ++i) {",
                    "        const std::uint8_t t0 = static_cast<std::uint8_t>((fd0_a & 0xff) ^ i);",
                    "        const std::uint8_t t1 = static_cast<std::uint8_t>(((fd0_a + 1) & 0xff) ^ i);",
                    "        const std::uint8_t t2 = static_cast<std::uint8_t>(((fd0_a + 2) & 0xff) ^ i);",
                    "        if (d0[i * 537600u] != t0 || d1[i * 537600u + 537599u] != t1 || d2[i * 460800u + 460799u] != t2) return 9;",
                    "    }",
                    "    qwen_direct_bundle_io_stats(&st);",
                    "    if (st.preadv_zero_copy_bundles != 17u || st.batches != 2u || !st.bank_ptrs_verified) return 10;",
                    "    // 3b. Fallback pread+lease path when preadv is rejected (mode 3, lanes 0..3 complete batch).",
                    "    g_reject_preadv = true;",
                    "    g_direct_bundle_preadv_mode.store(3, std::memory_order_relaxed);",
                    "    if (!g_direct_bundle_pool.execute_batch(jobs, 8, shared_win)) return 12;",
                    "    qwen_direct_bundle_io_stats(&st);",
                    "    if (st.worker_parallel_bundles != 8u || st.batches != 3u) return 13;",
                    "    // 4. Primary Q2 probe descriptor capture (slots 66..68) and bidx resolution contracts.",
                    "    const int fd_p0 = __wrap_open(\"/app0/qwen-Q2-bundle-probe-e51afcf0c180afeb0f38c44c19adfc0c.bin\", 0);",
                    "    const int fd_p1 = __wrap_open(\"/app0/qwen-Q2-bundle-probe-62617875aad303f053170624d1b54e3b.bin\", 0);",
                    "    const int fd_p2 = __wrap_open(\"/app0/qwen-Q2-bundle-probe-6f33936aafe0aba2f2b8298c05e7f705.bin\", 0);",
                    "    qwen_direct_bundle_io_stats(&st);",
                    "    if (st.captured_fds != 4u) return 14;",
                    "    int rfd = -1; std::uint64_t roff = 999;",
                    "    if (!qwen_resolve_bundle_fd_and_offset(4098, &rfd, &roff) || rfd != fd0_a || roff != 2ULL * 1540096ULL) return 15;",
                    "    if (!qwen_resolve_bundle_fd_and_offset(335, &rfd, &roff) || rfd != fd_p0 || roff != 335ULL * 1540096ULL) return 16;",
                    "    if (!qwen_resolve_bundle_fd_and_offset(520, &rfd, &roff) || rfd != fd_p1 || roff != 8ULL * 1540096ULL) return 17;",
                    "    if (!qwen_resolve_bundle_fd_and_offset(2047, &rfd, &roff) || rfd != fd_p2 || roff != 1023ULL * 1540096ULL) return 18;",
                    "    if (qwen_resolve_bundle_fd_and_offset(-1, &rfd, &roff)) return 19;",
                    "    if (qwen_resolve_bundle_fd_and_offset(336, &rfd, &roff)) return 20;",
                    "    if (qwen_resolve_bundle_fd_and_offset(596, &rfd, &roff)) return 21;",
                    "    if (qwen_resolve_bundle_fd_and_offset(2048, &rfd, &roff)) return 22;",
                    "    if (qwen_resolve_bundle_fd_and_offset(4096 + 66 * 348, &rfd, &roff)) return 23;",
                    "    // 5. Closing persistent FDs clears captured_fds.",
                    "    __wrap_close(fd0_a);",
                    "    __wrap_close(fd_p0);",
                    "    __wrap_close(fd_p1);",
                    "    __wrap_close(fd_p2);",
                    "    qwen_direct_bundle_io_stats(&st);",
                    "    if (st.captured_fds != 0u) return 11;",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_exe = tmp_path / "direct_bundle_io_probe.exe"
            r_cc = subprocess.run(
                [clangxx, "-std=c++20", f"-I{ROOT / 'native/app'}", str(probe_cpp), "-o", str(probe_exe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)
            r_run = subprocess.run([str(probe_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run.returncode, 0, f"rc={r_run.returncode} stderr={r_run.stderr}")

    def test_ple_precast_fusion_transform_and_host_contracts(self) -> None:
        synthetic_pt = NL.join([
            "ggml_tensor * llama_model_qwen4exp::graph::build_ple(",
            "        llm_graph_input_rs * inp,",
            "        ggml_tensor *        emb,",
            "        ggml_tensor *        hidden,",
            "        int                  il) {",
            "    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);",
            "    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);",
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
            "}",
        ])
        out_pt = builder.transform_model_graph_ple_fusion(synthetic_pt)
        self.assertIn('#include "ple_precast_fusion.inc"', out_pt)
        self.assertIn("g_ple_conv_cache.get_tap(model.layers, il, k, kern, hc_dim)", out_pt)
        self.assertIn("%s_joined_ple_val", out_pt)
        with self.assertRaises(ValueError):
            builder.transform_model_graph_ple_fusion(synthetic_pt.replace("ple_key", "missing_key"))

        clangxx = find_host_clangxx()
        if not clangxx:
            self.skipTest("Host clang++ not available")

        env = os.environ.copy()
        clang_dir = str(Path(clangxx).parent)
        env["PATH"] = clang_dir + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probe_cpp = tmp_path / "ple_fusion_probe.cpp"
            probe_cpp.write_text(
                NL.join([
                    "#include <cmath>",
                    "#include <cstddef>",
                    "#include <cstdint>",
                    "#include <cstring>",
                    "#include <vector>",
                    "enum ggml_type { GGML_TYPE_F32 = 0, GGML_TYPE_F16 = 1, GGML_TYPE_BF16 = 30, GGML_TYPE_Q8_0 = 8 };",
                    "enum ggml_backend_buffer_usage { GGML_BACKEND_BUFFER_USAGE_ANY = 0, GGML_BACKEND_BUFFER_USAGE_WEIGHTS = 1 };",
                    "struct ggml_bf16_t { std::uint16_t bits; };",
                    "using ggml_fp16_t = std::uint16_t;",
                    "float ggml_bf16_to_fp32(ggml_bf16_t x) { std::uint32_t u = static_cast<std::uint32_t>(x.bits) << 16; float f = 0.0f; std::memcpy(&f, &u, 4); return f; }",
                    "float ggml_fp16_to_fp32(ggml_fp16_t x) { return static_cast<float>(x); }",
                    "using ggml_backend_buffer_type_t = void *;",
                    "struct MockBuffer { int id; std::uint32_t usage = 0; };",
                    "using ggml_backend_buffer_t = MockBuffer *;",
                    "struct ggml_tensor {",
                    "    ggml_type type = GGML_TYPE_F32;",
                    "    std::int64_t ne[2]{1, 1};",
                    "    std::size_t nb[2]{4, 4};",
                    "    ggml_backend_buffer_t buffer = nullptr;",
                    "    void * data = nullptr;",
                    "    std::vector<std::uint8_t> storage;",
                    "};",
                    "struct ggml_context { std::vector<ggml_tensor *> created; };",
                    "struct ggml_init_params { std::size_t mem_size; void * mem_buffer; bool no_alloc; };",
                    "static int g_alloc_calls = 0;",
                    "static int g_free_calls = 0;",
                    "std::size_t ggml_tensor_overhead() { return 64; }",
                    "ggml_context * ggml_init(ggml_init_params) { return new ggml_context(); }",
                    "void ggml_free(ggml_context * c) { for (auto * t : c->created) delete t; delete c; }",
                    "ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t b) { return b; }",
                    "ggml_tensor * ggml_new_tensor_1d(ggml_context * c, ggml_type tp, std::int64_t n) {",
                    "    auto * t = new ggml_tensor(); t->type = tp; t->ne[0] = n; t->nb[0] = 4; t->nb[1] = std::size_t(n) * 4;",
                    "    t->storage.resize(std::size_t(n) * 4); t->data = t->storage.data(); c->created.push_back(t); return t;",
                    "}",
                    "void ggml_format_name(ggml_tensor *, const char *, ...) {}",
                    "ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft(ggml_context *, ggml_backend_buffer_type_t) { ++g_alloc_calls; return new MockBuffer{1, 0}; }",
                    "void ggml_backend_buffer_set_usage(ggml_backend_buffer_t b, ggml_backend_buffer_usage u) { b->usage = u; }",
                    "void ggml_backend_buffer_free(ggml_backend_buffer_t b) { ++g_free_calls; delete b; }",
                    "std::size_t ggml_nbytes(const ggml_tensor * t) { return t->storage.size(); }",
                    "void ggml_backend_tensor_get(const ggml_tensor * t, void * dst, std::size_t off, std::size_t sz) { std::memcpy(dst, t->storage.data() + off, sz); }",
                    "void ggml_backend_tensor_set(ggml_tensor * t, const void * src, std::size_t off, std::size_t sz) { std::memcpy(t->storage.data() + off, src, sz); }",
                    '#include "ple_precast_fusion.inc"',
                    "struct LayerMock { ggml_tensor * ple_conv1d = nullptr; };",
                    "int main() {",
                    "    MockBuffer src_buf{7, 0};",
                    "    ggml_tensor w1{};",
                    "    w1.type = GGML_TYPE_BF16; w1.ne[0] = 2; w1.ne[1] = 3; w1.nb[0] = 2; w1.nb[1] = 4;",
                    "    w1.buffer = &src_buf; w1.storage.resize(12); w1.data = w1.storage.data();",
                    "    // Populate BF16 matrix [kern=2, hc_dim=3]: val(tap, ch) = (tap + 1) * 10.0f + ch",
                    "    for (int ch = 0; ch < 3; ++ch) {",
                    "        for (int tap = 0; tap < 2; ++tap) {",
                    "            float fv = float((tap + 1) * 10 + ch);",
                    "            std::uint32_t bits = 0; std::memcpy(&bits, &fv, 4);",
                    "            std::uint16_t bf = static_cast<std::uint16_t>(bits >> 16);",
                    "            std::memcpy(w1.storage.data() + ch * 4 + tap * 2, &bf, 2);",
                    "        }",
                    "    }",
                    "    std::vector<LayerMock> layers(2);",
                    "    layers[0].ple_conv1d = nullptr; // Layer 0 without PLE",
                    "    layers[1].ple_conv1d = &w1;     // Layer 1 with PLE",
                    "    if (g_ple_conv_cache.get_tap(layers, 0, 0, 2, 3) != nullptr) return 1;",
                    "    ggml_tensor * t0 = g_ple_conv_cache.get_tap(layers, 1, 0, 2, 3);",
                    "    ggml_tensor * t1 = g_ple_conv_cache.get_tap(layers, 1, 1, 2, 3);",
                    "    if (!t0 || !t1 || g_alloc_calls != 1) return 2;",
                    "    const auto * f0 = reinterpret_cast<const float *>(t0->storage.data());",
                    "    const auto * f1 = reinterpret_cast<const float *>(t1->storage.data());",
                    "    if (f0[0] != 10.0f || f0[1] != 11.0f || f0[2] != 12.0f) return 3;",
                    "    if (f1[0] != 20.0f || f1[1] != 21.0f || f1[2] != 22.0f) return 4;",
                    "    // Cached reuse does not reallocate.",
                    "    if (g_ple_conv_cache.get_tap(layers, 1, 1, 2, 3) != t1 || g_alloc_calls != 1) return 5;",
                    "    // Unsupported quantized conv1d weight fails closed to nullptr before allocating a new buffer.",
                    "    MockBuffer qbuf{8, 0}; ggml_tensor wq = w1; wq.type = GGML_TYPE_Q8_0; wq.buffer = &qbuf;",
                    "    std::vector<LayerMock> bad_layers = { {&wq} };",
                    "    if (g_ple_conv_cache.get_tap(bad_layers, 0, 0, 2, 3) != nullptr || g_free_calls != 1 || g_alloc_calls != 1) return 6;",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_exe = tmp_path / "ple_fusion_probe.exe"
            r_cc = subprocess.run(
                [clangxx, "-std=c++20", f"-I{ROOT / 'native/app'}", str(probe_cpp), "-o", str(probe_exe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)
            r_run = subprocess.run([str(probe_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run.returncode, 0, f"rc={r_run.returncode} stderr={r_run.stderr}")

    def test_ps5_compute_shader_cull_transform_and_provider_contracts(self) -> None:
        specs = builder.make_ps5_compute_shader_specs()
        self.assertEqual(len(specs), 30)
        names = [row[0] for row in specs]
        self.assertEqual(names[2], "matmul_id_quant_f32_f16acc")
        self.assertEqual(names[10], "mul_mat_vec_q8_0_f32_f32_subgroup_no_shmem")
        self.assertEqual(names[13], "topk_moe_f32")
        self.assertEqual(names[14], "rms_norm_f32")
        self.assertEqual(names[15], "rms_norm_mul_add_f32")
        self.assertEqual(names[16], "l2_norm_f32")
        self.assertEqual(names[17], "sum_rows_f32")
        self.assertEqual(names[18], "mul_mat_vec_q8_0_f32_f32_subgroup")
        self.assertEqual(names[19], "mul_mat_vec_q4_0_f32_f32_subgroup_no_shmem")
        self.assertEqual(names[20], "mul_mat_vec_q4_0_f32_f32_subgroup")
        self.assertEqual(names[21], "mul_mat_vec_id_q2_0_f32_f32_subgroup_no_shmem")
        self.assertEqual(names[22], "mul_mat_vec_id_q2_k_f32_f32_subgroup_no_shmem")
        self.assertEqual(names[23], "mul_mat_vec_f32_f32_f32_subgroup_no_shmem")
        self.assertEqual(names[24], "mul_mat_vec_f32_f32_f32_subgroup")
        self.assertEqual(names[25], "mul_mat_vec_id_q4_0_f32_f32_subgroup_no_shmem")
        self.assertEqual(names[26], "mul_mat_vec_id_q4_0_f32_f32_subgroup")
        self.assertEqual(names[27], "mul_mat_vec_id_q8_0_f32_f32_subgroup")
        self.assertEqual(names[28], "mul_mat_vec_id_q2_0_f32_f32_subgroup")
        self.assertEqual(names[29], "mul_mat_vec_id_q2_k_f32_f32_subgroup")
        for comp_name in (
            "ps5_q8_0_vec.comp",
            "ps5_topk_moe_exact.comp",
            "ps5_rms_norm.comp",
            "ps5_l2_norm.comp",
            "ps5_sum_rows.comp",
            "ps5_q4_0_vec.comp",
            "ps5_q2_0_vec.comp",
            "ps5_q2_k_vec.comp",
            "ps5_f32_vec.comp",
            "ps5_gdn_gates.comp",
            "ps5_gdn_inplace.comp",
            "ps5_rms_norm_gated128.comp",
            "ps5_gdn_conv_silu_l2.comp",
            "ps5_gdn_conv_silu_l2_dec1.comp",
        ):
            self.assertTrue((ROOT / "native/app" / comp_name).is_file(), comp_name)

        synthetic_mm = NL.join([
            "#ifdef COOPMAT",
            "#else",
            "        [[unroll]] for (uint i = 0; i < BK / BK_STEP; i++) {",
            "            // Load from shared into cache",
            "            [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {",
            "                [[unroll]] for (uint j = 0; j < TM; j++) {",
            "                #if defined(DATA_A_F32) || defined(DATA_A_F16)",
            "                    cache_a[wsir * TM + j].xy = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i    ];",
            "                    cache_a[wsir * TM + j].zw = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i + 1];",
            "                #else",
            "                    cache_a[wsir * TM + j] = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + i];",
            "                #endif",
            "                }",
            "            }",
            "",
            "            [[unroll]] for (uint wsic = 0; wsic < WNITER; wsic++) {",
            "                [[unroll]] for (uint cc = 0; cc < TN; cc++) {",
            "                #if defined(DATA_A_F32) || defined(DATA_A_F16)",
            "                    cache_b.xy = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i    ];",
            "                    cache_b.zw = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i + 1];",
            "                #else",
            "                    cache_b = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + i];",
            "                #endif",
            "",
            "                    [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {",
            "                        [[unroll]] for (uint cr = 0; cr < TM / 2; cr++) {",
            "                            // [WNITER][TN][WMITER][TM / 2] -> [wsic][cc][wsir][cr]",
            "                            const uint sums_idx = (wsic * TN + cc) * WMITER * (TM / 2) + wsir * (TM / 2) + cr;",
            "                            sums[sums_idx] = dot_product_v2(cache_a[wsir * TM + 2 * cr], cache_a[wsir * TM + 2 * cr + 1], cache_b, sums[sums_idx]);",
            "                        }",
            "                    }",
            "                }",
            "            }",
            "",
            "        }",
            "#endif",
        ])
        out_mm = builder.transform_mul_mm_active_col_cull(synthetic_mm)
        self.assertIn("if (warp_c * WN + tiwc * TN < _ne1) {", out_mm)
        self.assertIn("if (warp_c * WN + wsic * WSUBN + tiwc * TN + cc >= _ne1) {", out_mm)
        with self.assertRaises(ValueError):
            builder.transform_mul_mm_active_col_cull(synthetic_mm.replace("dot_product_v2", "missing_dot"))

        ld = builder.build_link_command(
            ["ld.lld.exe", "--wrap=llama_process", "D:/old/P1-bd9fc70fe0a593d5-entry.o", "-o", "D:/old/pie.elf"],
            Path("D:/out/entry.o"),
            Path("D:/out/pie.elf"),
            {},
            ps5_shader_objects=(Path("D:/out/ps5_prov.o"), Path("D:/out/ps5_assets.o")),
        )
        self.assertIn("--wrap=qwen_app_prepare_shader_code", ld)
        self.assertEqual(ld[-2:], [str(Path("D:/out/ps5_prov.o")), str(Path("D:/out/ps5_assets.o"))])

        clangxx = find_host_clangxx()
        if not clangxx:
            self.skipTest("Host clang++ not available")
        env = os.environ.copy()
        clang_dir = str(Path(clangxx).parent)
        env["PATH"] = clang_dir + os.pathsep + env.get("PATH", "")

        import hashlib
        spv_word = b"\x03\x02\x23\x07\x00\x00\x01\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00"
        spv_sha = hashlib.sha256(spv_word).digest()
        sha_arr = ",".join(str(b) for b in spv_sha)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "hash/sha256").mkdir(parents=True)
            (tmp_path / "hash/sha256/sha256.h").write_text(
                NL.join([
                    "#pragma once",
                    "#include <stddef.h>",
                    "typedef struct { unsigned char first; size_t len; } sha256_t;",
                    "void sha256_init(sha256_t * s);",
                    "void sha256_update(sha256_t * s, const unsigned char * d, size_t n);",
                    "void sha256_final(sha256_t * s, unsigned char out[32]);",
                ]),
                encoding="utf-8",
            )
            (tmp_path / "ps5_compute_shader_assets.h").write_text(
                NL.join([
                    "#pragma once",
                    "#define QWEN_PS5_COMPUTE_SHADER_COUNT 1u",
                    'extern "C" {',
                    "extern const unsigned char orig_tok[];",
                    "extern const unsigned char repl_spv[];",
                    "}",
                    f"static const unsigned char expected_digest[32] = {{{sha_arr}}};",
                    "static const qwen_app::FusedShaderSource qwen_ps5_compute_shader_sources[1] = {",
                    "    {orig_tok, 24u, 16u, repl_spv, 20u, expected_digest}",
                    "};",
                ]),
                encoding="utf-8",
            )
            probe_cpp = tmp_path / "shader_prov_probe.cpp"
            probe_cpp.write_text(
                NL.join([
                    "#include <cstddef>",
                    "#include <cstdint>",
                    "#include <cstring>",
                    "#include <stdexcept>",
                    'extern "C" {',
                    '#include "hash/sha256/sha256.h"',
                    "extern const unsigned char orig_tok[24] = {1};",
                    "extern const unsigned char other_tok[24] = {2};",
                    "alignas(4) extern const unsigned char repl_spv[20] = {0x03,0x02,0x23,0x07,0x00,0x00,0x01,0x00,0,0,0,0,1,0,0,0,0,0,0,0};",
                    f"static const unsigned char kExpected[32] = {{{sha_arr}}};",
                    "static bool g_corrupt_digest = false;",
                    "void sha256_init(sha256_t * s) { s->first = 0; s->len = 0; }",
                    "void sha256_update(sha256_t * s, const unsigned char * d, size_t n) { if (n) s->first = d[0]; s->len += n; }",
                    "void sha256_final(sha256_t * s, unsigned char out[32]) {",
                    "    if (!g_corrupt_digest && s->len == 20 && s->first == 0x03) std::memcpy(out, kExpected, 32);",
                    "    else std::memset(out, 0, 32);",
                    "}",
                    "static int g_real_calls = 0, g_complete_calls = 0;",
                    "static int g_fake_lease_obj = 7;",
                    "const void * __real_qwen_app_prepare_shader_code(const void * st, std::size_t b, std::size_t * dec, void ** ls) {",
                    "    ++g_real_calls; *dec = (st == orig_tok) ? 16u : b; *ls = &g_fake_lease_obj; return st;",
                    "}",
                    "void qwen_app_complete_shader_code(void * ls) { if (ls == &g_fake_lease_obj) ++g_complete_calls; }",
                    "const void * __wrap_qwen_app_prepare_shader_code(const void *, std::size_t, std::size_t *, void **);",
                    "void qwen_ps5_shader_counts(std::uint64_t *, std::size_t) noexcept;",
                    "}",
                    "int main() {",
                    "    std::size_t dec = 0; void * ls = nullptr;",
                    "    // 1. Non-overridden token delegates directly without touching replacement count.",
                    "    if (__wrap_qwen_app_prepare_shader_code(other_tok, 24u, &dec, &ls) != other_tok) return 1;",
                    "    std::uint64_t cnt = 99;",
                    "    qwen_ps5_shader_counts(&cnt, 1);",
                    "    if (cnt != 0 || g_real_calls != 1) return 2;",
                    "    // 2. Stored-size mismatch fails closed.",
                    "    bool threw = false;",
                    "    try { (void)__wrap_qwen_app_prepare_shader_code(orig_tok, 20u, &dec, &ls); } catch (const std::runtime_error &) { threw = true; }",
                    "    if (!threw) return 3;",
                    "    // 3. Matching token verifies original lease + SHA-256 and retains lease for caller retirement.",
                    "    ls = nullptr; dec = 0;",
                    "    if (__wrap_qwen_app_prepare_shader_code(orig_tok, 24u, &dec, &ls) != repl_spv) return 4;",
                    "    if (dec != 20u || ls != &g_fake_lease_obj || g_complete_calls != 0) return 5;",
                    "    qwen_ps5_shader_counts(&cnt, 1);",
                    "    if (cnt != 1) return 6;",
                    "    // 4. Digest mismatch releases lease immediately and throws.",
                    "    g_corrupt_digest = true; threw = false; ls = nullptr;",
                    "    try { (void)__wrap_qwen_app_prepare_shader_code(orig_tok, 24u, &dec, &ls); } catch (const std::runtime_error &) { threw = true; }",
                    "    if (!threw || ls != nullptr || g_complete_calls != 1) return 7;",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_exe = tmp_path / "shader_prov_probe.exe"
            r_cc = subprocess.run(
                [
                    clangxx,
                    "-std=c++20",
                    f"-I{tmp_path}",
                    f"-I{ROOT / 'native/app'}",
                    str(probe_cpp),
                    str(ROOT / "native/app/ps5_compute_shader_provider.cpp"),
                    "-o",
                    str(probe_exe),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)
            r_run = subprocess.run([str(probe_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run.returncode, 0, f"rc={r_run.returncode} stderr={r_run.stderr}")

    def test_uma_stream_read_and_single_split_router_transforms_and_contracts(self) -> None:
        base_txt = "alpha\nbeta\ngamma\ndelta\n"
        patch_txt = NL.join([
            "--- a/sample.txt",
            "+++ b/sample.txt",
            "@@ -1,4 +1,5 @@",
            "+header",
            " alpha",
            "-beta",
            "+beta_mod",
            " gamma",
            " delta",
        ]) + "\n"
        self.assertEqual(builder.apply_unified_patch(base_txt, patch_txt), "header\nalpha\nbeta_mod\ngamma\ndelta\n")
        with self.assertRaises(ValueError):
            builder.apply_unified_patch("wrong\nbeta\ngamma\ndelta\n", patch_txt)

        synth_cache = NL.join([
            '#include "direct_gpu_bundle_io.inc"',
            "void copy() {",
            "        ids.resize(ggml_nelements(sel));",
            "        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));",
            "        ggml_backend_synchronize(backend);",
            "}",
        ])
        out_cache = builder.transform_cache_zero_submit_moe_sync(synth_cache)
        self.assertIn("if (!qwen_completed_routes_is_active()) {", out_cache)
        self.assertIn("ggml_backend_tensor_get(sel, ids.data(), 0, ggml_nbytes(sel));", out_cache)
        self.assertIn("qwen_reset_vk_serialized_flops_cap();", out_cache)
        with self.assertRaises(ValueError):
            builder.transform_cache_zero_submit_moe_sync(synth_cache.replace("ids.resize", "broken.resize"))

        synth_vk_buf = NL.join([
            '#include "ggml-vulkan-common.h"',
            "void ggml_vk_buffer_read_2d(vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height) {",
            '    VK_LOG_DEBUG("ggml_vk_buffer_read_2d(" << src->buffer << ", " << offset << ", " << width << ", " << height << ")");',
            "    fallback_staging();",
            "}",
        ])
        out_vk_buf = builder.transform_vk_buffers_uma_stream_read(synth_vk_buf)
        self.assertIn('#include "uma_stream_read.h"', out_vk_buf)
        self.assertIn("qwen_wc_stream_copy_span(", out_vk_buf)
        self.assertIn("qwen_reset_vk_serialized_flops_cap()", out_vk_buf)
        with self.assertRaises(ValueError):
            builder.transform_vk_buffers_uma_stream_read(synth_vk_buf.replace("ggml_vk_buffer_read_2d(", "missing("))

        synth_graph = NL.join([
            "// dedup helpers",
            "void build_ffn() {",
            "    if(n_expert==512&&n_tokens<=2&&qwen_app_route_is_decode()&&qwen_app::routing_policy(qwen_app_route_mode()).cache_rank){",
            "        selection_probs=ggml_map_custom1(ctx0,selection_probs,qwen_app_route_rank,1,reinterpret_cast<void*>(std::uintptr_t(il)));",
            '        cb(selection_probs,"qwen_cache_rank",il);',
            "    }",
            "        weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);",
            "}",
        ])
        out_graph = builder.transform_graph_single_split_decode_router(synth_graph)
        self.assertIn("bool qwen_unlatched_decode_exact_router = false;", out_graph)
        self.assertIn("if (qwen_app_route_event_is_latched()) {", out_graph)
        self.assertIn("qwen_unlatched_decode_exact_router = true;", out_graph)
        self.assertIn("qwen_unlatched_decode_exact_router ? 3.402823466e+38f : INFINITY", out_graph)
        self.assertIn("qwen_m2b_note_fused_router_layer();", out_graph)
        with self.assertRaises(ValueError):
            builder.transform_graph_single_split_decode_router(synth_graph.replace("qwen_cache_rank", "missing_rank"))
        with self.assertRaises(ValueError):
            builder.transform_graph_single_split_decode_router(synth_graph.replace("INFINITY", "1.0f"))

        vk_cc = builder.build_vk_buffers_compile_command(
            [
                "clang++.exe",
                "--target=x86_64-sie-ps5",
                "-IC:/old/PS5-Qwen-Flash-Next/native/app",
                "-I",
                "D:/old/predictive-model-io-3201/source",
                "-I",
                "D:/old/resident-refill-GPU-upload-3990",
                "-c",
                "old_vk.cpp",
                "-o",
                "old_vk.o",
            ],
            Path("D:/out/vk.cpp"),
            Path("D:/out/vk.o"),
            Path("D:/repo/native/app"),
            Path("D:/out/api_headers"),
            Path("D:/out"),
        )
        self.assertIn("-mavx2", vk_cc)
        self.assertFalse(any("predictive-model-io-" in a or "resident-refill-GPU-upload-" in a for a in vk_cc))

        lg_cc = builder.build_llama_graph_compile_command(
            [
                "clang++.exe",
                "--target=x86_64-sie-ps5",
                "-I",
                "C:/old/PS5-Qwen-Flash-Next/native/app",
                "-c",
                "old_graph.cpp",
                "-o",
                "old_graph.o",
            ],
            Path("D:/out/graph.cpp"),
            Path("D:/out/graph.o"),
            Path("D:/repo/native/app"),
            Path("D:/out/api_headers"),
        )
        self.assertIn(str(Path("D:/out/graph.o")), lg_cc)

        ld = builder.build_link_command(
            [
                "ld.lld.exe",
                "--wrap=llama_process",
                "D:/old/P1-bd9fc70fe0a593d5-entry.o",
                "D:/old/c740a85da42629f1-vulkan-completed-upload.o",
                "D:/old/e8152b929e539b9c-graph.o",
                "-o",
                "D:/old/pie.elf",
            ],
            Path("D:/out/entry.o"),
            Path("D:/out/pie.elf"),
            {},
            vk_buffers_obj=Path("D:/out/qwen_api_vulkan_buffers.o"),
            llama_graph_obj=Path("D:/out/qwen_api_graph.o"),
        )
        self.assertIn(str(Path("D:/out/qwen_api_vulkan_buffers.o")), ld)
        self.assertIn(str(Path("D:/out/qwen_api_graph.o")), ld)
        self.assertIn("--wrap=qwen_app_route_begin", ld)
        self.assertIn("--wrap=qwen_app_routing_event_begin", ld)

        clangxx = find_host_clangxx()
        if not clangxx:
            self.skipTest("Host clang++ not available")
        env = os.environ.copy()
        clang_dir = str(Path(clangxx).parent)
        env["PATH"] = clang_dir + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "ggml.h").write_text(
                NL.join([
                    "#pragma once",
                    "#include <cstddef>",
                    "#include <cstdint>",
                    "enum ggml_type { GGML_TYPE_F32 = 0, GGML_TYPE_I32 = 1 };",
                    "enum ggml_op { GGML_OP_NONE = 0, GGML_OP_RESHAPE = 1 };",
                    "using ggml_backend_t = void *;",
                    "struct ggml_tensor { ggml_type type = GGML_TYPE_I32; ggml_op op = GGML_OP_NONE; int64_t ne[4]{1,1,1,1}; ggml_tensor * src[2]{nullptr,nullptr}; const char * name = \"\"; };",
                    "inline bool ggml_is_contiguous(const ggml_tensor *) { return true; }",
                    "inline const char * ggml_get_name(const ggml_tensor * t) { return t->name; }",
                ]),
                encoding="utf-8",
            )
            (tmp_path / "ggml-backend.h").write_text("#pragma once\n#include \"ggml.h\"\n", encoding="utf-8")
            probe_cpp = tmp_path / "uma_latch_probe.cpp"
            probe_cpp.write_text(
                NL.join([
                    '#include "uma_stream_read.h"',
                    '#include "completed_expert_routes.h"',
                    '#include "ggml-backend.h"',
                    "#include <cstring>",
                    "#include <vector>",
                    'extern "C" {',
                    "static unsigned g_route_begins = 0, g_route_events = 0;",
                    "void __real_ggml_backend_tensor_get_async(ggml_backend_t, const ggml_tensor *, void *, size_t, size_t) {}",
                    "void __real_ggml_backend_synchronize(ggml_backend_t) {}",
                    "void __real_qwen_app_route_begin(unsigned) { ++g_route_begins; }",
                    "void __real_qwen_app_routing_event_begin() { ++g_route_events; }",
                    "void __wrap_qwen_app_route_begin(unsigned);",
                    "void __wrap_qwen_app_routing_event_begin();",
                    "}",
                    "int main() {",
                    "    alignas(64) std::uint8_t src_buf[384]{};",
                    "    for (std::size_t i = 0; i < sizeof(src_buf); ++i) src_buf[i] = static_cast<std::uint8_t>((i * 37u + 11u) & 0xffu);",
                    "    // 1. Exhaustive alignment offset [0..31] x span length [1..260] including buffer-end boundary.",
                    "    for (std::size_t off = 0; off < 32; ++off) {",
                    "        for (std::size_t len = 1; len <= 260; ++len) {",
                    "            std::vector<std::uint8_t> dst(len + 16, 0xa5u);",
                    "            const std::size_t tight_size = off + len;",
                    "            qwen_wc_stream_copy_span(dst.data() + 3, src_buf, off, len, sizeof(src_buf));",
                    "            if (std::memcmp(dst.data() + 3, src_buf + off, len) != 0) return 1;",
                    "            if (dst[2] != 0xa5u || dst[3 + len] != 0xa5u) return 2;",
                    "            std::fill(dst.begin(), dst.end(), 0x5au);",
                    "            qwen_wc_stream_copy_span(dst.data(), src_buf, off, len, tight_size);",
                    "            if (std::memcmp(dst.data(), src_buf + off, len) != 0) return 3;",
                    "            if (dst[len] != 0x5au) return 4;",
                    "        }",
                    "    }",
                    "    // 2. Unaligned base fallback and out-of-bounds fail-closed no-op.",
                    "    std::uint8_t out_unaligned[24]{};",
                    "    qwen_wc_stream_copy_span(out_unaligned, src_buf + 1, 4, 24, 64);",
                    "    if (std::memcmp(out_unaligned, src_buf + 5, 24) != 0) return 5;",
                    "    std::memset(out_unaligned, 0x77, sizeof(out_unaligned));",
                    "    qwen_wc_stream_copy_span(out_unaligned, src_buf, 60, 24, 64);",
                    "    if (out_unaligned[0] != 0x77u) return 6;",
                    "    // 3. Route-event latch wrapper state transitions.",
                    "    if (qwen_app_route_event_is_latched()) return 7;",
                    "    __wrap_qwen_app_routing_event_begin();",
                    "    if (!qwen_app_route_event_is_latched() || g_route_events != 1) return 8;",
                    "    __wrap_qwen_app_route_begin(14);",
                    "    if (qwen_app_route_event_is_latched() || g_route_begins != 1) return 9;",
                    "    qwen_m2b_note_fused_router_layer();",
                    "    qwen_m2b_note_fused_router_layer();",
                    "    if (qwen_m2b_fused_router_layer_count() != 2) return 10;",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_exe = tmp_path / "uma_latch_probe.exe"
            r_cc = subprocess.run(
                [
                    clangxx,
                    "-std=c++20",
                    "-mavx2",
                    "-DQWEN_TEST_ROUTE_EVENT_LATCH=1",
                    f"-I{tmp_path}",
                    f"-I{ROOT / 'native/app'}",
                    str(probe_cpp),
                    str(ROOT / "native/app/completed_expert_routes.cpp"),
                    "-o",
                    str(probe_exe),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)
            r_run = subprocess.run([str(probe_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run.returncode, 0, f"rc={r_run.returncode} stderr={r_run.stderr}")

    def test_unimem_ubatch_ssd_prefix_and_moe_prewarm_contracts(self) -> None:
        synth_cache = NL.join([
            '#include "direct_gpu_bundle_io.inc"',
            "struct llama_moe_cache {",
            "struct impl {",
            "    static constexpr int64_t max_batch = 32;",
            "    void init_group() {",
            "        g.slru.init(model.layers.size(), n_expert, g.n_slots, g.layers.size());",
            "            resident_reuse_reset=[](void *value,qwen_resident_cache_reset_stats *out){static_cast<impl *>(value)->reset_resident(out);};",
            "    }",
            "    ggml_backend_t backend(int32_t il) const { return nullptr; }",
            "    void copy() {",
            "        std::array<bool,320> delivered{};",
            "        std::array<size_t,320>selected{};",
            "        std::array<size_t, 320> fallback_sel{};",
            "        std::array<DirectBundleJob, 320> djobs{};",
            "        std::array<size_t, 320> dfill_idx{};",
            "        std::array<size_t,320>available{};",
            "    }",
            "};",
            "};",
            "llama_moe_cache::llama_moe_cache() {}",
        ])
        out_wide = builder.transform_cache_wide_batch_and_hot_prewarm(synth_cache)
        self.assertIn("static constexpr int64_t max_batch = 256;", out_wide)
        self.assertNotIn("320>", out_wide)
        self.assertIn("std::array<DirectBundleJob, 512> djobs{};", out_wide)
        self.assertIn('#include "moe_residency_codec.h"', out_wide)
        self.assertIn("save_residency_to_file", out_wide)
        self.assertIn("prewarm_residency_from_file", out_wide)
        self.assertIn("scheduler_slot_maps->prime_from_sources();", out_wide)
        self.assertIn("qwen_app_moe_prewarm_residency", out_wide)
        with self.assertRaises(ValueError):
            builder.transform_cache_wide_batch_and_hot_prewarm(synth_cache.replace("max_batch = 32", "max_batch = 16"))

        clangxx = find_host_clangxx()
        if not clangxx:
            self.skipTest("Host clang++ not available")
        env = os.environ.copy()
        clang_dir = str(Path(clangxx).parent)
        env["PATH"] = clang_dir + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Probe 1: moe_residency_codec.h ("QWMOER01") + SchedulerSlotMaps::prime_from_sources() (49 layers w/ null MTP layer 48)
            (tmp_path / "ggml.h").write_text(
                NL.join([
                    "#pragma once",
                    "#include <cstddef>",
                    "#include <cstdint>",
                    "enum ggml_type { GGML_TYPE_F32 = 0, GGML_TYPE_I32 = 1 };",
                    "enum ggml_op { GGML_OP_NONE = 0 };",
                    "enum ggml_status { GGML_STATUS_SUCCESS = 0 };",
                    "struct ggml_context { int dummy; };",
                    "using ggml_backend_t = void *;",
                    "using ggml_backend_buffer_t = void *;",
                    "struct ggml_tensor {",
                    "    ggml_type type = GGML_TYPE_I32;",
                    "    ggml_op op = GGML_OP_NONE;",
                    "    int64_t ne[4]{512, 1, 1, 1};",
                    "    ggml_tensor * view_src = nullptr;",
                    "    size_t view_offs = 0;",
                    "    ggml_backend_buffer_t buffer = nullptr;",
                    "    void * data = nullptr;",
                    "};",
                    "struct ggml_init_params { size_t mem_size; void * mem_buffer; bool no_alloc; };",
                    "inline size_t ggml_tensor_overhead() { return sizeof(ggml_tensor); }",
                    "inline int64_t ggml_nelements(const ggml_tensor * t) { return t->ne[0]*t->ne[1]*t->ne[2]*t->ne[3]; }",
                    "inline bool ggml_is_contiguous(const ggml_tensor *) { return true; }",
                    "ggml_context * ggml_init(ggml_init_params);",
                    "void ggml_free(ggml_context *);",
                    "ggml_tensor * ggml_new_tensor_1d(ggml_context *, ggml_type, int64_t);",
                    "ggml_tensor * ggml_view_1d(ggml_context *, ggml_tensor *, int64_t, size_t);",
                ]),
                encoding="utf-8",
            )
            (tmp_path / "ggml-backend.h").write_text(
                NL.join([
                    "#pragma once",
                    '#include "ggml.h"',
                    "ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(ggml_context *, ggml_backend_t);",
                    "size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t);",
                    "void ggml_backend_buffer_free(ggml_backend_buffer_t);",
                    "const char * ggml_backend_name(ggml_backend_t);",
                    "void ggml_backend_synchronize(ggml_backend_t);",
                    "void ggml_backend_tensor_set(ggml_tensor *, const void *, size_t, size_t);",
                    "void ggml_backend_tensor_get(const ggml_tensor *, void *, size_t, size_t);",
                    "ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t, ggml_tensor *, void *);",
                ]),
                encoding="utf-8",
            )
            (tmp_path / "ggml-alloc.h").write_text("#pragma once\n", encoding="utf-8")

            res_probe_cpp = tmp_path / "residency_and_prime_probe.cpp"
            res_probe_cpp.write_text(
                NL.join([
                    '#include "moe_residency_codec.h"',
                    '#include "scheduler_slot_maps.h"',
                    "#include <cstdio>",
                    "#include <cstring>",
                    "#include <vector>",
                    "static std::vector<ggml_tensor *> g_created_tensors;",
                    "static std::vector<std::uint8_t> g_gpu_storage;",
                    "ggml_context * ggml_init(ggml_init_params) { return new ggml_context{1}; }",
                    "void ggml_free(ggml_context * c) { for (auto * t : g_created_tensors) delete t; g_created_tensors.clear(); delete c; }",
                    "ggml_tensor * ggml_new_tensor_1d(ggml_context *, ggml_type tp, int64_t n) {",
                    "    auto * t = new ggml_tensor(); t->type = tp; t->ne[0] = n;",
                    "    g_gpu_storage.assign(std::size_t(n) * 4u, 0);",
                    "    t->data = g_gpu_storage.data(); g_created_tensors.push_back(t); return t;",
                    "}",
                    "ggml_tensor * ggml_view_1d(ggml_context *, ggml_tensor * base, int64_t n, size_t off) {",
                    "    auto * t = new ggml_tensor(); t->type = base->type; t->ne[0] = n; t->view_src = base; t->view_offs = off;",
                    "    t->data = static_cast<std::uint8_t *>(base->data) + off; g_created_tensors.push_back(t); return t;",
                    "}",
                    "static int g_fake_buf = 1;",
                    "ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(ggml_context *, ggml_backend_t) { return &g_fake_buf; }",
                    "size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t) { return g_gpu_storage.size(); }",
                    "void ggml_backend_buffer_free(ggml_backend_buffer_t) {}",
                    "const char * ggml_backend_name(ggml_backend_t) { return \"MockCPU\"; }",
                    "void ggml_backend_synchronize(ggml_backend_t) {}",
                    "void ggml_backend_tensor_set(ggml_tensor * t, const void * src, size_t off, size_t sz) {",
                    "    std::memcpy(static_cast<std::uint8_t *>(t->data) + off, src, sz);",
                    "}",
                    "void ggml_backend_tensor_get(const ggml_tensor * t, void * dst, size_t off, size_t sz) {",
                    "    std::memcpy(dst, static_cast<const std::uint8_t *>(t->data) + off, sz);",
                    "}",
                    "ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t b, ggml_tensor * t, void * addr) {",
                    "    t->buffer = b; t->data = addr; return GGML_STATUS_SUCCESS;",
                    "}",
                    "int main(int argc, char ** argv) {",
                    "    if (argc < 2) return 1;",
                    "    const std::string res_file = std::string(argv[1]) + \"/moe-residency.bin\";",
                    "    std::vector<std::int32_t> entries(300);",
                    "    for (std::size_t i = 0; i < entries.size(); ++i) {",
                    "        std::uint32_t packed = static_cast<std::uint32_t>(i * 7u) | ((i % 2u) ? qwen_app::kMoeResidencyProtectedBit : 0u);",
                    "        entries[i] = static_cast<std::int32_t>(packed);",
                    "    }",
                    "    if (qwen_app::qwen_moe_residency_write_entries_with(",
                    "            res_file.c_str(), entries.data(), 100, 48, 512, 256,",
                    "            qwen_app::qwen_moe_portable_open, qwen_app::qwen_moe_portable_close)) return 2;",
                    "    if (!qwen_app::qwen_moe_residency_write_entries_with(",
                    "            res_file.c_str(), entries.data(), entries.size(), 48, 512, 256,",
                    "            qwen_app::qwen_moe_portable_open, qwen_app::qwen_moe_portable_close)) return 3;",
                    "    std::vector<std::int32_t> loaded;",
                    "    if (!qwen_app::qwen_moe_residency_read_entries_with(",
                    "            res_file.c_str(), 48, 512, loaded,",
                    "            qwen_app::qwen_moe_portable_open, qwen_app::qwen_moe_portable_close)) return 4;",
                    "    if (loaded != entries) return 5;",
                    "    if (qwen_app::qwen_moe_residency_read_entries_with(",
                    "            res_file.c_str(), 32, 512, loaded,",
                    "            qwen_app::qwen_moe_portable_open, qwen_app::qwen_moe_portable_close)) return 6;",
                    "    {",
                    "        FILE * fp = std::fopen(res_file.c_str(), \"r+b\");",
                    "        if (!fp) return 7;",
                    "        std::fseek(fp, long(sizeof(qwen_app::QwenMoeResidencyHeader) + 12), SEEK_SET);",
                    "        unsigned char b = 0; (void)std::fread(&b, 1, 1, fp); b ^= 0x5au;",
                    "        std::fseek(fp, long(sizeof(qwen_app::QwenMoeResidencyHeader) + 12), SEEK_SET);",
                    "        (void)std::fwrite(&b, 1, 1, fp); std::fclose(fp);",
                    "    }",
                    "    if (qwen_app::qwen_moe_residency_read_entries_with(",
                    "            res_file.c_str(), 48, 512, loaded,",
                    "            qwen_app::qwen_moe_portable_open, qwen_app::qwen_moe_portable_close)) return 8;",
                    "    std::vector<std::array<std::int32_t, 512>> cpu_maps(48);",
                    "    std::vector<ggml_tensor> src_tensors(48);",
                    "    std::vector<const ggml_tensor *> sources(49, nullptr);",
                    "    for (std::size_t l = 0; l < 48; ++l) {",
                    "        cpu_maps[l].fill(-1);",
                    "        cpu_maps[l][(l * 3) % 512] = static_cast<std::int32_t>(l * 10);",
                    "        src_tensors[l].data = cpu_maps[l].data();",
                    "        sources[l] = &src_tensors[l];",
                    "    }",
                    "    int fake_backend = 1;",
                    "    qwen_app::scheduler_slot_map_reuse.store(true);",
                    "    qwen_app::SchedulerSlotMaps ssm(&fake_backend, sources, 3712);",
                    "    std::vector<ggml_tensor> dst_tensors(48);",
                    "    for (std::size_t l = 0; l < 48; ++l) {",
                    "        if (!ssm.bind_before_allocation(&fake_backend, sources[l], &dst_tensors[l], 0)) return 9;",
                    "    }",
                    "    ssm.prime_from_sources();",
                    "    ssm.verify_completed();",
                    "    const auto uploads_before = qwen_app::scheduler_slot_map_counts[1];",
                    "    for (unsigned l = 0; l < 48; ++l) {",
                    "        if (!ssm.try_skip_unchanged(&fake_backend, l, sources[l], &dst_tensors[l])) return 10;",
                    "    }",
                    "    if (qwen_app::scheduler_slot_map_counts[1] != uploads_before) return 11;",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            res_probe_exe = tmp_path / "residency_and_prime_probe.exe"
            r_cc1 = subprocess.run(
                [clangxx, "-std=c++20", f"-I{tmp_path}", f"-I{ROOT / 'native/app'}", str(res_probe_cpp), "-o", str(res_probe_exe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc1.returncode, 0, r_cc1.stderr)
            r_run1 = subprocess.run([str(res_probe_exe), str(tmp_path)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run1.returncode, 0, f"rc={r_run1.returncode} stderr={r_run1.stderr}")

            # Probe 2: PrefixCacheHelper 12-slot "QWPXSSD1" NVMe SSD store
            ssd_dir = tmp_path / "ssd_px"
            (tmp_path / "llama.h").write_text(
                NL.join([
                    "#pragma once",
                    "#include <cstddef>",
                    "#include <cstdint>",
                    "using llama_token = int32_t;",
                    "using llama_pos = int32_t;",
                    "using llama_seq_id = int32_t;",
                    "using ggml_backend_buffer_type_t = void *;",
                    "constexpr llama_token LLAMA_TOKEN_NULL = -1;",
                    "constexpr uint32_t LLAMA_STATE_SEQ_FLAGS_NONE = 0;",
                    "struct llama_model {};",
                    "struct llama_context {};",
                    "struct llama_vocab {};",
                    "struct llama_sampler {};",
                    "struct llama_memory_i {};",
                    "using llama_memory_t = llama_memory_i *;",
                    "struct llama_token_data { llama_token id; float logit; float p; };",
                    "struct llama_model_params {};",
                    "struct llama_context_params {};",
                    "enum llama_process_type { LLAMA_PROCESS_TYPE_DECODE = 0 };",
                    "int32_t llama_tokenize(const llama_vocab *, const char *, int32_t, llama_token *, int32_t, bool, bool);",
                    "size_t llama_state_seq_get_size_ext(llama_context *, llama_seq_id, uint32_t);",
                    "size_t llama_state_seq_get_data_ext(llama_context *, uint8_t *, size_t, llama_seq_id, uint32_t);",
                    "size_t llama_state_seq_set_data_ext(llama_context *, const uint8_t *, size_t, llama_seq_id, uint32_t);",
                    "int32_t llama_vocab_n_tokens(const llama_vocab *);",
                    "llama_memory_t llama_get_memory(const llama_context *);",
                    "llama_pos llama_memory_seq_pos_min(llama_memory_t, llama_seq_id);",
                    "llama_pos llama_memory_seq_pos_max(llama_memory_t, llama_seq_id);",
                    "void llama_memory_clear(llama_memory_t, bool);",
                    "void llama_sampler_reset(llama_sampler *);",
                    "void llama_synchronize(llama_context *);",
                    "uint32_t llama_n_ctx(const llama_context *);",
                ]),
                encoding="utf-8",
            )
            (tmp_path / "llama-batch.h").write_text(
                NL.join([
                    "#pragma once",
                    '#include "llama.h"',
                    "#include <vector>",
                    "struct llama_batch_ext { std::vector<llama_token> tokens; };",
                    "bool llama_batch_ext_set_output_logits(llama_batch_ext *, int32_t, bool);",
                ]),
                encoding="utf-8",
            )
            ssd_probe_cpp = tmp_path / "ssd_prefix_probe.cpp"
            ssd_probe_cpp.write_text(
                NL.join([
                    "#define QWEN_API_OPTIM_NO_WRAP 1",
                    '#include "qwen_api_optim.h"',
                    "#include <cstdio>",
                    "#include <cstring>",
                    "static llama_pos g_min_pos = 0, g_max_pos = -1;",
                    "int32_t llama_tokenize(const llama_vocab *, const char *, int32_t, llama_token *, int32_t, bool, bool) { return 0; }",
                    "size_t llama_state_seq_get_size_ext(llama_context *, llama_seq_id, uint32_t) { return 524288u; }",
                    "size_t llama_state_seq_get_data_ext(llama_context *, uint8_t * dst, size_t sz, llama_seq_id, uint32_t) {",
                    "    std::memset(dst, static_cast<int>(g_max_pos & 0xff), sz);",
                    "    return sz;",
                    "}",
                    "size_t llama_state_seq_set_data_ext(llama_context *, const uint8_t * src, size_t sz, llama_seq_id, uint32_t) {",
                    "    g_min_pos = 0;",
                    "    g_max_pos = static_cast<llama_pos>(src[1]) | (static_cast<llama_pos>(src[2]) << 8);",
                    "    return sz;",
                    "}",
                    "int32_t llama_vocab_n_tokens(const llama_vocab *) { return 16; }",
                    "llama_memory_t llama_get_memory(const llama_context *) { return nullptr; }",
                    "llama_pos llama_memory_seq_pos_min(llama_memory_t, llama_seq_id) { return g_min_pos; }",
                    "llama_pos llama_memory_seq_pos_max(llama_memory_t, llama_seq_id) { return g_max_pos; }",
                    "void llama_memory_clear(llama_memory_t, bool) { g_min_pos = -1; g_max_pos = -1; }",
                    "void llama_sampler_reset(llama_sampler *) {}",
                    "void llama_synchronize(llama_context *) {}",
                    "uint32_t llama_n_ctx(const llama_context *) { return 2048; }",
                    "static void seed_slot(qwen_api_opt::PrefixSlot & s, std::size_t n_tok, std::uint8_t kind, bool canon32, bool logits, std::uint64_t tick) {",
                    "    s.invalidate();",
                    "    s.tokens.resize(n_tok);",
                    "    for (std::size_t i = 0; i < n_tok; ++i) s.tokens[i] = static_cast<llama_token>(100 + i);",
                    "    s.state_size = 524288u;",
                    "    (void)s.state_buf.ensure(s.state_size, 0);",
                    "    std::memset(s.state_buf.data(), static_cast<int>(n_tok & 0xffu), s.state_size);",
                    "    const llama_pos pmax = static_cast<llama_pos>(n_tok - 1);",
                    "    s.state_buf.data()[1] = static_cast<std::uint8_t>(pmax & 0xff);",
                    "    s.state_buf.data()[2] = static_cast<std::uint8_t>((pmax >> 8) & 0xff);",
                    "    if (logits) {",
                    "        s.logits_count = 16u;",
                    "        (void)s.logits_buf.ensure(16u * sizeof(float), 0);",
                    "        auto * lg = reinterpret_cast<float *>(s.logits_buf.data());",
                    "        for (int i = 0; i < 16; ++i) lg[i] = float(i) + 0.25f;",
                    "        s.has_logits = true;",
                    "    }",
                    "    s.canonical_32 = canon32;",
                    "    s.kind = kind;",
                    "    s.min_pos = 0;",
                    "    s.max_pos = pmax;",
                    "    s.last_used = tick;",
                    "    s.valid = true;",
                    "}",
                    "int main(int argc, char ** argv) {",
                    "    if (argc < 2) return 1;",
                    "    const std::string dir = argv[1];",
                    "    {",
                    "        qwen_app::PrefixCacheHelper c1;",
                    "        c1.configure_ssd_store(dir, true, 2048u, 128u, false);",
                    "        seed_slot(c1.slots_[0], 40, 2, false, true, 1);",
                    "        if (c1.persist_one_dirty_slot_if_any()) return 2;",
                    "        seed_slot(c1.slots_[1], 192, 1, true, false, 2);",
                    "        seed_slot(c1.slots_[2], 246, 2, false, true, 3);",
                    "        if (!c1.persist_one_dirty_slot_if_any()) return 3;",
                    "        if (!c1.persist_one_dirty_slot_if_any()) return 4;",
                    "        if (c1.persist_one_dirty_slot_if_any()) return 5;",
                    "        if (c1.stats.ssd_saves != 2 || c1.stats.ssd_indexed_entries != 2) return 6;",
                    "    }",
                    "    {",
                    "        qwen_app::PrefixCacheHelper c_mismatch;",
                    "        c_mismatch.configure_ssd_store(dir, true, 2048u, 32u, false);",
                    "        if (c_mismatch.stats.ssd_indexed_entries != 0) return 7;",
                    "    }",
                    "    {",
                    "        qwen_app::PrefixCacheHelper c2;",
                    "        c2.configure_ssd_store(dir, true, 2048u, 128u, false);",
                    "        if (c2.valid_slot_count() != 0 || c2.stats.ssd_indexed_entries != 2) return 8;",
                    "        auto * s0 = c2.promote_ssd_slot_to_ram(0);",
                    "        auto * s1 = c2.promote_ssd_slot_to_ram(1);",
                    "        if (!s0 || !s1 || c2.stats.ssd_hits != 2 || c2.valid_slot_count() != 2) return 9;",
                    "        if (s0->tokens.size() != 246 || !s0->has_logits || s1->tokens.size() != 192 || !s1->canonical_32) return 10;",
                    "    }",
                    "    {",
                    "        const std::string px0 = dir + \"/px-00.bin\";",
                    "        FILE * fp = std::fopen(px0.c_str(), \"r+b\");",
                    "        if (!fp) return 11;",
                    "        std::fseek(fp, -128L, SEEK_END);",
                    "        unsigned char b = 0; (void)std::fread(&b, 1, 1, fp); b ^= 0xffu;",
                    "        std::fseek(fp, -128L, SEEK_END);",
                    "        (void)std::fwrite(&b, 1, 1, fp); std::fclose(fp);",
                    "        qwen_app::PrefixCacheHelper c3;",
                    "        c3.configure_ssd_store(dir, true, 2048u, 128u, false);",
                    "        if (c3.promote_ssd_slot_to_ram(0) != nullptr) return 12;",
                    "        if (c3.stats.ssd_indexed_entries != 1) return 13;",
                    "    }",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            ssd_probe_exe = tmp_path / "ssd_prefix_probe.exe"
            r_cc2 = subprocess.run(
                [
                    clangxx,
                    "-std=c++20",
                    f"-I{tmp_path}",
                    f"-I{ROOT / 'native/app'}",
                    f"-I{ROOT / 'native/qwen_flash_next'}",
                    str(ssd_probe_cpp),
                    "-o",
                    str(ssd_probe_exe),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc2.returncode, 0, r_cc2.stderr)
            r_run2 = subprocess.run([str(ssd_probe_exe), str(ssd_dir)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run2.returncode, 0, f"rc={r_run2.returncode} stderr={r_run2.stderr}")

    def test_qsa_single_sentinel_and_decode_pair_joining_contracts(self) -> None:
        synth_pt = NL.join([
            "#include <cinttypes>",
            "void build_qkvz() {",
            "    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);",
            "    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);",
            '    cb(qkv_mixed, "linear_attn_qkv_mixed", il);',
            "",
            "    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);",
            "}",
            "void build_linear() {",
            "    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);",
            "    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);",
            '    cb(beta, "beta", il);',
            "",
            "    beta = ggml_sigmoid(ctx0, beta);",
            '    cb(beta, "beta_sigmoid", il);',
            "",
            "    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);",
            "}",
            "void build_qsa() {",
            "    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);",
            "    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);",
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
            "}",
            "void build_attn() {",
            "    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]",
            "    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);",
            "}",
            "void build_ffn_layer() {",
            "        ggml_tensor * ffn_shexp =",
            "            build_ffn(cur,",
            "                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,",
            "                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,",
            "                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,",
            "                NULL,",
            "                LLM_FFN_SILU, LLM_FFN_PAR, il);",
            "}",
            "ggml_tensor * llama_model_qwen4exp::graph::build_ple(",
            "        llm_graph_input_rs * inp, ggml_tensor * emb, ggml_tensor * hidden, int il) {",
            "    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);",
            "    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);",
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
            "}",
        ])
        out_full = builder.transform_model_graph_qsa_and_decode_pairs(
            builder.transform_model_graph_ple_fusion(synth_pt)
        )
        self.assertNotIn("ggml_cumsum", out_full)
        self.assertIn("ggml_new_tensor_3d(ctx0, kq_mask->type, 1, n_kv + 1, n_tokens)", out_full)
        for suffix in ("joined_gate", "joined_beta", "joined_ik", "joined_wv", "joined_up_shexp"):
            self.assertIn(f'"{suffix}"', out_full)
        self.assertEqual(out_full.count('#include "ple_precast_fusion.inc"'), 1)
        with self.assertRaises(ValueError):
            builder.transform_model_graph_qsa_and_decode_pairs(
                builder.transform_model_graph_ple_fusion(synth_pt).replace("ggml_cumsum", "missing_cumsum")
            )

        clangxx = find_host_clangxx()
        if not clangxx:
            self.skipTest("Host clang++ not available")
        env = os.environ.copy()
        clang_dir = str(Path(clangxx).parent)
        env["PATH"] = clang_dir + os.pathsep + env.get("PATH", "")

        helper_start = out_full.index("template <typename HdmdPtr>")
        helper_end = out_full.index("\nvoid build_qkvz()")
        helper_src = out_full[helper_start:helper_end]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probe_cpp = tmp_path / "pair_join_probe.cpp"
            probe_cpp.write_text(
                NL.join([
                    "#include <cassert>",
                    "#include <cstddef>",
                    "#include <cstdint>",
                    "#include <cstdio>",
                    "#include <cstring>",
                    "#include <set>",
                    "#include <vector>",
                    "#define GGML_ASSERT(x) assert(x)",
                    "enum ggml_type { GGML_TYPE_F32 = 0, GGML_TYPE_Q4_0 = 2, GGML_TYPE_Q8_0 = 8 };",
                    "struct MockBuf { std::uint8_t * base; std::size_t size; };",
                    "using ggml_backend_buffer_t = MockBuf *;",
                    "struct ggml_tensor {",
                    "    ggml_type type = GGML_TYPE_Q8_0;",
                    "    std::int64_t ne[4]{32, 1, 1, 1};",
                    "    bool contig = true;",
                    "    ggml_backend_buffer_t buffer = nullptr;",
                    "    void * data = nullptr;",
                    "    std::uint32_t flags = 7u;",
                    "    char name[64] = \"w1\";",
                    "};",
                    "struct ggml_context { std::vector<ggml_tensor *> created; ~ggml_context() { for (auto * t : created) delete t; } };",
                    "bool ggml_is_contiguous(const ggml_tensor * t) { return t->contig; }",
                    "void * ggml_backend_buffer_get_base(ggml_backend_buffer_t b) { return b->base; }",
                    "std::size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t b) { return b->size; }",
                    "std::size_t ggml_nbytes(const ggml_tensor * t) {",
                    "    const std::size_t blk = (t->type == GGML_TYPE_Q4_0) ? 18u : 34u;",
                    "    return (static_cast<std::size_t>(t->ne[0]) / 32u) * blk * static_cast<std::size_t>(t->ne[1]);",
                    "}",
                    "ggml_tensor * ggml_new_tensor_2d(ggml_context * c, ggml_type tp, std::int64_t n0, std::int64_t n1) {",
                    "    auto * t = new ggml_tensor(); t->type = tp; t->ne[0] = n0; t->ne[1] = n1; c->created.push_back(t); return t;",
                    "}",
                    "void ggml_format_name(ggml_tensor * t, const char * fmt, const char * a, const char * b) {",
                    "    std::snprintf(t->name, sizeof(t->name), fmt, a, b);",
                    "}",
                    helper_src,
                    "struct MockHdmd { std::set<const ggml_tensor *> rot; };",
                    "int main() {",
                    "    std::vector<std::uint8_t> arena(4096, 0);",
                    "    MockBuf buf1{arena.data(), arena.size()};",
                    "    MockBuf buf2{arena.data(), arena.size()};",
                    "    ggml_context ctx;",
                    "    MockHdmd * no_hdmd = nullptr;",
                    "    ggml_tensor a{}, b{};",
                    "    a.type = GGML_TYPE_Q8_0; a.ne[0] = 64; a.ne[1] = 4; a.buffer = &buf1; a.data = arena.data() + 128;",
                    "    b.type = GGML_TYPE_Q8_0; b.ne[0] = 64; b.ne[1] = 6; b.buffer = &buf1; b.data = arena.data() + 128 + ggml_nbytes(&a);",
                    "    ggml_tensor * j = qwen_try_join_adjacent_2d_weights(&ctx, &a, &b, true, no_hdmd, \"joined_test\");",
                    "    if (!j || j->ne[0] != 64 || j->ne[1] != 10 || j->data != a.data || j->buffer != &buf1) return 1;",
                    "    // Non-adjacent pointer fails closed.",
                    "    b.data = static_cast<std::uint8_t *>(b.data) + 34;",
                    "    if (qwen_try_join_adjacent_2d_weights(&ctx, &a, &b, true, no_hdmd, \"joined_test\") != nullptr) return 2;",
                    "    b.data = arena.data() + 128 + ggml_nbytes(&a);",
                    "    // Mismatched type, different buffer, active LoRA, Hadamard rotation, and buffer overflow fail closed.",
                    "    b.type = GGML_TYPE_Q4_0;",
                    "    if (qwen_try_join_adjacent_2d_weights(&ctx, &a, &b, true, no_hdmd, \"joined_test\") != nullptr) return 3;",
                    "    b.type = GGML_TYPE_Q8_0; b.buffer = &buf2;",
                    "    if (qwen_try_join_adjacent_2d_weights(&ctx, &a, &b, true, no_hdmd, \"joined_test\") != nullptr) return 4;",
                    "    b.buffer = &buf1;",
                    "    if (qwen_try_join_adjacent_2d_weights(&ctx, &a, &b, false, no_hdmd, \"joined_test\") != nullptr) return 5;",
                    "    MockHdmd hd; hd.rot.insert(&b);",
                    "    if (qwen_try_join_adjacent_2d_weights(&ctx, &a, &b, true, &hd, \"joined_test\") != nullptr) return 6;",
                    "    buf1.size = 128 + ggml_nbytes(&a) + ggml_nbytes(&b) - 1;",
                    "    if (qwen_try_join_adjacent_2d_weights(&ctx, &a, &b, true, no_hdmd, \"joined_test\") != nullptr) return 7;",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_exe = tmp_path / "pair_join_probe.exe"
            r_cc = subprocess.run(
                [clangxx, "-std=c++20", str(probe_cpp), "-o", str(probe_exe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)
            r_run = subprocess.run([str(probe_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run.returncode, 0, f"rc={r_run.returncode} stderr={r_run.stderr}")

    def test_inplace_recurrent_state_view_and_zero_copy_decode_views(self) -> None:
        synth_graph = NL.join([
            "void rs_set() {",
            "    if (s_copy) {",
            "        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));",
            "    }",
            "}",
            "bool rs_reuse() {",
            "    bool res = true;",
            "    res &= rs_z == mctx->get_rs_z();",
            "    return res;",
            "}",
            "void hyb1_set() {",
            "    if (inp_rs->s_copy) {",
            "        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));",
            "    }",
            "}",
            "bool hyb1_reuse() {",
            "    bool res = true;",
            "    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();",
            "    return res;",
            "}",
            "void hyb2_set() {",
            "    if (inp_rs->s_copy) {",
            "        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));",
            "    }",
            "}",
            "bool hyb2_reuse() {",
            "    bool res = true;",
            "    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();",
            "    return res;",
            "}",
            "void hyb3_set() {",
            "    if (inp_rs->s_copy) {",
            "        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));",
            "    }",
            "}",
            "bool hyb3_reuse() {",
            "    bool res = true;",
            "    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();",
            "    return res;",
            "}",
            "void build_rs_inp() {",
            '    ggml_set_name(inp->s_copy, "rs_s_copy");',
            "}",
            "ggml_tensor * build_rs_fn() {",
            "    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);",
            "    return states;",
            "}",
        ])
        out_graph = builder.transform_graph_inplace_recurrent_state_view(synth_graph)
        self.assertEqual(out_graph.count("if (s_copy && s_copy->buffer) {"), 1)
        self.assertEqual(out_graph.count("if (inp_rs->s_copy && inp_rs->s_copy->buffer) {"), 3)
        self.assertEqual(out_graph.count("res &= (prev_hyb_rs_self == next_hyb_rs_self);"), 3)
        self.assertIn('"rs_s_copy_self"', out_graph)
        self.assertIn("ggml_tensor * direct_state = ggml_view_2d(", out_graph)
        with self.assertRaises(ValueError):
            builder.transform_graph_inplace_recurrent_state_view(
                synth_graph.replace("if (inp_rs->s_copy) {", "if (missing_s_copy) {", 1)
            )

        synth_views = NL.join([
            "void hc_mix() {",
            "    ggml_tensor * lo=joined_result ? ggml_cont(ctx0,ggml_view_2d(ctx0,joined_result,w_down->ne[1],nt,joined_result->nb[1],0)) : build_lora_mm(w_down,xn);",
            "        *inject=joined_result ? ggml_cont(ctx0,ggml_view_2d(ctx0,joined_result,hc,nt,joined_result->nb[1],w_down->ne[1]*sizeof(float))) : build_lora_mm(w_inject,xn);",
            "}",
            "void ple_fn() {",
            "        ggml_tensor * shifted = ggml_cont(ctx0,",
            "                ggml_transpose(ctx0,",
            "                        ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,",
            "                                padded->nb[1], padded->nb[2],",
            "                                ggml_row_size(padded->type, start))));",
            "    conv_out = ggml_reshape_3d(ctx0, ggml_cont(ctx0, conv_out), n_embd, hc, n_tokens);",
            "}",
            "void qsa_pool_fn() {",
            "        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);",
            "        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);",
            "}",
        ])
        out_views = builder.transform_model_graph_zero_copy_decode_views(synth_views)
        self.assertIn("nt == 1 ? ggml_view_2d(ctx0,joined_result,w_down->ne[1],1", out_views)
        self.assertIn("nt == 1 ? ggml_view_2d(ctx0,joined_result,hc,1", out_views)
        self.assertIn("conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);", out_views)
        self.assertIn("if (n_seq_tokens > 1) {\n            shifted = ggml_cont(ctx0, shifted);\n        }", out_views)
        self.assertIn("n_new == 1 ? slice : ggml_cont(ctx0, slice)", out_views)
        with self.assertRaises(ValueError):
            builder.transform_model_graph_zero_copy_decode_views(
                synth_views.replace("ggml_cont(ctx0, conv_out)", "conv_out")
            )

    def test_persistent_descriptors_spinkick_and_moe3968_contracts(self) -> None:
        import hashlib
        import json

        synth_cache_slots = NL.join([
            "void init_slots() {",
            "    while (g.n_slots < max_slots && g.n_slots < 3712 && alloc_size(g, g.n_slots + 1) <= budget) {",
            "        g.n_slots++;",
            "    }",
            "    g_qwen_moe_actual_slots.store(std::uint32_t(g.n_slots), std::memory_order_relaxed);",
            "}",
            "void reset_slots() {",
            "    if(groups[0].banks.size()!=3||(groups[0].n_slots!=3072&&groups[0].n_slots!=3712)) throw 1;",
            "}",
            "void select_slots(unsigned slots) {",
            "    if((slots!=3072&&slots!=3712)||!resident_reuse_enabled||!resident_reuse_owner||resident_reuse_thread!=std::this_thread::get_id()) throw 2;",
            "}",
        ])
        out_slots = builder.transform_cache_expanded_moe_slots(synth_cache_slots)
        self.assertIn("g.n_slots < 3968", out_slots)
        self.assertIn("output_Q8_selected_slots = unsigned(g.n_slots);", out_slots)
        self.assertIn("groups[0].n_slots<3072||groups[0].n_slots>3968", out_slots)
        self.assertIn("slots<3072||slots>3968", out_slots)
        with self.assertRaises(ValueError):
            builder.transform_cache_expanded_moe_slots(synth_cache_slots, max_active_slots=6145)
        with self.assertRaises(ValueError):
            builder.transform_cache_expanded_moe_slots(synth_cache_slots.replace("3712", "2048", 1))

        # Verify native/driver/source-provenance.json records every tracked native/driver source file and change note.
        prov = json.loads((ROOT / "native/driver/source-provenance.json").read_text(encoding="utf-8"))
        for fname in prov["source_files"]:
            self.assertTrue((ROOT / "native/driver" / fname).is_file(), f"missing {fname}")
        self.assertTrue(any("kick_impl32.c" in item for item in prov.get("changes", [])))
        kick_txt = (ROOT / "native/driver/kick_impl32.c").read_text(encoding="utf-8")
        self.assertIn("radv_ps5_kick_fast_pending", kick_txt)

        ld_vk = builder.build_link_command(
            ["ld.lld.exe", "--wrap=llama_process", "D:/old/c740a85da42629f1-vulkan-completed-upload.o", "-o", "D:/old/pie.elf"],
            Path("D:/out/entry.o"),
            Path("D:/out/pie.elf"),
            {},
            vk_buffers_obj=Path("D:/out/vk_buffers.o"),
        )
        self.assertIn("--wrap=_ZN8qwen_app18DeviceBufferBudget7reserveEm", ld_vk)
        self.assertIn("--wrap=ggml_backend_sched_graph_compute_async", ld_vk)
        self.assertIn("--wrap=_Z21ggml_vk_graph_cleanupP23ggml_backend_vk_context", ld_vk)

        clangxx = find_host_clangxx()
        if not clangxx:
            return
        env = os.environ.copy()
        env["PATH"] = str(Path(clangxx).parent) + os.pathsep + env.get("PATH", "")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probe_cpp = tmp_path / "reset_3968_probe.cpp"
            probe_cpp.write_text(
                NL.join([
                    '#include "resident_output_q8_cache_reset.h"',
                    "#include <array>",
                    "#include <vector>",
                    "struct MockLru {",
                    "    int n_slots = 0, n_expert = 512;",
                    "    std::vector<int *> slot_map;",
                    "    std::vector<int> key_of, prev, next;",
                    "    std::vector<bool> is_protected, seen;",
                    "    void init(int layers, int ne, int ns, int) {",
                    "        n_expert = ne; n_slots = ns;",
                    "        slot_map.assign(layers, nullptr);",
                    "        key_of.assign(ns, -1); prev.assign(ns, -1); next.assign(ns, -1);",
                    "        is_protected.assign(ns, false); seen.assign(ne, false);",
                    "    }",
                    "};",
                    "int main() {",
                    "    std::array<std::array<int, 512>, 48> maps;",
                    "    for (auto & m : maps) m.fill(-1);",
                    "    MockLru lru; lru.init(49, 512, 3968, 48);",
                    "    for (int i = 0; i < 48; ++i) lru.slot_map[i] = maps[i].data();",
                    "    maps[0][7] = 3967; lru.key_of[3967] = 7;",
                    "    if (qwen_app::reset_resident_output_Q8_cache(lru, 48, 3968) != 1) return 1;",
                    "    if (maps[0][7] != -1 || lru.n_slots != 3968) return 2;",
                    "    bool threw = false;",
                    "    try { (void)qwen_app::reset_resident_output_Q8_cache(lru, 48, 3969); } catch (...) { threw = true; }",
                    "    return threw ? 0 : 3;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_exe = tmp_path / "reset_3968_probe.exe"
            r_cc = subprocess.run(
                [clangxx, "-std=c++20", "-I", str(ROOT / "native/app"), str(probe_cpp), "-o", str(probe_exe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)
            r_run = subprocess.run([str(probe_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run.returncode, 0, f"rc={r_run.returncode} stderr={r_run.stderr}")

    def test_wave64_gdn_fusion_ub128_async_decode_and_uma64m_contracts(self) -> None:
        synth_pt = NL.join([
            "void build_trunk() {",
            "    ggml_tensor * inp_pos     = build_inp_pos();",
            "    ggml_tensor * inp_out_ids = build_inp_out_ids();",
            "",
            "    // the wide residual starts as hc identical copies of the embedding",
            "    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);",
            '    cb(res->t_h_nextn, crop_hidden ? "h_nextn_full" : "h_nextn", -1);',
            "    ggml_build_forward_expand(gf, res->t_h_nextn);",
            "",
            "    if (crop_after_nextn(inp_out_ids) || (inp_out_ids && n_outputs < n_tokens)) {",
            "    }",
            "}",
            "ggml_tensor * build_norm_gated() {",
            "    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);",
            "    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);",
            "",
            "    return ggml_mul(ctx0, normalized, gated);",
            "}",
            "void build_gdn() {",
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
            "    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);",
            "}",
        ])
        out_gdn = builder.transform_model_graph_skip_zero_output_head(
            builder.transform_model_graph_wave64_gdn_fusion(synth_pt)
        )
        self.assertIn("qwen_rng_128_%d", out_gdn)
        self.assertIn("qwen_gdn_gt_%d", out_gdn)
        self.assertIn("qwen_gdn_ip_%d", out_gdn)
        self.assertIn("qwen_gdn_cs1_%d", out_gdn)
        self.assertIn("qwen_gdn_csl_%d", out_gdn)
        self.assertIn("ggml_tensor * inp_out_ids = n_outputs > 0 ? build_inp_out_ids() : nullptr;", out_gdn)
        self.assertIn("if (n_outputs == 0) {", out_gdn)
        with self.assertRaises(ValueError):
            builder.transform_model_graph_wave64_gdn_fusion(synth_pt.replace("build_recurrent_attn", "missing_attn"))
        with self.assertRaises(ValueError):
            builder.transform_model_graph_wave64_gdn_fusion(synth_pt.replace("build_gdn_l2_norm", "missing_l2"))
        with self.assertRaises(ValueError):
            builder.transform_model_graph_skip_zero_output_head(synth_pt.replace("build_inp_out_ids()", "missing_ids()"))

        synth_vk_buf = NL.join([
            '#include "ggml-vulkan-common.h"',
            "void ggml_vk_buffer_read_2d(vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height) {",
            '    VK_LOG_DEBUG("ggml_vk_buffer_read_2d(" << src->buffer << ", " << offset << ", " << width << ", " << height << ")");',
            "}",
        ])
        out_vk_buf = builder.transform_vk_buffers_uma_stream_read(synth_vk_buf)
        self.assertIn("constexpr uint32_t kQwenTotalPrewarmedDescSets = 16384u;", out_vk_buf)
        self.assertIn("width <= ggml_app_transfer_limit / height", out_vk_buf)
        self.assertIn("bool qwen_vk_backend_is_gpu_idle(ggml_backend_t backend) noexcept", out_vk_buf)
        self.assertIn('#include "qwen_vk_fused_hooks.inc"', out_vk_buf)
        self.assertNotIn("src->device->serialize_submissions && vk_ctx->last_total_flops != 0", out_vk_buf)
        self.assertTrue((ROOT / "native/app/qwen_vk_fused_hooks.inc").is_file())

        ld_vk = builder.build_link_command(
            ["ld.lld.exe", "--wrap=llama_process", "D:/old/c740a85da42629f1-vulkan-completed-upload.o", "-o", "D:/old/pie.elf"],
            Path("D:/out/entry.o"),
            Path("D:/out/pie.elf"),
            {},
            vk_buffers_obj=Path("D:/out/vk_buffers.o"),
        )
        for wf in (
            "--wrap=_Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_",
            "--wrap=_Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi",
            "--wrap=_Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi",
            "--wrap=_Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_",
        ):
            self.assertIn(wf, ld_vk)

        ws = Path.home() / "ps5-ai"
        if (ws / "toolchain/shaderc-clang64/clang64/bin/glslc.exe").is_file() and (
            ws / "toolchain/msys-clang64/clang64/bin/spirv-val.exe"
        ).is_file():
            with tempfile.TemporaryDirectory() as tmp_spv:
                hdr_out = builder.build_ps5_gdn_fused_spv_header(ws, ROOT / "native/app", Path(tmp_spv), os.environ.copy())
                hdr_txt = hdr_out.read_text(encoding="utf-8")
                self.assertIn("qwen_ps5_gdn_gates_spv", hdr_txt)
                self.assertIn("qwen_ps5_gdn_inplace_spv", hdr_txt)
                self.assertIn("qwen_ps5_rms_norm_gated128_spv", hdr_txt)
                self.assertIn("qwen_ps5_gdn_conv_silu_l2_spv", hdr_txt)
                self.assertIn("qwen_ps5_gdn_conv_silu_l2_dec1_spv", hdr_txt)

        clangxx = find_host_clangxx()
        if not clangxx:
            return
        env = os.environ.copy()
        env["PATH"] = str(Path(clangxx).parent) + os.pathsep + env.get("PATH", "")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "llama.h").write_text(
                NL.join([
                    "#pragma once",
                    "#include <cstddef>",
                    "#include <cstdint>",
                    "using llama_token = int32_t;",
                    "using llama_pos = int32_t;",
                    "using llama_seq_id = int32_t;",
                    "using ggml_backend_buffer_type_t = void *;",
                    "constexpr llama_token LLAMA_TOKEN_NULL = -1;",
                    "constexpr uint32_t LLAMA_STATE_SEQ_FLAGS_NONE = 0;",
                    "struct llama_model {};",
                    "struct llama_context {};",
                    "struct llama_vocab {};",
                    "struct llama_sampler {};",
                    "struct llama_memory_i {};",
                    "using llama_memory_t = llama_memory_i *;",
                    "struct llama_token_data { llama_token id; float logit; float p; };",
                    "struct llama_model_params {};",
                    "struct llama_context_params {};",
                    "enum llama_process_type { LLAMA_PROCESS_TYPE_DECODE = 0 };",
                    "int32_t llama_tokenize(const llama_vocab *, const char *, int32_t, llama_token *, int32_t, bool, bool);",
                    "size_t llama_state_seq_get_size_ext(llama_context *, llama_seq_id, uint32_t);",
                    "size_t llama_state_seq_get_data_ext(llama_context *, uint8_t *, size_t, llama_seq_id, uint32_t);",
                    "size_t llama_state_seq_set_data_ext(llama_context *, const uint8_t *, size_t, llama_seq_id, uint32_t);",
                    "int32_t llama_vocab_n_tokens(const llama_vocab *);",
                    "llama_memory_t llama_get_memory(const llama_context *);",
                    "llama_pos llama_memory_seq_pos_min(llama_memory_t, llama_seq_id);",
                    "llama_pos llama_memory_seq_pos_max(llama_memory_t, llama_seq_id);",
                    "void llama_memory_clear(llama_memory_t, bool);",
                    "void llama_sampler_reset(llama_sampler *);",
                    "void llama_synchronize(llama_context *);",
                    "uint32_t llama_n_ctx(const llama_context *);",
                ]),
                encoding="utf-8",
            )
            (tmp_path / "llama-batch.h").write_text(
                NL.join([
                    "#pragma once",
                    '#include "llama.h"',
                    "#include <vector>",
                    "struct llama_batch_ext {",
                    "    std::vector<llama_token> tokens;",
                    "    std::vector<bool> logits;",
                    "};",
                    "inline bool llama_batch_ext_set_output_logits(llama_batch_ext * b, int32_t i, bool v) {",
                    "    if (!b || i < 0 || static_cast<std::size_t>(i) >= b->logits.size()) return false;",
                    "    b->logits[static_cast<std::size_t>(i)] = v;",
                    "    return true;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_cpp = tmp_path / "f1_f2_f4_probe.cpp"
            probe_cpp.write_text(
                NL.join([
                    '#include "qwen_api_optim.h"',
                    "#include <stdexcept>",
                    "#include <vector>",
                    "static std::vector<bool> g_seen_logits;",
                    'extern "C" int32_t __real_llama_process(llama_context *, llama_process_type, llama_batch_ext * b) {',
                    "    g_seen_logits = b->logits;",
                    "    return 0;",
                    "}",
                    "int32_t llama_tokenize(const llama_vocab *, const char *, int32_t, llama_token *, int32_t, bool, bool) { return 0; }",
                    "size_t llama_state_seq_get_size_ext(llama_context *, llama_seq_id, uint32_t) { return 0; }",
                    "size_t llama_state_seq_get_data_ext(llama_context *, uint8_t *, size_t, llama_seq_id, uint32_t) { return 0; }",
                    "size_t llama_state_seq_set_data_ext(llama_context *, const uint8_t *, size_t, llama_seq_id, uint32_t) { return 0; }",
                    "int32_t llama_vocab_n_tokens(const llama_vocab *) { return 16; }",
                    "llama_memory_t llama_get_memory(const llama_context *) { return nullptr; }",
                    "llama_pos llama_memory_seq_pos_min(llama_memory_t, llama_seq_id) { return 0; }",
                    "llama_pos llama_memory_seq_pos_max(llama_memory_t, llama_seq_id) { return 0; }",
                    "void llama_memory_clear(llama_memory_t, bool) {}",
                    "void llama_sampler_reset(llama_sampler *) {}",
                    "void llama_synchronize(llama_context *) {}",
                    "uint32_t llama_n_ctx(const llama_context *) { return 2048; }",
                    "int main() {",
                    "    std::uint8_t ser = 1u;",
                    "    qwen_app::g_vk_serialize_submissions_ptr.store(&ser);",
                    "    // 1. DecodeAsyncGuard toggles serialize_submissions to 0 and restores 1 even on exception.",
                    "    try {",
                    "        qwen_api_opt::DecodeAsyncGuard dg;",
                    "        if (ser != 0u) return 1;",
                    '        throw std::runtime_error("decode_unwind");',
                    "    } catch (const std::runtime_error &) {}",
                    "    if (ser != 1u) return 2;",
                    "    // 2. Non-final PrefillGuard (need_last_logit=false) zeroes all output_logits and restores true after call.",
                    "    llama_batch_ext b{ {10, 11, 12, 13}, {true, true, true, true} };",
                    "    {",
                    "        qwen_api_opt::PrefillGuard pg(4, false);",
                    "        if (ser != 0u) return 3;",
                    "        if (__wrap_llama_process(nullptr, LLAMA_PROCESS_TYPE_DECODE, &b) != 0) return 4;",
                    "        if (g_seen_logits != std::vector<bool>{false, false, false, false}) return 5;",
                    "        if (b.logits != std::vector<bool>{true, true, true, true}) return 6;",
                    "    }",
                    "    if (ser != 1u || !qwen_api_opt::in_prefill_need_last_logit.load()) return 7;",
                    "    // 3. Final PrefillGuard (need_last_logit=true) selects only the final token logit.",
                    "    {",
                    "        qwen_api_opt::PrefillGuard pg(4, true);",
                    "        if (__wrap_llama_process(nullptr, LLAMA_PROCESS_TYPE_DECODE, &b) != 0) return 8;",
                    "        if (g_seen_logits != std::vector<bool>{false, false, false, true}) return 9;",
                    "    }",
                    "    // 4. Width-4 PLD: 4/8/12-gram draft_extensions and 8/12-gram post-MTP2 draft_third_after_mtp2.",
                    "    {",
                    "        qwen_api_opt::NgramModDrafter ng;",
                    "        const llama_token prompt_seq[] = {",
                    "            100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,",
                    "            200, 100, 101, 102, 103, 104, 105, 106, 107, 999",
                    "        };",
                    "        ng.seed(prompt_seq, sizeof(prompt_seq) / sizeof(prompt_seq[0]), 32u);",
                    "        for (llama_token t : { 300, 100, 101, 102, 103, 104, 105 }) ng.on_emitted(t);",
                    "        // 8-gram (100..107) is ambiguous (108 vs 999), so draft_third_after_mtp2(106, 107) must return -1!",
                    "        if (ng.draft_third_after_mtp2(106, 107, 4.0f, 2.5f) != -1) return 10;",
                    "        // Advancing to 106 still has ambiguous p8_d2 on (100..107) -> consensus rejects false extension!",
                    "        ng.on_emitted(106);",
                    "        if (ng.draft_third_after_mtp2(107, 108, 3.5f, 2.5f) != -1) return 11;",
                    "        // Advancing to 107 makes p8_d2 on (101..108) -> 109 unambiguous AND d_3 on (102..109) -> 110!",
                    "        ng.on_emitted(107);",
                    "        if (ng.draft_third_after_mtp2(108, 109, 3.5f, 2.5f) != 110) return 12;",
                    "        // Advancing to 108 lets draft_extensions on d_1=109 chain 2 extensions (110, 111) for Width-4!",
                    "        ng.on_emitted(108);",
                    "        llama_token ext[2]{ -1, -1 };",
                    "        if (ng.draft_extensions(109, 3.5f, 2u, ext) != 2u || ext[0] != 110 || ext[1] != 111) return 13;",
                    "    }",
                    "    return 0;",
                    "}",
                ]),
                encoding="utf-8",
            )
            probe_exe = tmp_path / "f1_f2_f4_probe.exe"
            r_cc = subprocess.run(
                [
                    clangxx,
                    "-std=c++20",
                    "-I",
                    str(tmp_path),
                    "-I",
                    str(ROOT / "native/app"),
                    "-I",
                    str(ROOT / "native/qwen_flash_next"),
                    str(probe_cpp),
                    "-o",
                    str(probe_exe),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)
            r_run = subprocess.run([str(probe_exe)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_run.returncode, 0, f"rc={r_run.returncode} stderr={r_run.stderr}")


if __name__ == "__main__":
    unittest.main()
