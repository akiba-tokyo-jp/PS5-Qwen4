# SPDX-License-Identifier: MIT
"""Phase 3 verification suite for Qwen4-35B-A3B Direct-RAM MoE cache, O_DIRECT bundle DMA, and PrefixSlot/SSD isolation."""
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

NL = "\n"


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


class Qwen4Phase3CacheAndPrefixTests(unittest.TestCase):
    def test_cache_transforms_qwen4_q4_0_and_q2_slots_and_direct_bundles(self) -> None:
        synth_cache = NL.join([
            '#include "scheduler_slot_maps.h"',
            '#include "decode_prefill_protection.h"',
            "namespace {qwen_app::DecodePrefillProtection speed_history;}",
            "struct llama_moe_cache::impl {",
            "    static constexpr int64_t max_batch = 32;",
            "    void init_group() {",
            "        while (g.n_slots < max_slots && g.n_slots < 3712 && alloc_size(g, g.n_slots + 1) <= budget) {",
            "            g.n_slots++;",
            "        }",
            "        g.slru.init(model.layers.size(), n_expert, g.n_slots, g.layers.size());",
            "        if(resident_reuse_enabled){",
            "            resident_reuse_reset=[](void *value,qwen_resident_cache_reset_stats *out){static_cast<impl *>(value)->reset_resident(out);};",
            "        }",
            "    }",
            "    void reset_resident(qwen_resident_cache_reset_stats *out){",
            "        if(!out||!resident_original_geometry||groups.size()!=1||predicted_layer>=0||",
            "           groups[0].banks.size()!=3||(groups[0].n_slots!=3072&&groups[0].n_slots!=3712))",
            '            throw std::runtime_error("bad");',
            "        for(auto &g:groups){result.occupied_before+=(keep_weight_cache?qwen_app::validate_retained_weight_cache(g.slru,unsigned(g.layers.size()),output_Q8_selected_slots):g.ref[0]->type==GGML_TYPE_Q2_K?qwen_app::reset_resident_output_Q8_cache(g.slru,unsigned(g.layers.size()),output_Q8_selected_slots):qwen_app::reset_resident_cache_metadata(g.slru,unsigned(g.layers.size())));}",
            "    }",
            "    ggml_backend_t backend(int32_t il) const { return nullptr; }",
            "    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {",
            "        const int n_nodes = ggml_graph_n_nodes(graph);",
            "        ids.resize(ggml_nelements(sel));",
            "        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));",
            "        ggml_backend_synchronize(backend);",
            "        size_t advice = 0;",
            "        if (g.slru.adaptive) {",
            "            advice = 1;",
            "        }",
            "        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together",
            "        size_t bytes = 0;",
            "        std::array<bool,320> delivered{};",
            "        const bool bundle_refill=qwen_app_Q2_bundle_enabled();",
            "        if(bundle_refill){",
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
            "        }",
            "        std::array<size_t,320>available{};",
            "        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;",
            "        (void) st;",
            "        predict_next_expert(il,g);",
            "        // the next copy synchronizes the backend before it changes the slot map again",
            "        if(scheduler_slot_maps&&scheduler_slot_maps->publish(backend,unsigned(il),src,dst))return true;",
            "        return true;",
            "    }",
            "};",
            "void select_slots(unsigned slots) {",
            "    if((slots!=3072&&slots!=3712)||!resident_reuse_enabled||!resident_reuse_owner||resident_reuse_thread!=std::this_thread::get_id())",
            '        throw std::runtime_error("bad");',
            "}",
            "llama_moe_cache::llama_moe_cache() {}",
        ])

        base_transformed = builder.transform_cache_wide_batch_and_hot_prewarm(
            builder.transform_cache_zero_submit_moe_sync(
                builder.transform_cache_direct_bundle_io(
                    builder.transform_cache_all_hit_fastpath(synth_cache)
                )
            )
        )
        self.assertIn("qwen4_direct_bundle", base_transformed)
        self.assertIn("const bool bundle_refill = qwen_app_Q2_bundle_enabled() || qwen4_direct_bundle;", base_transformed)
        self.assertIn("w->type == GGML_TYPE_Q4_0 && w->nb[2] == 589824u", base_transformed)
        self.assertIn("w->type == GGML_TYPE_Q2_K && w->nb[2] == 344064u", base_transformed)
        self.assertIn("w->type == GGML_TYPE_Q2_0 && w->nb[2] == 294912u", base_transformed)
        self.assertIn("std::array<DirectBundleJob, 512> q4_jobs{};", base_transformed)
        self.assertIn("speed_history.configure(model.layers.size(), g.layers.size(), std::size_t(n_expert));", base_transformed)
        self.assertIn("const bool is_qwen4 = (n_layers == 40u && n_exp == 256u);", base_transformed)
        self.assertIn("qwen_shadow_kick_next_layer(", base_transformed)
        self.assertIn("g_qwen_saved_decode_hot_bits", base_transformed)

        prof_a = builder.transform_cache_expanded_moe_slots(base_transformed, max_active_slots=3456)
        self.assertIn("g.n_slots < 3456", prof_a)
        self.assertIn("groups[0].n_slots<2048||groups[0].n_slots>6144", prof_a)
        self.assertIn("(g.ref[0]->type==GGML_TYPE_Q2_K||g.ref[0]->type==GGML_TYPE_Q4_0)?", prof_a)

        prof_b = builder.transform_cache_expanded_moe_slots(base_transformed, max_active_slots=6144)
        self.assertIn("g.n_slots < 6144", prof_b)
        self.assertIn("slots<2048||slots>6144", prof_b)

        with self.assertRaises(ValueError):
            builder.transform_cache_expanded_moe_slots(base_transformed, max_active_slots=2047)
        with self.assertRaises(ValueError):
            builder.transform_cache_expanded_moe_slots(base_transformed, max_active_slots=6145)

    def test_cpp20_host_contracts_slot_maps_residency_bundles_slru_and_prefix_ssd(self) -> None:
        host_paths = _load_local_host_paths()
        clangxx = _find_clangxx(host_paths)
        if clangxx is None:
            self.skipTest("clang++ not found on host")

        env = os.environ.copy()
        env["PATH"] = str(clangxx.parent) + os.pathsep + env.get("PATH", "")

        cpp_src = r"""
#define QWEN_API_OPTIM_NO_WRAP 1
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// ---- Mock llama / ggml headers reside in temp include dir ----
#include "scheduler_slot_maps.h"
#include "moe_residency_codec.h"
#include "predictive_model_geometry.h"
#include "decode_prefill_protection.h"
#include "indexed_probation_policy.h"
#include "resident_output_q8_cache_reset.h"
#include "resident_weight_retention.h"
#include "completed_expert_routes.h"
#include "direct_gpu_bundle_io.inc"
#include "qwen_api_optim.h"

// ---- Backing implementations for ggml & POSIX I/O wrappers ----
static std::vector<std::uint8_t> g_dev_slot_buf(64 * 1024, 0);
static std::vector<ggml_tensor *> g_created_tensors;
static std::uint64_t g_sync_sets = 0;
static std::uint64_t g_backend_syncs = 0;
static std::uint64_t g_real_gets = 0;
static std::uint64_t g_real_syncs = 0;

ggml_context * ggml_init(ggml_init_params) { return new ggml_context{1}; }
void ggml_free(ggml_context * c) {
    for (auto * t : g_created_tensors) delete t;
    g_created_tensors.clear();
    delete c;
}
ggml_tensor * ggml_new_tensor_1d(ggml_context *, ggml_type tp, int64_t n) {
    auto * t = new ggml_tensor();
    t->type = tp;
    t->ne[0] = n;
    g_created_tensors.push_back(t);
    return t;
}
ggml_tensor * ggml_view_1d(ggml_context *, ggml_tensor * base, int64_t n, size_t offs) {
    auto * t = new ggml_tensor();
    t->type = base->type;
    t->ne[0] = n;
    t->view_src = base;
    t->view_offs = offs;
    t->data = g_dev_slot_buf.data() + offs;
    g_created_tensors.push_back(t);
    return t;
}
ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(ggml_context *, ggml_backend_t) {
    if (!g_created_tensors.empty()) {
        g_created_tensors[0]->data = g_dev_slot_buf.data();
        g_created_tensors[0]->buffer = g_dev_slot_buf.data();
    }
    for (size_t i = 1; i < g_created_tensors.size(); ++i) {
        g_created_tensors[i]->buffer = g_dev_slot_buf.data();
        g_created_tensors[i]->data = g_dev_slot_buf.data() + g_created_tensors[i]->view_offs;
    }
    return g_dev_slot_buf.data();
}
size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t) { return g_dev_slot_buf.size(); }
void ggml_backend_buffer_free(ggml_backend_buffer_t) {}
const char * ggml_backend_name(ggml_backend_t) { return "MockCPU"; }
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "MockBuf"; }
void ggml_backend_synchronize(ggml_backend_t) { ++g_backend_syncs; }
void ggml_backend_tensor_set(ggml_tensor * t, const void * src, size_t offs, size_t n) {
    ++g_sync_sets;
    std::memcpy(static_cast<std::uint8_t *>(t->data) + offs, src, n);
}
void ggml_backend_tensor_set_async(ggml_backend_t, ggml_tensor * t, const void * src, size_t offs, size_t n) {
    std::memcpy(static_cast<std::uint8_t *>(t->data) + offs, src, n);
}
void ggml_backend_tensor_get(const ggml_tensor * t, void * dst, size_t offs, size_t n) {
    std::memcpy(dst, static_cast<const std::uint8_t *>(t->data) + offs, n);
}
ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t b, ggml_tensor * t, void * addr) {
    t->buffer = b;
    t->data = addr;
    return GGML_STATUS_SUCCESS;
}

extern "C" void __real_ggml_backend_tensor_get_async(ggml_backend_t, const ggml_tensor *, void *, size_t, size_t) {
    ++g_real_gets;
}
extern "C" void __real_ggml_backend_synchronize(ggml_backend_t) {
    ++g_real_syncs;
}
extern "C" void __wrap_ggml_backend_tensor_get_async(ggml_backend_t, const ggml_tensor *, void *, size_t, size_t);
extern "C" void __wrap_ggml_backend_synchronize(ggml_backend_t);

static std::mutex g_io_mtx;
static std::atomic<bool> g_force_preadv_einval{false};

extern "C" int __real_open(const char * path, int flags, ...) {
    int mode = 0644;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = va_arg(ap, int);
        va_end(ap);
    }
#if defined(_WIN32)
    const int clean_flags = (flags & ~O_DIRECT) | _O_BINARY;
    const int pmode = (clean_flags & _O_CREAT) ? (_S_IREAD | _S_IWRITE) : 0;
    return ::_open(path, clean_flags, pmode);
#else
    return ::open(path, flags & ~O_DIRECT, mode);
#endif
}

extern "C" int __real_close(int fd) {
#if defined(_WIN32)
    return ::_close(fd);
#else
    return ::close(fd);
#endif
}

extern "C" ssize_t __real_pread(int fd, void * buf, std::size_t nbyte, qwen_io_off_t offset) {
    std::lock_guard<std::mutex> lk(g_io_mtx);
#if defined(_WIN32)
    if (::_lseeki64(fd, offset, SEEK_SET) < 0) return -1;
    std::size_t done = 0;
    auto * out = static_cast<std::uint8_t *>(buf);
    while (done < nbyte) {
        const unsigned chunk = static_cast<unsigned>(std::min<std::size_t>(nbyte - done, 1u << 20));
        const int r = ::_read(fd, out + done, chunk);
        if (r <= 0) break;
        done += static_cast<std::size_t>(r);
    }
    return static_cast<ssize_t>(done);
#else
    return ::pread(fd, buf, nbyte, offset);
#endif
}

#if !defined(__unix__) && !defined(__APPLE__)
extern "C" ssize_t qwen_host_preadv(int fd, const struct iovec * iov, int iovcnt, qwen_io_off_t offset) {
    if (g_force_preadv_einval.load(std::memory_order_relaxed)) {
        errno = EINVAL;
        return -1;
    }
    ssize_t total = 0;
    qwen_io_off_t cur = offset;
    for (int i = 0; i < iovcnt; ++i) {
        const ssize_t r = __real_pread(fd, iov[i].iov_base, iov[i].iov_len, cur);
        if (r != static_cast<ssize_t>(iov[i].iov_len)) return -1;
        total += r;
        cur += static_cast<qwen_io_off_t>(r);
    }
    return total;
}
#endif

struct MockSlru {
    int32_t n_expert = 0;
    int32_t n_slots = 0;
    std::vector<int32_t *> slot_map;
    std::vector<int32_t> key_of;
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<bool> is_protected;
    std::vector<std::uint32_t> seen;

    void init(int32_t n_layer, int32_t ne, int32_t ns, int32_t) {
        n_expert = ne;
        n_slots = ns;
        slot_map.assign(std::size_t(n_layer), nullptr);
        key_of.assign(std::size_t(ns), -1);
        prev.resize(std::size_t(ns));
        next.resize(std::size_t(ns));
        for (int32_t s = 0; s < ns; ++s) {
            prev[std::size_t(s)] = s - 1;
            next[std::size_t(s)] = (s + 1 < ns) ? (s + 1) : -1;
        }
        is_protected.assign(std::size_t(ns), false);
        seen.assign(std::size_t(ne), 0u);
    }
};

static std::uint8_t pattern_byte(unsigned il, unsigned ex, unsigned role, std::size_t off) {
    return static_cast<std::uint8_t>((il * 37u + ex * 13u + role * 71u + (off / 4096u) * 19u + (off & 0xFFu)) & 0xFFu);
}

static bool write_bundle_file(const std::filesystem::path & p, unsigned il,
                              const std::array<unsigned, 3> & experts,
                              std::size_t gate_b, std::size_t up_b, std::size_t down_b) {
    const std::size_t stride = gate_b + up_b + down_b;
    const unsigned max_ex = *std::max_element(experts.begin(), experts.end());
    std::vector<std::uint8_t> img(std::size_t(max_ex + 1u) * stride, 0u);
    for (unsigned ex : experts) {
        std::uint8_t * base = img.data() + std::size_t(ex) * stride;
        for (std::size_t i = 0; i < gate_b; ++i) base[i] = pattern_byte(il, ex, 0u, i);
        for (std::size_t i = 0; i < up_b; ++i) base[gate_b + i] = pattern_byte(il, ex, 1u, i);
        for (std::size_t i = 0; i < down_b; ++i) base[gate_b + up_b + i] = pattern_byte(il, ex, 2u, i);
    }
    const int fd = qwen_app::qwen_moe_portable_open(p.string().c_str(), true);
    if (fd < 0) return false;
    std::size_t done = 0;
    while (done < img.size()) {
#if defined(_WIN32)
        const unsigned chunk = static_cast<unsigned>(std::min<std::size_t>(img.size() - done, 1u << 20));
        const int w = ::_write(fd, img.data() + done, chunk);
#else
        const ssize_t w = ::write(fd, img.data() + done, img.size() - done);
#endif
        if (w <= 0) { qwen_app::qwen_moe_portable_close(fd); return false; }
        done += static_cast<std::size_t>(w);
    }
    qwen_app::qwen_moe_portable_close(fd);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) return 99;
    const std::filesystem::path scratch(argv[1]);

    // 1. SchedulerSlotMaps: 41 layers (40 Qwen4 trunk layers x 256 experts + 1 null MTP layer).
    {
        int dummy_backend = 1;
        std::array<std::array<std::int32_t, 256>, 40> cpu_maps{};
        std::vector<const ggml_tensor *> sources(41, nullptr);
        std::array<ggml_tensor, 40> src_tensors{};
        std::array<ggml_tensor, 40> dst_tensors{};
        for (std::size_t l = 0; l < 40; ++l) {
            cpu_maps[l].fill(-1);
            cpu_maps[l][(l * 7) % 256] = static_cast<std::int32_t>(l * 8);
            src_tensors[l].type = GGML_TYPE_I32;
            src_tensors[l].ne[0] = 256;
            src_tensors[l].data = cpu_maps[l].data();
            dst_tensors[l].type = GGML_TYPE_I32;
            dst_tensors[l].ne[0] = 256;
            sources[l] = &src_tensors[l];
        }
        qwen_app::scheduler_slot_map_counts = {};
        qwen_app::scheduler_slot_map_reuse.store(true);
        qwen_app::SchedulerSlotMaps maps(&dummy_backend, sources, 3456);
        if (maps.expert_count() != 256) return 10;
        for (std::size_t l = 0; l < 40; ++l) {
            if (!maps.bind_before_allocation(&dummy_backend, &src_tensors[l], &dst_tensors[l], 0)) return 11;
        }
        const auto sent_before = qwen_app::scheduler_slot_map_counts[4];
        if (!maps.publish(&dummy_backend, 0u, &src_tensors[0], &dst_tensors[0])) return 12;
        if (qwen_app::scheduler_slot_map_counts[4] - sent_before != 256u * sizeof(std::int32_t)) return 13;
        if (!maps.try_skip_unchanged(&dummy_backend, 0u, &src_tensors[0], &dst_tensors[0])) return 14;
        maps.prime_from_sources();
        maps.verify_completed();
    }

    // 2. Q4MOER01 residency codec: up to 6,144 entries + cross-title isolation.
    {
        const auto res_path = (scratch / "moe-residency.q4.bin").string();
        std::vector<std::int32_t> entries(6144);
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const std::uint32_t key = static_cast<std::uint32_t>(i); // 0..6143 < 40*256=10240
            const std::uint32_t prot = (i % 2 == 0) ? qwen_app::kMoeResidencyProtectedBit : 0u;
            entries[i] = static_cast<std::int32_t>(key | prot);
        }
        if (!qwen_app::qwen_moe_residency_write_entries_with(
                res_path.c_str(), entries.data(), entries.size(), 40u, 256u, 64u,
                qwen_app::qwen_moe_portable_open, qwen_app::qwen_moe_portable_close)) {
            return 20;
        }
        std::vector<std::int32_t> loaded;
        if (!qwen_app::qwen_moe_residency_read_entries_with(
                res_path.c_str(), 40u, 256u, loaded,
                qwen_app::qwen_moe_portable_open, qwen_app::qwen_moe_portable_close)) {
            return 21;
        }
        if (loaded != entries) return 22;

        // Wrong model geometry must be rejected.
        std::vector<std::int32_t> bad;
        if (qwen_app::qwen_moe_residency_read_entries_with(
                res_path.c_str(), 48u, 512u, bad,
                qwen_app::qwen_moe_portable_open, qwen_app::qwen_moe_portable_close)) {
            return 23;
        }

        // Cross-title "QWMOER01" header must be rejected.
        {
            const int fd = ::_open(res_path.c_str(),
#if defined(_WIN32)
                _O_RDWR | _O_BINARY
#else
                O_RDWR
#endif
            );
            if (fd < 0) return 24;
            const char legacy_magic[8] = {'Q', 'W', 'M', 'O', 'E', 'R', '0', '1'};
#if defined(_WIN32)
            (void)::_write(fd, legacy_magic, 8);
            ::_close(fd);
#else
            (void)::write(fd, legacy_magic, 8);
            ::close(fd);
#endif
        }
        if (qwen_app::qwen_moe_residency_read_entries_with(
                res_path.c_str(), 40u, 256u, bad,
                qwen_app::qwen_moe_portable_open, qwen_app::qwen_moe_portable_close)) {
            return 25;
        }
    }

    // 3. Geometry admission, DecodePrefillProtection + IndexedProbationPolicy, and SLRU quota switching (3456 <-> 6144).
    {
        if (!qwen_app::original_predictive_model_geometry(40, 41, 1, 256, 8)) return 30;
        if (!qwen_app::original_predictive_model_geometry(40, 40, 0, 256, 8)) return 31;
        if (qwen_app::original_predictive_model_geometry(40, 41, 1, 256, 10)) return 32;

        qwen_app::DecodePrefillProtection prot;
        prot.configure(41, 40, 256);
        prot.begin(true, true);
        prot.observe(39, {0, 7, 255}, true);
        prot.commit();
        prot.begin(true, false);
        const auto * pkeys = prot.keys(false);
        if (!pkeys || pkeys->size() != 41u * 256u || !(*pkeys)[39u * 256u + 255u]) return 33;

        qwen_app::IndexedProbationPolicy pol;
        pol.reset(41, 256, 3456, 40);
        std::vector<std::int32_t> key_of(3456, -1);
        pol.observe(39, {0, 7, 255});
        pol.replaced(0, -1, 39 * 256 + 255);
        key_of[0] = 39 * 256 + 255;
        const int32_t vslot = pol.victim_avoiding(key_of, 39, {0}, pkeys);
        if (vslot != 1) return 34;

        MockSlru slru;
        std::array<std::array<std::int32_t, 256>, 40> maps{};
        slru.init(41, 256, 3456, 40);
        for (std::size_t l = 0; l < 40; ++l) {
            maps[l].fill(-1);
            slru.slot_map[l] = maps[l].data();
        }
        maps[0][5] = 0;
        slru.key_of[0] = 5;
        maps[39][250] = 3455;
        slru.key_of[3455] = 39 * 256 + 250;
        if (qwen_app::validate_retained_weight_cache(slru, 40u, 3456u) != 2u) return 35;
        if (qwen_app::reset_resident_output_Q8_cache(slru, 40u, 6144u) != 2u) return 36;
        if (slru.n_slots != 6144 || qwen_app::validate_retained_weight_cache(slru, 40u, 6144u) != 0u) return 37;
        if (qwen_app::reset_resident_output_Q8_cache(slru, 40u, 3456u) != 0u || slru.n_slots != 3456) return 38;
    }

    // 4. completed_expert_routes: auto-detected 40-layer / top-8 / 256-expert route capture.
    {
        int dummy_backend = 1;
        qwen_app::configure_completed_expert_route_geometry(0, 0, 0); // auto-detect from top-8 tensor!
        qwen_app::begin_completed_expert_routes();
        if (!qwen_completed_routes_is_active()) return 40;
        for (unsigned l = 0; l < 40; ++l) {
            std::int32_t ids[8];
            for (unsigned k = 0; k < 8; ++k) ids[k] = static_cast<std::int32_t>((l * 5u + k * 29u) % 256u);
            ggml_tensor base{}, reshaped{};
            base.type = GGML_TYPE_I32;
            base.ne[0] = 8;
            base.ne[1] = 1;
            const std::string tname = "ffn_moe_topk-" + std::to_string(l) + " (reshaped)";
            reshaped.type = GGML_TYPE_I32;
            reshaped.op = GGML_OP_RESHAPE;
            reshaped.ne[0] = 8;
            reshaped.src[0] = &base;
            reshaped.name = tname.c_str();
            __wrap_ggml_backend_tensor_get_async(&dummy_backend, &reshaped, ids, 0, sizeof(ids));
            __wrap_ggml_backend_synchronize(&dummy_backend);
        }
        if (qwen_app::completed_expert_route_cursor() != 40u) return 41;
        const auto single = qwen_app::last_completed_single_token_routes();
        if (single[39 * 8 + 7] != ((39u * 5u + 7u * 29u) % 256u)) return 42;
        const auto rows = qwen_app::finish_completed_expert_routes(1u);
        if (rows.size() != 40u || rows[39].layer != 39u || rows[39].ids[7] != single[39 * 8 + 7]) return 43;
    }

    // 5. DirectGpuBundlePool: 8-core O_DIRECT scatter-DMA + worker-parallel fallback for Profile A Q4_0 (1,769,472 B).
    {
        const auto q4_dir = scratch / "qwen4-expert-bundles";
        std::filesystem::create_directories(q4_dir);
        const auto p0_q4 = q4_dir / "part-000.bin";
        const auto p39_q4 = q4_dir / "part-039.bin";
        constexpr std::size_t kQ4Role = 589824u;
        constexpr std::size_t kQ4Stride = 3u * kQ4Role; // 1,769,472 B (108 * 16 KiB)

        if (!write_bundle_file(p0_q4, 0u, {0u, 3u, 7u}, kQ4Role, kQ4Role, kQ4Role)) return 50;
        if (!write_bundle_file(p39_q4, 39u, {1u, 4u, 9u}, kQ4Role, kQ4Role, kQ4Role)) return 51;

        const int fd0 = __wrap_open(p0_q4.string().c_str(), O_RDONLY | O_DIRECT);
        const int fd39 = __wrap_open(p39_q4.string().c_str(), O_RDONLY | O_DIRECT);
        if (fd0 < 0 || fd39 < 0) return 52;

        // Allocate 16 KiB-aligned Direct-RAM role banks for 6 slots.
#if defined(_WIN32)
        auto * bank0 = static_cast<std::uint8_t *>(_aligned_malloc(6u * kQ4Role, 16384u));
        auto * bank1 = static_cast<std::uint8_t *>(_aligned_malloc(6u * kQ4Role, 16384u));
        auto * bank2 = static_cast<std::uint8_t *>(_aligned_malloc(6u * kQ4Role, 16384u));
#else
        void * b0 = nullptr, * b1 = nullptr, * b2 = nullptr;
        (void)posix_memalign(&b0, 16384u, 6u * kQ4Role);
        (void)posix_memalign(&b1, 16384u, 6u * kQ4Role);
        (void)posix_memalign(&b2, 16384u, 6u * kQ4Role);
        auto * bank0 = static_cast<std::uint8_t *>(b0);
        auto * bank1 = static_cast<std::uint8_t *>(b1);
        auto * bank2 = static_cast<std::uint8_t *>(b2);
#endif
        if (!bank0 || !bank1 || !bank2) return 53;
        std::memset(bank0, 0, 6u * kQ4Role);
        std::memset(bank1, 0, 6u * kQ4Role);
        std::memset(bank2, 0, 6u * kQ4Role);

        // 5a. Profile A Q4_0 zero-copy preadv scatter-DMA batch.
        const std::array<unsigned, 3> q4_ex{0u, 3u, 7u};
        std::array<DirectBundleJob, 3> q4_jobs{};
        for (unsigned i = 0; i < 3; ++i) {
            int rfd = -1;
            std::uint64_t roff = 0;
            if (!qwen_resolve_qwen4_bundle_fd_and_offset(0u, q4_ex[i], kQ4Stride, &rfd, &roff) || rfd != fd0) return 54;
            q4_jobs[i] = {
                rfd,
                static_cast<int>(i),
                roff,
                bank0 + i * kQ4Role,
                bank1 + i * kQ4Role,
                bank2 + i * kQ4Role,
                kQ4Role,
                kQ4Role,
                kQ4Role,
                kQ4Stride,
            };
        }
        if (!g_direct_bundle_pool.execute_batch(q4_jobs.data(), 3u, nullptr)) return 55;
        for (unsigned i = 0; i < 3; ++i) {
            for (std::size_t off = 0; off < kQ4Role; off += 4093u) {
                if (bank0[i * kQ4Role + off] != pattern_byte(0u, q4_ex[i], 0u, off)) return 56;
                if (bank1[i * kQ4Role + off] != pattern_byte(0u, q4_ex[i], 1u, off)) return 57;
                if (bank2[i * kQ4Role + off] != pattern_byte(0u, q4_ex[i], 2u, off)) return 58;
            }
        }

        // 5b. Profile A Q4_0 worker-parallel fallback (pread into 2 MiB scratch lease + scatter).
        g_force_preadv_einval.store(true, std::memory_order_relaxed);
        g_direct_bundle_preadv_mode.store(3, std::memory_order_relaxed);
        const std::array<unsigned, 3> fb_ex{1u, 4u, 9u};
        std::array<DirectBundleJob, 3> fb_jobs{};
        for (unsigned i = 0; i < 3; ++i) {
            int rfd = -1;
            std::uint64_t roff = 0;
            if (!qwen_resolve_qwen4_bundle_fd_and_offset(39u, fb_ex[i], kQ4Stride, &rfd, &roff) || rfd != fd39) return 59;
            fb_jobs[i] = {
                rfd,
                static_cast<int>(i),
                roff,
                bank0 + i * kQ4Role,
                bank1 + i * kQ4Role,
                bank2 + i * kQ4Role,
                kQ4Role,
                kQ4Role,
                kQ4Role,
                kQ4Stride,
            };
        }
        if (!g_direct_bundle_pool.execute_batch(fb_jobs.data(), 3u, nullptr)) return 60;
        for (unsigned i = 0; i < 3; ++i) {
            for (std::size_t off = 0; off < kQ4Role; off += 4093u) {
                if (bank0[i * kQ4Role + off] != pattern_byte(39u, fb_ex[i], 0u, off)) return 61;
                if (bank1[i * kQ4Role + off] != pattern_byte(39u, fb_ex[i], 1u, off)) return 62;
                if (bank2[i * kQ4Role + off] != pattern_byte(39u, fb_ex[i], 2u, off)) return 63;
            }
        }
        QwenDirectBundleIoStats st{};
        qwen_direct_bundle_io_stats(&st);
        if (st.batches < 2u || st.preadv_zero_copy_bundles != 3u || st.worker_parallel_bundles != 3u || st.captured_fds != 2u) {
            return 64;
        }
        __wrap_close(fd0);
        __wrap_close(fd39);
#if defined(_WIN32)
        _aligned_free(bank0);
        _aligned_free(bank1);
        _aligned_free(bank2);
#else
        std::free(bank0);
        std::free(bank1);
        std::free(bank2);
#endif
    }

    // 6. PrefixCacheHelper: {152, 112, 92, 80} MiB Direct-RAM floors (436 MiB total) + "Q4PXSSD1" NVMe SSD isolation.
    {
        qwen_app::PrefixCacheHelper cache;
        if (cache.slots_[0].state_buf.large_floor() != (152u << 20)) return 70;
        if (cache.slots_[1].state_buf.large_floor() != (112u << 20)) return 71;
        if (cache.slots_[2].state_buf.large_floor() != (92u << 20)) return 72;
        if (cache.slots_[3].state_buf.large_floor() != (80u << 20)) return 73;

        // Full 4,096-token Qwen4 state (~148.9 MiB + 0.95 MiB inline logits = ~150 MiB) fits in slots_[0] and rejects slots_[1..3].
        constexpr std::size_t kFull4kBytes = 150u << 20;
        if (!cache.slots_[0].state_buf.ensure(kFull4kBytes, 0)) return 74;
        if (cache.slots_[0].state_buf.capacity() != (152u << 20)) return 75;
        if (cache.slots_[1].state_buf.ensure(kFull4kBytes, 0)) return 76;
        if (cache.slots_[3].state_buf.ensure(82u << 20, 0)) return 77;
        cache.clear();

        // Q4PXSSD1 round-trip persistence + cross-title QWPXSSD1 rejection.
        const auto ssd_dir = (scratch / "prefix-ssd-q4").string();
        cache.configure_ssd_store(ssd_dir, true, 4096u, 128u, true);
        auto & s0 = cache.slots_[0];
        if (!s0.state_buf.ensure(65536u, 0)) return 78;
        s0.valid = true;
        s0.kind = 2;
        s0.canonical_32 = true;
        s0.last_used = 42;
        s0.min_pos = 0;
        s0.max_pos = 127;
        s0.tokens.resize(128);
        std::iota(s0.tokens.begin(), s0.tokens.end(), 100);
        s0.state_size = 32768u;
        s0.logits_offset = 32768u;
        s0.logits_count = 16u;
        s0.has_logits = true;
        for (std::size_t i = 0; i < s0.state_size; ++i) s0.state_buf.data()[i] = static_cast<std::uint8_t>((i * 17u + 3u) & 0xFFu);
        auto * lg = reinterpret_cast<float *>(s0.logits_data());
        for (std::size_t i = 0; i < 16u; ++i) lg[i] = static_cast<float>(i) * 0.25f - 1.0f;

        if (!cache.save_slot_to_ssd(s0) || cache.stats.ssd_indexed_entries != 1u) return 79;

        // Verify px-00.bin starts with exact "Q4PXSSD1" magic.
        const auto px0 = scratch / "prefix-ssd-q4/px-00.bin";
        {
            char hdr_magic[8]{};
            const int fd = qwen_app::qwen_moe_portable_open(px0.string().c_str(), false);
            if (fd < 0) return 80;
#if defined(_WIN32)
            (void)::_read(fd, hdr_magic, 8);
#else
            (void)::read(fd, hdr_magic, 8);
#endif
            qwen_app::qwen_moe_portable_close(fd);
            if (std::memcmp(hdr_magic, "Q4PXSSD1", 8) != 0) return 81;
        }

        // Cold restart re-index and promote back into Direct-RAM.
        qwen_app::PrefixCacheHelper cold_cache;
        cold_cache.configure_ssd_store(ssd_dir, true, 4096u, 128u, true);
        if (cold_cache.stats.ssd_indexed_entries != 1u) return 82;
        auto * restored = cold_cache.promote_ssd_slot_to_ram(0u);
        if (!restored || !restored->valid || !restored->has_inline_logits() || restored->tokens != s0.tokens) return 83;
        const auto * rlg = reinterpret_cast<const float *>(restored->logits_data());
        if (rlg[0] != -1.0f || rlg[15] != 2.75f || restored->state_buf.data()[32767] != s0.state_buf.data()[32767]) return 84;
        if (!restored->mtp_state.empty() || !restored->mtp_pending_h.empty()) return 87;

        // Upgrade existing SSD slot in-place with blk.40 MTP state + pending_h trailer and round-trip across reboot.
        restored->mtp_state = {0x4D, 0x54, 0x50, 0x31, 0xAA, 0x55};
        restored->mtp_pending_h = {0.125f, -0.75f, 2.5f, 4.0f};
        restored->ssd_persisted = false;
        if (!cold_cache.save_slot_to_ssd(*restored) || cold_cache.stats.ssd_indexed_entries != 1u) return 88;
        qwen_app::PrefixCacheHelper mtp_cold_cache;
        mtp_cold_cache.configure_ssd_store(ssd_dir, true, 4096u, 128u, true);
        if (mtp_cold_cache.stats.ssd_indexed_entries != 1u) return 89;
        auto * mtp_restored = mtp_cold_cache.promote_ssd_slot_to_ram(0u);
        if (!mtp_restored || mtp_restored->mtp_state != restored->mtp_state ||
            mtp_restored->mtp_pending_h != restored->mtp_pending_h) return 90;

        // Cross-title "QWPXSSD1" file in the same directory must NOT be indexed!
        {
            const int fd = ::_open(px0.string().c_str(),
#if defined(_WIN32)
                _O_RDWR | _O_BINARY
#else
                O_RDWR
#endif
            );
            if (fd < 0) return 85;
            const char legacy_px[8] = {'Q', 'W', 'P', 'X', 'S', 'S', 'D', '1'};
#if defined(_WIN32)
            (void)::_write(fd, legacy_px, 8);
            ::_close(fd);
#else
            (void)::write(fd, legacy_px, 8);
            ::close(fd);
#endif
        }
        qwen_app::PrefixCacheHelper isolated_cache;
        isolated_cache.configure_ssd_store(ssd_dir, true, 4096u, 128u, true);
        if (isolated_cache.stats.ssd_indexed_entries != 0u) return 86;
    }

    // 7. MTP2 greedy_argmax_with_margin + NgramModDrafter Width-4 consensus + QwenShadowPrefetchRing async O_DIRECT.
    {
        // 7a. greedy_argmax_with_margin parity and exact top1-top2 margin across AVX2 lanes + scalar tail.
        std::vector<float> logits(259, -3.5f);
        logits[17] = 4.25f;
        logits[200] = 6.75f;
        logits[257] = 5.00f;
        float margin = -1.0f;
        const llama_token best_tok =
            qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax_with_margin(logits.data(), int(logits.size()), &margin);
        const llama_token ref_tok =
            qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(logits.data(), int(logits.size()));
        if (best_tok != 200 || ref_tok != 200 || std::fabs(margin - 1.75f) > 1e-6f) return 91;

        // Tie-breaking parity (lowest index wins; margin == 0.0f).
        logits[42] = 6.75f;
        const llama_token tie_tok =
            qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax_with_margin(logits.data(), int(logits.size()), &margin);
        if (tie_tok != 42 || std::fabs(margin) > 1e-6f) return 92;

        // 7b. NgramModDrafter: 8/12-gram consensus + conflict poisoning against ambiguous continuations.
        qwen_api_opt::NgramModDrafter ng;
        const std::vector<llama_token> prompt_seq{
            8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 99,
            8, 9, 10, 11, 12, 13, 14, 15
        };
        ng.seed(prompt_seq.data(), prompt_seq.size(), 32u);
        llama_token ext[2]{-1, -1};
        // Non-consensus d_1 (prompt had 16 after [8..15], neural MTP says 77) -> must NOT trigger!
        if (ng.draft_extensions(77, 3.0f, 2u, ext) != 0u) return 93;
        // Neural-MTP consensus (d_1 == 16 matches 8-gram [8..15]->16) -> extends [17, 18] (Width-4)!
        if (ng.draft_extensions(16, 2.5f, 2u, ext) != 2u || ext[0] != 17 || ext[1] != 18) return 94;
        // Conflict poisoning: emit 16 followed by 42 (conflicting with earlier [9..16]->17), then repeat [8..15]:
        ng.on_emitted(16);
        ng.on_emitted(42);
        for (llama_token t : {8, 9, 10, 11, 12, 13, 14, 15}) ng.on_emitted(t);
        if (ng.draft_extensions(16, 3.0f, 2u, ext) != 0u) return 102;
        // 2-way majority recovery: when [9..16]->42 repeats, d_2=42 recovers (1u) while [10..16,42] (8 vs 43 tie) stays guarded;
        // a second confirmation of ->43 recovers full Width-4 (2u: [42, 43])!
        ng.on_emitted(16);
        ng.on_emitted(42);
        ng.on_emitted(43);
        for (llama_token t : {8, 9, 10, 11, 12, 13, 14, 15}) ng.on_emitted(t);
        if (ng.draft_extensions(16, 3.0f, 2u, ext) != 1u || ext[0] != 42) return 103;
        ng.on_emitted(16);
        ng.on_emitted(42);
        ng.on_emitted(43);
        for (llama_token t : {8, 9, 10, 11, 12, 13, 14, 15}) ng.on_emitted(t);
        if (ng.draft_extensions(16, 3.0f, 2u, ext) != 2u || ext[0] != 42 || ext[1] != 43) return 111;

        // 7d. 32K Q8_0 KV PrefixSlot sizing (default {572, 0, 0, 0} MiB single-large slot; opt-in {572, 124, 0, 0} MiB multi-branch).
        qwen_app::PrefixCacheHelper c32_q8;
        c32_q8.configure_context_sizing(32768u, /*kv_q8=*/true);
        if (c32_q8.slots_[0].state_buf.large_floor() != (572ull << 20)) return 104;
        if (c32_q8.slots_[1].state_buf.large_floor() != 0u) return 105;
        if (c32_q8.slots_[2].state_buf.large_floor() != 0u || c32_q8.slots_[3].state_buf.large_floor() != 0u) return 106;
        if (c32_q8.slots_[1].state_buf.ensure(4096u, 0) || c32_q8.slots_[2].state_buf.ensure(4096u, 0)) return 107;
        c32_q8.configure_context_sizing(32768u, /*kv_q8=*/true, /*multi_branch_32k=*/true);
        if (c32_q8.slots_[0].state_buf.large_floor() != (572ull << 20)) return 117;
        if (c32_q8.slots_[1].state_buf.large_floor() != (124ull << 20)) return 118;

        // 7c. QwenShadowPrefetchRing: background FP16 router scoring + dedicated shadow O_DIRECT FD + zero-wait consume.
        const auto p1_q4 = scratch / "qwen4-expert-bundles/part-001.bin";
        constexpr std::size_t kQ4Role = 589824u;
        constexpr std::size_t kQ4Stride = 3u * kQ4Role;
        if (!write_bundle_file(p1_q4, 1u, {2u, 5u, 8u}, kQ4Role, kQ4Role, kQ4Role)) return 95;
        const int fd1 = __wrap_open(p1_q4.string().c_str(), O_RDONLY | O_DIRECT);
        const int fd1_shadow = __wrap_open(p1_q4.string().c_str(), O_RDONLY | O_DIRECT);
        if (fd1 < 0 || fd1_shadow < 0 || fd1 == fd1_shadow) return 96;
        qwen_register_shadow_bundle_fd(1u, fd1_shadow);

        alignas(32) std::vector<float> cur0(2048, 0.0f);
        cur0[0] = 1.0f;
        cur0[1] = 0.5f;
        std::vector<float> w0(256u * 2048u, 0.0f);
        std::vector<float> w1(256u * 2048u, -1.0f);
        // Make experts 5 (uncached), 2 (cached), and 8 (uncached) top-ranked in layer 1.
        w1[5u * 2048u + 0u] = 10.0f;
        w1[2u * 2048u + 0u] = 9.0f;
        w1[8u * 2048u + 0u] = 8.0f;

        std::array<std::int32_t, 256> slot_map1{};
        slot_map1.fill(0); // mark cached by default
        slot_map1[5] = -1; // uncached target #1
        slot_map1[8] = -1; // uncached target #2

        qwen_shadow_register_layer_router(0u, w0.data(), cur0.data(), 1u);
        qwen_shadow_register_layer_router(1u, w1.data(), cur0.data(), 1u);
        // Warm pass (cur_layer_misses == 0) must NOT kick background NVMe prefetch!
        qwen_shadow_kick_next_layer(0u, 1u, kQ4Stride, slot_map1.data(), 256u, 0u);
        // Cold pass (cur_layer_misses >= 2) kicks background NVMe prefetch!
        qwen_shadow_kick_next_layer(0u, 1u, kQ4Stride, slot_map1.data(), 256u, 4u);

        // Wait briefly for background worker to submit prefetches for experts 5 & 8, then consume both.
        std::vector<std::uint8_t> d0(kQ4Role, 0), d1(kQ4Role, 0), d2(kQ4Role, 0);
        bool got5 = false;
        for (int spin = 0; spin < 200 && !got5; ++spin) {
            got5 = qwen_shadow_try_consume_prefetched(1u, 5u, kQ4Role, d0.data(), d1.data(), d2.data());
            if (!got5) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!got5) return 97;
        for (std::size_t off = 0; off < kQ4Role; off += 4093u) {
            if (d0[off] != pattern_byte(1u, 5u, 0u, off) ||
                d1[off] != pattern_byte(1u, 5u, 1u, off) ||
                d2[off] != pattern_byte(1u, 5u, 2u, off)) {
                return 98;
            }
        }
        bool got8 = false;
        for (int spin = 0; spin < 200 && !got8; ++spin) {
            got8 = qwen_shadow_try_consume_prefetched(1u, 8u, kQ4Role, d0.data(), d1.data(), d2.data());
            if (!got8) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!got8) return 99;
        QwenDirectBundleIoStats st_sh{};
        qwen_direct_bundle_io_stats(&st_sh);
        if (st_sh.shadow_prefetch_submitted < 2u || st_sh.shadow_prefetch_hits != 2u) return 100;
        // Cached expert 2 must NOT have been prefetched.
        if (qwen_shadow_try_consume_prefetched(1u, 2u, kQ4Role, d0.data(), d1.data(), d2.data())) return 101;

        // Prefill bulk prefetch kick + pin_prefetched / release_pinned verification.
        std::array<std::uint32_t, 256> pf_freq{};
        pf_freq[8] = 90u;
        pf_freq[5] = 45u;
        qwen_shadow_kick_prefill_next_layer(1u, kQ4Stride, slot_map1.data(), 256u, pf_freq.data());
        const std::uint8_t * pin_src = nullptr;
        unsigned pin_slot = 0u;
        bool pinned8 = false;
        for (int spin = 0; spin < 200 && !pinned8; ++spin) {
            pinned8 = qwen_shadow_pin_prefetched(1u, 8u, kQ4Role, &pin_src, &pin_slot);
            if (!pinned8) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!pinned8 || !pin_src || pin_src[0] != pattern_byte(1u, 8u, 0u, 0u)) return 108;
        qwen_shadow_release_pinned(pin_slot, true);
        bool got5_pf = false;
        for (int spin = 0; spin < 200 && !got5_pf; ++spin) {
            got5_pf = qwen_shadow_try_consume_prefetched(1u, 5u, kQ4Role, d0.data(), d1.data(), d2.data());
            if (!got5_pf) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!got5_pf) return 109;
        QwenDirectBundleIoStats st_pf{};
        qwen_direct_bundle_io_stats(&st_pf);
        if (st_pf.prefill_prefetch_submitted < 2u || st_pf.prefill_prefetch_hits < 2u) return 110;

        // 7e. 2-layer cascade Shadow Prefetch (0 -> 1 -> 2 when layer 1 is all-hit) + Q4COAC01 Co-Activation save/load.
        const auto p2_q4 = scratch / "qwen4-expert-bundles/part-002.bin";
        if (!write_bundle_file(p2_q4, 2u, {11u}, kQ4Role, kQ4Role, kQ4Role)) return 112;
        const int fd2 = __wrap_open(p2_q4.string().c_str(), O_RDONLY | O_DIRECT);
        if (fd2 < 0) return 113;

        std::vector<float> w2(256u * 2048u, -1.0f);
        w2[11u * 2048u + 0u] = 12.0f;
        qwen_shadow_register_layer_router(2u, w2.data(), cur0.data(), 1u);

        // Observe > 64 distinct (il, ex) transitions to build 2-hop coact (0->1->2) and satisfy non_zero >= 64 for Q4COAC01.
        for (unsigned step = 0u; step < 36u; ++step) {
            const std::array<std::int32_t, 8> r0{ 3, int32_t(20u + step), 30, 31, 32, 33, 34, 35 };
            const std::array<std::int32_t, 8> r1{ 2, int32_t(50u + step), 60, 61, 62, 63, 64, 65 };
            const std::array<std::int32_t, 8> r2{ 11, int32_t(80u + step), 90, 91, 92, 93, 94, 95 };
            qwen_shadow_observe_layer_routes(0u, r0.data(), 8u);
            qwen_shadow_observe_layer_routes(1u, r1.data(), 8u);
            qwen_shadow_observe_layer_routes(2u, r2.data(), 8u);
        }
        const auto coact_bin = scratch / "moe-coact.bin";
        if (!qwen_shadow_save_coact(coact_bin.string().c_str())) return 114;
        if (!qwen_shadow_load_coact(coact_bin.string().c_str())) return 115;

        // Re-observe layer 0 so cur_ids_ matches cur_il=0, mark layer 1 100% cached and layer 2 expert 11 uncached.
        const std::array<std::int32_t, 8> r0_live{ 3, 21, 30, 31, 32, 33, 34, 35 };
        qwen_shadow_observe_layer_routes(0u, r0_live.data(), 8u);
        std::array<std::int32_t, 256> slot_map1_hit{};
        slot_map1_hit.fill(0);
        std::array<std::int32_t, 256> slot_map2{};
        slot_map2.fill(0);
        slot_map2[11] = -1;
        qwen_shadow_kick_next_layer_cascade(0u, 1u, kQ4Stride, slot_map1_hit.data(), slot_map2.data(), 256u, 3u);
        bool got11_l2 = false;
        for (int spin = 0; spin < 200 && !got11_l2; ++spin) {
            got11_l2 = qwen_shadow_try_consume_prefetched(2u, 11u, kQ4Role, d0.data(), d1.data(), d2.data());
            if (!got11_l2) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!got11_l2 || d0[0] != pattern_byte(2u, 11u, 0u, 0u)) return 116;

        __wrap_close(fd2);
        __wrap_close(fd1_shadow);
        __wrap_close(fd1);
    }

    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mock_inc = td_path / "mock_inc"
            mock_inc.mkdir(parents=True, exist_ok=True)

            (mock_inc / "ggml.h").write_text(
                NL.join([
                    "#pragma once",
                    "#include <cstddef>",
                    "#include <cstdint>",
                    "enum ggml_type { GGML_TYPE_F32 = 0, GGML_TYPE_I32 = 1, GGML_TYPE_Q4_0 = 2, GGML_TYPE_Q8_0 = 8 };",
                    "enum ggml_op { GGML_OP_NONE = 0, GGML_OP_RESHAPE = 1 };",
                    "enum ggml_status { GGML_STATUS_SUCCESS = 0, GGML_STATUS_FAILED = 1 };",
                    "struct ggml_context { int dummy; };",
                    "using ggml_backend_t = void *;",
                    "using ggml_backend_buffer_t = void *;",
                    "struct ggml_tensor {",
                    "    ggml_type type = GGML_TYPE_I32;",
                    "    ggml_op op = GGML_OP_NONE;",
                    "    int64_t ne[4]{256, 1, 1, 1};",
                    "    size_t nb[4]{4, 1024, 1024, 1024};",
                    "    ggml_tensor * src[2]{nullptr, nullptr};",
                    "    ggml_tensor * view_src = nullptr;",
                    "    size_t view_offs = 0;",
                    "    ggml_backend_buffer_t buffer = nullptr;",
                    "    void * data = nullptr;",
                    '    const char * name = "";',
                    "};",
                    "struct ggml_init_params { size_t mem_size; void * mem_buffer; bool no_alloc; };",
                    "inline size_t ggml_tensor_overhead() { return sizeof(ggml_tensor); }",
                    "inline int64_t ggml_nelements(const ggml_tensor * t) { return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]; }",
                    "inline size_t ggml_nbytes(const ggml_tensor * t) { return size_t(ggml_nelements(t)) * 4u; }",
                    "inline bool ggml_is_contiguous(const ggml_tensor *) { return true; }",
                    "inline const char * ggml_get_name(const ggml_tensor * t) { return t->name; }",
                    "ggml_context * ggml_init(ggml_init_params);",
                    "void ggml_free(ggml_context *);",
                    "ggml_tensor * ggml_new_tensor_1d(ggml_context *, ggml_type, int64_t);",
                    "ggml_tensor * ggml_view_1d(ggml_context *, ggml_tensor *, int64_t, size_t);",
                ]),
                encoding="utf-8",
            )
            (mock_inc / "ggml-backend.h").write_text(
                NL.join([
                    "#pragma once",
                    '#include "ggml.h"',
                    "ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(ggml_context *, ggml_backend_t);",
                    "size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t);",
                    "void ggml_backend_buffer_free(ggml_backend_buffer_t);",
                    "const char * ggml_backend_name(ggml_backend_t);",
                    "const char * ggml_backend_buffer_name(ggml_backend_buffer_t);",
                    "void ggml_backend_synchronize(ggml_backend_t);",
                    "void ggml_backend_tensor_set(ggml_tensor *, const void *, size_t, size_t);",
                    "void ggml_backend_tensor_set_async(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t);",
                    "void ggml_backend_tensor_get(const ggml_tensor *, void *, size_t, size_t);",
                    "ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t, ggml_tensor *, void *);",
                ]),
                encoding="utf-8",
            )
            (mock_inc / "ggml-alloc.h").write_text("#pragma once\n", encoding="utf-8")
            (mock_inc / "llama.h").write_text(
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
                    "enum llama_process_type { LLAMA_PROCESS_TYPE_NONE = 0, LLAMA_PROCESS_TYPE_DECODE = 1 };",
                    "inline int32_t llama_tokenize(const llama_vocab *, const char *, int32_t, llama_token *, int32_t, bool, bool) { return 0; }",
                    "inline int32_t llama_vocab_n_tokens(const llama_vocab *) { return 248320; }",
                    "inline llama_memory_t llama_get_memory(const llama_context *) { return nullptr; }",
                    "inline bool llama_memory_seq_rm(llama_memory_t, llama_seq_id, llama_pos, llama_pos) { return true; }",
                    "inline llama_pos llama_memory_seq_pos_min(llama_memory_t, llama_seq_id) { return 0; }",
                    "inline llama_pos llama_memory_seq_pos_max(llama_memory_t, llama_seq_id) { return 0; }",
                    "inline void llama_memory_clear(llama_memory_t, bool) {}",
                    "inline void llama_sampler_reset(llama_sampler *) {}",
                    "inline size_t llama_state_seq_get_size_ext(llama_context *, llama_seq_id, uint32_t) { return 0; }",
                    "inline size_t llama_state_seq_get_data_ext(llama_context *, uint8_t *, size_t, llama_seq_id, uint32_t) { return 0; }",
                    "inline size_t llama_state_seq_set_data_ext(llama_context *, const uint8_t *, size_t, llama_seq_id, uint32_t) { return 0; }",
                    "inline void llama_synchronize(llama_context *) {}",
                    "inline uint32_t llama_n_ctx(const llama_context *) { return 4096; }",
                    "inline float * llama_get_logits_ith(llama_context *, int32_t) { return nullptr; }",
                ]),
                encoding="utf-8",
            )
            (mock_inc / "llama-batch.h").write_text(
                NL.join([
                    "#pragma once",
                    '#include "llama.h"',
                    "#include <vector>",
                    "struct llama_batch_ext { std::vector<llama_token> tokens; };",
                    "inline bool llama_batch_ext_set_output_logits(llama_batch_ext *, int32_t, bool) { return true; }",
                ]),
                encoding="utf-8",
            )

            src_file = td_path / "phase3_contracts.cpp"
            exe_file = td_path / "phase3_contracts.exe"
            scratch_dir = td_path / "scratch"
            scratch_dir.mkdir(parents=True, exist_ok=True)
            src_file.write_text(cpp_src, encoding="utf-8")

            comp = subprocess.run(
                [
                    str(clangxx),
                    "-std=c++20",
                    "-O2",
                    f"-I{mock_inc}",
                    f"-I{ROOT / 'native/app'}",
                    f"-I{ROOT / 'native/qwen_flash_next'}",
                    str(src_file),
                    str(ROOT / "native/app/completed_expert_routes.cpp"),
                    "-o",
                    str(exe_file),
                ],
                env=env,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=90,
            )
            self.assertEqual(comp.returncode, 0, f"clang++ compile failed:\n{comp.stderr}")

            run = subprocess.run(
                [str(exe_file), str(scratch_dir)],
                env=env,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=60,
            )
            self.assertEqual(run.returncode, 0, f"Phase 3 C++20 contract failed (rc={run.returncode}):\n{run.stderr}")

    def test_ps5_elf_compile_and_symbol_parity_for_qwen4_cache_and_capture(self) -> None:
        host_paths = _load_local_host_paths()
        ws_str = host_paths.get("ps5_workspace")
        fn_str = host_paths.get("flash_next_cache_dir")
        if not ws_str or not fn_str:
            self.skipTest("Local PS5 toolchain / provenance not configured in .local/host-paths.private.json")

        ws = Path(ws_str)
        fn_cache = Path(fn_str)
        prov = fn_cache / "current/provenance"
        cache_prov = fn_cache / "performance-20261102/selected-cache-original-overlay-object-65094"
        llama_src = fn_cache / "upstream/llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569"
        if not (ws.is_dir() and prov.is_dir() and cache_prov.is_dir() and llama_src.is_dir()):
            self.skipTest("Required PS5 toolchain / provenance directories missing on host")

        msys_bin = ws / "toolchain/msys-clang64/clang64/bin"
        shaderc_bin = ws / "toolchain/shaderc-clang64/clang64/bin"
        llvm_bin = ws / "toolchain/llvm-mingw-20261006-ucrt-x86_64/bin"
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join([str(msys_bin), str(shaderc_bin), str(llvm_bin), env.get("PATH", "")])

        seb = json.loads((prov / "selected-entry-build.private.json").read_text(encoding="utf-8"))
        ret = json.loads((prov / "retained-relink-inputs.private.json").read_text(encoding="utf-8"))
        remap: dict[str, str] = {}
        for item in ret:
            if isinstance(item, dict) and "original_path" in item and "path" in item:
                remap[item["original_path"]] = item["path"]
                remap[item["original_path"].replace("\\", "/")] = item["path"]

        app_inc = ROOT / "native/app"
        nm_exe = llvm_bin / "llvm-nm.exe"

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            api_overlay = out_dir / "api_headers"
            api_overlay.mkdir(parents=True, exist_ok=True)
            for header_name in (
                "openai_server.h",
                "qwen_api_optim.h",
                "llama_engine.h",
                "model_identity_namespace.h",
                "indexed_probation_policy.h",
                "scheduler_slot_maps.h",
                "uma_stream_read.h",
                "vk_prefill_pipeline.h",
                "direct_gpu_bundle_io.h",
                "direct_gpu_bundle_io.inc",
                "ple_precast_fusion.h",
                "ple_precast_fusion.inc",
                "moe_residency_codec.h",
                "resident_output_q8_cache_reset.h",
                "resident_weight_retention.h",
                "qwen_vk_fused_hooks.inc",
            ):
                shutil.copy2(app_inc / header_name, api_overlay / header_name)

            # 1. Compile qwen_api_capture.o (completed_expert_routes.cpp) for x86_64-sie-ps5 and audit symbols.
            capture_cpp = app_inc / "completed_expert_routes.cpp"
            capture_obj = out_dir / "qwen4_capture.o"
            cc_cap = builder.build_route_capture_compile_command(
                seb["commands"][1], capture_cpp, capture_obj, app_inc, llama_src
            )
            res_cap = subprocess.run(
                cc_cap, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180
            )
            self.assertEqual(res_cap.returncode, 0, res_cap.stderr[-3000:])
            orig_cap_path = Path(
                next(v for k, v in remap.items() if "58b802f609c8221b-capture.o" in v or "58b802f609c8221b-capture.o" in k)
            )
            cap_syms = builder._defined_external_symbols(nm_exe, capture_obj, env)
            miss_cap = builder._defined_external_symbols(nm_exe, orig_cap_path, env) - cap_syms
            self.assertEqual(miss_cap, set(), f"Missing capture ELF symbols: {sorted(miss_cap)}")

            # 2. Compile qwen_api_cache.o for Profile A Q4_0 (3,968 max slots).
            cache_rec = json.loads((cache_prov / "result.private.json").read_text(encoding="utf-8"))
            cache_vfs_rewritten = builder.rewrite_vfs_overlay(
                json.loads((cache_prov / "selected-view.private.json").read_text(encoding="utf-8")),
                app_inc,
                cache_prov,
            )
            cache_vfs_out = out_dir / "cache-selected-view.overlay.json"
            cache_vfs_out.write_text(json.dumps(cache_vfs_rewritten, indent=2) + "\n", encoding="utf-8")

            raw_cache_cpp = (cache_prov / "cache.private.cpp").read_text(encoding="utf-8")
            pre_slots_cache_cpp = builder.transform_cache_wide_batch_and_hot_prewarm(
                builder.transform_cache_zero_submit_moe_sync(
                    builder.transform_cache_direct_bundle_io(
                        builder.transform_cache_all_hit_fastpath(raw_cache_cpp)
                    )
                ),
                max_batch=512,
            )
            orig_cache_path = Path(
                next(v for k, v in remap.items() if "9ff5e9628df23bea-cache.o" in v or "9ff5e9628df23bea-cache.o" in k)
            )
            orig_cache_syms = builder._defined_external_symbols(nm_exe, orig_cache_path, env)

            for label, slot_cap in (("profile_a_q4_0", 3968),):
                cache_cpp_out = out_dir / f"qwen4_cache_{label}.private.cpp"
                transformed_cache_cpp = builder.transform_cache_multigroup_and_continuous_decode(
                    builder.transform_cache_expanded_moe_slots(
                        pre_slots_cache_cpp, max_active_slots=slot_cap, min_active_slots=2048
                    ),
                    max_active_slots=slot_cap,
                    min_active_slots=2048,
                )
                self.assertIn("slots<2048||slots>3968", transformed_cache_cpp)
                cache_cpp_out.write_text(
                    transformed_cache_cpp,
                    encoding="utf-8",
                    newline="\n",
                )
                cache_obj = out_dir / f"qwen4_cache_{label}.o"
                cc_cache = builder.build_cache_compile_command(
                    cache_rec["command"], cache_cpp_out, cache_obj, app_inc, api_overlay, cache_vfs_out
                )
                res_cache = subprocess.run(
                    cc_cache, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180
                )
                self.assertEqual(res_cache.returncode, 0, f"{label} compile failed:\n{res_cache.stderr[-3000:]}")
                new_syms = builder._defined_external_symbols(nm_exe, cache_obj, env)
                miss_cache = orig_cache_syms - new_syms
                self.assertEqual(miss_cache, set(), f"Missing {label} cache ELF symbols: {sorted(miss_cache)}")
                for expected_export in (
                    "qwen_app_moe_actual_slots",
                    "qwen_app_moe_occupied_slots",
                    "qwen_app_moe_prewarm_stats",
                    "qwen_app_moe_save_residency",
                    "qwen_app_moe_prewarm_residency",
                    "qwen_direct_bundle_io_stats",
                    "qwen_app_moe_slot_map_layer",
                    "qwen_app_moe_check_all_hit_readonly",
                    "qwen_app_moe_commit_all_hit_layer",
                    "qwen_app_moe_refill_and_publish_layer",
                    "qwen_shadow_register_layer_router",
                    "qwen_shadow_kick_next_layer",
                    "qwen_shadow_kick_prefill_next_layer",
                    "qwen_shadow_try_consume_prefetched",
                    "qwen_shadow_pin_prefetched",
                    "qwen_shadow_release_pinned",
                    "qwen_app_moe_begin_prefill_topic",
                    "qwen_app_moe_handoff_prefill_topic",
                    "qwen_app_moe_topic_handoff_count",
                ):
                    self.assertIn(expected_export, new_syms, f"{label} missing export {expected_export}")


if __name__ == "__main__":
    unittest.main()
