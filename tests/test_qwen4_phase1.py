# SPDX-License-Identifier: MIT
"""Offline host contract tests for PS5-Qwen4 Phase 1 (patch, C++20 layouts, C encoders, Profile A/B packer)."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import convert_qwen4
import qwen4

UPSTREAM_CANDIDATE = Path(
    r"D:\PS5-AI\qwen-flash-next\upstream\llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569"
)


def find_clangxx() -> Path | None:
    for rel in (
        "ps5-ai/toolchain/llvm-mingw-20261006-ucrt-x86_64/bin/clang++.exe",
        "ps5-ai/toolchain/msys-clang64/clang64/bin/clang++.exe",
    ):
        cand = Path.home() / rel
        if cand.is_file():
            return cand
    return None


class Qwen4Phase1Tests(unittest.TestCase):
    def test_qwen4_safe_relpath_contract(self):
        for valid in (
            "LICENSE",
            "config.json",
            "model-00001-of-00033.safetensors",
            "tokenizer-compat/tokenizer.json",
            "tokenizer-compat/chat_template.jinja",
        ):
            self.assertEqual(qwen4.safe_relpath(valid), valid)

        for invalid in (
            "",
            "/etc/passwd",
            "../config.json",
            "tokenizer-compat/../secret",
            r"tokenizer-compat\tokenizer.json",
            "C:config.json",
            "tokenizer-compat/",
            "a/b/c/d.json",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                qwen4.safe_relpath(invalid)

    def test_session_response_multi_chunk_read_contract(self):
        class FakeRaw:
            def __init__(self, pieces: list[bytes]) -> None:
                self._pieces = list(pieces)

            def read(self, amt: int, decode_content: bool = False) -> bytes:
                if not self._pieces:
                    return b""
                head = self._pieces.pop(0)
                if len(head) > amt:
                    self._pieces.insert(0, head[amt:])
                    return head[:amt]
                return head

        class FakeResp:
            status_code = 206
            headers = {"Content-Range": "bytes 0-9/10"}
            url = "https://huggingface.co/test"

            def __init__(self) -> None:
                self.raw = FakeRaw([b"abc", b"defg", b"hij"])

            def close(self) -> None:
                pass

        with qwen4.SessionResponse(FakeResp()) as sr:
            self.assertEqual(sr.read(10), b"abcdefghij")

    def test_patch_0006_touches_only_cpp_and_applies_cleanly(self):
        patch_path = ROOT / "patches/llama/0006-qwen4-moe-vocab-and-hc-norm.patch"
        self.assertTrue(patch_path.is_file())
        text = patch_path.read_text(encoding="utf-8")
        self.assertIn('tokenizer_pre == "qwen4"', text)
        self.assertIn("ignore_merges = true;", text)
        self.assertIn('cb(norm, "norm", il);', text)
        self.assertNotIn(".py", text)

        if UPSTREAM_CANDIDATE.is_dir():
            res = subprocess.run(
                ["git", "-C", str(UPSTREAM_CANDIDATE), "apply", "--check", str(patch_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_cpp20_qwen4_bundle_layout_contracts(self):
        clangxx = find_clangxx()
        if clangxx is None:
            self.skipTest("Host clang++ toolchain not present")

        probe_src = r"""
#include "qwen4_bundle_layout.h"
#include <cassert>
#include <stdexcept>

int main() {
    using namespace qwen4_app;

    auto loc4 = Qwen4ExpertQ4BundleLayout::locate(39, 255);
    assert(loc4.part == 39);
    assert(loc4.offset == 255ull * 1769472ull);
    assert(loc4.bytes == 1769472ull);
    assert(Qwen4ExpertQ4BundleLayout::part_bytes(0) == 452984832ull);
    assert(Qwen4ExpertQ4BundleLayout::role_offset(1) == 589824ull);
    assert(Qwen4ExpertQ4BundleLayout::role_offset(2) == 1179648ull);
    assert(Qwen4ExpertQ4BundleLayout::active_slots_3bank == 3456u);
    assert(Qwen4ExpertQ4BundleLayout::active_slots_4bank == 4096u);

    auto loc2 = Qwen4ExpertQ2BundleLayout::locate(12, 7);
    assert(loc2.part == 12);
    assert(loc2.offset == 7ull * 983040ull);
    assert(loc2.bytes == 983040ull);
    assert(Qwen4ExpertQ2BundleLayout::part_bytes(39) == 251658240ull);
    assert(Qwen4ExpertQ2BundleLayout::active_slots_3bank == 6144u);

    bool threw = false;
    try {
        (void)Qwen4ExpertQ4BundleLayout::locate(40, 0);
    } catch (const std::out_of_range &) {
        threw = true;
    }
    assert(threw);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cpp_file = tmp_dir / "probe.cpp"
            exe_file = tmp_dir / ("probe.exe" if os.name == "nt" else "probe")
            cpp_file.write_text(probe_src, encoding="utf-8")
            env = os.environ.copy()
            env["PATH"] = str(clangxx.parent) + os.pathsep + env.get("PATH", "")
            comp = subprocess.run(
                [
                    str(clangxx),
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(ROOT / "native/qwen4"),
                    str(cpp_file),
                    "-o",
                    str(exe_file),
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, msg=comp.stderr)
            run = subprocess.run([str(exe_file)], env=env, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, msg=run.stderr)

    def test_compile_c_encoders_and_pack_profiles_end_to_end(self):
        if not (UPSTREAM_CANDIDATE / "gguf-py").is_dir():
            self.skipTest("Pinned gguf-py tree not present")
        try:
            clang = convert_qwen4.find_host_clang()
        except FileNotFoundError:
            self.skipTest("Host clang not present")

        sys.path.insert(0, str(UPSTREAM_CANDIDATE / "gguf-py"))
        try:
            import gguf
            import numpy as np
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional gguf/numpy not installed in active Python interpreter: {exc}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            enc_dir = tmp_dir / "encoders"
            enc_receipt = convert_qwen4.compile_encoders(enc_dir, clang)
            self.assertTrue(enc_receipt["self_test_passed"])

            # Miniature 2-layer x 4-expert x (256x64 = 16,384 values -> 9,216 B Q4_0; Wait: use 256x1024 = 262,144 so Q4_0 & Q2_K/Q2_0 stay 16 KiB-aligned!)
            # Even better: 1024 * 1024 = 1,048,576 values x 2 layers x 2 experts = exact 16 KiB-aligned matrices (~24 MB total, runs in <0.5s!)
            trunk_layers = 2
            experts = 2
            matrix_values = 1048576

            bf16_dir = tmp_dir / "bf16"
            bf16_dir.mkdir()

            # Split 1: pure BF16 PLE + token_embd (must be hard-linked untouched)
            split1 = bf16_dir / "split-01-ple.gguf"
            w1 = gguf.GGUFWriter(split1, "qwen4exp")
            ple_arr = np.full((64, 2048), 0x3C00, dtype=np.uint16)
            emb_arr = np.full((64, 2048), 0x3800, dtype=np.uint16)
            w1.add_tensor("per_layer_token_embd.weight", ple_arr.view(np.uint8), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w1.add_tensor("token_embd.weight", emb_arr.view(np.uint8), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w1.write_header_to_file()
            w1.write_kv_data_to_file()
            w1.write_tensors_to_file()
            w1.close()

            # Split 2: routed experts + resident BF16 output.weight + BF16 blk.1.ple_conv1d.weight + F32 norm
            split2 = bf16_dir / "split-02-trunk.gguf"
            w2 = gguf.GGUFWriter(split2, "qwen4exp")
            exp_arr = np.full((experts, 512, 2048), 0x3C00, dtype=np.uint16)
            for l in range(trunk_layers):
                for role in ("gate", "up", "down"):
                    w2.add_tensor(
                        f"blk.{l}.ffn_{role}_exps.weight",
                        exp_arr.view(np.uint8),
                        raw_dtype=gguf.GGMLQuantizationType.BF16,
                    )
            ple_conv = np.full((4, 8192), 0x3E00, dtype=np.uint16)
            out_w = np.full((64, 2048), 0x3C00, dtype=np.uint16)
            norm_w = np.ones((2048,), dtype=np.float32)
            w2.add_tensor("blk.1.ple_conv1d.weight", ple_conv.view(np.uint8), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w2.add_tensor("output.weight", out_w.view(np.uint8), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w2.add_tensor("blk.0.attn_norm.weight", norm_w)
            w2.write_header_to_file()
            w2.write_kv_data_to_file()
            w2.write_tensors_to_file()
            w2.close()

            bf16_receipt = {
                "schema": "ps5-qwen4-bf16-conversion-v1",
                "files": [
                    {"path": split1.name, "bytes": split1.stat().st_size, "sha256": convert_qwen4.file_sha256(split1)},
                    {"path": split2.name, "bytes": split2.stat().st_size, "sha256": convert_qwen4.file_sha256(split2)},
                ],
            }
            (bf16_dir / "model-receipt.json").write_text(json.dumps(bf16_receipt), encoding="utf-8")

            # Profile A: Q4_0 experts + Q8_0 resident + BF16 PLE/conv1d
            out_a = tmp_dir / "profile_a"
            rec_a = convert_qwen4.pack_profile(
                bf16_dir,
                UPSTREAM_CANDIDATE,
                enc_dir / "encoders-receipt.json",
                out_a,
                profile="q4_0_q8_resident",
                trunk_layers=trunk_layers,
                experts=experts,
                matrix_values=matrix_values,
            )
            self.assertTrue(rec_a["completed"])
            self.assertEqual(rec_a["bundle_magic"], "Q4EXQ401")
            self.assertTrue(rec_a["files"][0]["reused_original_bf16_hardlink"])
            self.assertEqual(split1.stat().st_ino, (out_a / split1.name).stat().st_ino)

            r2_a = gguf.GGUFReader(out_a / split2.name, "r")
            types_a = {t.name: t.tensor_type for t in r2_a.tensors}
            self.assertEqual(types_a["blk.0.ffn_gate_exps.weight"], gguf.GGMLQuantizationType.Q4_0)
            self.assertEqual(types_a["blk.1.ffn_down_exps.weight"], gguf.GGMLQuantizationType.Q4_0)
            self.assertEqual(types_a["output.weight"], gguf.GGMLQuantizationType.Q8_0)
            self.assertEqual(types_a["blk.1.ple_conv1d.weight"], gguf.GGMLQuantizationType.BF16)
            self.assertEqual(types_a["blk.0.attn_norm.weight"], gguf.GGMLQuantizationType.F32)
            convert_qwen4._close_gguf_reader(r2_a)
            del r2_a
            gc.collect()

            # Profile B: Gate/Up Q2_K + Down Q2_0 + Q8_0 resident + BF16 PLE/conv1d
            out_b = tmp_dir / "profile_b"
            rec_b = convert_qwen4.pack_profile(
                bf16_dir,
                UPSTREAM_CANDIDATE,
                enc_dir / "encoders-receipt.json",
                out_b,
                profile="q2_mixed_q8_resident",
                trunk_layers=trunk_layers,
                experts=experts,
                matrix_values=matrix_values,
            )
            self.assertTrue(rec_b["completed"])
            self.assertEqual(rec_b["bundle_magic"], "Q4EXQ201")
            r2_b = gguf.GGUFReader(out_b / split2.name, "r")
            types_b = {t.name: t.tensor_type for t in r2_b.tensors}
            self.assertEqual(types_b["blk.0.ffn_gate_exps.weight"], gguf.GGMLQuantizationType.Q2_K)
            self.assertEqual(types_b["blk.0.ffn_up_exps.weight"], gguf.GGMLQuantizationType.Q2_K)
            self.assertEqual(types_b["blk.0.ffn_down_exps.weight"], gguf.GGMLQuantizationType.Q2_0)
            self.assertEqual(types_b["output.weight"], gguf.GGMLQuantizationType.Q8_0)
            self.assertEqual(types_b["blk.1.ple_conv1d.weight"], gguf.GGMLQuantizationType.BF16)
            convert_qwen4._close_gguf_reader(r2_b)
            del r2_b
            gc.collect()

    def test_pack_quantize_mtp_pure_stdlib_hardlink_and_blk40_quantization(self) -> None:
        import struct

        def make_min_gguf(path: Path, tensors_spec: list[tuple[str, list[int], int, bytes]]) -> None:
            buf = bytearray()
            buf += struct.pack("<4sIQQ", b"GGUF", 3, len(tensors_spec), 1)
            key = b"general.architecture"
            val = b"qwen4exp"
            buf += struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(val)) + val
            rel_offsets = []
            cur = 0
            for _, _, _, payload in tensors_spec:
                rel_offsets.append(cur)
                cur = (cur + len(payload) + 31) // 32 * 32
            for (name, ne, ttype, _), roff in zip(tensors_spec, rel_offsets):
                nb = name.encode("utf-8")
                buf += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(ne))
                for d in ne:
                    buf += struct.pack("<Q", d)
                buf += struct.pack("<IQ", ttype, roff)
            buf += bytes((-len(buf)) % 32)
            for _, _, _, payload in tensors_spec:
                buf += payload
                buf += bytes((-len(buf)) % 32)
            path.write_bytes(bytes(buf))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            enc_dir = tmp / "enc"
            convert_qwen4.compile_encoders(enc_dir)

            src_dir = tmp / "src_prof_a"
            (src_dir / "bundles").mkdir(parents=True)
            b0 = src_dir / "bundles/part-000.bin"
            b0.write_bytes(b"\x5A" * 16384)
            (src_dir / "bundles/bundle-manifest.json").write_text('{"schema":"ps5-qwen4-expert-bundles-v1"}\n', encoding="utf-8")

            s_trunk = src_dir / "split-01-trunk.gguf"
            make_min_gguf(s_trunk, [("blk.0.attn_norm.weight", [64], 0, b"\x00\x00\x80\x3f" * 64)])

            s_mtp = src_dir / "split-02-mtp.gguf"
            bf16_one = b"\x00\x3c"
            make_min_gguf(
                s_mtp,
                [
                    ("blk.40.ffn_gate_exps.weight", [64, 4, 2], 30, bf16_one * (64 * 4 * 2)),
                    ("blk.40.nextn.eh_proj.weight", [64, 32], 30, bf16_one * (64 * 32)),
                    ("blk.40.nextn.hnorm.weight", [64], 0, b"\x00\x00\x80\x3f" * 64),
                ],
            )

            rec_in = {
                "schema": "ps5-qwen4-profile-conversion-v1",
                "profile": "q4_0_q8_resident",
                "files": [
                    {"path": s_trunk.name, "bytes": s_trunk.stat().st_size, "sha256": convert_qwen4.file_sha256(s_trunk)},
                    {"path": s_mtp.name, "bytes": s_mtp.stat().st_size, "sha256": convert_qwen4.file_sha256(s_mtp)},
                ],
            }
            (src_dir / "model-receipt.private.json").write_text(json.dumps(rec_in), encoding="utf-8")

            out_dir = tmp / "out_prof_a_mtp"
            out_rec = convert_qwen4.pack_quantize_mtp(src_dir, enc_dir / "encoders-receipt.json", out_dir, trunk_layers=40)
            self.assertTrue(out_rec["mtp_quantized"])
            self.assertEqual(out_rec["mtp_quantized_tensors"], 2)
            self.assertTrue(out_rec["files"][0]["reused_trunk_hardlink"])
            self.assertFalse(out_rec["files"][1]["reused_trunk_hardlink"])
            self.assertEqual(s_trunk.stat().st_ino, (out_dir / s_trunk.name).stat().st_ino)
            self.assertEqual(b0.stat().st_ino, (out_dir / "bundles/part-000.bin").stat().st_ino)

            _, _, _, out_tensors = convert_qwen4._parse_raw_gguf_header(out_dir / s_mtp.name)
            tmap = {t["name"]: t["tensor_type"] for t in out_tensors}
            self.assertEqual(tmap["blk.40.ffn_gate_exps.weight"], 2)   # GGML_TYPE_Q4_0
            self.assertEqual(tmap["blk.40.nextn.eh_proj.weight"], 8)   # GGML_TYPE_Q8_0
            self.assertEqual(tmap["blk.40.nextn.hnorm.weight"], 0)     # GGML_TYPE_F32


if __name__ == "__main__":
    unittest.main()
