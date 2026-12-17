#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Host conversion, tensor-layout audit, and PS5 bundle packer for Qwen4-35B-A3B.

Supports:
  - compile-encoders : Build and self-test deterministic C Q4_0, Q8_0, Q2_K, and Q2_0 DLL
  - audit-plan       : Zero-weight-RAM metadata audit and Profile 0/A/B memory pricing
  - convert-bf16     : Profile 0 bounded (<= 8 MiB chunk) reference BF16 GGUF conversion
  - pack-profile     : Profile A (Q4_0 experts + Q8_0 resident + BF16 PLE, top-8) and
                       Profile B (Gate/Up Q2_K + Down Q2_0 experts + Q8_0 resident + BF16 PLE)

Zero console traffic or learned inference occurs in this module.
"""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bounded_conversion import CHUNK_BYTES, ChunkCursor, wrap_transforms
from qwen4 import BASE, GEOM, LOCK, atomic_replace, fetch_range, json_write, safe_name

ROOT = Path(__file__).resolve().parents[1]
PLE_CONV_TENSOR = "blk.1.ple_conv1d.weight"
EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\Z")
LAYER_RE = re.compile(r"^blk\.(\d+)\.")

HASH_KEYS = {
    "ple_embedding.layer_multipliers": "qwen4exp.ple.layer_multipliers",
    "ple_embedding.ngram_heads_offsets": "qwen4exp.ple.head_offsets",
    "ple_embedding.ngram_heads_vocab_sizes": "qwen4exp.ple.head_vocab_sizes",
}

C_ENCODER_SOURCES = (
    "expert_q4_quantize.c",
    "resident_output_q8_quantize.c",
    "expert_q2k_quantize.c",
    "expert_q2_mse_quantize.c",
)


def file_sha256(path: Path, deadline: float | None = None) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Host file verification deadline exceeded")
            block = stream.read(8 << 20)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def file_record(path: Path) -> dict:
    p = Path(path).resolve()
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)}


def file_identity(path: Path) -> tuple:
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def placement(name: str, trunk_layers: int = 40) -> str:
    m = LAYER_RE.match(name)
    if m and int(m.group(1)) >= trunk_layers:
        return "skipped_mtp"
    if name == "per_layer_token_embd.weight":
        return "lazy_ple"
    if name == "token_embd.weight":
        return "mapped_embeddings"
    if ".ffn_" in name and "_exps.weight" in name:
        return "mapped_experts"
    return "device_weights"


def find_host_clang(explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Explicit clang not found: {explicit}")
        return explicit.resolve()
    candidates = [
        Path.home() / "ps5-ai/toolchain/msys-clang64/clang64/bin/clang.exe",
        Path.home() / "ps5-ai/toolchain/llvm-mingw-20261006-ucrt-x86_64/bin/clang.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    which = shutil.which("clang")
    if which:
        return Path(which).resolve()
    raise FileNotFoundError("Host clang compiler not found; pass --clang")


def _close_gguf_reader(reader) -> None:
    data = getattr(reader, "data", None)
    mm = getattr(data, "_mmap", None)
    if mm is not None:
        mm.close()


def _unload_cdll(lib) -> None:
    if os.name == "nt" and lib is not None:
        handle = getattr(lib, "_handle", None)
        if handle:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.FreeLibrary.argtypes = [ctypes.c_void_p]
            k32.FreeLibrary(ctypes.c_void_p(handle))


def compile_encoders(out_dir: Path, clang_path: Path | None = None) -> dict:
    clang = find_host_clang(clang_path)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dll_name = "qwen4_host_quantizers.dll" if os.name == "nt" else "libqwen4_host_quantizers.so"
    dll_path = out_dir / dll_name
    sources = [ROOT / "tools" / s for s in C_ENCODER_SOURCES]
    cmd = [
        str(clang),
        "-O3",
        "-mf16c",
        "-shared",
        *(["-Wl,--export-all-symbols"] if os.name == "nt" else ["-fPIC"]),
        *[str(s) for s in sources],
        "-o",
        str(dll_path),
    ]
    env = os.environ.copy()
    env["PATH"] = str(clang.parent) + os.pathsep + env.get("PATH", "")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Encoder compilation failed:\n{res.stdout}\n{res.stderr}")

    lib = ctypes.CDLL(str(dll_path))
    fn_q4 = lib.qwen_quantize_bf16_q4_0
    fn_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q4.restype = ctypes.c_int

    fn_q8 = lib.qwen_resident_bf16_to_q8
    fn_q8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q8.restype = ctypes.c_int

    fn_q2k = lib.qwen_quantize_bf16_q2_K
    fn_q2k.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q2k.restype = ctypes.c_int

    fn_q20 = lib.qwen_quantize_bf16_q2_0
    fn_q20.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q20.restype = ctypes.c_int

    # Deterministic 256-value BF16 self-test across all 4 encoders
    test_bf16 = (ctypes.c_uint16 * 256)(*[0x3C00 if (i % 2 == 0) else 0xBC00 for i in range(256)])
    buf_q4 = (ctypes.c_uint8 * (256 // 32 * 18))()
    buf_q8 = (ctypes.c_uint8 * (256 // 32 * 34))()
    buf_q2k = (ctypes.c_uint8 * 84)()
    buf_q20 = (ctypes.c_uint8 * (256 // 64 * 18))()

    if fn_q4(test_bf16, buf_q4, 256) != 0:
        raise RuntimeError("Self-test failed for qwen_quantize_bf16_q4_0")
    if fn_q8(test_bf16, buf_q8, 256) != 1:
        raise RuntimeError("Self-test failed for qwen_resident_bf16_to_q8")
    if fn_q2k(test_bf16, buf_q2k, 256) != 0:
        raise RuntimeError("Self-test failed for qwen_quantize_bf16_q2_K")
    if fn_q20(test_bf16, buf_q20, 256) != 0:
        raise RuntimeError("Self-test failed for qwen_quantize_bf16_q2_0")
    _unload_cdll(lib)
    del lib
    gc.collect()

    receipt = {
        "schema": "ps5-qwen4-host-encoders-v1",
        "compiler": str(clang),
        "library": file_record(dll_path),
        "sources": {s.name: file_record(s) for s in sources},
        "self_test_passed": True,
        "console_operations": 0,
    }
    json_write(out_dir / "encoders-receipt.json", receipt)
    return receipt


def load_upstream_converter(upstream_dir: Path):
    upstream_dir = upstream_dir.resolve()
    if not (upstream_dir / "conversion/qwen4exp.py").is_file():
        raise FileNotFoundError(f"Pinned upstream llama.cpp tree missing at {upstream_dir}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    for p in (str(upstream_dir / "gguf-py"), str(upstream_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import gguf
    import transformers
    from transformers import PreTrainedTokenizerFast
    if not hasattr(transformers, "TokenizersBackend"):
        setattr(transformers, "TokenizersBackend", PreTrainedTokenizerFast)
    import conversion
    from conversion.base import ModelBase
    from conversion.qwen4exp import Qwen4ExpTextModel

    class Qwen4MoeAdapterTextModel(Qwen4ExpTextModel):
        """In-memory adapter preserving unmodified upstream Python files."""

        model_arch = Qwen4ExpTextModel.model_arch

        def set_vocab(self):
            compat = self.dir_model / "tokenizer-compat"
            if (self.dir_model / "tokenizer.json").is_file() or not (compat / "tokenizer.json").is_file():
                super().set_vocab()
                return
            orig_dir = self.dir_model
            self.dir_model = compat
            try:
                super().set_vocab()
            finally:
                self.dir_model = orig_dir

        def get_vocab_base_pre(self, tokenizer) -> str:
            res = super().get_vocab_base_pre(tokenizer)
            tok_json = self.dir_model / "tokenizer.json"
            if not tok_json.is_file():
                tok_json = self.dir_model / "tokenizer-compat/tokenizer.json"
            if res == "qwen35" and tok_json.is_file():
                data = json.loads(tok_json.read_text(encoding="utf-8"))
                if data.get("model", {}).get("ignore_merges"):
                    return "qwen4"
            return res

    conversion.TEXT_MODEL_MAP["Qwen4MoeForConditionalGeneration"] = "qwen4exp"
    conversion.TEXT_MODEL_MAP["Qwen4MoeForCausalLM"] = "qwen4exp"
    ModelBase.register("Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM")(
        Qwen4MoeAdapterTextModel
    )
    return gguf, Qwen4MoeAdapterTextModel


def read_i64_constants(cache: Path, row: dict, fetch_remote: bool = False) -> list[int]:
    count = math.prod(row["shape"])
    if row["dtype"] != "I64" or not (0 < count <= 1024):
        raise ValueError("Invalid PLE I64 constant tensor metadata")
    local_shard = cache / "model" / safe_name(row["file"])
    if local_shard.is_file():
        with local_shard.open("rb") as stream:
            stream.seek(row["file_offset"])
            raw = stream.read(count * 8)
    elif fetch_remote:
        raw = fetch_range(BASE + safe_name(row["file"]), row["file_offset"], count * 8)
    else:
        raise FileNotFoundError(
            f"Local shard {local_shard.name} not downloaded; pass --fetch-i64-constants to range-read 280 B"
        )
    if len(raw) != count * 8:
        raise ValueError("Truncated PLE I64 constant bytes")
    return list(struct.unpack("<" + "q" * count, raw))


def audit_plan(cache: Path, upstream_dir: Path, *, fetch_i64_constants: bool = False) -> dict:
    import torch

    gguf, adapter_cls = load_upstream_converter(upstream_dir)
    manifest = json.loads((cache / "metadata/checkpoint.json").read_text(encoding="utf-8"))
    config = json.loads((cache / "model/config.json").read_text(encoding="utf-8"))
    tc = config["text_config"]
    layers = tc["num_hidden_layers"]
    if (layers, tc["num_experts"], tc["num_experts_per_tok"], tc["hidden_size"]) != (40, 256, 8, 2048):
        raise ValueError("Qwen4-35B-A3B trunk dimensions differ from pinned contract")

    excluded = []
    constants = {}
    original_names = {}
    raw_copies = []
    embedding_copies = []

    class MetadataOnlyQwen4Model(adapter_cls):
        model_arch = adapter_cls.model_arch

        def index_tensors(self, remote_hf_model_id=None):
            type(self)._original_block_count = layers
            type(self).opt_num_mtp_layers = 0
            indexed = {}
            for name, row in manifest["tensors"].items():
                if row["dtype"] == "I64":
                    values = read_i64_constants(cache, row, fetch_remote=fetch_i64_constants)
                    key = next((k for suffix, k in HASH_KEYS.items() if name.endswith(suffix)), None)
                    if key is None or key in constants:
                        raise ValueError(f"Unexpected or duplicate I64 constant tensor: {name}")
                    constants[key] = values
                    gen = lambda values=values: torch.tensor(values, dtype=torch.int64)
                elif row["dtype"] == "BF16":
                    gen = lambda shape=row["shape"]: torch.empty(shape, dtype=torch.float32, device="meta")
                else:
                    raise ValueError(f"Unexpected dtype in checkpoint: {row['dtype']}")
                item = self.filter_tensors((name, gen))
                if item is None:
                    if "visual." not in name:
                        raise ValueError(f"Non-vision tensor unexpectedly excluded: {name}")
                    excluded.append(name)
                else:
                    if item[0] in indexed:
                        raise ValueError(f"Duplicate filtered tensor: {item[0]}")
                    indexed[item[0]] = item[1]
                    original_names[item[0]] = name
            return indexed

    model = MetadataOnlyQwen4Model(
        cache / "model", gguf.LlamaFileType.MOSTLY_BF16, Path("unused-qwen4-meta.gguf"), dry_run=True
    )
    expected = {}
    forced_f32 = [
        gguf.MODEL_TENSOR.FFN_GATE_INP,
        gguf.MODEL_TENSOR.FFN_GATE_INP_SHEXP,
        gguf.MODEL_TENSOR.SSM_CONV1D,
        gguf.MODEL_TENSOR.INDEXER_PROJ,
    ]
    for name, gen in model.model_tensors.items():
        if any(name.endswith(suffix) for suffix in HASH_KEYS):
            continue
        bid = next((int(part) for part in name.split(".") if part.isdecimal()), None)
        meta_tensor = gen()
        if meta_tensor.device.type != "meta":
            raise ValueError("Metadata plan must not materialize BF16 weights in host RAM")
        for mapped, tensor in model.modify_tensors(meta_tensor, name, bid):
            shape = [int(v) for v in tensor.shape]
            qtype = model.tensor_force_quant(name, mapped, bid, len(shape))
            if qtype is not False:
                raise ValueError("Unexpected forced quantization in BF16 reference plan")
            is_f32 = (
                len(shape) <= 1
                or mapped.endswith("_norm.weight")
                or any(model.match_model_tensor_name(mapped, key, bid) for key in forced_f32)
                or mapped[-7:] not in (".weight", ".lora_a", ".lora_b")
            )
            dtype = "F32" if is_f32 else "BF16"
            expected[mapped] = {
                "shape": shape,
                "dtype": dtype,
                "bytes": math.prod(shape) * (4 if is_f32 else 2),
                "placement": placement(mapped, layers),
            }
            original = manifest["tensors"][original_names[name]]
            if name.endswith(("mlp.experts.down_proj", "mlp.experts.down_proj.weight")):
                raw_copies.append({
                    "tensor": mapped,
                    "original_tensor": original_names[name],
                    "file": original["file"],
                    "source_offset": original["file_offset"],
                    "size": math.prod(shape) * 2,
                    "count": 1,
                    "source_stride": 0,
                    "output_stride": 0,
                })
            elif name.endswith(("mlp.experts.gate_up_proj", "mlp.experts.gate_up_proj.weight")):
                size = math.prod(shape[1:]) * 2
                half = 0 if mapped.endswith(".ffn_gate_exps.weight") else 1
                raw_copies.append({
                    "tensor": mapped,
                    "original_tensor": original_names[name],
                    "file": original["file"],
                    "source_offset": original["file_offset"] + half * size,
                    "size": size,
                    "count": shape[0],
                    "source_stride": size * 2,
                    "output_stride": size,
                })
            elif mapped in ("token_embd.weight", "output.weight"):
                embedding_copies.append({
                    "tensor": mapped,
                    "original_tensor": original_names[name],
                    "file": original["file"],
                    "source_offset": original["file_offset"],
                    "size": math.prod(shape) * 2,
                    "count": 1,
                    "source_stride": 0,
                    "output_stride": 0,
                })

    ple_parts = sorted(
        (n for n in manifest["tensors"] if ".ngram_embedding.shard_" in n),
        key=lambda n: int(n.rpartition(".shard_")[2].partition(".")[0]),
    )
    if len(ple_parts) != tc["split_ngram_parts"]:
        raise ValueError("Incomplete PLE shard inventory")
    if set(constants) != set(HASH_KEYS.values()):
        raise ValueError("Missing PLE I64 hash constants")

    footprint_bf16 = Counter()
    resident_q8_bytes = 0
    resident_f32_bf16_kept_bytes = 0
    for tname, row in expected.items():
        footprint_bf16[row["placement"]] += row["bytes"]
        if row["placement"] == "device_weights":
            if row["dtype"] == "BF16" and tname != PLE_CONV_TENSOR:
                if row["shape"][-1] % 32 != 0:
                    raise ValueError(f"Resident matrix {tname} inner dim {row['shape'][-1]} not divisible by 32")
                resident_q8_bytes += (row["bytes"] // 64) * 34
            else:
                resident_f32_bf16_kept_bytes += row["bytes"]
        elif row["placement"] == "mapped_experts":
            if row["shape"][0] != 256:
                raise ValueError(f"Expected 256 experts in {tname}, got {row['shape']}")

    trunk_routed_q4_bytes = 40 * 256 * 1769472
    trunk_routed_q2_bytes = 40 * 256 * 983040
    plan = {
        "schema": "ps5-qwen4-conversion-plan-v1",
        "original_revision": manifest["revision"],
        "trunk_layers": layers,
        "mtp_layers": model.block_count - layers,
        "tensor_count": len(expected),
        "ple_layers": [v - 1 for v in tc["ple_layer_ids"]],
        "integer_constants": constants,
        "text_lane_excluded_vision_tensors": len(excluded),
        "footprint_bf16_bytes": dict(footprint_bf16),
        "profile_pricing": {
            "profile_0_reference_bf16": {
                "resident_gpu_bytes": footprint_bf16["device_weights"],
                "routed_experts_ssd_bytes": 40 * 256 * 3 * 1048576 * 2,
                "ple_ssd_bf16_bytes": footprint_bf16["lazy_ple"],
                "token_embd_ssd_bf16_bytes": footprint_bf16["mapped_embeddings"],
            },
            "profile_A_primary_q4_0_q8_resident_top8": {
                "resident_gpu_q8_plus_f32_bf16conv_bytes": resident_q8_bytes + resident_f32_bf16_kept_bytes,
                "routed_experts_q4_0_ssd_bytes": trunk_routed_q4_bytes,
                "expert_slot_bytes": 1769472,
                "direct_ram_3bank_slots": 3456,
                "direct_ram_3bank_residency_ratio": 3456 / 10240,
                "direct_ram_4bank_slots": 4096,
                "direct_ram_4bank_residency_ratio": 4096 / 10240,
                "ple_ssd_bf16_bytes": footprint_bf16["lazy_ple"],
                "token_embd_ssd_bf16_bytes": footprint_bf16["mapped_embeddings"],
                "routing": "unmodified_top8",
            },
            "profile_B_comparison_q2_mixed_q8_resident": {
                "resident_gpu_q8_plus_f32_bf16conv_bytes": resident_q8_bytes + resident_f32_bf16_kept_bytes,
                "routed_experts_q2_ssd_bytes": trunk_routed_q2_bytes,
                "expert_slot_bytes": 983040,
                "direct_ram_3bank_slots": 6144,
                "direct_ram_3bank_residency_ratio": 6144 / 10240,
                "ple_ssd_bf16_bytes": footprint_bf16["lazy_ple"],
                "token_embd_ssd_bf16_bytes": footprint_bf16["mapped_embeddings"],
            },
        },
        "tensors": expected,
        "ple_parts": ple_parts,
        "raw_expert_copies": raw_copies,
        "raw_embedding_copies": embedding_copies,
        "pinned_sources_modified": False,
        "console_access": False,
        "learned_inference_performed": False,
    }
    plan["tensor_layout_sha256"] = hashlib.sha256(
        json.dumps(expected, sort_keys=True).encode("utf-8")
    ).hexdigest()
    json_write(cache / "metadata/conversion-plan.json", plan)
    return plan


def convert_bf16(cache: Path, upstream_dir: Path, out_dir: Path) -> dict:
    import numpy as np

    manifest = json.loads((cache / "metadata/checkpoint.json").read_text(encoding="utf-8"))
    missing = [r["name"] for r in manifest["files"] if not (cache / "model" / r["name"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot convert BF16: {len(missing)} safetensors shards not yet downloaded")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("BF16 conversion output directory must be new or empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    plan = audit_plan(cache, upstream_dir, fetch_i64_constants=False)
    gguf, adapter_cls = load_upstream_converter(upstream_dir)
    import convert_hf_to_gguf
    orig_modify = adapter_cls.modify_tensors
    wrapped, cursors, copies = wrap_transforms(orig_modify, plan, manifest, cache / "model", gguf, np)
    adapter_cls.modify_tensors = wrapped
    try:
        sys.argv = [
            str(upstream_dir / "convert_hf_to_gguf.py"),
            str(cache / "model"),
            "--outtype",
            "bf16",
            "--outfile",
            str(out_dir / "qwen4-35b-a3b-bf16.gguf"),
            "--split-max-size",
            "4G",
        ]
        convert_hf_to_gguf.main()
        if set(cursors) != set(copies) or any(c.next != len(c.parts) for c in cursors.values()):
            raise RuntimeError("Incomplete bounded BF16 streaming copy")
    finally:
        adapter_cls.modify_tensors = orig_modify
        for c in cursors.values():
            c.close()

    gguf_files = sorted(out_dir.glob("*.gguf"))
    files_meta = [
        {"path": f.name, "bytes": f.stat().st_size, "sha256": file_sha256(f)} for f in gguf_files
    ]
    receipt = {
        "schema": "ps5-qwen4-bf16-conversion-v1",
        "original_revision": manifest["revision"],
        "upstream_revision": LOCK["llama_cpp"]["revision"],
        "outtype": "bf16",
        "files": files_meta,
        "tensor_layout_sha256": plan["tensor_layout_sha256"],
        "pinned_sources_modified": False,
        "console_access": False,
        "learned_inference_performed": False,
    }
    json_write(out_dir / "model-receipt.json", receipt)
    return receipt


def pack_profile(
    original_bf16_dir: Path,
    upstream_dir: Path,
    encoders_receipt_path: Path,
    out_dir: Path,
    *,
    profile: str = "q4_0_q8_resident",
    trunk_layers: int = 40,
    experts: int = 256,
    matrix_values: int = 1048576,
    quantize_mtp: bool = True,
) -> dict:
    """Convert BF16 GGUF splits into Profile A (Q4_0 + Q8_0 resident) or Profile B (Q2_K/Q2_0 + Q8_0 resident)
    and emit 16 KiB-aligned contiguous-LBA layer bundle files (part-000.bin .. part-039.bin).
    """
    if profile not in ("q4_0_q8_resident", "q2_mixed_q8_resident"):
        raise ValueError(f"Unsupported profile: {profile}")
    if out_dir.exists():
        raise ValueError(f"Output directory already exists: {out_dir}")

    sys.path.insert(0, str(upstream_dir.resolve() / "gguf-py"))
    import gguf
    import numpy as np

    enc_meta = json.loads(encoders_receipt_path.read_text(encoding="utf-8"))
    if file_record(Path(enc_meta["library"]["path"])) != enc_meta["library"]:
        raise ValueError("Compiled host encoder DLL differs from encoders-receipt.json")

    lib = ctypes.CDLL(enc_meta["library"]["path"])
    fn_q4 = lib.qwen_quantize_bf16_q4_0
    fn_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q4.restype = ctypes.c_int

    fn_q8 = lib.qwen_resident_bf16_to_q8
    fn_q8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q8.restype = ctypes.c_int

    fn_q2k = lib.qwen_quantize_bf16_q2_K
    fn_q2k.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q2k.restype = ctypes.c_int

    fn_q20 = lib.qwen_quantize_bf16_q2_0
    fn_q20.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q20.restype = ctypes.c_int

    bf16_receipt = json.loads((original_bf16_dir / "model-receipt.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=False)
    bundles_dir = out_dir / "bundles"
    bundles_dir.mkdir()

    is_q4 = profile == "q4_0_q8_resident"
    role_bytes = (
        (matrix_values // 32 * 18, matrix_values // 32 * 18, matrix_values // 32 * 18)
        if is_q4
        else (matrix_values // 256 * 84, matrix_values // 256 * 84, matrix_values // 64 * 18)
    )
    role_offsets = (0, role_bytes[0], role_bytes[0] + role_bytes[1])
    slot_stride = sum(role_bytes)
    bundle_magic = "Q4EXQ401" if is_q4 else "Q4EXQ201"

    def encode_buf(raw_bytes: bytes, kind: str) -> bytes:
        src = np.frombuffer(raw_bytes, dtype="<u2")
        n = int(src.size)
        if kind == "Q4_0":
            dst = np.empty(n // 32 * 18, dtype=np.uint8)
            if fn_q4(src.ctypes.data, dst.ctypes.data, n) != 0:
                raise RuntimeError("Native Q4_0 encoder rejected block")
        elif kind == "Q8_0":
            dst = np.empty(n // 32 * 34, dtype=np.uint8)
            if fn_q8(src.ctypes.data, dst.ctypes.data, n) != 1:
                raise RuntimeError("Native Q8_0 encoder rejected block")
        elif kind == "Q2_K":
            dst = np.empty(n // 256 * 84, dtype=np.uint8)
            if fn_q2k(src.ctypes.data, dst.ctypes.data, n) != 0:
                raise RuntimeError("Native Q2_K encoder rejected block")
        elif kind == "Q2_0":
            dst = np.empty(n // 64 * 18, dtype=np.uint8)
            if fn_q20(src.ctypes.data, dst.ctypes.data, n) != 0:
                raise RuntimeError("Native Q2_0 encoder rejected block")
        else:
            raise ValueError(kind)
        return dst.tobytes()

    # Pre-create dense layer bundle files (part-000.bin .. part-(L-1).bin)
    layer_roles_written: dict[tuple[int, int], bool] = {}
    part_files: dict[int, Path] = {}
    for layer in range(trunk_layers):
        pfile = bundles_dir / f"part-{layer:03d}.bin"
        with pfile.open("wb") as pf:
            pf.truncate(experts * slot_stride)
        part_files[layer] = pfile

    converted_files = []
    tensor_records = []
    role_index_map = {"gate": 0, "up": 1, "down": 2}

    for item in bf16_receipt["files"]:
        src_path = original_bf16_dir / item["path"]
        dst_path = out_dir / item["path"]
        before_id = file_identity(src_path)
        reader = gguf.GGUFReader(src_path, "r")
        header = bytearray(reader.data[: reader.data_offset])

        needs_rewrite = False
        planned = []
        cursor = int(reader.data_offset)

        for tensor in reader.tensors:
            tname = tensor.name
            place = placement(tname, trunk_layers)
            orig_type = tensor.tensor_type
            new_kind = None
            new_ggml_type = orig_type

            exp_m = EXPERT_RE.fullmatch(tname)
            if exp_m and (int(exp_m.group(1)) < trunk_layers or quantize_mtp):
                role = exp_m.group(2)
                if orig_type != gguf.GGMLQuantizationType.BF16:
                    raise ValueError(f"Expected BF16 routed expert in {tname}")
                if is_q4:
                    new_kind = "Q4_0"
                    new_ggml_type = gguf.GGMLQuantizationType.Q4_0
                    out_bytes = int(tensor.n_elements) // 32 * 18
                elif role in ("gate", "up"):
                    new_kind = "Q2_K"
                    new_ggml_type = gguf.GGMLQuantizationType.Q2_K
                    out_bytes = int(tensor.n_elements) // 256 * 84
                else:
                    new_kind = "Q2_0"
                    new_ggml_type = gguf.GGMLQuantizationType.Q2_0
                    out_bytes = int(tensor.n_elements) // 64 * 18
                needs_rewrite = True
            elif (
                (place == "device_weights" or (quantize_mtp and place == "skipped_mtp"))
                and orig_type == gguf.GGMLQuantizationType.BF16
                and tname != PLE_CONV_TENSOR
            ):
                new_kind = "Q8_0"
                new_ggml_type = gguf.GGMLQuantizationType.Q8_0
                out_bytes = int(tensor.n_elements) // 32 * 34
                needs_rewrite = True
            else:
                out_bytes = int(tensor.n_bytes)

            offset_pos = tensor.field.offset + sum(x.nbytes for x in tensor.field.parts[:5])
            type_pos = offset_pos - 4
            if new_kind is not None:
                struct.pack_into("<I", header, type_pos, int(new_ggml_type))
            struct.pack_into("<Q", header, offset_pos, cursor - int(reader.data_offset))
            planned.append({
                "name": tname,
                "placement": place,
                "source_offset": int(tensor.data_offset),
                "source_bytes": int(tensor.n_bytes),
                "output_offset": cursor,
                "output_bytes": out_bytes,
                "quantize_kind": new_kind,
                "exp_layer": int(exp_m.group(1)) if (exp_m and int(exp_m.group(1)) < trunk_layers) else None,
                "exp_role": exp_m.group(2) if (exp_m and int(exp_m.group(1)) < trunk_layers) else None,
            })
            cursor = (cursor + out_bytes + reader.alignment - 1) // reader.alignment * reader.alignment

        alignment = reader.alignment
        _close_gguf_reader(reader)
        del reader
        gc.collect()

        if not needs_rewrite:
            # Hard-link unchanged BF16 PLE / token_embd splits (0 redundant disk copy)
            os.link(src_path, dst_path)
            if file_identity(src_path) != before_id or file_identity(dst_path) != before_id:
                raise RuntimeError("Hard-linked BF16 split identity changed")
            converted_files.append({
                "path": dst_path.name,
                "bytes": item["bytes"],
                "sha256": item["sha256"],
                "reused_original_bf16_hardlink": True,
            })
            tensor_records.extend(planned)
            continue

        out_hash = hashlib.sha256()
        src_hash = hashlib.sha256()
        with src_path.open("rb", buffering=8 << 20) as inp, dst_path.open("xb", buffering=16 << 20) as out_fp:
            def write_out(data: bytes):
                out_fp.write(data)
                out_hash.update(data)

            def skip_src(count: int):
                rem = count
                while rem > 0:
                    chunk = inp.read(min(rem, 8 << 20))
                    if not chunk:
                        raise RuntimeError("Unexpected EOF in original BF16 GGUF")
                    src_hash.update(chunk)
                    rem -= len(chunk)

            write_out(bytes(header))
            for t in planned:
                skip_src(t["source_offset"] - inp.tell())
                write_out(bytes(t["output_offset"] - out_fp.tell()))
                kind = t["quantize_kind"]
                if kind is None:
                    rem = t["source_bytes"]
                    while rem > 0:
                        chunk = inp.read(min(rem, 8 << 20))
                        if not chunk:
                            raise RuntimeError("Unexpected EOF copying unchanged tensor")
                        src_hash.update(chunk)
                        write_out(chunk)
                        rem -= len(chunk)
                elif t["exp_layer"] is not None:
                    layer = t["exp_layer"]
                    r_idx = role_index_map[t["exp_role"]]
                    one_bf16_bytes = matrix_values * 2
                    if t["source_bytes"] != experts * one_bf16_bytes:
                        raise ValueError(f"Unexpected expert tensor byte size in {t['name']}")
                    with part_files[layer].open("r+b") as pf:
                        for exp_id in range(experts):
                            raw = inp.read(one_bf16_bytes)
                            if len(raw) != one_bf16_bytes:
                                raise RuntimeError("Truncated BF16 expert matrix")
                            src_hash.update(raw)
                            enc = encode_buf(raw, kind)
                            if len(enc) != role_bytes[r_idx]:
                                raise RuntimeError("Encoded expert role byte count mismatch")
                            write_out(enc)
                            pf.seek(exp_id * slot_stride + role_offsets[r_idx])
                            pf.write(enc)
                        pf.flush()
                        os.fsync(pf.fileno())
                    layer_roles_written[(layer, r_idx)] = True
                elif kind in ("Q4_0", "Q2_K", "Q2_0"):
                    # MTP (blk.40+) GPU-resident routed experts: quantize in <= 8 MiB chunks without SSD bundle part.
                    rem = t["source_bytes"]
                    blk_bf16 = 512 if kind == "Q2_K" else (128 if kind == "Q2_0" else 64)
                    chunk_bf16 = (8 << 20) // blk_bf16 * blk_bf16
                    while rem > 0:
                        take = min(rem, chunk_bf16)
                        if take % blk_bf16 != 0:
                            raise ValueError(f"MTP expert BF16 tensor {t['name']} not divisible by block size")
                        raw = inp.read(take)
                        if len(raw) != take:
                            raise RuntimeError("Truncated BF16 MTP expert tensor")
                        src_hash.update(raw)
                        write_out(encode_buf(raw, kind))
                        rem -= take
                else:
                    # Resident Q8_0 streaming in row-aligned <= 8 MiB chunks (64 B BF16 -> 34 B Q8_0)
                    rem = t["source_bytes"]
                    chunk_bf16 = (8 << 20) // 64 * 64
                    while rem > 0:
                        take = min(rem, chunk_bf16)
                        if take % 64 != 0:
                            raise ValueError(f"Resident BF16 tensor {t['name']} not divisible by 32 elements")
                        raw = inp.read(take)
                        if len(raw) != take:
                            raise RuntimeError("Truncated BF16 resident tensor")
                        src_hash.update(raw)
                        enc = encode_buf(raw, "Q8_0")
                        write_out(enc)
                        rem -= take

                if out_fp.tell() != t["output_offset"] + t["output_bytes"]:
                    raise RuntimeError(f"Output byte mismatch for tensor {t['name']}")
                write_out(bytes((-out_fp.tell()) % alignment))

            skip_src(before_id[2] - inp.tell())
            if inp.read(1) != b"" or src_hash.hexdigest() != item["sha256"]:
                raise RuntimeError(f"Source BF16 GGUF SHA256 verification failed: {src_path.name}")
            out_fp.flush()
            os.fsync(out_fp.fileno())

        rec = file_record(dst_path)
        if rec["sha256"] != out_hash.hexdigest() or rec["bytes"] != cursor:
            raise RuntimeError(f"Converted GGUF full readback mismatch: {dst_path.name}")
        converted_files.append({
            "path": dst_path.name,
            "bytes": rec["bytes"],
            "sha256": rec["sha256"],
            "reused_original_bf16_hardlink": False,
        })
        tensor_records.extend(planned)

    expected_pairs = {(l, r) for l in range(trunk_layers) for r in (0, 1, 2)}
    if set(layer_roles_written) != expected_pairs:
        raise RuntimeError(
            f"Incomplete expert bundle population: got {len(layer_roles_written)}/{len(expected_pairs)} layer-roles"
        )

    bundle_parts_meta = []
    for layer in range(trunk_layers):
        pfile = part_files[layer]
        rec = file_record(pfile)
        if rec["bytes"] != experts * slot_stride or rec["bytes"] % 16384 != 0:
            raise RuntimeError(f"Bundle part alignment/size violation: {pfile.name}")
        bundle_parts_meta.append({
            "layer": layer,
            "part": f"part-{layer:03d}.bin",
            "bytes": rec["bytes"],
            "sha256": rec["sha256"],
        })

    bundle_manifest = {
        "schema": "ps5-qwen4-expert-bundles-v1",
        "bundle_magic": bundle_magic,
        "residency_magic": "Q4MOER01",
        "profile": profile,
        "trunk_layers": trunk_layers,
        "experts_per_layer": experts,
        "slot_stride_bytes": slot_stride,
        "role_bytes": list(role_bytes),
        "role_offsets": list(role_offsets),
        "o_direct_alignment_bytes": 16384,
        "parts": bundle_parts_meta,
    }
    json_write(bundles_dir / "bundle-manifest.json", bundle_manifest)

    profile_receipt = {
        "schema": "ps5-qwen4-profile-conversion-v1",
        "profile": profile,
        "bundle_magic": bundle_magic,
        "original_bf16_receipt": file_record(original_bf16_dir / "model-receipt.json"),
        "encoders_receipt": file_record(encoders_receipt_path),
        "ple_conv1d_preserved_bf16": True,
        "ple_and_token_embd_preserved_bf16": True,
        "resident_matrices_format": "Q8_0",
        "routed_experts_format": "Q4_0" if is_q4 else "Gate/Up Q2_K; Down Q2_0 MSE",
        "files": converted_files,
        "bundle_parts": len(bundle_parts_meta),
        "total_bundle_bytes": sum(p["bytes"] for p in bundle_parts_meta),
        "console_operations": 0,
        "learned_inference_performed": False,
        "completed": True,
    }
    json_write(out_dir / "model-receipt.private.json", profile_receipt)
    _unload_cdll(lib)
    del lib
    gc.collect()
    return profile_receipt


_GGML_BLOCK_NBYTES: dict[int, tuple[int, int]] = {
    0: (1, 4),    # F32
    1: (1, 2),    # F16
    2: (32, 18),  # Q4_0
    8: (32, 34),  # Q8_0
    10: (256, 84),  # Q2_K
    24: (1, 1),   # I8
    25: (1, 2),   # I16
    26: (1, 4),   # I32
    27: (1, 8),   # I64
    28: (1, 8),   # F64
    30: (1, 2),   # BF16
    42: (64, 18),  # Q2_0
}


def _parse_raw_gguf_header(path: Path) -> tuple[bytearray, int, int, list[dict]]:
    """Parse a GGUF v3 header with pure stdlib struct, returning (header_bytes, alignment, data_offset, tensors)."""
    sz_map = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt_map = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    with path.open("rb") as fp:
        head_probe = fp.read(24)
        if len(head_probe) != 24:
            raise ValueError(f"Truncated GGUF header: {path}")
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", head_probe)
        if magic != b"GGUF" or ver < 2:
            raise ValueError(f"Invalid GGUF magic/version in {path}: {magic!r} v{ver}")
        fp.seek(0)
        buf = bytearray(fp.read(min(path.stat().st_size, 32 << 20)))

    pos = 24

    def read_str() -> str:
        nonlocal pos
        n, = struct.unpack_from("<Q", buf, pos)
        pos += 8
        raw_s = bytes(buf[pos : pos + n])
        pos += n
        return raw_s.decode("utf-8", "replace")

    def skip_val(vtype: int):
        nonlocal pos
        if vtype == 8:
            n, = struct.unpack_from("<Q", buf, pos)
            pos += 8 + n
            return None
        if vtype == 9:
            et, count = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            if et in sz_map:
                pos += count * sz_map[et]
            else:
                for _ in range(count):
                    skip_val(et)
            return None
        val, = struct.unpack_from(fmt_map[vtype], buf, pos)
        pos += sz_map[vtype]
        return val

    alignment = 32
    for _ in range(n_kv):
        key = read_str()
        vtype, = struct.unpack_from("<I", buf, pos)
        pos += 4
        val = skip_val(vtype)
        if key == "general.alignment" and isinstance(val, int) and val > 0:
            alignment = val

    tensors = []
    for _ in range(n_tensors):
        name = read_str()
        n_dims, = struct.unpack_from("<I", buf, pos)
        pos += 4
        ne = list(struct.unpack_from(f"<{n_dims}Q", buf, pos))
        pos += 8 * n_dims
        type_pos = pos
        ttype, = struct.unpack_from("<I", buf, pos)
        pos += 4
        offset_pos = pos
        rel_off, = struct.unpack_from("<Q", buf, pos)
        pos += 8
        n_elems = math.prod(ne) if ne else 0
        if ttype not in _GGML_BLOCK_NBYTES:
            raise ValueError(f"Unsupported ggml_type {ttype} on tensor {name}")
        bs, ts = _GGML_BLOCK_NBYTES[ttype]
        if n_elems % bs != 0:
            raise ValueError(f"Tensor {name} elements {n_elems} not divisible by block size {bs}")
        n_bytes = (n_elems // bs) * ts
        tensors.append({
            "name": name,
            "ne": ne,
            "n_elements": n_elems,
            "tensor_type": ttype,
            "type_pos": type_pos,
            "offset_pos": offset_pos,
            "rel_offset": rel_off,
            "n_bytes": n_bytes,
        })

    data_offset = (pos + alignment - 1) // alignment * alignment
    header = bytearray(buf[:data_offset])
    return header, alignment, data_offset, tensors


def pack_quantize_mtp(
    existing_profile_dir: Path,
    encoders_receipt_path: Path,
    out_dir: Path,
    *,
    trunk_layers: int = 40,
) -> dict:
    """Incrementally quantize BF16 MTP (blk.40+) tensors in an existing Profile A/B directory
    to Q8_0 resident + Q4_0 (or Q2_K/Q2_0) GPU-resident routed experts, hard-linking all
    unchanged trunk shards (00001..00018, 53.4 GiB) and all 40 expert bundle files.
    """
    if out_dir.exists():
        raise ValueError(f"Output directory already exists: {out_dir}")

    rec_path = existing_profile_dir / "model-receipt.private.json"
    if not rec_path.is_file():
        rec_path = existing_profile_dir / "model-receipt.json"
    src_receipt = json.loads(rec_path.read_text(encoding="utf-8"))
    profile = src_receipt.get("profile", "q4_0_q8_resident")
    if profile not in ("q4_0_q8_resident", "q2_mixed_q8_resident"):
        raise ValueError(f"Unsupported profile in receipt: {profile}")
    is_q4 = profile == "q4_0_q8_resident"

    enc_meta = json.loads(encoders_receipt_path.read_text(encoding="utf-8"))
    if file_record(Path(enc_meta["library"]["path"])) != enc_meta["library"]:
        raise ValueError("Compiled host encoder DLL differs from encoders-receipt.json")

    lib = ctypes.CDLL(enc_meta["library"]["path"])
    fn_q4 = lib.qwen_quantize_bf16_q4_0
    fn_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q4.restype = ctypes.c_int

    fn_q8 = lib.qwen_resident_bf16_to_q8
    fn_q8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q8.restype = ctypes.c_int

    fn_q2k = lib.qwen_quantize_bf16_q2_K
    fn_q2k.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q2k.restype = ctypes.c_int

    fn_q20 = lib.qwen_quantize_bf16_q2_0
    fn_q20.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn_q20.restype = ctypes.c_int

    def encode_ctypes(raw_bytes: bytes, kind: str) -> bytes:
        n_vals = len(raw_bytes) // 2
        src_buf = (ctypes.c_uint8 * len(raw_bytes)).from_buffer_copy(raw_bytes)
        if kind == "Q4_0":
            out_len = (n_vals // 32) * 18
            dst_buf = (ctypes.c_uint8 * out_len)()
            if fn_q4(src_buf, dst_buf, n_vals) != 0:
                raise RuntimeError("Native Q4_0 encoder rejected MTP block")
        elif kind == "Q8_0":
            out_len = (n_vals // 32) * 34
            dst_buf = (ctypes.c_uint8 * out_len)()
            if fn_q8(src_buf, dst_buf, n_vals) != 1:
                raise RuntimeError("Native Q8_0 encoder rejected MTP block")
        elif kind == "Q2_K":
            out_len = (n_vals // 256) * 84
            dst_buf = (ctypes.c_uint8 * out_len)()
            if fn_q2k(src_buf, dst_buf, n_vals) != 0:
                raise RuntimeError("Native Q2_K encoder rejected MTP block")
        elif kind == "Q2_0":
            out_len = (n_vals // 64) * 18
            dst_buf = (ctypes.c_uint8 * out_len)()
            if fn_q20(src_buf, dst_buf, n_vals) != 0:
                raise RuntimeError("Native Q2_0 encoder rejected MTP block")
        else:
            raise ValueError(kind)
        return bytes(dst_buf)

    out_dir.mkdir(parents=True, exist_ok=False)
    src_bundles = existing_profile_dir / "bundles"
    dst_bundles = out_dir / "bundles"
    if src_bundles.is_dir():
        dst_bundles.mkdir()
        for bp in sorted(src_bundles.iterdir()):
            if bp.name.endswith(".bin"):
                os.link(bp, dst_bundles / bp.name)
            elif bp.is_file():
                shutil.copy2(bp, dst_bundles / bp.name)

    converted_files = []
    mtp_quantized_tensors = 0

    for item in src_receipt["files"]:
        fname = Path(item["path"]).name
        src_path = existing_profile_dir / fname
        dst_path = out_dir / fname
        before_id = file_identity(src_path)
        header, alignment, data_offset, tensors = _parse_raw_gguf_header(src_path)

        needs_rewrite = False
        planned = []
        cursor = data_offset

        for t in tensors:
            tname = t["name"]
            place = placement(tname, trunk_layers)
            orig_type = t["tensor_type"]
            new_kind = None
            new_ggml_type = orig_type
            out_bytes = t["n_bytes"]

            if place == "skipped_mtp" and orig_type == 30:  # GGML_TYPE_BF16
                exp_m = EXPERT_RE.fullmatch(tname)
                if exp_m:
                    role = exp_m.group(2)
                    if is_q4:
                        new_kind = "Q4_0"
                        new_ggml_type = 2
                        out_bytes = (t["n_elements"] // 32) * 18
                    elif role in ("gate", "up"):
                        new_kind = "Q2_K"
                        new_ggml_type = 10
                        out_bytes = (t["n_elements"] // 256) * 84
                    else:
                        new_kind = "Q2_0"
                        new_ggml_type = 42
                        out_bytes = (t["n_elements"] // 64) * 18
                else:
                    new_kind = "Q8_0"
                    new_ggml_type = 8
                    out_bytes = (t["n_elements"] // 32) * 34
                needs_rewrite = True
                mtp_quantized_tensors += 1

            if new_kind is not None:
                struct.pack_into("<I", header, t["type_pos"], new_ggml_type)
            struct.pack_into("<Q", header, t["offset_pos"], cursor - data_offset)
            planned.append({
                "name": tname,
                "source_offset": data_offset + t["rel_offset"],
                "source_bytes": t["n_bytes"],
                "output_offset": cursor,
                "output_bytes": out_bytes,
                "quantize_kind": new_kind,
            })
            cursor = (cursor + out_bytes + alignment - 1) // alignment * alignment

        if not needs_rewrite:
            os.link(src_path, dst_path)
            if file_identity(src_path) != before_id or file_identity(dst_path) != before_id:
                raise RuntimeError(f"Hard-linked shard identity changed: {fname}")
            converted_files.append({
                "path": fname,
                "bytes": item["bytes"],
                "sha256": item["sha256"],
                "reused_trunk_hardlink": True,
            })
            continue

        out_hash = hashlib.sha256()
        src_hash = hashlib.sha256()
        with src_path.open("rb", buffering=8 << 20) as inp, dst_path.open("xb", buffering=16 << 20) as out_fp:
            def write_out(data: bytes):
                out_fp.write(data)
                out_hash.update(data)

            def skip_src(count: int):
                rem = count
                while rem > 0:
                    chunk = inp.read(min(rem, 8 << 20))
                    if not chunk:
                        raise RuntimeError(f"Unexpected EOF in source GGUF: {fname}")
                    src_hash.update(chunk)
                    rem -= len(chunk)

            write_out(bytes(header))
            for pt in planned:
                skip_src(pt["source_offset"] - inp.tell())
                write_out(bytes(pt["output_offset"] - out_fp.tell()))
                kind = pt["quantize_kind"]
                if kind is None:
                    rem = pt["source_bytes"]
                    while rem > 0:
                        chunk = inp.read(min(rem, 8 << 20))
                        if not chunk:
                            raise RuntimeError(f"Unexpected EOF copying tensor {pt['name']}")
                        src_hash.update(chunk)
                        write_out(chunk)
                        rem -= len(chunk)
                else:
                    rem = pt["source_bytes"]
                    blk_bf16 = 512 if kind == "Q2_K" else (128 if kind == "Q2_0" else 64)
                    chunk_bf16 = (8 << 20) // blk_bf16 * blk_bf16
                    while rem > 0:
                        take = min(rem, chunk_bf16)
                        if take % blk_bf16 != 0:
                            raise ValueError(f"MTP tensor {pt['name']} byte count not divisible by block size")
                        raw = inp.read(take)
                        if len(raw) != take:
                            raise RuntimeError(f"Truncated BF16 MTP tensor {pt['name']}")
                        src_hash.update(raw)
                        write_out(encode_ctypes(raw, kind))
                        rem -= take
                if out_fp.tell() != pt["output_offset"] + pt["output_bytes"]:
                    raise RuntimeError(f"Output byte mismatch for tensor {pt['name']}")
                write_out(bytes((-out_fp.tell()) % alignment))

            skip_src(before_id[2] - inp.tell())
            if inp.read(1) != b"" or src_hash.hexdigest() != item["sha256"]:
                raise RuntimeError(f"Source GGUF SHA256 verification failed: {fname}")
            out_fp.flush()
            os.fsync(out_fp.fileno())

        rec = file_record(dst_path)
        if rec["sha256"] != out_hash.hexdigest() or rec["bytes"] != cursor:
            raise RuntimeError(f"Rewritten MTP GGUF readback mismatch: {fname}")
        converted_files.append({
            "path": fname,
            "bytes": rec["bytes"],
            "sha256": rec["sha256"],
            "reused_trunk_hardlink": False,
        })

    if mtp_quantized_tensors == 0:
        raise RuntimeError("No BF16 MTP tensors (blk.40+) found to quantize")

    out_receipt = dict(src_receipt)
    out_receipt["files"] = converted_files
    out_receipt["mtp_quantized"] = True
    out_receipt["mtp_quantized_tensors"] = mtp_quantized_tensors
    out_receipt["encoders_receipt"] = file_record(encoders_receipt_path)
    json_write(out_dir / "model-receipt.private.json", out_receipt)
    _unload_cdll(lib)
    del lib
    gc.collect()
    return out_receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    enc = sub.add_parser("compile-encoders")
    enc.add_argument("--out", type=Path, required=True)
    enc.add_argument("--clang", type=Path)

    aud = sub.add_parser("audit-plan")
    aud.add_argument("--cache", type=Path, required=True)
    aud.add_argument("--upstream", type=Path, required=True)
    aud.add_argument("--fetch-i64-constants", action="store_true")

    bf = sub.add_parser("convert-bf16")
    bf.add_argument("--cache", type=Path, required=True)
    bf.add_argument("--upstream", type=Path, required=True)
    bf.add_argument("--out", type=Path, required=True)

    pk = sub.add_parser("pack-profile")
    pk.add_argument("--original-bf16", type=Path, required=True)
    pk.add_argument("--upstream", type=Path, required=True)
    pk.add_argument("--encoders-receipt", type=Path, required=True)
    pk.add_argument("--out", type=Path, required=True)
    pk.add_argument(
        "--profile",
        choices=("q4_0_q8_resident", "q2_mixed_q8_resident"),
        default="q4_0_q8_resident",
    )

    pm = sub.add_parser("pack-quantize-mtp")
    pm.add_argument("--existing-profile", type=Path, required=True)
    pm.add_argument("--encoders-receipt", type=Path, required=True)
    pm.add_argument("--out", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "compile-encoders":
        res = compile_encoders(args.out, args.clang)
        print(json.dumps({"library": res["library"], "self_test_passed": res["self_test_passed"]}, indent=2))
    elif args.cmd == "audit-plan":
        plan = audit_plan(args.cache.resolve(), args.upstream.resolve(), fetch_i64_constants=args.fetch_i64_constants)
        print(json.dumps({
            "tensor_count": plan["tensor_count"],
            "tensor_layout_sha256": plan["tensor_layout_sha256"],
            "footprint_bf16_bytes": plan["footprint_bf16_bytes"],
            "profile_pricing": plan["profile_pricing"],
        }, indent=2))
    elif args.cmd == "convert-bf16":
        res = convert_bf16(args.cache.resolve(), args.upstream.resolve(), args.out.resolve())
        print(json.dumps({"files": len(res["files"]), "tensor_layout_sha256": res["tensor_layout_sha256"]}, indent=2))
    elif args.cmd == "pack-profile":
        res = pack_profile(
            args.original_bf16.resolve(),
            args.upstream.resolve(),
            args.encoders_receipt.resolve(),
            args.out.resolve(),
            profile=args.profile,
        )
        print(json.dumps({
            "profile": res["profile"],
            "files": len(res["files"]),
            "bundle_parts": res["bundle_parts"],
            "total_bundle_bytes": res["total_bundle_bytes"],
        }, indent=2))
    elif args.cmd == "pack-quantize-mtp":
        res = pack_quantize_mtp(
            args.existing_profile.resolve(),
            args.encoders_receipt.resolve(),
            args.out.resolve(),
        )
        print(json.dumps({
            "profile": res["profile"],
            "files": len(res["files"]),
            "mtp_quantized_tensors": res["mtp_quantized_tensors"],
            "rewritten_shards": [f["path"] for f in res["files"] if not f.get("reused_trunk_hardlink")],
        }, indent=2))


if __name__ == "__main__":
    main()
