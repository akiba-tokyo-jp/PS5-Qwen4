#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Acquire and inspect the pinned Qwen/Qwen4-35B-A3B BF16 checkpoint without inference.

Metadata inspection uses bounded HTTP ranges, verifies root and tokenizer-compat
assets plus all 33 safetensors shard headers, and confirms exact BF16 + I64
tensor spans before any full shard weight download is requested.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "native/qwen4/dependencies.lock.json").read_text(encoding="utf-8"))
GEOM = json.loads((ROOT / "config/qwen4_geometry.json").read_text(encoding="utf-8"))["target"]
MODEL = LOCK["model"]["repository"]
REVISION = LOCK["model"]["revision"]
BASE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
MAX_HEADER = 8 * 1024 * 1024
MAX_RANGE = 64 * 1024 * 1024
WIDTH = {"BF16": 2, "F32": 4, "I64": 8}
_redirect = threading.local()

REQUIRED_METADATA_FILES = (
    "LICENSE",
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer_config.json",
    "tiktoken.model",
    "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
)


def atomic_replace(source: Path, destination: Path) -> None:
    """Bound retries to transient Windows file sharing/permission conflicts."""
    for attempt in range(5):
        try:
            os.replace(source, destination)
            return
        except PermissionError as error:
            if os.name != "nt" or getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 4:
                raise
            time.sleep(0.05 * (2 ** attempt))


def json_write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2, ensure_ascii=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    atomic_replace(temporary, path)


@contextmanager
def writer_lease(path: Path):
    """Hold a nonblocking OS lock; process exit releases it without stale-lock deletion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if not stream.seek(0, os.SEEK_END):
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another host writer owns the Qwen4 preparation lease") from error
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError("Another host writer owns the Qwen4 preparation lease") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def safe_name(name: str) -> str:
    p = PurePosixPath(name)
    if p.is_absolute() or len(p.parts) != 1 or name in ("", ".", "..") or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe single-segment model file name: {name!r}")
    return name


def safe_relpath(name: str) -> str:
    if not name or "\\" in name or ":" in name or name.startswith("/") or name.endswith("/"):
        raise ValueError(f"Unsafe relative model file path: {name!r}")
    p = PurePosixPath(name)
    if p.is_absolute() or not (1 <= len(p.parts) <= 3):
        raise ValueError(f"Unsafe relative model file path depth: {name!r}")
    for part in p.parts:
        if part in ("", ".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", part):
            raise ValueError(f"Unsafe path component in model file path: {name!r}")
    return p.as_posix()


class SessionResponse:
    """Keep the bounded reader interface while returning a pooled HTTPS connection."""
    def __init__(self, response):
        self.response = response
        self.status = response.status_code
        self.headers = response.headers

    def geturl(self):
        return self.response.url

    def read(self, maximum):
        chunks = bytearray()
        remaining = maximum
        try:
            while remaining > 0:
                piece = self.response.raw.read(min(remaining, 1 << 20), decode_content=False)
                if not piece:
                    break
                chunks.extend(piece)
                remaining -= len(piece)
            return bytes(chunks)
        except Exception as error:
            raise OSError("Bounded Qwen4 HTTPS read failed: " + type(error).__name__) from None

    def close(self):
        self.response.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def open_request(target, headers):
    session = getattr(_redirect, "http_session", None)
    if session is None:
        return urllib.request.urlopen(urllib.request.Request(target, headers=headers), timeout=30)
    try:
        response = session.get(target, headers=headers, stream=True, timeout=(10, 30), allow_redirects=True)
    except Exception as error:
        raise OSError("Bounded Qwen4 HTTPS request failed: " + type(error).__name__) from None
    if response.status_code >= 400:
        status = response.status_code
        response.close()
        raise urllib.error.HTTPError("redacted-qwen4-range", status, "Bounded Qwen4 HTTPS status failure", {}, None)
    return SessionResponse(response)


def request(url: str, start: int | None = None, end: int | None = None):
    headers = {"User-Agent": "ps5-qwen4/1", "Accept-Encoding": "identity"}
    hf_tok = os.environ.get("HF_TOKEN", "").strip()
    if hf_tok and url.startswith("https://huggingface.co/"):
        headers["Authorization"] = f"Bearer {hf_tok}"
    if start is not None:
        headers["Range"] = f"bytes={start}-" + (str(end) if end is not None else "")
    pinned = start is not None and url.startswith(BASE)
    cached = getattr(_redirect, "target", None)
    target = cached[1] if pinned and cached and cached[0] == url else url
    try:
        response = open_request(target, headers)
    except urllib.error.HTTPError as error:
        if target == url or error.code not in (401, 403, 404):
            raise
        error.close()
        response = open_request(url, headers)
    if pinned:
        resolved = response.geturl()
        if not resolved.startswith("https://"):
            response.close()
            raise ValueError("Model acquisition requires an HTTPS redirect")
        _redirect.target = (url, resolved)
    return response


def fetch_small(url: str, maximum: int) -> bytes:
    with request(url) as response:
        data = response.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError("Metadata exceeds bounded download size")
    return data


def fetch_range(url: str, start: int, length: int) -> bytes:
    if start < 0 or not (0 < length <= MAX_RANGE):
        raise ValueError("Invalid bounded range")
    end = start + length - 1
    with request(url, start, end) as response:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status != 206 or not match or tuple(map(int, match.groups()[:2])) != (start, end):
            raise ValueError("Server did not honor the exact HTTP range")
        data = response.read(length + 1)
    if len(data) != length:
        _redirect.target = None
        raise OSError(f"Truncated or oversized HTTP range ({len(data)} != {length})")
    return data


def tensor_header(name: str, file_bytes: int) -> tuple[dict, int, bytes]:
    clean = safe_name(name)
    prefix = fetch_range(BASE + clean, 0, 8)
    (header_bytes,) = struct.unpack("<Q", prefix)
    if not (2 <= header_bytes <= MAX_HEADER) or 8 + header_bytes > file_bytes:
        raise ValueError(f"Invalid safetensors header: {clean}")
    raw = fetch_range(BASE + clean, 8, header_bytes)
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise ValueError("Safetensors header is not an object")
    intervals = []
    for key, value in header.items():
        if key == "__metadata__":
            continue
        dtype, shape, span = value["dtype"], value["shape"], value["data_offsets"]
        if dtype not in WIDTH or not all(type(x) is int and x >= 0 for x in shape):
            raise ValueError(f"Unexpected original tensor format: {key}")
        if len(span) != 2 or any(type(x) is not int for x in span):
            raise ValueError(f"Invalid tensor offset: {key}")
        begin, end = span
        if begin < 0 or end - begin != math.prod(shape) * WIDTH[dtype] or 8 + header_bytes + end > file_bytes:
            raise ValueError(f"Tensor exceeds its original shard: {key}")
        intervals.append((begin, end))
    intervals.sort()
    if any(right[0] != left[1] for left, right in zip(intervals, intervals[1:])):
        raise ValueError(f"Overlapping or discontinuous tensor data: {clean}")
    if intervals and (intervals[0][0] != 0 or intervals[-1][1] + 8 + header_bytes != file_bytes):
        raise ValueError(f"Unindexed shard bytes: {clean}")
    return header, 8 + header_bytes, raw


def verify_qwen4_config_and_tokenizer(destination: Path) -> None:
    config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
    tc = config["text_config"]
    if (
        config.get("architectures") != GEOM["architectures"]
        or config.get("model_type") != GEOM["model_type"]
        or tc.get("dtype") != "bfloat16"
        or config.get("quantization_config")
    ):
        raise ValueError("Checkpoint does not match unquantized BF16 Qwen4MoeForConditionalGeneration")
    expected_tuple = (
        GEOM["num_hidden_layers"],
        GEOM["hidden_size"],
        GEOM["num_experts"],
        GEOM["num_experts_per_tok"],
        GEOM["moe_intermediate_size"],
        GEOM["hc_count"],
        GEOM["hc_lowrank"],
        GEOM["linear_num_value_heads"],
        GEOM["make_ngram_vocab_size_divisible_by"],
    )
    actual_tuple = (
        tc["num_hidden_layers"],
        tc["hidden_size"],
        tc["num_experts"],
        tc["num_experts_per_tok"],
        tc["moe_intermediate_size"],
        tc["hc_count"],
        tc["hc_lowrank"],
        tc["linear_num_value_heads"],
        tc["make_ngram_vocab_size_divisible_by"],
    )
    if actual_tuple != expected_tuple:
        raise ValueError(f"Qwen4-35B-A3B geometry mismatch: got {actual_tuple}, expected {expected_tuple}")
    compat_tok = json.loads((destination / "tokenizer-compat/tokenizer.json").read_text(encoding="utf-8"))
    if compat_tok.get("model", {}).get("ignore_merges") is not True:
        raise ValueError("Expected Qwen4 tiktoken BPE ignore_merges=True in tokenizer-compat/tokenizer.json")
    # Mirror chat_template.jinja to destination root as well for preview/server compatibility
    compat_jinja = destination / "tokenizer-compat/chat_template.jinja"
    root_jinja = destination / "chat_template.jinja"
    if compat_jinja.is_file() and not root_jinja.is_file():
        root_jinja.write_bytes(compat_jinja.read_bytes())


def prepare(cache: Path, jobs: int) -> dict:
    destination = cache / "model"
    destination.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true"
    metadata = json.loads(fetch_small(api, 4 * 1024 * 1024))
    if metadata.get("sha") != REVISION:
        raise ValueError("Model revision changed")
    json_write(cache / "metadata/repository.json", metadata)
    siblings = {safe_relpath(row["rfilename"]): row for row in metadata["siblings"]}

    for rel in REQUIRED_METADATA_FILES:
        clean = safe_relpath(rel)
        if clean not in siblings:
            raise ValueError(f"Required Qwen4 metadata file absent on Hugging Face: {clean}")
        path = destination / Path(*PurePosixPath(clean).parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = siblings[clean]["size"]
        if expected > 32 * 1024 * 1024:
            raise ValueError(f"Unexpected metadata size: {clean}")
        data = fetch_small(BASE + clean, expected)
        if len(data) != expected:
            raise ValueError(f"Metadata size mismatch: {clean}")
        sha = siblings[clean].get("lfs", {}).get("sha256")
        if sha and hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Metadata SHA256 mismatch: {clean}")
        path.write_bytes(data)

    verify_qwen4_config_and_tokenizer(destination)
    index = json.loads((destination / "model.safetensors.index.json").read_text(encoding="utf-8"))
    names = sorted(set(index["weight_map"].values()))
    if len(names) != 33:
        raise ValueError(f"Expected 33 safetensors shards for Qwen4-35B-A3B, found {len(names)}")
    tensor_rows, file_rows = {}, []
    header_dir = cache / "metadata/headers"
    header_dir.mkdir(parents=True, exist_ok=True)

    def one(name: str):
        row = siblings[safe_name(name)]
        lfs = row.get("lfs", {})
        if not re.fullmatch(r"[0-9a-f]{64}", lfs.get("sha256", "")):
            raise ValueError(f"Missing original shard SHA256: {name}")
        header_path = header_dir / (name + ".json")
        header, offset, raw = tensor_header(name, row["size"])
        header_path.write_bytes(raw)
        return name, header, offset, {
            "name": name,
            "bytes": row["size"],
            "sha256": lfs["sha256"],
            "data_offset": offset,
            "header_sha256": hashlib.sha256(raw).hexdigest(),
        }

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(one, name) for name in names]
        for number, future in enumerate(as_completed(futures), 1):
            name, header, offset, row = future.result()
            file_rows.append(row)
            for key, value in header.items():
                if key == "__metadata__":
                    continue
                if key in tensor_rows or index["weight_map"].get(key) != name:
                    raise ValueError(f"Index/header disagreement: {key}")
                tensor_rows[key] = dict(value, file=name, file_offset=offset + value["data_offsets"][0])
            if number % 11 == 0 or number == len(names):
                print(f"Checked original Qwen4 BF16 shard headers: {number}/{len(names)}", flush=True)

    if set(tensor_rows) != set(index["weight_map"]):
        raise ValueError("Original index has missing tensor data")
    dtype_bytes = Counter()
    dtype_elems = Counter()
    for row in tensor_rows.values():
        elems = math.prod(row["shape"])
        dtype_elems[row["dtype"]] += elems
        dtype_bytes[row["dtype"]] += elems * WIDTH[row["dtype"]]
    if set(dtype_bytes) - {"BF16", "I64"}:
        raise ValueError("Original checkpoint contains an unexpected reduced precision")
    if int(sum(dtype_bytes.values())) != int(index["metadata"]["total_size"]):
        raise ValueError("Original tensor byte count differs from model index")
    if dtype_elems["BF16"] != GEOM["safetensors_bf16_params"] or dtype_elems["I64"] != GEOM["safetensors_i64_params"]:
        raise ValueError("Original BF16/I64 element counts differ from pinned Qwen4-35B-A3B geometry")

    manifest = {
        "schema": "ps5-qwen4-original-bf16-v1",
        "repository": MODEL,
        "revision": REVISION,
        "quantization": False,
        "dtype_bytes": dict(dtype_bytes),
        "dtype_elements": dict(dtype_elems),
        "files": sorted(file_rows, key=lambda x: x["name"]),
        "tensors": dict(sorted(tensor_rows.items())),
    }
    json_write(cache / "metadata/checkpoint.json", manifest)
    summary = {
        "manifest": str(cache / "metadata/checkpoint.json"),
        "tensors": len(tensor_rows),
        "shards": len(file_rows),
        "dtype_bytes": dict(dtype_bytes),
        "dtype_elements": dict(dtype_elems),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def download(
    cache: Path,
    jobs: int,
    timeout_seconds: int = 43200,
    *,
    verify_existing: bool = True,
    range_bytes: int = 32 << 20,
    http_client: str = "stdlib",
) -> None:
    if not (1 <= timeout_seconds <= 86400):
        raise ValueError("Invalid host acquisition deadline")
    if range_bytes not in (8 << 20, 16 << 20, 32 << 20, 64 << 20):
        raise ValueError("Invalid bounded download range")
    if http_client not in ("stdlib", "requests", "xet"):
        raise ValueError("Unknown host acquisition client")
    with writer_lease(cache / "model-download.lock.private"):
        _download(cache, jobs, timeout_seconds, verify_existing, range_bytes, http_client)


def _download(
    cache: Path,
    jobs: int,
    timeout_seconds: int,
    verify_existing: bool,
    range_bytes: int,
    http_client: str,
) -> None:
    if http_client == "requests":
        import requests
    elif http_client == "xet":
        hf_cache_root = str((cache / ".hf_cache").resolve())
        os.environ.setdefault("HF_HOME", hf_cache_root)
        os.environ.setdefault("HF_XET_CACHE", str((cache / ".hf_cache/xet").resolve()))
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import hf_hub_download
    manifest = json.loads((cache / "metadata/checkpoint.json").read_text(encoding="utf-8"))
    if manifest["revision"] != REVISION or manifest["quantization"]:
        raise ValueError("Checkpoint identity mismatch")
    destination = cache / "model"
    rows = manifest["files"]
    missing = sum(
        max(
            0,
            row["bytes"]
            - (
                (destination / (row["name"] + ".partial")).stat().st_size
                if (destination / (row["name"] + ".partial")).exists()
                else 0
            ),
        )
        for row in rows
        if not (destination / row["name"]).exists()
    )
    if shutil.disk_usage(destination).free < missing + 32 * (1024 ** 3):
        raise ValueError("Insufficient data-disk space with 32 GiB headroom")
    started = time.monotonic()
    stopped = threading.Event()

    def boundary():
        if stopped.is_set():
            raise RuntimeError("Download stopped; verified ranges retained for resume")
        if time.monotonic() - started >= timeout_seconds:
            raise TimeoutError("Host acquisition deadline exceeded; partial files retained")

    def verify(path: Path, expected: str):
        result = hashlib.sha256()
        with path.open("rb") as stream:
            while True:
                boundary()
                block = stream.read(1 << 20)
                if not block:
                    break
                result.update(block)
        if result.hexdigest() != expected:
            raise ValueError("SHA256 mismatch, source retained: " + path.name)

    def one(row: dict):
        target = destination / safe_name(row["name"])
        temporary = target.with_name(target.name + ".partial")
        if target.exists():
            if target.stat().st_size != row["bytes"]:
                raise ValueError(f"Existing shard size mismatch: {target.name}")
            if verify_existing:
                verify(target, row["sha256"])
            return target.name, 0, verify_existing
        if http_client == "xet":
            for attempt in range(6):
                boundary()
                try:
                    downloaded = Path(
                        hf_hub_download(
                            repo_id=MODEL,
                            revision=REVISION,
                            filename=row["name"],
                            local_dir=str(destination),
                        )
                    )
                    if not downloaded.is_file() or downloaded.stat().st_size != row["bytes"]:
                        raise OSError(f"Xet downloaded shard size mismatch: {target.name}")
                    break
                except Exception as error:
                    if attempt == 5 or stopped.wait(min(2 ** attempt, 8)):
                        raise RuntimeError(f"Xet shard download failed: {target.name}") from error
            verify(target, row["sha256"])
            if temporary.exists():
                temporary.unlink(missing_ok=True)
            json_write(cache / "receipts" / (target.name + ".json"), row)
            return target.name, row["bytes"], True
        offset = temporary.stat().st_size if temporary.exists() else 0
        if offset > row["bytes"]:
            raise ValueError("Partial file is larger than the original shard")
        if offset < row["bytes"]:
            with temporary.open("ab" if offset else "wb", buffering=0) as stream:
                position = offset
                while position < row["bytes"]:
                    boundary()
                    length = min(range_bytes, row["bytes"] - position)
                    for attempt in range(8):
                        boundary()
                        try:
                            block = fetch_range(BASE + row["name"], position, length)
                            break
                        except (OSError, TimeoutError) as error:
                            _redirect.target = None
                            if attempt == 7 or stopped.wait(min(2 ** attempt, 8)):
                                raise RuntimeError(f"Download range failed: {target.name} at {position}") from error
                    written = stream.write(block)
                    if written != length:
                        raise OSError("Incomplete local shard write")
                    position += length
                os.fsync(stream.fileno())
        verify(temporary, row["sha256"])
        atomic_replace(temporary, target)
        json_write(cache / "receipts" / (target.name + ".json"), row)
        return target.name, row["bytes"] - offset, True

    verified = 0
    processed = 0

    def local_bytes():
        total = 0
        for row in rows:
            target = destination / row["name"]
            try:
                total += target.stat().st_size
            except FileNotFoundError:
                try:
                    total += target.with_name(target.name + ".partial").stat().st_size
                except FileNotFoundError:
                    if target.exists():
                        total += target.stat().st_size
        return total

    initial_bytes = local_bytes()

    def report(phase: str, **fields):
        nonlocal processed, verified
        if phase == "worker_completed":
            processed += 1
            verified += int(fields["checked"])
            label = "Verified" if fields["checked"] else "Retained for conversion verification"
            print(f"{label} {processed}/{len(rows)} shards; {fields['name']}", flush=True)
            return None
        value = {
            "schema": "ps5-qwen4-download-progress-v1",
            "phase": phase,
            "pid": os.getpid(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "verified_shards": verified,
            "processed_shards": processed,
            "reused_unverified_shards": processed - verified,
            "existing_shards_reverified": verify_existing,
            "original_shards_verified": phase == "completed" and verified == len(rows),
            "total_shards": len(rows),
            "local_bytes": local_bytes(),
            "received_bytes_this_run": max(0, local_bytes() - initial_bytes),
            "elapsed_seconds": time.monotonic() - started,
            "deadline_seconds": timeout_seconds,
            "range_bytes": range_bytes,
            "http_client": http_client,
            "complete": phase == "completed",
            "console_access": False,
            "learned_inference_performed": False,
            **fields,
        }
        json_write(cache / "download-progress.json", value)
        return value

    report("downloading")
    with ExitStack() as transports:
        transport_lock = threading.Lock()

        def initialize_worker():
            if http_client == "requests":
                session = requests.Session()
                session.max_redirects = 5
                _redirect.http_session = session
                with transport_lock:
                    transports.callback(session.close)

        with ThreadPoolExecutor(max_workers=jobs, initializer=initialize_worker) as pool:
            pending = {pool.submit(one, row) for row in rows}
            try:
                while pending:
                    boundary()
                    done, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                    for future in done:
                        name, _, checked = future.result()
                        report("worker_completed", name=name, checked=checked)
                    current = report("downloading" if pending else "completed")
                    print(
                        f"Progress: {current['verified_shards']}/{len(rows)} verified; "
                        f"{current['received_bytes_this_run']/1e9:.2f} GB received",
                        flush=True,
                    )
            except BaseException as error:
                report("failed", error_type=type(error).__name__)
                raise
            finally:
                stopped.set()
                for future in pending:
                    future.cancel()


def sample(cache: Path, name: str, expert: int, out: Path) -> dict:
    manifest = json.loads((cache / "metadata/checkpoint.json").read_text(encoding="utf-8"))
    row = manifest["tensors"][name]
    shape = row["shape"]
    if row["dtype"] != "BF16" or len(shape) != 3 or not (0 <= expert < shape[0]):
        raise ValueError("A BF16 expert-major tensor and a valid expert ID [0..255] are required")
    length = math.prod(shape[1:]) * 2
    offset = row["file_offset"] + expert * length
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.with_name(out.name + ".partial").exists():
        raise ValueError("Sample output or partial path already exists")
    temporary = out.with_name(out.name + ".partial")
    digest = hashlib.sha256()
    with temporary.open("xb") as stream:
        for done in range(0, length, MAX_HEADER):
            block = fetch_range(BASE + row["file"], offset + done, min(MAX_HEADER, length - done))
            stream.write(block)
            digest.update(block)
    atomic_replace(temporary, out)
    receipt = {
        "repository": MODEL,
        "revision": REVISION,
        "tensor": name,
        "expert": expert,
        "source_file": row["file"],
        "source_offset": offset,
        "shape": shape[1:],
        "dtype": "BF16",
        "bytes": length,
        "sha256": digest.hexdigest(),
        "inference_performed": False,
        "console_access": False,
    }
    json_write(out.with_name(out.name + ".json"), receipt)
    print(json.dumps(receipt, indent=2))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "download", "sample"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=int, default=43200)
    parser.add_argument("--range-mib", type=int, choices=(8, 16, 32, 64), default=32)
    parser.add_argument("--http-client", choices=("stdlib", "requests", "xet"), default="stdlib")
    parser.add_argument("--tensor")
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (1 <= args.jobs <= 8):
        parser.error("jobs must be between 1 and 8")
    if args.command == "prepare":
        prepare(args.cache.resolve(), args.jobs)
    elif args.command == "download":
        download(
            args.cache.resolve(),
            args.jobs,
            args.timeout_seconds,
            range_bytes=args.range_mib << 20,
            http_client=args.http_client,
        )
    else:
        if not args.tensor or args.out is None:
            parser.error("sample requires --tensor and --out")
        sample(args.cache.resolve(), args.tensor, args.expert, args.out.resolve())


if __name__ == "__main__":
    main()
