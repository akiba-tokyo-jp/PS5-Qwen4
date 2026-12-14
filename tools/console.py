#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Guarded console owner inspection and ordinary-close entrypoint for PS5-Qwen4.

Blocks unconditionally before network, build, or filesystem writes while
console_operations_enabled is false in config/development.json.
"""
import argparse
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "close"))
    parser.add_argument("--host", required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--owner-receipt", type=Path)
    args = parser.parse_args()

    policy = json.loads((ROOT / "config/development.json").read_text(encoding="utf-8"))
    if not policy.get("console_operations_enabled", False):
        parser.error("Console operations are disabled for this application integration phase")

    raise RuntimeError(
        f"Native console helper for {args.command} is not yet admitted for Title PPSA99194"
    )


if __name__ == "__main__":
    main()
