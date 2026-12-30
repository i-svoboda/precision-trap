#!/usr/bin/env python3
"""Verify SHA-256 checksums of all 24 raw experimental JSON artifacts."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MANIFEST = RESULTS_DIR / "SHA256SUMS.txt"


def main() -> int:
    ok = 0
    bad = 0
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        fp = RESULTS_DIR / rel
        if not fp.exists():
            print(f"[MISSING] {rel}")
            bad += 1
            continue
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != expected:
            print(f"[MISMATCH] {rel}: expected {expected[:12]}, got {actual[:12]}")
            bad += 1
        else:
            ok += 1
    print(f"Verified {ok}/{ok + bad} raw experimental JSON artifacts.")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
