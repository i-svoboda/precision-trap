"""Seed derivation, target module constants, and atomic file I/O helpers.

Includes:
  - Target linear projection names for transformer and hybrid Gated-DeltaNet
    backbones, along with vision/audio submodule exclusions.
  - SHA-256 seed derivation and isolated PyTorch generator helpers.
  - Atomic JSON, text, JSONL, and PyTorch serialization with NFKC normalization
    and sorted SHA256SUMS.txt generation.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import unicodedata
from typing import Any

import torch


CLASSIC_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# High-dimensional Gated DeltaNet projections in Qwen3.5 / Qwen3Next hybrid layers
# (excludes narrow scalar-per-head `in_proj_a`/`in_proj_b` decay heads).
DELTANET_TARGET_MODULES: tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)

# Unified text-backbone targets:
#   - Qwen2 / Llama / Mistral / Qwen3 / Gemma4 / Mistral3: the 7 standard projections
#   - Qwen3.5 hybrid layers: DeltaNet (in_proj_qkv, in_proj_z, out_proj), full attn, and MLP
DEFAULT_TARGET_MODULES: tuple[str, ...] = CLASSIC_TARGET_MODULES + DELTANET_TARGET_MODULES

# Vision, audio, and multimodal projector submodule segments excluded from text adaptation
EXCLUDED_MULTIMODAL_SUBMODULES: tuple[str, ...] = (
    "visual",
    "vision_tower",
    "vision_model",
    "vision_encoder",
    "multi_modal_projector",
    "mm_projector",
    "audio_tower",
    "audio_model",
    "audio_encoder",
    "embed_vision",
    "embed_audio",
    "merger",
    "patch_embedder",
    "talker",
    "code_predictor",
)


def is_excluded_multimodal_module(
    module_name: str,
    excluded_submodules: tuple[str, ...] = EXCLUDED_MULTIMODAL_SUBMODULES,
) -> bool:
    """Return True if any path segment of ``module_name`` belongs to a multimodal tower."""
    if not module_name:
        return False
    excl = set(excluded_submodules)
    return any(seg in excl for seg in module_name.split("."))


def derive_seed(base_seed: int, *tags: Any) -> int:
    """Derive a deterministic 31-bit integer seed from ``base_seed`` and string tags via SHA-256."""
    msg = f"{int(base_seed)}::" + "::".join(str(t) for t in tags)
    digest = hashlib.sha256(msg.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def make_torch_rng(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    """Create a seeded ``torch.Generator`` on the requested device."""
    dev = torch.device(device)
    gen = torch.Generator(device=dev.type if dev.type == "cpu" else dev)
    gen.manual_seed(int(seed))
    return gen


def normalize_nfkc_obj(obj: Any) -> Any:
    """Recursively apply NFKC normalization to strings before JSON serialization."""
    if isinstance(obj, str):
        return unicodedata.normalize("NFKC", obj)
    if isinstance(obj, dict):
        return {normalize_nfkc_obj(k): normalize_nfkc_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize_nfkc_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return [normalize_nfkc_obj(v) for v in obj]
    return obj


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Atomically write UTF-8 text via temporary file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def atomic_write_json(path: str | Path, obj: Any, *, indent: int = 2) -> Path:
    """Atomically write NFKC-normalized JSON."""
    payload = json.dumps(normalize_nfkc_obj(obj), indent=indent, sort_keys=True, ensure_ascii=False)
    return atomic_write_text(path, payload + "\n")


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    """Atomically serialize a PyTorch object via temporary file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def append_jsonl_atomic(path: str | Path, record: dict[str, Any]) -> Path:
    """Append one NFKC-normalized JSON line with immediate flush & fsync."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(normalize_nfkc_obj(record), sort_keys=True, ensure_ascii=False) + "\n"
    with open(target, "a", encoding="utf-8", newline="\n") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    return target


def write_sha256sums(directory: str | Path, output_name: str = "SHA256SUMS.txt") -> Path:
    """Write a sorted ``SHA256SUMS.txt`` manifest for all non-temporary files under ``directory``."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    entries: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name == output_name or ".tmp." in p.name:
            continue
        rel = p.relative_to(root).as_posix()
        entries.append(f"{sha256_file(p)}  {rel}")
    return atomic_write_text(root / output_name, "\n".join(entries) + ("\n" if entries else ""))
