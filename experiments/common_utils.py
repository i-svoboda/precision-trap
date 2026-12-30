"""
Shared deterministic infrastructure, atomic I/O, SHA-256 provenance, HF model resolution,
and fast GPU Frequent Directions / Nyström calibration utilities.

Delegates to the standalone `precision_trap` core package:
  - `precision_trap.deterministic_hf`: `configure_deterministic_environment`,
    `install_deterministic_chunked_attention`, `DeterministicHFGenerator`, `assert_no_fp8_kv_cache`
  - `precision_trap.bank_adapter`: `attach_unfolded_bank_adapters`, `quantize_mantissa_rne`,
    `quantize_mantissa_sr`, `fold_bf16_rtn`, `fold_bf16_faircast_sr`, `fold_fp16_rtn`
  - `precision_trap.kfac`: `KfacCalibrationCache`, `LowRankIsotropicMetric`, `ModuleKfacStats`
  - `precision_trap.ledger`: `atomic_write_json`, `atomic_torch_save`, `write_sha256sums`
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from precision_trap.bank_adapter import UnfoldedBankLinear  # noqa: E402
from precision_trap.ledger import (  # noqa: E402
    DEFAULT_TARGET_MODULES,
    atomic_torch_save as _ledger_torch_save,
    atomic_write_json as _ledger_write_json,
    is_excluded_multimodal_module,
    sha256_file,
    write_sha256sums as _ledger_write_sha256sums,
)
from precision_trap.kfac import LowRankIsotropicMetric  # noqa: E402
from precision_trap.deterministic_hf import (  # noqa: E402
    DEFAULT_Q_CHUNK,
    configure_deterministic_environment,
    sha256_bytes,
    sha256_token_ids,
)

TARGET_LINEAR_SUFFIXES: tuple[str, ...] = DEFAULT_TARGET_MODULES

# Analytical Cauchy-ULP constant: c_ulp = 1 / (4 ln 2) = 0.36067376...
CAUCHY_ULP_CONST: float = 1.0 / (4.0 * math.log(2.0))


@dataclass(frozen=True)
class ModelSpec:
    tag: str
    primary_id: str
    fallback_id: Optional[str]
    arch: str
    hidden_size: int
    num_layers: int
    l4_eval_bs: int
    a100_ad_bs: int
    a100_ood_bs: int
    l4_ad_overflow_bs: Optional[int]
    expected_vram_a100_ad_gb: float
    expected_vram_l4_eval_gb: float


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen7b": ModelSpec(
        tag="qwen7b",
        primary_id="Qwen/Qwen2.5-7B-Instruct",
        fallback_id=None,
        arch="qwen2",
        hidden_size=3584,
        num_layers=28,
        l4_eval_bs=12,
        a100_ad_bs=16,
        a100_ood_bs=32,
        l4_ad_overflow_bs=12,
        expected_vram_a100_ad_gb=20.93,
        expected_vram_l4_eval_gb=17.42,
    ),
    "llama8b": ModelSpec(
        tag="llama8b",
        primary_id="meta-llama/Llama-3.1-8B-Instruct",
        fallback_id="NousResearch/Meta-Llama-3.1-8B-Instruct",
        arch="llama",
        hidden_size=4096,
        num_layers=32,
        l4_eval_bs=8,
        a100_ad_bs=16,
        a100_ood_bs=32,
        l4_ad_overflow_bs=None,  # L4 22.5 GB cannot host Llama-8B L=3500 BS=12 safely
        expected_vram_a100_ad_gb=25.80,
        expected_vram_l4_eval_gb=18.51,
    ),
    # --- Open-Weights Frontier Models ---
    "qwen35_9b": ModelSpec(
        tag="qwen35_9b",
        primary_id="Qwen/Qwen3.5-9B",
        fallback_id=None,
        arch="qwen3_5",
        hidden_size=4096,
        num_layers=32,
        l4_eval_bs=4,
        a100_ad_bs=16,
        a100_ood_bs=32,
        l4_ad_overflow_bs=None,
        expected_vram_a100_ad_gb=28.0,
        expected_vram_l4_eval_gb=21.0,
    ),
    "gemma4_12b": ModelSpec(
        tag="gemma4_12b",
        primary_id="google/gemma-4-12B-it",
        fallback_id=None,
        arch="gemma4_unified",
        hidden_size=3840,
        num_layers=48,
        l4_eval_bs=4,
        a100_ad_bs=16,
        a100_ood_bs=32,
        l4_ad_overflow_bs=None,
        expected_vram_a100_ad_gb=36.0,
        expected_vram_l4_eval_gb=26.0,
    ),
    "ministral3_8b": ModelSpec(
        tag="ministral3_8b",
        primary_id="mistralai/Ministral-3-8B-Instruct-2512",
        fallback_id=None,
        arch="mistral3",
        hidden_size=4096,
        num_layers=34,
        l4_eval_bs=8,
        a100_ad_bs=16,
        a100_ood_bs=32,
        l4_ad_overflow_bs=None,
        expected_vram_a100_ad_gb=27.0,
        expected_vram_l4_eval_gb=20.5,
    ),
    "qwen38_27b": ModelSpec(
        tag="qwen38_27b",
        primary_id="Qwen/Qwen3.8-27B",
        fallback_id="Qwen/Qwen3.5-27B",
        arch="qwen3_5",
        hidden_size=5120,
        num_layers=64,
        l4_eval_bs=2,
        a100_ad_bs=8,
        a100_ood_bs=16,
        l4_ad_overflow_bs=None,
        expected_vram_a100_ad_gb=68.0,
        expected_vram_l4_eval_gb=60.0,
    ),
    "ministral3_14b": ModelSpec(
        tag="ministral3_14b",
        primary_id="mistralai/Ministral-3-14B-Instruct-2512",
        fallback_id=None,
        arch="mistral3",
        hidden_size=5120,
        num_layers=40,
        l4_eval_bs=4,
        a100_ad_bs=16,
        a100_ood_bs=24,
        l4_ad_overflow_bs=None,
        expected_vram_a100_ad_gb=42.0,
        expected_vram_l4_eval_gb=32.0,
    ),
    "qwen3_8b": ModelSpec(
        tag="qwen3_8b",
        primary_id="Qwen/Qwen3-8B",
        fallback_id=None,
        arch="qwen3",
        hidden_size=4096,
        num_layers=36,
        l4_eval_bs=8,
        a100_ad_bs=16,
        a100_ood_bs=32,
        l4_ad_overflow_bs=None,
        expected_vram_a100_ad_gb=26.5,
        expected_vram_l4_eval_gb=19.0,
    ),
}


# ---------------------------------------------------------------------------
# Atomic I/O & SHA-256 Provenance (Delegated to `precision_trap.ledger`)
# ---------------------------------------------------------------------------

def sha256_tensor_int_ids(ids: list[int] | torch.Tensor) -> str:
    if isinstance(ids, torch.Tensor):
        arr = ids.detach().cpu().to(torch.int64).contiguous().numpy().tobytes()
        return sha256_bytes(arr)
    return sha256_token_ids(ids)


def atomic_write_json(path: Path, obj: Any) -> str:
    _ledger_write_json(path, obj)
    return sha256_file(path)


def atomic_torch_save(path: Path, obj: Any) -> str:
    _ledger_torch_save(obj, path)
    return sha256_file(path)


def write_sha256sums(out_dir: Path, filename: str = "SHA256SUMS.txt") -> dict[str, str]:
    sums_path = _ledger_write_sha256sums(out_dir, output_name=filename)
    sums: dict[str, str] = {}
    if sums_path.exists():
        for ln in sums_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) == 2:
                sums[parts[1].strip()] = parts[0].strip()
    return sums


def compute_repo_code_sha256() -> str:
    """Deterministically hash all Python source files under `precision_trap/` and `experiments/`."""
    h = hashlib.sha256()
    files: list[Path] = []
    for sub in ("precision_trap", "experiments"):
        sub_dir = REPO_ROOT / sub
        if sub_dir.is_dir():
            files.extend(p for p in sub_dir.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts)
    for p in sorted(files, key=lambda x: x.relative_to(REPO_ROOT).as_posix()):
        rel = p.relative_to(REPO_ROOT).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\x00")
    return h.hexdigest()


def tokenizer_needs_explicit_bos(tokenizer: Any, model_key: Optional[str] = None) -> bool:
    """Detect Gemma-4 / Ministral-3 tokenizers (`bos_token_id` set, `add_bos_token=False`) missing a position-0 BOS token.

    Prevents WikiText-2 perplexity collapse, shifted MMLU prompts, and un-anchored
    FineWeb-Edu calibration blocks without adding a duplicate BOS token on other models.
    """
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        return False
    name_hint = f"{model_key or ''} {getattr(tokenizer, 'name_or_path', '')} {type(tokenizer).__name__}".lower()
    if not any(tag in name_hint for tag in ("gemma", "ministral", "mistral")):
        return False
    probe = list(tokenizer.encode("Hello", add_special_tokens=True))
    return (not probe) or int(probe[0]) != int(bos_id)


# ---------------------------------------------------------------------------
# Deterministic Environment Setup (Delegated to `precision_trap.deterministic_hf`)
# ---------------------------------------------------------------------------

def configure_deterministic_runtime(seed: int = 42, q_chunk: int = DEFAULT_Q_CHUNK) -> dict[str, Any]:
    """Configure deterministic PyTorch/HF execution via `precision_trap.deterministic_hf`."""
    det_cfg = configure_deterministic_environment(seed=seed, q_chunk=q_chunk)
    info = det_cfg.to_dict()
    info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    info["gpu_vram_gb"] = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    return info


def make_generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    dev = torch.device(device)
    g = torch.Generator(device=dev if dev.type == "cuda" else "cpu")
    g.manual_seed(int(seed))
    return g


def get_vram_stats_gb() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "max_allocated_gb": 0.0, "reserved_gb": 0.0, "max_reserved_gb": 0.0}
    torch.cuda.synchronize()
    gb = float(1024 ** 3)
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / gb, 4),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated() / gb, 4),
        "reserved_gb": round(torch.cuda.memory_reserved() / gb, 4),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved() / gb, 4),
    }


def reset_vram_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# HuggingFace Model Resolution
# ---------------------------------------------------------------------------

def resolve_model_id(spec: ModelSpec) -> dict[str, Any]:
    """
    Resolve HF model ID safely without ever printing or logging any HF token.
    Tries `spec.primary_id` first; if gated/unauthorized and `spec.fallback_id` exists,
    falls back transparently to the ungated mirror (`NousResearch/Meta-Llama-3.1-8B-Instruct`).
    """
    token_present = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

    def _probe(repo_id: str) -> tuple[bool, Optional[str], Optional[str]]:
        try:
            from huggingface_hub import HfApi  # type: ignore
            api = HfApi()
            info = api.model_info(repo_id, token=token)
            if getattr(info, "gated", False):
                from huggingface_hub import hf_hub_url  # type: ignore
                import urllib.request
                url = hf_hub_url(repo_id=repo_id, filename="config.json")
                headers = {"User-Agent": "precision-trap-1.0"}
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                req = urllib.request.Request(url, headers=headers, method="HEAD")
                with urllib.request.urlopen(req, timeout=15) as resp:
                    if resp.status != 200:
                        return False, None, f"HTTP {resp.status}"
            return True, getattr(info, "sha", None), None
        except Exception as exc:
            return False, None, f"{type(exc).__name__}: {str(exc)[:140]}"

    ok, sha, err = _probe(spec.primary_id)
    if ok:
        return {
            "tag": spec.tag,
            "requested_model_id": spec.primary_id,
            "resolved_model_id": spec.primary_id,
            "used_fallback": False,
            "hf_commit_sha": sha,
            "hf_token_present": token_present,
            "probe_note": "primary_accessible",
        }

    if spec.fallback_id is not None:
        ok_fb, sha_fb, err_fb = _probe(spec.fallback_id)
        if ok_fb:
            return {
                "tag": spec.tag,
                "requested_model_id": spec.primary_id,
                "resolved_model_id": spec.fallback_id,
                "used_fallback": True,
                "hf_commit_sha": sha_fb,
                "hf_token_present": token_present,
                "probe_note": f"primary_gated_or_unavailable ({err}); resolved ungated mirror",
            }
        raise RuntimeError(
            f"Neither primary ({spec.primary_id}: {err}) nor fallback ({spec.fallback_id}: {err_fb}) accessible."
        )

    raise RuntimeError(f"Primary model {spec.primary_id} not accessible: {err}")


# ---------------------------------------------------------------------------
# Tiny Dry-Run HF Models (Local CPU Verification without 16 GB Download)
# ---------------------------------------------------------------------------

def build_tiny_hf_model_and_tokenizer(arch: str = "qwen2", seed: int = 42):
    """Construct a small HF Qwen2ForCausalLM or LlamaForCausalLM with a byte tokenizer for CPU `--dry-run` checks."""
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    vocab_size = 512
    if arch == "qwen2":
        cfg = Qwen2Config(
            vocab_size=vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        model = Qwen2ForCausalLM(cfg)
    elif arch == "llama":
        cfg = LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        model = LlamaForCausalLM(cfg)
    else:
        raise ValueError(f"Unsupported tiny arch: {arch}")

    # Scale weights to typical LLM RMS (~0.025) so sub-ULP tau_p ratios match full-scale models in dry-run.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2 and any(name.endswith(f".{sfx}.weight") for sfx in TARGET_LINEAR_SUFFIXES):
                p.normal_(0.0, 0.025)

    model.eval()
    return model, _TinyTokenizer(vocab_size=vocab_size)


class _TinyTokenizer:
    """Deterministic whitespace/byte tokenizer strictly for local CPU `--dry-run` tests."""

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "left"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        raw = text.encode("utf-8")
        ids = [1] if add_special_tokens else []
        for b in raw:
            ids.append(3 + (b % (self.vocab_size - 3)))
        return ids

    def decode(self, ids: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        out = []
        for idx in ids:
            if skip_special_tokens and idx in (0, 1, 2):
                continue
            out.append(chr(32 + (int(idx) % 95)))
        return "".join(out)

    def __call__(
        self,
        texts: list[str] | str,
        return_tensors: str = "pt",
        padding: bool | str = True,
        truncation: bool = True,
        max_length: int = 1024,
        add_special_tokens: bool = True,
    ) -> dict[str, torch.Tensor]:
        if isinstance(texts, str):
            texts = [texts]
        encoded = [self.encode(t, add_special_tokens=add_special_tokens)[:max_length] for t in texts]
        if padding == "max_length":
            tgt_len = max_length
        else:
            tgt_len = max(len(e) for e in encoded) if encoded else 1
        input_ids = []
        attn_masks = []
        for e in encoded:
            pad_n = max(0, tgt_len - len(e))
            if self.padding_side == "left":
                input_ids.append([self.pad_token_id] * pad_n + e)
                attn_masks.append([0] * pad_n + [1] * len(e))
            else:
                input_ids.append(e + [self.pad_token_id] * pad_n)
                attn_masks.append([1] * len(e) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Linear Module Discovery (Handles both bare nn.Linear & UnfoldedBankLinear)
# ---------------------------------------------------------------------------

def iter_target_linears(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    """
    Return underlying base `nn.Linear` projections for all adapted text-backbone modules in
    deterministic order (strictly excluding multimodal vision/audio towers & narrow scalar heads).
    """
    out: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if is_excluded_multimodal_module(name):
            continue
        if not any(name.endswith(f".{sfx}") for sfx in TARGET_LINEAR_SUFFIXES):
            continue
        if isinstance(mod, UnfoldedBankLinear):
            lin = mod.base_linear
            if min(int(lin.in_features), int(lin.out_features)) >= 4:
                out.append((name, lin))
        elif isinstance(mod, nn.Linear):
            # Avoid double-counting `.base_linear` child inside UnfoldedBankLinear
            if not name.endswith(".base_linear") and min(int(mod.in_features), int(mod.out_features)) >= 4:
                out.append((name, mod))
    return out


# ---------------------------------------------------------------------------
# Numerical & Statistical Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_power_law_loglog(x: np.ndarray, y: np.ndarray) -> dict[str, Optional[float]]:
    """Exact ordinary least-squares fit on log(y) = a + slope * log(x), returning slope, r2, n."""
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    xv = np.asarray(x[mask], dtype=np.float64)
    yv = np.asarray(y[mask], dtype=np.float64)
    n = int(xv.size)
    if n < 2:
        return {"slope": None, "intercept": None, "r2": None, "n": n}
    lx = np.log(xv)
    ly = np.log(yv)
    lx_m = float(np.mean(lx))
    ly_m = float(np.mean(ly))
    denom = float(np.sum((lx - lx_m) ** 2))
    if denom <= 1e-18:
        return {"slope": None, "intercept": None, "r2": None, "n": n}
    slope = float(np.sum((lx - lx_m) * (ly - ly_m)) / denom)
    intercept = ly_m - slope * lx_m
    pred = intercept + slope * lx
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly_m) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-18))
    return {
        "slope": round(slope, 5),
        "intercept": round(intercept, 5),
        "r2": round(r2, 6),
        "n": n,
    }


def safe_ratio(num: float, den: float, eps: float = 1e-15) -> tuple[Optional[float], bool]:
    """
    Return (num / den, denom_is_zero) with zero sentinel fabrication (never emit 9999.0 for inf/zero-denom ratios).
    """
    if abs(den) <= eps:
        return None, True
    val = num / den
    if not math.isfinite(val):
        return None, True
    return val, False


# ---------------------------------------------------------------------------
# Fast GPU Dual-Gram Frequent Directions -> Native `LowRankIsotropicMetric`
# ---------------------------------------------------------------------------

class FastDualGramFD:
    """Streaming covariance estimator using exact Gram accumulation (`d <= 4096`) and PSD Nyström sketching (`d > 4096`).

    - For `d <= 4096` (`attn_in`, `o_in`, `mlp_in`, and `q/k/v/o/down` outputs), accumulates the
      symmetric fp32 Gram matrix `G = sum x x^T` via `X.T @ X` with a single eigendecomposition at finalization.
    - For `d > 4096` (`down_proj` inputs and `gate_proj`/`up_proj` outputs), uses fixed-rank one-pass
      PSD Nyström sketching (Tropp et al., SIMAX 2017, Alg. 3) with a seeded orthonormal test matrix
      `Omega in R^{d x p}` (`p = sketch_rank + 32`), tracking the streaming trace for the tail variance `sigma_tail^2`.

    Finalizes directly into `precision_trap.kfac.LowRankIsotropicMetric`.
    """

    def __init__(
        self,
        dim: int,
        sketch_rank: int = 128,
        device: str = "cpu",
        exact_gram_max_dim: int = 4096,
        seed: int = 42,
    ):
        self.dim = int(dim)
        self.sketch_rank = max(1, min(int(sketch_rank), self.dim))
        self.device = torch.device(device)
        self.use_exact_gram = self.dim <= int(exact_gram_max_dim)
        self.sum_norm_sq: float = 0.0
        self.n_tokens: int = 0

        big_gpu = (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.get_device_properties(0).total_memory >= 35 * (1024 ** 3)
        )
        if self.use_exact_gram:
            gram_dev = self.device if (big_gpu or (self.device.type == "cuda" and self.dim <= 2048)) else torch.device("cpu")
            self.gram_device = gram_dev
            self.G_exact = torch.zeros((self.dim, self.dim), dtype=torch.float32, device=gram_dev)
            self.Omega = torch.zeros((0, 0), dtype=torch.float32)
            self.Y_nys = torch.zeros((0, 0), dtype=torch.float32)
            self.W_nys = torch.zeros((0, 0), dtype=torch.float32)
            self.oversamp_rank = self.sketch_rank
        else:
            # PSD Nyström sketch (~12 MB per layer) stays on GPU to avoid PCIe transfers.
            nys_dev = self.device
            self.gram_device = nys_dev
            self.oversamp_rank = min(self.dim, self.sketch_rank + 32)
            g = make_generator(int(seed) + self.dim * 31 + self.sketch_rank, device="cpu")
            omega_raw = torch.randn((self.dim, self.oversamp_rank), generator=g, dtype=torch.float32)
            # Orthonormalize test matrix Omega for superior numerical conditioning
            omega_q, _ = torch.linalg.qr(omega_raw, mode="reduced")
            self.Omega = omega_q.contiguous().to(device=nys_dev)
            self.Y_nys = torch.zeros((self.dim, self.oversamp_rank), dtype=torch.float32, device=nys_dev)
            self.W_nys = torch.zeros((self.oversamp_rank, self.oversamp_rank), dtype=torch.float32, device=nys_dev)
            self.G_exact = torch.zeros((0, 0), dtype=torch.float32)

    @torch.no_grad()
    def update(self, X: torch.Tensor) -> None:
        """Update estimator with a 2D batch X of shape [N, d] containing valid tokens (`attention_mask == 1`)."""
        if X.numel() == 0:
            return
        Xf = X.detach().to(dtype=torch.float32)
        if Xf.ndim != 2 or Xf.shape[1] != self.dim:
            raise ValueError(f"Expected [N, {self.dim}], got {tuple(Xf.shape)}")
        self.n_tokens += int(Xf.shape[0])
        self.sum_norm_sq += float((Xf * Xf).sum().item())

        if self.use_exact_gram:
            gram_batch = Xf.T @ Xf  # GPU BLAS
            self.G_exact.add_(gram_batch.to(device=self.gram_device))
            return

        # PSD Nyström accumulation on Xf's device via BLAS matmuls.
        om = self.Omega if self.Omega.device == Xf.device else self.Omega.to(device=Xf.device)
        Z = Xf @ om              # [N, p]
        Y_b = Xf.T @ Z           # [d, p]
        W_b = Z.T @ Z            # [p, p]
        self.Y_nys.add_(Y_b.to(device=self.gram_device))
        self.W_nys.add_(W_b.to(device=self.gram_device))

    @torch.no_grad()
    def finalize_metric(
        self,
        *,
        damp: float = 1e-3,
        denom_override: Optional[float] = None,
    ) -> tuple[LowRankIsotropicMetric, dict[str, Any]]:
        """
        Finalize directly into a canonical `LowRankIsotropicMetric` (CPU fp32, exact orthonormal U)
        plus diagnostics (`u0_orth_err`, `u0_captured_energy_frac`, `n_tokens`).
        """
        denom = float(denom_override) if denom_override is not None else float(max(1, self.n_tokens))
        tau_exact = self.sum_norm_sq / denom
        ev_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        if self.use_exact_gram:
            G = (self.G_exact / denom).to(device=ev_dev, dtype=torch.float32)
            G = 0.5 * (G + G.T)
            evals, evecs = torch.linalg.eigh(G)
            evals = torch.flip(evals.clamp(min=0.0), dims=[0])
            evecs = torch.flip(evecs, dims=[1])
            valid = evals > 1e-18
            if bool(valid.any().item()):
                ev_v = evals[valid][: self.sketch_rank]
                U = evecs[:, valid][:, : self.sketch_rank].contiguous().cpu()
                ev_cpu = ev_v.contiguous().cpu()
            else:
                U = torch.zeros((self.dim, 0), dtype=torch.float32)
                ev_cpu = torch.zeros((0,), dtype=torch.float32)
            del G, evals, evecs
        else:
            # Tropp et al. (2017) Algorithm 3: fixed-rank PSD Nyström approximation in fp64.
            Y = (self.Y_nys / denom).to(device=ev_dev, dtype=torch.float64)
            W = (self.W_nys / denom).to(device=ev_dev, dtype=torch.float64)
            W = 0.5 * (W + W.T)
            y_norm = float(torch.linalg.norm(Y).item())
            if y_norm <= 1e-18:
                U = torch.zeros((self.dim, 0), dtype=torch.float32)
                ev_cpu = torch.zeros((0,), dtype=torch.float32)
            else:
                nu = max(1e-12, 1e-10 * y_norm)
                Y_shift = Y + nu * self.Omega.to(device=ev_dev, dtype=torch.float64)
                W_shift = W + nu * torch.eye(self.oversamp_rank, device=ev_dev, dtype=torch.float64)
                # Stable eigendecomposition of symmetric PSD W_shift [p, p]
                w_ev, w_vec = torch.linalg.eigh(W_shift)
                pos_w = w_ev > max(1e-15, 1e-12 * float(w_ev.max().item()))
                if not bool(pos_w.any().item()):
                    U = torch.zeros((self.dim, 0), dtype=torch.float32)
                    ev_cpu = torch.zeros((0,), dtype=torch.float32)
                else:
                    inv_sqrt_w = w_vec[:, pos_w] * (1.0 / torch.sqrt(w_ev[pos_w]))[None, :]
                    B_mat = Y_shift @ inv_sqrt_w  # [d, p_eff], B B^T = C_shift Omega W_shift^{-1} Omega^T C_shift
                    # Thin SVD via [p_eff, p_eff] Gram eigendecomposition in fp64.
                    G_b = B_mat.T @ B_mat
                    G_b = 0.5 * (G_b + G_b.T)
                    b_ev, b_vec = torch.linalg.eigh(G_b)
                    b_ev = torch.flip(b_ev.clamp(min=0.0), dims=[0])
                    b_vec = torch.flip(b_vec, dims=[1])
                    # Undo shift nu cleanly
                    lam = (b_ev - nu).clamp(min=0.0)
                    valid = (b_ev > 1e-18) & (lam > 1e-18)
                    if bool(valid.any().item()):
                        k_take = min(self.sketch_rank, int(valid.sum().item()))
                        sel_ev = b_ev[valid][:k_take]
                        sel_lam = lam[valid][:k_take]
                        sel_vec = b_vec[:, valid][:, :k_take]
                        V = (B_mat @ sel_vec) / torch.sqrt(sel_ev)[None, :]
                        U64, _ = torch.linalg.qr(V, mode="reduced")
                        U = U64.to(dtype=torch.float32, device="cpu").contiguous()
                        ev_cpu = sel_lam.to(dtype=torch.float32, device="cpu").contiguous()
                    else:
                        U = torch.zeros((self.dim, 0), dtype=torch.float32)
                        ev_cpu = torch.zeros((0,), dtype=torch.float32)
            del Y, W

        k_kept = int(U.shape[1])
        sketch_trace = float(ev_cpu.sum().item())
        rem_dims = self.dim - k_kept
        tail_var = (max(0.0, tau_exact - sketch_trace) / float(rem_dims)) if rem_dims > 0 else 0.0
        orth_err = (
            float(torch.linalg.norm(U.T @ U - torch.eye(k_kept)).item())
            if k_kept > 0
            else 0.0
        )
        captured_energy = sketch_trace / max(tau_exact, 1e-18) if k_kept > 0 else 0.0

        metric = LowRankIsotropicMetric(
            U=U,
            eigvals=ev_cpu,
            tail_var=tail_var,
            damp=float(damp),
            dim=self.dim,
            total_trace_exact=tau_exact,
        )
        diag = {
            "n_tokens": int(self.n_tokens),
            "trace": tau_exact,
            "sketch_trace": sketch_trace,
            "tail_var": tail_var,
            "k_kept": k_kept,
            "u0_orth_err": orth_err,
            "u0_captured_energy_frac": round(captured_energy, 6),
        }
        return metric, diag


# ---------------------------------------------------------------------------
# Normalized 13-Gram Overlap Checker
# ---------------------------------------------------------------------------

def extract_word_13grams(texts: list[str], n: int = 13) -> set[bytes]:
    """Extract canonical lowercase whitespace-normalized 13-gram blake2b-16 digests."""
    grams: set[bytes] = set()
    for t in texts:
        words = t.lower().split()
        if len(words) < n:
            continue
        for i in range(len(words) - n + 1):
            g = " ".join(words[i : i + n]).encode("utf-8")
            grams.add(hashlib.blake2b(g, digest_size=16).digest())
    return grams


def count_13gram_overlaps(text: str, forbidden_grams: set[bytes], n: int = 13) -> int:
    words = text.lower().split()
    if len(words) < n:
        return 0
    hits = 0
    for i in range(len(words) - n + 1):
        g = " ".join(words[i : i + n]).encode("utf-8")
        if hashlib.blake2b(g, digest_size=16).digest() in forbidden_grams:
            hits += 1
    return hits
