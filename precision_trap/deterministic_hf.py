"""Deterministic PyTorch/HuggingFace execution with chunked prefill (``q_chunk=256``).

Provides:
  - Determinism setup for cuBLAS, cuDNN, TF32, Math-SDPA, and KV-cache dtype validation.
  - Query-chunked eager attention (``q_chunk=256``) for Qwen2, Qwen3, Qwen3.5, Llama,
    Mistral, Ministral-3, and Gemma4 text backbones, bounding peak fp32 attention-score
    memory to ``[BS, H_q, q_chunk, L] * 4`` bytes without ``repeat_kv`` copies.
  - An fp32 recurrent-state guard for Gated-DeltaNet and linear-attention caches.
  - Context-bucketed fixed-batch greedy generation and log-likelihood scoring.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import platform
import random
import time
import weakref
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_Q_CHUNK: int = 256
DETERMINISTIC_CHUNKED_ATTN_NAME: str = "deterministic_chunked"
_BANNED_CACHE_TOKENS = ("fp8", "quantized", "quanto", "hqq", "int4", "int8")
_VISION_MODULE_SEGMENTS: tuple[str, ...] = (
    "visual",
    "vision_tower",
    "vision_model",
    "embed_vision",
    "multi_modal_projector",
    "mm_projector",
)


def _is_vision_module_name(name: str) -> bool:
    parts = set(name.split("."))
    return any(seg in parts for seg in _VISION_MODULE_SEGMENTS)


def get_text_config(model: nn.Module) -> Any:
    """Return the text sub-config for both `*ForCausalLM` and `*ForConditionalGeneration` VLMs."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    if hasattr(cfg, "get_text_config"):
        try:
            return cfg.get_text_config()
        except Exception:
            pass
    return getattr(cfg, "text_config", cfg)


def get_text_backbone(model: nn.Module) -> nn.Module:
    """Return the underlying text language backbone for both `*ForCausalLM` and `*ForConditionalGeneration`."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "language_model") and isinstance(inner.language_model, nn.Module):
        return inner.language_model
    if hasattr(model, "language_model") and isinstance(model.language_model, nn.Module):
        return model.language_model
    if isinstance(inner, nn.Module):
        return inner
    return model


def resolve_text_backbone_and_head(
    model: nn.Module,
) -> tuple[nn.Module | None, nn.Module | None, float | None]:
    """Resolve `(text_backbone, lm_head, final_logit_softcapping)` across `ForCausalLM` and VLMs."""
    lm_head = getattr(model, "lm_head", None)
    if not isinstance(lm_head, nn.Module):
        lm_head = None

    backbone: nn.Module | None = None
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        lm_inner = getattr(inner, "language_model", None)
        backbone = lm_inner if isinstance(lm_inner, nn.Module) else inner
    elif isinstance(getattr(model, "language_model", None), nn.Module):
        lm_top = getattr(model, "language_model")
        backbone = getattr(lm_top, "model", lm_top)
        if lm_head is None and isinstance(getattr(lm_top, "lm_head", None), nn.Module):
            lm_head = getattr(lm_top, "lm_head")

    softcap: float | None = None
    txt_cfg = get_text_config(model)
    if txt_cfg is not None:
        raw_sc = getattr(txt_cfg, "final_logit_softcapping", None)
        if raw_sc is not None:
            softcap = float(raw_sc)

    return backbone, lm_head, softcap


def apply_final_logit_softcapping(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    """Apply Gemma-style ``softcap * tanh(logits / softcap)`` when ``softcap`` is set."""
    if softcap is None:
        return logits
    sc = float(softcap)
    return torch.tanh(logits / sc) * sc


def _upcast_state_to_fp32(state: Any) -> tuple[Any, int]:
    """Cast recurrent-state tensor (or nested list/tuple of tensors) to `torch.float32`."""
    if isinstance(state, torch.Tensor):
        if state.dtype != torch.float32:
            return state.to(torch.float32), 1
        return state, 0
    if isinstance(state, list):
        out: list[Any] = []
        n_up = 0
        for item in state:
            casted, inc = _upcast_state_to_fp32(item)
            out.append(casted)
            n_up += inc
        return out, n_up
    if isinstance(state, tuple):
        out_t: list[Any] = []
        n_up = 0
        for item in state:
            casted, inc = _upcast_state_to_fp32(item)
            out_t.append(casted)
            n_up += inc
        return tuple(out_t), n_up
    return state, 0


def _record_state_dtypes(state: Any, sink: set[str]) -> None:
    if isinstance(state, torch.Tensor):
        sink.add(str(state.dtype))
    elif isinstance(state, (list, tuple)):
        for item in state:
            _record_state_dtypes(item, sink)


def _wrap_single_cache_owner(owner: Any, telemetry: dict[str, Any] | None) -> None:
    """Wrap one cache / `LinearAttentionLayer` instance without creating a strong reference cycle.

    Uses `weakref.ref(owner)` + unbound class method `getattr(type(owner), "update_recurrent_state")`
    so `del past_kv` immediately drops refcount to 0 (preventing Gen-2 zombie `DynamicCache` GPU leaks).
    """
    if owner is None or getattr(owner, "_pt_fp32_recurrent_wrapped", False):
        return

    orig_cls_fn = getattr(type(owner), "update_recurrent_state", None)
    if callable(orig_cls_fn):
        owner_ref = weakref.ref(owner)

        def _fp32_update_recurrent_state(recurrent_states: Any, *args: Any, **kwargs: Any) -> Any:
            inst = owner_ref()
            if inst is None:
                raise ReferenceError("Wrapped cache instance was garbage-collected before update_recurrent_state.")
            casted, n_up = _upcast_state_to_fp32(recurrent_states)
            if telemetry is not None:
                telemetry["upcasts"] = int(telemetry.get("upcasts", 0)) + int(n_up)
                dtypes = telemetry.setdefault("dtypes", set())
                _record_state_dtypes(casted, dtypes)
            res = orig_cls_fn(inst, casted, *args, **kwargs)
            # Verify stored state buffer itself is fp32 (guards against pre-allocated bf16 buffers)
            if isinstance(res, torch.Tensor) and res.dtype != torch.float32:
                res = res.to(torch.float32)
                if telemetry is not None:
                    telemetry["upcasts"] = int(telemetry.get("upcasts", 0)) + 1
            if telemetry is not None:
                _record_state_dtypes(res, telemetry.setdefault("dtypes", set()))
            return res

        setattr(owner, "update_recurrent_state", _fp32_update_recurrent_state)
        setattr(owner, "_pt_fp32_recurrent_wrapped", True)
        return

    # Fallback for dynamic/namespace instances whose `update_recurrent_state` lives on `owner.__dict__`
    orig_inst_fn = getattr(owner, "update_recurrent_state", None)
    if not callable(orig_inst_fn):
        return
    if getattr(orig_inst_fn, "__self__", None) is owner:
        orig_unbound = orig_inst_fn.__func__
        owner_ref = weakref.ref(owner)

        def _fp32_update_bound_fallback(recurrent_states: Any, *args: Any, **kwargs: Any) -> Any:
            inst = owner_ref()
            if inst is None:
                raise ReferenceError("Wrapped cache instance was garbage-collected before update_recurrent_state.")
            casted, n_up = _upcast_state_to_fp32(recurrent_states)
            if telemetry is not None:
                telemetry["upcasts"] = int(telemetry.get("upcasts", 0)) + int(n_up)
                _record_state_dtypes(casted, telemetry.setdefault("dtypes", set()))
            res = orig_unbound(inst, casted, *args, **kwargs)
            if isinstance(res, torch.Tensor) and res.dtype != torch.float32:
                res = res.to(torch.float32)
                if telemetry is not None:
                    telemetry["upcasts"] = int(telemetry.get("upcasts", 0)) + 1
            if telemetry is not None:
                _record_state_dtypes(res, telemetry.setdefault("dtypes", set()))
            return res

        setattr(owner, "update_recurrent_state", _fp32_update_bound_fallback)
        setattr(owner, "_pt_fp32_recurrent_wrapped", True)
        return

    def _fp32_update_plain_fallback(recurrent_states: Any, *args: Any, **kwargs: Any) -> Any:
        casted, n_up = _upcast_state_to_fp32(recurrent_states)
        if telemetry is not None:
            telemetry["upcasts"] = int(telemetry.get("upcasts", 0)) + int(n_up)
            _record_state_dtypes(casted, telemetry.setdefault("dtypes", set()))
        res = orig_inst_fn(casted, *args, **kwargs)
        if isinstance(res, torch.Tensor) and res.dtype != torch.float32:
            res = res.to(torch.float32)
            if telemetry is not None:
                telemetry["upcasts"] = int(telemetry.get("upcasts", 0)) + 1
        if telemetry is not None:
            _record_state_dtypes(res, telemetry.setdefault("dtypes", set()))
        return res

    setattr(owner, "update_recurrent_state", _fp32_update_plain_fallback)
    setattr(owner, "_pt_fp32_recurrent_wrapped", True)


def _wrap_cache_fp32_recurrent_state(cache: Any, telemetry: dict[str, Any] | None = None) -> None:
    """Wrap a cache object (and any `LinearAttentionLayer` entries) to lock recurrent states to `fp32`.

    Prevents repetition-loop collapse caused by `bf16` RTN Gated-DeltaNet recurrent state rounding,
    using weakref-backed unbound method dispatch so `del past_kv` frees caches immediately.
    """
    if cache is None or getattr(cache, "_pt_all_layers_wrapped", False):
        return

    _wrap_single_cache_owner(cache, telemetry)
    layers = getattr(cache, "layers", None)
    if layers:
        for lyr in layers:
            _wrap_single_cache_owner(lyr, telemetry)
        setattr(cache, "_pt_all_layers_wrapped", True)


def enforce_fp32_recurrent_cache(past_kv: Any) -> tuple[set[str], int]:
    """Audit & enforce `torch.float32` on all linear-attention/Gated-DeltaNet recurrent cache states."""
    dtypes: set[str] = set()
    upcasts = 0
    if past_kv is None:
        return dtypes, upcasts

    # HF v5 DynamicCache stores LinearAttentionLayer instances inside `past_kv.layers`
    for lyr in getattr(past_kv, "layers", ()) or ():
        rstates = getattr(lyr, "recurrent_states", None)
        if isinstance(rstates, list):
            for idx, st in enumerate(rstates):
                if isinstance(st, torch.Tensor):
                    if st.dtype != torch.float32:
                        rstates[idx] = st.to(torch.float32)
                        upcasts += 1
                    dtypes.add(str(rstates[idx].dtype))
        elif isinstance(rstates, dict):
            for k, st in list(rstates.items()):
                if isinstance(st, torch.Tensor):
                    if st.dtype != torch.float32:
                        rstates[k] = st.to(torch.float32)
                        upcasts += 1
                    dtypes.add(str(rstates[k].dtype))

    # Legacy/custom caches with top-level `recurrent_states` list
    top_rs = getattr(past_kv, "recurrent_states", None)
    if isinstance(top_rs, list):
        for idx, st in enumerate(top_rs):
            if isinstance(st, torch.Tensor):
                if st.dtype != torch.float32:
                    top_rs[idx] = st.to(torch.float32)
                    upcasts += 1
                dtypes.add(str(top_rs[idx].dtype))

    return dtypes, upcasts


def install_fp32_recurrent_state_guard(model: nn.Module) -> int:
    """Install idempotent forward pre-hooks locking Gated-DeltaNet / linear-attention recurrent cache to `fp32`."""
    telemetry = getattr(model, "_pt_recurrent_telemetry", None)
    if telemetry is None:
        telemetry = {"dtypes": set(), "upcasts": 0, "n_guarded_layers": 0}
        setattr(model, "_pt_recurrent_telemetry", telemetry)

    n_guarded = 0
    for name, mod in model.named_modules():
        if _is_vision_module_name(name):
            continue
        cls_name = type(mod).__name__
        if ("GatedDeltaNet" not in cls_name) and ("LinearAttention" not in cls_name):
            continue
        n_guarded += 1
        if getattr(mod, "_pt_fp32_state_hook_installed", False):
            continue

        lyr_idx = getattr(mod, "layer_idx", None)

        def _pre_hook(
            _module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], _lyr_idx: Any = lyr_idx
        ) -> None:
            cache = kwargs.get("cache") or kwargs.get("past_key_values") or kwargs.get("cache_params")
            if cache is None and len(args) > 1 and args[1] is not None and not isinstance(args[1], torch.Tensor):
                cache = args[1]
            if cache is None:
                return
            if not getattr(cache, "_pt_all_layers_wrapped", False):
                _wrap_cache_fp32_recurrent_state(cache, telemetry)
            # O(1) single-layer check eliminates O(N_layers^2) per-token scan overhead
            layers = getattr(cache, "layers", None)
            if isinstance(_lyr_idx, int) and layers is not None and 0 <= _lyr_idx < len(layers):
                rstates = getattr(layers[_lyr_idx], "recurrent_states", None)
                if isinstance(rstates, dict):
                    for k, st in rstates.items():
                        if isinstance(st, torch.Tensor):
                            if st.dtype != torch.float32:
                                rstates[k] = st.to(torch.float32)
                                telemetry["upcasts"] = int(telemetry.get("upcasts", 0)) + 1
                            telemetry["dtypes"].add(str(rstates[k].dtype))
                elif isinstance(rstates, list):
                    for idx_s, st in enumerate(rstates):
                        if isinstance(st, torch.Tensor):
                            if st.dtype != torch.float32:
                                rstates[idx_s] = st.to(torch.float32)
                                telemetry["upcasts"] = int(telemetry.get("upcasts", 0)) + 1
                            telemetry["dtypes"].add(str(rstates[idx_s].dtype))
                return
            d_seen, n_up = enforce_fp32_recurrent_cache(cache)
            if d_seen:
                telemetry["dtypes"].update(d_seen)
            if n_up:
                telemetry["upcasts"] = int(telemetry.get("upcasts", 0)) + int(n_up)

        mod.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        setattr(mod, "_pt_fp32_state_hook_installed", True)

    telemetry["n_guarded_layers"] = n_guarded
    if n_guarded > 0:
        setattr(model, "_pt_recurrent_guard_installed", True)
    return n_guarded


def resolve_eos_token_ids(model: nn.Module | None, tokenizer: Any) -> set[int]:
    """Collect all canonical EOS / turn-stop token IDs across tokenizer, generation_config, and text_config."""
    eos_set: set[int] = set()

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple, set)):
            for x in val:
                if x is not None:
                    eos_set.add(int(x))
        else:
            eos_set.add(int(val))

    _add(getattr(tokenizer, "eos_token_id", None))
    if model is not None:
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            _add(getattr(gen_cfg, "eos_token_id", None))
        cfg = getattr(model, "config", None)
        if cfg is not None:
            _add(getattr(cfg, "eos_token_id", None))
            tcfg = getattr(cfg, "text_config", None)
            if tcfg is not None:
                _add(getattr(tcfg, "eos_token_id", None))
    return eos_set


def load_hf_tokenizer_deterministic(
    model_id: str,
    *,
    token: str | None = None,
    local_files_only: bool = False,
) -> Any:
    """Unified deterministic HF tokenizer loader enforcing `fix_mistral_regex=True` on Mistral/Ministral-3."""
    from transformers import AutoConfig, AutoTokenizer

    hf_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    auth_kw: dict[str, Any] = {}
    if hf_token:
        auth_kw["token"] = hf_token
    if local_files_only:
        auth_kw["local_files_only"] = True

    mtype = ""
    try:
        cfg = AutoConfig.from_pretrained(model_id, **auth_kw)
        mtype = str(getattr(cfg, "model_type", "") or "").lower()
    except Exception:
        pass

    tok_kw: dict[str, Any] = dict(auth_kw)
    mid_low = model_id.lower()
    if mtype in ("mistral3", "ministral3", "mistral") or "ministral" in mid_low or "mistral" in mid_low:
        tok_kw["fix_mistral_regex"] = True
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kw)
    except TypeError:
        tok_kw.pop("fix_mistral_regex", None)
        tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kw)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_hf_model_and_tokenizer_deterministic(
    model_id: str,
    *,
    torch_dtype: torch.dtype = torch.bfloat16,
    device_map: Any = "auto",
    q_chunk: int = DEFAULT_Q_CHUNK,
    token: str | None = None,
    dequantize_fp8_to_bf16: bool = True,
) -> tuple[nn.Module, Any]:
    """Load a CausalLM or VLM model and tokenizer with deterministic chunked attention.

    Routes ``ForConditionalGeneration`` configs through ``AutoModelForImageTextToText``,
    dequantizes static FP8 checkpoints to bf16 via ``FineGrainedFP8Config`` when enabled,
    applies ``fix_mistral_regex=True`` on Mistral-3 tokenizers where supported, and
    installs ``deterministic_chunked`` attention on text layers.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    hf_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    auth_kw: dict[str, Any] = {"token": hf_token} if hf_token else {}
    cfg = AutoConfig.from_pretrained(model_id, **auth_kw)
    archs = list(getattr(cfg, "architectures", None) or [])
    is_vlm = hasattr(cfg, "text_config") or any("ConditionalGeneration" in str(a) for a in archs)

    tokenizer = load_hf_tokenizer_deterministic(model_id, token=hf_token)

    load_kw: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "device_map": device_map if torch.cuda.is_available() else None,
        **auth_kw,
    }
    qcfg = getattr(cfg, "quantization_config", None)
    if dequantize_fp8_to_bf16 and qcfg is not None:
        q_method = str(
            qcfg.get("quant_method", "") if isinstance(qcfg, dict) else getattr(qcfg, "quant_method", "")
        ).lower()
        if "fp8" in q_method:
            try:
                from transformers import FineGrainedFP8Config

                load_kw["quantization_config"] = FineGrainedFP8Config(dequantize=True)
            except ImportError:
                pass

    model: nn.Module
    if is_vlm:
        from transformers import AutoModelForImageTextToText

        try:
            model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)

    install_deterministic_chunked_attention(model, q_chunk=q_chunk)
    return model, tokenizer


# ---------------------------------------------------------------------------
# Atomic I/O & Cryptographic Manifest Utilities
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def sha256_token_ids(token_ids: Sequence[int]) -> str:
    """Compute a SHA-256 digest over a sequence of integer token IDs."""
    arr = np.asarray(list(token_ids), dtype=np.int64)
    return sha256_bytes(arr.tobytes())


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_text_atomic(path: str | Path, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    return target


def write_json_atomic(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    text = json.dumps(payload, indent=indent, sort_keys=True, ensure_ascii=False) + "\n"
    return write_text_atomic(path, text)


def write_jsonl_atomic(path: str | Path, records: Sequence[dict[str, Any]]) -> Path:
    lines = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in records]
    return write_text_atomic(path, "\n".join(lines) + ("\n" if lines else ""))


# ---------------------------------------------------------------------------
# Determinism Configuration & Guards
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeterminismConfig:
    seed: int
    cublas_workspace_config: str
    use_deterministic_algorithms: bool
    warn_only: bool
    cudnn_deterministic: bool
    cudnn_benchmark: bool
    matmul_allow_tf32: bool
    cudnn_allow_tf32: bool
    flash_sdp_enabled: bool
    mem_efficient_sdp_enabled: bool
    math_sdp_enabled: bool
    q_chunk: int
    fp8_kv_cache_banned: bool
    torch_version: str
    transformers_version: str
    cuda_available: bool
    cuda_version: str | None
    device_name: str | None
    platform_info: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assert_no_fp8_kv_cache(kwargs: dict[str, Any] | None = None, *, cache_dtype: Any = None) -> None:
    """Raise ValueError if ``kwargs`` or ``cache_dtype`` selects an FP8 or quantized KV cache."""
    if cache_dtype is not None:
        dt_str = str(cache_dtype).lower()
        if any(tok in dt_str for tok in _BANNED_CACHE_TOKENS):
            raise ValueError(f"Banned KV-cache dtype detected: {cache_dtype!r} (only bf16/fp16/fp32 allowed)")
    if not kwargs:
        return
    for key in ("cache_implementation", "cache_config", "kv_cache_dtype", "quantization_config"):
        if key in kwargs and kwargs[key] is not None:
            val_str = str(kwargs[key]).lower()
            if any(tok in val_str for tok in _BANNED_CACHE_TOKENS):
                raise ValueError(f"Banned quantized/fp8 KV-cache option {key}={kwargs[key]!r}")


def configure_deterministic_environment(
    seed: int = 42,
    *,
    q_chunk: int = DEFAULT_Q_CHUNK,
    cublas_workspace: str = ":4096:8",
) -> DeterminismConfig:
    """Apply deterministic PyTorch, cuBLAS, cuDNN, and Math-SDPA guards."""
    if q_chunk <= 0:
        raise ValueError(f"q_chunk must be positive, got {q_chunk}")

    existing_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if existing_cublas is not None and existing_cublas != cublas_workspace:
        # Enforce the locked workspace config for reproducible cuBLAS kernels
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = cublas_workspace
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = cublas_workspace

    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))

    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Explicit CUDA SDPA determinism guards (Math SDPA only)
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_math_sdp"):
        torch.backends.cuda.enable_math_sdp(True)

    flash_on = bool(torch.backends.cuda.flash_sdp_enabled()) if hasattr(torch.backends.cuda, "flash_sdp_enabled") else False
    mem_on = (
        bool(torch.backends.cuda.mem_efficient_sdp_enabled())
        if hasattr(torch.backends.cuda, "mem_efficient_sdp_enabled")
        else False
    )
    math_on = bool(torch.backends.cuda.math_sdp_enabled()) if hasattr(torch.backends.cuda, "math_sdp_enabled") else True

    assert torch.are_deterministic_algorithms_enabled(), "Deterministic algorithms failed to enable"
    assert not torch.backends.cuda.matmul.allow_tf32, "matmul allow_tf32 must be False"
    assert not torch.backends.cudnn.allow_tf32, "cudnn allow_tf32 must be False"
    assert not flash_on and not mem_on and math_on, (
        f"SDPA determinism invariant violated: flash={flash_on}, mem_eff={mem_on}, math={math_on}"
    )

    try:
        import transformers
        tf_ver = str(transformers.__version__)
    except Exception:
        tf_ver = "unavailable"

    cuda_avail = bool(torch.cuda.is_available())
    dev_name = torch.cuda.get_device_name(0) if cuda_avail else None

    return DeterminismConfig(
        seed=int(seed),
        cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        use_deterministic_algorithms=True,
        warn_only=False,
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        flash_sdp_enabled=flash_on,
        mem_efficient_sdp_enabled=mem_on,
        math_sdp_enabled=math_on,
        q_chunk=int(q_chunk),
        fp8_kv_cache_banned=True,
        torch_version=str(torch.__version__),
        transformers_version=tf_ver,
        cuda_available=cuda_avail,
        cuda_version=str(torch.version.cuda) if cuda_avail else None,
        device_name=dev_name,
        platform_info=platform.platform(),
    )


# ---------------------------------------------------------------------------
# Deterministic Chunked Prefill Attention (`q_chunk=256`) for Qwen2/Llama/Mistral
# ---------------------------------------------------------------------------

def _build_chunk_causal_mask(
    q_start: int,
    q_end: int,
    q_len: int,
    kv_len: int,
    *,
    k_end: int | None = None,
    sliding_window: int | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build additive ``[1, 1, 1, q_c, eff_k_end]`` causal (and optional sliding-window) mask."""
    eff_k_end = kv_len if k_end is None else int(k_end)
    q_offset = kv_len - q_len
    q_pos = torch.arange(q_start, q_end, device=device) + q_offset  # [q_c]
    kv_pos = torch.arange(0, eff_k_end, device=device)  # [eff_k_end]
    allowed = kv_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [q_c, eff_k_end]
    if sliding_window is not None and sliding_window > 0:
        allowed = allowed & (kv_pos.unsqueeze(0) > (q_pos.unsqueeze(1) - int(sliding_window)))
    min_val = torch.finfo(dtype).min
    mask = torch.where(allowed, torch.zeros((), device=device, dtype=dtype), torch.tensor(min_val, device=device, dtype=dtype))
    return mask.view(1, 1, 1, q_end - q_start, eff_k_end)


def chunked_deterministic_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Deterministic query-chunked eager attention for HF Qwen2, Llama, and Mistral backbones.

    Matches HF ``eager_attention_forward`` with fp32 softmax upcasting while slicing queries
    into chunks of size ``q_chunk`` (default 256) and computing grouped-query attention in
    ``[B, H_kv, G, q_c, D]`` layout without ``repeat_kv`` copies.

    Peak attention-score memory per layer is ``[BS, H_q, q_chunk, KV_len] * 4`` bytes.
    """
    if kwargs.get("output_attentions", False):
        raise ValueError(
            "output_attentions=True is disabled under deterministic_chunked attention to prevent "
            "[BS, H_q, L, L] fp32 OOM allocation."
        )

    bsz, n_q_heads, q_len, head_dim = query.shape
    _, n_kv_heads, kv_len, _ = key.shape
    if n_q_heads % n_kv_heads != 0:
        raise ValueError(f"n_q_heads ({n_q_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
    n_groups = n_q_heads // n_kv_heads

    q_chunk = int(
        getattr(
            module,
            "_det_q_chunk",
            getattr(getattr(module, "config", None), "_det_q_chunk", DEFAULT_Q_CHUNK),
        )
    )
    if q_chunk <= 0:
        q_chunk = q_len

    sliding_window = kwargs.get("sliding_window", getattr(module, "sliding_window", None))
    is_causal = kwargs.get("is_causal", getattr(module, "is_causal", True))
    softcap = kwargs.get("softcap", getattr(module, "attn_logit_softcapping", None))

    # GQA zero-copy view: [B, H_kv, 1, D, KV] and [B, H_kv, 1, KV, D]
    key_t = key.transpose(-2, -1).unsqueeze(2)
    val_exp = value.unsqueeze(2)

    # Normalize optional 4D mask to broadcast against [B, H_kv, G, q_c, KV]
    mask_5d: torch.Tensor | None = None
    mask_is_bool = False
    if attention_mask is not None:
        m = attention_mask
        if m.dim() == 4:
            if m.shape[-1] > kv_len:
                m = m[..., :kv_len]
            if m.shape[1] == 1:
                mask_5d = m.unsqueeze(2)  # [B, 1, 1, Q, KV]
            elif m.shape[1] == n_q_heads:
                mask_5d = m.view(bsz, n_kv_heads, n_groups, m.shape[2], m.shape[3])
            else:
                raise ValueError(f"Unexpected 4D attention_mask head dim: {m.shape}")
            mask_is_bool = (m.dtype == torch.bool)
        else:
            raise ValueError(f"Expected 4D attention_mask, got shape {tuple(m.shape)}")

    min_score_val = torch.finfo(query.dtype).min
    out_chunks: list[torch.Tensor] = []
    # During full causal prefill (q_len == kv_len > 1), queries in [q_start, q_end) never
    # attend past k_end = q_end, so upper-right masked keys can be sliced off.
    causal_triangle_prefill = bool(
        q_len > 1
        and q_len == kv_len
        and (bool(is_causal) or bool(getattr(module, "is_causal", False)))
    )
    if causal_triangle_prefill and torch.is_grad_enabled() and mask_5d is not None:
        # Preserve eager gradients on left-padded batches where column 0 may be masked.
        col0 = mask_5d[:, 0, 0, 0, 0]
        if mask_is_bool:
            causal_triangle_prefill = bool(col0.all().item())
        else:
            causal_triangle_prefill = bool((col0 == 0).all().item())

    for q_start in range(0, q_len, q_chunk):
        q_end = min(q_start + q_chunk, q_len)
        qc = q_end - q_start
        q_c = query[:, :, q_start:q_end, :].reshape(bsz, n_kv_heads, n_groups, qc, head_dim)

        k_end = q_end if causal_triangle_prefill else kv_len
        k_t_sub = key_t[:, :, :, :, :k_end] if k_end < kv_len else key_t
        v_sub = val_exp[:, :, :, :k_end, :] if k_end < kv_len else val_exp

        # [B, H_kv, G, qc, k_end]
        scores = torch.matmul(q_c, k_t_sub) * scaling
        if softcap is not None:
            scores = scores / float(softcap)
            scores = torch.tanh(scores)
            scores = scores * float(softcap)

        if mask_5d is not None:
            m_slice = mask_5d[:, :, :, q_start:q_end, :k_end]
            if mask_is_bool:
                scores = scores.masked_fill(~m_slice, min_score_val)
            else:
                scores = scores + m_slice
        elif q_len > 1 and is_causal:
            causal_slice = _build_chunk_causal_mask(
                q_start,
                q_end,
                q_len,
                kv_len,
                k_end=k_end,
                sliding_window=sliding_window,
                device=query.device,
                dtype=query.dtype,
            )
            scores = scores + causal_slice

        # fp32 softmax matching HF eager_attention_forward
        attn_probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        if mask_5d is not None and mask_is_bool:
            # Zero out completely masked left-pad query rows
            has_valid = m_slice.any(dim=-1, keepdim=True)
            attn_probs = torch.where(has_valid, attn_probs, torch.zeros_like(attn_probs))

        if dropout > 0.0 and module.training:
            attn_probs = F.dropout(attn_probs, p=dropout, training=True)

        # [B, H_kv, G, qc, D] -> [B, H_q, qc, D]
        out_c = torch.matmul(attn_probs, v_sub).reshape(bsz, n_q_heads, qc, head_dim)
        out_chunks.append(out_c)

    attn_output = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=2)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


def register_deterministic_chunked_attention() -> str:
    """Register `deterministic_chunked` into HuggingFace attention & mask registries (idempotent)."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if DETERMINISTIC_CHUNKED_ATTN_NAME not in ALL_ATTENTION_FUNCTIONS:
        if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
            ALL_ATTENTION_FUNCTIONS.register(
                DETERMINISTIC_CHUNKED_ATTN_NAME, chunked_deterministic_attention_forward
            )
        else:
            ALL_ATTENTION_FUNCTIONS[DETERMINISTIC_CHUNKED_ATTN_NAME] = chunked_deterministic_attention_forward

    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask

        if DETERMINISTIC_CHUNKED_ATTN_NAME not in ALL_MASK_ATTENTION_FUNCTIONS:
            if hasattr(ALL_MASK_ATTENTION_FUNCTIONS, "register"):
                ALL_MASK_ATTENTION_FUNCTIONS.register(DETERMINISTIC_CHUNKED_ATTN_NAME, eager_mask)
            else:
                ALL_MASK_ATTENTION_FUNCTIONS[DETERMINISTIC_CHUNKED_ATTN_NAME] = eager_mask
    except ImportError:
        pass

    return DETERMINISTIC_CHUNKED_ATTN_NAME


def install_deterministic_chunked_attention(
    model: nn.Module,
    *,
    q_chunk: int = DEFAULT_Q_CHUNK,
) -> int:
    """Attach `deterministic_chunked` (`q_chunk`) to a HF Qwen2 / Llama / Mistral model.

    Returns the number of attention modules configured. Raises if zero attention modules
    were found or if registration failed.
    """
    if q_chunk <= 0:
        raise ValueError(f"q_chunk must be positive, got {q_chunk}")

    attn_name = register_deterministic_chunked_attention()

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    resolved = ALL_ATTENTION_FUNCTIONS.get_interface(attn_name, None)
    if resolved is not chunked_deterministic_attention_forward:
        raise RuntimeError("Failed to register chunked_deterministic_attention_forward in ALL_ATTENTION_FUNCTIONS")

    if hasattr(model, "config") and model.config is not None:
        model.config._attn_implementation = attn_name
        model.config._det_q_chunk = int(q_chunk)
        text_cfg = getattr(model.config, "text_config", None)
        if text_cfg is not None:
            text_cfg._attn_implementation = attn_name
            text_cfg._det_q_chunk = int(q_chunk)

    n_patched = 0
    for name, mod in model.named_modules():
        if _is_vision_module_name(name):
            continue
        if hasattr(mod, "config") and getattr(mod, "config") is not None:
            mod.config._attn_implementation = attn_name
            mod.config._det_q_chunk = int(q_chunk)
        # Identify HF text self-attention modules (Qwen2/3/3.5, Gemma4, Mistral/Ministral3, Llama)
        if hasattr(mod, "q_proj") and hasattr(mod, "k_proj") and hasattr(mod, "v_proj") and hasattr(mod, "o_proj"):
            setattr(mod, "_det_q_chunk", int(q_chunk))
            n_patched += 1

    if n_patched == 0:
        raise RuntimeError(
            "No text self-attention modules found to patch with deterministic chunked prefill"
        )
    install_fp32_recurrent_state_guard(model)
    return n_patched


def estimate_chunked_vram_gb(
    *,
    model_weights_gb: float,
    n_layers: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    batch_size: int,
    seq_len: int,
    q_chunk: int = DEFAULT_Q_CHUNK,
    overhead_gb: float = 1.20,
    kv_bytes: int = 2,
) -> dict[str, float]:
    """Estimate peak VRAM in GiB for weights, KV cache, and chunked fp32 attention scores."""
    gib = float(1024 ** 3)
    kv_gb = (2 * n_layers * n_kv_heads * head_dim * kv_bytes * batch_size * seq_len) / gib
    attn_chunk_gb = (batch_size * n_q_heads * min(q_chunk, seq_len) * seq_len * 4) / gib
    attn_unchunked_gb = (batch_size * n_q_heads * seq_len * seq_len * 4) / gib
    return {
        "weights_gb": round(model_weights_gb, 4),
        "kv_cache_gb": round(kv_gb, 4),
        "attn_chunk_fp32_gb": round(attn_chunk_gb, 4),
        "attn_unchunked_fp32_gb": round(attn_unchunked_gb, 4),
        "overhead_gb": round(overhead_gb, 4),
        "peak_chunked_gb": round(model_weights_gb + kv_gb + attn_chunk_gb + overhead_gb, 4),
        "peak_unchunked_gb": round(model_weights_gb + kv_gb + attn_unchunked_gb + overhead_gb, 4),
    }


# ---------------------------------------------------------------------------
# Context-Bucketed Fixed-Padded-Batch Deterministic HF Generator
# ---------------------------------------------------------------------------

@dataclass
class GenerationBatchOutput:
    prompts: list[str]
    prompt_token_ids: list[list[int]]
    generated_token_ids: list[list[int]]
    generated_texts: list[str]
    token_id_sha256s: list[str]
    total_prefill_tokens: int
    total_decode_tokens: int
    wall_seconds: float
    fixed_bs: int
    q_chunk: int
    bucket_len: int | None
    peak_vram_gb: float
    recurrent_state_dtypes: tuple[str, ...] = ()
    recurrent_state_upcasts: int = 0
    hit_max_new_tokens_count: int = 0
    hit_max_new_tokens_rate: float = 0.0
    mean_gen_tokens: float = 0.0
    max_gen_tokens: int = 0

    @property
    def prefill_tok_per_s(self) -> float:
        return self.total_prefill_tokens / max(self.wall_seconds, 1e-9)

    @property
    def decode_tok_per_s(self) -> float:
        return self.total_decode_tokens / max(self.wall_seconds, 1e-9)


def kv_cache_kwarg_name(model: nn.Module) -> str:
    """Return ``'cache'`` on transformers v5.x or ``'past_key_values'`` on v4.x."""
    try:
        params = inspect.signature(model.forward).parameters
        if "cache" in params:
            return "cache"
    except (TypeError, ValueError):
        pass
    return "past_key_values"


def last_logit_kwargs(model: nn.Module, keep: int = 1) -> dict[str, int]:
    """Request only the last `keep` token logits from HF CausalLM `lm_head`."""
    try:
        params = inspect.signature(model.forward).parameters
        if "logits_to_keep" in params:
            return {"logits_to_keep": int(keep)}
        if "num_logits_to_keep" in params:
            return {"num_logits_to_keep": int(keep)}
    except (TypeError, ValueError):
        pass
    return {}


@contextmanager
def _transient_eval_mode(model: nn.Module) -> Iterator[None]:
    """Temporarily switch `model` to eval mode without permanently mutating `model.training`."""
    was_training = bool(model.training)
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


class DeterministicHFGenerator:
    """Fixed-batch, chunked-prefill deterministic HuggingFace text generator.

    Pads partial batches to ``fixed_bs`` (discarding dummy rows) and left-pads sequences
    to a fixed bucket length (or batch maximum when ``bucket_lengths=None``) so GEMM
    shapes stay invariant across calls.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        q_chunk: int = DEFAULT_Q_CHUNK,
        fixed_bs: int = 16,
        bucket_lengths: Sequence[int] | None = (1024, 3500),
        max_batch_tokens: int | None = None,
        seed: int = 42,
        configure_env: bool = True,
    ) -> None:
        if fixed_bs <= 0:
            raise ValueError(f"fixed_bs must be positive, got {fixed_bs}")
        if max_batch_tokens is not None and int(max_batch_tokens) <= 0:
            raise ValueError(f"max_batch_tokens must be positive, got {max_batch_tokens}")
        self.det_config = (
            configure_deterministic_environment(seed=seed, q_chunk=q_chunk)
            if configure_env
            else None
        )
        self.model = model
        self.tokenizer = tokenizer
        self.q_chunk = int(q_chunk)
        self.fixed_bs = int(fixed_bs)
        self.bucket_lengths = tuple(sorted(int(x) for x in bucket_lengths)) if bucket_lengths else None
        self.max_batch_tokens: int | None = None if max_batch_tokens is None else int(max_batch_tokens)
        self.seed = int(seed)

        # Ensure left-padding & valid pad_token_id without mutating vocab size
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            eos = getattr(self.tokenizer, "eos_token_id", 0)
            self.tokenizer.pad_token_id = int(eos if eos is not None else 0)
            if getattr(self.tokenizer, "eos_token", None) is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.n_patched_attn = install_deterministic_chunked_attention(self.model, q_chunk=self.q_chunk)
        self.last_generation_telemetry: dict[str, Any] = {}

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _select_bucket_len(self, max_len: int) -> int:
        if not self.bucket_lengths:
            return max_len
        for b in self.bucket_lengths:
            if max_len <= b:
                return b
        return max_len

    def _prepare_fixed_batch(
        self,
        token_lists: Sequence[list[int]],
        *,
        fixed_bs: int,
        target_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Left-pad a batch of token ID lists to shape ``(fixed_bs, pad_len)``."""
        real_n = len(token_lists)
        if real_n == 0 or real_n > fixed_bs:
            raise ValueError(f"Batch size {real_n} must be in [1, {fixed_bs}]")
        pad_id = int(self.tokenizer.pad_token_id)
        max_seq = max(max(1, len(seq)) for seq in token_lists)
        pad_len = int(target_len) if target_len is not None else self._select_bucket_len(max_seq)
        if pad_len < max_seq:
            pad_len = max_seq

        input_ids = torch.full((fixed_bs, pad_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((fixed_bs, pad_len), dtype=torch.long)

        for row_i, seq in enumerate(token_lists):
            L = len(seq)
            if L == 0:
                input_ids[row_i, -1] = pad_id
                attn_mask[row_i, -1] = 1
            else:
                input_ids[row_i, pad_len - L :] = torch.tensor(seq, dtype=torch.long)
                attn_mask[row_i, pad_len - L :] = 1

        # Fill trailing dummy rows up to fixed_bs with copies of row 0 (identical GEMM workload)
        for pad_row in range(real_n, fixed_bs):
            input_ids[pad_row] = input_ids[0]
            attn_mask[pad_row] = attn_mask[0]

        return input_ids.to(self.device), attn_mask.to(self.device), pad_len

    @torch.inference_mode()
    def generate_token_ids(
        self,
        prompt_token_lists: Sequence[list[int]],
        *,
        max_new_tokens: int = 256,
        fixed_bs: int | None = None,
        bucket_len: int | None = None,
        max_batch_tokens: int | None = None,
        eos_token_ids: Sequence[int] | None = None,
        generate_kwargs: dict[str, Any] | None = None,
        skip_special_tokens: bool = True,
        sort_by_length: bool = False,
    ) -> GenerationBatchOutput:
        """Run greedy deterministic generation with fixed padded batches and chunked prefill."""
        assert_no_fp8_kv_cache(generate_kwargs)
        bs = int(fixed_bs) if fixed_bs is not None else self.fixed_bs
        eff_max_toks = self.max_batch_tokens if max_batch_tokens is None else int(max_batch_tokens)
        if eff_max_toks is not None and eff_max_toks <= 0:
            raise ValueError(f"max_batch_tokens must be positive, got {eff_max_toks}")
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")

        if eos_token_ids is None:
            eos_set = resolve_eos_token_ids(self.model, self.tokenizer)
        else:
            eos_set = {int(x) for x in eos_token_ids}
        eos_tensor = (
            torch.tensor(sorted(eos_set), dtype=torch.long, device=self.device) if eos_set else None
        )
        # Hoist forward-signature & logit-keep inspection once outside batch/decode loops
        cache_kw_name = kv_cache_kwarg_name(self.model)
        logit_kw = last_logit_kwargs(self.model, keep=1)
        has_recurrent_hook = bool(getattr(self.model, "_pt_recurrent_guard_installed", False))
        eos_sync_stride = 4 if max_new_tokens >= 16 else 1

        orig_n = len(prompt_token_lists)
        should_sort = bool(
            sort_by_length
            and (orig_n > bs or (eff_max_toks is not None and orig_n > 1))
        )
        if should_sort:
            order: list[int] | None = sorted(range(orig_n), key=lambda i: (len(prompt_token_lists[i]), i))
            work_prompts: Sequence[list[int]] = [prompt_token_lists[i] for i in order]
        else:
            order = None
            work_prompts = prompt_token_lists

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        all_gen_ids: list[list[int]] = []
        all_texts: list[str] = []
        all_hashes: list[str] = []
        total_prefill = 0
        total_decode = 0
        used_bucket: int | None = bucket_len
        hit_cap_count = 0
        obs_rec_dtypes: set[str] = set()
        obs_rec_upcasts = 0
        hook_tel = getattr(self.model, "_pt_recurrent_telemetry", None)
        if isinstance(hook_tel, dict):
            hook_tel["dtypes"] = set()
            hook_tel["upcasts"] = 0

        with _transient_eval_mode(self.model):
            start = 0
            while start < len(work_prompts):
                eff_bs = bs
                if eff_max_toks is not None:
                    while eff_bs > 1:
                        sub = work_prompts[start : start + eff_bs]
                        sub_max = max(max(1, len(x)) for x in sub)
                        pad_est = int(bucket_len) if bucket_len is not None else self._select_bucket_len(sub_max)
                        if pad_est < sub_max:
                            pad_est = sub_max
                        if eff_bs * pad_est <= eff_max_toks:
                            break
                        eff_bs = max(1, eff_bs // 2)

                chunk = [list(x) for x in work_prompts[start : start + eff_bs]]
                real_n = len(chunk)
                start += real_n
                input_ids, attn_mask, pad_len = self._prepare_fixed_batch(
                    chunk, fixed_bs=eff_bs, target_len=bucket_len
                )
                used_bucket = pad_len
                total_prefill += sum(len(x) for x in chunk)

                # Step-by-step greedy decoding loop using the HF KV cache
                pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=True,
                    **logit_kw,
                )
                past_kv = out.past_key_values
                d_pre, u_pre = enforce_fp32_recurrent_cache(past_kv)
                obs_rec_dtypes.update(d_pre)
                obs_rec_upcasts += u_pre
                next_tok = torch.argmax(out.logits[:, -1, :].float(), dim=-1)  # [eff_bs]
                del out

                finished = torch.zeros(eff_bs, dtype=torch.bool, device=self.device)
                generated = torch.empty((eff_bs, max_new_tokens), dtype=torch.long, device=self.device)
                gen_lens = torch.zeros(eff_bs, dtype=torch.long, device=self.device)

                # Pre-allocate attention mask buffer once per batch
                full_attn = torch.ones((eff_bs, pad_len + max_new_tokens), dtype=torch.long, device=self.device)
                full_attn[:, :pad_len] = attn_mask
                cur_pos = pos_ids[:, -1:]
                actual_steps = 0

                for step in range(max_new_tokens):
                    actual_steps = step + 1
                    generated[:, step] = next_tok
                    gen_lens.add_((~finished).to(torch.long))

                    if eos_tensor is not None:
                        is_eos = (next_tok.unsqueeze(1) == eos_tensor).any(dim=1)
                        finished |= is_eos
                        if (
                            step == 0
                            or (step + 1) % eos_sync_stride == 0
                            or step + 1 >= max_new_tokens
                        ) and bool(finished[:real_n].all().item()):
                            break

                    if step + 1 >= max_new_tokens:
                        break

                    cur_pos = cur_pos + 1
                    out = self.model(
                        input_ids=next_tok.unsqueeze(1),
                        attention_mask=full_attn[:, : pad_len + step + 1],
                        position_ids=cur_pos,
                        use_cache=True,
                        **{cache_kw_name: past_kv},
                    )
                    past_kv = out.past_key_values
                    if not has_recurrent_hook:
                        d_dec, u_dec = enforce_fp32_recurrent_cache(past_kv)
                        obs_rec_dtypes.update(d_dec)
                        obs_rec_upcasts += u_dec
                    next_tok = torch.argmax(out.logits[:, -1, :].float(), dim=-1)
                    del out

                if has_recurrent_hook:
                    d_end, u_end = enforce_fp32_recurrent_cache(past_kv)
                    obs_rec_dtypes.update(d_end)
                    obs_rec_upcasts += u_end

                gen_cpu = generated[:real_n, :actual_steps].detach().cpu().tolist()
                lens_cpu = gen_lens[:real_n].detach().cpu().tolist()
                fin_cpu = finished[:real_n].detach().cpu().tolist()
                hit_cap_count += sum(
                    1 for row_i in range(real_n) if (int(lens_cpu[row_i]) >= max_new_tokens and not bool(fin_cpu[row_i]))
                )
                # Explicitly release large KV caches (>=1536) before entering the next batch's prefill
                del past_kv, input_ids, attn_mask, full_attn, pos_ids, cur_pos, generated, gen_lens, finished, next_tok
                if torch.cuda.is_available() and pad_len >= 1536:
                    torch.cuda.empty_cache()
                for row_i in range(real_n):
                    seq_ids = [int(t) for t in gen_cpu[row_i][: int(lens_cpu[row_i])]]
                    total_decode += len(seq_ids)
                    all_gen_ids.append(seq_ids)
                    all_hashes.append(sha256_token_ids(seq_ids))
                    all_texts.append(
                        self.tokenizer.decode(seq_ids, skip_special_tokens=bool(skip_special_tokens))
                        if hasattr(self.tokenizer, "decode")
                        else " ".join(str(t) for t in seq_ids)
                    )

        if order is not None:
            re_ids: list[list[int]] = [[] for _ in range(orig_n)]
            re_txts: list[str] = ["" for _ in range(orig_n)]
            re_hashes: list[str] = ["" for _ in range(orig_n)]
            for pos, orig_i in enumerate(order):
                re_ids[orig_i] = all_gen_ids[pos]
                re_txts[orig_i] = all_texts[pos]
                re_hashes[orig_i] = all_hashes[pos]
            all_gen_ids, all_texts, all_hashes = re_ids, re_txts, re_hashes

        if isinstance(hook_tel, dict):
            obs_rec_dtypes.update(hook_tel.get("dtypes", ()))
            obs_rec_upcasts += int(hook_tel.get("upcasts", 0))
        if obs_rec_dtypes and any(dt != "torch.float32" for dt in obs_rec_dtypes):
            raise RuntimeError(
                f"Qwen3.5/DeltaNet fp32 recurrent-state invariant violated: observed dtypes={sorted(obs_rec_dtypes)}"
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            peak_gb = float(torch.cuda.max_memory_allocated(self.device)) / float(1024 ** 3)
        else:
            peak_gb = 0.0
        wall = time.perf_counter() - t0

        n_seqs = len(all_gen_ids)
        mean_gen = float(total_decode) / float(n_seqs) if n_seqs > 0 else 0.0
        max_gen = max((len(s) for s in all_gen_ids), default=0)
        cap_rate = float(hit_cap_count) / float(n_seqs) if n_seqs > 0 else 0.0
        rec_dtypes_tuple = tuple(sorted(obs_rec_dtypes))
        self.last_generation_telemetry = {
            "n_sequences": n_seqs,
            "max_new_tokens": int(max_new_tokens),
            "mean_gen_tokens": round(mean_gen, 3),
            "max_gen_tokens": int(max_gen),
            "hit_max_new_tokens_count": int(hit_cap_count),
            "hit_max_new_tokens_rate": round(cap_rate, 6),
            "recurrent_state_dtypes": list(rec_dtypes_tuple),
            "recurrent_state_upcasts": int(obs_rec_upcasts),
            "recurrent_state_fp32_enforced": True,
        }

        prompt_texts = [
            self.tokenizer.decode(seq, skip_special_tokens=False)
            if hasattr(self.tokenizer, "decode")
            else ""
            for seq in prompt_token_lists
        ]
        return GenerationBatchOutput(
            prompts=prompt_texts,
            prompt_token_ids=[list(seq) for seq in prompt_token_lists],
            generated_token_ids=all_gen_ids,
            generated_texts=all_texts,
            token_id_sha256s=all_hashes,
            total_prefill_tokens=total_prefill,
            total_decode_tokens=total_decode,
            wall_seconds=wall,
            fixed_bs=bs,
            q_chunk=self.q_chunk,
            bucket_len=used_bucket,
            peak_vram_gb=round(peak_gb, 4),
            recurrent_state_dtypes=rec_dtypes_tuple,
            recurrent_state_upcasts=int(obs_rec_upcasts),
            hit_max_new_tokens_count=int(hit_cap_count),
            hit_max_new_tokens_rate=round(cap_rate, 6),
            mean_gen_tokens=round(mean_gen, 3),
            max_gen_tokens=int(max_gen),
        )

    def generate_texts(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 256,
        fixed_bs: int | None = None,
        bucket_len: int | None = None,
        max_batch_tokens: int | None = None,
        add_special_tokens: bool = True,
        eos_token_ids: Sequence[int] | None = None,
        skip_special_tokens: bool = True,
        sort_by_length: bool = False,
    ) -> GenerationBatchOutput:
        """Tokenize string prompts deterministically and run fixed-BS chunked generation."""
        bos_tok = getattr(self.tokenizer, "bos_token", None)
        token_lists: list[list[int]] = []
        for p in prompts:
            # Guard against double-BOS when a chat template already prepended `bos_token`
            add_sp = (
                False
                if (add_special_tokens and isinstance(bos_tok, str) and bos_tok and p.startswith(bos_tok))
                else add_special_tokens
            )
            token_lists.append(list(self.tokenizer.encode(p, add_special_tokens=add_sp)))
        res = self.generate_token_ids(
            token_lists,
            max_new_tokens=max_new_tokens,
            fixed_bs=fixed_bs,
            bucket_len=bucket_len,
            max_batch_tokens=max_batch_tokens,
            eos_token_ids=eos_token_ids,
            skip_special_tokens=skip_special_tokens,
            sort_by_length=sort_by_length,
        )
        res.prompts = list(prompts)
        return res

    @torch.inference_mode()
    def next_token_logprobs(
        self,
        prompt_token_lists: Sequence[list[int]],
        candidate_token_ids: Sequence[int],
        *,
        fixed_bs: int | None = None,
        bucket_len: int | None = None,
    ) -> torch.Tensor:
        """Deterministic single-pass `fp32` log-probabilities over `candidate_token_ids`."""
        bs = int(fixed_bs) if fixed_bs is not None else self.fixed_bs
        cand = torch.tensor(list(candidate_token_ids), dtype=torch.long, device=self.device)
        rows: list[torch.Tensor] = []

        with _transient_eval_mode(self.model):
            for start in range(0, len(prompt_token_lists), bs):
                chunk = [list(x) for x in prompt_token_lists[start : start + bs]]
                real_n = len(chunk)
                input_ids, attn_mask, _ = self._prepare_fixed_batch(
                    chunk, fixed_bs=bs, target_len=bucket_len
                )
                pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                    **last_logit_kwargs(self.model, keep=1),
                )
                last_logits = out.logits[:real_n, -1, :].float()
                log_probs = F.log_softmax(last_logits, dim=-1)
                rows.append(log_probs.index_select(dim=-1, index=cand).detach().cpu())
                del out, last_logits, log_probs, input_ids, attn_mask, pos_ids
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return torch.cat(rows, dim=0) if rows else torch.empty((0, len(candidate_token_ids)), dtype=torch.float32)
