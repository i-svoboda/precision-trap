"""Decontaminated FineWeb-Edu Protected-Subspace (U_0 / C_0 / G_0) Calibration Runner.

Constructs reusable `KfacCalibrationCache` files containing:
  - Protected input covariance `C_0` and top-`k0` orthonormal subspace `U_0` via exact Gram
    (`d <= 4096`) and fixed-rank PSD Nyström (`d > 4096`) sketches (`FastDualGramFD`).
  - Normalized residual-stream pre-gate moments (`norm_mean`, `norm_second_metric`).
  - Temperature-calibrated (`T = 3.0`) Factored Softmax GGN-MC output Fisher `G_{0,T}`.

Decontaminates FineWeb-Edu calibration documents strictly against all four capability evaluation
benchmarks (WikiText-2 test, MMLU test + validation, GSM8K test, and IFEval) with zero 13-gram
overlap asserted both pre-pack and post-pack.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from precision_trap.adapter_state import resolve_text_backbone_and_head  # noqa: E402
from precision_trap.deterministic_hf import (  # noqa: E402
    install_deterministic_chunked_attention,
    load_hf_model_and_tokenizer_deterministic,
)
from precision_trap.kfac import (  # noqa: E402
    KFAC_CACHE_SCHEMA_VERSION,
    KfacCalibrationCache,
    LowRankIsotropicMetric,
    ModuleKfacStats,
)
from experiments.common_utils import (  # noqa: E402
    MODEL_SPECS,
    ModelSpec,
    FastDualGramFD,
    atomic_write_json,
    build_tiny_hf_model_and_tokenizer,
    compute_repo_code_sha256,
    configure_deterministic_runtime,
    count_13gram_overlaps,
    extract_word_13grams,
    get_vram_stats_gb,
    iter_target_linears,
    make_generator,
    reset_vram_peak,
    resolve_model_id,
    sha256_file,
    sha256_tensor_int_ids,
    tokenizer_needs_explicit_bos,
    write_sha256sums,
)


# ---------------------------------------------------------------------------
# FineWeb-Edu Zero-Leakage Calibration Dataset (0 Overlapping 13-Grams)
# ---------------------------------------------------------------------------

def load_forbidden_eval_13grams(dry_run: bool = False) -> tuple[set[bytes], dict[str, int]]:
    """Build exact canonical 13-gram digest set across the four held-out capability benchmarks:
      - WikiText-2 test (`Salesforce/wikitext:wikitext-2-raw-v1:test`)
      - MMLU test + validation (`cais/mmlu:all`)
      - GSM8K test (`openai/gsm8k:main:test`)
      - IFEval (`google/IFEval:train`)
    """
    if dry_run:
        synth_eval = [
            "the quick brown fox jumps over the lazy dog in the wikitext test corpus evaluation benchmark",
            "question what is the capital of france answer choice a paris choice b london choice c berlin",
            "janet ducks lay sixteen eggs per day she eats three for breakfast every morning and bakes muffins",
            "write a three hundred word summary of quantum thermodynamics without using the letter e anywhere",
        ]
        grams = extract_word_13grams(synth_eval, n=13)
        return grams, {"dry_run_synthetic_eval_docs": len(synth_eval), "total_unique_13grams": len(grams)}

    from datasets import load_dataset  # type: ignore

    corpus_counts: dict[str, int] = {}
    all_grams: set[bytes] = set()

    # 1. WikiText-2 test
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_texts = [x["text"] for x in wt if x.get("text", "").strip()]
    g_wt = extract_word_13grams(["\n".join(wt_texts)], n=13)
    all_grams |= g_wt
    corpus_counts["wikitext2_test_13grams"] = len(g_wt)

    # 2. MMLU test + validation
    mmlu_texts: list[str] = []
    for sp in ("test", "validation"):
        ds = load_dataset("cais/mmlu", "all", split=sp)
        for row in ds:
            ch = " ".join(row.get("choices", []))
            mmlu_texts.append(f"{row.get('question', '')} {ch}")
    g_mmlu = extract_word_13grams(mmlu_texts, n=13)
    all_grams |= g_mmlu
    corpus_counts["mmlu_test_val_13grams"] = len(g_mmlu)

    # 3. GSM8K test
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_texts = [f"{r.get('question', '')} {r.get('answer', '')}" for r in gsm]
    g_gsm = extract_word_13grams(gsm_texts, n=13)
    all_grams |= g_gsm
    corpus_counts["gsm8k_test_13grams"] = len(g_gsm)

    # 4. IFEval
    ife = load_dataset("google/IFEval", split="train")
    ife_texts = [str(r.get("prompt", "")) for r in ife]
    g_ife = extract_word_13grams(ife_texts, n=13)
    all_grams |= g_ife
    corpus_counts["ifeval_13grams"] = len(g_ife)

    corpus_counts["total_unique_forbidden_13grams"] = len(all_grams)
    return all_grams, corpus_counts


def build_clean_fineweb_edu_sequences(
    tokenizer: Any,
    n_seqs: int,
    seq_len: int,
    forbidden_grams: set[bytes],
    dry_run: bool = False,
    *,
    model_key: Optional[str] = None,
    prepend_bos_token: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Stream FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-10BT`, `train`), reject any doc with
    >= 1 overlapping 13-gram against held-out capability benchmarks, pack into `[n_seqs, seq_len]`
    real token blocks (`attention_mask == 1`), and run an independent post-pack 13-gram assertion.

    Automatically prepends `bos_token_id` at column 0 on Gemma-4 / Ministral-3 tokenizers
    (`bos_token_id` set with `add_bos_token=False`) while packing `seq_len - 1` body tokens.
    """
    use_bos = (
        tokenizer_needs_explicit_bos(tokenizer, model_key=model_key)
        if prepend_bos_token is None
        else bool(prepend_bos_token)
    )
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if use_bos:
        if bos_id is None:
            raise ValueError("prepend_bos_token=True requires tokenizer.bos_token_id to be set.")
        if int(seq_len) < 2:
            raise ValueError(f"seq_len must be >= 2 when prepending <bos>, got {seq_len}")
    pack_len = int(seq_len) - 1 if use_bos else int(seq_len)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2
    target_tokens = n_seqs * pack_len

    docs_scanned = 0
    docs_rejected_13gram = 0
    docs_accepted = 0
    accepted_texts: list[str] = []
    token_buf: list[int] = []

    if dry_run:
        rng = np.random.default_rng(42)
        vocab_words = [
            "thermodynamics", "spectral", "geometry", "manifold", "operator", "calculus",
            "topology", "dynamics", "matrix", "eigenvalue", "entropy", "equilibrium",
            "quantum", "lattice", "algebra", "analysis", "theorem", "proof", "vector",
            "subspace", "projection", "curvature", "gradient", "convexity", "measure",
        ]
        # Inject one contaminated doc (>=100 chars) to verify the 13-gram filter catches and rejects it
        candidate_docs = [
            "Introductory sentence before overlap: the quick brown fox jumps over the lazy dog in the wikitext test corpus evaluation benchmark extra trailing text."
        ]
        for idx in range(max(40, n_seqs * 3)):
            ws = [vocab_words[int(k)] for k in rng.integers(0, len(vocab_words), size=48)]
            candidate_docs.append(f"Document {idx}: " + " ".join(ws) + ".")
        doc_iter = ({"text": d} for d in candidate_docs)
    else:
        from datasets import load_dataset  # type: ignore
        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
        )
        doc_iter = iter(ds)

    for row in doc_iter:
        txt = str(row.get("text", "")).strip()
        if len(txt) < 100:
            continue
        docs_scanned += 1
        if count_13gram_overlaps(txt, forbidden_grams, n=13) > 0:
            docs_rejected_13gram += 1
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if not ids:
            continue
        docs_accepted += 1
        accepted_texts.append(txt)
        token_buf.extend(ids)
        token_buf.append(int(eos_id))
        if len(token_buf) >= target_tokens:
            break

    if len(token_buf) < target_tokens:
        raise RuntimeError(
            f"Insufficient clean FineWeb-Edu tokens: got {len(token_buf)} < required {target_tokens}"
        )

    post_doc_overlaps = sum(count_13gram_overlaps(t, forbidden_grams, n=13) for t in accepted_texts)
    assert post_doc_overlaps == 0, f"Detected {post_doc_overlaps} 13-gram overlaps in accepted docs"

    packed = torch.tensor(token_buf[:target_tokens], dtype=torch.long).view(n_seqs, pack_len)
    if use_bos:
        assert bos_id is not None
        bos_col = torch.full((n_seqs, 1), int(bos_id), dtype=torch.long)
        packed = torch.cat([bos_col, packed], dim=1)
        assert packed.shape == (n_seqs, int(seq_len))
        assert bool((packed[:, 0] == int(bos_id)).all().item())
    mask = torch.ones_like(packed, dtype=torch.long)

    post_pack_overlaps = 0
    for i in range(n_seqs):
        dec = tokenizer.decode(packed[i].tolist(), skip_special_tokens=True)
        post_pack_overlaps += count_13gram_overlaps(dec, forbidden_grams, n=13)
    assert post_pack_overlaps == 0, f"Detected {post_pack_overlaps} 13-gram overlaps after packing"

    audit = {
        "source": "dry_run_synthetic" if dry_run else "HuggingFaceFW/fineweb-edu:sample-10BT:train",
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "bos_prepended": bool(use_bos),
        "bos_token_id": (int(bos_id) if (use_bos and bos_id is not None) else None),
        "total_real_tokens": int(mask.sum().item()),
        "docs_scanned": docs_scanned,
        "docs_rejected_13gram": docs_rejected_13gram,
        "docs_accepted": docs_accepted,
        "post_doc_13gram_overlaps": post_doc_overlaps,
        "post_pack_13gram_overlaps": post_pack_overlaps,
        "calib_tokens_sha256": sha256_tensor_int_ids(packed),
        "zero_13gram_overlap_asserted": True,
    }
    return packed, mask, audit


# ---------------------------------------------------------------------------
# Streaming C_0, U_0, Pre-Gate Moments & Factored Softmax GGN-MC G_0 (T=3.0)
# ---------------------------------------------------------------------------

def _input_group_key(module_name: str) -> str:
    """Share identical input-space statistics across projections reading the same tensor:
      - q_proj, k_proj, v_proj -> <layer>.attn_in
      - o_proj                 -> <layer>.o_in
      - in_proj_qkv, in_proj_z -> <layer>.deltanet_in
      - out_proj               -> <layer>.deltanet_out
      - gate_proj, up_proj     -> <layer>.mlp_in
      - down_proj              -> <layer>.down_in
    """
    parts = module_name.split(".")
    leaf = parts[-1]
    prefix = ".".join(parts[:-2]) if len(parts) >= 3 else ".".join(parts[:-1])
    if leaf in ("q_proj", "k_proj", "v_proj"):
        return f"{prefix}.attn_in"
    if leaf == "o_proj":
        return f"{prefix}.o_in"
    if leaf in ("in_proj_qkv", "in_proj_z"):
        return f"{prefix}.deltanet_in"
    if leaf == "out_proj":
        return f"{prefix}.deltanet_out"
    if leaf in ("gate_proj", "up_proj"):
        return f"{prefix}.mlp_in"
    if leaf == "down_proj":
        return f"{prefix}.down_in"
    return module_name


def _get_rms_eps(model: nn.Module) -> float:
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "get_text_config"):
        try:
            cfg = cfg.get_text_config()
        except Exception:
            pass
    elif cfg is not None and hasattr(cfg, "text_config") and cfg.text_config is not None:
        cfg = cfg.text_config
    return float(getattr(cfg, "rms_norm_eps", 1e-6))


@torch.inference_mode()
def collect_c0_u0_and_gate_moments(
    model: nn.Module,
    calib_ids: torch.Tensor,
    calib_mask: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
    q_chunk: int = 256,
    m_c: int = 128,
    m_norm: int = 32,
    damp_c: float = 1e-3,
) -> dict[str, Any]:
    """Forward-only streaming masked (`attention_mask == 1`) covariance C_0 and RMSNorm pre-gate
    moments (mu_bar_0, norm_second_metric), using `deterministic_chunked(q_chunk)`.
    """
    t0 = time.perf_counter()
    reset_vram_peak()
    install_deterministic_chunked_attention(model, q_chunk=q_chunk)
    rms_eps = _get_rms_eps(model)
    linears = iter_target_linears(model)

    group_to_rep: dict[str, tuple[str, nn.Linear]] = {}
    module_to_group: dict[str, str] = {}
    for name, mod in linears:
        gkey = _input_group_key(name)
        module_to_group[name] = gkey
        if gkey not in group_to_rep:
            group_to_rep[gkey] = (name, mod)

    sketch_dev = (
        "cuda"
        if (device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory >= 20 * 1024 ** 3)
        else "cpu"
    )
    c_sketches: dict[str, FastDualGramFD] = {}
    bar_sum: dict[str, torch.Tensor] = {}
    bar_sketches: dict[str, FastDualGramFD] = {}
    bar_count: dict[str, int] = {}

    for gkey, (_, mod) in group_to_rep.items():
        d_in = int(mod.in_features)
        c_sketches[gkey] = FastDualGramFD(dim=d_in, sketch_rank=min(m_c, d_in), device=sketch_dev)
        bar_sum[gkey] = torch.zeros((d_in,), dtype=torch.float64, device=sketch_dev)
        bar_sketches[gkey] = FastDualGramFD(dim=d_in, sketch_rank=min(m_norm, d_in), device=sketch_dev)
        bar_count[gkey] = 0

    active_mask_holder: list[Optional[torch.Tensor]] = [None]
    handles: list[Any] = []

    def _make_pre_hook(gk: str):
        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            x = inp[0]
            cm = active_mask_holder[0]
            if cm is not None:
                flat_m = cm.reshape(-1).bool()
                xf = x.reshape(-1, x.shape[-1])[flat_m]
            else:
                xf = x.reshape(-1, x.shape[-1])
            if xf.numel() == 0:
                return
            xf32 = xf.detach().float()
            c_sketches[gk].update(xf32)
            # RMSNorm normalized residual stream moments
            xbar = xf32 * torch.rsqrt((xf32 * xf32).mean(dim=-1, keepdim=True) + rms_eps)
            bar_sum[gk].add_(xbar.to(device=sketch_dev, dtype=torch.float64).sum(dim=0))
            bar_count[gk] += int(xbar.shape[0])
            bar_sketches[gk].update(xbar)
        return _hook

    for gkey, (_, mod) in group_to_rep.items():
        handles.append(mod.register_forward_pre_hook(_make_pre_hook(gkey)))

    n_seqs = int(calib_ids.shape[0])
    backbone, _, _ = resolve_text_backbone_and_head(model)
    try:
        for start in range(0, n_seqs, batch_size):
            end = min(start + batch_size, n_seqs)
            b_ids = calib_ids[start:end].to(device)
            b_mask = calib_mask[start:end].to(device)
            pos = (b_mask.long().cumsum(-1) - 1).clamp(min=0)
            active_mask_holder[0] = b_mask
            _ = backbone(input_ids=b_ids, attention_mask=b_mask, position_ids=pos, use_cache=False)
            if (start // batch_size) % 32 == 0 or end == n_seqs:
                print(
                    f"  [C0/U0] seqs {end}/{n_seqs} ({time.perf_counter() - t0:.1f}s, "
                    f"vram_max={get_vram_stats_gb()['max_allocated_gb']:.2f}GB)",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()
        active_mask_holder[0] = None

    group_metrics: dict[str, dict[str, Any]] = {}
    max_orth_err = 0.0
    energy_fracs: list[float] = []
    for gkey in sorted(group_to_rep.keys()):
        if bar_count[gkey] <= 0:
            raise RuntimeError(f"Dead input group {gkey!r} saw 0 calibration tokens (check text_backbone routing).")
        c_met, c_diag = c_sketches[gkey].finalize_metric(damp=damp_c)
        assert c_diag["u0_orth_err"] < 1e-3, f"U0 orthogonality failed on {gkey}: {c_diag['u0_orth_err']}"
        max_orth_err = max(max_orth_err, c_diag["u0_orth_err"])
        energy_fracs.append(c_diag["u0_captured_energy_frac"])

        cnt = max(1, bar_count[gkey])
        mu_bar = (bar_sum[gkey] / float(cnt)).to(dtype=torch.float32, device="cpu")
        norm_sec_met, _ = bar_sketches[gkey].finalize_metric(damp=1e-8)

        group_metrics[gkey] = {
            "C_metric": c_met,
            "norm_mean": mu_bar,
            "norm_second_metric": norm_sec_met,
            "c_diag": c_diag,
        }

    c_sketches.clear()
    bar_sketches.clear()
    bar_sum.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "group_metrics": group_metrics,
        "module_to_group": module_to_group,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram": get_vram_stats_gb(),
        "max_u0_orth_err": round(max_orth_err, 8),
        "mean_u0_captured_energy_frac": round(float(np.mean(energy_fracs)), 5),
        "n_input_groups": len(group_metrics),
        "n_target_modules": len(module_to_group),
    }


def collect_g0_ggnmc_t3(
    model: nn.Module,
    calib_ids: torch.Tensor,
    calib_mask: torch.Tensor,
    device: torch.device,
    temperature: float = 3.0,
    n_g0_seqs: int = 256,
    g0_seq_len: int = 512,
    m_g: int = 32,
    damp_g: float = 1e-4,
    q_chunk: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """Zero-label temperature-calibrated output pullback Fisher G_{0,T} at T=3.0 via
    Factored Softmax GGN-MC, finalized into `LowRankIsotropicMetric` per module.

    All model weights stay frozen (`requires_grad=False`), gradient checkpointing is enabled
    transiently, vocab softmax is chunked across sequence positions, and only the embedding
    output requires grad.
    """
    t0 = time.perf_counter()
    reset_vram_peak()
    install_deterministic_chunked_attention(model, q_chunk=q_chunk)
    linears = iter_target_linears(model)
    n_use = min(int(n_g0_seqs), int(calib_ids.shape[0]))
    seq_use = min(int(g0_seq_len), int(calib_ids.shape[1]))

    for p in model.parameters():
        p.requires_grad_(False)

    was_gc = (
        bool(model.is_activation_checkpointing)
        if hasattr(model, "is_activation_checkpointing")
        else bool(getattr(model, "is_gradient_checkpointing", False))
    )
    if not was_gc:
        if hasattr(model, "activation_checkpointing_enable"):
            try:
                model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.activation_checkpointing_enable()
        elif hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()

    g_sketch_dev = (
        "cuda"
        if (device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory >= 70 * 1024 ** 3)
        else "cpu"
    )
    g_sketches: dict[str, FastDualGramFD] = {
        name: FastDualGramFD(dim=int(mod.out_features), sketch_rank=min(m_g, int(mod.out_features)), device=g_sketch_dev)
        for name, mod in linears
    }

    active_mask_holder: list[Optional[torch.Tensor]] = [None]
    handles: list[Any] = []
    embed_mod = model.get_input_embeddings()
    handles.append(
        embed_mod.register_forward_hook(
            lambda _m, _i, out: out.detach().requires_grad_(True) if isinstance(out, torch.Tensor) else out
        )
    )

    def _make_bwd_hook(mod_name: str):
        def _bwd_hook(_mod: nn.Module, _grad_in: Any, grad_out: tuple[Optional[torch.Tensor], ...]) -> None:
            go = grad_out[0]
            if go is None:
                return
            cm = active_mask_holder[0]
            if cm is not None:
                flat_m = cm.reshape(-1).bool()
                gf = go.detach().reshape(-1, go.shape[-1])[flat_m]
            else:
                gf = go.detach().reshape(-1, go.shape[-1])
            if gf.numel() > 0:
                g_sketches[mod_name].update(gf.float())
        return _bwd_hook

    for name, mod in linears:
        handles.append(mod.register_full_backward_hook(_make_bwd_hook(name)))

    rng = make_generator(seed + 777, device=device)
    prev_use_cache = getattr(model.config, "use_cache", True)
    text_cfg = getattr(model.config, "text_config", None)
    prev_text_use_cache = getattr(text_cfg, "use_cache", True) if text_cfg is not None else None
    model.config.use_cache = False
    if text_cfg is not None:
        text_cfg.use_cache = False
    was_training = model.training
    # HF GradientCheckpointingLayer only checkpoints when model.training is True
    model.train()
    inv_t = 1.0 / max(1e-4, float(temperature))

    try:
        for i in range(n_use):
            b_ids = calib_ids[i : i + 1, :seq_use].to(device)
            b_mask = calib_mask[i : i + 1, :seq_use].to(device)
            active_mask_holder[0] = b_mask

            out = model(input_ids=b_ids, attention_mask=b_mask, use_cache=False)
            logits = out.logits  # [1, seq_use, V]

            with torch.no_grad():
                B_sz, L_sz, V_sz = logits.shape
                v = torch.zeros((B_sz, L_sz, V_sz), dtype=logits.dtype, device=device)
                for s0 in range(0, L_sz, 128):
                    s1 = min(L_sz, s0 + 128)
                    z_blk = logits[:, s0:s1, :].detach().float() * inv_t
                    p_blk = F.softmax(z_blk, dim=-1)
                    sp_blk = torch.sqrt(p_blk.clamp(min=0.0))
                    u_blk = (torch.randint(0, 2, p_blk.shape, generator=rng, device=device, dtype=torch.int8) * 2 - 1).float()
                    su = sp_blk * u_blk
                    v_blk = (su - p_blk * su.sum(dim=-1, keepdim=True)) * inv_t
                    v_blk = v_blk * b_mask[:, s0:s1].unsqueeze(-1).float()
                    v[:, s0:s1, :] = v_blk.to(dtype=logits.dtype)

            logits.backward(gradient=v)
            del out, logits, v

            if (i + 1) % 32 == 0 or (i + 1) == n_use:
                print(
                    f"  [G0 GGN-MC T={temperature}] seqs {i + 1}/{n_use} ({time.perf_counter() - t0:.1f}s, "
                    f"vram_max={get_vram_stats_gb()['max_allocated_gb']:.2f}GB)",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()
        active_mask_holder[0] = None
        model.train(was_training)
        model.config.use_cache = prev_use_cache
        if text_cfg is not None and prev_text_use_cache is not None:
            text_cfg.use_cache = prev_text_use_cache
        if not was_gc:
            if hasattr(model, "activation_checkpointing_disable"):
                model.activation_checkpointing_disable()
            elif hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()

    g0_metrics: dict[str, LowRankIsotropicMetric] = {}
    traces: list[float] = []
    for name, _ in linears:
        g_met, g_diag = g_sketches[name].finalize_metric(damp=damp_g)
        g0_metrics[name] = g_met
        traces.append(g_diag["trace"])

    g_sketches.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "g0_metrics": g0_metrics,
        "temperature": float(temperature),
        "n_g0_seqs": n_use,
        "g0_seq_len": seq_use,
        "total_g0_tokens": int(calib_mask[:n_use, :seq_use].sum().item()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram": get_vram_stats_gb(),
        "mean_trace_G": round(float(np.mean(traces)), 8),
        "min_trace_G": round(float(np.min(traces)), 8),
    }


# ---------------------------------------------------------------------------
# Model Loader & Main Entry Point
# ---------------------------------------------------------------------------

def load_real_or_tiny_model(spec: ModelSpec, device: torch.device, dry_run: bool, q_chunk: int = 256):
    """Load a full HF checkpoint in deterministic bf16 mode, or a tiny CPU model for `--dry-run`."""
    if dry_run:
        arch = spec.arch if spec.arch in ("qwen2", "llama") else "qwen2"
        model, tok = build_tiny_hf_model_and_tokenizer(arch=arch, seed=42)
        model = model.to(device)
        install_deterministic_chunked_attention(model, q_chunk=min(q_chunk, 32))
        meta = {
            "tag": spec.tag,
            "requested_model_id": spec.primary_id,
            "resolved_model_id": f"tiny_dry_run_{arch}",
            "used_fallback": False,
            "hf_commit_sha": "dry_run_synthetic",
            "hf_token_present": False,
            "probe_note": "dry_run",
        }
        return model, tok, meta

    meta = resolve_model_id(spec)
    repo_id = meta["resolved_model_id"]
    print(f"[LOAD] Loading {repo_id} (sha={meta.get('hf_commit_sha')}, fallback={meta['used_fallback']})...", flush=True)

    model, tok = load_hf_model_and_tokenizer_deterministic(
        repo_id,
        torch_dtype=torch.bfloat16,
        device_map=None,
        q_chunk=q_chunk,
        dequantize_fp8_to_bf16=True,
    )
    model.to(device)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model.eval()
    return model, tok, meta


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build decontaminated FineWeb-Edu protected-subspace (U_0/C_0/G_0) calibration caches."
    )
    ap.add_argument("--models", type=str, default="qwen7b,llama8b,qwen35_9b", help="Comma-separated model tags")
    ap.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--q-chunk", type=int, default=256)
    ap.add_argument("--n-calib-seqs", type=int, default=2048)
    ap.add_argument("--calib-seq-len", type=int, default=1024)
    ap.add_argument("--calib-batch-size", type=int, default=4)
    ap.add_argument("--m-c", type=int, default=128)
    ap.add_argument("--k0", type=int, default=128)
    ap.add_argument("--m-norm", type=int, default=32)
    ap.add_argument("--g0-temperature", type=float, default=3.0)
    ap.add_argument("--n-g0-seqs", type=int, default=256)
    ap.add_argument("--g0-seq-len", type=int, default=512)
    ap.add_argument("--m-g", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true", help="Fast CPU dry-run on tiny HF Qwen2/Llama configs")
    ap.add_argument("--resume", action="store_true", help="Skip already-completed model calibration caches")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    calib_dir = out_dir / "calib_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        args.n_calib_seqs = min(args.n_calib_seqs, 12)
        args.calib_seq_len = min(args.calib_seq_len, 128)
        args.calib_batch_size = min(args.calib_batch_size, 4)
        args.m_c = min(args.m_c, 32)
        args.k0 = min(args.k0, 16)
        args.m_norm = min(args.m_norm, 16)
        args.n_g0_seqs = min(args.n_g0_seqs, 6)
        args.g0_seq_len = min(args.g0_seq_len, 64)
        args.m_g = min(args.m_g, 16)
        args.q_chunk = min(args.q_chunk, 32)

    runtime_info = configure_deterministic_runtime(seed=args.seed, q_chunk=args.q_chunk)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.dry_run) else "cpu")
    print(f"[RUNTIME] {json.dumps(runtime_info)}", flush=True)

    model_tags = [m.strip() for m in args.models.split(",") if m.strip()]
    for tag in model_tags:
        if tag not in MODEL_SPECS:
            raise ValueError(f"Unknown model tag '{tag}'. Valid: {list(MODEL_SPECS.keys())}")

    print("[13-GRAM] Building held-out capability eval forbidden 13-gram index...", flush=True)
    t_13 = time.perf_counter()
    forbidden_grams, forbidden_stats = load_forbidden_eval_13grams(dry_run=args.dry_run)
    print(
        f"[13-GRAM] Built {len(forbidden_grams):,} forbidden 13-grams in {time.perf_counter() - t_13:.1f}s: {forbidden_stats}",
        flush=True,
    )

    code_sha = compute_repo_code_sha256()
    summary: dict[str, Any] = {
        "code_sha256": code_sha,
        "runtime": runtime_info,
        "forbidden_13gram_stats": forbidden_stats,
        "models": {},
    }

    for tag in model_tags:
        spec = MODEL_SPECS[tag]
        cache_pt = calib_dir / f"calib_cache_{tag}_T{args.g0_temperature:.1f}.pt"
        manifest_json = calib_dir / f"calib_manifest_{tag}.json"

        if args.resume and cache_pt.exists() and manifest_json.exists():
            print(f"[RESUME] Skipping {tag} (calibration cache already exists)", flush=True)
            summary["models"][tag] = {
                "calib_manifest": str(manifest_json),
                "resumed": True,
            }
            continue

        model, tokenizer, model_meta = load_real_or_tiny_model(
            spec, device=device, dry_run=args.dry_run, q_chunk=args.q_chunk
        )
        model_rec: dict[str, Any] = {"model_meta": model_meta}

        try:
            print(
                f"\n=== [{tag}] Building Zero-Leakage FineWeb-Edu KfacCalibrationCache (T={args.g0_temperature}) ===",
                flush=True,
            )
            calib_ids, calib_mask, audit_13g = build_clean_fineweb_edu_sequences(
                tokenizer=tokenizer,
                n_seqs=args.n_calib_seqs,
                seq_len=args.calib_seq_len,
                forbidden_grams=forbidden_grams,
                dry_run=args.dry_run,
                model_key=spec.tag,
            )
            print(
                f"[13-GRAM PASS {tag}] scanned={audit_13g['docs_scanned']} rejected={audit_13g['docs_rejected_13gram']} "
                f"accepted={audit_13g['docs_accepted']} post_pack_overlaps={audit_13g['post_pack_13gram_overlaps']}",
                flush=True,
            )

            c0_res = collect_c0_u0_and_gate_moments(
                model=model,
                calib_ids=calib_ids,
                calib_mask=calib_mask,
                device=device,
                batch_size=args.calib_batch_size,
                q_chunk=args.q_chunk,
                m_c=args.m_c,
                m_norm=args.m_norm,
            )
            print(
                f"[C0/U0 DONE {tag}] groups={c0_res['n_input_groups']} max_orth_err={c0_res['max_u0_orth_err']:.2e} "
                f"mean_U0_energy={c0_res['mean_u0_captured_energy_frac']:.4f} elapsed={c0_res['elapsed_sec']}s",
                flush=True,
            )

            g0_res = collect_g0_ggnmc_t3(
                model=model,
                calib_ids=calib_ids,
                calib_mask=calib_mask,
                device=device,
                temperature=args.g0_temperature,
                n_g0_seqs=args.n_g0_seqs,
                g0_seq_len=args.g0_seq_len,
                m_g=args.m_g,
                q_chunk=args.q_chunk,
                seed=args.seed,
            )
            print(
                f"[G0 DONE {tag}] modules={len(g0_res['g0_metrics'])} T={args.g0_temperature} "
                f"mean_trG={g0_res['mean_trace_G']:.4e} elapsed={g0_res['elapsed_sec']}s",
                flush=True,
            )

            linears = iter_target_linears(model)
            mod_to_grp = c0_res["module_to_group"]
            grp_mets = c0_res["group_metrics"]
            g0_mets = g0_res["g0_metrics"]
            mod_stats: dict[str, ModuleKfacStats] = {}
            for name, mod in linears:
                gk = mod_to_grp[name]
                gm = grp_mets[gk]
                mod_stats[name] = ModuleKfacStats(
                    name=name,
                    d_in=int(mod.in_features),
                    d_out=int(mod.out_features),
                    C_metric=gm["C_metric"],
                    G_metric=g0_mets[name],
                    norm_mean=gm["norm_mean"],
                    norm_second_metric=gm["norm_second_metric"],
                )

            kfac_cache = KfacCalibrationCache(
                modules=mod_stats,
                metadata={
                    "code_sha256": code_sha,
                    "model_meta": model_meta,
                    "runtime": runtime_info,
                    "audit_13gram": audit_13g,
                    "forbidden_13gram_stats": forbidden_stats,
                    "fisher_temp": float(args.g0_temperature),
                    "m_C": int(args.m_c),
                    "k0": int(args.k0),
                    "m_G": int(args.m_g),
                    "m_norm": int(args.m_norm),
                    "n_calib_seqs": int(args.n_calib_seqs),
                    "calib_seq_len": int(args.calib_seq_len),
                    "n_g0_seqs": int(g0_res["n_g0_seqs"]),
                    "g0_seq_len": int(g0_res["g0_seq_len"]),
                    "total_valid_tokens": int(audit_13g["total_real_tokens"]),
                    "total_g0_tokens": int(g0_res["total_g0_tokens"]),
                    "mean_trace_G": g0_res["mean_trace_G"],
                    "min_trace_G": g0_res["min_trace_G"],
                    "module_to_input_group": mod_to_grp,
                },
            )
            kfac_cache.save_atomic(cache_pt)
            pt_sha = sha256_file(cache_pt)
            pt_mb = round(cache_pt.stat().st_size / (1024 ** 2), 2)

            # Immediate round-trip verification via `KfacCalibrationCache.load`
            reloaded = KfacCalibrationCache.load(cache_pt, device="cpu")
            assert len(reloaded.modules) == len(linears)
            first_mod_name = linears[0][0]
            u0_check = reloaded.get_u0_subspace(
                first_mod_name, k0=min(args.k0, reloaded.modules[first_mod_name].C_metric.rank)
            )
            assert u0_check.ndim == 2 and u0_check.shape[0] == linears[0][1].in_features
            del reloaded

            manifest = {
                "format_version": KFAC_CACHE_SCHEMA_VERSION,
                "code_sha256": code_sha,
                "model_meta": model_meta,
                "cache_file": cache_pt.name,
                "cache_size_mb": pt_mb,
                "cache_sha256": pt_sha,
                "audit_13gram": audit_13g,
                "forbidden_13gram_stats": forbidden_stats,
                "c0_summary": {
                    "n_input_groups": c0_res["n_input_groups"],
                    "n_target_modules": c0_res["n_target_modules"],
                    "m_c": args.m_c,
                    "k0": args.k0,
                    "m_norm": args.m_norm,
                    "max_u0_orth_err": c0_res["max_u0_orth_err"],
                    "mean_u0_captured_energy_frac": c0_res["mean_u0_captured_energy_frac"],
                    "elapsed_sec": c0_res["elapsed_sec"],
                    "peak_vram": c0_res["peak_vram"],
                },
                "g0_summary": {
                    "temperature": g0_res["temperature"],
                    "m_g": args.m_g,
                    "n_g0_seqs": g0_res["n_g0_seqs"],
                    "g0_seq_len": g0_res["g0_seq_len"],
                    "total_g0_tokens": g0_res["total_g0_tokens"],
                    "mean_trace_G": g0_res["mean_trace_G"],
                    "min_trace_G": g0_res["min_trace_G"],
                    "elapsed_sec": g0_res["elapsed_sec"],
                    "peak_vram": g0_res["peak_vram"],
                },
            }
            m_sha = atomic_write_json(manifest_json, manifest)
            model_rec["calib_cache_sha256"] = pt_sha
            model_rec["calib_cache_mb"] = pt_mb
            model_rec["calib_manifest_sha256"] = m_sha
            print(f"[SAVED] {cache_pt} ({pt_mb} MB, sha256={pt_sha[:12]})", flush=True)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        summary["models"][tag] = model_rec

    summary_path = calib_dir / "subspace_calibration_summary.json"
    atomic_write_json(summary_path, summary)
    write_sha256sums(calib_dir)
    print(f"[DONE] Subspace calibration complete -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
