"""Weight-vs-activation precision isolation, long-horizon bf16 folding, and Dolly-15k continual LoRA runner.

Runs four experiments on pretrained HuggingFace LLMs with decontaminated FineWeb-Edu `U_0` caches:
  1. Base 2x2 weight-vs-activation precision isolation (`W in {bf16, fp16}` x `Act in {bf16, fp32}`
     with `allow_tf32=False`) separating activation-rounding drift from weight-grid casts.
  2. `UnfoldedBankLinear` serving overhead benchmark (VRAM, prefill `BS=1/8 L=1024`, and
     64-token KV-cached decode across `r in {0, 16, 32, 64, 128}` and gated banks).
  3. Long-horizon continual null-space folding (`K in {1, 10, 50, 100, 250, 500}` at `tau_7=15.0`
     across five regimes: unfolded fp32 bank, folded bf16 RTN, folded bf16 Fair Cast SR,
     periodic-10 fp32-acc -> bf16 RTN, and periodic-10 fp32-acc -> bf16 SR, plus `Act_fp32`
     isolation at `K=10` and `K=100`).
  4. Eight-task continual null-space LoRA on `databricks/databricks-dolly-15k` (zero 13-gram
     overlap with MMLU-1000 and WikiText-2; 8 tasks x 25 AdamW steps = 200 steps; frozen
     orthonormal `A_t in U_0^perp` with trainable `B_t`), comparing unfolded fp32 banks against
     per-step RTN, per-step SR, and task-boundary SR on task validation NLL and held-out
     MMLU-1000 / WikiText-2 metrics.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from precision_trap.bank_adapter import (  # noqa: E402
    BankAdapterController,
    _tensor_sha256,
    attach_unfolded_bank_adapters,
    fold_bf16_faircast_sr,
    fold_bf16_rtn,
)
from precision_trap.kfac import KfacCalibrationCache  # noqa: E402
from precision_trap.adapter_state import (  # noqa: E402
    AdapterBankState,
    apply_final_logit_softcapping,
    resolve_text_backbone_and_head,
)
from experiments.common_utils import (  # noqa: E402
    MODEL_SPECS,
    ModelSpec,
    atomic_write_json,
    compute_repo_code_sha256,
    configure_deterministic_runtime,
    count_13gram_overlaps,
    extract_word_13grams,
    get_vram_stats_gb,
    iter_target_linears,
    make_generator,
    reset_vram_peak,
    safe_ratio,
    tokenizer_needs_explicit_bos,
    write_sha256sums,
)
from experiments.calibrate_subspaces import load_real_or_tiny_model  # noqa: E402
from experiments.eval_utils import (  # noqa: E402
    _ExactFp16LinearForwardContext,
    _restore_dtype_and_weights,
    backup_base_weights_cpu,
    compute_mmlu_kl_metrics,
    eval_mmlu_logits,
    eval_wikitext2_ppl,
    load_mmlu_1000_stratified,
    load_wikitext2_test_blocks,
)

DOLLY_CATEGORIES: tuple[str, ...] = (
    "brainstorming",
    "classification",
    "closed_qa",
    "creative_writing",
    "general_qa",
    "information_extraction",
    "open_qa",
    "summarization",
)


# ---------------------------------------------------------------------------
# Strict IEEE FP32 Forward Context (Exact Text Backbone + LM Head Cast)
# ---------------------------------------------------------------------------

def _hash_non_target_weights(model: nn.Module) -> dict[str, str]:
    """Cryptographic fingerprint of embed_tokens and lm_head to verify lossless bf16<->fp32 round-trip."""
    out: dict[str, str] = {}
    backbone, lm_head, _ = resolve_text_backbone_and_head(model)
    if backbone is not None and hasattr(backbone, "embed_tokens") and hasattr(backbone.embed_tokens, "weight"):
        out["embed_tokens"] = _tensor_sha256(backbone.embed_tokens.weight)
    if lm_head is not None and hasattr(lm_head, "weight"):
        out["lm_head"] = _tensor_sha256(lm_head.weight)
    return out


def _assert_non_target_weights_unchanged(model: nn.Module, expected: dict[str, str]) -> None:
    cur = _hash_non_target_weights(model)
    for k, exp in expected.items():
        if cur.get(k) != exp:
            raise AssertionError(f"Non-target weight {k!r} drifted during dtype round-trip ({exp[:12]} vs {cur.get(k)})")


@contextmanager
def _strict_fp32_text_execution(
    model: nn.Module,
) -> Iterator[None]:
    """Cast non-fp32 (bf16/fp16) floating-point parameters and buffers in the text backbone
    and lm_head losslessly to IEEE fp32 (`allow_tf32=False`), leaving native fp32 tensors
    (`inv_freq`, `A_log`, `dt_bias`) untouched, and restore original dtypes on exit.
    """
    backbone, lm_head, _ = resolve_text_backbone_and_head(model)
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    patched_fla: list[tuple[Any, str, Any]] = []
    casted_params: list[tuple[nn.Parameter, torch.dtype]] = []
    casted_bufs: list[tuple[nn.Module, str, torch.dtype]] = []
    seen_param_ids: set[int] = set()
    patched_forwards: list[tuple[nn.Module, Any]] = []
    moved_visual: list[tuple[nn.Module, torch.device]] = []

    embed_mod = getattr(backbone, "embed_tokens", None) if backbone is not None else None
    skip_param_ids: set[int] = set()
    if isinstance(embed_mod, nn.Module):
        for p in embed_mod.parameters():
            skip_param_ids.add(id(p))
    if isinstance(lm_head, nn.Module):
        for p in lm_head.parameters():
            skip_param_ids.add(id(p))

    target_roots: list[nn.Module] = []
    if backbone is not None:
        target_roots.append(backbone)
    else:
        target_roots.append(model)

    try:
        # Offload unused vision towers (e.g. Qwen3.5 visual encoder) to CPU during strict fp32 text eval
        inner = getattr(model, "model", None)
        for vis_attr in ("visual", "vision_tower", "vision_model", "multi_modal_projector"):
            for owner in (model, inner):
                vis_m = getattr(owner, vis_attr, None) if owner is not None else None
                if isinstance(vis_m, nn.Module):
                    try:
                        v_dev = next(vis_m.parameters()).device
                        if v_dev.type == "cuda":
                            vis_m.to("cpu")
                            moved_visual.append((vis_m, v_dev))
                    except StopIteration:
                        pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for mod_name, mod_obj in list(sys.modules.items()):
            if mod_name.endswith("modeling_qwen3_5") and mod_obj is not None:
                for fn_attr, fb_attr in (
                    ("chunk_gated_delta_rule", "torch_chunk_gated_delta_rule"),
                    ("fused_recurrent_gated_delta_rule", "torch_recurrent_gated_delta_rule"),
                ):
                    if hasattr(mod_obj, fn_attr) and hasattr(mod_obj, fb_attr):
                        orig = getattr(mod_obj, fn_attr)
                        fb = getattr(mod_obj, fb_attr)
                        if orig is not fb:
                            patched_fla.append((mod_obj, fn_attr, orig))
                            setattr(mod_obj, fn_attr, fb)

        # Keep embed_tokens and lm_head stored in bf16 (saves ~4 GB on 248K-vocab models)
        # while executing their outputs and matmuls in IEEE fp32.
        if isinstance(embed_mod, nn.Module):
            orig_emb_fwd = embed_mod.forward
            patched_forwards.append((embed_mod, orig_emb_fwd))
            embed_mod.forward = (lambda _f: lambda *a, **kw: _f(*a, **kw).float())(orig_emb_fwd)  # type: ignore[method-assign]
        if isinstance(lm_head, nn.Linear):
            orig_head_fwd = lm_head.forward
            patched_forwards.append((lm_head, orig_head_fwd))

            def _make_chunked_fp32_head(head_m: nn.Linear):
                def _chunked_head_fwd(x: torch.Tensor) -> torch.Tensor:
                    xf = x.float()
                    w = head_m.weight
                    b = head_m.bias
                    v_tot = int(w.shape[0])
                    v_chunk = 32768
                    if v_tot <= v_chunk:
                        return F.linear(xf, w.float(), None if b is None else b.float())
                    parts: list[torch.Tensor] = []
                    for v0 in range(0, v_tot, v_chunk):
                        v1 = min(v_tot, v0 + v_chunk)
                        bc = None if b is None else b[v0:v1].float()
                        parts.append(F.linear(xf, w[v0:v1].float(), bc))
                    return torch.cat(parts, dim=-1)
                return _chunked_head_fwd

            lm_head.forward = _make_chunked_fp32_head(lm_head)  # type: ignore[method-assign]

        for root in target_roots:
            for p in root.parameters():
                if id(p) in seen_param_ids or id(p) in skip_param_ids:
                    continue
                seen_param_ids.add(id(p))
                if p.is_floating_point() and p.dtype != torch.float32:
                    casted_params.append((p, p.dtype))
                    p.data = p.data.to(torch.float32)
                    if torch.cuda.is_available() and (len(casted_params) % 32 == 0):
                        torch.cuda.empty_cache()
            for m in root.modules():
                for b_name, buf in list(m._buffers.items()):
                    if buf is not None and buf.is_floating_point() and buf.dtype != torch.float32:
                        casted_bufs.append((m, b_name, buf.dtype))
                        m._buffers[b_name] = buf.to(torch.float32)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            print(
                f"  [ActFp32] Casted {len(casted_params)} params + {len(casted_bufs)} bufs "
                f"(visual_offloaded={len(moved_visual)}, allocated={alloc_gb:.2f}GB)",
                flush=True,
            )
        yield
    finally:
        for mod_obj, attr, orig in patched_fla:
            setattr(mod_obj, attr, orig)
        for mod_m, orig_f in patched_forwards:
            mod_m.forward = orig_f  # type: ignore[method-assign]
        for p, orig_dt in casted_params:
            p.data = p.data.to(orig_dt)
        for m, b_name, orig_dt in casted_bufs:
            cur_b = m._buffers.get(b_name)
            if cur_b is not None:
                m._buffers[b_name] = cur_b.to(orig_dt)
        for vis_m, orig_dev in moved_visual:
            vis_m.to(orig_dev)
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Base 2x2 Controlled Weight-vs-Activation Precision Isolation
# ---------------------------------------------------------------------------

def run_base_precision_isolation(
    model: nn.Module,
    controller: BankAdapterController,
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    fp16_wrap_targets: list[tuple[str, nn.Module]],
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
    eval_bs_bf16: int,
    eval_bs_fp32: int,
    device: torch.device,
    non_target_hashes: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Evaluate the 2x2 factorial precision matrix on frozen base weights.

      Cell 1: W=bf16_exact (upcast losslessly to fp32), Act=fp32 (IEEE fp32 reference)
      Cell 2: W=bf16_exact,                             Act=bf16 (activation/kernel rounding isolation)
      Cell 3: W=fp16_exact (rounded to fp16 -> fp32),   Act=fp32 (weight-grid precision isolation)
      Cell 4: W=fp16_exact,                             Act=bf16 (combined cross-check)

    Returns `(summary_dict, base_bf16_wt2, base_bf16_mmlu, ref_fp32_mmlu)`.
    """
    print("\n--- [BASE-2x2] Controlled Weight-vs-Activation Precision Isolation ---", flush=True)
    res: dict[str, Any] = {"cells": {}, "pairwise_kl": {}}

    # Cell 2: W=bf16, Act=bf16 (standard bf16 base)
    t0 = time.perf_counter()
    reset_vram_peak()
    with controller.base_only():
        wt2_b_b = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
        mmlu_b_b = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
    vram_b_b = get_vram_stats_gb()
    res["cells"]["Wbf16_ActBf16"] = {
        "wikitext2_ppl": wt2_b_b["ppl"],
        "wikitext2_mean_nll": wt2_b_b["mean_nll"],
        "mmlu_acc": mmlu_b_b["acc"],
        "mmlu_n_correct": mmlu_b_b["n_correct"],
        "vram": vram_b_b,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  [Cell Wbf16_ActBf16] WT2 PPL={wt2_b_b['ppl']:.4f} | MMLU Acc={mmlu_b_b['acc']:.4f} | "
        f"vram={vram_b_b['max_allocated_gb']:.2f}GB ({res['cells']['Wbf16_ActBf16']['elapsed_sec']}s)",
        flush=True,
    )

    # Cell 4: W=fp16, Act=bf16 (exact 10-bit weight grid under bf16 activations)
    t0 = time.perf_counter()
    for name, mod in linears:
        mod.weight.data = backup_cpu[name].to(device=mod.weight.device, dtype=torch.float16)
    try:
        with controller.base_only(), _ExactFp16LinearForwardContext(fp16_wrap_targets):
            wt2_h_b = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
            mmlu_h_b = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
    finally:
        _restore_dtype_and_weights(linears, backup_cpu)
    res["cells"]["Wfp16_ActBf16"] = {
        "wikitext2_ppl": wt2_h_b["ppl"],
        "wikitext2_mean_nll": wt2_h_b["mean_nll"],
        "mmlu_acc": mmlu_h_b["acc"],
        "mmlu_n_correct": mmlu_h_b["n_correct"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  [Cell Wfp16_ActBf16] WT2 PPL={wt2_h_b['ppl']:.4f} | MMLU Acc={mmlu_h_b['acc']:.4f} "
        f"({res['cells']['Wfp16_ActBf16']['elapsed_sec']}s)",
        flush=True,
    )

    # Cell 1: W=bf16_exact_in_fp32, Act=fp32 (IEEE fp32 reference)
    # Cell 3: W=fp16_exact_in_fp32, Act=fp32 (weight-grid isolation)
    t0 = time.perf_counter()
    reset_vram_peak()
    with controller.base_only(), _strict_fp32_text_execution(model):
        wt2_b_f = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_fp32, device=device)
        mmlu_b_f = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
        vram_b_f = get_vram_stats_gb()
        res["cells"]["Wbf16_ActFp32"] = {
            "wikitext2_ppl": wt2_b_f["ppl"],
            "wikitext2_mean_nll": wt2_b_f["mean_nll"],
            "mmlu_acc": mmlu_b_f["acc"],
            "mmlu_n_correct": mmlu_b_f["n_correct"],
            "vram": vram_b_f,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        print(
            f"  [Cell Wbf16_ActFp32] WT2 PPL={wt2_b_f['ppl']:.4f} | MMLU Acc={mmlu_b_f['acc']:.4f} | "
            f"vram={vram_b_f['max_allocated_gb']:.2f}GB ({res['cells']['Wbf16_ActFp32']['elapsed_sec']}s)",
            flush=True,
        )

        # Apply fp16 rounding to linear weights while keeping activations and norms in fp32.
        # If every bf16 linear weight is bit-identical in fp16 (max_abs_diff == 0.0),
        # reuse the identical fp32 forward pass and record the verification result.
        t1 = time.perf_counter()
        max_fp16_abs_diff = 0.0
        for name, _ in linears:
            w_orig_f = backup_cpu[name].float()
            w_fp16_f = backup_cpu[name].to(torch.float16).float()
            d_max = float((w_orig_f - w_fp16_f).abs().max().item())
            if d_max > max_fp16_abs_diff:
                max_fp16_abs_diff = d_max
        if max_fp16_abs_diff == 0.0:
            wt2_h_f = wt2_b_f
            mmlu_h_f = mmlu_b_f
            res["cells"]["Wfp16_ActFp32"] = {
                "wikitext2_ppl": wt2_h_f["ppl"],
                "wikitext2_mean_nll": wt2_h_f["mean_nll"],
                "mmlu_acc": mmlu_h_f["acc"],
                "mmlu_n_correct": mmlu_h_f["n_correct"],
                "max_abs_weight_diff_vs_Wbf16": 0.0,
                "bit_identical_to_Wbf16_verified": True,
                "elapsed_sec": round(time.perf_counter() - t1, 2),
            }
            print(
                f"  [Cell Wfp16_ActFp32] bit-identical to Wbf16 (max_abs_diff=0.0 across {len(linears)} linears) -> "
                f"WT2 PPL={wt2_h_f['ppl']:.4f} | MMLU Acc={mmlu_h_f['acc']:.4f} ({res['cells']['Wfp16_ActFp32']['elapsed_sec']}s)",
                flush=True,
            )
        else:
            for name, mod in linears:
                mod.weight.data = backup_cpu[name].to(device=mod.weight.device, dtype=torch.float16).to(torch.float32)
            wt2_h_f = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_fp32, device=device)
            mmlu_h_f = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
            res["cells"]["Wfp16_ActFp32"] = {
                "wikitext2_ppl": wt2_h_f["ppl"],
                "wikitext2_mean_nll": wt2_h_f["mean_nll"],
                "mmlu_acc": mmlu_h_f["acc"],
                "mmlu_n_correct": mmlu_h_f["n_correct"],
                "max_abs_weight_diff_vs_Wbf16": max_fp16_abs_diff,
                "bit_identical_to_Wbf16_verified": False,
                "elapsed_sec": round(time.perf_counter() - t1, 2),
            }
            print(
                f"  [Cell Wfp16_ActFp32] WT2 PPL={wt2_h_f['ppl']:.4f} | MMLU Acc={mmlu_h_f['acc']:.4f} "
                f"(max_w_diff={max_fp16_abs_diff:.3e}, {res['cells']['Wfp16_ActFp32']['elapsed_sec']}s)",
                flush=True,
            )

    _restore_dtype_and_weights(linears, backup_cpu)
    controller.assert_base_weights_unmodified()
    _assert_non_target_weights_unchanged(model, non_target_hashes)

    # Exact pairwise KL decompositions (strip huge per-item arrays in summary JSON)
    def _strip(kl_d: dict[str, Any]) -> dict[str, Any]:
        d = {k: v for k, v in kl_d.items() if not k.endswith("_per_item")}
        skew, _ = safe_ratio(float(d["kl_4way_mean"]), float(d["kl_4way_median"]), eps=1e-12)
        d["kl_4way_skew_mean_over_median"] = None if skew is None else round(skew, 2)
        return d

    # Activation-rounding floor: identical bf16 weights, Act=fp32 vs Act=bf16
    res["pairwise_kl"]["pure_activation_floor_ActFp32_vs_ActBf16"] = _strip(
        compute_mmlu_kl_metrics(mmlu_b_f, mmlu_b_b)
    )
    # Weight-grid delta: identical fp32 activations, W=bf16 vs W=fp16
    res["pairwise_kl"]["pure_weight_grid_Wbf16_vs_Wfp16_in_ActFp32"] = _strip(
        compute_mmlu_kl_metrics(mmlu_b_f, mmlu_h_f)
    )
    # Legacy combined reference: W=bf16+Act=bf16 vs W=fp16+Act=bf16
    res["pairwise_kl"]["combined_Wbf16ActBf16_vs_Wfp16ActBf16"] = _strip(
        compute_mmlu_kl_metrics(mmlu_b_b, mmlu_h_b)
    )
    # Activation floor on fp16 weights: W=fp16+Act=fp32 vs W=fp16+Act=bf16
    res["pairwise_kl"]["activation_floor_on_Wfp16_ActFp32_vs_ActBf16"] = _strip(
        compute_mmlu_kl_metrics(mmlu_h_f, mmlu_h_b)
    )

    act_kl = res["pairwise_kl"]["pure_activation_floor_ActFp32_vs_ActBf16"]["kl_vocab_mean"]
    wgt_kl = res["pairwise_kl"]["pure_weight_grid_Wbf16_vs_Wfp16_in_ActFp32"]["kl_vocab_mean"]
    cmb_kl = res["pairwise_kl"]["combined_Wbf16ActBf16_vs_Wfp16ActBf16"]["kl_vocab_mean"]
    print(
        f"  [Decomposition] Pure Activation Floor KLv={act_kl:.6f} | "
        f"Pure Weight-Grid (fp16 vs bf16) KLv={wgt_kl:.6f} | Combined (bf16 vs fp16 in bf16-act) KLv={cmb_kl:.6f}",
        flush=True,
    )
    return res, wt2_b_b, mmlu_b_b, mmlu_b_f


# ---------------------------------------------------------------------------
# UnfoldedBankLinear VRAM and Prefill/Decode Latency Benchmark
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_systems_overhead_benchmark(
    model: nn.Module,
    controller: BankAdapterController,
    wt2_blocks: torch.Tensor,
    pad_id: int,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure VRAM and prefill / KV-cached decode latency overhead of `UnfoldedBankLinear`
    across bank ranks `r in {0 (base), 16, 32, 64, 128}` and a gated residual bank.
    """
    print("\n--- [SYSTEMS] Unfolded fp32 Bank Overhead (VRAM, Prefill, Decode) ---", flush=True)
    backbone, lm_head, _ = resolve_text_backbone_and_head(model)
    base_weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    base_weight_mb = base_weight_bytes / (1024.0 ** 2)

    # WikiText-2 prompt tokens
    prompt_bs1_l1024 = wt2_blocks[:1, :1024].to(device)
    prompt_bs8_l1024 = wt2_blocks[:8, :1024].to(device)
    prompt_decode_256 = wt2_blocks[:1, :256].to(device)

    configs: list[dict[str, Any]] = [
        {"name": "base_bf16", "enabled": False, "bank_rank": 0, "active_rank": 0, "mode": "off"},
        {"name": "unfolded_fp32_bank_r16", "enabled": True, "bank_rank": 16, "active_rank": 0, "mode": "static"},
        {"name": "unfolded_fp32_bank_r32", "enabled": True, "bank_rank": 32, "active_rank": 0, "mode": "static"},
        {"name": "unfolded_fp32_bank_r64", "enabled": True, "bank_rank": 64, "active_rank": 0, "mode": "static"},
        {"name": "unfolded_fp32_bank_r128", "enabled": True, "bank_rank": 128, "active_rank": 0, "mode": "static"},
        {"name": "gated_bank16_act16", "enabled": True, "bank_rank": 16, "active_rank": 16, "mode": "gated"},
    ]

    def _make_bench_bank(bank_r: int, act_r: int, mode: str) -> Optional[AdapterBankState]:
        if bank_r == 0 and act_r == 0:
            return None
        r_init = max(2, act_r) if act_r > 0 else 2
        bank = controller.init_bank(
            rank=r_init,
            mode="gated" if mode == "gated" else "static",
            init_gate_logit=1.0,
            scale_mult=2.0,
            min_rank=2,
            allowed_ranks=tuple(sorted({0, 2, 4, 8, 16, 32, 64, 128, r_init})),
            seed=seed,
            device=device,
        )
        rng = make_generator(seed + 777 + bank_r * 13 + act_r, device=device)
        for sp in controller.specs:
            st = bank.modules[sp.name]
            if act_r == 0:
                st.rank = 0
                st.A = torch.zeros(0, sp.d_in, dtype=torch.float32, device=device)
                st.B = torch.zeros(sp.d_out, 0, dtype=torch.float32, device=device)
            else:
                st.B.data.normal_(0.0, 1e-3, generator=rng)
                if mode == "gated":
                    st.w_route.data.normal_(0.0, 1e-2, generator=rng)
            if bank_r > 0:
                st.bank_A = torch.randn(bank_r, sp.d_in, generator=rng, dtype=torch.float32, device=device) * (1.0 / math.sqrt(sp.d_in))
                st.bank_B = torch.randn(sp.d_out, bank_r, generator=rng, dtype=torch.float32, device=device) * 1e-3
                st.bank_scales = torch.ones(bank_r, dtype=torch.float32, device=device)
            st.invalidate_zero_cache()
        return bank

    def _time_prefill(inp: torch.Tensor, n_warm: int = 4, n_runs: int = 16) -> tuple[float, float, float]:
        mask = torch.ones_like(inp, dtype=torch.long)
        pos = torch.arange(inp.shape[1], dtype=torch.long, device=device).unsqueeze(0).expand(inp.shape[0], -1)
        for _ in range(n_warm):
            if backbone is not None:
                _ = backbone(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False)
            else:
                _ = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False)
        reset_vram_peak()
        times_ms: list[float] = []
        for _ in range(n_runs):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            if backbone is not None:
                _ = backbone(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False)
            else:
                _ = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False)
            ev1.record()
            torch.cuda.synchronize()
            times_ms.append(float(ev0.elapsed_time(ev1)))
        peak_gb = get_vram_stats_gb()["max_allocated_gb"]
        arr = np.array(times_ms, dtype=np.float64)
        return float(np.median(arr)), float(np.percentile(arr, 75) - np.percentile(arr, 25)), peak_gb

    def _time_decode(inp: torch.Tensor, gen_toks: int = 64, n_warm: int = 1, n_runs: int = 5) -> tuple[float, float]:
        mask = torch.ones_like(inp, dtype=torch.long)
        for _ in range(n_warm):
            _ = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=gen_toks,
                min_new_tokens=gen_toks,
                do_sample=False,
                use_cache=True,
                pad_token_id=int(pad_id),
            )
        times_ms_per_tok: list[float] = []
        for _ in range(n_runs):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            _ = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=gen_toks,
                min_new_tokens=gen_toks,
                do_sample=False,
                use_cache=True,
                pad_token_id=int(pad_id),
            )
            ev1.record()
            torch.cuda.synchronize()
            times_ms_per_tok.append(float(ev0.elapsed_time(ev1)) / float(gen_toks))
        arr = np.array(times_ms_per_tok, dtype=np.float64)
        return float(np.median(arr)), float(np.percentile(arr, 75) - np.percentile(arr, 25))

    rows: dict[str, Any] = {}
    base_p1 = base_p8 = base_dec = 1.0
    for cfg in configs:
        bank = _make_bench_bank(cfg["bank_rank"], cfg["active_rank"], cfg["mode"])
        adapter_params = 0
        adapter_bytes = 0
        if bank is not None:
            for st in bank.modules.values():
                for t in (st.A, st.B, st.bank_A, st.bank_B, st.bank_scales):
                    adapter_params += int(t.numel())
                    adapter_bytes += int(t.numel() * t.element_size())
                if st.mode == "gated" and st.rank > 0:
                    adapter_params += int(st.w_route.numel() + st.b_gate.numel())
                    adapter_bytes += int((st.w_route.numel() + st.b_gate.numel()) * 4)

        with controller.using_bank(bank, enabled=cfg["enabled"]):
            p1_med, p1_iqr, p1_vram = _time_prefill(prompt_bs1_l1024)
            p8_med, p8_iqr, p8_vram = _time_prefill(prompt_bs8_l1024)
            dec_med, dec_iqr = _time_decode(prompt_decode_256, gen_toks=64)

        if cfg["name"] == "base_bf16":
            base_p1, base_p8, base_dec = p1_med, p8_med, dec_med

        row = {
            "bank_rank": cfg["bank_rank"],
            "active_rank": cfg["active_rank"],
            "mode": cfg["mode"],
            "adapter_params": adapter_params,
            "adapter_vram_mb": round(adapter_bytes / (1024.0 ** 2), 2),
            "adapter_vram_pct_of_base": round(100.0 * (adapter_bytes / max(1, base_weight_bytes)), 3),
            "prefill_bs1_l1024_ms": round(p1_med, 3),
            "prefill_bs1_iqr_ms": round(p1_iqr, 3),
            "prefill_bs1_overhead_pct": round(100.0 * (p1_med / base_p1 - 1.0), 2),
            "prefill_bs1_peak_vram_gb": round(p1_vram, 3),
            "prefill_bs8_l1024_ms": round(p8_med, 3),
            "prefill_bs8_iqr_ms": round(p8_iqr, 3),
            "prefill_bs8_overhead_pct": round(100.0 * (p8_med / base_p8 - 1.0), 2),
            "prefill_bs8_peak_vram_gb": round(p8_vram, 3),
            "decode_bs1_64tok_ms_per_tok": round(dec_med, 3),
            "decode_bs1_iqr_ms_per_tok": round(dec_iqr, 3),
            "decode_bs1_overhead_pct": round(100.0 * (dec_med / base_dec - 1.0), 2),
        }
        rows[cfg["name"]] = row
        print(
            f"  [SYS {cfg['name']:26s}] adpt={row['adapter_vram_mb']:6.1f}MB ({row['adapter_vram_pct_of_base']:5.2f}%) | "
            f"PF(1)={p1_med:6.1f}ms ({row['prefill_bs1_overhead_pct']:+5.1f}%) | "
            f"PF(8)={p8_med:6.1f}ms ({row['prefill_bs8_overhead_pct']:+5.1f}%) | "
            f"DEC={dec_med:5.2f}ms/tok ({row['decode_bs1_overhead_pct']:+5.1f}%)",
            flush=True,
        )
        del bank
        torch.cuda.empty_cache()

    return {
        "base_weight_vram_mb": round(base_weight_mb, 2),
        "configs": rows,
    }


# ---------------------------------------------------------------------------
# Long-Horizon Continual Null-Space Folding and Act_fp32 Isolation (K=10, 100)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_nullspace_pool(
    linears: list[tuple[str, nn.Linear]],
    calib_cache: KfacCalibrationCache,
    pool_rank: int = 256,
    k0: int = 128,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build a rank-`pool_rank` orthonormal null-space pool `Q_null in R^{pool_rank x d_in}`
    orthogonal to FineWeb-Edu `U_0` (`||Q_null U_0||_F < 1e-4`) per linear layer.

    Each continual step `k` draws a random orthonormal `16 x pool_rank` mixing matrix `M_k`
    and Gaussian `B_k` so `A_k = M_k @ Q_null` spans independent null directions across
    `K=500` steps while keeping `sum_{k<=K} B_k A_k = (sum B_k M_k) Q_null` exact on
    `UnfoldedBankLinear`.
    """
    rng = make_generator(seed + 31337, device="cpu")
    pool: dict[str, dict[str, Any]] = {}
    max_orth_err = 0.0
    max_u0_leak = 0.0

    for name, mod in linears:
        U0 = calib_cache.get_u0_subspace(name, k0=k0).float().cpu()
        d_out, d_in = int(mod.out_features), int(mod.in_features)
        r_pool = min(pool_rank, max(16, d_in - int(U0.shape[1]) - 16), d_out)
        raw = torch.randn(d_in, r_pool, generator=rng, dtype=torch.float32)
        for _ in range(2):
            raw = raw - U0 @ (U0.T @ raw)
        Q, _ = torch.linalg.qr(raw, mode="reduced")
        Q_null = Q.T.contiguous()  # [r_pool, d_in]
        u0_leak = float(torch.linalg.norm(Q_null @ U0).item())
        orth_err = float(torch.linalg.norm(Q_null @ Q_null.T - torch.eye(r_pool)).item())
        assert u0_leak < 1e-4, f"Null pool U_0 leak failed on {name}: {u0_leak}"
        max_u0_leak = max(max_u0_leak, u0_leak)
        max_orth_err = max(max_orth_err, orth_err)

        w_f = mod.weight.detach().float()
        sigma_w = float(torch.sqrt((w_f * w_f).mean()).item())
        pool[name] = {
            "Q_null": Q_null,  # CPU fp32
            "r_pool": r_pool,
            "d_out": d_out,
            "d_in": d_in,
            "k0": int(U0.shape[1]),
            "sigma_w": sigma_w,
        }

    meta = {
        "n_modules": len(pool),
        "pool_rank": pool_rank,
        "k0": k0,
        "max_Q_U0_fro": float(f"{max_u0_leak:.3e}"),
        "max_Q_orth_err": float(f"{max_orth_err:.3e}"),
    }
    return pool, meta


@torch.no_grad()
def _generate_step_bk_mk(
    d_out: int,
    d_in: int,
    r_pool: int,
    step_rank: int,
    sigma_w: float,
    tau7: float,
    step_seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate rank-`step_rank` step factors `(B_k [d_out, r], M_k [r, r_pool])` on `device`.

    - `M_k` has orthonormal rows so `A_k = M_k @ Q_null` has orthonormal rows in `U_0^perp`.
    - `B_k` is Gaussian scaled so entrywise `RMS(B_k @ A_k) == 2^{-7} * sigma_w / tau7`.
    """
    r_use = min(step_rank, r_pool)
    g_cpu = make_generator(step_seed, device="cpu")
    m_raw = torch.randn(r_pool, r_use, generator=g_cpu, dtype=torch.float32)
    q_m, _ = torch.linalg.qr(m_raw, mode="reduced")
    M_k = q_m.T.to(device=device, dtype=torch.float32)  # [r_use, r_pool], orthonormal rows
    g_dev = make_generator(step_seed + 17, device=device)
    B_raw = torch.randn(d_out, r_use, generator=g_dev, dtype=torch.float32, device=device)
    fro_sq = float((B_raw * B_raw).sum().item())
    rms_now = math.sqrt(fro_sq / float(d_out * d_in))
    sigma_d = (2.0 ** (-7)) * sigma_w / float(tau7)
    B_k = B_raw * (sigma_d / max(rms_now, 1e-30))
    return B_k, M_k


def run_long_horizon_folding(
    model: nn.Module,
    controller: BankAdapterController,
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    calib_cache: KfacCalibrationCache,
    pool: dict[str, dict[str, Any]],
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
    base_wt2: dict[str, Any],
    base_mmlu: dict[str, Any],
    ref_fp32_mmlu: dict[str, Any],
    horizons: tuple[int, ...],
    tau7: float,
    step_rank: int,
    periodic_m: int,
    k0: int,
    eval_bs_bf16: int,
    eval_bs_fp32: int,
    device: torch.device,
    seed: int,
    ckpt_path: Path,
    state: dict[str, Any],
    non_target_hashes: dict[str, str],
) -> dict[str, Any]:
    """Evaluate 5 continual-folding regimes incrementally across `K in horizons` (default 1..500)
    on a shared deterministic null-space update stream, plus `Act_fp32` isolation at `K=10` and `K=100`.
    """
    print(f"\n--- [HORIZON] Long-Horizon Continual Folding (horizons={horizons}, tau7={tau7}, M={periodic_m}) ---", flush=True)
    p1a = state.setdefault(
        "pillar_1a_long_horizon",
        {
            "horizons": list(horizons),
            "tau7": float(tau7),
            "step_rank": int(step_rank),
            "periodic_m": int(periodic_m),
            "regimes": {},
            "act_fp32_isolation_at_K": {},
        },
    )

    regimes = (
        "unfolded_fp32_bank",
        "folded_bf16_rtn",
        "folded_bf16_faircast_sr",
        f"periodic{periodic_m}_fp32_acc_bf16_rtn",
        f"periodic{periodic_m}_fp32_acc_bf16_sr",
    )
    probe_set = set(name for i, (name, _) in enumerate(linears) if i % max(1, len(linears) // 16) == 0)
    u0_probes_gpu: dict[str, torch.Tensor] = {
        name: calib_cache.get_u0_subspace(name, k0=k0).to(device=device, dtype=torch.float32)
        for name in probe_set
    }
    iso_k_targets = tuple(k for k in (10, 100) if k in horizons)

    # Cache unfolded MMLU logits per horizon K so folded regimes can compute KL_vs_unfolded.
    unfolded_mmlu_cache: dict[int, dict[str, Any]] = {}

    for reg_name in regimes:
        reg_store = p1a["regimes"].setdefault(reg_name, {})
        all_done = all(str(k) in reg_store for k in horizons)
        need_iso = (
            reg_name in ("unfolded_fp32_bank", "folded_bf16_faircast_sr")
            and any(f"{reg_name}_K{k}" not in p1a["act_fp32_isolation_at_K"] for k in iso_k_targets)
        )
        if all_done and not need_iso:
            print(f"  [RESUME] Skipping completed regime {reg_name}", flush=True)
            continue

        print(f"\n  [REGIME] {reg_name}", flush=True)
        _restore_dtype_and_weights(linears, backup_cpu)
        controller.assert_base_weights_unmodified()

        # Maintain running cumulative BM_true[name] on CPU for weight-level alpha/cos/null-leak.
        bm_true_cpu: dict[str, torch.Tensor] = {
            name: torch.zeros((pool[name]["d_out"], pool[name]["r_pool"]), dtype=torch.float32)
            for name, _ in linears
        }
        bm_chunk_cpu: dict[str, torch.Tensor] = {
            name: torch.zeros((pool[name]["d_out"], pool[name]["r_pool"]), dtype=torch.float32)
            for name, _ in linears
        }

        # Construct one AdapterBankState for unfolded_fp32_bank and periodic un-flushed buffers.
        unf_bank: Optional[AdapterBankState] = None
        if reg_name == "unfolded_fp32_bank" or reg_name.startswith(f"periodic{periodic_m}_"):
            unf_bank = controller.init_bank(
                rank=2,
                mode="static",
                init_gate_logit=2.0,
                scale_mult=2.0,
                min_rank=2,
                allowed_ranks=(0, 2, 16, 256),
                seed=seed,
                device=device,
            )
            for name, _ in linears:
                st = unf_bank.modules[name]
                st.rank = 0
                st.A = torch.zeros(0, pool[name]["d_in"], dtype=torch.float32, device=device)
                st.B = torch.zeros(pool[name]["d_out"], 0, dtype=torch.float32, device=device)
                st.bank_A = pool[name]["Q_null"].to(device=device, dtype=torch.float32)
                st.bank_B = torch.zeros(pool[name]["d_out"], pool[name]["r_pool"], dtype=torch.float32, device=device)
                st.bank_scales = torch.ones(pool[name]["r_pool"], dtype=torch.float32, device=device)
                st.invalidate_zero_cache()

        k_prev = 0
        sr_rngs: dict[str, torch.Generator] = {
            name: make_generator(seed + 90001 + m_i * 1009, device=device)
            for m_i, (name, _) in enumerate(linears)
        }

        for k_next in horizons:
            t_k = time.perf_counter()
            sum_dw_true_sq = 0.0
            sum_dw_eff_sq = 0.0
            sum_dot = 0.0
            sum_u0_leak_sq = 0.0
            sum_iso_u0_sq = 0.0
            zero_fracs: list[float] = []

            for m_i, (name, mod) in enumerate(linears):
                pm = pool[name]
                Q_gpu = pm["Q_null"].to(device=device, dtype=torch.float32)
                bm_acc = bm_true_cpu[name].to(device=device, dtype=torch.float32)
                bm_chk = bm_chunk_cpu[name].to(device=device, dtype=torch.float32)
                w_cur = mod.weight.data  # bf16 on GPU

                for step_k in range(k_prev + 1, k_next + 1):
                    s_seed = seed + step_k * 100003 + m_i * 97
                    B_k, M_k = _generate_step_bk_mk(
                        pm["d_out"], pm["d_in"], pm["r_pool"], step_rank, pm["sigma_w"], tau7, s_seed, device
                    )
                    bm_acc.addmm_(B_k, M_k)

                    if reg_name == "unfolded_fp32_bank":
                        pass  # Accumulated in fp32 bm_acc and loaded into bank_B after the loop.
                    elif reg_name == "folded_bf16_rtn":
                        dW_step = B_k @ (M_k @ Q_gpu)
                        w_cur, _ = fold_bf16_rtn(w_cur, dW_step)
                        del dW_step
                    elif reg_name == "folded_bf16_faircast_sr":
                        dW_step = B_k @ (M_k @ Q_gpu)
                        w_cur, _ = fold_bf16_faircast_sr(w_cur, dW_step, rng=sr_rngs[name])
                        del dW_step
                    elif reg_name.startswith(f"periodic{periodic_m}_"):
                        bm_chk.addmm_(B_k, M_k)
                        if step_k % periodic_m == 0:
                            dW_chunk = bm_chk @ Q_gpu
                            if reg_name.endswith("_rtn"):
                                w_cur, _ = fold_bf16_rtn(w_cur, dW_chunk)
                            else:
                                w_cur, _ = fold_bf16_faircast_sr(w_cur, dW_chunk, rng=sr_rngs[name])
                            bm_chk.zero_()
                            del dW_chunk
                    del B_k, M_k

                bm_true_cpu[name] = bm_acc.cpu()
                bm_chunk_cpu[name] = bm_chk.cpu()

                if reg_name == "unfolded_fp32_bank":
                    assert unf_bank is not None
                    unf_bank.modules[name].bank_B.copy_(bm_acc)
                    unf_bank.modules[name].invalidate_zero_cache()
                else:
                    mod.weight.data = w_cur
                    if reg_name.startswith(f"periodic{periodic_m}_") and unf_bank is not None:
                        unf_bank.modules[name].bank_B.copy_(bm_chk)
                        unf_bank.modules[name].invalidate_zero_cache()

                # Weight-level probe diagnostics on stratified 16-layer subset
                if name in u0_probes_gpu:
                    U0_g = u0_probes_gpu[name]
                    dW_true = bm_acc @ Q_gpu
                    dw_t_sq = float((dW_true * dW_true).sum().item())
                    iso_fac = float(U0_g.shape[1]) / float(pm["d_in"])
                    sum_dw_true_sq += dw_t_sq
                    sum_iso_u0_sq += iso_fac * dw_t_sq

                    if reg_name == "unfolded_fp32_bank":
                        # Unfolded bank fp32 null-space drift: ||(bm_acc @ Q_gpu) @ U0||_F^2
                        u0_l = float(((bm_acc @ (Q_gpu @ U0_g)) ** 2).sum().item())
                        sum_u0_leak_sq += u0_l
                        sum_dw_eff_sq += dw_t_sq
                        sum_dot += dw_t_sq
                        zero_fracs.append(0.0)
                    else:
                        w0_g = backup_cpu[name].to(device=device, dtype=torch.float32)
                        dW_eff = mod.weight.data.float() - w0_g
                        # If periodic regime has buffered un-flushed steps (K=1 < M), record folded W.
                        sum_dw_eff_sq += float((dW_eff * dW_eff).sum().item())
                        sum_dot += float((dW_eff * dW_true).sum().item())
                        sum_u0_leak_sq += float(((dW_eff @ U0_g) ** 2).sum().item())
                        zero_fracs.append(float(((dW_eff == 0.0) & (dW_true.abs() > 0.0)).float().mean().item()))
                        del w0_g, dW_eff
                    del dW_true

                del Q_gpu, bm_acc, bm_chk

            k_prev = k_next

            # Evaluate end-to-end MMLU-1000 and WikiText-2 at checkpoint K (bf16 activations)
            if reg_name == "unfolded_fp32_bank":
                assert unf_bank is not None
                controller.assert_base_weights_unmodified()
                with controller.using_bank(unf_bank, enabled=True):
                    wt2_k = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
                    mmlu_k = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
                controller.assert_base_weights_unmodified()
                unfolded_mmlu_cache[k_next] = mmlu_k
            elif reg_name.startswith(f"periodic{periodic_m}_") and (k_next % periodic_m != 0):
                assert unf_bank is not None
                with controller.using_bank(unf_bank, enabled=True):
                    wt2_k = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
                    mmlu_k = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
            else:
                with controller.base_only():
                    wt2_k = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
                    mmlu_k = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)

            kl_base = compute_mmlu_kl_metrics(base_mmlu, mmlu_k)
            kl_unf = (
                compute_mmlu_kl_metrics(unfolded_mmlu_cache[k_next], mmlu_k)
                if k_next in unfolded_mmlu_cache
                else None
            )

            alpha_k, _ = safe_ratio(sum_dot, sum_dw_true_sq, eps=1e-30)
            cos_k, _ = safe_ratio(sum_dot, math.sqrt(max(sum_dw_eff_sq * sum_dw_true_sq, 0.0)), eps=1e-30)
            D_raw_k, _ = safe_ratio(sum_u0_leak_sq, sum_iso_u0_sq, eps=1e-30)
            u0_over_true_k, _ = safe_ratio(sum_u0_leak_sq, sum_dw_true_sq, eps=1e-30)

            rec = {
                "K": int(k_next),
                "regime": reg_name,
                "weight_probe_true_fro_sq": float(f"{sum_dw_true_sq:.4e}"),
                "weight_probe_eff_fro_sq": float(f"{sum_dw_eff_sq:.4e}"),
                "weight_probe_u0_leak_sq": float(f"{sum_u0_leak_sq:.4e}"),
                "weight_probe_D_raw": None if D_raw_k is None else round(D_raw_k, 6),
                "weight_probe_u0_over_true": None if u0_over_true_k is None else float(f"{u0_over_true_k:.3e}"),
                "weight_probe_alpha": None if alpha_k is None else round(alpha_k, 6),
                "weight_probe_cos": None if cos_k is None else round(cos_k, 6),
                "weight_probe_zero_frac": round(float(np.mean(zero_fracs)) if zero_fracs else 0.0, 6),
                "wikitext2_ppl": wt2_k["ppl"],
                "wikitext2_delta_ppl_vs_base": round(wt2_k["ppl"] - base_wt2["ppl"], 6),
                "wikitext2_delta_nll_vs_base": round(wt2_k["mean_nll"] - base_wt2["mean_nll"], 7),
                "mmlu_acc": mmlu_k["acc"],
                "mmlu_delta_acc_vs_base": kl_base["delta_acc"],
                "mmlu_kl_4way_vs_base": kl_base["kl_4way_mean"],
                "mmlu_kl_vocab_vs_base": kl_base["kl_vocab_mean"],
                "mmlu_kl_vocab_vs_unfolded": None if kl_unf is None else kl_unf["kl_vocab_mean"],
                "elapsed_sec": round(time.perf_counter() - t_k, 2),
            }
            reg_store[str(k_next)] = rec
            print(
                f"    [HORIZON {reg_name:28s} K={k_next:3d}] alpha={rec['weight_probe_alpha']} D_raw={rec['weight_probe_D_raw']} | "
                f"MMLU Acc={rec['mmlu_acc']:.4f} ({rec['mmlu_delta_acc_vs_base']:+.4f}) KLv={rec['mmlu_kl_vocab_vs_base']:.6f} | "
                f"WT2 dPPL={rec['wikitext2_delta_ppl_vs_base']:+.5f} ({rec['elapsed_sec']}s)",
                flush=True,
            )

            # Act_fp32 isolation at K=10 and K=100 under IEEE fp32 activations (no bf16 activation noise).
            if reg_name in ("unfolded_fp32_bank", "folded_bf16_faircast_sr") and k_next in iso_k_targets:
                iso_key = f"{reg_name}_K{k_next}"
                t_iso = time.perf_counter()
                if reg_name == "unfolded_fp32_bank":
                    assert unf_bank is not None
                    with _strict_fp32_text_execution(model):
                        with controller.using_bank(unf_bank, enabled=True):
                            mmlu_iso = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
                    controller.assert_base_weights_unmodified()
                    _assert_non_target_weights_unchanged(model, non_target_hashes)
                else:
                    # Snapshot folded bf16 weights on CPU, run lossless bf16->fp32 eval, then restore folded bf16.
                    cur_folded_cpu = {nm: m.weight.detach().cpu().clone() for nm, m in linears}
                    with controller.base_only(), _strict_fp32_text_execution(model):
                        mmlu_iso = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
                    _restore_dtype_and_weights(linears, cur_folded_cpu)
                    del cur_folded_cpu

                kl_iso = compute_mmlu_kl_metrics(ref_fp32_mmlu, mmlu_iso)
                p1a["act_fp32_isolation_at_K"][iso_key] = {
                    "K": int(k_next),
                    "regime": reg_name,
                    "mmlu_acc": mmlu_iso["acc"],
                    "mmlu_delta_acc_vs_fp32_base": kl_iso["delta_acc"],
                    "mmlu_kl_4way_vs_fp32_base": kl_iso["kl_4way_mean"],
                    "mmlu_kl_vocab_vs_fp32_base": kl_iso["kl_vocab_mean"],
                    "elapsed_sec": round(time.perf_counter() - t_iso, 2),
                }
                print(
                    f"      [ACT-FP32 {iso_key}] Acc={mmlu_iso['acc']:.4f} | "
                    f"pure_weight_KLv={kl_iso['kl_vocab_mean']:.6f} | pure_weight_KL4={kl_iso['kl_4way_mean']:.6f} "
                    f"({p1a['act_fp32_isolation_at_K'][iso_key]['elapsed_sec']}s)",
                    flush=True,
                )

            atomic_write_json(ckpt_path, state)
            print(f"[SAVED] {ckpt_path} | [HORIZON {reg_name} K={k_next}]", flush=True)

        if unf_bank is not None:
            del unf_bank
        del bm_true_cpu, bm_chunk_cpu
        _restore_dtype_and_weights(linears, backup_cpu)
        controller.assert_base_weights_unmodified()
        torch.cuda.empty_cache()

    # Compute exact Act_fp32 vs Act_bf16 SR/Unfolded amplification ratios at K=10 and K=100
    iso_summary: dict[str, Any] = {}
    for k in iso_k_targets:
        u_iso = p1a["act_fp32_isolation_at_K"].get(f"unfolded_fp32_bank_K{k}")
        s_iso = p1a["act_fp32_isolation_at_K"].get(f"folded_bf16_faircast_sr_K{k}")
        u_bf = p1a["regimes"].get("unfolded_fp32_bank", {}).get(str(k))
        s_bf = p1a["regimes"].get("folded_bf16_faircast_sr", {}).get(str(k))
        if u_iso and s_iso and u_bf and s_bf:
            r_fp32, _ = safe_ratio(float(s_iso["mmlu_kl_vocab_vs_fp32_base"]), float(u_iso["mmlu_kl_vocab_vs_fp32_base"]), eps=1e-12)
            r_bf16, _ = safe_ratio(float(s_bf["mmlu_kl_vocab_vs_base"]), float(u_bf["mmlu_kl_vocab_vs_base"]), eps=1e-12)
            iso_summary[f"K{k}"] = {
                "sr_over_unfolded_ActFp32_pure_weight": None if r_fp32 is None else round(r_fp32, 3),
                "sr_over_unfolded_ActBf16_with_act_floor": None if r_bf16 is None else round(r_bf16, 3),
                "unfolded_KLv_ActFp32": u_iso["mmlu_kl_vocab_vs_fp32_base"],
                "sr_KLv_ActFp32": s_iso["mmlu_kl_vocab_vs_fp32_base"],
                "unfolded_KLv_ActBf16": u_bf["mmlu_kl_vocab_vs_base"],
                "sr_KLv_ActBf16": s_bf["mmlu_kl_vocab_vs_base"],
            }
    p1a["act_fp32_isolation_summary"] = iso_summary
    atomic_write_json(ckpt_path, state)
    del u0_probes_gpu, unfolded_mmlu_cache
    return p1a


# ---------------------------------------------------------------------------
# Eight-Task Continual Null-Space LoRA on Dolly-15k
# ---------------------------------------------------------------------------

def load_decontaminated_dolly_tasks(
    tokenizer: Any,
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    *,
    n_train_per_task: int = 100,
    n_val_per_task: int = 40,
    max_seq_len: int = 256,
    seed: int = 42,
    model_key: Optional[str] = None,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """Load 8 sequential tasks from `databricks/databricks-dolly-15k`, decontaminated to
    zero 13-gram overlap against MMLU-1000 and WikiText-2 test. Prompt tokens are masked
    to `-100` so cross-entropy trains on response tokens.
    """
    from datasets import load_dataset  # type: ignore

    # Build forbidden 13-grams directly from our exact WT2 + MMLU evaluation items
    eval_texts: list[str] = []
    for i in range(int(wt2_blocks.shape[0])):
        eval_texts.append(tokenizer.decode(wt2_blocks[i].tolist(), skip_special_tokens=True))
    for it in mmlu_items:
        eval_texts.append(tokenizer.decode(it["input_ids"], skip_special_tokens=True))
    forbidden_grams = extract_word_13grams(eval_texts, n=13)

    use_bos = tokenizer_needs_explicit_bos(tokenizer, model_key=model_key)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in DOLLY_CATEGORIES}
    n_rejected_13g = 0
    n_rejected_short = 0

    for row in ds:
        cat = str(row.get("category", "")).strip()
        if cat not in by_cat:
            continue
        inst = str(row.get("instruction", "")).strip()
        ctx = str(row.get("context", "")).strip()
        resp = str(row.get("response", "")).strip()
        if len(inst) < 8 or len(resp) < 8:
            n_rejected_short += 1
            continue
        if ctx:
            prompt_txt = f"Instruction: {inst}\nContext: {ctx}\nResponse:"
        else:
            prompt_txt = f"Instruction: {inst}\nResponse:"
        full_txt = f"{prompt_txt} {resp}"
        if count_13gram_overlaps(full_txt, forbidden_grams, n=13) > 0:
            n_rejected_13g += 1
            continue

        p_ids = list(tokenizer.encode(prompt_txt, add_special_tokens=True))
        if use_bos and bos_id is not None and (not p_ids or int(p_ids[0]) != int(bos_id)):
            p_ids = [int(bos_id)] + p_ids
        r_ids = list(tokenizer.encode(" " + resp, add_special_tokens=False))
        if eos_id is not None:
            r_ids = r_ids + [int(eos_id)]
        # Ensure at least 12 response tokens fit inside max_seq_len.
        if len(p_ids) > max_seq_len - 24:
            p_ids = p_ids[: max_seq_len - 24]
        ids = (p_ids + r_ids)[:max_seq_len]
        resp_start = len(p_ids)
        if len(ids) - resp_start < 6:
            n_rejected_short += 1
            continue
        labels = [-100] * resp_start + ids[resp_start:]
        by_cat[cat].append({
            "category": cat,
            "prompt_text": prompt_txt,
            "response_text": resp,
            "input_ids": ids,
            "labels": labels,
            "n_resp_tokens": len(ids) - resp_start,
        })

    rng = np.random.default_rng(seed)
    tasks: dict[str, dict[str, list[dict[str, Any]]]] = {}
    post_overlaps = 0
    for cat in DOLLY_CATEGORIES:
        pool_cat = by_cat[cat]
        assert len(pool_cat) >= n_train_per_task + n_val_per_task, (
            f"Not enough clean Dolly examples for {cat}: {len(pool_cat)}"
        )
        perm = rng.permutation(len(pool_cat))[: (n_train_per_task + n_val_per_task)]
        chosen = [pool_cat[int(i)] for i in perm]
        for ex in chosen:
            post_overlaps += count_13gram_overlaps(ex["prompt_text"] + " " + ex["response_text"], forbidden_grams, n=13)
        tasks[cat] = {
            "train": chosen[:n_train_per_task],
            "val": chosen[n_train_per_task : n_train_per_task + n_val_per_task],
        }
    assert post_overlaps == 0, f"Detected {post_overlaps} 13-gram overlaps in selected Dolly tasks"

    sample_tr = tasks[DOLLY_CATEGORIES[0]]["train"][0]
    sample_va = tasks[DOLLY_CATEGORIES[0]]["val"][0]
    audit = {
        "source": "databricks/databricks-dolly-15k:train",
        "categories": list(DOLLY_CATEGORIES),
        "n_tasks": len(DOLLY_CATEGORIES),
        "n_train_per_task": n_train_per_task,
        "n_val_per_task": n_val_per_task,
        "max_seq_len": max_seq_len,
        "rejected_13gram": n_rejected_13g,
        "rejected_short": n_rejected_short,
        "post_select_13gram_overlaps_vs_mmlu_wt2": post_overlaps,
        "sample_task0_train": {
            "category": sample_tr["category"],
            "prompt_preview": sample_tr["prompt_text"][:220],
            "response_preview": sample_tr["response_text"][:220],
            "n_total_tokens": len(sample_tr["input_ids"]),
            "n_response_tokens": sample_tr["n_resp_tokens"],
            "first_16_token_ids": sample_tr["input_ids"][:16],
            "first_16_labels": sample_tr["labels"][:16],
        },
        "sample_task0_val": {
            "category": sample_va["category"],
            "prompt_preview": sample_va["prompt_text"][:220],
            "response_preview": sample_va["response_text"][:220],
            "n_total_tokens": len(sample_va["input_ids"]),
            "n_response_tokens": sample_va["n_resp_tokens"],
        },
    }
    return tasks, audit


def _collate_sft_batch(
    examples: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(len(ex["input_ids"]) for ex in examples)
    b_ids: list[list[int]] = []
    b_mask: list[list[int]] = []
    b_lbl: list[list[int]] = []
    for ex in examples:
        pad_n = max_l - len(ex["input_ids"])
        # Right-pad for causal SFT training/val NLL (exact attention_mask + -100 padded labels)
        b_ids.append(ex["input_ids"] + [pad_id] * pad_n)
        b_mask.append([1] * len(ex["input_ids"]) + [0] * pad_n)
        b_lbl.append(ex["labels"] + [-100] * pad_n)
    return (
        torch.tensor(b_ids, dtype=torch.long, device=device),
        torch.tensor(b_mask, dtype=torch.long, device=device),
        torch.tensor(b_lbl, dtype=torch.long, device=device),
    )


def _compute_sft_ce_loss(
    model: nn.Module,
    b_ids: torch.Tensor,
    b_mask: torch.Tensor,
    b_lbl: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Compute exact shifted response-only cross-entropy loss using text_backbone + lm_head."""
    backbone, lm_head, softcap = resolve_text_backbone_and_head(model)
    pos = (b_mask.long().cumsum(-1) - 1).clamp(min=0)
    if backbone is not None and lm_head is not None:
        h = backbone(input_ids=b_ids, attention_mask=b_mask, position_ids=pos, use_cache=False).last_hidden_state
        logits = apply_final_logit_softcapping(lm_head(h[:, :-1, :]).float(), softcap)
    else:
        out = model(input_ids=b_ids, attention_mask=b_mask, position_ids=pos, use_cache=False)
        logits = out.logits[:, :-1, :].float()
    shift_lbl = b_lbl[:, 1:]
    valid_cnt = int((shift_lbl != -100).sum().item())
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), shift_lbl.reshape(-1), ignore_index=-100, reduction="mean")
    return loss, valid_cnt


@torch.inference_mode()
def eval_dolly_tasks_val_nll(
    model: nn.Module,
    tasks: dict[str, dict[str, list[dict[str, Any]]]],
    cat_list: list[str],
    pad_id: int,
    eval_bs: int,
    device: torch.device,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for cat in cat_list:
        vals = tasks[cat]["val"]
        tot_nll = 0.0
        tot_tok = 0
        for s in range(0, len(vals), eval_bs):
            b_ids, b_mask, b_lbl = _collate_sft_batch(vals[s : s + eval_bs], pad_id, device)
            loss, cnt = _compute_sft_ce_loss(model, b_ids, b_mask, b_lbl)
            tot_nll += float(loss.item()) * cnt
            tot_tok += cnt
        out[cat] = round(tot_nll / max(1, tot_tok), 6)
    return out


def run_dolly_continual_lora(
    model: nn.Module,
    controller: BankAdapterController,
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    calib_cache: KfacCalibrationCache,
    tasks: dict[str, dict[str, list[dict[str, Any]]]],
    dolly_audit: dict[str, Any],
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
    base_wt2: dict[str, Any],
    base_mmlu: dict[str, Any],
    *,
    rank: int = 16,
    scale_mult: float = 2.0,
    steps_per_task: int = 25,
    train_bs: int = 4,
    train_lr: float = 3e-4,
    eval_bs: int = 16,
    k0: int = 128,
    device: torch.device,
    seed: int,
    ckpt_path: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Train continual null-space LoRA across 8 sequential Dolly-15k tasks (200 AdamW steps,
    frozen orthonormal `A_t in U_0^perp` matching InfLoRA / LoRA-Null):
      1. `unfolded_fp32_bank`: never folds into bf16; commits task adapters to the fp32 bank.
      2. `folded_bf16_rtn`: folds each AdamW step `dW_s = s dB_s A_t` into bf16 via RTN.
      3. `folded_bf16_faircast_sr`: folds each AdamW step `dW_s` into bf16 via Fair Cast SR.
      4. `task_boundary_fold_bf16_sr`: trains each task in fp32 for 25 steps and folds once via SR.
    """
    print(
        f"\n--- [DOLLY-8TASK] Continual Null-Space LoRA "
        f"(8x{steps_per_task}={8*steps_per_task} steps, lr={train_lr}, rank={rank}) ---",
        flush=True,
    )
    p1b = state.setdefault(
        "pillar_1b_learned_continual",
        {
            "dolly_audit": dolly_audit,
            "hyperparams": {
                "rank": rank,
                "scale_mult": scale_mult,
                "effective_scale": scale_mult / math.sqrt(float(rank)),
                "steps_per_task": steps_per_task,
                "total_steps": len(DOLLY_CATEGORIES) * steps_per_task,
                "train_bs": train_bs,
                "train_lr": train_lr,
                "grad_clip": 1.0,
            },
            "base_dolly_val_nll": {},
            "regimes": {},
        },
    )

    # Evaluate frozen base model on all 8 Dolly held-out task validation splits
    _restore_dtype_and_weights(linears, backup_cpu)
    if not p1b["base_dolly_val_nll"]:
        with controller.base_only():
            base_val = eval_dolly_tasks_val_nll(model, tasks, list(DOLLY_CATEGORIES), pad_id, eval_bs, device)
        p1b["base_dolly_val_nll"] = base_val
        p1b["base_dolly_val_nll_mean"] = round(float(np.mean(list(base_val.values()))), 6)
        atomic_write_json(ckpt_path, state)
        print(f"  [DOLLY BASE] Dolly 8-task mean held-out NLL = {p1b['base_dolly_val_nll_mean']:.4f}", flush=True)

    # Pre-build per-task orthonormal A_t bases in U_0^perp shared across all regimes.
    print("  [DOLLY] Pre-building per-task orthonormal null-space A_t bases (A_t U_0 = 0)...", flush=True)
    task_A_cpu: list[dict[str, torch.Tensor]] = []
    sigma_w_map: dict[str, float] = {}
    for name, mod in linears:
        w_f = mod.weight.detach().float()
        sigma_w_map[name] = float(torch.sqrt((w_f * w_f).mean()).item())

    max_at_u0 = 0.0
    for t_idx in range(len(DOLLY_CATEGORIES)):
        rng_t = make_generator(seed + 55000 + t_idx * 7919, device="cpu")
        t_dict: dict[str, torch.Tensor] = {}
        for name, mod in linears:
            U0 = calib_cache.get_u0_subspace(name, k0=k0).float().cpu()
            d_in = int(mod.in_features)
            raw = torch.randn(d_in, rank, generator=rng_t, dtype=torch.float32)
            for _ in range(2):
                raw = raw - U0 @ (U0.T @ raw)
            Q, _ = torch.linalg.qr(raw, mode="reduced")
            A_t = Q.T.contiguous()
            leak = float(torch.linalg.norm(A_t @ U0).item())
            assert leak < 1e-4, f"Task {t_idx} A_t U_0 leak failed on {name}: {leak}"
            max_at_u0 = max(max_at_u0, leak)
            t_dict[name] = A_t
        task_A_cpu.append(t_dict)
    p1b["max_task_A_U0_fro"] = float(f"{max_at_u0:.3e}")

    probe_set = set(name for i, (name, _) in enumerate(linears) if i % max(1, len(linears) // 16) == 0)
    u0_probes_gpu: dict[str, torch.Tensor] = {
        name: calib_cache.get_u0_subspace(name, k0=k0).to(device=device, dtype=torch.float32)
        for name in probe_set
    }

    eval_after_tasks = {1, 2, 4, 6, 8}
    regimes = (
        "unfolded_fp32_bank",
        "folded_bf16_rtn",
        "folded_bf16_faircast_sr",
        "task_boundary_fold_bf16_sr",
    )

    controller.enable_gradient_checkpointing()

    for reg_name in regimes:
        reg_store = p1b["regimes"].setdefault(reg_name, {"checkpoints": {}, "step_telemetry_summary": {}})
        if all(str(t_ev) in reg_store["checkpoints"] for t_ev in eval_after_tasks):
            print(f"  [RESUME DOLLY] Skipping completed regime {reg_name}", flush=True)
            continue

        print(f"\n  [DOLLY REGIME] {reg_name}", flush=True)
        _restore_dtype_and_weights(linears, backup_cpu)
        controller.assert_base_weights_unmodified()

        bank = controller.init_bank(
            rank=rank,
            mode="static",
            init_gate_logit=2.0,
            scale_mult=scale_mult,
            min_rank=2,
            allowed_ranks=(0, 2, 16, 32, 64, 128),
            seed=seed,
            device=device,
        )
        # Initialize empty bank
        for name, mod in linears:
            st = bank.modules[name]
            st.bank_A = torch.zeros(0, int(mod.in_features), dtype=torch.float32, device=device)
            st.bank_B = torch.zeros(int(mod.out_features), 0, dtype=torch.float32, device=device)
            st.bank_scales = torch.zeros(0, dtype=torch.float32, device=device)

        sr_rngs: dict[str, torch.Generator] = {
            name: make_generator(seed + 77001 + m_i * 1009, device=device)
            for m_i, (name, _) in enumerate(linears)
        }
        all_step_tau7: list[float] = []
        all_step_zero_frac: list[float] = []
        all_step_alpha: list[float] = []
        all_step_losses: list[float] = []

        for t_idx, cat in enumerate(DOLLY_CATEGORIES):
            t_task0 = time.perf_counter()
            # Load frozen orthonormal A_t in U_0^perp and zero B_t
            for name, _ in linears:
                st = bank.modules[name]
                st.A.data.copy_(task_A_cpu[t_idx][name].to(device=device, dtype=torch.float32))
                st.B.data.zero_()
                st.set_requires_grad(True, train_A=False, train_gates=False)
                st.invalidate_zero_cache()

            b_params = [bank.modules[name].B for name, _ in linears]
            opt = torch.optim.AdamW(b_params, lr=train_lr, weight_decay=0.0)
            train_exs = tasks[cat]["train"]
            task_losses: list[float] = []

            model.train()
            with controller.using_bank(bank, enabled=True):
                for s_i in range(steps_per_task):
                    batch_exs = train_exs[(s_i * train_bs) % len(train_exs) : ((s_i * train_bs) % len(train_exs)) + train_bs]
                    if len(batch_exs) < train_bs:
                        batch_exs = train_exs[:train_bs]
                    b_ids, b_mask, b_lbl = _collate_sft_batch(batch_exs, pad_id, device)
                    opt.zero_grad(set_to_none=True)
                    loss, _ = _compute_sft_ce_loss(model, b_ids, b_mask, b_lbl)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(b_params, 1.0)
                    loss_val = float(loss.item())
                    task_losses.append(loss_val)
                    all_step_losses.append(loss_val)

                    # Snapshot B before step on probes (or all for per-step folding)
                    if reg_name in ("folded_bf16_rtn", "folded_bf16_faircast_sr"):
                        # B is 0 before the step, so after opt.step() we have dB == B.detach().
                        opt.step()
                        step_taus: list[float] = []
                        step_zfs: list[float] = []
                        step_als: list[float] = []
                        with torch.no_grad():
                            for name, mod in linears:
                                st = bank.modules[name]
                                dW_step = (st.scale * st.B.detach()) @ st.A.detach()
                                if name in probe_set:
                                    dw_rms = float(torch.sqrt((dW_step * dW_step).mean()).item())
                                    if dw_rms > 1e-30:
                                        step_taus.append((2.0 ** (-7)) * sigma_w_map[name] / dw_rms)
                                if reg_name == "folded_bf16_rtn":
                                    w_new, _ = fold_bf16_rtn(mod.weight.data, dW_step)
                                else:
                                    w_new, _ = fold_bf16_faircast_sr(mod.weight.data, dW_step, rng=sr_rngs[name])
                                if name in probe_set:
                                    dW_eff = w_new.float() - mod.weight.data.float()
                                    dw_sq = float((dW_step * dW_step).sum().item())
                                    step_zfs.append(float(((dW_eff == 0.0) & (dW_step.abs() > 0.0)).float().mean().item()))
                                    if dw_sq > 1e-30:
                                        step_als.append(float((dW_eff * dW_step).sum().item()) / dw_sq)
                                mod.weight.data = w_new
                                st.B.data.zero_()
                                st.invalidate_zero_cache()
                        if step_taus:
                            all_step_tau7.append(float(np.median(step_taus)))
                        if step_zfs:
                            all_step_zero_frac.append(float(np.mean(step_zfs)))
                        if step_als:
                            all_step_alpha.append(float(np.mean(step_als)))
                    else:
                        # unfolded_fp32_bank or task_boundary_fold_bf16_sr: accumulate B in fp32 during task.
                        b_prev_probe = {nm: bank.modules[nm].B.detach().clone() for nm in probe_set}
                        opt.step()
                        with torch.no_grad():
                            step_taus = []
                            for nm in probe_set:
                                st = bank.modules[nm]
                                dB = st.B.detach() - b_prev_probe[nm]
                                dW_step = (st.scale * dB) @ st.A.detach()
                                dw_rms = float(torch.sqrt((dW_step * dW_step).mean()).item())
                                if dw_rms > 1e-30:
                                    step_taus.append((2.0 ** (-7)) * sigma_w_map[nm] / dw_rms)
                            if step_taus:
                                all_step_tau7.append(float(np.median(step_taus)))
                            for st in bank.modules.values():
                                st.invalidate_zero_cache()

            # End-of-task consolidation
            with torch.no_grad():
                if reg_name == "unfolded_fp32_bank":
                    # Append learned (s * B_t, A_t) into the unfolded fp32 bank without bf16 folding.
                    for name, _ in linears:
                        st = bank.modules[name]
                        new_A = st.A.detach().clone()
                        new_B = (st.scale * st.B.detach()).clone()
                        new_sc = torch.ones(rank, dtype=torch.float32, device=device)
                        st.bank_A = torch.cat([st.bank_A, new_A], dim=0)
                        st.bank_B = torch.cat([st.bank_B, new_B], dim=1)
                        st.bank_scales = torch.cat([st.bank_scales, new_sc], dim=0)
                        st.B.data.zero_()
                        st.invalidate_zero_cache()
                    controller.assert_base_weights_unmodified()
                elif reg_name == "task_boundary_fold_bf16_sr":
                    # Fold entire task adapter once at task boundary via Fair Cast SR
                    t_zfs, t_als = [], []
                    for name, mod in linears:
                        st = bank.modules[name]
                        dW_task = (st.scale * st.B.detach()) @ st.A.detach()
                        w_new, _ = fold_bf16_faircast_sr(mod.weight.data, dW_task, rng=sr_rngs[name])
                        if name in probe_set:
                            dW_eff = w_new.float() - mod.weight.data.float()
                            dw_sq = float((dW_task * dW_task).sum().item())
                            t_zfs.append(float(((dW_eff == 0.0) & (dW_task.abs() > 0.0)).float().mean().item()))
                            if dw_sq > 1e-30:
                                t_als.append(float((dW_eff * dW_task).sum().item()) / dw_sq)
                        mod.weight.data = w_new
                        st.B.data.zero_()
                        st.invalidate_zero_cache()
                    if t_zfs:
                        all_step_zero_frac.append(float(np.mean(t_zfs)))
                    if t_als:
                        all_step_alpha.append(float(np.mean(t_als)))

            del opt, b_params
            n_tasks_done = t_idx + 1
            if n_tasks_done in eval_after_tasks:
                model.eval()
                # Measure cumulative weight null-space leak on probe layers
                cum_u0_leak_sq = 0.0
                cum_eff_fro_sq = 0.0
                with torch.no_grad():
                    for nm, U0_g in u0_probes_gpu.items():
                        if reg_name == "unfolded_fp32_bank":
                            st = bank.modules[nm]
                            dW_eff = st.bank_B @ st.bank_A
                            u0_sq = float(((st.bank_B @ (st.bank_A @ U0_g)) ** 2).sum().item())
                        else:
                            mod = controller.wrapped_modules[nm].base_linear
                            dW_eff = mod.weight.data.float() - backup_cpu[nm].to(device=device, dtype=torch.float32)
                            u0_sq = float(((dW_eff @ U0_g) ** 2).sum().item())
                        cum_eff_fro_sq += float((dW_eff * dW_eff).sum().item())
                        cum_u0_leak_sq += u0_sq
                        del dW_eff

                seen_cats = list(DOLLY_CATEGORIES[:n_tasks_done])
                if reg_name == "unfolded_fp32_bank":
                    controller.assert_base_weights_unmodified()
                    with controller.using_bank(bank, enabled=True):
                        val_nlls = eval_dolly_tasks_val_nll(model, tasks, seen_cats, pad_id, eval_bs, device)
                        wt2_t = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs, device=device)
                        mmlu_t = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs, device=device)
                    controller.assert_base_weights_unmodified()
                else:
                    with controller.base_only():
                        val_nlls = eval_dolly_tasks_val_nll(model, tasks, seen_cats, pad_id, eval_bs, device)
                        wt2_t = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs, device=device)
                        mmlu_t = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs, device=device)

                kl_b = compute_mmlu_kl_metrics(base_mmlu, mmlu_t)
                mean_seen_nll = float(np.mean(list(val_nlls.values())))
                base_seen_nll = float(np.mean([p1b["base_dolly_val_nll"][c] for c in seen_cats]))
                ckpt_rec = {
                    "tasks_completed": n_tasks_done,
                    "steps_completed": n_tasks_done * steps_per_task,
                    "last_task": cat,
                    "last_task_train_loss_start": round(task_losses[0], 5),
                    "last_task_train_loss_end": round(task_losses[-1], 5),
                    "seen_tasks_val_nll_mean": round(mean_seen_nll, 6),
                    "seen_tasks_val_nll_delta_vs_base": round(mean_seen_nll - base_seen_nll, 6),
                    "per_task_val_nll": val_nlls,
                    "cum_probe_eff_fro_sq": float(f"{cum_eff_fro_sq:.4e}"),
                    "cum_probe_u0_leak_sq": float(f"{cum_u0_leak_sq:.4e}"),
                    "median_step_tau7": round(float(np.median(all_step_tau7)), 3) if all_step_tau7 else None,
                    "mean_step_zero_frac": round(float(np.mean(all_step_zero_frac)), 6) if all_step_zero_frac else 0.0,
                    "mean_step_alpha": round(float(np.mean(all_step_alpha)), 6) if all_step_alpha else 1.0,
                    "wikitext2_ppl": wt2_t["ppl"],
                    "wikitext2_delta_ppl_vs_base": round(wt2_t["ppl"] - base_wt2["ppl"], 6),
                    "mmlu_acc": mmlu_t["acc"],
                    "mmlu_delta_acc_vs_base": kl_b["delta_acc"],
                    "mmlu_kl_4way_vs_base": kl_b["kl_4way_mean"],
                    "mmlu_kl_vocab_vs_base": kl_b["kl_vocab_mean"],
                    "task_elapsed_sec": round(time.perf_counter() - t_task0, 2),
                }
                reg_store["checkpoints"][str(n_tasks_done)] = ckpt_rec
                atomic_write_json(ckpt_path, state)
                print(
                    f"[SAVED] {ckpt_path} | [DOLLY {reg_name:26s} T={n_tasks_done}/8 ({n_tasks_done*steps_per_task:3d} st)] "
                    f"tau7_med={ckpt_rec['median_step_tau7']} | "
                    f"Dolly dNLL={ckpt_rec['seen_tasks_val_nll_delta_vs_base']:+.4f} | "
                    f"U0_leak={ckpt_rec['cum_probe_u0_leak_sq']:.2e} | "
                    f"MMLU dAcc={ckpt_rec['mmlu_delta_acc_vs_base']:+.4f} KLv={ckpt_rec['mmlu_kl_vocab_vs_base']:.5f} | "
                    f"WT2 dPPL={ckpt_rec['wikitext2_delta_ppl_vs_base']:+.4f}",
                    flush=True,
                )

        reg_store["step_telemetry_summary"] = {
            "n_steps": len(all_step_losses),
            "median_step_tau7": round(float(np.median(all_step_tau7)), 3) if all_step_tau7 else None,
            "p10_step_tau7": round(float(np.percentile(all_step_tau7, 10)), 3) if all_step_tau7 else None,
            "p90_step_tau7": round(float(np.percentile(all_step_tau7, 90)), 3) if all_step_tau7 else None,
            "mean_step_zero_frac": round(float(np.mean(all_step_zero_frac)), 6) if all_step_zero_frac else 0.0,
            "mean_step_alpha": round(float(np.mean(all_step_alpha)), 6) if all_step_alpha else 1.0,
        }
        atomic_write_json(ckpt_path, state)
        del bank
        _restore_dtype_and_weights(linears, backup_cpu)
        controller.assert_base_weights_unmodified()
        torch.cuda.empty_cache()

    model.eval()
    del task_A_cpu, u0_probes_gpu
    return p1b


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def run_isolation_suite_for_model(
    spec: ModelSpec,
    calib_cache_path: Path,
    out_dir: Path,
    *,
    horizons: tuple[int, ...],
    tau7: float,
    periodic_m: int,
    steps_per_task: int,
    train_bs: int,
    train_lr: float,
    eval_bs: int,
    q_chunk: int,
    n_mmlu: int,
    k0: int,
    seed: int,
    resume: bool,
    pillars: set[str],
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = out_dir / f"{spec.tag}.json"
    state: dict[str, Any] = {}
    if resume and ckpt_path.exists():
        state = json.loads(ckpt_path.read_text(encoding="utf-8"))
        print(f"[RESUME {spec.tag}] Loaded existing checkpoint {ckpt_path}", flush=True)

    print(f"\n==================== ACTIVATION ISOLATION & FOLDING: {spec.tag} ====================", flush=True)
    calib_cache = KfacCalibrationCache.load(calib_cache_path, device="cpu")
    audit_13g = calib_cache.metadata.get("audit_13gram", {})
    assert audit_13g.get("post_pack_13gram_overlaps", -1) == 0, "Calibration cache missing verified 0 13-gram audit"

    model, tokenizer, model_meta = load_real_or_tiny_model(spec, device=device, dry_run=False, q_chunk=q_chunk)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    gpu_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    eval_bs_bf16 = eval_bs if eval_bs > 0 else (32 if gpu_vram_gb >= 70.0 else 16)
    eval_bs_fp32 = 16 if gpu_vram_gb >= 70.0 else (1 if spec.tag == "qwen35_9b" else 4)

    controller = attach_unfolded_bank_adapters(model, freeze_base=True, record_fingerprints=True)
    controller.set_adapter_enabled(False)
    linears = iter_target_linears(model)
    fp16_wrap_targets: list[tuple[str, nn.Module]] = list(controller.wrapped_modules.items())
    backup_cpu = backup_base_weights_cpu(linears)
    non_target_hashes = _hash_non_target_weights(model)

    try:
        wt2_blocks, wt2_meta = load_wikitext2_test_blocks(tokenizer, seq_len=1024, max_blocks=0, dry_run=False, model_key=spec.tag)
        mmlu_items, choice_ids, mmlu_meta = load_mmlu_1000_stratified(
            tokenizer, n_items=n_mmlu, max_len=1024, seed=seed, dry_run=False, model_key=spec.tag
        )

        # Log token-level sample previews of the evaluation splits
        wt2_blk0_txt = tokenizer.decode(wt2_blocks[0, :40].tolist(), skip_special_tokens=False)
        mmlu_0_txt = tokenizer.decode(mmlu_items[0]["input_ids"][:80], skip_special_tokens=False)
        raw_insp = {
            "wt2_blk0_first_16_ids": wt2_blocks[0, :16].tolist(),
            "wt2_blk0_preview": wt2_blk0_txt[:220],
            "mmlu_choice_token_ids": choice_ids,
            "mmlu_choice_decoded": [tokenizer.decode([cid]) for cid in choice_ids],
            "mmlu_item0_first_16_ids": mmlu_items[0]["input_ids"][:16],
            "mmlu_item0_last_8_ids": mmlu_items[0]["input_ids"][-8:],
            "mmlu_item0_preview": mmlu_0_txt[:240],
        }
        print(f"[INPUT PREVIEW {spec.tag}] {json.dumps(raw_insp)}", flush=True)

        state["code_sha256"] = compute_repo_code_sha256()
        state["model_meta"] = model_meta
        state["calib_cache_path"] = str(calib_cache_path.name)
        state["calib_audit_13gram"] = audit_13g
        state["wikitext2_meta"] = wt2_meta
        state["mmlu_meta"] = mmlu_meta
        state["raw_input_inspection"] = raw_insp
        atomic_write_json(ckpt_path, state)

        # 1. Base 2x2 isolation (on resume, reuse saved 2x2 cells and recompute only needed ref logits)
        if resume and "pillar_1c_base_isolation" in state:
            print(f"\n--- [RESUME BASE-2x2 {spec.tag}] Reusing saved 2x2 isolation; computing base_bf16 refs ---", flush=True)
            with controller.base_only():
                base_wt2 = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
                base_mmlu = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
            p1a_iso_saved = state.get("pillar_1a_long_horizon", {}).get("act_fp32_isolation_at_K", {})
            need_fp32_ref = "1a" in pillars and any(
                f"{r}_K{k}" not in p1a_iso_saved
                for r in ("unfolded_fp32_bank", "folded_bf16_faircast_sr")
                for k in (10, 100)
                if k in horizons
            )
            if need_fp32_ref:
                print(f"  [RESUME BASE-2x2 {spec.tag}] Computing Act_fp32 MMLU reference for pending isolation...", flush=True)
                with controller.base_only(), _strict_fp32_text_execution(model):
                    ref_fp32_mmlu = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
                controller.assert_base_weights_unmodified()
                _assert_non_target_weights_unchanged(model, non_target_hashes)
            else:
                ref_fp32_mmlu = base_mmlu
        else:
            p1c_res, base_wt2, base_mmlu, ref_fp32_mmlu = run_base_precision_isolation(
                model=model,
                controller=controller,
                linears=linears,
                backup_cpu=backup_cpu,
                fp16_wrap_targets=fp16_wrap_targets,
                wt2_blocks=wt2_blocks,
                mmlu_items=mmlu_items,
                choice_ids=choice_ids,
                pad_id=pad_id,
                eval_bs_bf16=eval_bs_bf16,
                eval_bs_fp32=eval_bs_fp32,
                device=device,
                non_target_hashes=non_target_hashes,
            )
            state["pillar_1c_base_isolation"] = p1c_res
            atomic_write_json(ckpt_path, state)
            print(f"[SAVED] {ckpt_path} | [BASE-2x2 DONE {spec.tag}]", flush=True)

        # 2. Systems overhead benchmark (before gradient checkpointing is enabled)
        if "1d" in pillars and "pillar_1d_systems_overhead" not in state:
            state["pillar_1d_systems_overhead"] = run_systems_overhead_benchmark(
                model=model,
                controller=controller,
                wt2_blocks=wt2_blocks,
                pad_id=pad_id,
                device=device,
                seed=seed,
            )
            atomic_write_json(ckpt_path, state)
            print(f"[SAVED] {ckpt_path} | [SYSTEMS DONE {spec.tag}]", flush=True)

        # 3. Long-horizon continual folding and Act_fp32 isolation at K=10, 100
        if "1a" in pillars:
            pool, pool_meta = build_nullspace_pool(linears, calib_cache, pool_rank=256, k0=k0, seed=seed)
            state["nullspace_pool_meta"] = pool_meta
            print(f"[POOL {spec.tag}] {json.dumps(pool_meta)}", flush=True)
            run_long_horizon_folding(
                model=model,
                controller=controller,
                linears=linears,
                backup_cpu=backup_cpu,
                calib_cache=calib_cache,
                pool=pool,
                wt2_blocks=wt2_blocks,
                mmlu_items=mmlu_items,
                choice_ids=choice_ids,
                pad_id=pad_id,
                base_wt2=base_wt2,
                base_mmlu=base_mmlu,
                ref_fp32_mmlu=ref_fp32_mmlu,
                horizons=horizons,
                tau7=tau7,
                step_rank=16,
                periodic_m=periodic_m,
                k0=k0,
                eval_bs_bf16=eval_bs_bf16,
                eval_bs_fp32=eval_bs_fp32,
                device=device,
                seed=seed,
                ckpt_path=ckpt_path,
                state=state,
                non_target_hashes=non_target_hashes,
            )
            del pool
            gc.collect()

        # 4. Eight-task continual null-space LoRA on Dolly-15k
        if "1b" in pillars:
            dolly_tasks, dolly_audit = load_decontaminated_dolly_tasks(
                tokenizer=tokenizer,
                wt2_blocks=wt2_blocks,
                mmlu_items=mmlu_items,
                n_train_per_task=steps_per_task * train_bs,
                n_val_per_task=40,
                max_seq_len=256,
                seed=seed,
                model_key=spec.tag,
            )
            print(f"[DOLLY 13-GRAM AUDIT {spec.tag}] {json.dumps(dolly_audit['sample_task0_train'])}", flush=True)
            print(
                f"  rejected_13gram={dolly_audit['rejected_13gram']} "
                f"post_overlaps={dolly_audit['post_select_13gram_overlaps_vs_mmlu_wt2']}",
                flush=True,
            )
            run_dolly_continual_lora(
                model=model,
                controller=controller,
                linears=linears,
                backup_cpu=backup_cpu,
                calib_cache=calib_cache,
                tasks=dolly_tasks,
                dolly_audit=dolly_audit,
                wt2_blocks=wt2_blocks,
                mmlu_items=mmlu_items,
                choice_ids=choice_ids,
                pad_id=pad_id,
                base_wt2=base_wt2,
                base_mmlu=base_mmlu,
                rank=16,
                scale_mult=2.0,
                steps_per_task=steps_per_task,
                train_bs=train_bs,
                train_lr=train_lr,
                eval_bs=eval_bs_bf16,
                k0=k0,
                device=device,
                seed=seed,
                ckpt_path=ckpt_path,
                state=state,
            )
            del dolly_tasks

        atomic_write_json(ckpt_path, state)
        print(f"[SAVED] {ckpt_path} | [COMPLETE {spec.tag}]", flush=True)
    finally:
        controller.detach()
        del backup_cpu, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return state


def main() -> None:
    ap = argparse.ArgumentParser(description="Long-horizon folding, continual Dolly-15k LoRA, 2x2 precision isolation, and serving overhead benchmark.")
    ap.add_argument("--models", type=str, default="qwen7b,llama8b,qwen35_9b")
    ap.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "isolation_and_dolly"))
    ap.add_argument("--calib-dir", type=str, default=str(REPO_ROOT / "results" / "calib_cache"))
    ap.add_argument("--horizons", type=str, default="1,10,50,100,250,500")
    ap.add_argument("--tau7", type=float, default=15.0)
    ap.add_argument("--periodic-m", type=int, default=10)
    ap.add_argument("--steps-per-task", type=int, default=25)
    ap.add_argument("--train-bs", type=int, default=4)
    ap.add_argument("--train-lr", type=float, default=3e-4)
    ap.add_argument("--eval-bs", type=int, default=0)
    ap.add_argument("--q-chunk", type=int, default=256)
    ap.add_argument("--n-mmlu", type=int, default=1000)
    ap.add_argument("--k0", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pillars", type=str, default="1c,1d,1a,1b")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    calib_dir = Path(args.calib_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    horizons = tuple(int(x.strip()) for x in args.horizons.split(",") if x.strip())
    pillars = {p.strip().lower() for p in args.pillars.split(",") if p.strip()}
    runtime_info = configure_deterministic_runtime(seed=args.seed, q_chunk=args.q_chunk)
    print(f"[RUNTIME] {json.dumps(runtime_info)}", flush=True)

    model_tags = [m.strip() for m in args.models.split(",") if m.strip()]
    summary: dict[str, Any] = {
        "code_sha256": compute_repo_code_sha256(),
        "runtime": runtime_info,
        "models": {},
    }

    for tag in model_tags:
        if tag not in MODEL_SPECS:
            raise ValueError(f"Unknown model tag: {tag}")
        spec = MODEL_SPECS[tag]
        cache_path = calib_dir / f"calib_cache_{tag}_T3.0.pt"
        if not cache_path.exists():
            raise FileNotFoundError(f"Missing FineWeb-Edu calibration cache: {cache_path}")
        res = run_isolation_suite_for_model(
            spec=spec,
            calib_cache_path=cache_path,
            out_dir=out_dir,
            horizons=horizons,
            tau7=args.tau7,
            periodic_m=args.periodic_m,
            steps_per_task=args.steps_per_task,
            train_bs=args.train_bs,
            train_lr=args.train_lr,
            eval_bs=args.eval_bs,
            q_chunk=args.q_chunk,
            n_mmlu=args.n_mmlu,
            k0=args.k0,
            seed=args.seed,
            resume=args.resume,
            pillars=pillars,
        )
        summary["models"][tag] = {
            "pillar_1c_pairwise": res.get("pillar_1c_base_isolation", {}).get("pairwise_kl", {}),
            "pillar_1a_iso": res.get("pillar_1a_long_horizon", {}).get("act_fp32_isolation_summary", {}),
            "pillar_1d_r16": res.get("pillar_1d_systems_overhead", {}).get("configs", {}).get("unfolded_fp32_bank_r16"),
            "pillar_1d_gated": res.get("pillar_1d_systems_overhead", {}).get("configs", {}).get("gated_bank16_act16"),
        }

    sum_path = out_dir / "summary.json"
    atomic_write_json(sum_path, summary)
    write_sha256sums(out_dir)
    print(f"[DONE] Activation isolation and folding suite complete -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
