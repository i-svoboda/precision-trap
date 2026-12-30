"""FP8 export benchmark: stateful error-feedback (`ef_cast`) and frozen dither under W8A16 FP8-E4M3.

Evaluates stateful first-order sigma-delta error feedback (Gao & Gao, 2026, Eq. 6) and
frozen dither (Karnieli, 2026) under simulated W8A16 OCP FP8-E4M3 (`torch.float8_e4m3fn`
with per-row E8M0 scales) over `K=1..100` on `qwen7b`, `llama8b`, and `qwen35_9b`.

Matches `run_weight_laws.py` bit-for-bit on:
  - Base `W_0^{fp8}` and per-row E8M0 scale `s_row` (`quantize_fp8_e4m3_rtn`).
  - Deterministic null-space pool (`seed=42`, `tau7=15.0`, `pool_rank=256`, `k0=128`).
  - Per-step factor stream (`step_seed = seed + step_k * 100003 + m_i * 97`).
  - MMLU-1000 and WikiText-2 evaluation (`eval_bs_bf16=16`, `eval_bs_fp32=1 if qwen35_9b else 4`).

Regimes evaluated per model:
  0. `fp8_base_sanity`: `W_0^{fp8}` under `Act_bf16` (WikiText-2 and MMLU-1000) and `Act_fp32` (MMLU-1000).
  1. Stateful sigma-delta error feedback (Gao & Gao Eq. 6; 800% of FP8 base weights on trainer,
     0% serving VRAM):
       `theta_t = W0_fp8 + dW_cum_t`
       `q_t     = Q_RTN^{fp8}(theta_t + r_{t-1}, s_row)`
       `r_t     = (dW_cum_t + r_{t-1}) - dW_eff_t`
     Logs full-layer and probe-set snapshot metrics at `K in {1, 10, 50, 100}`, time-averaged
     and telescoped mean-weight retention and `D_raw`, per-step 1..100 trajectories,
     `Act_bf16` at `K in {1, 10, 50, 100}`, and `Act_fp32` at `K=100`.
  2. Frozen dither (400% of FP8 base weights on trainer, 0% serving VRAM): draws
     `u_init ~ Uniform(0, 1)` once at step 0 (`seed + 777001 + m_i * 137`) inside each weight's
     `float8_e4m3fn` Voronoi rounding cell `[cell_lo, cell_hi]`, checking `max_abs_diff == 0.0`
     at step 0, and evaluates `K in {1, 10, 50, 100}` (`Act_bf16`) and `K=100` (`Act_fp32`).
  3. Unfolded `fp32` bank parity check at `K=100` under `Act_bf16` and `Act_fp32`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from precision_trap.bank_adapter import (  # noqa: E402
    BankAdapterController,
    UnfoldedBankLinear,
    attach_unfolded_bank_adapters,
)
from precision_trap.kfac import KfacCalibrationCache  # noqa: E402
from precision_trap.adapter_state import resolve_text_backbone_and_head  # noqa: E402
from experiments.common_utils import (  # noqa: E402
    MODEL_SPECS,
    ModelSpec,
    atomic_write_json,
    compute_repo_code_sha256,
    configure_deterministic_runtime,
    get_vram_stats_gb,
    iter_target_linears,
    make_generator,
    safe_ratio,
    write_sha256sums,
)
from experiments.calibrate_subspaces import load_real_or_tiny_model  # noqa: E402
from experiments.run_activation_isolation import (  # noqa: E402
    _assert_non_target_weights_unchanged,
    _generate_step_bk_mk,
    _hash_non_target_weights,
    _strict_fp32_text_execution,
    build_nullspace_pool,
)
from experiments.eval_utils import (  # noqa: E402
    _restore_dtype_and_weights,
    backup_base_weights_cpu,
    compute_mmlu_kl_metrics,
    eval_mmlu_logits,
    eval_wikitext2_ppl,
    load_mmlu_1000_stratified,
    load_wikitext2_test_blocks,
)
from experiments.run_continual_benchmarks import (  # noqa: E402
    fold_fp8_e4m3_rtn,
    quantize_fp8_e4m3_rtn,
)


HORIZONS: tuple[int, ...] = (1, 10, 50, 100)
_E4M3_CELLS_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _offload_unused_visual_towers(model: nn.Module) -> list[tuple[nn.Module, torch.device]]:
    """Move unused multimodal vision encoders (e.g., Qwen3.5 visual) to CPU to free ~1.5 GB VRAM."""
    moved: list[tuple[nn.Module, torch.device]] = []
    inner = getattr(model, "model", None)
    for vis_attr in ("visual", "vision_tower", "vision_model", "multi_modal_projector"):
        for owner in (model, inner):
            vis_m = getattr(owner, vis_attr, None) if owner is not None else None
            if isinstance(vis_m, nn.Module):
                try:
                    v_dev = next(vis_m.parameters()).device
                    if v_dev.type == "cuda":
                        vis_m.to("cpu")
                        moved.append((vis_m, v_dev))
                except StopIteration:
                    pass
    if moved and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return moved


@contextmanager
def _strict_fp32_text_execution_low_vram(model: nn.Module) -> Iterator[None]:
    """Low-VRAM IEEE fp32 (`allow_tf32=False`) text forward pass fitting inside 22.5 GB GPUs.

    - Keeps `UnfoldedBankLinear` base weights in bf16, since `UnfoldedBankLinear.forward`
      evaluates `F.linear(x.float(), w.float(), b.float())` when `x.dtype` is fp32 and differs from `w.dtype`.
    - Wraps `embed_tokens`, `lm_head` (chunked fp32 `F.linear`), and large unwrapped `nn.Linear`
      layers (`>1M` params) in on-the-fly fp32 `F.linear`.
    - Casts smaller text parameters (norms, conv1d, small projections) and floating buffers to fp32.
    """
    backbone, lm_head, _ = resolve_text_backbone_and_head(model)
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    patched_fla: list[tuple[Any, str, Any]] = []
    casted_params: list[tuple[nn.Parameter, torch.dtype]] = []
    casted_bufs: list[tuple[nn.Module, str, torch.dtype]] = []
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

    target_root = backbone if backbone is not None else model
    # Keep UnfoldedBankLinear base weights in bf16 (forward computes fp32 matmul when x is fp32).
    wrapped_base_ids: set[int] = set()
    for m in target_root.modules():
        if isinstance(m, UnfoldedBankLinear):
            wrapped_base_ids.add(id(m.base_linear))
            for p in m.base_linear.parameters():
                skip_param_ids.add(id(p))

    try:
        moved_visual = _offload_unused_visual_towers(model)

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

        # Wrap any other large (>1M param) unwrapped nn.Linear in on-the-fly fp32 matmul
        for m in target_root.modules():
            if (
                isinstance(m, nn.Linear)
                and m is not lm_head
                and id(m) not in wrapped_base_ids
                and int(m.weight.numel()) > 1_000_000
            ):
                for p in m.parameters():
                    skip_param_ids.add(id(p))
                orig_lin_fwd = m.forward
                patched_forwards.append((m, orig_lin_fwd))

                def _make_fp32_lin(lin_m: nn.Linear):
                    def _lin_fwd(x: torch.Tensor) -> torch.Tensor:
                        b = lin_m.bias
                        return F.linear(x.float(), lin_m.weight.float(), None if b is None else b.float())
                    return _lin_fwd

                m.forward = _make_fp32_lin(m)  # type: ignore[method-assign]

        seen_param_ids: set[int] = set()
        for p in target_root.parameters():
            if id(p) in seen_param_ids or id(p) in skip_param_ids:
                continue
            seen_param_ids.add(id(p))
            if p.is_floating_point() and p.dtype != torch.float32:
                casted_params.append((p, p.dtype))
                p.data = p.data.to(torch.float32)
        for m in target_root.modules():
            for b_name, buf in list(m._buffers.items()):
                if buf is not None and buf.is_floating_point() and buf.dtype != torch.float32:
                    casted_bufs.append((m, b_name, buf.dtype))
                    m._buffers[b_name] = buf.to(torch.float32)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            print(
                f"  [ActFp32-LowVRAM] Stream-fp32 active ({len(wrapped_base_ids)} UnfoldedBankLinear, "
                f"{len(casted_params)} small params + {len(casted_bufs)} bufs cast, allocated={alloc_gb:.2f}GB)",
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


def _strict_fp32_ctx(model: nn.Module, *, low_vram: bool):
    return _strict_fp32_text_execution_low_vram(model) if low_vram else _strict_fp32_text_execution(model)


def _get_e4m3_full_cells(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the sorted 253-point finite `float8_e4m3fn` grid in `[-448, +448]` and interior Voronoi bounds.

    - For every `k in 0..252` and every `y in [cell_lo[k], cell_hi[k]]`,
      `y.to(torch.float8_e4m3fn).float() == full_grid[k]` holds bit-for-bit.
    - Handles IEEE binade boundaries (left step `u/2`, right step `u`) and RNE midpoint
      ties via 1-ULP `torch.nextafter`.
    - Clamps extreme cells at `[-448.0, +448.0]` so initialized weights remain representable.
    """
    cached = _E4M3_CELLS_CACHE.get(device)
    if cached is not None:
        return cached

    g_pos = torch.arange(127, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn).float()
    full_grid = torch.cat([-g_pos[1:].flip(0), g_pos]).contiguous()
    assert int(full_grid.numel()) == 253, f"Expected 253 E4M3 finite points, got {full_grid.numel()}"
    assert bool(torch.all(full_grid[1:] > full_grid[:-1]).item()), "E4M3 grid not sorted"

    mids = 0.5 * (full_grid[:-1] + full_grid[1:])
    cell_lo = torch.empty_like(full_grid)
    cell_hi = torch.empty_like(full_grid)
    cell_lo[0] = full_grid[0]  # -448.0
    cell_lo[1:] = torch.nextafter(mids, full_grid[1:])
    cell_hi[:-1] = torch.nextafter(mids, full_grid[:-1])
    cell_hi[-1] = full_grid[-1]  # +448.0

    # Verify RTN round-trip invariance on all 253 endpoints
    assert bool(torch.equal(cell_lo.to(torch.float8_e4m3fn).float(), full_grid)), "cell_lo RTN check failed"
    assert bool(torch.equal(cell_hi.to(torch.float8_e4m3fn).float(), full_grid)), "cell_hi RTN check failed"

    out = (full_grid, cell_lo, cell_hi)
    _E4M3_CELLS_CACHE[device] = out
    return out


@torch.no_grad()
def _build_fp8_base_e4m3_cpu(
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float]:
    """
    Compute exact per-row E8M0-scaled OCP FP8-E4M3 base weights matching `quantize_fp8_e4m3_rtn`,
    stored compactly on CPU as `(y_q_e4m3 [1 byte/param], s_row [fp32])` with a bit-exact
    reconstruction assertion against `quantize_fp8_e4m3_rtn(w_f)`.
    """
    fp8_e4m3_cpu: dict[str, torch.Tensor] = {}
    fp8_scale_cpu: dict[str, torch.Tensor] = {}
    max_fp8_err = 0.0
    for nm, _ in linears:
        w_f = backup_cpu[nm].float()
        w_q_bf16, s_r = quantize_fp8_e4m3_rtn(w_f)
        y_q = (w_f / s_r).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_recon = (y_q.float() * s_r).to(torch.bfloat16)
        assert bool(torch.equal(w_recon, w_q_bf16)), f"Bit-exact FP8 reconstruction mismatch on {nm}"
        fp8_e4m3_cpu[nm] = y_q.cpu()
        fp8_scale_cpu[nm] = s_r.cpu()
        err = float((w_f - w_q_bf16.float()).abs().max().item())
        if err > max_fp8_err:
            max_fp8_err = err
    return fp8_e4m3_cpu, fp8_scale_cpu, max_fp8_err


@torch.no_grad()
def _load_e4m3_snapshot_to_model(
    linears: list[tuple[str, nn.Linear]],
    snap_e4m3_cpu: dict[str, torch.Tensor],
    fp8_scale_cpu: dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    """Load a 1-byte/param `float8_e4m3fn` + E8M0 `s_row` snapshot bit-identically into `mod.weight.data` (`bf16`)."""
    for nm, mod in linears:
        s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
        y_gpu = snap_e4m3_cpu[nm].to(device=device).float()
        mod.weight.data = (y_gpu * s_gpu).to(torch.bfloat16)


def _new_weight_acc() -> dict[str, Any]:
    return {
        "sum_dw_true_sq": 0.0,
        "sum_iso_u0_sq": 0.0,
        "sum_dw_eff_sq": 0.0,
        "sum_dot": 0.0,
        "sum_u0_leak_sq": 0.0,
        "zero_fracs": [],
        "flip_fracs": [],
    }


def _finalize_weight_acc(acc: dict[str, Any], *, include_flip: bool = False) -> dict[str, Any]:
    alpha, _ = safe_ratio(acc["sum_dot"], acc["sum_dw_true_sq"], eps=1e-30)
    d_raw, _ = safe_ratio(acc["sum_u0_leak_sq"], acc["sum_iso_u0_sq"], eps=1e-30)
    out: dict[str, Any] = {
        "alpha": None if alpha is None else round(float(alpha), 6),
        "D_raw": None if d_raw is None else round(float(d_raw), 6),
        "u0_leak_sq": float(f"{acc['sum_u0_leak_sq']:.6e}"),
        "dw_true_fro_sq": float(f"{acc['sum_dw_true_sq']:.6e}"),
        "dw_eff_fro_sq": float(f"{acc['sum_dw_eff_sq']:.6e}"),
        "zero_frac": round(float(np.mean(acc["zero_fracs"])), 6) if acc["zero_fracs"] else None,
        "n_layers": len(acc["zero_fracs"]),
    }
    if include_flip and acc["flip_fracs"]:
        out["flip_frac_vs_prev"] = round(float(np.mean(acc["flip_fracs"])), 6)
    return out


def _eval_act_bf16_vs_fp8_base(
    model: nn.Module,
    controller: BankAdapterController,
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
    wt2_fp8_b: dict[str, Any],
    mmlu_fp8_b: dict[str, Any],
    *,
    eval_bs_bf16: int,
    device: torch.device,
    bank: Any = None,
) -> dict[str, Any]:
    if bank is not None:
        ctx = controller.using_bank(bank, enabled=True)
    else:
        ctx = controller.base_only()
    with ctx:
        wt2_k = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
        mmlu_k = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
    kl_b = compute_mmlu_kl_metrics(mmlu_fp8_b, mmlu_k)
    return {
        "wikitext2_ppl": wt2_k["ppl"],
        "wikitext2_delta_ppl_vs_fp8_base": round(wt2_k["ppl"] - wt2_fp8_b["ppl"], 6),
        "mmlu_acc": mmlu_k["acc"],
        "mmlu_delta_acc_vs_fp8_base": kl_b["delta_acc"],
        "mmlu_kl_4way_vs_fp8_base": kl_b["kl_4way_mean"],
        "mmlu_kl_vocab_vs_fp8_base": kl_b["kl_vocab_mean"],
    }


def _eval_act_fp32_vs_fp8_base(
    model: nn.Module,
    controller: BankAdapterController,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
    mmlu_fp8_f: dict[str, Any],
    *,
    eval_bs_fp32: int,
    device: torch.device,
    low_vram: bool = False,
    bank: Any = None,
) -> dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if bank is not None:
        ctx = controller.using_bank(bank, enabled=True)
    else:
        ctx = controller.base_only()
    with ctx, _strict_fp32_ctx(model, low_vram=low_vram):
        mmlu_f = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
    kl_f = compute_mmlu_kl_metrics(mmlu_fp8_f, mmlu_f)
    return {
        "mmlu_acc": mmlu_f["acc"],
        "mmlu_delta_acc_vs_fp8_base": kl_f["delta_acc"],
        "mmlu_kl_4way_vs_fp8_base": kl_f["kl_4way_mean"],
        "mmlu_kl_vocab_vs_fp8_base": kl_f["kl_vocab_mean"],
    }


def _save_layer_snap_to_disk(t: torch.Tensor, snap_dir: Path, prefix: str, k: int, m_i: int) -> None:
    d = snap_dir / f"{prefix}_K{k}"
    d.mkdir(parents=True, exist_ok=True)
    torch.save(t.cpu(), d / f"{m_i:04d}.pt")


@torch.no_grad()
def _load_and_delete_snap(
    prefix: str,
    k: int,
    in_mem: dict[int, dict[str, torch.Tensor]],
    stage_to_disk: bool,
    snap_dir: Path,
    linears: list[tuple[str, nn.Linear]],
    fp8_scale_cpu: dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    if stage_to_disk:
        d = snap_dir / f"{prefix}_K{k}"
        for m_i, (nm, mod) in enumerate(linears):
            p = d / f"{m_i:04d}.pt"
            y_gpu = torch.load(p, map_location="cpu", weights_only=True).to(device=device).float()
            s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
            mod.weight.data = (y_gpu * s_gpu).to(torch.bfloat16)
            del y_gpu, s_gpu
            p.unlink(missing_ok=True)
        shutil.rmtree(d, ignore_errors=True)
    else:
        snap = in_mem.pop(k)
        _load_e4m3_snapshot_to_model(linears, snap, fp8_scale_cpu, device=device)
        del snap
    gc.collect()


@torch.no_grad()
def _run_fp8_error_feedback(
    model: nn.Module,
    controller: BankAdapterController,
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    fp8_base_e4m3_cpu: dict[str, torch.Tensor],
    fp8_scale_cpu: dict[str, torch.Tensor],
    calib_cache: KfacCalibrationCache,
    pool: dict[str, dict[str, Any]],
    probe_set: set[str],
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
    wt2_fp8_b: dict[str, Any],
    mmlu_fp8_b: dict[str, Any],
    mmlu_fp8_f: dict[str, Any],
    *,
    eval_bs_bf16: int,
    eval_bs_fp32: int,
    low_vram: bool,
    stage_snaps_to_disk: bool,
    snap_dir: Path,
    tau7: float,
    k0: int,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
    state: dict[str, Any],
    non_target_hashes: dict[str, str],
) -> dict[str, torch.Tensor]:
    """Run stateful Fair Cast temporal error feedback (Gao & Gao Eq. 6) across t=1..100.

    - Maintains an fp32 residual `r` initialized to zero (`r_0 = 0`; 800% trainer VRAM, 0% serving VRAM).
    - At each step `t=1..100` for every target linear layer:
        `theta_t = W0_fp8 + dW_cum_t`
        `q_t     = Q_RTN^{fp8}(theta_t + r_{t-1}, s_row)`
        `r_t     = (dW_cum_t + r_{t-1}) - dW_eff_t`
    - Checks the telescoping identity `sum_{s<=K} (q_s - theta_s) == -r_K` and bounded unclamped residual.
    - Returns `bm_k100_cpu` (cumulative K=100 null-space factors for the unfolded sanity check).
    """
    print("\n--- [REGIME 1] Stateful Fair Cast Error-Feedback (Gao & Gao Eq. 6) ---", flush=True)
    t_reg0 = time.perf_counter()
    ef_state = state.setdefault(
        "fp8_ef_cast_genuine",
        {
            "trainer_memory_pct_of_fp8_base": 800.0,
            "serving_memory_overhead_pct": 0.0,
            "horizons": {},
            "act_fp32_at_k100": {},
        },
    )
    need_horizons = [k for k in HORIZONS if str(k) not in ef_state["horizons"]]
    need_act_fp32 = not bool(ef_state.get("act_fp32_at_k100"))
    if not need_horizons and not need_act_fp32 and "per_step_trajectory_1_to_100" in ef_state:
        print("  [PM-EF] Already complete in checkpoint; rebuilding K=100 bm_acc only.", flush=True)
        bm_k100_cpu: dict[str, torch.Tensor] = {}
        for m_i, (nm, _) in enumerate(linears):
            pm = pool[nm]
            bm_acc = torch.zeros((pm["d_out"], pm["r_pool"]), dtype=torch.float32, device=device)
            for step_k in range(1, 101):
                s_seed = seed + step_k * 100003 + m_i * 97
                B_k, M_k = _generate_step_bk_mk(
                    pm["d_out"], pm["d_in"], pm["r_pool"], 16, pm["sigma_w"], tau7, s_seed, device
                )
                bm_acc.addmm_(B_k, M_k)
                del B_k, M_k
            bm_k100_cpu[nm] = bm_acc.cpu()
            del bm_acc
        return bm_k100_cpu

    # Per-step (t=1..100) accumulators for full-layer and probe_set tracks
    step_all: dict[int, dict[str, Any]] = {t: _new_weight_acc() for t in range(1, 101)}
    step_probe: dict[int, dict[str, Any]] = {t: _new_weight_acc() for t in range(1, 101)}
    # Telescoped mean-weight accumulators at K in HORIZONS
    bar_all: dict[int, dict[str, Any]] = {k: _new_weight_acc() for k in HORIZONS}
    bar_probe: dict[int, dict[str, Any]] = {k: _new_weight_acc() for k in HORIZONS}

    # Invariant trackers across all layers
    inv_by_k: dict[int, dict[str, Any]] = {
        k: {
            "telescoping_max_abs_err": 0.0,
            "max_abs_r_t": 0.0,
            "max_r_over_448_s_row": 0.0,
            "unclamped_max_r_over_448_s_row": 0.0,
            "clamped_coords_cum": 0,
            "ever_clamped_coords": 0,
            "total_coords": 0,
            "total_coords_steps_cum": 0,
        }
        for k in HORIZONS
    }
    global_max_r_over_clamp = 0.0
    global_unclamped_max_r_over_clamp = 0.0
    global_max_abs_r = 0.0
    total_clamped_all_steps = 0
    total_coords_all_steps = 0

    # Compact 1-byte/param snapshots for K in {1, 10, 50}; K=100 stays in mod.weight.data on GPU.
    snap_horizons = tuple(k for k in (1, 10, 50) if k in need_horizons)
    ef_snaps_e4m3: dict[int, dict[str, torch.Tensor]] = {k: {} for k in snap_horizons}
    bm_k100_cpu = {}

    t_traj0 = time.perf_counter()
    for m_i, (nm, mod) in enumerate(linears):
        pm = pool[nm]
        d_out, d_in, r_pool = pm["d_out"], pm["d_in"], pm["r_pool"]
        n_elem = d_out * d_in
        is_probe = nm in probe_set

        Q_gpu = pm["Q_null"].to(device=device, dtype=torch.float32)
        U0_g = calib_cache.get_u0_subspace(nm, k0=k0).to(device=device, dtype=torch.float32)
        k_eff = int(U0_g.shape[1])
        iso_fac = float(k_eff) / float(d_in)
        s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
        w0_fp8_g = (fp8_base_e4m3_cpu[nm].to(device=device).float() * s_gpu).to(torch.bfloat16)
        w0_fp8_f = w0_fp8_g.float()
        w_prev = w0_fp8_g

        bm_acc = torch.zeros((d_out, r_pool), dtype=torch.float32, device=device)
        r_res = torch.zeros((d_out, d_in), dtype=torch.float32, device=device)
        cum_q_minus_theta = torch.zeros((d_out, d_in), dtype=torch.float32, device=device)
        sum_dw_eff = torch.zeros((d_out, d_in), dtype=torch.float32, device=device)
        sum_dw_cum = torch.zeros((d_out, d_in), dtype=torch.float32, device=device)
        ever_clamped_mask = torch.zeros((d_out, d_in), dtype=torch.bool, device=device)
        layer_clamped_cum = 0

        for step_k in range(1, 101):
            s_seed = seed + step_k * 100003 + m_i * 97
            B_k, M_k = _generate_step_bk_mk(
                d_out, d_in, r_pool, 16, pm["sigma_w"], tau7, s_seed, device
            )
            bm_acc.addmm_(B_k, M_k)
            del B_k, M_k
            dW_cum = bm_acc @ Q_gpu

            # Gao & Gao Eq. (6) stateful sigma-delta error feedback:
            #   theta_t = W0_fp8 + dW_cum_t
            #   q_t     = Q_RTN^{fp8}(theta_t + r_{t-1}, s_row)
            #   r_t     = (dW_cum_t + r_{t-1}) - dW_eff_t
            delta_plus_r = dW_cum + r_res
            y_unclamped = (w0_fp8_f + delta_plus_r) / s_gpu
            clamped_mask = y_unclamped.abs() > 448.0
            clamped_n = int(clamped_mask.sum().item())
            if clamped_n > 0:
                ever_clamped_mask.logical_or_(clamped_mask)
            del y_unclamped, clamped_mask
            layer_clamped_cum += clamped_n
            total_clamped_all_steps += clamped_n
            total_coords_all_steps += n_elem

            w_ef, dW_eff = fold_fp8_e4m3_rtn(w0_fp8_g, delta_plus_r, s_gpu)
            r_new = delta_plus_r - dW_eff
            del delta_plus_r

            cum_q_minus_theta.add_(dW_eff - dW_cum)
            sum_dw_eff.add_(dW_eff)
            sum_dw_cum.add_(dW_cum)

            # Per-step instantaneous stats (full-layer and probe_set)
            dw_t_sq = float((dW_cum * dW_cum).sum().item())
            iso_sq = iso_fac * dw_t_sq
            dw_eff_sq = float((dW_eff * dW_eff).sum().item())
            dot_val = float((dW_eff * dW_cum).sum().item())
            u0_leak = float(((dW_eff @ U0_g) ** 2).sum().item())
            zf = float(((dW_eff == 0.0) & (dW_cum.abs() > 0.0)).float().mean().item())
            flip_f = float((w_ef != w_prev).float().mean().item())

            sa = step_all[step_k]
            sa["sum_dw_true_sq"] += dw_t_sq
            sa["sum_iso_u0_sq"] += iso_sq
            sa["sum_dw_eff_sq"] += dw_eff_sq
            sa["sum_dot"] += dot_val
            sa["sum_u0_leak_sq"] += u0_leak
            sa["zero_fracs"].append(zf)
            sa["flip_fracs"].append(flip_f)
            if is_probe:
                sp = step_probe[step_k]
                sp["sum_dw_true_sq"] += dw_t_sq
                sp["sum_iso_u0_sq"] += iso_sq
                sp["sum_dw_eff_sq"] += dw_eff_sq
                sp["sum_dot"] += dot_val
                sp["sum_u0_leak_sq"] += u0_leak
                sp["zero_fracs"].append(zf)
                sp["flip_fracs"].append(flip_f)

            r_ratio = r_new.abs() / (448.0 * s_gpu)
            max_r_abs = float(r_new.abs().max().item())
            max_r_ratio = float(r_ratio.max().item())
            if layer_clamped_cum > 0:
                max_unclamped_r_ratio = float(r_ratio.masked_fill(ever_clamped_mask, 0.0).max().item())
            else:
                max_unclamped_r_ratio = max_r_ratio
            del r_ratio
            if max_r_abs > global_max_abs_r:
                global_max_abs_r = max_r_abs
            if max_r_ratio > global_max_r_over_clamp:
                global_max_r_over_clamp = max_r_ratio
            if max_unclamped_r_ratio > global_unclamped_max_r_over_clamp:
                global_unclamped_max_r_over_clamp = max_unclamped_r_ratio

            if step_k in HORIZONS:
                tele_err = float((cum_q_minus_theta + r_new).abs().max().item())
                iv = inv_by_k[step_k]
                iv["telescoping_max_abs_err"] = max(iv["telescoping_max_abs_err"], tele_err)
                iv["max_abs_r_t"] = max(iv["max_abs_r_t"], max_r_abs)
                iv["max_r_over_448_s_row"] = max(iv["max_r_over_448_s_row"], max_r_ratio)
                iv["unclamped_max_r_over_448_s_row"] = max(
                    iv["unclamped_max_r_over_448_s_row"], max_unclamped_r_ratio
                )
                iv["clamped_coords_cum"] += layer_clamped_cum
                iv["ever_clamped_coords"] += int(ever_clamped_mask.sum().item()) if layer_clamped_cum > 0 else 0
                iv["total_coords"] += n_elem
                iv["total_coords_steps_cum"] += n_elem * step_k

                # Telescoped mean-weight retention & leakage over s=1..step_k:
                # bar_eff - bar_cum = (1/K) sum (q_s - theta_s) = -r_K / K
                inv_k = 1.0 / float(step_k)
                bar_eff = sum_dw_eff * inv_k
                bar_cum = sum_dw_cum * inv_k
                bc_sq = float((bar_cum * bar_cum).sum().item())
                bc_iso = iso_fac * bc_sq
                be_sq = float((bar_eff * bar_eff).sum().item())
                b_dot = float((bar_eff * bar_cum).sum().item())
                b_u0 = float(((bar_eff @ U0_g) ** 2).sum().item())
                b_zf = float(((bar_eff == 0.0) & (bar_cum.abs() > 0.0)).float().mean().item())
                ba = bar_all[step_k]
                ba["sum_dw_true_sq"] += bc_sq
                ba["sum_iso_u0_sq"] += bc_iso
                ba["sum_dw_eff_sq"] += be_sq
                ba["sum_dot"] += b_dot
                ba["sum_u0_leak_sq"] += b_u0
                ba["zero_fracs"].append(b_zf)
                if is_probe:
                    bp = bar_probe[step_k]
                    bp["sum_dw_true_sq"] += bc_sq
                    bp["sum_iso_u0_sq"] += bc_iso
                    bp["sum_dw_eff_sq"] += be_sq
                    bp["sum_dot"] += b_dot
                    bp["sum_u0_leak_sq"] += b_u0
                    bp["zero_fracs"].append(b_zf)
                del bar_eff, bar_cum

                if step_k in ef_snaps_e4m3:
                    y_q_snap = (w_ef.float() / s_gpu).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    assert bool(torch.equal((y_q_snap.float() * s_gpu).to(torch.bfloat16), w_ef)), (
                        f"EF snapshot round-trip failed at {nm} K={step_k}"
                    )
                    if stage_snaps_to_disk:
                        _save_layer_snap_to_disk(y_q_snap, snap_dir, "ef", step_k, m_i)
                    else:
                        ef_snaps_e4m3[step_k][nm] = y_q_snap.cpu()
                    del y_q_snap
                if step_k == 100:
                    mod.weight.data = w_ef
                    bm_k100_cpu[nm] = bm_acc.cpu()

            w_prev = w_ef
            r_res = r_new
            del dW_cum, dW_eff

        del Q_gpu, U0_g, s_gpu, w0_fp8_g, w0_fp8_f, w_prev, bm_acc, r_res, cum_q_minus_theta, sum_dw_eff, sum_dw_cum, ever_clamped_mask
        if (m_i + 1) % 50 == 0 or (m_i + 1) == len(linears):
            print(
                f"  [PM-EF TRAJ] {m_i + 1}/{len(linears)} layers done "
                f"({time.perf_counter() - t_traj0:.1f}s) | unclamped_max|r/(448*s)|={global_unclamped_max_r_over_clamp:.5f} "
                f"all_max|r/(448*s)|={global_max_r_over_clamp:.5f} tele_err_k100={inv_by_k[100]['telescoping_max_abs_err']:.2e}",
                flush=True,
            )

    # Check Eq. (6) telescoping, unclamped residual bound (<= u_max/2 = 16/448 = 0.035714),
    # and clamped-ceiling fraction (< 1e-3); row-max weights pinned at +-448*s_row are logged.
    for k in HORIZONS:
        iv = inv_by_k[k]
        assert iv["telescoping_max_abs_err"] < 1e-4, (
            f"EF telescoping invariant violated at K={k}: {iv['telescoping_max_abs_err']}"
        )
        assert iv["unclamped_max_r_over_448_s_row"] <= (16.0 / 448.0) + 1e-3, (
            f"EF unclamped residual exceeded u_max/2=16*s_row at K={k}: {iv['unclamped_max_r_over_448_s_row']}"
        )
        clamped_frac_k = iv["clamped_coords_cum"] / max(1, iv["total_coords_steps_cum"])
        assert clamped_frac_k < 1e-3, (
            f"EF clamped coordinate fraction exceeded bound at K={k}: {clamped_frac_k}"
        )
        iv["telescoping_max_abs_err"] = float(f"{iv['telescoping_max_abs_err']:.4e}")
        iv["max_abs_r_t"] = float(f"{iv['max_abs_r_t']:.6e}")
        iv["max_r_over_448_s_row"] = round(float(iv["max_r_over_448_s_row"]), 6)
        iv["unclamped_max_r_over_448_s_row"] = round(float(iv["unclamped_max_r_over_448_s_row"]), 6)
        iv["ever_clamped_coord_frac"] = float(
            f"{(iv['ever_clamped_coords'] / max(1, iv['total_coords'])):.4e}"
        )
        iv["clamped_coord_frac"] = float(f"{clamped_frac_k:.4e}")

    # Finalize 1..100 per-step series
    all_fin = {t: _finalize_weight_acc(step_all[t], include_flip=True) for t in range(1, 101)}
    prb_fin = {t: _finalize_weight_acc(step_probe[t], include_flip=True) for t in range(1, 101)}

    ef_state["telescoping_invariants"] = {
        "global_max_abs_r_t": float(f"{global_max_abs_r:.6e}"),
        "global_max_r_over_448_s_row": round(float(global_max_r_over_clamp), 6),
        "global_unclamped_max_r_over_448_s_row": round(float(global_unclamped_max_r_over_clamp), 6),
        "theoretical_unclamped_max_r_over_448_s_row": round(16.0 / 448.0, 6),
        "total_clamped_coords_steps_1_to_100": int(total_clamped_all_steps),
        "clamped_coord_frac_steps_1_to_100": float(
            f"{(total_clamped_all_steps / max(1, total_coords_all_steps)):.4e}"
        ),
        "by_horizon": {str(k): inv_by_k[k] for k in HORIZONS},
    }
    ef_state["per_step_trajectory_1_to_100"] = {
        "all_layers_alpha": [all_fin[t]["alpha"] for t in range(1, 101)],
        "all_layers_D_raw": [all_fin[t]["D_raw"] for t in range(1, 101)],
        "all_layers_zero_frac": [all_fin[t]["zero_frac"] for t in range(1, 101)],
        "all_layers_flip_frac": [all_fin[t]["flip_frac_vs_prev"] for t in range(1, 101)],
        "probe_set_alpha": [prb_fin[t]["alpha"] for t in range(1, 101)],
        "probe_set_D_raw": [prb_fin[t]["D_raw"] for t in range(1, 101)],
        "probe_set_zero_frac": [prb_fin[t]["zero_frac"] for t in range(1, 101)],
        "probe_set_flip_frac": [prb_fin[t]["flip_frac_vs_prev"] for t in range(1, 101)],
    }

    def _build_horizon_weight_block(k: int) -> dict[str, Any]:
        return {
            "K": k,
            "instantaneous_all_layers": all_fin[k],
            "instantaneous_probe_set": prb_fin[k],
            "time_avg_1_to_K_all_layers": {
                "alpha_mean": round(float(np.mean([all_fin[t]["alpha"] for t in range(1, k + 1)])), 6),
                "D_raw_mean": round(float(np.mean([all_fin[t]["D_raw"] for t in range(1, k + 1)])), 6),
                "zero_frac_mean": round(float(np.mean([all_fin[t]["zero_frac"] for t in range(1, k + 1)])), 6),
                "u0_leak_sq_mean": float(f"{float(np.mean([all_fin[t]['u0_leak_sq'] for t in range(1, k + 1)])):.6e}"),
                "flip_frac_mean": round(float(np.mean([all_fin[t]["flip_frac_vs_prev"] for t in range(1, k + 1)])), 6),
            },
            "time_avg_1_to_K_probe_set": {
                "alpha_mean": round(float(np.mean([prb_fin[t]["alpha"] for t in range(1, k + 1)])), 6),
                "D_raw_mean": round(float(np.mean([prb_fin[t]["D_raw"] for t in range(1, k + 1)])), 6),
                "zero_frac_mean": round(float(np.mean([prb_fin[t]["zero_frac"] for t in range(1, k + 1)])), 6),
                "u0_leak_sq_mean": float(f"{float(np.mean([prb_fin[t]['u0_leak_sq'] for t in range(1, k + 1)])):.6e}"),
                "flip_frac_mean": round(float(np.mean([prb_fin[t]["flip_frac_vs_prev"] for t in range(1, k + 1)])), 6),
            },
            "telescoped_mean_weight_1_to_K_all_layers": _finalize_weight_acc(bar_all[k]),
            "telescoped_mean_weight_1_to_K_probe_set": _finalize_weight_acc(bar_probe[k]),
        }

    # Evaluate K=100 first (weights are already loaded in mod.weight.data on GPU).
    if "100" not in ef_state["horizons"]:
        t_ev = time.perf_counter()
        rec = _build_horizon_weight_block(100)
        rec.update(
            _eval_act_bf16_vs_fp8_base(
                model, controller, wt2_blocks, mmlu_items, choice_ids, pad_id, wt2_fp8_b, mmlu_fp8_b,
                eval_bs_bf16=eval_bs_bf16, device=device,
            )
        )
        rec["eval_elapsed_sec"] = round(time.perf_counter() - t_ev, 2)
        ef_state["horizons"]["100"] = rec
        atomic_write_json(ckpt_path, state)
        print(
            f"[SAVED] {ckpt_path} | [PM-EF K=100 Act_bf16] "
            f"all(alpha={rec['instantaneous_all_layers']['alpha']:.4f}, D_raw={rec['instantaneous_all_layers']['D_raw']:.4f}, "
            f"tavg_alpha={rec['time_avg_1_to_K_all_layers']['alpha_mean']:.4f}, tavg_D={rec['time_avg_1_to_K_all_layers']['D_raw_mean']:.4f}) | "
            f"probe(D_raw={rec['instantaneous_probe_set']['D_raw']:.4f}) | "
            f"MMLU={rec['mmlu_acc']:.4f} ({rec['mmlu_delta_acc_vs_fp8_base']:+.4f}) KLv={rec['mmlu_kl_vocab_vs_fp8_base']:.6f} "
            f"WT2 dPPL={rec['wikitext2_delta_ppl_vs_fp8_base']:+.5f}",
            flush=True,
        )

    if need_act_fp32:
        t_ev = time.perf_counter()
        act_f = _eval_act_fp32_vs_fp8_base(
            model, controller, mmlu_items, choice_ids, pad_id, mmlu_fp8_f,
            eval_bs_fp32=eval_bs_fp32, device=device, low_vram=low_vram,
        )
        act_f["eval_elapsed_sec"] = round(time.perf_counter() - t_ev, 2)
        ef_state["act_fp32_at_k100"] = act_f
        atomic_write_json(ckpt_path, state)
        print(
            f"[SAVED] {ckpt_path} | [PM-EF K=100 Act_fp32] "
            f"MMLU={act_f['mmlu_acc']:.4f} ({act_f['mmlu_delta_acc_vs_fp8_base']:+.4f}) "
            f"KL4={act_f['mmlu_kl_4way_vs_fp8_base']:.6f} KLv={act_f['mmlu_kl_vocab_vs_fp8_base']:.6f}",
            flush=True,
        )

    # Evaluate K in {1, 10, 50} from compact float8_e4m3fn snapshots and free immediately
    for k in (1, 10, 50):
        if str(k) in ef_state["horizons"]:
            ef_snaps_e4m3.pop(k, None)
            if stage_snaps_to_disk:
                shutil.rmtree(snap_dir / f"ef_K{k}", ignore_errors=True)
            continue
        t_ev = time.perf_counter()
        _load_and_delete_snap("ef", k, ef_snaps_e4m3, stage_snaps_to_disk, snap_dir, linears, fp8_scale_cpu, device=device)
        rec = _build_horizon_weight_block(k)
        rec.update(
            _eval_act_bf16_vs_fp8_base(
                model, controller, wt2_blocks, mmlu_items, choice_ids, pad_id, wt2_fp8_b, mmlu_fp8_b,
                eval_bs_bf16=eval_bs_bf16, device=device,
            )
        )
        rec["eval_elapsed_sec"] = round(time.perf_counter() - t_ev, 2)
        ef_state["horizons"][str(k)] = rec
        atomic_write_json(ckpt_path, state)
        print(
            f"[SAVED] {ckpt_path} | [PM-EF K={k:3d} Act_bf16] "
            f"all(alpha={rec['instantaneous_all_layers']['alpha']:.4f}, D_raw={rec['instantaneous_all_layers']['D_raw']:.4f}, "
            f"tavg_alpha={rec['time_avg_1_to_K_all_layers']['alpha_mean']:.4f}, tavg_D={rec['time_avg_1_to_K_all_layers']['D_raw_mean']:.4f}) | "
            f"probe(alpha={rec['instantaneous_probe_set']['alpha']:.4f}, D_raw={rec['instantaneous_probe_set']['D_raw']:.4f}) | "
            f"MMLU={rec['mmlu_acc']:.4f} ({rec['mmlu_delta_acc_vs_fp8_base']:+.4f}) KLv={rec['mmlu_kl_vocab_vs_fp8_base']:.6f} "
            f"WT2 dPPL={rec['wikitext2_delta_ppl_vs_fp8_base']:+.5f}",
            flush=True,
        )

    ef_state["total_elapsed_sec"] = round(time.perf_counter() - t_reg0, 2)
    _restore_dtype_and_weights(linears, backup_cpu)
    controller.assert_base_weights_unmodified()
    _assert_non_target_weights_unchanged(model, non_target_hashes)
    atomic_write_json(ckpt_path, state)
    del ef_snaps_e4m3, step_all, step_probe, bar_all, bar_probe
    gc.collect()
    torch.cuda.empty_cache()
    return bm_k100_cpu


@torch.no_grad()
def _run_fp8_frozen_dither(
    model: nn.Module,
    controller: BankAdapterController,
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    fp8_base_e4m3_cpu: dict[str, torch.Tensor],
    fp8_scale_cpu: dict[str, torch.Tensor],
    calib_cache: KfacCalibrationCache,
    pool: dict[str, dict[str, Any]],
    probe_set: set[str],
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
    wt2_fp8_b: dict[str, Any],
    mmlu_fp8_b: dict[str, Any],
    mmlu_fp8_f: dict[str, Any],
    *,
    eval_bs_bf16: int,
    eval_bs_fp32: int,
    low_vram: bool,
    stage_snaps_to_disk: bool,
    snap_dir: Path,
    tau7: float,
    k0: int,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
    state: dict[str, Any],
    non_target_hashes: dict[str, str],
) -> None:
    """Run Frozen Dither (Karnieli, 2026) across K in {1, 10, 50, 100}.

    - Draws `u_init ~ Uniform(0, 1)` once at step 0 (`seed + 777001 + m_i * 137`) and places
      each weight inside its `float8_e4m3fn` Voronoi rounding cell `[cell_lo, cell_hi]`
      around `W0_fp8` using adjacent grid midpoints and 1-ULP `nextafter`.
    - Checks `max_abs_diff == 0.0` for `Q_RTN^{fp8}(theta0_fd, s_row) == W0_fp8`.
    - At `K in {1, 10, 50, 100}`, exports `W_K = Q_RTN^{fp8}(theta0_fd + dW_cum_K, s_row)` and
      evaluates `Act_bf16` (WikiText-2 and MMLU-1000), full-layer and probe-set metrics, and
      `Act_fp32` at `K=100`.
    """
    print("\n--- [REGIME 2] Frozen Dither (Karnieli, 2026) ---", flush=True)
    t_reg0 = time.perf_counter()
    fd_state = state.setdefault(
        "fp8_frozen_dither",
        {
            "trainer_memory_pct_of_fp8_base": 400.0,
            "serving_memory_overhead_pct": 0.0,
            "horizons": {},
            "act_fp32_at_k100": {},
        },
    )
    need_horizons = [k for k in HORIZONS if str(k) not in fd_state["horizons"]]
    need_act_fp32 = not bool(fd_state.get("act_fp32_at_k100"))
    if not need_horizons and not need_act_fp32 and "step0_invariant" in fd_state:
        print("  [FROZEN-DITHER] Already complete in checkpoint; skipping.", flush=True)
        return

    full_grid, cell_lo_lut, cell_hi_lut = _get_e4m3_full_cells(device)
    # Exact powers-of-2 binade boundaries in float8_e4m3fn (2^-6 .. 2^8 = 0.015625 .. 256.0)
    binade_vals = torch.tensor([2.0 ** e for e in range(-6, 9)], device=device, dtype=torch.float32)
    is_binade_lut = torch.isin(full_grid.abs(), binade_vals)
    is_extreme_lut = full_grid.abs() == 448.0

    all_acc: dict[int, dict[str, Any]] = {k: _new_weight_acc() for k in HORIZONS}
    prb_acc: dict[int, dict[str, Any]] = {k: _new_weight_acc() for k in HORIZONS}
    snap_horizons = tuple(k for k in (1, 10, 50) if k in need_horizons)
    fd_snaps_e4m3: dict[int, dict[str, torch.Tensor]] = {k: {} for k in snap_horizons}

    step0_max_abs_diff = 0.0
    step0_total_coords = 0
    step0_binade_coords = 0
    step0_clamped_extremes = 0
    step0_u_means: list[float] = []

    t_traj0 = time.perf_counter()
    for m_i, (nm, mod) in enumerate(linears):
        pm = pool[nm]
        d_out, d_in, r_pool = pm["d_out"], pm["d_in"], pm["r_pool"]
        is_probe = nm in probe_set

        Q_gpu = pm["Q_null"].to(device=device, dtype=torch.float32)
        U0_g = calib_cache.get_u0_subspace(nm, k0=k0).to(device=device, dtype=torch.float32)
        k_eff = int(U0_g.shape[1])
        iso_fac = float(k_eff) / float(d_in)
        s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
        y0_e4m3 = fp8_base_e4m3_cpu[nm].to(device=device)
        y0_f = y0_e4m3.float()
        y0_f = torch.where(y0_f == 0.0, torch.zeros_like(y0_f), y0_f)
        w0_fp8_g = (y0_f * s_gpu).to(torch.bfloat16)
        w0_fp8_f = w0_fp8_g.float()

        # Map each weight to its index in the 253-point float8_e4m3fn grid
        idx = torch.searchsorted(full_grid, y0_f).clamp(0, 252)
        assert bool(torch.equal(full_grid[idx], y0_f)), f"W0_fp8/s_row not on E4M3 grid for {nm}"

        c_lo = cell_lo_lut[idx]
        c_hi = cell_hi_lut[idx]

        # Deterministic step-0 Frozen Dither placement inside [cell_lo, cell_hi]
        rng_fd = make_generator(seed + 777001 + m_i * 137, device=device)
        u_init = torch.rand((d_out, d_in), generator=rng_fd, device=device, dtype=torch.float32)
        y_fd = (c_lo + u_init * (c_hi - c_lo)).clamp(min=c_lo, max=c_hi)
        theta0_fd = y_fd * s_gpu

        # Check step-0 invariance: Q_RTN^{fp8}(theta0_fd, s_row) == W0_fp8.
        w_fd0, _ = quantize_fp8_e4m3_rtn(theta0_fd, scale=s_gpu)
        diff0 = float((w_fd0.float() - w0_fp8_f).abs().max().item())
        assert diff0 == 0.0, f"Frozen Dither step-0 invariant failed on {nm}: max_abs_diff={diff0}"
        step0_max_abs_diff = max(step0_max_abs_diff, diff0)
        step0_total_coords += d_out * d_in
        step0_u_means.append(float(u_init.mean().item()))
        # Count binade-boundary coordinates and +-448 extreme coordinates via 253-entry LUT
        step0_binade_coords += int(is_binade_lut[idx].sum().item())
        step0_clamped_extremes += int(is_extreme_lut[idx].sum().item())
        del idx, c_lo, c_hi, u_init, y_fd, w_fd0, y0_e4m3, y0_f

        # Step through the shared null-space update stream at K in {1, 10, 50, 100}
        bm_acc = torch.zeros((d_out, r_pool), dtype=torch.float32, device=device)
        k_prev = 0
        for k_next in HORIZONS:
            for step_k in range(k_prev + 1, k_next + 1):
                s_seed = seed + step_k * 100003 + m_i * 97
                B_k, M_k = _generate_step_bk_mk(
                    d_out, d_in, r_pool, 16, pm["sigma_w"], tau7, s_seed, device
                )
                bm_acc.addmm_(B_k, M_k)
                del B_k, M_k
            k_prev = k_next

            dW_cum = bm_acc @ Q_gpu
            w_fd_k, _ = quantize_fp8_e4m3_rtn(theta0_fd + dW_cum, scale=s_gpu)
            dW_eff = w_fd_k.float() - w0_fp8_f

            dw_t_sq = float((dW_cum * dW_cum).sum().item())
            iso_sq = iso_fac * dw_t_sq
            dw_eff_sq = float((dW_eff * dW_eff).sum().item())
            dot_val = float((dW_eff * dW_cum).sum().item())
            u0_leak = float(((dW_eff @ U0_g) ** 2).sum().item())
            zf = float(((dW_eff == 0.0) & (dW_cum.abs() > 0.0)).float().mean().item())

            aa = all_acc[k_next]
            aa["sum_dw_true_sq"] += dw_t_sq
            aa["sum_iso_u0_sq"] += iso_sq
            aa["sum_dw_eff_sq"] += dw_eff_sq
            aa["sum_dot"] += dot_val
            aa["sum_u0_leak_sq"] += u0_leak
            aa["zero_fracs"].append(zf)
            if is_probe:
                pa = prb_acc[k_next]
                pa["sum_dw_true_sq"] += dw_t_sq
                pa["sum_iso_u0_sq"] += iso_sq
                pa["sum_dw_eff_sq"] += dw_eff_sq
                pa["sum_dot"] += dot_val
                pa["sum_u0_leak_sq"] += u0_leak
                pa["zero_fracs"].append(zf)

            if k_next in fd_snaps_e4m3:
                y_q_snap = (w_fd_k.float() / s_gpu).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                assert bool(torch.equal((y_q_snap.float() * s_gpu).to(torch.bfloat16), w_fd_k)), (
                    f"FD snapshot round-trip failed at {nm} K={k_next}"
                )
                if stage_snaps_to_disk:
                    _save_layer_snap_to_disk(y_q_snap, snap_dir, "fd", k_next, m_i)
                else:
                    fd_snaps_e4m3[k_next][nm] = y_q_snap.cpu()
                del y_q_snap
            if k_next == 100:
                mod.weight.data = w_fd_k
            del dW_cum, dW_eff

        del Q_gpu, U0_g, s_gpu, w0_fp8_g, w0_fp8_f, theta0_fd, bm_acc
        if (m_i + 1) % 50 == 0 or (m_i + 1) == len(linears):
            print(
                f"  [FROZEN-DITHER TRAJ] {m_i + 1}/{len(linears)} layers done "
                f"({time.perf_counter() - t_traj0:.1f}s) | step0_max_diff={step0_max_abs_diff}",
                flush=True,
            )

    assert step0_max_abs_diff == 0.0
    fd_state["step0_invariant"] = {
        "max_abs_diff_vs_W0_fp8": step0_max_abs_diff,
        "n_coords_checked": int(step0_total_coords),
        "n_binade_boundary_coords": int(step0_binade_coords),
        "frac_binade_boundary_coords": round(float(step0_binade_coords / max(1, step0_total_coords)), 6),
        "n_extreme_448_coords": int(step0_clamped_extremes),
        "frac_extreme_448_coords": float(f"{(step0_clamped_extremes / max(1, step0_total_coords)):.4e}"),
        "mean_u_init": round(float(np.mean(step0_u_means)), 6),
    }

    # Evaluate K=100 first (already loaded in mod.weight.data).
    if "100" not in fd_state["horizons"]:
        t_ev = time.perf_counter()
        rec: dict[str, Any] = {
            "K": 100,
            "all_layers": _finalize_weight_acc(all_acc[100]),
            "probe_set": _finalize_weight_acc(prb_acc[100]),
        }
        rec.update(
            _eval_act_bf16_vs_fp8_base(
                model, controller, wt2_blocks, mmlu_items, choice_ids, pad_id, wt2_fp8_b, mmlu_fp8_b,
                eval_bs_bf16=eval_bs_bf16, device=device,
            )
        )
        rec["eval_elapsed_sec"] = round(time.perf_counter() - t_ev, 2)
        fd_state["horizons"]["100"] = rec
        atomic_write_json(ckpt_path, state)
        print(
            f"[SAVED] {ckpt_path} | [FROZEN-DITHER K=100 Act_bf16] "
            f"all(alpha={rec['all_layers']['alpha']:.4f}, D_raw={rec['all_layers']['D_raw']:.4f}, "
            f"zf={rec['all_layers']['zero_frac']:.4f}) | probe(D_raw={rec['probe_set']['D_raw']:.4f}) | "
            f"MMLU={rec['mmlu_acc']:.4f} ({rec['mmlu_delta_acc_vs_fp8_base']:+.4f}) KLv={rec['mmlu_kl_vocab_vs_fp8_base']:.6f} "
            f"WT2 dPPL={rec['wikitext2_delta_ppl_vs_fp8_base']:+.5f}",
            flush=True,
        )

    if need_act_fp32:
        t_ev = time.perf_counter()
        act_f = _eval_act_fp32_vs_fp8_base(
            model, controller, mmlu_items, choice_ids, pad_id, mmlu_fp8_f,
            eval_bs_fp32=eval_bs_fp32, device=device, low_vram=low_vram,
        )
        act_f["eval_elapsed_sec"] = round(time.perf_counter() - t_ev, 2)
        fd_state["act_fp32_at_k100"] = act_f
        atomic_write_json(ckpt_path, state)
        print(
            f"[SAVED] {ckpt_path} | [FROZEN-DITHER K=100 Act_fp32] "
            f"MMLU={act_f['mmlu_acc']:.4f} ({act_f['mmlu_delta_acc_vs_fp8_base']:+.4f}) "
            f"KL4={act_f['mmlu_kl_4way_vs_fp8_base']:.6f} KLv={act_f['mmlu_kl_vocab_vs_fp8_base']:.6f}",
            flush=True,
        )

    for k in (1, 10, 50):
        if str(k) in fd_state["horizons"]:
            fd_snaps_e4m3.pop(k, None)
            if stage_snaps_to_disk:
                shutil.rmtree(snap_dir / f"fd_K{k}", ignore_errors=True)
            continue
        t_ev = time.perf_counter()
        _load_and_delete_snap("fd", k, fd_snaps_e4m3, stage_snaps_to_disk, snap_dir, linears, fp8_scale_cpu, device=device)
        rec = {
            "K": k,
            "all_layers": _finalize_weight_acc(all_acc[k]),
            "probe_set": _finalize_weight_acc(prb_acc[k]),
        }
        rec.update(
            _eval_act_bf16_vs_fp8_base(
                model, controller, wt2_blocks, mmlu_items, choice_ids, pad_id, wt2_fp8_b, mmlu_fp8_b,
                eval_bs_bf16=eval_bs_bf16, device=device,
            )
        )
        rec["eval_elapsed_sec"] = round(time.perf_counter() - t_ev, 2)
        fd_state["horizons"][str(k)] = rec
        atomic_write_json(ckpt_path, state)
        print(
            f"[SAVED] {ckpt_path} | [FROZEN-DITHER K={k:3d} Act_bf16] "
            f"all(alpha={rec['all_layers']['alpha']:.4f}, D_raw={rec['all_layers']['D_raw']:.4f}, "
            f"zf={rec['all_layers']['zero_frac']:.4f}) | probe(D_raw={rec['probe_set']['D_raw']:.4f}) | "
            f"MMLU={rec['mmlu_acc']:.4f} ({rec['mmlu_delta_acc_vs_fp8_base']:+.4f}) KLv={rec['mmlu_kl_vocab_vs_fp8_base']:.6f} "
            f"WT2 dPPL={rec['wikitext2_delta_ppl_vs_fp8_base']:+.5f}",
            flush=True,
        )

    fd_state["total_elapsed_sec"] = round(time.perf_counter() - t_reg0, 2)
    _restore_dtype_and_weights(linears, backup_cpu)
    controller.assert_base_weights_unmodified()
    _assert_non_target_weights_unchanged(model, non_target_hashes)
    atomic_write_json(ckpt_path, state)
    del fd_snaps_e4m3, all_acc, prb_acc
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def _run_fp8_unfolded_k100_sanity(
    model: nn.Module,
    controller: BankAdapterController,
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    fp8_base_e4m3_cpu: dict[str, torch.Tensor],
    fp8_scale_cpu: dict[str, torch.Tensor],
    calib_cache: KfacCalibrationCache,
    pool: dict[str, dict[str, Any]],
    probe_set: set[str],
    bm_k100_cpu: dict[str, torch.Tensor],
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
    wt2_fp8_b: dict[str, Any],
    mmlu_fp8_b: dict[str, Any],
    mmlu_fp8_f: dict[str, Any],
    *,
    eval_bs_bf16: int,
    eval_bs_fp32: int,
    low_vram: bool,
    k0: int,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
    state: dict[str, Any],
    non_target_hashes: dict[str, str],
) -> None:
    """Same-run parity check for `fp8_unfolded_fp32_bank` at K=100 under `Act_bf16` and `Act_fp32`."""
    print("\n--- [REGIME 3] Unfolded fp32 Bank Parity Check at FP8 K=100 (Act_bf16 and Act_fp32) ---", flush=True)
    u_state = state.setdefault("fp8_unfolded_fp32_bank_k100", {})
    if "act_bf16" in u_state and "act_fp32" in u_state and "all_layers" in u_state:
        print("  [UNFOLDED-K100] Already complete in checkpoint; skipping.", flush=True)
        return

    t0 = time.perf_counter()
    _load_e4m3_snapshot_to_model(linears, fp8_base_e4m3_cpu, fp8_scale_cpu, device=device)
    unf_bank = controller.init_bank(
        rank=2, mode="static", init_gate_logit=2.0, scale_mult=2.0,
        min_rank=2, allowed_ranks=(0, 2, 16, 256), seed=seed, device=device,
    )
    all_acc = _new_weight_acc()
    prb_acc = _new_weight_acc()
    for nm, _ in linears:
        pm = pool[nm]
        Q_gpu = pm["Q_null"].to(device=device, dtype=torch.float32)
        bm_g = bm_k100_cpu[nm].to(device=device, dtype=torch.float32)
        U0_g = calib_cache.get_u0_subspace(nm, k0=k0).to(device=device, dtype=torch.float32)
        st = unf_bank.modules[nm]
        st.rank = 0
        st.A = torch.zeros(0, pm["d_in"], dtype=torch.float32, device=device)
        st.B = torch.zeros(pm["d_out"], 0, dtype=torch.float32, device=device)
        st.bank_A = Q_gpu
        st.bank_B = bm_g
        st.bank_scales = torch.ones(pm["r_pool"], dtype=torch.float32, device=device)
        st.invalidate_zero_cache()

        # Factored Frobenius norm and U_0 leak via Q_null @ U_0 without dense [d_out, d_in].
        # Since Q_null has orthonormal rows, ||bm_g @ Q_gpu||_F^2 == ||bm_g||_F^2.
        dw_t_sq = float((bm_g * bm_g).sum().item())
        iso_sq = (float(U0_g.shape[1]) / float(pm["d_in"])) * dw_t_sq
        u0_leak = float(((bm_g @ (Q_gpu @ U0_g)) ** 2).sum().item())
        for acc_d in (all_acc, prb_acc) if nm in probe_set else (all_acc,):
            acc_d["sum_dw_true_sq"] += dw_t_sq
            acc_d["sum_iso_u0_sq"] += iso_sq
            acc_d["sum_dw_eff_sq"] += dw_t_sq
            acc_d["sum_dot"] += dw_t_sq
            acc_d["sum_u0_leak_sq"] += u0_leak
            acc_d["zero_fracs"].append(0.0)
        del U0_g

    u_state["all_layers"] = _finalize_weight_acc(all_acc)
    u_state["probe_set"] = _finalize_weight_acc(prb_acc)

    if "act_bf16" not in u_state:
        u_state["act_bf16"] = _eval_act_bf16_vs_fp8_base(
            model, controller, wt2_blocks, mmlu_items, choice_ids, pad_id, wt2_fp8_b, mmlu_fp8_b,
            eval_bs_bf16=eval_bs_bf16, device=device, bank=unf_bank,
        )
        atomic_write_json(ckpt_path, state)
        ab = u_state["act_bf16"]
        print(
            f"[SAVED] {ckpt_path} | [UNFOLDED K=100 Act_bf16] "
            f"MMLU={ab['mmlu_acc']:.4f} ({ab['mmlu_delta_acc_vs_fp8_base']:+.4f}) "
            f"KLv={ab['mmlu_kl_vocab_vs_fp8_base']:.6f} WT2 dPPL={ab['wikitext2_delta_ppl_vs_fp8_base']:+.5f}",
            flush=True,
        )

    if "act_fp32" not in u_state:
        u_state["act_fp32"] = _eval_act_fp32_vs_fp8_base(
            model, controller, mmlu_items, choice_ids, pad_id, mmlu_fp8_f,
            eval_bs_fp32=eval_bs_fp32, device=device, low_vram=low_vram, bank=unf_bank,
        )
        atomic_write_json(ckpt_path, state)
        af = u_state["act_fp32"]
        print(
            f"[SAVED] {ckpt_path} | [UNFOLDED K=100 Act_fp32] "
            f"MMLU={af['mmlu_acc']:.4f} ({af['mmlu_delta_acc_vs_fp8_base']:+.4f}) "
            f"KL4={af['mmlu_kl_4way_vs_fp8_base']:.6f} KLv={af['mmlu_kl_vocab_vs_fp8_base']:.6f}",
            flush=True,
        )

    u_state["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    del unf_bank
    _restore_dtype_and_weights(linears, backup_cpu)
    controller.assert_base_weights_unmodified()
    _assert_non_target_weights_unchanged(model, non_target_hashes)
    atomic_write_json(ckpt_path, state)
    gc.collect()
    torch.cuda.empty_cache()


def run_for_model(
    tag: str,
    *,
    out_dir: Path,
    calib_dir: Path,
    tau7: float,
    k0: int,
    seed: int,
    n_mmlu: int,
    q_chunk: int,
    resume: bool,
    clear_hf_cache: bool,
    device: torch.device,
    runtime_info: dict[str, Any],
    code_sha256: str,
    script_sha256: str,
) -> None:
    ckpt_path = out_dir / f"{tag}.json"
    state: dict[str, Any] = (
        json.loads(ckpt_path.read_text(encoding="utf-8")) if (resume and ckpt_path.exists()) else {}
    )
    if resume and state.get("completed") is True:
        print(f"\n[SKIP] {tag} already marked completed=True in {ckpt_path}", flush=True)
        return

    t_mod0 = time.perf_counter()
    print(f"\n======================================================================", flush=True)
    print(f"[MODEL START] {tag} | ckpt={ckpt_path}", flush=True)
    print(f"======================================================================", flush=True)

    spec: ModelSpec = MODEL_SPECS[tag]
    model, tokenizer, model_meta = load_real_or_tiny_model(spec, device=device, dry_run=False, q_chunk=q_chunk)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    gpu_vram_gb = float(runtime_info.get("gpu_vram_gb", 0.0))
    low_vram = gpu_vram_gb < 38.0
    if low_vram:
        _offload_unused_visual_towers(model)
        eval_bs_bf16 = spec.l4_eval_bs
        eval_bs_fp32 = 1 if tag == "qwen35_9b" else 2
    else:
        eval_bs_bf16 = 16
        eval_bs_fp32 = 1 if tag == "qwen35_9b" else 4

    # Detect host RAM (GB); stage FP8 snapshots to local disk if host RAM < 70 GB
    try:
        total_ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024.0 ** 3)
    except Exception:
        total_ram_gb = 80.0
    stage_snaps_to_disk = total_ram_gb < 70.0
    snap_dir = Path(tempfile.gettempdir()) / f"ef_fd_snaps_{tag}"
    print(
        f"  [ENV] gpu_vram_gb={gpu_vram_gb:.1f} low_vram={low_vram} "
        f"host_ram_gb={total_ram_gb:.1f} stage_snaps_to_disk={stage_snaps_to_disk} "
        f"eval_bs_bf16={eval_bs_bf16} eval_bs_fp32={eval_bs_fp32}",
        flush=True,
    )

    calib_path = calib_dir / f"calib_cache_{tag}_T3.0.pt"
    assert calib_path.exists(), f"Missing calibration cache: {calib_path}"
    calib_cache = KfacCalibrationCache.load(calib_path, device="cpu")

    controller = attach_unfolded_bank_adapters(model, freeze_base=True, record_fingerprints=True)
    controller.set_adapter_enabled(False)
    linears = iter_target_linears(model)
    backup_cpu = backup_base_weights_cpu(linears)
    non_target_hashes = _hash_non_target_weights(model)

    state["model_tag"] = tag
    state["code_sha256"] = code_sha256
    state["script_sha256"] = script_sha256
    state["config"] = {
        "seed": seed,
        "tau7": tau7,
        "pool_rank": 256,
        "k0": k0,
        "n_mmlu": n_mmlu,
        "q_chunk": q_chunk,
        "eval_bs_bf16": eval_bs_bf16,
        "eval_bs_fp32": eval_bs_fp32,
        "horizons": list(HORIZONS),
        "frozen_dither_seed_formula": "seed + 777001 + m_i * 137",
        "step_seed_formula": "seed + step_k * 100003 + m_i * 97",
    }
    state["runtime"] = runtime_info
    state["model_meta"] = model_meta

    try:
        wt2_blocks, wt2_meta = load_wikitext2_test_blocks(
            tokenizer, seq_len=1024, max_blocks=0, dry_run=False, model_key=tag
        )
        mmlu_items, choice_ids, mmlu_meta = load_mmlu_1000_stratified(
            tokenizer, n_items=n_mmlu, max_len=1024, seed=seed, dry_run=False, model_key=tag
        )
        state["wikitext2_meta"] = wt2_meta
        state["mmlu_meta"] = mmlu_meta

        # Precompute exact W_0^{fp8} (bit-identical to quantize_fp8_e4m3_rtn)
        fp8_base_e4m3_cpu, fp8_scale_cpu, max_fp8_err = _build_fp8_base_e4m3_cpu(linears, backup_cpu)

        # Base W_0^{fp8} reference evaluations (needed in memory for KL metrics)
        print("\n--- [Regime 0] FP8 Base Reference (Act_bf16 and Act_fp32) ---", flush=True)
        t_b0 = time.perf_counter()
        _load_e4m3_snapshot_to_model(linears, fp8_base_e4m3_cpu, fp8_scale_cpu, device=device)
        with controller.base_only():
            wt2_fp8_b = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
            mmlu_fp8_b = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
        with controller.base_only(), _strict_fp32_ctx(model, low_vram=low_vram):
            mmlu_fp8_f = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
        kl_act_floor = compute_mmlu_kl_metrics(mmlu_fp8_f, mmlu_fp8_b)

        # Restore W_0^{bf16} before build_nullspace_pool so sigma_w matches run_weight_laws.py.
        _restore_dtype_and_weights(linears, backup_cpu)
        controller.assert_base_weights_unmodified()
        _assert_non_target_weights_unchanged(model, non_target_hashes)

        state["fp8_base_sanity"] = {
            "max_abs_weight_diff_Wfp8_vs_Wbf16": round(max_fp8_err, 6),
            "Wfp8_ActBf16": {
                "wikitext2_ppl": wt2_fp8_b["ppl"],
                "mmlu_acc": mmlu_fp8_b["acc"],
            },
            "Wfp8_ActFp32": {
                "mmlu_acc": mmlu_fp8_f["acc"],
                "act_floor_on_Wfp8_KLv": kl_act_floor["kl_vocab_mean"],
                "act_floor_on_Wfp8_KL4": kl_act_floor["kl_4way_mean"],
            },
            "elapsed_sec": round(time.perf_counter() - t_b0, 2),
        }
        atomic_write_json(ckpt_path, state)
        print(
            f"[SAVED] {ckpt_path} | [FP8-BASE {tag}] "
            f"WT2={wt2_fp8_b['ppl']:.6f} | MMLU_bf16={mmlu_fp8_b['acc']:.4f} | "
            f"MMLU_fp32={mmlu_fp8_f['acc']:.4f} | act_floor_KLv={kl_act_floor['kl_vocab_mean']:.6f}",
            flush=True,
        )

        # Build deterministic null-space pool matching run_weight_laws.py.
        pool, pool_meta = build_nullspace_pool(linears, calib_cache, pool_rank=256, k0=k0, seed=seed)
        probe_set = set(name for i, (name, _) in enumerate(linears) if i % max(1, len(linears) // 16) == 0)
        probe_suffixes = Counter(nm.rsplit(".", 1)[-1] for nm in probe_set)
        all_suffixes = Counter(nm.rsplit(".", 1)[-1] for nm, _ in linears)
        state["nullspace_pool_meta"] = pool_meta
        state["probe_set_meta"] = {
            "n_layers_total": len(linears),
            "n_probe_layers": len(probe_set),
            "all_layer_suffix_counts": dict(sorted(all_suffixes.items())),
            "probe_layer_suffix_counts": dict(sorted(probe_suffixes.items())),
        }

        # 1. Stateful Fair Cast Error-Feedback (Eq. 6)
        bm_k100_cpu = _run_fp8_error_feedback(
            model=model, controller=controller, linears=linears, backup_cpu=backup_cpu,
            fp8_base_e4m3_cpu=fp8_base_e4m3_cpu, fp8_scale_cpu=fp8_scale_cpu,
            calib_cache=calib_cache, pool=pool, probe_set=probe_set,
            wt2_blocks=wt2_blocks, mmlu_items=mmlu_items, choice_ids=choice_ids, pad_id=pad_id,
            wt2_fp8_b=wt2_fp8_b, mmlu_fp8_b=mmlu_fp8_b, mmlu_fp8_f=mmlu_fp8_f,
            eval_bs_bf16=eval_bs_bf16, eval_bs_fp32=eval_bs_fp32,
            low_vram=low_vram, stage_snaps_to_disk=stage_snaps_to_disk, snap_dir=snap_dir,
            tau7=tau7, k0=k0, seed=seed, device=device,
            ckpt_path=ckpt_path, state=state, non_target_hashes=non_target_hashes,
        )

        # 2. Frozen Dither
        _run_fp8_frozen_dither(
            model=model, controller=controller, linears=linears, backup_cpu=backup_cpu,
            fp8_base_e4m3_cpu=fp8_base_e4m3_cpu, fp8_scale_cpu=fp8_scale_cpu,
            calib_cache=calib_cache, pool=pool, probe_set=probe_set,
            wt2_blocks=wt2_blocks, mmlu_items=mmlu_items, choice_ids=choice_ids, pad_id=pad_id,
            wt2_fp8_b=wt2_fp8_b, mmlu_fp8_b=mmlu_fp8_b, mmlu_fp8_f=mmlu_fp8_f,
            eval_bs_bf16=eval_bs_bf16, eval_bs_fp32=eval_bs_fp32,
            low_vram=low_vram, stage_snaps_to_disk=stage_snaps_to_disk, snap_dir=snap_dir,
            tau7=tau7, k0=k0, seed=seed, device=device,
            ckpt_path=ckpt_path, state=state, non_target_hashes=non_target_hashes,
        )

        # 3. Unfolded fp32 Bank K=100 Parity Check (Act_bf16 and Act_fp32)
        _run_fp8_unfolded_k100_sanity(
            model=model, controller=controller, linears=linears, backup_cpu=backup_cpu,
            fp8_base_e4m3_cpu=fp8_base_e4m3_cpu, fp8_scale_cpu=fp8_scale_cpu,
            calib_cache=calib_cache, pool=pool, probe_set=probe_set,
            bm_k100_cpu=bm_k100_cpu,
            wt2_blocks=wt2_blocks, mmlu_items=mmlu_items, choice_ids=choice_ids, pad_id=pad_id,
            wt2_fp8_b=wt2_fp8_b, mmlu_fp8_b=mmlu_fp8_b, mmlu_fp8_f=mmlu_fp8_f,
            eval_bs_bf16=eval_bs_bf16, eval_bs_fp32=eval_bs_fp32, low_vram=low_vram,
            k0=k0, seed=seed, device=device,
            ckpt_path=ckpt_path, state=state, non_target_hashes=non_target_hashes,
        )

        state["vram_stats_gb"] = get_vram_stats_gb()
        state["total_model_elapsed_sec"] = round(time.perf_counter() - t_mod0, 2)
        state["completed"] = True
        file_sha = atomic_write_json(ckpt_path, state)
        write_sha256sums(out_dir)
        print(
            f"[SAVED] {ckpt_path} | [MODEL COMPLETE {tag}] sha256={file_sha[:16]} "
            f"elapsed={state['total_model_elapsed_sec']:.1f}s",
            flush=True,
        )
        shutil.rmtree(snap_dir, ignore_errors=True)
        # Clear downloaded HF model weights cache after completion on low-disk VMs
        if clear_hf_cache:
            hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
            if hf_hub.exists():
                for d in hf_hub.glob("models--*"):
                    shutil.rmtree(d, ignore_errors=True)
                print(f"  [DISK] Cleared HF model weight cache in {hf_hub}", flush=True)
    finally:
        controller.detach()
        shutil.rmtree(snap_dir, ignore_errors=True)
        del backup_cpu, model, calib_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stateful Fair Cast error-feedback (Eq. 6) and Frozen Dither evaluation on FP8-E4M3 K=1..100."
    )
    ap.add_argument("--models", type=str, default="qwen7b,llama8b,qwen35_9b")
    ap.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "fp8_exports"))
    ap.add_argument("--calib-dir", type=str, default=str(REPO_ROOT / "results" / "calib_cache"))
    ap.add_argument("--tau7", type=float, default=15.0)
    ap.add_argument("--k0", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-mmlu", type=int, default=1000)
    ap.add_argument("--q-chunk", type=int, default=256)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--clear-hf-cache", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib_dir = Path(args.calib_dir)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    runtime_info = configure_deterministic_runtime(seed=args.seed, q_chunk=args.q_chunk)
    code_sha256 = compute_repo_code_sha256()
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    print(
        f"[FP8-EXPORTS RUNTIME] models={models} code_sha256={code_sha256[:16]} "
        f"script_sha256={script_sha256[:16]} runtime={json.dumps(runtime_info)}",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for LLM evaluation"

    for tag in models:
        run_for_model(
            tag,
            out_dir=out_dir,
            calib_dir=calib_dir,
            tau7=args.tau7,
            k0=args.k0,
            seed=args.seed,
            n_mmlu=args.n_mmlu,
            q_chunk=args.q_chunk,
            resume=args.resume,
            clear_hf_cache=args.clear_hf_cache,
            device=device,
            runtime_info=runtime_info,
            code_sha256=code_sha256,
            script_sha256=script_sha256,
        )

    sums = write_sha256sums(out_dir)
    print(f"\n[DONE] Completed models={models} sha256sums={json.dumps(sums)}", flush=True)


if __name__ == "__main__":
    main()
