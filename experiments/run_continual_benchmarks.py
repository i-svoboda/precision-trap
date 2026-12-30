"""FP8 weight-grid isolation, continual adaptation (Dolly-15k & CL4), and serving latency runner.

Evaluates four benchmark suites on pretrained LLMs using decontaminated FineWeb-Edu `U_0/G_0/C_0` caches:
  1. FP8 isolation and long-horizon folding: OCP FP8-E4M3 (`torch.float8_e4m3fn` with per-row E8M0
     scale) vs. `W_bf16` isolation under `Act_bf16` and `Act_fp32`; persistent-master Fair Cast SR
     (`K=1..500`, `tau_7=15.0`); and OCP FP8-E4M3 continual folding (`K in {1, 10, 50, 100}`) from
     a shared `W_0^{fp8}` base.
  2. Eight-task Dolly-15k continual adaptation (`8x25=200` AdamW steps, `lr=3e-4`, `r=16`, zero
     13-gram overlap): task-boundary RTN, persistent-master SR, and fixed-rank unfolded fp32
     consolidation (`r=16` SVD, `r=16` K-FAC, `r=32` K-FAC).
  3. Three-seed four-task continual classification (CL4; seeds `42, 43, 44`, `ARC-Challenge`,
     `BoolQ`, `SST-2`, `AG-News`, zero 13-gram overlap with MMLU-1000 and WikiText-2): reports
     the 4x4 accuracy matrix `R_{t,j}`, final average accuracy (ACC), learning accuracy (LA),
     backward transfer (BWT), MMLU-1000, WikiText-2, and `U_0` leakage on bf16 and FP8 tracks.
  4. Serving VRAM and `torch.compile` latency: A100 VRAM, prefill (`BS=1, L=1024`), 64-token
     KV-cached decode, and compiled single-token (`L=1`) latency comparing `base_bf16` and
     minimal-dispatch static unfolded linear layers (`r=16, 32`).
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
from precision_trap.kfac import KfacCalibrationCache, LowRankIsotropicMetric  # noqa: E402
from precision_trap.adapter_state import (  # noqa: E402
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
from experiments.run_activation_isolation import (  # noqa: E402
    DOLLY_CATEGORIES,
    _assert_non_target_weights_unchanged,
    _collate_sft_batch,
    _compute_sft_ce_loss,
    _generate_step_bk_mk,
    _hash_non_target_weights,
    _strict_fp32_text_execution,
    build_nullspace_pool,
    eval_dolly_tasks_val_nll,
    load_decontaminated_dolly_tasks,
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


# ---------------------------------------------------------------------------
# Exact OCP FP8-E4M3 (`torch.float8_e4m3fn`, E8M0 Power-of-Two Per-Row Scale)
# ---------------------------------------------------------------------------

_E4M3_POS_GRID_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_e4m3_pos_grid(device: torch.device) -> torch.Tensor:
    g = _E4M3_POS_GRID_CACHE.get(device)
    if g is None:
        g = torch.arange(127, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn).float()
        _E4M3_POS_GRID_CACHE[device] = g
    return g


@torch.no_grad()
def _e8m0_row_scale(w_fp32: torch.Tensor) -> torch.Tensor:
    """Power-of-two per-row E8M0 scale mapping row amax into [224, 448] (exact in bf16)."""
    amax = w_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    exp = torch.ceil(torch.log2(amax / 448.0))
    return torch.pow(2.0, exp)


@torch.no_grad()
def quantize_fp8_e4m3_rtn(w_fp32: torch.Tensor, scale: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact OCP `float8_e4m3fn` per-row E8M0-scaled RTN, stored losslessly in `bf16`."""
    wf = w_fp32.float()
    s = _e8m0_row_scale(wf) if scale is None else scale
    y = (wf / s).clamp(-448.0, 448.0)
    y_q = y.to(torch.float8_e4m3fn).float()
    return (y_q * s).to(torch.bfloat16), s


@torch.no_grad()
def quantize_fp8_e4m3_sr(
    w_fp32: torch.Tensor,
    *,
    rng: torch.Generator,
    scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact unbiased Stochastic Rounding onto the 127-point `float8_e4m3fn` grid (incl. subnormals)."""
    wf = w_fp32.float()
    s = _e8m0_row_scale(wf) if scale is None else scale
    y = (wf / s).clamp(-448.0, 448.0)
    ax = y.abs()
    grid = _get_e4m3_pos_grid(wf.device)
    hi_idx = torch.searchsorted(grid, ax).clamp(min=1, max=126)
    lo = grid[hi_idx - 1]
    hi = grid[hi_idx]
    frac = ((ax - lo) / (hi - lo).clamp(min=1e-30)).clamp(0.0, 1.0)
    u = torch.rand(wf.shape, generator=rng, dtype=torch.float32, device=wf.device)
    out_abs = torch.where(u < frac, hi, lo)
    y_sr = torch.sign(y) * out_abs
    y_sr = torch.where(ax == 0.0, torch.zeros_like(y_sr), y_sr)
    return (y_sr * s).to(torch.bfloat16), s


@torch.no_grad()
def fold_fp8_e4m3_rtn(w_cur_bf16: torch.Tensor, delta_w: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w_sum = w_cur_bf16.float() + delta_w.to(device=w_cur_bf16.device, dtype=torch.float32)
    w_new, _ = quantize_fp8_e4m3_rtn(w_sum, scale=scale)
    return w_new, w_new.float() - w_cur_bf16.float()


@torch.no_grad()
def fold_fp8_e4m3_sr(
    w_cur_bf16: torch.Tensor,
    delta_w: torch.Tensor,
    scale: torch.Tensor,
    *,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    w_sum = w_cur_bf16.float() + delta_w.to(device=w_cur_bf16.device, dtype=torch.float32)
    w_new, _ = quantize_fp8_e4m3_sr(w_sum, rng=rng, scale=scale)
    return w_new, w_new.float() - w_cur_bf16.float()


# ---------------------------------------------------------------------------
# Dense-Free Fixed-Rank fp32 Bank Consolidation (SVD & K-FAC Metric-Aligned)
# ---------------------------------------------------------------------------

@torch.no_grad()
def consolidate_fp32_bank_fixed_rank(
    bank_B: torch.Tensor,
    bank_A: torch.Tensor,
    new_B_scaled: torch.Tensor,
    new_A: torch.Tensor,
    *,
    max_rank: int,
    mode: str,
    U0_gpu: Optional[torch.Tensor] = None,
    G_metric: Optional[LowRankIsotropicMetric] = None,
    C_metric: Optional[LowRankIsotropicMetric] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense-free consolidation of `X = bank_B @ bank_A + new_B_scaled @ new_A` into a
    fixed-rank `r <= max_rank` unfolded fp32 bank `(B_out, A_out, ones(r))` preserving
    `A_out @ U_0 = 0` at `O(1)` memory regardless of task count `T`.

    - `mode == "svd"`: Frobenius-optimal rank-`max_rank` truncation via thin QR and small SVD.
    - `mode == "kfac"`: K-FAC metric-aligned truncation minimizing
      `||G_0^{1/2} (X - B_out A_out) C_0^{1/2}||_F^2`.
    """
    B_cat = torch.cat([bank_B, new_B_scaled], dim=1).float() if bank_B.shape[1] > 0 else new_B_scaled.float()
    A_cat = torch.cat([bank_A, new_A], dim=0).float() if bank_A.shape[0] > 0 else new_A.float()
    r_tot = int(B_cat.shape[1])
    if r_tot <= max_rank:
        A_out = A_cat.contiguous()
        if U0_gpu is not None:
            A_out = A_out - (A_out @ U0_gpu) @ U0_gpu.T
        return B_cat.contiguous(), A_out.contiguous(), torch.ones(r_tot, dtype=torch.float32, device=B_cat.device)

    use_kfac = (mode == "kfac") and (G_metric is not None) and (C_metric is not None)
    if use_kfac:
        assert G_metric is not None and C_metric is not None
        Bw = G_metric.apply_sqrt(B_cat)        # [d_out, r_tot]
        AwT = C_metric.apply_sqrt(A_cat.T)     # [d_in, r_tot]
    else:
        Bw = B_cat
        AwT = A_cat.T

    Q_b, R_b = torch.linalg.qr(Bw, mode="reduced")
    Q_a, R_a = torch.linalg.qr(AwT, mode="reduced")
    core = R_b @ R_a.T  # [r_tot, r_tot]
    U_c, S_c, Vh_c = torch.linalg.svd(core, full_matrices=False)
    r_keep = min(int(max_rank), int(S_c.shape[0]))
    B_w_new = (Q_b @ U_c[:, :r_keep]) * S_c[:r_keep].unsqueeze(0)
    A_w_new_T = Q_a @ Vh_c[:r_keep, :].T  # [d_in, r_keep]

    if use_kfac:
        assert G_metric is not None and C_metric is not None
        B_out = G_metric.apply_inv_sqrt(B_w_new)
        A_out = C_metric.apply_inv_sqrt(A_w_new_T).T
    else:
        B_out = B_w_new
        A_out = A_w_new_T.T

    # Two-pass CGS re-projection onto U_0^perp to eliminate fp32 rounding drift (< 1e-6)
    if U0_gpu is not None:
        for _ in range(2):
            A_out = A_out - (A_out @ U0_gpu) @ U0_gpu.T

    return (
        B_out.contiguous(),
        A_out.contiguous(),
        torch.ones(r_keep, dtype=torch.float32, device=B_out.device),
    )


# ---------------------------------------------------------------------------
# OCP FP8-E4M3 Isolation, Persistent-Master SR, and FP8 Horizon Folding
# ---------------------------------------------------------------------------

def run_fp8_isolation_and_master(
    model: nn.Module,
    controller: BankAdapterController,
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    calib_cache: KfacCalibrationCache,
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
    base_wt2: dict[str, Any],
    base_mmlu: dict[str, Any],
    ref_fp32_mmlu: Optional[dict[str, Any]],
    *,
    eval_bs_bf16: int,
    eval_bs_fp32: int,
    tau7: float,
    k0: int,
    device: torch.device,
    seed: int,
    ckpt_path: Path,
    state: dict[str, Any],
    non_target_hashes: dict[str, str],
) -> dict[str, Any]:
    print("\n--- [FP8-ISO] OCP FP8-E4M3 Weight-Grid Isolation, Persistent-Master SR, and FP8 K=1..100 ---", flush=True)
    c1 = state.setdefault(
        "pillar_c1_fp8_and_master",
        {
            "fp8_weight_grid_isolation": {},
            "bf16_persistent_master_k500": {},
            "fp8_continual_k100": {},
        },
    )

    # Precompute deterministic per-row E8M0-scaled FP8-E4M3 base weights on CPU
    fp8_base_cpu: dict[str, torch.Tensor] = {}
    fp8_scale_cpu: dict[str, torch.Tensor] = {}
    max_fp8_err = 0.0
    for name, _ in linears:
        w_f = backup_cpu[name].float()
        w_q, s_row = quantize_fp8_e4m3_rtn(w_f)
        fp8_base_cpu[name] = w_q.cpu()
        fp8_scale_cpu[name] = s_row.cpu()
        err = float((w_f - w_q.float()).abs().max().item())
        if err > max_fp8_err:
            max_fp8_err = err

    # 1a. W_fp8_e4m3 vs W_bf16 weight-grid isolation (Act_bf16 and Act_fp32)
    if not c1["fp8_weight_grid_isolation"]:
        t0 = time.perf_counter()
        _restore_dtype_and_weights(linears, fp8_base_cpu)
        with controller.base_only():
            wt2_fp8_b = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
            mmlu_fp8_b = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
        kl_fp8_bf16act = compute_mmlu_kl_metrics(base_mmlu, mmlu_fp8_b)

        iso_rec: dict[str, Any] = {
            "max_abs_weight_diff_Wfp8_vs_Wbf16": round(max_fp8_err, 6),
            "Wfp8_ActBf16": {
                "wikitext2_ppl": wt2_fp8_b["ppl"],
                "wikitext2_delta_ppl_vs_Wbf16": round(wt2_fp8_b["ppl"] - base_wt2["ppl"], 6),
                "mmlu_acc": mmlu_fp8_b["acc"],
                "mmlu_delta_acc_vs_Wbf16": kl_fp8_bf16act["delta_acc"],
                "mmlu_kl_vocab_vs_Wbf16": kl_fp8_bf16act["kl_vocab_mean"],
                "mmlu_kl_4way_vs_Wbf16": kl_fp8_bf16act["kl_4way_mean"],
            },
        }
        if ref_fp32_mmlu is not None:
            with controller.base_only(), _strict_fp32_text_execution(model):
                wt2_fp8_f = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_fp32, device=device)
                mmlu_fp8_f = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
            kl_fp8_fp32act = compute_mmlu_kl_metrics(ref_fp32_mmlu, mmlu_fp8_f)
            kl_fp8_actfloor = compute_mmlu_kl_metrics(mmlu_fp8_f, mmlu_fp8_b)
            iso_rec["Wfp8_ActFp32"] = {
                "wikitext2_ppl": wt2_fp8_f["ppl"],
                "mmlu_acc": mmlu_fp8_f["acc"],
                "pure_weight_grid_Wfp8_vs_Wbf16_KLv": kl_fp8_fp32act["kl_vocab_mean"],
                "pure_weight_grid_Wfp8_vs_Wbf16_KL4": kl_fp8_fp32act["kl_4way_mean"],
                "pure_weight_grid_delta_acc": kl_fp8_fp32act["delta_acc"],
                "act_floor_on_Wfp8_KLv": kl_fp8_actfloor["kl_vocab_mean"],
            }
        iso_rec["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        c1["fp8_weight_grid_isolation"] = iso_rec
        _restore_dtype_and_weights(linears, backup_cpu)
        controller.assert_base_weights_unmodified()
        _assert_non_target_weights_unchanged(model, non_target_hashes)
        atomic_write_json(ckpt_path, state)
        print(f"[SAVED] {ckpt_path} | [FP8-ISO] {json.dumps(iso_rec)}", flush=True)
    else:
        _restore_dtype_and_weights(linears, fp8_base_cpu)
        with controller.base_only():
            wt2_fp8_b = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
            mmlu_fp8_b = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
        _restore_dtype_and_weights(linears, backup_cpu)

    # Build deterministic null-space pool matching run_activation_isolation.py (seed=42, pool_rank=256, k0=128)
    pool, pool_meta = build_nullspace_pool(linears, calib_cache, pool_rank=256, k0=k0, seed=seed)
    c1["nullspace_pool_meta"] = pool_meta
    probe_set = set(name for i, (name, _) in enumerate(linears) if i % max(1, len(linears) // 16) == 0)
    u0_probes_gpu = {
        nm: calib_cache.get_u0_subspace(nm, k0=k0).to(device=device, dtype=torch.float32)
        for nm in probe_set
    }

    # 1b. Persistent-Master Fair Cast on BF16 across K in {1, 10, 50, 100, 250, 500}
    horizons_bf16 = (1, 10, 50, 100, 250, 500)
    pm_store = c1["bf16_persistent_master_k500"]
    if not all(str(k) in pm_store for k in horizons_bf16):
        print("  [FP8-ISO] Running Persistent-Master Fair Cast (fp32 master -> bf16 SR export) K=1..500...", flush=True)
        _restore_dtype_and_weights(linears, backup_cpu)
        bm_true_cpu = {nm: torch.zeros((pool[nm]["d_out"], pool[nm]["r_pool"]), dtype=torch.float32) for nm, _ in linears}
        sr_rngs = {nm: make_generator(seed + 90001 + i * 1009, device=device) for i, (nm, _) in enumerate(linears)}
        k_prev = 0
        for k_next in horizons_bf16:
            t_k = time.perf_counter()
            sum_dw_true_sq = sum_dw_eff_sq = sum_dot = sum_u0_leak_sq = sum_iso_u0_sq = 0.0
            zero_fracs: list[float] = []
            for m_i, (nm, mod) in enumerate(linears):
                pm = pool[nm]
                Q_gpu = pm["Q_null"].to(device=device, dtype=torch.float32)
                bm_acc = bm_true_cpu[nm].to(device=device, dtype=torch.float32)
                for step_k in range(k_prev + 1, k_next + 1):
                    s_seed = seed + step_k * 100003 + m_i * 97
                    B_k, M_k = _generate_step_bk_mk(
                        pm["d_out"], pm["d_in"], pm["r_pool"], 16, pm["sigma_w"], tau7, s_seed, device
                    )
                    bm_acc.addmm_(B_k, M_k)
                    del B_k, M_k
                bm_true_cpu[nm] = bm_acc.cpu()
                # Exact persistent fp32 master export: W_K^16 = Q_SR(W_0 + sum_{s<=K} dW_s)
                w0_g = backup_cpu[nm].to(device=device, dtype=torch.bfloat16)
                dW_cum = bm_acc @ Q_gpu
                w_exp, dW_eff = fold_bf16_faircast_sr(w0_g, dW_cum, rng=sr_rngs[nm])
                mod.weight.data = w_exp
                if nm in u0_probes_gpu:
                    U0_g = u0_probes_gpu[nm]
                    dw_t_sq = float((dW_cum * dW_cum).sum().item())
                    sum_dw_true_sq += dw_t_sq
                    sum_iso_u0_sq += (float(U0_g.shape[1]) / float(pm["d_in"])) * dw_t_sq
                    sum_dw_eff_sq += float((dW_eff * dW_eff).sum().item())
                    sum_dot += float((dW_eff * dW_cum).sum().item())
                    sum_u0_leak_sq += float(((dW_eff @ U0_g) ** 2).sum().item())
                    zero_fracs.append(float(((dW_eff == 0.0) & (dW_cum.abs() > 0.0)).float().mean().item()))
                del Q_gpu, bm_acc, w0_g, dW_cum, dW_eff
            k_prev = k_next
            with controller.base_only():
                wt2_k = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
                mmlu_k = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
            kl_b = compute_mmlu_kl_metrics(base_mmlu, mmlu_k)
            alpha_k, _ = safe_ratio(sum_dot, sum_dw_true_sq, eps=1e-30)
            D_raw_k, _ = safe_ratio(sum_u0_leak_sq, sum_iso_u0_sq, eps=1e-30)
            pm_store[str(k_next)] = {
                "K": k_next,
                "weight_probe_alpha": None if alpha_k is None else round(alpha_k, 6),
                "weight_probe_D_raw": None if D_raw_k is None else round(D_raw_k, 6),
                "weight_probe_u0_leak_sq": float(f"{sum_u0_leak_sq:.4e}"),
                "weight_probe_zero_frac": round(float(np.mean(zero_fracs)), 6),
                "wikitext2_ppl": wt2_k["ppl"],
                "wikitext2_delta_ppl_vs_base": round(wt2_k["ppl"] - base_wt2["ppl"], 6),
                "mmlu_acc": mmlu_k["acc"],
                "mmlu_delta_acc_vs_base": kl_b["delta_acc"],
                "mmlu_kl_4way_vs_base": kl_b["kl_4way_mean"],
                "mmlu_kl_vocab_vs_base": kl_b["kl_vocab_mean"],
                "elapsed_sec": round(time.perf_counter() - t_k, 2),
            }
            atomic_write_json(ckpt_path, state)
            print(
                f"[SAVED] {ckpt_path} | [PM-BF16 K={k_next:3d}] alpha={pm_store[str(k_next)]['weight_probe_alpha']} "
                f"D_raw={pm_store[str(k_next)]['weight_probe_D_raw']} | MMLU Acc={mmlu_k['acc']:.4f} KLv={kl_b['kl_vocab_mean']:.6f} | "
                f"WT2 dPPL={pm_store[str(k_next)]['wikitext2_delta_ppl_vs_base']:+.5f}",
                flush=True,
            )
        del bm_true_cpu
        _restore_dtype_and_weights(linears, backup_cpu)
        controller.assert_base_weights_unmodified()

    # 1c. OCP FP8-E4M3 continual folding for K in {1, 10, 50, 100} from shared W_0^{fp8}.
    horizons_fp8 = (1, 10, 50, 100)
    fp8_regimes = (
        "fp8_unfolded_fp32_bank",
        "fp8_recursive_rtn",
        "fp8_recursive_sr",
        "fp8_persistent_master_sr",
    )
    for reg_name in fp8_regimes:
        r_store = c1["fp8_continual_k100"].setdefault(reg_name, {})
        if all(str(k) in r_store for k in horizons_fp8):
            continue
        print(f"  [FP8 REGIME] {reg_name} (K={horizons_fp8})", flush=True)
        _restore_dtype_and_weights(linears, fp8_base_cpu)
        bm_true_cpu = {nm: torch.zeros((pool[nm]["d_out"], pool[nm]["r_pool"]), dtype=torch.float32) for nm, _ in linears}
        sr_rngs = {nm: make_generator(seed + 88001 + i * 1009, device=device) for i, (nm, _) in enumerate(linears)}
        unf_bank = None
        if reg_name == "fp8_unfolded_fp32_bank":
            unf_bank = controller.init_bank(
                rank=2, mode="static", init_gate_logit=2.0, scale_mult=2.0,
                min_rank=2, allowed_ranks=(0, 2, 16, 256), seed=seed, device=device,
            )
            for nm, _ in linears:
                st = unf_bank.modules[nm]
                st.rank = 0
                st.A = torch.zeros(0, pool[nm]["d_in"], dtype=torch.float32, device=device)
                st.B = torch.zeros(pool[nm]["d_out"], 0, dtype=torch.float32, device=device)
                st.bank_A = pool[nm]["Q_null"].to(device=device, dtype=torch.float32)
                st.bank_B = torch.zeros(pool[nm]["d_out"], pool[nm]["r_pool"], dtype=torch.float32, device=device)
                st.bank_scales = torch.ones(pool[nm]["r_pool"], dtype=torch.float32, device=device)
                st.invalidate_zero_cache()

        k_prev = 0
        for k_next in horizons_fp8:
            t_k = time.perf_counter()
            sum_dw_true_sq = sum_dw_eff_sq = sum_dot = sum_u0_leak_sq = sum_iso_u0_sq = 0.0
            zero_fracs = []
            for m_i, (nm, mod) in enumerate(linears):
                pm = pool[nm]
                Q_gpu = pm["Q_null"].to(device=device, dtype=torch.float32)
                bm_acc = bm_true_cpu[nm].to(device=device, dtype=torch.float32)
                s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
                w_cur = mod.weight.data
                for step_k in range(k_prev + 1, k_next + 1):
                    s_seed = seed + step_k * 100003 + m_i * 97
                    B_k, M_k = _generate_step_bk_mk(
                        pm["d_out"], pm["d_in"], pm["r_pool"], 16, pm["sigma_w"], tau7, s_seed, device
                    )
                    bm_acc.addmm_(B_k, M_k)
                    if reg_name == "fp8_recursive_rtn":
                        dW_step = B_k @ (M_k @ Q_gpu)
                        w_cur, _ = fold_fp8_e4m3_rtn(w_cur, dW_step, s_gpu)
                        del dW_step
                    elif reg_name == "fp8_recursive_sr":
                        dW_step = B_k @ (M_k @ Q_gpu)
                        w_cur, _ = fold_fp8_e4m3_sr(w_cur, dW_step, s_gpu, rng=sr_rngs[nm])
                        del dW_step
                    del B_k, M_k
                bm_true_cpu[nm] = bm_acc.cpu()
                if reg_name == "fp8_unfolded_fp32_bank":
                    assert unf_bank is not None
                    unf_bank.modules[nm].bank_B.copy_(bm_acc)
                    unf_bank.modules[nm].invalidate_zero_cache()
                elif reg_name == "fp8_persistent_master_sr":
                    w0_fp8_g = fp8_base_cpu[nm].to(device=device, dtype=torch.bfloat16)
                    w_cur, _ = fold_fp8_e4m3_sr(w0_fp8_g, bm_acc @ Q_gpu, s_gpu, rng=sr_rngs[nm])
                    mod.weight.data = w_cur
                    del w0_fp8_g
                else:
                    mod.weight.data = w_cur

                if nm in u0_probes_gpu:
                    U0_g = u0_probes_gpu[nm]
                    dW_true = bm_acc @ Q_gpu
                    dw_t_sq = float((dW_true * dW_true).sum().item())
                    sum_dw_true_sq += dw_t_sq
                    sum_iso_u0_sq += (float(U0_g.shape[1]) / float(pm["d_in"])) * dw_t_sq
                    if reg_name == "fp8_unfolded_fp32_bank":
                        sum_u0_leak_sq += float(((bm_acc @ (Q_gpu @ U0_g)) ** 2).sum().item())
                        sum_dw_eff_sq += dw_t_sq
                        sum_dot += dw_t_sq
                        zero_fracs.append(0.0)
                    else:
                        w0_fp8_f = fp8_base_cpu[nm].to(device=device, dtype=torch.float32)
                        dW_eff = mod.weight.data.float() - w0_fp8_f
                        sum_dw_eff_sq += float((dW_eff * dW_eff).sum().item())
                        sum_dot += float((dW_eff * dW_true).sum().item())
                        sum_u0_leak_sq += float(((dW_eff @ U0_g) ** 2).sum().item())
                        zero_fracs.append(float(((dW_eff == 0.0) & (dW_true.abs() > 0.0)).float().mean().item()))
                        del w0_fp8_f, dW_eff
                    del dW_true
                del Q_gpu, bm_acc, s_gpu
            k_prev = k_next

            if reg_name == "fp8_unfolded_fp32_bank":
                assert unf_bank is not None
                with controller.using_bank(unf_bank, enabled=True):
                    wt2_k = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
                    mmlu_k = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
            else:
                with controller.base_only():
                    wt2_k = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
                    mmlu_k = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
            kl_fp8 = compute_mmlu_kl_metrics(mmlu_fp8_b, mmlu_k)
            alpha_k, _ = safe_ratio(sum_dot, sum_dw_true_sq, eps=1e-30)
            D_raw_k, _ = safe_ratio(sum_u0_leak_sq, sum_iso_u0_sq, eps=1e-30)
            r_store[str(k_next)] = {
                "K": k_next,
                "weight_probe_alpha": None if alpha_k is None else round(alpha_k, 6),
                "weight_probe_D_raw": None if D_raw_k is None else round(D_raw_k, 6),
                "weight_probe_u0_leak_sq": float(f"{sum_u0_leak_sq:.4e}"),
                "weight_probe_zero_frac": round(float(np.mean(zero_fracs)), 6),
                "wikitext2_ppl": wt2_k["ppl"],
                "wikitext2_delta_ppl_vs_fp8_base": round(wt2_k["ppl"] - wt2_fp8_b["ppl"], 6),
                "mmlu_acc": mmlu_k["acc"],
                "mmlu_delta_acc_vs_fp8_base": kl_fp8["delta_acc"],
                "mmlu_kl_4way_vs_fp8_base": kl_fp8["kl_4way_mean"],
                "mmlu_kl_vocab_vs_fp8_base": kl_fp8["kl_vocab_mean"],
                "elapsed_sec": round(time.perf_counter() - t_k, 2),
            }
            atomic_write_json(ckpt_path, state)
            print(
                f"[SAVED] {ckpt_path} | [FP8 {reg_name:24s} K={k_next:3d}] alpha={r_store[str(k_next)]['weight_probe_alpha']} "
                f"D_raw={r_store[str(k_next)]['weight_probe_D_raw']} | MMLU Acc={mmlu_k['acc']:.4f} ({kl_fp8['delta_acc']:+.4f}) "
                f"KLv={kl_fp8['kl_vocab_mean']:.5f} | WT2 PPL={wt2_k['ppl']:.3f} ({r_store[str(k_next)]['wikitext2_delta_ppl_vs_fp8_base']:+.4f})",
                flush=True,
            )
        if unf_bank is not None:
            del unf_bank
        del bm_true_cpu
        _restore_dtype_and_weights(linears, backup_cpu)
        controller.assert_base_weights_unmodified()
        torch.cuda.empty_cache()

    del pool, u0_probes_gpu, fp8_base_cpu, fp8_scale_cpu
    gc.collect()
    return c1


# ---------------------------------------------------------------------------
# Eight-Task Dolly-15k Baselines and Fixed-Rank Consolidation
# ---------------------------------------------------------------------------

def run_dolly_baselines(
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
    print("\n--- [DOLLY] 8-Task Dolly-15k Baselines (TB-RTN, Persistent-Master SR, O(1) K-FAC/SVD Bank) ---", flush=True)
    c2 = state.setdefault(
        "pillar_c2_dolly_extension",
        {"dolly_audit": dolly_audit, "base_dolly_val_nll": {}, "regimes": {}},
    )
    _restore_dtype_and_weights(linears, backup_cpu)
    if not c2["base_dolly_val_nll"]:
        with controller.base_only():
            base_val = eval_dolly_tasks_val_nll(model, tasks, list(DOLLY_CATEGORIES), pad_id, eval_bs, device)
        c2["base_dolly_val_nll"] = base_val
        c2["base_dolly_val_nll_mean"] = round(float(np.mean(list(base_val.values()))), 6)
        atomic_write_json(ckpt_path, state)

    # Shared task_A_cpu orthonormal bases in U_0^perp matching run_activation_isolation.py (seed=42)
    task_A_cpu: list[dict[str, torch.Tensor]] = []
    for t_idx in range(len(DOLLY_CATEGORIES)):
        rng_t = make_generator(seed + 55000 + t_idx * 7919, device="cpu")
        t_dict: dict[str, torch.Tensor] = {}
        for nm, mod in linears:
            U0 = calib_cache.get_u0_subspace(nm, k0=k0).float().cpu()
            raw = torch.randn(int(mod.in_features), rank, generator=rng_t, dtype=torch.float32)
            for _ in range(2):
                raw = raw - U0 @ (U0.T @ raw)
            Q, _ = torch.linalg.qr(raw, mode="reduced")
            t_dict[nm] = Q.T.contiguous()
        task_A_cpu.append(t_dict)

    probe_set = set(name for i, (name, _) in enumerate(linears) if i % max(1, len(linears) // 16) == 0)
    u0_probes_gpu = {nm: calib_cache.get_u0_subspace(nm, k0=k0).to(device=device, dtype=torch.float32) for nm in probe_set}

    regimes = (
        "task_boundary_fold_bf16_rtn",
        "persistent_master_bf16_faircast_sr",
        "unfolded_fp32_fixed_r16_svd",
        "unfolded_fp32_fixed_r16_kfac",
        "unfolded_fp32_fixed_r32_kfac",
    )
    eval_after = {4, 8}
    controller.enable_gradient_checkpointing()

    for reg_name in regimes:
        reg_store = c2["regimes"].setdefault(reg_name, {"checkpoints": {}})
        if all(str(t) in reg_store["checkpoints"] for t in eval_after):
            print(f"  [RESUME DOLLY] Skipping completed {reg_name}", flush=True)
            continue

        print(f"  [DOLLY REGIME] {reg_name}", flush=True)
        _restore_dtype_and_weights(linears, backup_cpu)
        controller.assert_base_weights_unmodified()

        bank = controller.init_bank(
            rank=rank, mode="static", init_gate_logit=2.0, scale_mult=scale_mult,
            min_rank=2, allowed_ranks=(0, 2, 16, 32, 64, 128), seed=seed, device=device,
        )
        for nm, mod in linears:
            st = bank.modules[nm]
            st.bank_A = torch.zeros(0, int(mod.in_features), dtype=torch.float32, device=device)
            st.bank_B = torch.zeros(int(mod.out_features), 0, dtype=torch.float32, device=device)
            st.bank_scales = torch.zeros(0, dtype=torch.float32, device=device)

        sr_rngs = {nm: make_generator(seed + 77001 + i * 1009, device=device) for i, (nm, _) in enumerate(linears)}
        # For persistent_master_bf16_faircast_sr: keep cumulative fp32 master factors (B_hist, A_hist).
        pm_hist_B: dict[str, list[torch.Tensor]] = {nm: [] for nm, _ in linears}
        pm_hist_A: dict[str, list[torch.Tensor]] = {nm: [] for nm, _ in linears}
        all_zfs: list[float] = []
        all_als: list[float] = []

        for t_idx, cat in enumerate(DOLLY_CATEGORIES):
            t_task0 = time.perf_counter()
            for nm, _ in linears:
                st = bank.modules[nm]
                st.A.data.copy_(task_A_cpu[t_idx][nm].to(device=device, dtype=torch.float32))
                st.B.data.zero_()
                st.set_requires_grad(True, train_A=False, train_gates=False)
                st.invalidate_zero_cache()

            b_params = [bank.modules[nm].B for nm, _ in linears]
            opt = torch.optim.AdamW(b_params, lr=train_lr, weight_decay=0.0)
            train_exs = tasks[cat]["train"]
            # For persistent master: track fp32 B_task_master separately while mod.weight holds the served SR copy.
            b_task_master = {nm: torch.zeros_like(bank.modules[nm].B.data) for nm, _ in linears} if reg_name == "persistent_master_bf16_faircast_sr" else {}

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
                    opt.step()

                    if reg_name == "persistent_master_bf16_faircast_sr":
                        # Gao & Gao protocol: forward/loss ran on served bf16 W_t^{16}; accumulate
                        # AdamW step dB into fp32 master W^{32} and export W_{t+1}^{16} = Q_SR(W^{32}).
                        with torch.no_grad():
                            for nm, mod in linears:
                                st = bank.modules[nm]
                                b_task_master[nm].add_(st.B.detach())
                                # Reconstruct fp32 cumulative dW_master = sum_{tau<t} B_tau A_tau + s*B_task_master A_t
                                dW_cum = (st.scale * b_task_master[nm]) @ st.A.detach()
                                if pm_hist_B[nm]:
                                    dW_cum = dW_cum + torch.cat(pm_hist_B[nm], dim=1) @ torch.cat(pm_hist_A[nm], dim=0)
                                w0_g = backup_cpu[nm].to(device=device, dtype=torch.bfloat16)
                                w_srv, _ = fold_bf16_faircast_sr(w0_g, dW_cum, rng=sr_rngs[nm])
                                mod.weight.data = w_srv
                                st.B.data.zero_()
                                st.invalidate_zero_cache()
                                del w0_g, dW_cum
                    else:
                        with torch.no_grad():
                            for st in bank.modules.values():
                                st.invalidate_zero_cache()

            # End-of-task consolidation
            with torch.no_grad():
                if reg_name == "task_boundary_fold_bf16_rtn":
                    t_zfs, t_als = [], []
                    for nm, mod in linears:
                        st = bank.modules[nm]
                        dW_task = (st.scale * st.B.detach()) @ st.A.detach()
                        w_new, dW_eff = fold_bf16_rtn(mod.weight.data, dW_task)
                        if nm in probe_set:
                            dw_sq = float((dW_task * dW_task).sum().item())
                            t_zfs.append(float(((dW_eff == 0.0) & (dW_task.abs() > 0.0)).float().mean().item()))
                            if dw_sq > 1e-30:
                                t_als.append(float((dW_eff * dW_task).sum().item()) / dw_sq)
                        mod.weight.data = w_new
                        st.B.data.zero_()
                        st.invalidate_zero_cache()
                    all_zfs.append(float(np.mean(t_zfs)))
                    all_als.append(float(np.mean(t_als)))
                elif reg_name == "persistent_master_bf16_faircast_sr":
                    for nm, _ in linears:
                        st = bank.modules[nm]
                        pm_hist_B[nm].append((st.scale * b_task_master[nm]).clone())
                        pm_hist_A[nm].append(st.A.detach().clone())
                else:
                    # Fixed-rank O(1) unfolded fp32 consolidation (SVD or K-FAC).
                    r_cap = 32 if "r32" in reg_name else 16
                    c_mode = "kfac" if "kfac" in reg_name else "svd"
                    for nm, _ in linears:
                        st = bank.modules[nm]
                        U0_g = calib_cache.get_u0_subspace(nm, k0=k0).to(device=device, dtype=torch.float32)
                        G_m = calib_cache.modules[nm].G_metric if (c_mode == "kfac" and nm in calib_cache.modules) else None
                        C_m = calib_cache.modules[nm].C_metric if (c_mode == "kfac" and nm in calib_cache.modules) else None
                        b_new, a_new, sc_new = consolidate_fp32_bank_fixed_rank(
                            st.bank_B, st.bank_A, st.scale * st.B.detach(), st.A.detach(),
                            max_rank=r_cap, mode=c_mode, U0_gpu=U0_g, G_metric=G_m, C_metric=C_m,
                        )
                        st.bank_B = b_new
                        st.bank_A = a_new
                        st.bank_scales = sc_new
                        st.B.data.zero_()
                        st.invalidate_zero_cache()
                    controller.assert_base_weights_unmodified()

            del opt, b_params, b_task_master
            n_done = t_idx + 1
            if n_done in eval_after:
                model.eval()
                cum_u0_leak_sq = cum_eff_fro_sq = 0.0
                bank_bytes = 0
                with torch.no_grad():
                    for nm, _ in linears:
                        st = bank.modules[nm]
                        bank_bytes += int((st.bank_A.numel() + st.bank_B.numel() + st.bank_scales.numel()) * 4)
                    for nm, U0_g in u0_probes_gpu.items():
                        if reg_name.startswith("unfolded_fp32_"):
                            st = bank.modules[nm]
                            dW_eff = st.bank_B @ st.bank_A
                            u0_sq = float(((st.bank_B @ (st.bank_A @ U0_g)) ** 2).sum().item())
                        else:
                            mod = controller.wrapped_modules[nm].base_linear
                            dW_eff = mod.weight.data.float() - backup_cpu[nm].to(device=device, dtype=torch.float32)
                            u0_sq = float(((dW_eff @ U0_g) ** 2).sum().item())
                        cum_eff_fro_sq += float((dW_eff * dW_eff).sum().item())
                        cum_u0_leak_sq += u0_sq

                seen_cats = list(DOLLY_CATEGORIES[:n_done])
                if reg_name.startswith("unfolded_fp32_"):
                    controller.assert_base_weights_unmodified()
                    with controller.using_bank(bank, enabled=True):
                        val_nlls = eval_dolly_tasks_val_nll(model, tasks, seen_cats, pad_id, eval_bs, device)
                        wt2_t = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs, device=device)
                        mmlu_t = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs, device=device)
                else:
                    with controller.base_only():
                        val_nlls = eval_dolly_tasks_val_nll(model, tasks, seen_cats, pad_id, eval_bs, device)
                        wt2_t = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs, device=device)
                        mmlu_t = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs, device=device)

                kl_b = compute_mmlu_kl_metrics(base_mmlu, mmlu_t)
                mean_seen = float(np.mean(list(val_nlls.values())))
                base_seen = float(np.mean([c2["base_dolly_val_nll"][c] for c in seen_cats]))
                rec = {
                    "tasks_completed": n_done,
                    "seen_tasks_val_nll_mean": round(mean_seen, 6),
                    "seen_tasks_val_nll_delta_vs_base": round(mean_seen - base_seen, 6),
                    "per_task_val_nll": val_nlls,
                    "bank_vram_mb": round(bank_bytes / (1024.0 ** 2), 2),
                    "cum_probe_eff_fro_sq": float(f"{cum_eff_fro_sq:.4e}"),
                    "cum_probe_u0_leak_sq": float(f"{cum_u0_leak_sq:.4e}"),
                    "mean_fold_zero_frac": round(float(np.mean(all_zfs)), 6) if all_zfs else 0.0,
                    "mean_fold_alpha": round(float(np.mean(all_als)), 6) if all_als else 1.0,
                    "wikitext2_ppl": wt2_t["ppl"],
                    "wikitext2_delta_ppl_vs_base": round(wt2_t["ppl"] - base_wt2["ppl"], 6),
                    "mmlu_acc": mmlu_t["acc"],
                    "mmlu_delta_acc_vs_base": kl_b["delta_acc"],
                    "mmlu_kl_4way_vs_base": kl_b["kl_4way_mean"],
                    "mmlu_kl_vocab_vs_base": kl_b["kl_vocab_mean"],
                    "task_elapsed_sec": round(time.perf_counter() - t_task0, 2),
                }
                reg_store["checkpoints"][str(n_done)] = rec
                atomic_write_json(ckpt_path, state)
                print(
                    f"[SAVED] {ckpt_path} | [DOLLY {reg_name:32s} T={n_done}/8] "
                    f"dNLL={rec['seen_tasks_val_nll_delta_vs_base']:+.4f} | bank={rec['bank_vram_mb']:.1f}MB | "
                    f"U0_leak={rec['cum_probe_u0_leak_sq']:.2e} | MMLU={rec['mmlu_acc']:.4f} KL4={rec['mmlu_kl_4way_vs_base']:.5f} "
                    f"KLv={rec['mmlu_kl_vocab_vs_base']:.5f} | WT2 dPPL={rec['wikitext2_delta_ppl_vs_base']:+.4f}",
                    flush=True,
                )

        del bank, pm_hist_B, pm_hist_A
        _restore_dtype_and_weights(linears, backup_cpu)
        controller.assert_base_weights_unmodified()
        torch.cuda.empty_cache()

    model.eval()
    del task_A_cpu, u0_probes_gpu
    return c2


# ---------------------------------------------------------------------------
# Three-Seed Disjoint-Domain 4-Task Continual Learning (4x4 Acc & BWT)
# ---------------------------------------------------------------------------

CL4_TASKS: tuple[str, ...] = ("arc_challenge", "boolq", "sst2", "ag_news")


def _resolve_single_token_choices(tokenizer: Any, candidates: list[str]) -> tuple[list[int], list[str]]:
    ids: list[int] = []
    used: list[str] = []
    for ch in candidates:
        enc = tokenizer.encode(ch, add_special_tokens=False)
        if len(enc) == 1:
            ids.append(int(enc[0]))
            used.append(ch)
        else:
            enc2 = tokenizer.encode(ch.strip(), add_special_tokens=False)
            assert len(enc2) == 1, f"Choice {ch!r} cannot be encoded as 1 token: {enc} / {enc2}"
            ids.append(int(enc2[0]))
            used.append(ch.strip())
    assert len(set(ids)) == len(candidates), f"Non-distinct choice IDs for {candidates}: {ids}"
    return ids, used


def load_decontaminated_cl4_tasks(
    tokenizer: Any,
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    *,
    n_train: int = 160,
    n_val: int = 150,
    max_seq_len: int = 224,
    seed: int = 42,
    model_key: Optional[str] = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load 4 disjoint HF classification benchmarks (`ARC-Challenge`, `BoolQ`, `SST-2`, `AG-News`)
    with distinct label spaces and zero 13-gram overlap against MMLU-1000 and WikiText-2.
    """
    from datasets import load_dataset  # type: ignore

    eval_texts = [tokenizer.decode(wt2_blocks[i].tolist(), skip_special_tokens=True) for i in range(int(wt2_blocks.shape[0]))]
    eval_texts.extend(tokenizer.decode(it["input_ids"], skip_special_tokens=True) for it in mmlu_items)
    forbidden = extract_word_13grams(eval_texts, n=13)

    use_bos = tokenizer_needs_explicit_bos(tokenizer, model_key=model_key)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    def _encode_prompt_and_label(prompt_txt: str, label_tok_id: int) -> dict[str, Any]:
        p_ids = list(tokenizer.encode(prompt_txt, add_special_tokens=True))
        if use_bos and bos_id is not None and (not p_ids or int(p_ids[0]) != int(bos_id)):
            p_ids = [int(bos_id)] + p_ids
        if len(p_ids) > max_seq_len - 4:
            if use_bos and bos_id is not None:
                p_ids = [int(bos_id)] + p_ids[-(max_seq_len - 5) :]
            else:
                p_ids = p_ids[-(max_seq_len - 4) :]
        # Train SFT on the answer token (+ EOS if present) so classification and NLL align.
        train_ids = p_ids + [int(label_tok_id)] + ([int(eos_id)] if eos_id is not None else [])
        labels = [-100] * len(p_ids) + [int(label_tok_id)] + ([int(eos_id)] if eos_id is not None else [])
        return {
            "prompt_text": prompt_txt,
            "prompt_ids": p_ids,
            "input_ids": train_ids,
            "labels": labels,
            "label_tok_id": int(label_tok_id),
        }

    rng = np.random.default_rng(seed)
    tasks_out: dict[str, dict[str, Any]] = {}
    audit: dict[str, Any] = {"n_train": n_train, "n_val": n_val, "max_seq_len": max_seq_len, "tasks": {}}

    # 1. ARC-Challenge (4-way Science QA -> " A".." D")
    arc_cids, arc_ctext = _resolve_single_token_choices(tokenizer, [" A", " B", " C", " D"])
    key_map = {"A": 0, "B": 1, "C": 2, "D": 3, "1": 0, "2": 1, "3": 2, "4": 3}

    def _extract_arc(split_name: str, limit: int) -> tuple[list[dict[str, Any]], int]:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split_name)
        pool_ex: list[dict[str, Any]] = []
        rej = 0
        for row in ds:
            ch = row["choices"]["text"]
            ak = str(row["answerKey"]).strip()
            if len(ch) != 4 or ak not in key_map:
                continue
            y = key_map[ak]
            ptxt = (
                f"Science Question: {row['question'].strip()}\n"
                f"A. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            )
            if count_13gram_overlaps(ptxt, forbidden, n=13) > 0:
                rej += 1
                continue
            ex = _encode_prompt_and_label(ptxt, arc_cids[y])
            ex["answer_idx"] = y
            pool_ex.append(ex)
        perm = rng.permutation(len(pool_ex))[:limit]
        return [pool_ex[int(i)] for i in perm], rej

    arc_tr, arc_r1 = _extract_arc("train", n_train)
    arc_va, arc_r2 = _extract_arc("test", n_val)
    tasks_out["arc_challenge"] = {"choice_ids": arc_cids, "choice_texts": arc_ctext, "train": arc_tr, "val": arc_va}
    audit["tasks"]["arc_challenge"] = {"rejected_13g": arc_r1 + arc_r2, "choice_ids": arc_cids, "choice_texts": arc_ctext, "sample": arc_tr[0]["prompt_text"][:200]}

    # 2. BoolQ (Binary Reading Comprehension -> " Yes"/" No")
    bq_cids, bq_ctext = _resolve_single_token_choices(tokenizer, [" Yes", " No"])

    def _extract_boolq(split_name: str, limit: int) -> tuple[list[dict[str, Any]], int]:
        ds = load_dataset("google/boolq", split=split_name)
        pool_ex: list[dict[str, Any]] = []
        rej = 0
        for row in ds:
            passage = str(row["passage"]).strip()[:550]
            q = str(row["question"]).strip()
            y = 0 if bool(row["answer"]) else 1
            ptxt = f"Passage: {passage}\nQuestion: {q}?\nAnswer Yes or No.\nAnswer:"
            if count_13gram_overlaps(ptxt, forbidden, n=13) > 0:
                rej += 1
                continue
            ex = _encode_prompt_and_label(ptxt, bq_cids[y])
            ex["answer_idx"] = y
            pool_ex.append(ex)
            if len(pool_ex) >= limit * 4:
                break
        perm = rng.permutation(len(pool_ex))[:limit]
        return [pool_ex[int(i)] for i in perm], rej

    bq_tr, bq_r1 = _extract_boolq("train", n_train)
    bq_va, bq_r2 = _extract_boolq("validation", n_val)
    tasks_out["boolq"] = {"choice_ids": bq_cids, "choice_texts": bq_ctext, "train": bq_tr, "val": bq_va}
    audit["tasks"]["boolq"] = {"rejected_13g": bq_r1 + bq_r2, "choice_ids": bq_cids, "choice_texts": bq_ctext, "sample": bq_tr[0]["prompt_text"][:200]}

    # 3. SST-2 (Sentiment Classification -> " Negative"/" Positive")
    sst_cids, sst_ctext = _resolve_single_token_choices(tokenizer, [" Negative", " Positive"])

    def _extract_sst2(split_name: str, limit: int) -> tuple[list[dict[str, Any]], int]:
        ds = load_dataset("stanfordnlp/sst2", split=split_name)
        pool_ex: list[dict[str, Any]] = []
        rej = 0
        for row in ds:
            sent = str(row["sentence"]).strip()
            y = int(row["label"])
            if y not in (0, 1):
                continue
            ptxt = f"Review: {sent}\nClassify the sentiment as Positive or Negative.\nSentiment:"
            if count_13gram_overlaps(ptxt, forbidden, n=13) > 0:
                rej += 1
                continue
            ex = _encode_prompt_and_label(ptxt, sst_cids[y])
            ex["answer_idx"] = y
            pool_ex.append(ex)
            if len(pool_ex) >= limit * 4:
                break
        perm = rng.permutation(len(pool_ex))[:limit]
        return [pool_ex[int(i)] for i in perm], rej

    sst_tr, sst_r1 = _extract_sst2("train", n_train)
    sst_va, sst_r2 = _extract_sst2("validation", n_val)
    tasks_out["sst2"] = {"choice_ids": sst_cids, "choice_texts": sst_ctext, "train": sst_tr, "val": sst_va}
    audit["tasks"]["sst2"] = {"rejected_13g": sst_r1 + sst_r2, "choice_ids": sst_cids, "choice_texts": sst_ctext, "sample": sst_tr[0]["prompt_text"][:200]}

    # 4. AG-News (4-way News Topic -> " World"/" Sports"/" Business"/" Tech")
    ag_cids, ag_ctext = _resolve_single_token_choices(tokenizer, [" World", " Sports", " Business", " Science"])

    def _extract_ag(split_name: str, limit: int) -> tuple[list[dict[str, Any]], int]:
        ds = load_dataset("fancyzhx/ag_news", split=split_name)
        pool_ex: list[dict[str, Any]] = []
        rej = 0
        for row in ds:
            txt = str(row["text"]).strip()[:420]
            y = int(row["label"])
            if y not in (0, 1, 2, 3):
                continue
            ptxt = (
                f"Article: {txt}\n"
                f"Classify the topic as World, Sports, Business, or Science.\nTopic:"
            )
            if count_13gram_overlaps(ptxt, forbidden, n=13) > 0:
                rej += 1
                continue
            ex = _encode_prompt_and_label(ptxt, ag_cids[y])
            ex["answer_idx"] = y
            pool_ex.append(ex)
            if len(pool_ex) >= limit * 4:
                break
        perm = rng.permutation(len(pool_ex))[:limit]
        return [pool_ex[int(i)] for i in perm], rej

    ag_tr, ag_r1 = _extract_ag("train", n_train)
    ag_va, ag_r2 = _extract_ag("test", n_val)
    tasks_out["ag_news"] = {"choice_ids": ag_cids, "choice_texts": ag_ctext, "train": ag_tr, "val": ag_va}
    audit["tasks"]["ag_news"] = {"rejected_13g": ag_r1 + ag_r2, "choice_ids": ag_cids, "choice_texts": ag_ctext, "sample": ag_tr[0]["prompt_text"][:200]}

    # Verify zero 13-gram overlap across all selected splits
    post_ov = 0
    for tk in CL4_TASKS:
        for sp in ("train", "val"):
            for ex in tasks_out[tk][sp]:
                post_ov += count_13gram_overlaps(ex["prompt_text"], forbidden, n=13)
    assert post_ov == 0, f"CL4 13-gram contamination: {post_ov}"
    audit["post_select_13gram_overlaps_vs_mmlu_wt2"] = post_ov
    return tasks_out, audit


@torch.inference_mode()
def eval_cl4_task_accuracy(
    model: nn.Module,
    task_dict: dict[str, Any],
    pad_id: int,
    eval_bs: int,
    device: torch.device,
) -> dict[str, float]:
    """Exact single-token log-prob classification accuracy & choice cross-entropy on held-out val."""
    items = task_dict["val"]
    cids = torch.tensor(task_dict["choice_ids"], dtype=torch.long, device=device)
    backbone, lm_head, softcap = resolve_text_backbone_and_head(model)

    n_correct = 0
    tot_ce = 0.0
    for s in range(0, len(items), eval_bs):
        chunk = items[s : s + eval_bs]
        max_l = max(len(it["prompt_ids"]) for it in chunk)
        b_ids = torch.full((len(chunk), max_l), int(pad_id), dtype=torch.long, device=device)
        b_mask = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        # Left-pad so the last position (-1) is always the answer-prediction position.
        for r_i, it in enumerate(chunk):
            L = len(it["prompt_ids"])
            b_ids[r_i, max_l - L :] = torch.tensor(it["prompt_ids"], dtype=torch.long, device=device)
            b_mask[r_i, max_l - L :] = 1
        pos = (b_mask.long().cumsum(-1) - 1).clamp(min=0)
        if backbone is not None and lm_head is not None:
            h_last = backbone(input_ids=b_ids, attention_mask=b_mask, position_ids=pos, use_cache=False).last_hidden_state[:, -1, :]
            logits = apply_final_logit_softcapping(lm_head(h_last).float(), softcap)
        else:
            logits = model(input_ids=b_ids, attention_mask=b_mask, position_ids=pos, use_cache=False).logits[:, -1, :].float()
        c_logits = logits.index_select(dim=-1, index=cids)  # [B, C]
        targets = torch.tensor([int(it["answer_idx"]) for it in chunk], dtype=torch.long, device=device)
        preds = c_logits.argmax(dim=-1)
        n_correct += int((preds == targets).sum().item())
        tot_ce += float(F.cross_entropy(c_logits, targets, reduction="sum").item())

    n_tot = len(items)
    return {
        "acc": round(n_correct / max(1, n_tot), 5),
        "n_correct": n_correct,
        "n_total": n_tot,
        "choice_nll": round(tot_ce / max(1, n_tot), 5),
    }


def run_cl4_multiseed(
    model: nn.Module,
    controller: BankAdapterController,
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    calib_cache: KfacCalibrationCache,
    cl4_tasks: dict[str, dict[str, Any]],
    cl4_audit: dict[str, Any],
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
    base_wt2: dict[str, Any],
    base_mmlu: dict[str, Any],
    *,
    seeds: tuple[int, ...] = (42, 43, 44),
    rank: int = 16,
    scale_mult: float = 2.0,
    steps_per_task: int = 40,
    train_bs: int = 4,
    train_lr: float = 3e-4,
    eval_bs: int = 16,
    k0: int = 128,
    device: torch.device,
    ckpt_path: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    print(f"\n--- [CL4] 3-Seed Disjoint 4-Task Continual Learning (seeds={seeds}, BF16 + FP8-E4M3) ---", flush=True)
    c3 = state.setdefault(
        "pillar_c3_cl4_multiseed",
        {
            "cl4_audit": cl4_audit,
            "seeds": list(seeds),
            "tasks": list(CL4_TASKS),
            "hyperparams": {
                "rank": rank,
                "scale_mult": scale_mult,
                "steps_per_task": steps_per_task,
                "train_bs": train_bs,
                "train_lr": train_lr,
                "grad_clip": 1.0,
            },
            "base_bf16_cl4": {},
            "base_fp8_cl4": {},
            "runs": {},
        },
    )

    # Precompute FP8 base + scales
    fp8_base_cpu: dict[str, torch.Tensor] = {}
    fp8_scale_cpu: dict[str, torch.Tensor] = {}
    for nm, _ in linears:
        w_q, s_r = quantize_fp8_e4m3_rtn(backup_cpu[nm].float())
        fp8_base_cpu[nm] = w_q.cpu()
        fp8_scale_cpu[nm] = s_r.cpu()

    # Evaluate zero-shot BF16 and FP8 bases on all 4 CL tasks
    if not c3["base_bf16_cl4"]:
        _restore_dtype_and_weights(linears, backup_cpu)
        with controller.base_only():
            c3["base_bf16_cl4"] = {tk: eval_cl4_task_accuracy(model, cl4_tasks[tk], pad_id, eval_bs, device) for tk in CL4_TASKS}
        atomic_write_json(ckpt_path, state)
        print(f"  [CL4 BASE BF16] " + " | ".join(f"{tk}={c3['base_bf16_cl4'][tk]['acc']:.3f}" for tk in CL4_TASKS), flush=True)

    _restore_dtype_and_weights(linears, fp8_base_cpu)
    with controller.base_only():
        if not c3["base_fp8_cl4"]:
            c3["base_fp8_cl4"] = {tk: eval_cl4_task_accuracy(model, cl4_tasks[tk], pad_id, eval_bs, device) for tk in CL4_TASKS}
        wt2_fp8_base = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs, device=device)
        mmlu_fp8_base = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs, device=device)
    _restore_dtype_and_weights(linears, backup_cpu)
    if "base_fp8_wt2_ppl" not in c3:
        c3["base_fp8_wt2_ppl"] = wt2_fp8_base["ppl"]
        c3["base_fp8_mmlu_acc"] = mmlu_fp8_base["acc"]
        atomic_write_json(ckpt_path, state)
        print(f"  [CL4 BASE FP8 ] " + " | ".join(f"{tk}={c3['base_fp8_cl4'][tk]['acc']:.3f}" for tk in CL4_TASKS), flush=True)

    probe_set = set(name for i, (name, _) in enumerate(linears) if i % max(1, len(linears) // 16) == 0)
    u0_probes_gpu = {nm: calib_cache.get_u0_subspace(nm, k0=k0).to(device=device, dtype=torch.float32) for nm in probe_set}

    regimes = (
        # BF16 track (all start from exact W_0^{bf16})
        "bf16_unfolded_fp32_full",
        "bf16_unfolded_fp32_fixed_r16_kfac",
        "bf16_unfolded_fp32_fixed_r16_svd",
        "bf16_persistent_master_faircast_sr",
        "bf16_recursive_step_rtn",
        "bf16_recursive_step_sr",
        "bf16_task_boundary_rtn",
        "bf16_task_boundary_sr",
        # OCP FP8-E4M3 track (all start from exact W_0^{fp8})
        "fp8_unfolded_fp32_fixed_r16_kfac",
        "fp8_persistent_master_sr",
        "fp8_recursive_step_rtn",
        "fp8_recursive_step_sr",
        "fp8_task_boundary_rtn",
        "fp8_task_boundary_sr",
    )

    controller.enable_gradient_checkpointing()

    for sd in seeds:
        seed_store = c3["runs"].setdefault(str(sd), {})
        if all(r in seed_store for r in regimes):
            print(f"  [RESUME CL4] Skipping completed seed={sd}", flush=True)
            continue

        # Seed-specific orthonormal null-space bases A_t in U_0^perp and batch shuffle.
        task_A_cpu: list[dict[str, torch.Tensor]] = []
        for t_idx in range(len(CL4_TASKS)):
            rng_t = make_generator(sd * 1000 + 55000 + t_idx * 7919, device="cpu")
            t_dict: dict[str, torch.Tensor] = {}
            for nm, mod in linears:
                U0 = calib_cache.get_u0_subspace(nm, k0=k0).float().cpu()
                raw = torch.randn(int(mod.in_features), rank, generator=rng_t, dtype=torch.float32)
                for _ in range(2):
                    raw = raw - U0 @ (U0.T @ raw)
                Q, _ = torch.linalg.qr(raw, mode="reduced")
                t_dict[nm] = Q.T.contiguous()
            task_A_cpu.append(t_dict)

        np_rng = np.random.default_rng(sd + 999)
        task_orders: dict[str, list[int]] = {
            tk: np_rng.permutation(len(cl4_tasks[tk]["train"])).tolist() for tk in CL4_TASKS
        }

        for reg_name in regimes:
            if reg_name in seed_store:
                continue
            t_reg0 = time.perf_counter()
            is_fp8 = reg_name.startswith("fp8_")
            is_unfolded = "unfolded_fp32" in reg_name
            is_pm = "persistent_master" in reg_name
            start_weights = fp8_base_cpu if is_fp8 else backup_cpu
            _restore_dtype_and_weights(linears, start_weights)
            if not is_fp8:
                controller.assert_base_weights_unmodified()
            fp8_start_hashes = (
                {nm: _tensor_sha256(mod.weight) for nm, mod in linears} if (is_fp8 and is_unfolded) else {}
            )

            bank = controller.init_bank(
                rank=rank, mode="static", init_gate_logit=2.0, scale_mult=scale_mult,
                min_rank=2, allowed_ranks=(0, 2, 16, 32, 64), seed=sd, device=device,
            )
            for nm, mod in linears:
                st = bank.modules[nm]
                st.bank_A = torch.zeros(0, int(mod.in_features), dtype=torch.float32, device=device)
                st.bank_B = torch.zeros(int(mod.out_features), 0, dtype=torch.float32, device=device)
                st.bank_scales = torch.zeros(0, dtype=torch.float32, device=device)

            sr_rngs = {nm: make_generator(sd * 1000 + 77001 + i * 1009, device=device) for i, (nm, _) in enumerate(linears)}
            pm_hist_B: dict[str, list[torch.Tensor]] = {nm: [] for nm, _ in linears}
            pm_hist_A: dict[str, list[torch.Tensor]] = {nm: [] for nm, _ in linears}
            acc_matrix: list[list[float]] = []
            nll_matrix: list[list[float]] = []
            step_zfs: list[float] = []
            step_als: list[float] = []

            for t_idx, tk in enumerate(CL4_TASKS):
                for nm, _ in linears:
                    st = bank.modules[nm]
                    st.A.data.copy_(task_A_cpu[t_idx][nm].to(device=device, dtype=torch.float32))
                    st.B.data.zero_()
                    st.set_requires_grad(True, train_A=False, train_gates=False)
                    st.invalidate_zero_cache()

                b_params = [bank.modules[nm].B for nm, _ in linears]
                opt = torch.optim.AdamW(b_params, lr=train_lr, weight_decay=0.0)
                tr_pool = cl4_tasks[tk]["train"]
                order = task_orders[tk]
                b_task_master = {nm: torch.zeros_like(bank.modules[nm].B.data) for nm, _ in linears} if is_pm else {}

                model.train()
                with controller.using_bank(bank, enabled=True):
                    for s_i in range(steps_per_task):
                        idxs = [order[(s_i * train_bs + b_j) % len(order)] for b_j in range(train_bs)]
                        batch_exs = [tr_pool[idx] for idx in idxs]
                        b_ids, b_mask, b_lbl = _collate_sft_batch(batch_exs, pad_id, device)
                        opt.zero_grad(set_to_none=True)
                        loss, _ = _compute_sft_ce_loss(model, b_ids, b_mask, b_lbl)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(b_params, 1.0)
                        opt.step()

                        if "recursive_step_" in reg_name:
                            s_zfs, s_als = [], []
                            with torch.no_grad():
                                for nm, mod in linears:
                                    st = bank.modules[nm]
                                    dW_step = (st.scale * st.B.detach()) @ st.A.detach()
                                    if reg_name == "bf16_recursive_step_rtn":
                                        w_new, dW_eff = fold_bf16_rtn(mod.weight.data, dW_step)
                                    elif reg_name == "bf16_recursive_step_sr":
                                        w_new, dW_eff = fold_bf16_faircast_sr(mod.weight.data, dW_step, rng=sr_rngs[nm])
                                    elif reg_name == "fp8_recursive_step_rtn":
                                        s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
                                        w_new, dW_eff = fold_fp8_e4m3_rtn(mod.weight.data, dW_step, s_gpu)
                                    elif reg_name == "fp8_recursive_step_sr":
                                        s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
                                        w_new, dW_eff = fold_fp8_e4m3_sr(mod.weight.data, dW_step, s_gpu, rng=sr_rngs[nm])
                                    else:
                                        raise ValueError(reg_name)
                                    if nm in probe_set:
                                        dw_sq = float((dW_step * dW_step).sum().item())
                                        s_zfs.append(float(((dW_eff == 0.0) & (dW_step.abs() > 0.0)).float().mean().item()))
                                        if dw_sq > 1e-30:
                                            s_als.append(float((dW_eff * dW_step).sum().item()) / dw_sq)
                                    mod.weight.data = w_new
                                    st.B.data.zero_()
                                    st.invalidate_zero_cache()
                            if s_zfs:
                                step_zfs.append(float(np.mean(s_zfs)))
                            if s_als:
                                step_als.append(float(np.mean(s_als)))
                        elif is_pm:
                            with torch.no_grad():
                                for nm, mod in linears:
                                    st = bank.modules[nm]
                                    b_task_master[nm].add_(st.B.detach())
                                    dW_cum = (st.scale * b_task_master[nm]) @ st.A.detach()
                                    if pm_hist_B[nm]:
                                        dW_cum = dW_cum + torch.cat(pm_hist_B[nm], dim=1) @ torch.cat(pm_hist_A[nm], dim=0)
                                    w0_g = start_weights[nm].to(device=device, dtype=torch.bfloat16)
                                    if is_fp8:
                                        s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
                                        w_srv, _ = fold_fp8_e4m3_sr(w0_g, dW_cum, s_gpu, rng=sr_rngs[nm])
                                    else:
                                        w_srv, _ = fold_bf16_faircast_sr(w0_g, dW_cum, rng=sr_rngs[nm])
                                    mod.weight.data = w_srv
                                    st.B.data.zero_()
                                    st.invalidate_zero_cache()
                                    del w0_g, dW_cum
                        else:
                            with torch.no_grad():
                                for st in bank.modules.values():
                                    st.invalidate_zero_cache()

                # End-of-task consolidation / folding
                with torch.no_grad():
                    if reg_name == "bf16_unfolded_fp32_full":
                        for nm, _ in linears:
                            st = bank.modules[nm]
                            st.bank_A = torch.cat([st.bank_A, st.A.detach().clone()], dim=0)
                            st.bank_B = torch.cat([st.bank_B, (st.scale * st.B.detach()).clone()], dim=1)
                            st.bank_scales = torch.cat([st.bank_scales, torch.ones(rank, dtype=torch.float32, device=device)], dim=0)
                            st.B.data.zero_()
                            st.invalidate_zero_cache()
                    elif "_fixed_r16_" in reg_name:
                        c_mode = "kfac" if reg_name.endswith("_kfac") else "svd"
                        for nm, _ in linears:
                            st = bank.modules[nm]
                            U0_g = calib_cache.get_u0_subspace(nm, k0=k0).to(device=device, dtype=torch.float32)
                            G_m = calib_cache.modules[nm].G_metric if (c_mode == "kfac" and nm in calib_cache.modules) else None
                            C_m = calib_cache.modules[nm].C_metric if (c_mode == "kfac" and nm in calib_cache.modules) else None
                            b_new, a_new, sc_new = consolidate_fp32_bank_fixed_rank(
                                st.bank_B, st.bank_A, st.scale * st.B.detach(), st.A.detach(),
                                max_rank=16, mode=c_mode, U0_gpu=U0_g, G_metric=G_m, C_metric=C_m,
                            )
                            st.bank_B, st.bank_A, st.bank_scales = b_new, a_new, sc_new
                            st.B.data.zero_()
                            st.invalidate_zero_cache()
                    elif is_pm:
                        for nm, _ in linears:
                            st = bank.modules[nm]
                            pm_hist_B[nm].append((st.scale * b_task_master[nm]).clone())
                            pm_hist_A[nm].append(st.A.detach().clone())
                    elif "task_boundary_" in reg_name:
                        t_zfs, t_als = [], []
                        for nm, mod in linears:
                            st = bank.modules[nm]
                            dW_task = (st.scale * st.B.detach()) @ st.A.detach()
                            if reg_name == "bf16_task_boundary_rtn":
                                w_new, dW_eff = fold_bf16_rtn(mod.weight.data, dW_task)
                            elif reg_name == "bf16_task_boundary_sr":
                                w_new, dW_eff = fold_bf16_faircast_sr(mod.weight.data, dW_task, rng=sr_rngs[nm])
                            elif reg_name == "fp8_task_boundary_rtn":
                                s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
                                w_new, dW_eff = fold_fp8_e4m3_rtn(mod.weight.data, dW_task, s_gpu)
                            elif reg_name == "fp8_task_boundary_sr":
                                s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
                                w_new, dW_eff = fold_fp8_e4m3_sr(mod.weight.data, dW_task, s_gpu, rng=sr_rngs[nm])
                            else:
                                raise ValueError(reg_name)
                            if nm in probe_set:
                                dw_sq = float((dW_task * dW_task).sum().item())
                                t_zfs.append(float(((dW_eff == 0.0) & (dW_task.abs() > 0.0)).float().mean().item()))
                                if dw_sq > 1e-30:
                                    t_als.append(float((dW_eff * dW_task).sum().item()) / dw_sq)
                            mod.weight.data = w_new
                            st.B.data.zero_()
                            st.invalidate_zero_cache()
                        if t_zfs:
                            step_zfs.append(float(np.mean(t_zfs)))
                        if t_als:
                            step_als.append(float(np.mean(t_als)))

                del opt, b_params, b_task_master

                # Evaluate all 4 tasks after task t_idx -> row t_idx of 4x4 matrix R_{t,j}.
                model.eval()
                row_acc: list[float] = []
                row_nll: list[float] = []
                ctx = controller.using_bank(bank, enabled=True) if is_unfolded else controller.base_only()
                with ctx:
                    for ev_tk in CL4_TASKS:
                        ev_r = eval_cl4_task_accuracy(model, cl4_tasks[ev_tk], pad_id, eval_bs, device)
                        row_acc.append(ev_r["acc"])
                        row_nll.append(ev_r["choice_nll"])
                acc_matrix.append(row_acc)
                nll_matrix.append(row_nll)

            # Verify base-weight immutability on unfolded runs (bf16 and FP8 bases).
            if is_unfolded and not is_fp8:
                controller.assert_base_weights_unmodified()
            elif fp8_start_hashes:
                for nm, mod in linears:
                    assert _tensor_sha256(mod.weight) == fp8_start_hashes[nm], f"FP8 base mutated on {nm}"

            # Final cumulative U_0 leak + MMLU-1000 + WikiText-2 after all 4 tasks
            cum_u0_leak_sq = cum_eff_fro_sq = 0.0
            with torch.no_grad():
                for nm, U0_g in u0_probes_gpu.items():
                    if is_unfolded:
                        st = bank.modules[nm]
                        dW_eff = st.bank_B @ st.bank_A
                        u0_sq = float(((st.bank_B @ (st.bank_A @ U0_g)) ** 2).sum().item())
                    else:
                        mod = controller.wrapped_modules[nm].base_linear
                        dW_eff = mod.weight.data.float() - start_weights[nm].to(device=device, dtype=torch.float32)
                        u0_sq = float(((dW_eff @ U0_g) ** 2).sum().item())
                    cum_eff_fro_sq += float((dW_eff * dW_eff).sum().item())
                    cum_u0_leak_sq += u0_sq

            ctx = controller.using_bank(bank, enabled=True) if is_unfolded else controller.base_only()
            with ctx:
                wt2_end = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs, device=device)
                mmlu_end = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs, device=device)
            ref_m = mmlu_fp8_base if is_fp8 else base_mmlu
            ref_w = wt2_fp8_base if is_fp8 else base_wt2
            kl_ref = compute_mmlu_kl_metrics(ref_m, mmlu_end)

            R = np.array(acc_matrix, dtype=np.float64)
            final_acc = float(R[-1, :].mean())
            learn_acc = float(np.diag(R).mean())
            bwt = float(np.mean([R[-1, j] - R[j, j] for j in range(len(CL4_TASKS) - 1)]))
            base_cl4_mean = float(np.mean([(c3["base_fp8_cl4"] if is_fp8 else c3["base_bf16_cl4"])[tk]["acc"] for tk in CL4_TASKS]))

            rec = {
                "seed": sd,
                "regime": reg_name,
                "precision_track": "fp8_e4m3" if is_fp8 else "bf16",
                "acc_matrix_4x4": acc_matrix,
                "choice_nll_matrix_4x4": nll_matrix,
                "final_avg_acc": round(final_acc, 5),
                "final_avg_acc_delta_vs_track_base": round(final_acc - base_cl4_mean, 5),
                "learning_acc_diag": round(learn_acc, 5),
                "backward_transfer_bwt": round(bwt, 5),
                "mean_fold_zero_frac": round(float(np.mean(step_zfs)), 6) if step_zfs else 0.0,
                "mean_fold_alpha": round(float(np.mean(step_als)), 6) if step_als else 1.0,
                "cum_probe_eff_fro_sq": float(f"{cum_eff_fro_sq:.4e}"),
                "cum_probe_u0_leak_sq": float(f"{cum_u0_leak_sq:.4e}"),
                "wikitext2_ppl": wt2_end["ppl"],
                "wikitext2_delta_ppl_vs_track_base": round(wt2_end["ppl"] - ref_w["ppl"], 6),
                "mmlu_acc": mmlu_end["acc"],
                "mmlu_delta_acc_vs_track_base": kl_ref["delta_acc"],
                "mmlu_kl_4way_vs_track_base": kl_ref["kl_4way_mean"],
                "mmlu_kl_vocab_vs_track_base": kl_ref["kl_vocab_mean"],
                "elapsed_sec": round(time.perf_counter() - t_reg0, 2),
            }
            seed_store[reg_name] = rec
            atomic_write_json(ckpt_path, state)
            print(
                f"[SAVED] {ckpt_path} | [CL4 s={sd} {reg_name:32s}] "
                f"ACC={final_acc:.4f} (LA={learn_acc:.4f}, BWT={bwt:+.4f}) | "
                f"MMLU={mmlu_end['acc']:.4f} ({kl_ref['delta_acc']:+.4f}) KLv={kl_ref['kl_vocab_mean']:.4f} | "
                f"WT2={wt2_end['ppl']:.3f} ({rec['wikitext2_delta_ppl_vs_track_base']:+.4f}) | "
                f"U0={rec['cum_probe_u0_leak_sq']:.2e} ({rec['elapsed_sec']}s)",
                flush=True,
            )
            del bank, pm_hist_B, pm_hist_A
            torch.cuda.empty_cache()

        del task_A_cpu

    # Aggregate 3-seed mean +/- std summary across all regimes
    agg: dict[str, Any] = {}
    for reg_name in regimes:
        vals = [c3["runs"][str(sd)][reg_name] for sd in seeds if str(sd) in c3["runs"] and reg_name in c3["runs"][str(sd)]]
        if not vals:
            continue
        agg[reg_name] = {
            "n_seeds": len(vals),
            "final_avg_acc_mean": round(float(np.mean([v["final_avg_acc"] for v in vals])), 5),
            "final_avg_acc_std": round(float(np.std([v["final_avg_acc"] for v in vals])), 5),
            "learning_acc_mean": round(float(np.mean([v["learning_acc_diag"] for v in vals])), 5),
            "learning_acc_std": round(float(np.std([v["learning_acc_diag"] for v in vals])), 5),
            "bwt_mean": round(float(np.mean([v["backward_transfer_bwt"] for v in vals])), 5),
            "bwt_std": round(float(np.std([v["backward_transfer_bwt"] for v in vals])), 5),
            "mmlu_acc_mean": round(float(np.mean([v["mmlu_acc"] for v in vals])), 5),
            "mmlu_acc_std": round(float(np.std([v["mmlu_acc"] for v in vals])), 5),
            "mmlu_kl_vocab_mean": round(float(np.mean([v["mmlu_kl_vocab_vs_track_base"] for v in vals])), 6),
            "mmlu_kl_4way_mean": round(float(np.mean([v["mmlu_kl_4way_vs_track_base"] for v in vals])), 6),
            "wt2_delta_ppl_mean": round(float(np.mean([v["wikitext2_delta_ppl_vs_track_base"] for v in vals])), 6),
            "u0_leak_sq_mean": float(f"{float(np.mean([v['cum_probe_u0_leak_sq'] for v in vals])):.4e}"),
            "zero_frac_mean": round(float(np.mean([v["mean_fold_zero_frac"] for v in vals])), 6),
        }
    c3["multiseed_summary"] = agg
    _restore_dtype_and_weights(linears, backup_cpu)
    controller.assert_base_weights_unmodified()
    model.eval()
    atomic_write_json(ckpt_path, state)
    del fp8_base_cpu, fp8_scale_cpu, u0_probes_gpu
    return c3


# ---------------------------------------------------------------------------
# Minimal-Dispatch and `torch.compile` Serving Latency Benchmark
# ---------------------------------------------------------------------------

class _MinimalStaticUnfoldedLinear(nn.Module):
    """Zero-branch, pre-scaled static unfolded fp32 residual linear for production serving."""

    def __init__(self, base_linear: nn.Linear, A_fp32: torch.Tensor, B_fp32: torch.Tensor) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.register_buffer("A_fp32", A_fp32.contiguous())
        self.register_buffer("B_fp32", B_fp32.contiguous())

    @property
    def in_features(self) -> int:
        return int(self.base_linear.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base_linear.out_features)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_linear.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base_linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_linear(x)
        xf = x.to(torch.float32)
        h = F.linear(xf, self.A_fp32)
        d = F.linear(h, self.B_fp32)
        return y + d.to(y.dtype)


@contextmanager
def _swap_minimal_static_unfolded(
    model: nn.Module,
    controller: BankAdapterController,
    rank: int,
    seed: int,
    device: torch.device,
) -> Iterator[int]:
    """Temporarily replace `UnfoldedBankLinear` modules with `_MinimalStaticUnfoldedLinear`."""
    saved: list[tuple[nn.Module, str, nn.Module]] = []
    rng = make_generator(seed + 4444 + rank, device=device)
    total_bytes = 0
    try:
        for nm, wrapped in controller.wrapped_modules.items():
            parts = nm.split(".")
            parent: nn.Module = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            attr = parts[-1]
            bl = wrapped.base_linear
            d_out, d_in = int(bl.out_features), int(bl.in_features)
            A = torch.randn(rank, d_in, generator=rng, dtype=torch.float32, device=device) * (1.0 / math.sqrt(d_in))
            B = torch.randn(d_out, rank, generator=rng, dtype=torch.float32, device=device) * 1e-3
            total_bytes += int((A.numel() + B.numel()) * 4)
            saved.append((parent, attr, wrapped))
            setattr(parent, attr, _MinimalStaticUnfoldedLinear(bl, A, B))
        yield total_bytes
    finally:
        for parent, attr, orig in saved:
            setattr(parent, attr, orig)
        torch.cuda.empty_cache()


@torch.inference_mode()
def run_compiled_latency_benchmark(
    model: nn.Module,
    controller: BankAdapterController,
    wt2_blocks: torch.Tensor,
    pad_id: int,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare eager and `torch.compile` serving latency on A100 across `base_bf16` and
    minimal-dispatch static unfolded linear layers (`r=16, 32`).
    """
    print("\n--- [LATENCY] Minimal-Dispatch and torch.compile Serving Benchmark ---", flush=True)
    # Disable gradient checkpointing during serving latency measurements.
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    backbone, _, _ = resolve_text_backbone_and_head(model)
    if backbone is not None and hasattr(backbone, "gradient_checkpointing_disable"):
        backbone.gradient_checkpointing_disable()
    model.eval()

    prompt_bs1_l1024 = wt2_blocks[:1, :1024].to(device)
    prompt_decode_256 = wt2_blocks[:1, :256].to(device)
    base_weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    def _bench_prefill_and_generate(gen_toks: int = 64) -> dict[str, float]:
        mask1 = torch.ones_like(prompt_bs1_l1024, dtype=torch.long)
        pos1 = torch.arange(prompt_bs1_l1024.shape[1], dtype=torch.long, device=device).unsqueeze(0)
        for _ in range(3):
            if backbone is not None:
                _ = backbone(input_ids=prompt_bs1_l1024, attention_mask=mask1, position_ids=pos1, use_cache=False)
            else:
                _ = model(input_ids=prompt_bs1_l1024, attention_mask=mask1, position_ids=pos1, use_cache=False)
        pf_ms: list[float] = []
        for _ in range(12):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            if backbone is not None:
                _ = backbone(input_ids=prompt_bs1_l1024, attention_mask=mask1, position_ids=pos1, use_cache=False)
            else:
                _ = model(input_ids=prompt_bs1_l1024, attention_mask=mask1, position_ids=pos1, use_cache=False)
            e1.record()
            torch.cuda.synchronize()
            pf_ms.append(float(e0.elapsed_time(e1)))

        mask_d = torch.ones_like(prompt_decode_256, dtype=torch.long)
        for _ in range(1):
            _ = model.generate(
                input_ids=prompt_decode_256, attention_mask=mask_d,
                max_new_tokens=gen_toks, min_new_tokens=gen_toks,
                do_sample=False, use_cache=True, pad_token_id=int(pad_id),
            )
        dec_ms: list[float] = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            _ = model.generate(
                input_ids=prompt_decode_256, attention_mask=mask_d,
                max_new_tokens=gen_toks, min_new_tokens=gen_toks,
                do_sample=False, use_cache=True, pad_token_id=int(pad_id),
            )
            e1.record()
            torch.cuda.synchronize()
            dec_ms.append(float(e0.elapsed_time(e1)) / float(gen_toks))
        return {
            "prefill_bs1_l1024_ms": round(float(np.median(pf_ms)), 3),
            "decode_generate_64tok_ms_per_tok": round(float(np.median(dec_ms)), 3),
        }

    def _bench_compiled_backbone_step(use_compile: bool, compile_mode: str = "default") -> dict[str, Any]:
        """Measure pure single-token backbone forward (L=1) eager vs torch.compile to isolate Python launch overhead."""
        target = backbone if backbone is not None else model
        tok1 = prompt_decode_256[:, :1].contiguous()
        mask1 = torch.ones_like(tok1, dtype=torch.long)
        pos1 = torch.zeros_like(tok1, dtype=torch.long)

        def _step_fn(x_ids: torch.Tensor, m: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
            return target(input_ids=x_ids, attention_mask=m, position_ids=p, use_cache=False).last_hidden_state

        try:
            fn = torch.compile(_step_fn, mode=compile_mode) if use_compile else _step_fn
            # Warmup (includes Inductor/CUDA graph capture)
            for _ in range(5):
                _ = fn(tok1, mask1, pos1)
            torch.cuda.synchronize()
            ts: list[float] = []
            for _ in range(40):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                _ = fn(tok1, mask1, pos1)
                e1.record()
                torch.cuda.synchronize()
                ts.append(float(e0.elapsed_time(e1)))
            return {"ok": True, "l1_step_ms": round(float(np.median(ts)), 3), "iqr_ms": round(float(np.percentile(ts, 75) - np.percentile(ts, 25)), 3)}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
        finally:
            if use_compile:
                torch._dynamo.reset()

    out: dict[str, Any] = {"base_weight_vram_mb": round(base_weight_bytes / (1024.0 ** 2), 2), "configs": {}}

    # 1. Base bf16
    with controller.base_only():
        b_gen = _bench_prefill_and_generate()
        b_l1_eager = _bench_compiled_backbone_step(use_compile=False)
        b_l1_comp = _bench_compiled_backbone_step(use_compile=True, compile_mode="reduce-overhead")
        if not b_l1_comp["ok"]:
            b_l1_comp = _bench_compiled_backbone_step(use_compile=True, compile_mode="default")
    out["configs"]["base_bf16"] = {
        **b_gen,
        "l1_eager_step": b_l1_eager,
        "l1_compiled_step": b_l1_comp,
    }
    print(f"  [LATENCY base_bf16] {json.dumps(out['configs']['base_bf16'])}", flush=True)

    # 2. Minimal static unfolded r=16 and r=32
    for r in (16, 32):
        with _swap_minimal_static_unfolded(model, controller, rank=r, seed=seed, device=device) as adpt_b:
            r_gen = _bench_prefill_and_generate()
            r_l1_eager = _bench_compiled_backbone_step(use_compile=False)
            r_l1_comp = _bench_compiled_backbone_step(use_compile=True, compile_mode="reduce-overhead")
            if not r_l1_comp["ok"]:
                r_l1_comp = _bench_compiled_backbone_step(use_compile=True, compile_mode="default")
        rec = {
            "rank": r,
            "adapter_vram_mb": round(adpt_b / (1024.0 ** 2), 2),
            "adapter_vram_pct_of_base": round(100.0 * adpt_b / max(1, base_weight_bytes), 3),
            **r_gen,
            "decode_generate_overhead_pct": round(100.0 * (r_gen["decode_generate_64tok_ms_per_tok"] / b_gen["decode_generate_64tok_ms_per_tok"] - 1.0), 2),
            "prefill_overhead_pct": round(100.0 * (r_gen["prefill_bs1_l1024_ms"] / b_gen["prefill_bs1_l1024_ms"] - 1.0), 2),
            "l1_eager_step": r_l1_eager,
            "l1_compiled_step": r_l1_comp,
        }
        if b_l1_eager["ok"] and r_l1_eager["ok"]:
            rec["l1_eager_overhead_pct"] = round(100.0 * (r_l1_eager["l1_step_ms"] / b_l1_eager["l1_step_ms"] - 1.0), 2)
        if b_l1_comp["ok"] and r_l1_comp["ok"]:
            rec["l1_compiled_overhead_pct"] = round(100.0 * (r_l1_comp["l1_step_ms"] / b_l1_comp["l1_step_ms"] - 1.0), 2)
        out["configs"][f"minimal_static_r{r}"] = rec
        print(f"  [LATENCY minimal_static_r{r}] {json.dumps(rec)}", flush=True)

    return out


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="The Precision Trap: FP8 Isolation, Continual Adaptation, and Latency Suite")
    ap.add_argument("--models", type=str, default="qwen7b")
    ap.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "continual_cl4"))
    ap.add_argument("--calib-dir", type=str, default=str(REPO_ROOT / "results" / "calib_cache"))
    ap.add_argument(
        "--pillars",
        type=str,
        default="p4,p1,p2,p3",
        help="Comma-separated benchmark suites: p4 (latency), p1 (FP8/master stress), p2 (Dolly-15k), p3 (CL4).",
    )
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--tau7", type=float, default=15.0)
    ap.add_argument("--k0", type=int, default=128)
    ap.add_argument("--n-mmlu", type=int, default=1000)
    ap.add_argument("--eval-bs", type=int, default=0)
    ap.add_argument("--q-chunk", type=int, default=256)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    calib_dir = Path(args.calib_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pillars = {p.strip().lower() for p in args.pillars.split(",") if p.strip()}
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())

    runtime_info = configure_deterministic_runtime(seed=42, q_chunk=args.q_chunk)
    print(f"[RUNTIME] {json.dumps(runtime_info)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0

    for tag in [m.strip() for m in args.models.split(",") if m.strip()]:
        spec: ModelSpec = MODEL_SPECS[tag]
        ckpt_path = out_dir / f"{tag}.json"
        state: dict[str, Any] = json.loads(ckpt_path.read_text(encoding="utf-8")) if (args.resume and ckpt_path.exists()) else {}
        if state:
            print(f"[RESUME {tag}] Loaded existing checkpoint {ckpt_path}", flush=True)

        calib_path = calib_dir / f"calib_cache_{tag}_T3.0.pt"
        calib_cache = KfacCalibrationCache.load(calib_path, device="cpu")
        model, tokenizer, model_meta = load_real_or_tiny_model(spec, device=device, dry_run=False, q_chunk=args.q_chunk)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
        eval_bs_bf16 = args.eval_bs if args.eval_bs > 0 else (32 if gpu_vram_gb >= 70.0 else 16)
        eval_bs_fp32 = 16 if gpu_vram_gb >= 70.0 else (1 if tag == "qwen35_9b" else 4)

        controller = attach_unfolded_bank_adapters(model, freeze_base=True, record_fingerprints=True)
        controller.set_adapter_enabled(False)
        linears = iter_target_linears(model)
        backup_cpu = backup_base_weights_cpu(linears)
        non_target_hashes = _hash_non_target_weights(model)

        try:
            wt2_blocks, wt2_meta = load_wikitext2_test_blocks(tokenizer, seq_len=1024, max_blocks=0, dry_run=False, model_key=tag)
            mmlu_items, choice_ids, mmlu_meta = load_mmlu_1000_stratified(
                tokenizer, n_items=args.n_mmlu, max_len=1024, seed=42, dry_run=False, model_key=tag
            )
            state["code_sha256"] = compute_repo_code_sha256()
            state["runtime"] = runtime_info
            state["model_meta"] = model_meta
            state["wikitext2_meta"] = wt2_meta
            state["mmlu_meta"] = mmlu_meta
            atomic_write_json(ckpt_path, state)

            # Serving latency benchmark first (before gradient checkpointing is enabled).
            if "p4" in pillars and "pillar_c4_compiled_latency" not in state:
                state["pillar_c4_compiled_latency"] = run_compiled_latency_benchmark(
                    model=model, controller=controller, wt2_blocks=wt2_blocks,
                    pad_id=pad_id, device=device, seed=42,
                )
                atomic_write_json(ckpt_path, state)
                print(f"[SAVED] {ckpt_path} | [LATENCY DONE {tag}]", flush=True)

            # Base BF16 reference
            with controller.base_only():
                base_wt2 = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
                base_mmlu = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
            state["base_bf16_ref"] = {"wikitext2_ppl": base_wt2["ppl"], "mmlu_acc": base_mmlu["acc"]}

            # OCP FP8-E4M3 isolation, Persistent-Master SR, and FP8 K=1..100
            if "p1" in pillars:
                need_fp32_ref = not state.get("pillar_c1_fp8_and_master", {}).get("fp8_weight_grid_isolation")
                ref_fp32_mmlu = None
                if need_fp32_ref:
                    print(f"  [FP8-ISO {tag}] Computing Act_fp32 reference for W_fp8 vs W_bf16 isolation...", flush=True)
                    with controller.base_only(), _strict_fp32_text_execution(model):
                        ref_fp32_mmlu = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
                    controller.assert_base_weights_unmodified()
                    _assert_non_target_weights_unchanged(model, non_target_hashes)
                run_fp8_isolation_and_master(
                    model=model, controller=controller, linears=linears, backup_cpu=backup_cpu,
                    calib_cache=calib_cache, wt2_blocks=wt2_blocks, mmlu_items=mmlu_items,
                    choice_ids=choice_ids, pad_id=pad_id, base_wt2=base_wt2, base_mmlu=base_mmlu,
                    ref_fp32_mmlu=ref_fp32_mmlu, eval_bs_bf16=eval_bs_bf16, eval_bs_fp32=eval_bs_fp32,
                    tau7=args.tau7, k0=args.k0, device=device, seed=42, ckpt_path=ckpt_path,
                    state=state, non_target_hashes=non_target_hashes,
                )
                del ref_fp32_mmlu
                gc.collect()

            # Eight-task Dolly-15k baselines and fixed-rank K-FAC/SVD consolidation
            if "p2" in pillars:
                dolly_tasks, dolly_audit = load_decontaminated_dolly_tasks(
                    tokenizer=tokenizer, wt2_blocks=wt2_blocks, mmlu_items=mmlu_items,
                    n_train_per_task=100, n_val_per_task=40, max_seq_len=256, seed=42, model_key=tag,
                )
                run_dolly_baselines(
                    model=model, controller=controller, linears=linears, backup_cpu=backup_cpu,
                    calib_cache=calib_cache, tasks=dolly_tasks, dolly_audit=dolly_audit,
                    wt2_blocks=wt2_blocks, mmlu_items=mmlu_items, choice_ids=choice_ids,
                    pad_id=pad_id, base_wt2=base_wt2, base_mmlu=base_mmlu,
                    rank=16, scale_mult=2.0, steps_per_task=25, train_bs=4, train_lr=3e-4,
                    eval_bs=eval_bs_bf16, k0=args.k0, device=device, seed=42,
                    ckpt_path=ckpt_path, state=state,
                )
                del dolly_tasks
                gc.collect()

            # Three-seed disjoint 4-task continual learning (BF16 and FP8-E4M3)
            if "p3" in pillars:
                cl4_tasks, cl4_audit = load_decontaminated_cl4_tasks(
                    tokenizer=tokenizer, wt2_blocks=wt2_blocks, mmlu_items=mmlu_items,
                    n_train=160, n_val=150, max_seq_len=224, seed=42, model_key=tag,
                )
                print(f"[CL4 13-GRAM AUDIT {tag}] {json.dumps(cl4_audit)}", flush=True)
                run_cl4_multiseed(
                    model=model, controller=controller, linears=linears, backup_cpu=backup_cpu,
                    calib_cache=calib_cache, cl4_tasks=cl4_tasks, cl4_audit=cl4_audit,
                    wt2_blocks=wt2_blocks, mmlu_items=mmlu_items, choice_ids=choice_ids,
                    pad_id=pad_id, base_wt2=base_wt2, base_mmlu=base_mmlu,
                    seeds=seeds, rank=16, scale_mult=2.0, steps_per_task=40, train_bs=4,
                    train_lr=3e-4, eval_bs=eval_bs_bf16, k0=args.k0, device=device,
                    ckpt_path=ckpt_path, state=state,
                )
                del cl4_tasks
                gc.collect()

            atomic_write_json(ckpt_path, state)
            print(f"[SAVED] {ckpt_path} | [BENCHMARKS COMPLETE {tag}]", flush=True)
        finally:
            controller.detach()
            del backup_cpu, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    write_sha256sums(out_dir)
    print(f"[DONE] Precision Trap GPU Suite complete -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
