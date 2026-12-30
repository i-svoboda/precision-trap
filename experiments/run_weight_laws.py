"""All-layer weight-rounding laws, FP8 error-feedback, and real-AdamW evaluation runner.

Evaluates four components:
  1. `all_layers`: Full-layer Benford-Cauchy and stochastic-rounding sweep across all target
     linear layers under unbounded `p <= 14` mantissa rounding and per-row E8M0 OCP
     `float8_e4m3fn`, together with Eq. (5) variance-weighted block-correlated lower bounds.
  2. `fp8_k100`: Persistent-master deterministic error-feedback (`fp8_persistent_master_ef`)
     over `FP8 K=1..100`, plus `Act_fp32` isolation at `FP8 K=100` across five regimes
     (`unfolded`, `rec_rtn`, `rec_sr`, `pm_sr`, `pm_ef`).
  3. `fp8_cl4`: Matched 3-seed (`42, 43, 44`) `CL4` runs in `FP8-E4M3` for
     `fp8_unfolded_fp32_fixed_r16_svd` and `fp8_persistent_master_ef`, real-AdamW
     Benford-Cauchy erasure fit, and MMLU vocabulary-shift diagnostics.
  4. `ministral_bos_recalib`: Re-calibrates `U_0` on decontaminated FineWeb-Edu tokens with
     explicit `<bos>` prepended (`bos_prepended=True`) and runs the full-layer sweep across
     all 238 linear layers of Ministral-3-8B.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import integrate
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from precision_trap.bank_adapter import (  # noqa: E402
    BankAdapterController,
    _tensor_sha256,
    attach_unfolded_bank_adapters,
    fold_bf16_rtn,
    quantize_mantissa_rne,
    quantize_mantissa_sr,
)
from precision_trap.kfac import KfacCalibrationCache  # noqa: E402
from experiments.common_utils import (  # noqa: E402
    MODEL_SPECS,
    ModelSpec,
    atomic_write_json,
    compute_repo_code_sha256,
    configure_deterministic_runtime,
    iter_target_linears,
    make_generator,
    safe_ratio,
    write_sha256sums,
)
from experiments.calibrate_subspaces import (  # noqa: E402
    build_clean_fineweb_edu_sequences,
    collect_c0_u0_and_gate_moments,
    load_forbidden_eval_13grams,
    load_real_or_tiny_model,
)
from experiments.run_activation_isolation import (  # noqa: E402
    _assert_non_target_weights_unchanged,
    _collate_sft_batch,
    _compute_sft_ce_loss,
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
    CL4_TASKS,
    consolidate_fp32_bank_fixed_rank,
    eval_cl4_task_accuracy,
    fold_fp8_e4m3_rtn,
    fold_fp8_e4m3_sr,
    load_decontaminated_cl4_tasks,
    quantize_fp8_e4m3_rtn,
)


def p_zero_exact_bc(tau: float) -> float:
    t = float(tau)
    val, _ = integrate.quad(
        lambda m: (2.0 / math.pi) * math.atan(t / (2.0 * (1.0 + m))) / ((1.0 + m) * math.log(2.0)),
        0.0,
        1.0,
        epsabs=1e-12,
        epsrel=1e-12,
    )
    return float(val)


@torch.no_grad()
def _ulp_for_p(w_fp32: torch.Tensor, p: int) -> torch.Tensor:
    """Exact local floating-point ULP spacing for significand width p on nonzero entries."""
    ax = w_fp32.abs()
    _, exp = torch.frexp(ax.clamp(min=1e-30))
    # frexp returns m in [0.5, 1), e with ax = m * 2^e => binade floor is 2^{e-1}, ULP = 2^{e-1-p}
    return torch.ldexp(torch.ones_like(ax), exp - 1 - int(p))


@torch.no_grad()
def run_all_layers_sweep_and_block_bounds(
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    u0_lookup: dict[str, torch.Tensor],  # module_name -> CPU float32 [d_in, k0]
    *,
    k0: int = 128,
    rank: int = 16,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    """Full-layer weight-rounding sweep and Eq. (5) variance-weighted block-correlated floor.

    Sweeps every target linear layer across:
      - Unbounded-exponent mantissa widths `p in (3, 5, 7, 10, 14)` and `tau7 in (0.2, ..., 50.0)`.
      - Per-row E8M0 OCP `float8_e4m3fn` over the same `tau7` grid.
      - Variance-weighted Eq. (5) block-correlated lower bounds using pretrained `W_0` bf16 ULPs
        at `tau7=15` across `B in {1, 2, 4, 8, 16, 32, 64, 96, 128}`.
    """
    t0 = time.perf_counter()
    print(f"\n--- [FULL-LAYERS] Full-layer precision sweep and Eq. (5) block floor ({len(linears)} layers) ---", flush=True)
    p_grid = (3, 5, 7, 10, 14)
    tau7_grid = (0.2, 0.5, 1.0, 2.0, 5.0, 15.0, 50.0)
    block_sizes = (1, 2, 4, 8, 16, 32, 64, 96, 128)

    # Accumulators keyed by (grid_name, p, tau7)
    acc: dict[tuple[str, int, float], dict[str, Any]] = {}
    for p in p_grid:
        for t7 in tau7_grid:
            acc[("frexp", p, t7)] = {
                "tau_ps": [], "rtn_zf": [], "sr_zf": [],
                "sum_dw_sq": 0.0, "sum_iso_sq": 0.0,
                "sum_rtn_u0": 0.0, "sum_sr_u0": 0.0, "sum_sr_dot": 0.0,
                "unf_u0": 0.0, "unf_orth": 0.0,
            }
    for t7 in tau7_grid:
        acc[("ocp_e4m3_e8m0", 3, t7)] = {
            "tau_ps": [], "rtn_zf": [], "sr_zf": [],
            "sum_dw_sq": 0.0, "sum_iso_sq": 0.0,
            "sum_rtn_u0": 0.0, "sum_sr_u0": 0.0, "sum_sr_dot": 0.0,
            "unf_u0": 0.0, "unf_orth": 0.0,
        }

    # Real-weight Eq. (5) block-correlated accumulators (at bf16 tau7=15.0)
    blk_unw: dict[int, list[float]] = {B: [] for B in block_sizes}
    blk_dedup: dict[int, list[float]] = {B: [] for B in block_sizes}
    blk_pos: dict[int, list[float]] = {B: [] for B in block_sizes}
    blk_realw_num: dict[int, float] = {B: 0.0 for B in block_sizes}
    blk_realw_iso_den: dict[int, float] = {B: 0.0 for B in block_sizes}
    blk_realw_sr_den: dict[int, float] = {B: 0.0 for B in block_sizes}
    seen_u0_hashes: set[str] = set()

    rng_gpu = make_generator(seed + 40404, device=device)

    for m_i, (nm, _) in enumerate(linears):
        W0 = backup_cpu[nm].to(device=device, dtype=torch.float32)
        d_out, d_in = int(W0.shape[0]), int(W0.shape[1])
        U0 = u0_lookup[nm].to(device=device, dtype=torch.float32)
        k_eff = int(U0.shape[1])
        iso_fac = float(k_eff) / float(d_in)
        sigma_w = float(torch.sqrt((W0 * W0).mean()).item())

        u0_h = hashlib.sha256(u0_lookup[nm].contiguous().numpy().tobytes()).hexdigest()[:16]
        is_uniq_u0 = u0_h not in seen_u0_hashes
        seen_u0_hashes.add(u0_h)

        # Deterministic unit null-space low-rank update per layer: A_null U_0 = 0, RMS(B_unit @ A_null) = 1
        rng_m = make_generator(seed + 10007 + m_i * 131, device=device)
        A_raw = torch.randn(d_in, rank, generator=rng_m, device=device, dtype=torch.float32)
        for _ in range(2):
            A_raw = A_raw - U0 @ (U0.T @ A_raw)
        Q_a, _ = torch.linalg.qr(A_raw, mode="reduced")
        A_null = Q_a.T.contiguous()  # [rank, d_in]
        B_raw = torch.randn(d_out, rank, generator=rng_m, device=device, dtype=torch.float32)
        dW_unit = B_raw @ A_null
        u_rms = float(torch.sqrt((dW_unit * dW_unit).mean()).item())
        B_unit = B_raw / max(u_rms, 1e-30)
        dW_unit = dW_unit / max(u_rms, 1e-30)

        # Exact real-weight Eq. (5) variance-weighted block floor using real pretrained W0 bf16 ULPs at tau7=15
        sigma_d15 = (2.0 ** (-7)) * sigma_w / 15.0
        dW15 = dW_unit * sigma_d15
        W0_bf16 = quantize_mantissa_rne(W0, 7)
        u_bf16 = _ulp_for_p(W0_bf16, 7)
        abs_dw = dW15.abs()
        # Exact coordinate SR variance for |dW| <= u (clamped to local cell remainder for rare tiny-W entries)
        q_local = (abs_dw / u_bf16.clamp(min=1e-30)).clamp(0.0, 1.0)
        var_mat = (u_bf16 * u_bf16) * q_local * (1.0 - q_local)  # [d_out, d_in]
        col_var = var_mat.sum(dim=0)  # [d_in] column-summed SR variance on pretrained W0
        row_lev = (U0 * U0).sum(dim=1)  # [d_in]
        for B in block_sizes:
            n_blk = d_in // B
            if n_blk < 1:
                continue
            lim = n_blk * B
            Ub = U0[:lim].view(n_blk, B, k_eff)
            G = torch.bmm(Ub, Ub.transpose(1, 2))
            evals = torch.linalg.eigvalsh(G)[:, 0].clamp(min=0.0)
            unw = float(evals.mean().item()) / iso_fac
            blk_unw[B].append(unw)
            if is_uniq_u0:
                blk_dedup[B].append(unw)
            blk_pos[B].append(float((evals > 1e-8).float().mean().item()))
            V_blk = col_var[:lim].view(n_blk, B).sum(dim=1)
            blk_realw_num[B] += float((evals * V_blk).sum().item())
            blk_realw_iso_den[B] += iso_fac * float(V_blk.sum().item())
            blk_realw_sr_den[B] += float((col_var[:lim] * row_lev[:lim]).sum().item())
        del dW15, W0_bf16, u_bf16, abs_dw, q_local, var_mat, col_var

        # Unbounded-exponent frexp/ldexp sweep over p in (3, 5, 7, 10, 14)
        for p in p_grid:
            eps_p = 2.0 ** (-p)
            W0_p = quantize_mantissa_rne(W0, p)
            w_rms = float(torch.sqrt((W0_p * W0_p).mean()).item())
            for t7 in tau7_grid:
                bucket = acc[("frexp", p, t7)]
                sigma_d = (2.0 ** (-7)) * sigma_w / float(t7)
                dW = dW_unit * sigma_d
                dw_sq = float((dW * dW).sum().item())
                dw_rms = math.sqrt(dw_sq / float(d_out * d_in))
                bucket["tau_ps"].append(eps_p * w_rms / max(dw_rms, 1e-30))
                bucket["sum_dw_sq"] += dw_sq
                bucket["sum_iso_sq"] += iso_fac * dw_sq

                W_rtn = quantize_mantissa_rne(W0_p + dW, p)
                dW_rtn = W_rtn - W0_p
                bucket["sum_rtn_u0"] += float(((dW_rtn @ U0) ** 2).sum().item())
                bucket["rtn_zf"].append(float(((dW_rtn == 0.0) & (dW.abs() > 0.0)).float().mean().item()))
                del W_rtn, dW_rtn

                W_sr = quantize_mantissa_sr(W0_p + dW, p, rng=rng_gpu)
                dW_sr = W_sr - W0_p
                bucket["sum_sr_u0"] += float(((dW_sr @ U0) ** 2).sum().item())
                bucket["sum_sr_dot"] += float((dW_sr * dW).sum().item())
                bucket["sr_zf"].append(float(((dW_sr == 0.0) & (dW.abs() > 0.0)).float().mean().item()))
                del W_sr, dW_sr

                # Unfolded numerical floor on span(U0) vs U0^perp at (p=7, t7=50)
                if p == 7 and t7 == 50.0:
                    B_s = B_unit * sigma_d
                    C_p = torch.randn(k_eff, 16, generator=rng_gpu, device=device, dtype=torch.float32)
                    X_u0 = U0 @ C_p
                    X_o = torch.randn(d_in, 16, generator=rng_gpu, device=device, dtype=torch.float32)
                    X_o = X_o - U0 @ (U0.T @ X_o)
                    X_o = X_o * (torch.linalg.norm(X_u0) / torch.linalg.norm(X_o).clamp(min=1e-12))
                    dy_u = quantize_mantissa_rne(B_s @ (A_null @ X_u0), p)
                    dy_o = quantize_mantissa_rne(B_s @ (A_null @ X_o), p)
                    bucket["unf_u0"] += float((dy_u * dy_u).sum().item())
                    bucket["unf_orth"] += float((dy_o * dy_o).sum().item())
                    del B_s, C_p, X_u0, X_o, dy_u, dy_o
                del dW
            del W0_p

        # OCP float8_e4m3fn with per-row E8M0 scale sweep (matches Sec. 4 and Sec. 5 grid)
        W0_fp8_bf16, s_row = quantize_fp8_e4m3_rtn(W0)
        W0_fp8_f = W0_fp8_bf16.float()
        w_rms_fp8 = float(torch.sqrt((W0_fp8_f * W0_fp8_f).mean()).item())
        for t7 in tau7_grid:
            bucket = acc[("ocp_e4m3_e8m0", 3, t7)]
            sigma_d = (2.0 ** (-7)) * sigma_w / float(t7)
            dW = dW_unit * sigma_d
            dw_sq = float((dW * dW).sum().item())
            dw_rms = math.sqrt(dw_sq / float(d_out * d_in))
            bucket["tau_ps"].append((2.0 ** (-3)) * w_rms_fp8 / max(dw_rms, 1e-30))
            bucket["sum_dw_sq"] += dw_sq
            bucket["sum_iso_sq"] += iso_fac * dw_sq

            _, dW_rtn = fold_fp8_e4m3_rtn(W0_fp8_bf16, dW, s_row)
            bucket["sum_rtn_u0"] += float(((dW_rtn @ U0) ** 2).sum().item())
            bucket["rtn_zf"].append(float(((dW_rtn == 0.0) & (dW.abs() > 0.0)).float().mean().item()))
            del dW_rtn

            _, dW_sr = fold_fp8_e4m3_sr(W0_fp8_bf16, dW, s_row, rng=rng_gpu)
            bucket["sum_sr_u0"] += float(((dW_sr @ U0) ** 2).sum().item())
            bucket["sum_sr_dot"] += float((dW_sr * dW).sum().item())
            bucket["sr_zf"].append(float(((dW_sr == 0.0) & (dW.abs() > 0.0)).float().mean().item()))
            del dW_sr, dW

        del W0, W0_fp8_bf16, W0_fp8_f, s_row, U0, A_raw, Q_a, A_null, B_raw, B_unit, dW_unit
        if (m_i + 1) % 50 == 0 or (m_i + 1) == len(linears):
            print(f"  [FULL-LAYERS] {m_i + 1}/{len(linears)} layers done ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Summarize records & Benford-Cauchy fits
    def _summarize_records(grid_name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for (gn, p, t7), b in sorted(acc.items()):
            if gn != grid_name:
                continue
            d_sr = b["sum_sr_u0"] / max(b["sum_iso_sq"], 1e-30)
            d_rtn = b["sum_rtn_u0"] / max(b["sum_iso_sq"], 1e-30)
            unf_r = (b["unf_u0"] / max(b["unf_orth"], 1e-30)) if b["unf_orth"] > 0 else None
            recs.append({
                "p": int(p),
                "tau7_target": float(t7),
                "tau_p": round(float(np.mean(b["tau_ps"])), 6),
                "rtn_zero_frac": round(float(np.mean(b["rtn_zf"])), 6),
                "sr_zero_frac": round(float(np.mean(b["sr_zf"])), 6),
                "sr_alpha": round(b["sum_sr_dot"] / max(b["sum_dw_sq"], 1e-30), 6),
                "rtn_D_raw": round(d_rtn, 6),
                "sr_D_raw": round(d_sr, 6),
                "unfolded_drift_over_orth": None if unf_r is None else float(f"{unf_r:.3e}"),
            })
        fits: dict[str, Any] = {}
        subsets = (
            [("p_le_14", lambda r: r["p"] <= 14), ("p_eq_7_bf16", lambda r: r["p"] == 7), ("p_eq_3_fp8", lambda r: r["p"] == 3)]
            if grid_name == "frexp"
            else [("ocp_e4m3_e8m0", lambda r: True)]
        )
        for slbl, flt in subsets:
            sub = [r for r in recs if flt(r)]
            ys = np.array([r["rtn_zero_frac"] for r in sub], dtype=np.float64)
            ts = np.array([r["tau_p"] for r in sub], dtype=np.float64)
            yb = np.array([p_zero_exact_bc(t) for t in ts], dtype=np.float64)
            ss_tot = max(float(((ys - ys.mean()) ** 2).sum()), 1e-18)
            r2_bc = 1.0 - float(((ys - yb) ** 2).sum()) / ss_tot
            c_grid = np.linspace(0.25, 0.45, 2001)
            best_c = float(c_grid[int(np.argmin([((ys - (2.0 / math.pi) * np.arctan(c * ts)) ** 2).sum() for c in c_grid]))])
            fits[slbl] = {
                "n_points": len(sub),
                "r2_exact_bc": round(r2_bc, 5),
                "mae_exact_bc_pp": round(100.0 * float(np.abs(ys - yb).mean()), 3),
                "empirical_c_ulp_opt": round(best_c, 4),
            }
        # SR log-log slopes for tau_p >= 5 and tau_p >= 50
        slopes: dict[str, Any] = {}
        for thr in (5.0, 50.0):
            sub_s = [r for r in recs if r["tau_p"] >= thr and r["sr_D_raw"] > 0]
            if len(sub_s) >= 2:
                lx = np.log([r["tau_p"] for r in sub_s])
                ly = np.log([r["sr_D_raw"] for r in sub_s])
                sl, ic = np.polyfit(lx, ly, 1)
                pred = sl * lx + ic
                r2_s = 1.0 - float(((ly - pred) ** 2).sum()) / max(float(((ly - ly.mean()) ** 2).sum()), 1e-18)
                slopes[f"tau_ge_{int(thr)}"] = {"slope": round(float(sl), 4), "r2": round(r2_s, 5), "n": len(sub_s)}
        return recs, {"bc_fits": fits, "sr_slopes": slopes}

    frexp_recs, frexp_sum = _summarize_records("frexp")
    ocp_recs, ocp_sum = _summarize_records("ocp_e4m3_e8m0")

    blk_out: dict[str, Any] = {
        "n_modules_total": len(linears),
        "n_unique_u0_subspaces": len(seen_u0_hashes),
        "by_block_size": {},
    }
    for B in block_sizes:
        arr = np.array(blk_unw[B], dtype=np.float64)
        arr_d = np.array(blk_dedup[B], dtype=np.float64)
        blk_out["by_block_size"][str(B)] = {
            "unweighted_mean_over_iso": round(float(np.mean(arr)), 5),
            "dedup_unique_u0_over_iso": round(float(np.mean(arr_d)), 5),
            "real_w_eq4_over_iso": round(blk_realw_num[B] / max(blk_realw_iso_den[B], 1e-30), 5),
            "real_w_eq4_over_indep_sr": round(blk_realw_num[B] / max(blk_realw_sr_den[B], 1e-30), 5),
            "layer_p10_over_iso": round(float(np.percentile(arr, 10)), 5),
            "layer_median_over_iso": round(float(np.median(arr)), 5),
            "layer_p90_over_iso": round(float(np.percentile(arr, 90)), 5),
            "frac_blocks_strictly_positive": round(float(np.mean(blk_pos[B])), 5),
        }

    out = {
        "n_layers_swept": len(linears),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "frexp_all_layers": {"summary": frexp_sum, "records": frexp_recs},
        "ocp_e4m3_e8m0_all_layers": {"summary": ocp_sum, "records": ocp_recs},
        "real_weight_block_correlated_eq4": blk_out,
    }
    b16 = blk_out["by_block_size"]["16"]
    b32 = blk_out["by_block_size"]["32"]
    print(
        f"  [FULL-LAYERS SUMMARY] n={len(linears)} | frexp p<=14 R2={frexp_sum['bc_fits']['p_le_14']['r2_exact_bc']:.5f} | "
        f"OCP-E4M3 R2={ocp_sum['bc_fits']['ocp_e4m3_e8m0']['r2_exact_bc']:.5f} | "
        f"Real-W Eq. (5) B=16: {100*b16['real_w_eq4_over_iso']:.2f}% (relSR={100*b16['real_w_eq4_over_indep_sr']:.2f}%) | "
        f"B=32: {100*b32['real_w_eq4_over_iso']:.2f}% (relSR={100*b32['real_w_eq4_over_indep_sr']:.2f}%)",
        flush=True,
    )
    return out


def run_fp8_k100_ef_and_actfp32(
    model: nn.Module,
    controller: BankAdapterController,
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    calib_cache: KfacCalibrationCache,
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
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
    """
    FP8 persistent-master error-feedback and strict fp32-activation isolation suite:
      1. `fp8_persistent_master_ef` (`Fair Cast` deterministic Error-Feedback / Sigma-Delta export
         in OCP FP8-E4M3) across K in {1, 10, 50, 100} on the shared null-space pool & W_0^{fp8}.
      2. Strict `Act_fp32` isolation at FP8 K=100 across all 5 regimes (`unfolded`, `rec_rtn`,
         `rec_sr`, `pm_sr`, `pm_ef`) to separate `Qwen2.5-7B`'s `Act_bf16` floor from pure FP8
         weight-folding KL.
    """
    print("\n--- [FP8-K100] FP8 Persistent-Master Error-Feedback (K=1..100) + Strict Act_fp32 at FP8 K=100 ---", flush=True)
    m2 = state.setdefault("fp8_k100_ef_and_actfp32", {"fp8_persistent_master_ef_k100": {}, "act_fp32_at_k100": {}})

    fp8_base_cpu: dict[str, torch.Tensor] = {}
    fp8_scale_cpu: dict[str, torch.Tensor] = {}
    for nm, _ in linears:
        w_q, s_r = quantize_fp8_e4m3_rtn(backup_cpu[nm].float())
        fp8_base_cpu[nm] = w_q.cpu()
        fp8_scale_cpu[nm] = s_r.cpu()

    # Base FP8 references under Act_bf16 and strict Act_fp32
    _restore_dtype_and_weights(linears, fp8_base_cpu)
    with controller.base_only():
        wt2_fp8_b = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
        mmlu_fp8_b = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
    with controller.base_only(), _strict_fp32_text_execution(model):
        mmlu_fp8_f = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
    _restore_dtype_and_weights(linears, backup_cpu)
    _assert_non_target_weights_unchanged(model, non_target_hashes)

    pool, _ = build_nullspace_pool(linears, calib_cache, pool_rank=256, k0=k0, seed=seed)
    probe_set = set(name for i, (name, _) in enumerate(linears) if i % max(1, len(linears) // 16) == 0)
    u0_probes_gpu = {nm: calib_cache.get_u0_subspace(nm, k0=k0).to(device=device, dtype=torch.float32) for nm in probe_set}

    # Build cumulative bm_true_cpu at K in {1, 10, 50, 100} and run fp8_persistent_master_ef
    horizons = (1, 10, 50, 100)
    ef_store = m2["fp8_persistent_master_ef_k100"]
    bm_true_cpu = {nm: torch.zeros((pool[nm]["d_out"], pool[nm]["r_pool"]), dtype=torch.float32) for nm, _ in linears}
    k_prev = 0
    for k_next in horizons:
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
            # Exact Fair Cast Error-Feedback / Sigma-Delta: W_K^srv = Q_RTN^{fp8}(W_0^{fp8} + sum dW_s)
            s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
            w0_fp8_g = fp8_base_cpu[nm].to(device=device, dtype=torch.bfloat16)
            dW_cum = bm_acc @ Q_gpu
            w_ef, dW_eff = fold_fp8_e4m3_rtn(w0_fp8_g, dW_cum, s_gpu)
            mod.weight.data = w_ef
            if nm in u0_probes_gpu:
                U0_g = u0_probes_gpu[nm]
                dw_t_sq = float((dW_cum * dW_cum).sum().item())
                sum_dw_true_sq += dw_t_sq
                sum_iso_u0_sq += (float(U0_g.shape[1]) / float(pm["d_in"])) * dw_t_sq
                sum_dw_eff_sq += float((dW_eff * dW_eff).sum().item())
                sum_dot += float((dW_eff * dW_cum).sum().item())
                sum_u0_leak_sq += float(((dW_eff @ U0_g) ** 2).sum().item())
                zero_fracs.append(float(((dW_eff == 0.0) & (dW_cum.abs() > 0.0)).float().mean().item()))
            del Q_gpu, bm_acc, s_gpu, w0_fp8_g, dW_cum, dW_eff
        k_prev = k_next

        if str(k_next) not in ef_store:
            with controller.base_only():
                wt2_k = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
                mmlu_k = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
            kl_b = compute_mmlu_kl_metrics(mmlu_fp8_b, mmlu_k)
            alpha_k, _ = safe_ratio(sum_dot, sum_dw_true_sq, eps=1e-30)
            D_raw_k, _ = safe_ratio(sum_u0_leak_sq, sum_iso_u0_sq, eps=1e-30)
            ef_store[str(k_next)] = {
                "K": k_next,
                "weight_probe_alpha": None if alpha_k is None else round(alpha_k, 6),
                "weight_probe_D_raw": None if D_raw_k is None else round(D_raw_k, 6),
                "weight_probe_u0_leak_sq": float(f"{sum_u0_leak_sq:.4e}"),
                "weight_probe_zero_frac": round(float(np.mean(zero_fracs)), 6),
                "wikitext2_ppl": wt2_k["ppl"],
                "wikitext2_delta_ppl_vs_fp8_base": round(wt2_k["ppl"] - wt2_fp8_b["ppl"], 6),
                "mmlu_acc": mmlu_k["acc"],
                "mmlu_delta_acc_vs_fp8_base": kl_b["delta_acc"],
                "mmlu_kl_4way_vs_fp8_base": kl_b["kl_4way_mean"],
                "mmlu_kl_vocab_vs_fp8_base": kl_b["kl_vocab_mean"],
                "elapsed_sec": round(time.perf_counter() - t_k, 2),
            }
            atomic_write_json(ckpt_path, state)
            print(
                f"[SAVED] {ckpt_path} | [FP8-PM-EF K={k_next:3d}] alpha={ef_store[str(k_next)]['weight_probe_alpha']} "
                f"D_raw={ef_store[str(k_next)]['weight_probe_D_raw']} | MMLU={mmlu_k['acc']:.4f} ({kl_b['delta_acc']:+.4f}) "
                f"KLv={kl_b['kl_vocab_mean']:.5f} | WT2 dPPL={ef_store[str(k_next)]['wikitext2_delta_ppl_vs_fp8_base']:+.4f}",
                flush=True,
            )

    # Evaluate all 5 FP8 regimes at K=100 under fp32 activations (Act_fp32)
    act_store = m2["act_fp32_at_k100"]
    if "fp8_persistent_master_ef" not in act_store:
        # Weights currently hold fp8_persistent_master_ef at K=100.
        with controller.base_only(), _strict_fp32_text_execution(model):
            mmlu_ef_f = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
        kl_f = compute_mmlu_kl_metrics(mmlu_fp8_f, mmlu_ef_f)
        act_store["fp8_persistent_master_ef"] = {
            "mmlu_acc": mmlu_ef_f["acc"],
            "mmlu_delta_acc_vs_fp8_base": kl_f["delta_acc"],
            "mmlu_kl_4way_vs_fp8_base": kl_f["kl_4way_mean"],
            "mmlu_kl_vocab_vs_fp8_base": kl_f["kl_vocab_mean"],
        }
        atomic_write_json(ckpt_path, state)
        print(f"[SAVED] {ckpt_path} | [ACT-FP32 FP8 K=100 pm_ef] KLv={kl_f['kl_vocab_mean']:.6f} dAcc={kl_f['delta_acc']:+.4f}", flush=True)

    # 1. fp8_unfolded_fp32_bank at K=100 under Act_fp32
    if "fp8_unfolded_fp32_bank" not in act_store:
        _restore_dtype_and_weights(linears, fp8_base_cpu)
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
            st.bank_B = bm_true_cpu[nm].to(device=device, dtype=torch.float32)
            st.bank_scales = torch.ones(pool[nm]["r_pool"], dtype=torch.float32, device=device)
            st.invalidate_zero_cache()
        with controller.using_bank(unf_bank, enabled=True), _strict_fp32_text_execution(model):
            mmlu_u_f = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
        kl_f = compute_mmlu_kl_metrics(mmlu_fp8_f, mmlu_u_f)
        act_store["fp8_unfolded_fp32_bank"] = {
            "mmlu_acc": mmlu_u_f["acc"],
            "mmlu_delta_acc_vs_fp8_base": kl_f["delta_acc"],
            "mmlu_kl_4way_vs_fp8_base": kl_f["kl_4way_mean"],
            "mmlu_kl_vocab_vs_fp8_base": kl_f["kl_vocab_mean"],
        }
        del unf_bank
        atomic_write_json(ckpt_path, state)
        print(f"[SAVED] {ckpt_path} | [ACT-FP32 FP8 K=100 unfolded] KLv={kl_f['kl_vocab_mean']:.6f} dAcc={kl_f['delta_acc']:+.4f}", flush=True)

    # 2. fp8_persistent_master_sr at K=100 under Act_fp32
    if "fp8_persistent_master_sr" not in act_store:
        _restore_dtype_and_weights(linears, fp8_base_cpu)
        sr_rngs = {nm: make_generator(seed + 88001 + i * 1009, device=device) for i, (nm, _) in enumerate(linears)}
        for nm, mod in linears:
            Q_gpu = pool[nm]["Q_null"].to(device=device, dtype=torch.float32)
            bm_acc = bm_true_cpu[nm].to(device=device, dtype=torch.float32)
            s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
            w0_g = fp8_base_cpu[nm].to(device=device, dtype=torch.bfloat16)
            w_sr, _ = fold_fp8_e4m3_sr(w0_g, bm_acc @ Q_gpu, s_gpu, rng=sr_rngs[nm])
            mod.weight.data = w_sr
            del Q_gpu, bm_acc, s_gpu, w0_g
        with controller.base_only(), _strict_fp32_text_execution(model):
            mmlu_pm_f = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
        kl_f = compute_mmlu_kl_metrics(mmlu_fp8_f, mmlu_pm_f)
        act_store["fp8_persistent_master_sr"] = {
            "mmlu_acc": mmlu_pm_f["acc"],
            "mmlu_delta_acc_vs_fp8_base": kl_f["delta_acc"],
            "mmlu_kl_4way_vs_fp8_base": kl_f["kl_4way_mean"],
            "mmlu_kl_vocab_vs_fp8_base": kl_f["kl_vocab_mean"],
        }
        atomic_write_json(ckpt_path, state)
        print(f"[SAVED] {ckpt_path} | [ACT-FP32 FP8 K=100 pm_sr] KLv={kl_f['kl_vocab_mean']:.6f} dAcc={kl_f['delta_acc']:+.4f}", flush=True)

    # 3. fp8_recursive_rtn and fp8_recursive_sr at K=100 under Act_fp32
    for reg_name in ("fp8_recursive_rtn", "fp8_recursive_sr"):
        if reg_name in act_store:
            continue
        _restore_dtype_and_weights(linears, fp8_base_cpu)
        sr_rngs = {nm: make_generator(seed + 88001 + i * 1009, device=device) for i, (nm, _) in enumerate(linears)}
        for m_i, (nm, mod) in enumerate(linears):
            pm = pool[nm]
            Q_gpu = pm["Q_null"].to(device=device, dtype=torch.float32)
            s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
            w_cur = mod.weight.data
            for step_k in range(1, 101):
                s_seed = seed + step_k * 100003 + m_i * 97
                B_k, M_k = _generate_step_bk_mk(
                    pm["d_out"], pm["d_in"], pm["r_pool"], 16, pm["sigma_w"], tau7, s_seed, device
                )
                dW_step = B_k @ (M_k @ Q_gpu)
                if reg_name == "fp8_recursive_rtn":
                    w_cur, _ = fold_fp8_e4m3_rtn(w_cur, dW_step, s_gpu)
                else:
                    w_cur, _ = fold_fp8_e4m3_sr(w_cur, dW_step, s_gpu, rng=sr_rngs[nm])
                del B_k, M_k, dW_step
            mod.weight.data = w_cur
            del Q_gpu, s_gpu
        with controller.base_only(), _strict_fp32_text_execution(model):
            mmlu_r_f = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_fp32, device=device)
        kl_f = compute_mmlu_kl_metrics(mmlu_fp8_f, mmlu_r_f)
        act_store[reg_name] = {
            "mmlu_acc": mmlu_r_f["acc"],
            "mmlu_delta_acc_vs_fp8_base": kl_f["delta_acc"],
            "mmlu_kl_4way_vs_fp8_base": kl_f["kl_4way_mean"],
            "mmlu_kl_vocab_vs_fp8_base": kl_f["kl_vocab_mean"],
        }
        atomic_write_json(ckpt_path, state)
        print(f"[SAVED] {ckpt_path} | [ACT-FP32 FP8 K=100 {reg_name}] KLv={kl_f['kl_vocab_mean']:.6f} dAcc={kl_f['delta_acc']:+.4f}", flush=True)

    _restore_dtype_and_weights(linears, backup_cpu)
    controller.assert_base_weights_unmodified()
    _assert_non_target_weights_unchanged(model, non_target_hashes)
    del pool, bm_true_cpu, fp8_base_cpu, fp8_scale_cpu, u0_probes_gpu
    gc.collect()
    torch.cuda.empty_cache()
    return m2


def run_fp8_cl4_svd_ef_and_real_adamw_bc(
    model: nn.Module,
    tokenizer: Any,
    controller: BankAdapterController,
    linears: list[tuple[str, nn.Linear]],
    backup_cpu: dict[str, torch.Tensor],
    calib_cache: KfacCalibrationCache,
    cl4_tasks: dict[str, dict[str, Any]],
    wt2_blocks: torch.Tensor,
    mmlu_items: list[dict[str, Any]],
    choice_ids: list[int],
    pad_id: int,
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
    """
    3-seed FP8-E4M3 CL4 baseline comparisons, real-AdamW erasure fit, and MMLU vocab-shift diagnostic:
      - Exact matched 3-seed FP8-E4M3 CL4 runs for:
          1. `fp8_unfolded_fp32_fixed_r16_svd` (PM-LoRA Euclidean thin-QR+SVD)
          2. `fp8_persistent_master_ef` (Fair Cast deterministic Error-Feedback / Sigma-Delta)
      - Logs real non-Gaussian AdamW step updates' RTN erasure vs. Benford-Cauchy on seed=42.
      - Logs top-10 shifted vocabulary tokens on MMLU after CL4 on seed=42.
    """
    print("\n--- [FP8-CL4] 3-Seed FP8 CL4 Baselines (PM-LoRA SVD + Fair Cast EF) + Real-AdamW BC ---", flush=True)
    m3 = state.setdefault(
        "fp8_cl4_svd_ef",
        {"seeds": list(seeds), "runs": {}, "real_adamw_benford_cauchy": {}, "mmlu_vocab_shift_diag": {}},
    )

    fp8_base_cpu: dict[str, torch.Tensor] = {}
    fp8_scale_cpu: dict[str, torch.Tensor] = {}
    for nm, _ in linears:
        w_q, s_r = quantize_fp8_e4m3_rtn(backup_cpu[nm].float())
        fp8_base_cpu[nm] = w_q.cpu()
        fp8_scale_cpu[nm] = s_r.cpu()

    _restore_dtype_and_weights(linears, fp8_base_cpu)
    with controller.base_only():
        base_fp8_cl4 = {tk: eval_cl4_task_accuracy(model, cl4_tasks[tk], pad_id, eval_bs, device) for tk in CL4_TASKS}
        wt2_fp8_base = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs, device=device)
        mmlu_fp8_base = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs, device=device)
    _restore_dtype_and_weights(linears, backup_cpu)
    m3["base_fp8_cl4"] = base_fp8_cl4
    m3["base_fp8_wt2_ppl"] = wt2_fp8_base["ppl"]
    m3["base_fp8_mmlu_acc"] = mmlu_fp8_base["acc"]

    probe_set = set(name for i, (name, _) in enumerate(linears) if i % max(1, len(linears) // 16) == 0)
    u0_probes_gpu = {nm: calib_cache.get_u0_subspace(nm, k0=k0).to(device=device, dtype=torch.float32) for nm in probe_set}
    regimes = ("fp8_unfolded_fp32_fixed_r16_svd", "fp8_persistent_master_ef")

    controller.enable_gradient_checkpointing()

    for sd in seeds:
        seed_store = m3["runs"].setdefault(str(sd), {})
        if all(r in seed_store for r in regimes):
            continue

        # Matched seed-specific A_t bases and batch orderings.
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
        task_orders = {tk: np_rng.permutation(len(cl4_tasks[tk]["train"])).tolist() for tk in CL4_TASKS}

        for reg_name in regimes:
            if reg_name in seed_store:
                continue
            t_reg0 = time.perf_counter()
            is_unfolded = "unfolded_fp32" in reg_name
            is_ef = reg_name == "fp8_persistent_master_ef"
            _restore_dtype_and_weights(linears, fp8_base_cpu)
            fp8_start_hashes = {nm: _tensor_sha256(mod.weight) for nm, mod in linears} if is_unfolded else {}

            bank = controller.init_bank(
                rank=rank, mode="static", init_gate_logit=2.0, scale_mult=scale_mult,
                min_rank=2, allowed_ranks=(0, 2, 16, 32, 64), seed=sd, device=device,
            )
            for nm, mod in linears:
                st = bank.modules[nm]
                st.bank_A = torch.zeros(0, int(mod.in_features), dtype=torch.float32, device=device)
                st.bank_B = torch.zeros(int(mod.out_features), 0, dtype=torch.float32, device=device)
                st.bank_scales = torch.zeros(0, dtype=torch.float32, device=device)

            pm_hist_B: dict[str, list[torch.Tensor]] = {nm: [] for nm, _ in linears}
            pm_hist_A: dict[str, list[torch.Tensor]] = {nm: [] for nm, _ in linears}
            acc_matrix: list[list[float]] = []
            nll_matrix: list[list[float]] = []
            step_zfs: list[float] = []
            step_als: list[float] = []
            adamw_bc_points: list[dict[str, float]] = []
            capture_adamw_bc = (sd == 42 and reg_name == "fp8_unfolded_fp32_fixed_r16_svd")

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
                b_task_master = {nm: torch.zeros_like(bank.modules[nm].B.data) for nm, _ in linears} if is_ef else {}

                model.train()
                with controller.using_bank(bank, enabled=True):
                    for s_i in range(steps_per_task):
                        do_snap_bc = capture_adamw_bc and (t_idx in (0, 3)) and (s_i in (0, 4, 9, 19, 39))
                        prev_B_snap = {nm: bank.modules[nm].B.detach().clone() for nm in probe_set} if do_snap_bc else {}

                        idxs = [order[(s_i * train_bs + b_j) % len(order)] for b_j in range(train_bs)]
                        batch_exs = [tr_pool[idx] for idx in idxs]
                        b_ids, b_mask, b_lbl = _collate_sft_batch(batch_exs, pad_id, device)
                        opt.zero_grad(set_to_none=True)
                        loss, _ = _compute_sft_ce_loss(model, b_ids, b_mask, b_lbl)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(b_params, 1.0)
                        opt.step()

                        if do_snap_bc:
                            with torch.no_grad():
                                for nm in sorted(probe_set):
                                    st = bank.modules[nm]
                                    dB = st.B.detach() - prev_B_snap[nm]
                                    dW_real = (st.scale * dB) @ st.A.detach()
                                    dw_rms = float(torch.sqrt((dW_real * dW_real).mean()).item())
                                    if dw_rms <= 1e-12:
                                        continue
                                    # Evaluate AdamW step erasure on bf16 and OCP FP8-E4M3.
                                    w_bf16 = backup_cpu[nm].to(device=device, dtype=torch.bfloat16)
                                    w_bf16_rms = float(torch.sqrt((w_bf16.float() ** 2).mean()).item())
                                    tau7_r = (2.0 ** (-7)) * w_bf16_rms / dw_rms

                                    w_fp8 = fp8_base_cpu[nm].to(device=device, dtype=torch.bfloat16)
                                    s_g = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
                                    w_fp8_rms = float(torch.sqrt((w_fp8.float() ** 2).mean()).item())
                                    _, eff_fp8 = fold_fp8_e4m3_rtn(w_fp8, dW_real, s_g)
                                    zf_fp8 = float(((eff_fp8 == 0.0) & (dW_real.abs() > 0.0)).float().mean().item())
                                    tau3_r = (2.0 ** (-3)) * w_fp8_rms / dw_rms

                                    # Sweep four multiplicative scales (0.25x, 1x, 4x, 16x) of each AdamW step
                                    # to trace the non-Gaussian empirical erasure curve across tau.
                                    for mult in (0.25, 1.0, 4.0, 16.0):
                                        dWm = dW_real * mult
                                        _, em7 = fold_bf16_rtn(w_bf16, dWm)
                                        zf7 = float(((em7 == 0.0) & (dWm.abs() > 0.0)).float().mean().item())
                                        t7m = tau7_r / mult
                                        adamw_bc_points.append({
                                            "precision": "bf16", "task": tk, "step": s_i, "mult": mult,
                                            "tau_p": round(t7m, 4),
                                            "emp_zero_frac": round(zf7, 6),
                                            "bc_pred": round(p_zero_exact_bc(t7m), 6),
                                        })
                                    adamw_bc_points.append({
                                        "precision": "ocp_fp8", "task": tk, "step": s_i, "mult": 1.0,
                                        "tau_p": round(tau3_r, 4),
                                        "emp_zero_frac": round(zf_fp8, 6),
                                        "bc_pred": round(p_zero_exact_bc(tau3_r), 6),
                                    })
                                    del dB, dW_real, w_bf16, w_fp8, s_g, eff_fp8

                        if is_ef:
                            s_zfs, s_als = [], []
                            with torch.no_grad():
                                for nm, mod in linears:
                                    st = bank.modules[nm]
                                    b_task_master[nm].add_(st.B.detach())
                                    dW_cum = (st.scale * b_task_master[nm]) @ st.A.detach()
                                    if pm_hist_B[nm]:
                                        dW_cum = dW_cum + torch.cat(pm_hist_B[nm], dim=1) @ torch.cat(pm_hist_A[nm], dim=0)
                                    w0_g = fp8_base_cpu[nm].to(device=device, dtype=torch.bfloat16)
                                    s_gpu = fp8_scale_cpu[nm].to(device=device, dtype=torch.float32)
                                    w_srv, dW_eff = fold_fp8_e4m3_rtn(w0_g, dW_cum, s_gpu)
                                    if nm in probe_set:
                                        dw_sq = float((dW_cum * dW_cum).sum().item())
                                        s_zfs.append(float(((dW_eff == 0.0) & (dW_cum.abs() > 0.0)).float().mean().item()))
                                        if dw_sq > 1e-30:
                                            s_als.append(float((dW_eff * dW_cum).sum().item()) / dw_sq)
                                    mod.weight.data = w_srv
                                    st.B.data.zero_()
                                    st.invalidate_zero_cache()
                                    del w0_g, dW_cum, dW_eff
                            if s_zfs:
                                step_zfs.append(float(np.mean(s_zfs)))
                            if s_als:
                                step_als.append(float(np.mean(s_als)))
                        else:
                            with torch.no_grad():
                                for st in bank.modules.values():
                                    st.invalidate_zero_cache()

                with torch.no_grad():
                    if reg_name == "fp8_unfolded_fp32_fixed_r16_svd":
                        for nm, _ in linears:
                            st = bank.modules[nm]
                            U0_g = calib_cache.get_u0_subspace(nm, k0=k0).to(device=device, dtype=torch.float32)
                            b_new, a_new, sc_new = consolidate_fp32_bank_fixed_rank(
                                st.bank_B, st.bank_A, st.scale * st.B.detach(), st.A.detach(),
                                max_rank=16, mode="svd", U0_gpu=U0_g, G_metric=None, C_metric=None,
                            )
                            st.bank_B, st.bank_A, st.bank_scales = b_new, a_new, sc_new
                            st.B.data.zero_()
                            st.invalidate_zero_cache()
                    elif is_ef:
                        for nm, _ in linears:
                            st = bank.modules[nm]
                            pm_hist_B[nm].append((st.scale * b_task_master[nm]).clone())
                            pm_hist_A[nm].append(st.A.detach().clone())

                del opt, b_params, b_task_master

                model.eval()
                row_acc, row_nll = [], []
                ctx = controller.using_bank(bank, enabled=True) if is_unfolded else controller.base_only()
                with ctx:
                    for ev_tk in CL4_TASKS:
                        ev_r = eval_cl4_task_accuracy(model, cl4_tasks[ev_tk], pad_id, eval_bs, device)
                        row_acc.append(ev_r["acc"])
                        row_nll.append(ev_r["choice_nll"])
                acc_matrix.append(row_acc)
                nll_matrix.append(row_nll)

            if fp8_start_hashes:
                for nm, mod in linears:
                    assert _tensor_sha256(mod.weight) == fp8_start_hashes[nm], f"FP8 base mutated on {nm}"

            cum_u0_leak_sq = cum_eff_fro_sq = 0.0
            with torch.no_grad():
                for nm, U0_g in u0_probes_gpu.items():
                    if is_unfolded:
                        st = bank.modules[nm]
                        dW_eff = st.bank_B @ st.bank_A
                        u0_sq = float(((st.bank_B @ (st.bank_A @ U0_g)) ** 2).sum().item())
                    else:
                        mod = controller.wrapped_modules[nm].base_linear
                        dW_eff = mod.weight.data.float() - fp8_base_cpu[nm].to(device=device, dtype=torch.float32)
                        u0_sq = float(((dW_eff @ U0_g) ** 2).sum().item())
                    cum_eff_fro_sq += float((dW_eff * dW_eff).sum().item())
                    cum_u0_leak_sq += u0_sq

            ctx = controller.using_bank(bank, enabled=True) if is_unfolded else controller.base_only()
            with ctx:
                wt2_end = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs, device=device)
                mmlu_end = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs, device=device)
            kl_ref = compute_mmlu_kl_metrics(mmlu_fp8_base, mmlu_end)

            # Save AdamW Benford-Cauchy summary and MMLU vocab-shift diagnostic on seed=42 SVD run.
            if capture_adamw_bc and adamw_bc_points:
                bf_pts = [p for p in adamw_bc_points if p["precision"] == "bf16"]
                bf_raw = [p for p in bf_pts if p["mult"] == 1.0]
                fp_raw = [p for p in adamw_bc_points if p["precision"] == "ocp_fp8"]
                y_all = np.array([p["emp_zero_frac"] for p in bf_pts], dtype=np.float64)
                yb_all = np.array([p["bc_pred"] for p in bf_pts], dtype=np.float64)
                r2_real = 1.0 - float(((y_all - yb_all) ** 2).sum()) / max(float(((y_all - y_all.mean()) ** 2).sum()), 1e-18)
                m3["real_adamw_benford_cauchy"] = {
                    "n_bf16_points_scaled": len(bf_pts),
                    "bf16_scaled_r2_bc": round(r2_real, 5),
                    "bf16_scaled_mae_pp": round(100.0 * float(np.abs(y_all - yb_all).mean()), 3),
                    "bf16_unscaled_1x_n": len(bf_raw),
                    "bf16_unscaled_1x_median_tau7": round(float(np.median([p["tau_p"] for p in bf_raw])), 2),
                    "bf16_unscaled_1x_mean_emp_pct": round(100.0 * float(np.mean([p["emp_zero_frac"] for p in bf_raw])), 3),
                    "bf16_unscaled_1x_mean_bc_pct": round(100.0 * float(np.mean([p["bc_pred"] for p in bf_raw])), 3),
                    "bf16_unscaled_1x_mae_pp": round(100.0 * float(np.mean([abs(p["emp_zero_frac"] - p["bc_pred"]) for p in bf_raw])), 3),
                    "ocp_fp8_unscaled_1x_n": len(fp_raw),
                    "ocp_fp8_unscaled_1x_median_tau3": round(float(np.median([p["tau_p"] for p in fp_raw])), 2),
                    "ocp_fp8_unscaled_1x_mean_emp_pct": round(100.0 * float(np.mean([p["emp_zero_frac"] for p in fp_raw])), 3),
                    "ocp_fp8_unscaled_1x_mean_bc_pct": round(100.0 * float(np.mean([p["bc_pred"] for p in fp_raw])), 3),
                    "ocp_fp8_unscaled_1x_mae_pp": round(100.0 * float(np.mean([abs(p["emp_zero_frac"] - p["bc_pred"]) for p in fp_raw])), 3),
                }
                # Token-level MMLU vocab-shift diagnostic (decomposing Qwen3.5-9B vocab KL)
                lp0 = mmlu_fp8_base["full_logp_fp16"].float()
                lp0 = lp0 - torch.logsumexp(lp0, dim=-1, keepdim=True)
                p0 = lp0.exp().mean(dim=0)
                lp1 = mmlu_end["full_logp_fp16"].float()
                lp1 = lp1 - torch.logsumexp(lp1, dim=-1, keepdim=True)
                p1 = lp1.exp().mean(dim=0)
                del lp0, lp1
                top_inc_vals, top_inc_ids = torch.topk(p1 - p0, 8)
                top_dec_vals, top_dec_ids = torch.topk(p0 - p1, 8)
                choice_mass_base = float(p0[choice_ids].sum().item())
                choice_mass_after = float(p1[choice_ids].sum().item())
                m3["mmlu_vocab_shift_diag"] = {
                    "mmlu_kl_vocab_nats": kl_ref["kl_vocab_mean"],
                    "mmlu_kl_4way_nats": kl_ref["kl_4way_mean"],
                    "abcd_total_prob_mass_base": round(choice_mass_base, 5),
                    "abcd_total_prob_mass_after_cl4": round(choice_mass_after, 5),
                    "top_increased_tokens": [
                        {"id": int(tid), "tok": tokenizer.decode([int(tid)]), "delta_p": round(float(dv), 5), "p_after": round(float(p1[int(tid)]), 5)}
                        for dv, tid in zip(top_inc_vals.tolist(), top_inc_ids.tolist())
                    ],
                    "top_decreased_tokens": [
                        {"id": int(tid), "tok": tokenizer.decode([int(tid)]), "delta_p": round(-float(dv), 5), "p_base": round(float(p0[int(tid)]), 5)}
                        for dv, tid in zip(top_dec_vals.tolist(), top_dec_ids.tolist())
                    ],
                }
                print(f"  [ADAMW-BC] {json.dumps(m3['real_adamw_benford_cauchy'])}", flush=True)
                print(f"  [MMLU-VOCAB-DIAG] KLv={kl_ref['kl_vocab_mean']:.4f} KL4={kl_ref['kl_4way_mean']:.5f} ABCD_mass: {choice_mass_base:.4f}->{choice_mass_after:.4f} top_inc={m3['mmlu_vocab_shift_diag']['top_increased_tokens'][:4]}", flush=True)

            R = np.array(acc_matrix, dtype=np.float64)
            final_acc = float(R[-1, :].mean())
            learn_acc = float(np.diag(R).mean())
            bwt = float(np.mean([R[-1, j] - R[j, j] for j in range(len(CL4_TASKS) - 1)]))
            base_cl4_mean = float(np.mean([base_fp8_cl4[tk]["acc"] for tk in CL4_TASKS]))

            seed_store[reg_name] = {
                "seed": sd,
                "regime": reg_name,
                "precision_track": "fp8_e4m3",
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
                "wikitext2_delta_ppl_vs_track_base": round(wt2_end["ppl"] - wt2_fp8_base["ppl"], 6),
                "mmlu_acc": mmlu_end["acc"],
                "mmlu_delta_acc_vs_track_base": kl_ref["delta_acc"],
                "mmlu_kl_4way_vs_track_base": kl_ref["kl_4way_mean"],
                "mmlu_kl_vocab_vs_track_base": kl_ref["kl_vocab_mean"],
                "elapsed_sec": round(time.perf_counter() - t_reg0, 2),
            }
            atomic_write_json(ckpt_path, state)
            print(
                f"[SAVED] {ckpt_path} | [FP8-CL4 s={sd} {reg_name:32s}] "
                f"ACC={final_acc*100:.2f}% BWT={bwt*100:+.2f} MMLU={mmlu_end['acc']*100:.2f}% "
                f"KLv={kl_ref['kl_vocab_mean']:.4f} WT2={wt2_end['ppl']-wt2_fp8_base['ppl']:+.4f} "
                f"U0={cum_u0_leak_sq:.2e} ZF={seed_store[reg_name]['mean_fold_zero_frac']*100:.1f}%",
                flush=True,
            )
            del bank, pm_hist_B, pm_hist_A
            _restore_dtype_and_weights(linears, backup_cpu)
            torch.cuda.empty_cache()

    # Multi-seed summary (unbiased sample std ddof=1)
    summary: dict[str, Any] = {}
    for reg_name in regimes:
        accs = [m3["runs"][str(s)][reg_name]["final_avg_acc"] for s in seeds]
        bwts = [m3["runs"][str(s)][reg_name]["backward_transfer_bwt"] for s in seeds]
        mmlus = [m3["runs"][str(s)][reg_name]["mmlu_acc"] for s in seeds]
        wt2s = [m3["runs"][str(s)][reg_name]["wikitext2_delta_ppl_vs_track_base"] for s in seeds]
        klvs = [m3["runs"][str(s)][reg_name]["mmlu_kl_vocab_vs_track_base"] for s in seeds]
        summary[reg_name] = {
            "final_avg_acc_mean": round(float(np.mean(accs)), 5),
            "final_avg_acc_std_ddof1": round(float(np.std(accs, ddof=1)), 5),
            "bwt_mean": round(float(np.mean(bwts)), 5),
            "mmlu_acc_mean": round(float(np.mean(mmlus)), 5),
            "wt2_delta_ppl_mean": round(float(np.mean(wt2s)), 6),
            "mmlu_kl_vocab_mean": round(float(np.mean(klvs)), 5),
        }
    m3["multiseed_summary_ddof1"] = summary
    atomic_write_json(ckpt_path, state)
    del fp8_base_cpu, fp8_scale_cpu, u0_probes_gpu
    gc.collect()
    return m3


def main() -> None:
    ap = argparse.ArgumentParser(
        description="All-layer precision law, FP8 error-feedback, and real-AdamW evaluation suite."
    )
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "weight_laws"))
    ap.add_argument("--calib-dir", type=str, default=str(REPO_ROOT / "results" / "calib_cache"))
    ap.add_argument("--tasks", type=str, default="all_layers,fp8_k100,fp8_cl4")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--n-mmlu", type=int, default=1000)
    ap.add_argument("--tau7", type=float, default=15.0)
    ap.add_argument("--k0", type=int, default=128)
    ap.add_argument("--q-chunk", type=int, default=256)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.model.strip()
    tasks = {t.strip().lower() for t in args.tasks.split(",") if t.strip()}
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())

    runtime_info = configure_deterministic_runtime(seed=42, q_chunk=args.q_chunk)
    print(f"[WEIGHT-LAWS] model={tag} tasks={sorted(tasks)} {json.dumps(runtime_info)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec: ModelSpec = MODEL_SPECS[tag]
    ckpt_path = out_dir / f"{tag}.json"
    state: dict[str, Any] = json.loads(ckpt_path.read_text(encoding="utf-8")) if (args.resume and ckpt_path.exists()) else {}

    model, tokenizer, model_meta = load_real_or_tiny_model(spec, device=device, dry_run=False, q_chunk=args.q_chunk)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    eval_bs_bf16 = 16
    eval_bs_fp32 = 1 if tag == "qwen35_9b" else 4

    state["code_sha256"] = compute_repo_code_sha256()
    state["runtime"] = runtime_info
    state["model_meta"] = model_meta

    # Dedicated Ministral-3-8B path: re-calibrate with explicit <bos> prepended
    if "ministral_bos_recalib" in tasks:
        print("\n--- [BOS-RECALIB] Re-Calibrating Ministral-3-8B With Explicit <bos> Sink Token ---", flush=True)
        wt2_blocks, wt2_meta = load_wikitext2_test_blocks(tokenizer, seq_len=1024, max_blocks=0, dry_run=False, model_key=tag)
        mmlu_items, choice_ids, mmlu_meta = load_mmlu_1000_stratified(
            tokenizer, n_items=args.n_mmlu, max_len=1024, seed=42, dry_run=False, model_key=tag
        )
        base_wt2 = eval_wikitext2_ppl(model, wt2_blocks, batch_size=eval_bs_bf16, device=device)
        base_mmlu = eval_mmlu_logits(model, mmlu_items, choice_ids, pad_id, batch_size=eval_bs_bf16, device=device)
        state["ministral_bos_eval_sanity"] = {
            "wikitext2_ppl": base_wt2["ppl"],
            "mmlu_acc": base_mmlu["acc"],
            "wt2_meta": wt2_meta,
            "mmlu_meta": mmlu_meta,
        }
        print(f"  [MINISTRAL SANITY] WT2 PPL={base_wt2['ppl']:.4f} | MMLU Acc={base_mmlu['acc']:.4f}", flush=True)

        forb_grams, forb_counts = load_forbidden_eval_13grams(dry_run=False)
        calib_ids, calib_mask, calib_audit = build_clean_fineweb_edu_sequences(
            tokenizer, n_seqs=2048, seq_len=1024, forbidden_grams=forb_grams,
            dry_run=False, model_key=tag, prepend_bos_token=True,
        )
        assert calib_audit["bos_prepended"] is True, "bos_prepended must be True for Ministral-3-8B"
        c0_res = collect_c0_u0_and_gate_moments(
            model, calib_ids, calib_mask, device=device, batch_size=8, q_chunk=args.q_chunk, m_c=args.k0,
        )
        state["ministral_bos_calib_audit"] = {
            "forbidden_counts": forb_counts,
            "calib_audit": calib_audit,
            "mean_u0_captured_energy_frac": c0_res["mean_u0_captured_energy_frac"],
            "max_u0_orth_err": c0_res["max_u0_orth_err"],
            "n_target_modules": c0_res["n_target_modules"],
            "n_input_groups": c0_res["n_input_groups"],
            "elapsed_sec": c0_res["elapsed_sec"],
        }
        linears = iter_target_linears(model)
        backup_cpu = backup_base_weights_cpu(linears)
        u0_lookup: dict[str, torch.Tensor] = {}
        for nm, _ in linears:
            gkey = c0_res["module_to_group"][nm]
            u0_lookup[nm] = c0_res["group_metrics"][gkey]["C_metric"].top_subspace(args.k0).cpu().float()
        state["all_layers_law2"] = run_all_layers_sweep_and_block_bounds(
            linears, backup_cpu, u0_lookup, k0=args.k0, rank=16, device=device, seed=42,
        )
        atomic_write_json(ckpt_path, state)
        write_sha256sums(out_dir)
        print(f"[SAVED] {ckpt_path} | [MINISTRAL BOS RECALIB + 238-LAYER SWEEP DONE]", flush=True)
        return

    # Standard path for qwen7b / llama8b / qwen35_9b
    calib_path = Path(args.calib_dir) / f"calib_cache_{tag}_T3.0.pt"
    calib_cache = KfacCalibrationCache.load(calib_path, device="cpu")
    controller = attach_unfolded_bank_adapters(model, freeze_base=True, record_fingerprints=True)
    controller.set_adapter_enabled(False)
    linears = iter_target_linears(model)
    backup_cpu = backup_base_weights_cpu(linears)
    non_target_hashes = _hash_non_target_weights(model)

    try:
        if "all_layers" in tasks and "all_layers_law2" not in state:
            u0_lookup = {nm: calib_cache.get_u0_subspace(nm, k0=args.k0).cpu().float() for nm, _ in linears}
            state["all_layers_law2"] = run_all_layers_sweep_and_block_bounds(
                linears, backup_cpu, u0_lookup, k0=args.k0, rank=16, device=device, seed=42,
            )
            atomic_write_json(ckpt_path, state)
            print(f"[SAVED] {ckpt_path} | [FULL-LAYERS DONE {tag}]", flush=True)
            del u0_lookup
            gc.collect()

        wt2_blocks, wt2_meta = load_wikitext2_test_blocks(tokenizer, seq_len=1024, max_blocks=0, dry_run=False, model_key=tag)
        mmlu_items, choice_ids, mmlu_meta = load_mmlu_1000_stratified(
            tokenizer, n_items=args.n_mmlu, max_len=1024, seed=42, dry_run=False, model_key=tag
        )
        state["wikitext2_meta"] = wt2_meta
        state["mmlu_meta"] = mmlu_meta

        if "fp8_k100" in tasks:
            run_fp8_k100_ef_and_actfp32(
                model=model, controller=controller, linears=linears, backup_cpu=backup_cpu,
                calib_cache=calib_cache, wt2_blocks=wt2_blocks, mmlu_items=mmlu_items,
                choice_ids=choice_ids, pad_id=pad_id, eval_bs_bf16=eval_bs_bf16,
                eval_bs_fp32=eval_bs_fp32, tau7=args.tau7, k0=args.k0, device=device,
                seed=42, ckpt_path=ckpt_path, state=state, non_target_hashes=non_target_hashes,
            )

        if "fp8_cl4" in tasks:
            cl4_tasks, cl4_audit = load_decontaminated_cl4_tasks(
                tokenizer=tokenizer, wt2_blocks=wt2_blocks, mmlu_items=mmlu_items,
                n_train=160, n_val=150, max_seq_len=224, seed=42, model_key=tag,
            )
            state["cl4_audit"] = cl4_audit
            run_fp8_cl4_svd_ef_and_real_adamw_bc(
                model=model, tokenizer=tokenizer, controller=controller, linears=linears,
                backup_cpu=backup_cpu, calib_cache=calib_cache, cl4_tasks=cl4_tasks,
                wt2_blocks=wt2_blocks, mmlu_items=mmlu_items, choice_ids=choice_ids,
                pad_id=pad_id, seeds=seeds, rank=16, scale_mult=2.0, steps_per_task=40,
                train_bs=4, train_lr=3e-4, eval_bs=eval_bs_bf16, k0=args.k0,
                device=device, ckpt_path=ckpt_path, state=state,
            )

        atomic_write_json(ckpt_path, state)
        write_sha256sums(out_dir)
        print(f"[SAVED] {ckpt_path} | [WEIGHT-LAWS COMPLETE {tag}]", flush=True)
    finally:
        controller.detach()
        del backup_cpu, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
