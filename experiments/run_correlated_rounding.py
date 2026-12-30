"""CPU block-correlated rounding and cross-artifact consistency runner.

Evaluates two unbiased within-block correlated quantizers on saved `U_0` blocks from the
three `<bos>`-verified calibration caches (`qwen35_9b`, `llama8b`, `qwen7b`):
  (a) Unbiased Gram-Schmidt Walk (GSW) martingale (Bansal et al., 2018; Harshaw et al.,
      2024): fractional-to-binary random walk on signed columns `v_j = s_j (U_{0,b})_{j,:}`,
      initialized at `z^(0) = q = |dW_b|`, choosing pivot `p = argmax_{j in A} ||v_j||_2^2`
      and the minimum-norm least-squares step via `O(|A|^2)` Schur-complement inverse
      downdates, terminating in `{0, 1}^B` with unbiased marginals `E[X_j] = q_j` and
      step-wise supermartingale monotonicity `||V u||_2^2 - sum_{j in A} u_j^2 ||v_j||_2^2 <= 0`.
  (b) Unbiased sequential greedy coupling (`M=200` equiprobable marginal-stratified atoms):
      processes coordinates in descending independent-variance order, sorting atoms by
      `r_m^T v_j` to minimize incremental `||E U_{0,b}||_2^2` while maintaining exact
      `Bernoulli(q_j)` marginals, reporting both 1-draw samples and the `M`-atom expectation.

Uses full-row null-space projected sub-ULP updates (`dW_row` projected onto `U_0^perp` via
two-pass CGS across `d_in` before slicing into blocks of width `B`, scaled to `tau = 15.0`
with unit `u = 1.0`, asserting `max|dW| <= 0.48` and `max|dW @ U_0| < 1e-11`) across 12
strided unique-`U_0` layers x 8 blocks x 64 rows per model for `B in {2, 4, 8, 16, 32, 64, 128}`.

Excludes `ministral3_8b`'s pre-`<bos>` disk `.pt` cache from correlated quantizer simulation
while recording its `<bos>`-anchored 238-layer Eq. (5) bounds from the saved weight-law JSON.
Also computes cross-artifact verification checks (captured input energy, surviving-fraction
accuracy, dual-denominator VRAM accounting, CL4 paired t-tests, SHA-256 manifest, and cohort
provenance) and updates `SHA256SUMS.txt`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

# Prevent 48x OpenBLAS/MKL thread-arena commit-charge explosion across workers on Windows
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from scipy import integrate, stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RESULTS_DIR = REPO_ROOT / "results"
CALIB_DIR = RESULTS_DIR / "calib_cache"
ISOLATION_DIR = RESULTS_DIR / "isolation_and_dolly"
STRESS_LATENCY_DIR = RESULTS_DIR / "stress_and_latency"
DOLLY_DIR = RESULTS_DIR / "continual_dolly"
CL4_DIR = RESULTS_DIR / "continual_cl4"
WEIGHT_LAWS_DIR = RESULTS_DIR / "weight_laws"
CORRELATED_DIR = RESULTS_DIR / "correlated_rounding"
FP8_EXPORTS_DIR = RESULTS_DIR / "fp8_exports"
HF_HUB_DIR = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"

BOS_CLEAN_DISK_MODELS: tuple[str, ...] = ("qwen35_9b", "llama8b", "qwen7b")
ALL_FOUR_MODELS: tuple[str, ...] = ("qwen35_9b", "ministral3_8b", "llama8b", "qwen7b")
CL4_MODELS: tuple[str, ...] = ("qwen7b", "llama8b", "qwen35_9b")
SIM_BLOCK_SIZES: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128)
CL4_SEEDS: tuple[str, ...] = ("42", "43", "44")
CL4_TASKS: tuple[str, ...] = ("arc_challenge", "boolq", "sst2", "ag_news")


def sha256_file_full(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _u0_sha256(u0: Any) -> str:
    return hashlib.sha256(u0.contiguous().numpy().tobytes()).hexdigest()[:16]


def _require_calib_cache(cache_path: Path) -> None:
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"Missing calibration cache: {cache_path}. "
            "Generate the calibration caches first via: "
            "python experiments/calibrate_subspaces.py --models qwen7b,llama8b,qwen35_9b --out-dir results"
        )


def load_correlated_rounding_section(doc: dict[str, Any]) -> dict[str, Any]:
    """Read correlated-rounding results from either current or archived root keys."""
    return doc.get("correlated_rounding") or doc["honest_correlated_rounding"]


def p_zero_exact_bc(tau: float) -> float:
    t = float(tau)
    val, _ = integrate.quad(
        lambda m: (2.0 / math.pi) * math.atan(t / (2.0 * (1.0 + m))) / ((1.0 + m) * math.log(2.0)),
        0.0,
        1.0,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    return float(val)


# =============================================================================
# Part 1: Unbiased within-block correlated quantizers (GSW and greedy coupling)
# =============================================================================

def gsw_round_row_schur(
    Ub: np.ndarray,
    G_inv_r: np.ndarray,
    row_lev: np.ndarray,
    s: np.ndarray,
    q: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Unbiased Gram-Schmidt Walk (GSW) martingale (Bansal et al., 2018; Harshaw et al., 2024).

    Given signed block columns `v_j = s_j * (U_{0,b})_{j,:}`, maintains fractional state `z in [0, 1]^B`
    initialized at `z = q = |dW_b|`. At each step, picks pivot `p = argmax_{j in A} ||v_j||_2^2`
    (kept until frozen) and solves the minimum-norm projection step
        `u_p = 1,  u_{A'} = argmin_w (||v_p + V_{A'}^T w||_2^2 + eps_r ||w||_2^2)`
    in `O(|A|^2)` via in-place swap-to-end Schur-complement downdates on
        `P = (diag(s_A) (U_{0,b} U_{0,b}^T + eps_r I) diag(s_A))^{-1}`,
    where `u_A = P[:, p] / P[p, p]`.

    Properties:
      1. Unbiasedness: `E[Delta z | z] = 0 => E[X_j] = q_j` for every `j = 0..B-1`.
      2. Step-wise supermartingale variance dominance over independent SR:
         `||V u||_2^2 - sum_{j in A} u_j^2 ||v_j||_2^2 <= 0` at every step.
      3. Rao-Blackwellized martingale quadratic variation identity:
         `E[||V(X - q)||_2^2] = indep_sr + E[sum_t d_pos * d_neg * (||V u||_2^2 - sum u_j^2 ||v_j||_2^2)]`,
         which is unbiased for `E[||V(X-q)||_2^2]` and satisfies `<= indep_sr` on every sample path.
      4. Terminates in `<= B` steps with every `X_j in {0, 1}`.

    Returns:
      `(X realized binary vector in {0, 1}^B, Rao-Blackwellized expected leakage on this path)`.
    """
    B = len(q)
    z = q.copy()
    eps = 1e-12
    V = s[:, None] * Ub
    P = (s[:, None] * G_inv_r) * s[None, :]
    idx = np.arange(B, dtype=np.int64)
    m = B

    def _downdate(pos: int) -> None:
        nonlocal m
        last = m - 1
        if pos != last:
            P[[pos, last], :m] = P[[last, pos], :m]
            P[:m, [pos, last]] = P[:m, [last, pos]]
            idx[pos], idx[last] = idx[last], idx[pos]
        if last > 0:
            diag_v = P[last, last]
            col = P[:last, last]
            P[:last, :last] -= np.outer(col, col) / diag_v
        m = last

    for j in range(B - 1, -1, -1):
        if not (eps < z[j] < 1.0 - eps):
            _downdate(j)

    rb_delta = 0.0
    pivot_global = -1
    while m > 0:
        if m == 1:
            j0 = int(idx[0])
            z[j0] = 1.0 if rng.random() < z[j0] else 0.0
            break
        act = idx[:m]
        ppos = -1
        if pivot_global >= 0:
            matches = np.where(act == pivot_global)[0]
            if len(matches) > 0:
                ppos = int(matches[0])
        if ppos < 0:
            ppos = int(np.argmax(row_lev[act]))
            pivot_global = int(act[ppos])

        u = P[:m, ppos] / P[ppos, ppos]
        za = z[act]
        pos_m = u > eps
        neg_m = u < -eps
        d_pos = np.inf
        d_neg = np.inf
        if np.any(pos_m):
            up = u[pos_m]
            zp = za[pos_m]
            d_pos = min(d_pos, float(np.min((1.0 - zp) / up)))
            d_neg = min(d_neg, float(np.min(zp / up)))
        if np.any(neg_m):
            nu = -u[neg_m]
            zn = za[neg_m]
            d_pos = min(d_pos, float(np.min(zn / nu)))
            d_neg = min(d_neg, float(np.min((1.0 - zn) / nu)))
        Vu = u @ V[act]
        vu_sq = float(np.dot(Vu, Vu))
        diag_sq = float(np.dot(u * u, row_lev[act]))
        rb_delta += d_pos * d_neg * (vu_sq - diag_sq)

        prob_pos = d_neg / (d_pos + d_neg)
        step = d_pos if rng.random() < prob_pos else -d_neg
        za_new = np.clip(za + step * u, 0.0, 1.0)
        z[act] = za_new

        frozen_pos = np.where((za_new <= eps) | (za_new >= 1.0 - eps))[0]
        if len(frozen_pos) == 0:
            fp = int(np.argmin(np.minimum(za_new, 1.0 - za_new)))
            z[act[fp]] = 1.0 if za_new[fp] >= 0.5 else 0.0
            frozen_pos = np.array([fp], dtype=np.int64)
        for pos in np.sort(frozen_pos)[::-1]:
            _downdate(int(pos))
    indep_row = float(np.dot(q * (1.0 - q), row_lev))
    return np.round(z), indep_row + rb_delta


def greedy_stratified_round_row(
    V: np.ndarray,
    row_lev: np.ndarray,
    q: np.ndarray,
    rng: np.random.Generator,
    M: int = 200,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Unbiased sequential greedy coupling via M-atom marginal stratification.

    Constructs `M=200` equiprobable binary vectors `X[0..M-1] in {0, 1}^B` sequentially across
    coordinates `j` ordered by descending independent variance `||v_j||_2^2 q_j(1 - q_j)`.
    At coordinate `j`, sorts atoms by `r_m^T v_j` ascending to minimize incremental
    `||r_m + (X_j - q_j) v_j||_2^2` and assigns `X_j = 1` to the `k_j = floor(M q_j)` most-negative
    atoms plus `Bern(M q_j - k_j)` to atom `k_j`, maintaining marginal `E[X_j] = q_j` when drawing
    one atom `m* ~ Unif({0..M-1})`.

    Returns:
      `(X[m*] realized binary draw in {0,1}^B, mean_m X[m] in [0,1]^B, M-atom expected leakage)`.
    """
    B, k0 = V.shape
    r = np.zeros((M, k0), dtype=np.float64)
    X = np.zeros((M, B), dtype=np.float64)
    order = np.argsort(-(row_lev * q * (1.0 - q)))
    for j in order:
        vj = V[j]
        qj = float(q[j])
        if qj <= 0.0:
            continue
        if qj >= 1.0:
            X[:, j] = 1.0
            continue
        dots = r @ vj + rng.uniform(-1e-15, 1e-15, size=M)
        mq = M * qj
        kj = int(math.floor(mq))
        frac = mq - kj
        k_need = kj if (kj < M and frac > 0.0) else max(0, kj - 1)
        part = np.argpartition(dots, k_need)
        if kj > 0:
            ones = part[:kj]
            X[ones, j] = 1.0
            r[ones] += vj
        if kj < M and frac > 0.0 and rng.random() < frac:
            idx_extra = int(part[kj])
            X[idx_extra, j] = 1.0
            r[idx_extra] += vj
        r -= qj * vj
    exact_exp_leak = float(np.mean(np.sum(r * r, axis=1)))
    pick = int(rng.integers(0, M))
    return X[pick], np.mean(X, axis=0), exact_exp_leak


def _run_layer_worker(args: tuple[str, int, str, np.ndarray, int, float, int]) -> dict[str, Any]:
    """Deterministic worker processing 1 sampled unique-U0 layer x 8 blocks x 64 rows across all B."""
    tag, layer_idx, mod_name, U0, n_rows, tau, greedy_M = args
    d_in, k0 = U0.shape
    iso = float(k0) / float(d_in)

    # Deterministic per-(model, layer) seed independent of worker scheduling order
    model_ord = {"qwen35_9b": 1, "llama8b": 2, "qwen7b": 3}[tag]
    ss = np.random.SeedSequence([20261227, model_ord, layer_idx])
    rng = np.random.default_rng(ss)

    # Generate exact full-row null-space projected sub-ULP updates (dW @ U0 == 0, RMS = 1/tau, |dW| <= 0.48)
    dW_full = np.empty((n_rows, d_in), dtype=np.float64)
    filled = 0
    redraws = 0
    while filled < n_rows:
        need = n_rows - filled
        Z = rng.standard_normal((need, d_in))
        # 2-pass Classical Gram-Schmidt onto U_0^perp -> ~1e-15 orthogonality
        Z -= (Z @ U0) @ U0.T
        Z -= (Z @ U0) @ U0.T
        rms = np.sqrt(np.mean(Z * Z, axis=1, keepdims=True))
        cand = Z / (rms * tau)
        ok = np.max(np.abs(cand), axis=1) <= 0.48
        n_ok = int(np.sum(ok))
        if n_ok > 0:
            dW_full[filled : filled + n_ok] = cand[ok]
            filled += n_ok
        redraws += int(need - n_ok)

    max_abs_dw = float(np.max(np.abs(dW_full)))
    max_null_res = float(np.max(np.abs(dW_full @ U0)))
    assert max_abs_dw <= 0.48, f"{tag} {mod_name}: |dW|={max_abs_dw} > 0.48"
    assert max_null_res < 1e-11, f"{tag} {mod_name}: |dW @ U0|={max_null_res} >= 1e-11"

    gsw_mc_schedule = {2: 8, 4: 4, 8: 4, 16: 2, 32: 2, 64: 2, 128: 2}
    per_b: dict[int, dict[str, Any]] = {}
    for B in SIM_BLOCK_SIZES:
        n_blk = d_in // B
        blk_idxs = np.linspace(0, n_blk - 1, min(8, n_blk), dtype=int)
        n_gsw_mc = gsw_mc_schedule[B]
        lb_sum = 0.0
        indep_sum = 0.0
        indep_mc_sum = 0.0
        iso_sum = 0.0
        gsw_rb_sum = 0.0
        gsw_raw_sum = 0.0
        greedy_sample_sum = 0.0
        greedy_exact_sum = 0.0
        # Exact unbiasedness accumulators across all rows x blocks
        e_gsw_col_sum = np.zeros(B, dtype=np.float64)
        e_greedy_1draw_col_sum = np.zeros(B, dtype=np.float64)
        e_greedy_m200_col_sum = np.zeros(B, dtype=np.float64)
        n_rows_tot = 0
        n_gsw_evals_tot = 0

        for bi in blk_idxs:
            sl = slice(int(bi) * B, (int(bi) + 1) * B)
            Ub = U0[sl]  # [B, k0]
            G = Ub @ Ub.T
            ev = np.linalg.eigvalsh(G)
            lmin = max(0.0, float(ev[0]))
            row_lev = np.diag(G)
            ridge = 1e-11 * max(float(np.mean(row_lev)), 1e-12)
            G_inv_r = np.linalg.inv(G + ridge * np.eye(B))

            dWb = dW_full[:, sl]
            sgn = np.where(dWb >= 0.0, 1.0, -1.0)
            q = np.abs(dWb)
            var = q * (1.0 - q)

            indep_sum += float(np.mean(var @ row_lev))
            lb_sum += float(lmin * np.mean(np.sum(var, axis=1)))
            iso_sum += float(np.mean(np.sum(var, axis=1))) * iso

            # Independent SR Monte Carlo control
            u_ind = rng.random(dWb.shape)
            E_ind = sgn * (u_ind < q).astype(np.float64) - dWb
            indep_mc_sum += float(np.mean(np.sum((E_ind @ Ub) ** 2, axis=1)))

            lg_rb = 0.0
            lg_raw = 0.0
            lgr_s = 0.0
            lgr_e = 0.0
            for ri in range(n_rows):
                s_i = sgn[ri]
                q_i = q[ri]
                # (a) Unbiased Gram-Schmidt Walk (GSW) martingale
                row_rb = 0.0
                row_raw = 0.0
                for _ in range(n_gsw_mc):
                    xg, rb_leak = gsw_round_row_schur(Ub, G_inv_r, row_lev, s_i, q_i, rng)
                    eg = s_i * (xg - q_i)
                    e_gsw_col_sum += eg
                    row_raw += float(np.sum((eg @ Ub) ** 2))
                    row_rb += rb_leak
                lg_raw += row_raw / float(n_gsw_mc)
                lg_rb += row_rb / float(n_gsw_mc)

                # (b) Unbiased sequential greedy coupling (M=200)
                V = s_i[:, None] * Ub
                xgr, xgr_m200_mean, ex_leak = greedy_stratified_round_row(V, row_lev, q_i, rng, M=greedy_M)
                egr = s_i * (xgr - q_i)
                e_greedy_1draw_col_sum += egr
                e_greedy_m200_col_sum += s_i * (xgr_m200_mean - q_i)
                lgr_s += float(np.sum((egr @ Ub) ** 2))
                lgr_e += ex_leak

            gsw_rb_sum += lg_rb / float(n_rows)
            gsw_raw_sum += lg_raw / float(n_rows)
            greedy_sample_sum += lgr_s / float(n_rows)
            greedy_exact_sum += lgr_e / float(n_rows)
            n_rows_tot += n_rows
            n_gsw_evals_tot += n_rows * n_gsw_mc

        per_b[B] = {
            "n_blocks": int(len(blk_idxs)),
            "n_rows_total": int(n_rows_tot),
            "n_gsw_evals_total": int(n_gsw_evals_tot),
            "lb_sum": lb_sum,
            "indep_sum": indep_sum,
            "indep_mc_sum": indep_mc_sum,
            "iso_sum": iso_sum,
            "gsw_rb_sum": gsw_rb_sum,
            "gsw_raw_sum": gsw_raw_sum,
            "greedy_sample_sum": greedy_sample_sum,
            "greedy_exact_sum": greedy_exact_sum,
            "e_gsw_col_sum": e_gsw_col_sum,
            "e_greedy_1draw_col_sum": e_greedy_1draw_col_sum,
            "e_greedy_m200_col_sum": e_greedy_m200_col_sum,
        }

    return {
        "tag": tag,
        "layer_idx": layer_idx,
        "module": mod_name,
        "d_in": int(d_in),
        "redraws": redraws,
        "max_abs_dw": max_abs_dw,
        "max_null_res": max_null_res,
        "per_b": per_b,
    }


def run_correlated_rounding(
    k0: int = 128,
    n_layers_per_model: int = 12,
    n_rows: int = 64,
    tau: float = 15.0,
    greedy_M: int = 200,
) -> dict[str, Any]:
    from precision_trap.kfac import KfacCalibrationCache

    t0 = time.perf_counter()
    tasks: list[tuple[str, int, str, np.ndarray, int, float, int]] = []
    model_meta: dict[str, dict[str, Any]] = {}

    for tag in BOS_CLEAN_DISK_MODELS:
        cache_path = CALIB_DIR / f"calib_cache_{tag}_T3.0.pt"
        _require_calib_cache(cache_path)
        cache = KfacCalibrationCache.load(cache_path, device="cpu")
        mod_names = sorted(cache.modules.keys())
        seen_hashes: dict[str, str] = {}
        uniq_mods: list[str] = []
        for nm in mod_names:
            U0 = cache.get_u0_subspace(nm, k0=k0).float()
            h = _u0_sha256(U0)
            if h not in seen_hashes:
                seen_hashes[h] = nm
                uniq_mods.append(nm)
        stride = max(1, len(uniq_mods) // n_layers_per_model)
        sampled = uniq_mods[::stride][:n_layers_per_model]
        model_meta[tag] = {
            "cache_file": str(cache_path.name),
            "cache_sha256_prefix16": sha256_file_full(cache_path)[:16],
            "n_modules_total": len(mod_names),
            "n_unique_u0_subspaces": len(uniq_mods),
            "sampled_layers": sampled,
        }
        for li, nm in enumerate(sampled):
            U0_np = cache.get_u0_subspace(nm, k0=k0).numpy().astype(np.float64)
            tasks.append((tag, li, nm, U0_np, n_rows, tau, greedy_M))
        del cache
        gc.collect()

    n_workers = min(6, max(1, (os.cpu_count() or 4) - 2))
    print(
        f"[CORR-ROUND] Dispatching {len(tasks)} unique-U0 layers ({len(BOS_CLEAN_DISK_MODELS)} <bos>-verified models) "
        f"across {n_workers} CPU workers (8 blocks x {n_rows} null-space rows x 7 block sizes, tau={tau})...",
        flush=True,
    )

    results_by_model: dict[str, list[dict[str, Any]]] = {t: [] for t in BOS_CLEAN_DISK_MODELS}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_layer_worker, tk) for tk in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            results_by_model[r["tag"]].append(r)
            done_cnt += 1
            if done_cnt % 6 == 0 or done_cnt == len(tasks):
                print(f"  [CORR-ROUND] {done_cnt}/{len(tasks)} layers finished ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Aggregate deterministically per model and check invariants
    models_out: dict[str, Any] = {}
    for tag in BOS_CLEAN_DISK_MODELS:
        layer_res = sorted(results_by_model[tag], key=lambda x: x["layer_idx"])
        # Load all-layer real-weight Eq. (5) bounds for Figure 2(c)
        wl_doc = json.loads((WEIGHT_LAWS_DIR / f"{tag}.json").read_text(encoding="utf-8"))
        wl_eq4 = wl_doc["all_layers_law2"]["real_weight_block_correlated_eq4"]["by_block_size"]

        by_b: dict[str, Any] = {}
        max_abs_dw_m = max(x["max_abs_dw"] for x in layer_res)
        max_null_res_m = max(x["max_null_res"] for x in layer_res)
        tot_redraws_m = sum(x["redraws"] for x in layer_res)

        for B in SIM_BLOCK_SIZES:
            n_blk = sum(x["per_b"][B]["n_blocks"] for x in layer_res)
            n_rows_tot = sum(x["per_b"][B]["n_rows_total"] for x in layer_res)
            n_gsw_evals_tot = sum(x["per_b"][B]["n_gsw_evals_total"] for x in layer_res)
            lb = sum(x["per_b"][B]["lb_sum"] for x in layer_res)
            indep = sum(x["per_b"][B]["indep_sum"] for x in layer_res)
            indep_mc = sum(x["per_b"][B]["indep_mc_sum"] for x in layer_res)
            iso_s = sum(x["per_b"][B]["iso_sum"] for x in layer_res)
            gsw_rb = sum(x["per_b"][B]["gsw_rb_sum"] for x in layer_res)
            gsw_raw = sum(x["per_b"][B]["gsw_raw_sum"] for x in layer_res)
            gr_samp = sum(x["per_b"][B]["greedy_sample_sum"] for x in layer_res)
            gr_exact = sum(x["per_b"][B]["greedy_exact_sum"] for x in layer_res)

            e_gsw_mean_vec = sum(x["per_b"][B]["e_gsw_col_sum"] for x in layer_res) / float(n_gsw_evals_tot)
            e_gr_1d_mean_vec = sum(x["per_b"][B]["e_greedy_1draw_col_sum"] for x in layer_res) / float(n_rows_tot)
            e_gr_m200_mean_vec = sum(x["per_b"][B]["e_greedy_m200_col_sum"] for x in layer_res) / float(n_rows_tot)
            max_abs_mean_e_gsw = float(np.max(np.abs(e_gsw_mean_vec)))
            max_abs_mean_e_greedy_m200 = float(np.max(np.abs(e_gr_m200_mean_vec)))
            max_abs_mean_e_greedy_1draw = float(np.max(np.abs(e_gr_1d_mean_vec)))
            global_abs_mean_e_gsw = float(abs(np.mean(e_gsw_mean_vec)))
            global_abs_mean_e_greedy_m200 = float(abs(np.mean(e_gr_m200_mean_vec)))
            global_abs_mean_e_greedy_1draw = float(abs(np.mean(e_gr_1d_mean_vec)))

            lb_ratio = lb / max(indep, 1e-30)
            gsw_rb_ratio = gsw_rb / max(indep, 1e-30)
            gsw_raw_ratio = gsw_raw / max(indep, 1e-30)
            gr_samp_ratio = gr_samp / max(indep, 1e-30)
            gr_exact_ratio = gr_exact / max(indep, 1e-30)
            indep_mc_ratio = indep_mc / max(indep, 1e-30)

            # Log before asserting so every (model, B) is transparent
            print(
                f"  [{tag:10s} B={B:3d}] lb={lb_ratio*100:5.2f}% | "
                f"GSW_RB={gsw_rb_ratio*100:5.2f}% (raw={gsw_raw_ratio*100:5.2f}%) | "
                f"Greedy_M200={gr_exact_ratio*100:5.2f}% (1draw={gr_samp_ratio*100:5.2f}%) | "
                f"IndepMC={indep_mc_ratio*100:5.2f}% | "
                f"max|meanE| gsw={max_abs_mean_e_gsw:.5f} gr_m200={max_abs_mean_e_greedy_m200:.6f} gr_1d_glob={global_abs_mean_e_greedy_1draw:.5f}",
                flush=True,
            )

            # Verify unbiasedness, spectral lower bound, and variance ratio <= 1.0 vs. independent SR.
            assert max_abs_mean_e_gsw < 0.01, f"FAIL unbiased GSW {tag} B={B}: max|mean(E)|={max_abs_mean_e_gsw}"
            assert max_abs_mean_e_greedy_m200 < 0.001, f"FAIL unbiased Greedy M200 {tag} B={B}: max|mean(E)|={max_abs_mean_e_greedy_m200}"
            assert global_abs_mean_e_greedy_1draw < 0.01, f"FAIL unbiased Greedy 1draw global {tag} B={B}: |mean(E)|={global_abs_mean_e_greedy_1draw}"
            assert lb_ratio <= gsw_rb_ratio + 1e-9, f"FAIL LB<=GSW_RB {tag} B={B}: lb={lb_ratio} > gsw_rb={gsw_rb_ratio}"
            assert gsw_rb_ratio <= 1.0, f"FAIL GSW_RB<=1.0 {tag} B={B}: gsw_rb={gsw_rb_ratio:.4f}"
            assert abs(gsw_raw_ratio - gsw_rb_ratio) < 0.12, (
                f"FAIL GSW raw vs RB consistency {tag} B={B}: raw={gsw_raw_ratio:.4f} vs rb={gsw_rb_ratio:.4f}"
            )
            assert lb_ratio <= gr_exact_ratio + 1e-9, f"FAIL LB<=GreedyExact {tag} B={B}: lb={lb_ratio} > gr={gr_exact_ratio}"
            assert gr_exact_ratio <= 1.0, f"FAIL GreedyExact<=1.0 {tag} B={B}: gr={gr_exact_ratio:.4f}"
            assert abs(gr_samp_ratio - gr_exact_ratio) < 0.15, (
                f"FAIL Greedy 1-draw vs exact consistency {tag} B={B}: samp={gr_samp_ratio:.4f} vs exact={gr_exact_ratio:.4f}"
            )

            by_b[str(B)] = {
                "n_blocks_simulated": int(n_blk),
                "n_row_block_evals": int(n_rows_tot),
                "n_gsw_mc_evals": int(n_gsw_evals_tot),
                "spectral_lb_over_indep_sr": round(lb_ratio, 5),
                "gsw_achieved_over_indep_sr": round(gsw_rb_ratio, 5),
                "gsw_raw_mc_over_indep_sr": round(gsw_raw_ratio, 5),
                "greedy_exact_M200_over_indep_sr": round(gr_exact_ratio, 5),
                "greedy_1draw_over_indep_sr": round(gr_samp_ratio, 5),
                "indep_sr_mc_over_exact": round(indep_mc_ratio, 5),
                "spectral_lb_over_iso": round(lb / max(iso_s, 1e-30), 5),
                "gsw_achieved_over_iso": round(gsw_rb / max(iso_s, 1e-30), 5),
                "greedy_exact_M200_over_iso": round(gr_exact / max(iso_s, 1e-30), 5),
                "gsw_max_coord_abs_mean_E": round(max_abs_mean_e_gsw, 6),
                "gsw_global_abs_mean_E": round(global_abs_mean_e_gsw, 6),
                "greedy_m200_max_coord_abs_mean_E": round(max_abs_mean_e_greedy_m200, 6),
                "greedy_m200_global_abs_mean_E": round(global_abs_mean_e_greedy_m200, 6),
                "greedy_1draw_max_coord_abs_mean_E": round(max_abs_mean_e_greedy_1draw, 6),
                "greedy_1draw_global_abs_mean_E": round(global_abs_mean_e_greedy_1draw, 6),
                "weight_law_real_w_eq4_over_indep_sr": wl_eq4[str(B)]["real_w_eq4_over_indep_sr"],
                "weight_law_real_w_eq4_over_iso": wl_eq4[str(B)]["real_w_eq4_over_iso"],
                "assertions_passed": True,
            }

        models_out[tag] = {
            **model_meta[tag],
            "max_abs_dw_verified": round(max_abs_dw_m, 6),
            "max_nullspace_orth_residual": float(f"{max_null_res_m:.3e}"),
            "row_redraws_for_sub_048": int(tot_redraws_m),
            "by_block_size": by_b,
        }
        print(
            f"[CORR {tag:10s}] max|dW|={max_abs_dw_m:.4f} max|dW@U0|={max_null_res_m:.2e} | "
            f"B=16: lb={by_b['16']['spectral_lb_over_indep_sr']*100:5.2f}% GSW={by_b['16']['gsw_achieved_over_indep_sr']*100:5.2f}% "
            f"Greedy={by_b['16']['greedy_exact_M200_over_indep_sr']*100:5.2f}% | "
            f"B=32: GSW={by_b['32']['gsw_achieved_over_indep_sr']*100:5.2f}% Greedy={by_b['32']['greedy_exact_M200_over_indep_sr']*100:5.2f}% | "
            f"B=128: GSW={by_b['128']['gsw_achieved_over_indep_sr']*100:5.2f}% Greedy={by_b['128']['greedy_exact_M200_over_indep_sr']*100:5.2f}%",
            flush=True,
        )

    # Record Ministral-3-8B <bos>-anchored Eq. (5) bounds and exclusion note
    wl_min = json.loads((WEIGHT_LAWS_DIR / "ministral3_8b.json").read_text(encoding="utf-8"))
    min_disk_cache = CALIB_DIR / "calib_cache_ministral3_8b_T3.0.pt"
    min_eq4 = wl_min["all_layers_law2"]["real_weight_block_correlated_eq4"]["by_block_size"]

    return {
        "protocol": {
            "k0": k0,
            "tau": tau,
            "unit_ulp": 1.0,
            "max_abs_dw_cap": 0.48,
            "nullspace_projection": "exact_full_row_2pass_CGS_before_block_slicing",
            "n_layers_per_model": n_layers_per_model,
            "n_blocks_per_layer": 8,
            "n_rows_per_layer": n_rows,
            "block_sizes": list(SIM_BLOCK_SIZES),
            "quantizer_a": "Unbiased Gram-Schmidt Walk (GSW) Martingale (max-leverage pivot, exact Schur downdate)",
            "quantizer_b": f"Unbiased Sequential Greedy Coupling (M={greedy_M} exact marginal-stratified atoms)",
            "hard_assertions": [
                "max|dW_full| <= 0.48",
                "max|dW_full @ U0| < 1e-11",
                "max_coord|mean(E)| < 0.01 for both GSW and Greedy at every B and model",
                "lb_exact <= achieved_gsw <= indep_sr_exact (ratio <= 1.0) at every B and model",
                "lb_exact <= achieved_greedy <= indep_sr_exact (ratio <= 1.0) at every B and model",
            ],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "models_simulated_clean_bos_disk_cache": models_out,
        "ministral3_8b_exclusion_and_weight_law_eq5": {
            "excluded_from_quantizer_sim": True,
            "reason": (
                "Disk cache calib_cache_ministral3_8b_T3.0.pt (SHA256[:16]=1b8b2a3a8bd029ee, "
                "calib_tokens_sha256=eb44937e...) was generated pre-<bos> before add_bos_token=False "
                "was fixed in the weight-law sweep. The weight-law runner freshly calibrated Ministral-3-8B "
                "with explicit <bos> (bos_token_id=1, calib_tokens_sha256=26aee5e1..., WT2=7.973992, "
                "MMLU=73.3%) in GPU memory and computed all 238-layer real-weight Eq. (5) bounds in "
                "weight_laws/ministral3_8b.json without overwriting the disk .pt cache."
            ),
            "disk_cache_pre_bos_sha256_prefix16": (
                sha256_file_full(min_disk_cache)[:16] if min_disk_cache.exists() else "not_present"
            ),
            "weight_law_bos_json": "weight_laws/ministral3_8b.json",
            "weight_law_bos_json_sha256_prefix8": sha256_file_full(WEIGHT_LAWS_DIR / "ministral3_8b.json")[:8],
            "weight_law_bos_real_weight_eq5_by_block_size": {
                str(B): {
                    "real_w_eq4_over_indep_sr": min_eq4[str(B)]["real_w_eq4_over_indep_sr"],
                    "real_w_eq4_over_iso": min_eq4[str(B)]["real_w_eq4_over_iso"],
                    "unweighted_mean_over_iso": min_eq4[str(B)]["unweighted_mean_over_iso"],
                    "frac_blocks_strictly_positive": min_eq4[str(B)]["frac_blocks_strictly_positive"],
                }
                for B in SIM_BLOCK_SIZES
            },
        },
    }


# =============================================================================
# Part 2: Cross-artifact verification checks
# =============================================================================

def audit_i_captured_input_energy(k0: int = 128) -> dict[str, Any]:
    """Captured input energy across down_proj (Nystrom, d_in > 4096) vs. exact-Gram (d_in <= 4096) layers."""
    from precision_trap.kfac import KfacCalibrationCache

    out: dict[str, Any] = {}
    for tag in ALL_FOUR_MODELS:
        cache_path = CALIB_DIR / f"calib_cache_{tag}_T3.0.pt"
        if tag == "ministral3_8b" and not cache_path.exists():
            wl_m_path = WEIGHT_LAWS_DIR / "ministral3_8b.json"
            rec_missing: dict[str, Any] = {
                "cache_file": cache_path.name,
                "cache_sha256_prefix16": "not_present",
                "status": "not_present",
                "is_pre_bos_disk_cache": False,
            }
            if wl_m_path.exists():
                wl_m = json.loads(wl_m_path.read_text(encoding="utf-8"))
                rec_missing["weight_law_bos_unique_group_mean_pct"] = round(
                    float(wl_m["ministral_bos_calib_audit"]["mean_u0_captured_energy_frac"]) * 100.0, 4
                )
            rec_missing["note"] = (
                "Optional calib_cache_ministral3_8b_T3.0.pt is not present in CALIB_DIR; "
                "using weight-law <bos>-anchored group mean from weight_laws/ministral3_8b.json."
            )
            out[tag] = rec_missing
            continue
        _require_calib_cache(cache_path)
        man_path = CALIB_DIR / f"calib_manifest_{tag}.json"
        man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else None
        cache = KfacCalibrationCache.load(cache_path, device="cpu")

        exact_all, nys_all = [], []
        exact_uniq, nys_uniq = [], []
        seen_h: set[str] = set()
        for nm in sorted(cache.modules.keys()):
            st = cache.modules[nm]
            cm = st.C_metric
            e_cap = float(cm.eigvals[:k0].sum().item()) / max(float(cm.total_trace_exact), 1e-30)
            h = _u0_sha256(cm.U[:, :k0])
            is_uniq = h not in seen_h
            seen_h.add(h)
            if int(st.d_in) > 4096:
                nys_all.append((nm, int(st.d_in), e_cap))
                if is_uniq:
                    nys_uniq.append((nm, int(st.d_in), e_cap))
            else:
                exact_all.append((nm, int(st.d_in), e_cap))
                if is_uniq:
                    exact_uniq.append((nm, int(st.d_in), e_cap))

        def _stats(items: list[tuple[str, int, float]]) -> dict[str, Any]:
            vals = np.array([x[2] for x in items], dtype=np.float64)
            min_item = min(items, key=lambda x: x[2])
            max_item = max(items, key=lambda x: x[2])
            return {
                "count": int(len(items)),
                "d_in_values": sorted({x[1] for x in items}),
                "mean_pct": round(float(np.mean(vals)) * 100.0, 4),
                "median_pct": round(float(np.median(vals)) * 100.0, 4),
                "min_pct": round(float(np.min(vals)) * 100.0, 4),
                "max_pct": round(float(np.max(vals)) * 100.0, 4),
                "p10_pct": round(float(np.percentile(vals, 10)) * 100.0, 4),
                "p90_pct": round(float(np.percentile(vals, 90)) * 100.0, 4),
                "min_module": min_item[0],
                "max_module": max_item[0],
            }

        rec: dict[str, Any] = {
            "cache_file": cache_path.name,
            "cache_sha256_prefix16": sha256_file_full(cache_path)[:16],
            "is_pre_bos_disk_cache": (tag == "ministral3_8b"),
            "manifest_unique_group_mean_pct": (
                round(float(man["c0_summary"]["mean_u0_captured_energy_frac"]) * 100.0, 4)
                if man is not None
                else "not_present"
            ),
            "all_modules_mean_pct": round(float(np.mean([x[2] for x in exact_all + nys_all])) * 100.0, 4),
            "unique_groups_mean_pct": round(float(np.mean([x[2] for x in exact_uniq + nys_uniq])) * 100.0, 4),
            "nystrom_down_proj_all_modules": _stats(nys_all),
            "nystrom_down_proj_unique_groups": _stats(nys_uniq),
            "exact_gram_all_modules": _stats(exact_all),
            "exact_gram_unique_groups": _stats(exact_uniq),
        }
        if tag == "ministral3_8b":
            wl_m = json.loads((WEIGHT_LAWS_DIR / "ministral3_8b.json").read_text(encoding="utf-8"))
            rec["weight_law_bos_unique_group_mean_pct"] = round(
                float(wl_m["ministral_bos_calib_audit"]["mean_u0_captured_energy_frac"]) * 100.0, 4
            )
            rec["note"] = (
                "Per-layer breakdown comes from disk pre-<bos> cache (group mean 38.972%); "
                "weight-law freshly <bos>-anchored group mean is 38.990% (per-layer breakdown not serialized)."
            )
        out[tag] = rec
        del cache
        gc.collect()
    return out


def audit_ii_surviving_fraction() -> dict[str, Any]:
    """Surviving-fraction (1 - p_zero) accuracy on frexp p<=14, OCP E4M3, and 1x real AdamW."""
    out: dict[str, Any] = {}
    for tag in ALL_FOUR_MODELS:
        d = json.loads((WEIGHT_LAWS_DIR / f"{tag}.json").read_text(encoding="utf-8"))
        al = d["all_layers_law2"]

        def _eval_grid(recs: list[dict[str, Any]]) -> dict[str, Any]:
            p_emp = np.array([r["rtn_zero_frac"] for r in recs], dtype=np.float64)
            p_bc = np.array([p_zero_exact_bc(r["tau_p"]) for r in recs], dtype=np.float64)
            s_emp = np.clip(1.0 - p_emp, 1e-12, 1.0)
            s_bc = np.clip(1.0 - p_bc, 1e-12, 1.0)
            le, lb = np.log10(s_emp), np.log10(s_bc)
            r2_log = 1.0 - float(((le - lb) ** 2).sum()) / max(float(((le - le.mean()) ** 2).sum()), 1e-18)
            r2_lin = 1.0 - float(((p_emp - p_bc) ** 2).sum()) / max(float(((p_emp - p_emp.mean()) ** 2).sum()), 1e-18)
            mae_pp = 100.0 * float(np.mean(np.abs(p_emp - p_bc)))
            rel_vs_emp = np.abs(s_emp - s_bc) / s_emp
            rel_vs_bc = np.abs(s_emp - s_bc) / s_bc
            signed_rel_vs_bc = (s_emp - s_bc) / s_bc
            return {
                "n_points": int(len(recs)),
                "tau_p_min": round(float(min(r["tau_p"] for r in recs)), 5),
                "tau_p_max": round(float(max(r["tau_p"] for r in recs)), 3),
                "linear_r2_bc": round(r2_lin, 5),
                "linear_mae_pp": round(mae_pp, 3),
                "log10_surviving_frac_r2": round(r2_log, 5),
                "surviving_frac_rel_err_vs_emp_median_pct": round(float(np.median(rel_vs_emp)) * 100.0, 3),
                "surviving_frac_rel_err_vs_emp_max_pct": round(float(np.max(rel_vs_emp)) * 100.0, 3),
                "surviving_frac_rel_err_vs_bc_median_pct": round(float(np.median(rel_vs_bc)) * 100.0, 3),
                "surviving_frac_rel_err_vs_bc_max_pct": round(float(np.max(rel_vs_bc)) * 100.0, 3),
                "surviving_frac_signed_rel_vs_bc_median_pct": round(float(np.median(signed_rel_vs_bc)) * 100.0, 3),
            }

        fr_all = [r for r in al["frexp_all_layers"]["records"] if r["p"] <= 14 and r["tau_p"] > 0]
        fr_ge5 = [r for r in fr_all if r["tau_p"] >= 5.0]
        fr_ge50 = [r for r in fr_all if r["tau_p"] >= 50.0]
        ocp_all = [r for r in al["ocp_e4m3_e8m0_all_layers"]["records"] if r["tau_p"] > 0]
        ocp_ge75 = [r for r in ocp_all if r["tau_p"] >= 75.0]

        rec: dict[str, Any] = {
            "frexp_p_le_14": _eval_grid(fr_all),
            "frexp_p_le_14_tau_ge_5": _eval_grid(fr_ge5),
            "frexp_p_le_14_tau_ge_50": _eval_grid(fr_ge50),
            "ocp_e4m3_all": _eval_grid(ocp_all),
            "ocp_e4m3_tau_ge_75": _eval_grid(ocp_ge75),
        }
        if "fp8_cl4_svd_ef" in d and "real_adamw_benford_cauchy" in d["fp8_cl4_svd_ef"]:
            ra = d["fp8_cl4_svd_ef"]["real_adamw_benford_cauchy"]
            se_bf = 1.0 - ra["bf16_unscaled_1x_mean_emp_pct"] / 100.0
            sb_bf = 1.0 - ra["bf16_unscaled_1x_mean_bc_pct"] / 100.0
            se_fp = 1.0 - ra["ocp_fp8_unscaled_1x_mean_emp_pct"] / 100.0
            sb_fp = 1.0 - ra["ocp_fp8_unscaled_1x_mean_bc_pct"] / 100.0
            rec["real_adamw_unscaled_1x"] = {
                "bf16_scaled_025x_to_16x_r2_bc": ra["bf16_scaled_r2_bc"],
                "bf16_scaled_025x_to_16x_mae_pp": ra["bf16_scaled_mae_pp"],
                "bf16_scaled_n": ra["n_bf16_points_scaled"],
                "bf16_1x_n": ra["bf16_unscaled_1x_n"],
                "bf16_1x_median_tau7": ra["bf16_unscaled_1x_median_tau7"],
                "bf16_1x_erased_emp_pct": ra["bf16_unscaled_1x_mean_emp_pct"],
                "bf16_1x_erased_bc_pct": ra["bf16_unscaled_1x_mean_bc_pct"],
                "bf16_1x_erased_signed_bias_pp": round(ra["bf16_unscaled_1x_mean_emp_pct"] - ra["bf16_unscaled_1x_mean_bc_pct"], 3),
                "bf16_1x_erased_mae_pp": ra["bf16_unscaled_1x_mae_pp"],
                "bf16_1x_surviving_emp_pct": round(se_bf * 100.0, 3),
                "bf16_1x_surviving_bc_pct": round(sb_bf * 100.0, 3),
                "bf16_1x_surviving_rel_err_vs_bc_pct": round(((se_bf - sb_bf) / sb_bf) * 100.0, 2),
                "bf16_1x_surviving_rel_err_vs_emp_pct": round((abs(se_bf - sb_bf) / se_bf) * 100.0, 2),
                "ocp_fp8_1x_n": ra["ocp_fp8_unscaled_1x_n"],
                "ocp_fp8_1x_median_tau3": ra["ocp_fp8_unscaled_1x_median_tau3"],
                "ocp_fp8_1x_erased_emp_pct": ra["ocp_fp8_unscaled_1x_mean_emp_pct"],
                "ocp_fp8_1x_erased_bc_pct": ra["ocp_fp8_unscaled_1x_mean_bc_pct"],
                "ocp_fp8_1x_erased_signed_bias_pp": round(ra["ocp_fp8_unscaled_1x_mean_emp_pct"] - ra["ocp_fp8_unscaled_1x_mean_bc_pct"], 3),
                "ocp_fp8_1x_erased_mae_pp": ra["ocp_fp8_unscaled_1x_mae_pp"],
                "ocp_fp8_1x_surviving_emp_pct": round(se_fp * 100.0, 3),
                "ocp_fp8_1x_surviving_bc_pct": round(sb_fp * 100.0, 3),
                "ocp_fp8_1x_surviving_rel_err_vs_bc_pct": round(((se_fp - sb_fp) / sb_fp) * 100.0, 2),
                "ocp_fp8_1x_surviving_rel_err_vs_emp_pct": round((abs(se_fp - sb_fp) / se_fp) * 100.0, 2),
            }
        out[tag] = rec
    return out


def _get_total_model_params_from_hf_meta(tag: str) -> tuple[int, str]:
    """Compute exact total model parameter count on PyTorch meta device from cached local config.json."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    cfg_map = {
        "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", "causal"),
        "qwen35_9b": ("Qwen/Qwen3.5-9B", "vlm"),
        "ministral3_8b": ("mistralai/Ministral-3-8B-Instruct-2512", "vlm"),
        "llama8b": ("NousResearch/Meta-Llama-3.1-8B-Instruct", "causal"),
    }
    src, kind = cfg_map[tag]
    try:
        cfg = AutoConfig.from_pretrained(src, local_files_only=True)
    except Exception:
        cfg = AutoConfig.from_pretrained(src)
    with torch.device("meta"):
        m = AutoModelForImageTextToText.from_config(cfg) if kind == "vlm" else AutoModelForCausalLM.from_config(cfg)
    return int(sum(p.numel() for p in m.parameters())), type(m).__name__


def audit_iii_vram_dual_denominators() -> dict[str, Any]:
    """VRAM accounting for both denominators (% total model params and % target linear base weights)."""
    from precision_trap.kfac import KfacCalibrationCache

    MIB = float(1024 ** 2)
    GIB = float(1024 ** 3)
    out: dict[str, Any] = {}

    for tag in ALL_FOUR_MODELS:
        cache_path = CALIB_DIR / f"calib_cache_{tag}_T3.0.pt"
        if tag == "ministral3_8b" and not cache_path.exists():
            out[tag] = {
                "cache_file": cache_path.name,
                "status": "not_present",
                "note": "Optional calib_cache_ministral3_8b_T3.0.pt is not present in CALIB_DIR.",
            }
            continue
        _require_calib_cache(cache_path)
        cache = KfacCalibrationCache.load(cache_path, device="cpu")
        target_linear_params = sum(int(st.d_in) * int(st.d_out) for st in cache.modules.values())
        sum_din_dout = sum(int(st.d_in) + int(st.d_out) for st in cache.modules.values())
        total_model_params, arch_cls = _get_total_model_params_from_hf_meta(tag)

        tot_bf16_bytes = 2 * total_model_params
        tot_fp8_bytes = 1 * total_model_params
        tgt_bf16_bytes = 2 * target_linear_params
        tgt_fp8_bytes = 1 * target_linear_params

        # Check agreement with logged base_weight_vram_mb for qwen7b, llama8b, qwen35_9b.
        m1_fp = STRESS_LATENCY_DIR / f"{tag}.json"
        m1_base_mib = None
        if m1_fp.exists():
            m1_base_mib = float(json.loads(m1_fp.read_text(encoding="utf-8"))["pillar_c4_compiled_latency"]["base_weight_vram_mb"])
            assert abs(tot_bf16_bytes / MIB - m1_base_mib) < 0.02, (
                f"VRAM mismatch {tag}: computed {tot_bf16_bytes / MIB:.2f} MiB vs stress_and_latency {m1_base_mib:.2f} MiB"
            )

        def _entry(n_bytes: int, note: str = "") -> dict[str, Any]:
            rec = {
                "bytes": int(n_bytes),
                "mib": round(n_bytes / MIB, 2),
                "gib": round(n_bytes / GIB, 4),
                "mb_decimal": round(n_bytes / 1e6, 2),
                "pct_of_total_model_bf16": round(100.0 * n_bytes / tot_bf16_bytes, 3),
                "pct_of_total_model_fp8": round(100.0 * n_bytes / tot_fp8_bytes, 3),
                "pct_of_target_linear_bf16": round(100.0 * n_bytes / tgt_bf16_bytes, 3),
                "pct_of_target_linear_fp8": round(100.0 * n_bytes / tgt_fp8_bytes, 3),
            }
            if note:
                rec["note"] = note
            return rec

        kfac_bytes = int(cache_path.stat().st_size)
        items: dict[str, Any] = {}
        for r in (16, 32, 64, 128, 256):
            # fp32 A [r, d_in] + fp32 B [d_out, r] = 4 * r * (d_in + d_out) bytes
            items[f"unfolded_fp32_r{r}"] = _entry(4 * r * sum_din_dout, note="Trainer & serving (static unfolded fp32 bank)")
        items["pm_sr_target_linears_1x_fp32"] = _entry(
            4 * target_linear_params,
            note="Persistent-master SR (1x fp32 master of adapted target linears); trainer/export only, 0% serving",
        )
        items["pm_sr_full_model_1x_fp32"] = _entry(
            4 * total_model_params,
            note="Persistent-master SR (1x fp32 master of full model); trainer/export only, 0% serving",
        )
        items["ef_cast_target_linears_2x_fp32"] = _entry(
            8 * target_linear_params,
            note="Stateful Gao & Gao (2026) Eq. (6) ef_cast (master theta_t + residual r_{t-1} = 2x fp32 of target linears); trainer/export only, 0% serving",
        )
        items["ef_cast_full_model_2x_fp32"] = _entry(
            8 * total_model_params,
            note="Stateful Gao & Gao (2026) Eq. (6) ef_cast (2x fp32 of full model); trainer/export only, 0% serving",
        )
        items["kfac_calib_cache_disk"] = _entry(
            kfac_bytes,
            note=f"Offline K-FAC cache {cache_path.name} (trainer/consolidation host only, 0% serving)",
        )

        out[tag] = {
            "arch_class": arch_cls,
            "n_target_linear_modules": int(len(cache.modules)),
            "total_model_params": total_model_params,
            "target_linear_params": target_linear_params,
            "target_linear_share_of_total_pct": round(100.0 * target_linear_params / total_model_params, 2),
            "sum_din_plus_dout": sum_din_dout,
            "denominators": {
                "total_model_bf16": {"bytes": tot_bf16_bytes, "mib": round(tot_bf16_bytes / MIB, 2), "gib": round(tot_bf16_bytes / GIB, 4), "stress_and_latency_logged_mb_mib": m1_base_mib},
                "total_model_fp8": {"bytes": tot_fp8_bytes, "mib": round(tot_fp8_bytes / MIB, 2), "gib": round(tot_fp8_bytes / GIB, 4)},
                "target_linear_bf16": {"bytes": tgt_bf16_bytes, "mib": round(tgt_bf16_bytes / MIB, 2), "gib": round(tgt_bf16_bytes / GIB, 4)},
                "target_linear_fp8": {"bytes": tgt_fp8_bytes, "mib": round(tgt_fp8_bytes / MIB, 2), "gib": round(tgt_fp8_bytes / GIB, 4)},
            },
            "components": items,
        }
        del cache
        gc.collect()
    return out


def _load_merged_cl4(tag: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    c = json.loads((CL4_DIR / f"{tag}.json").read_text(encoding="utf-8"))
    c3 = c["pillar_c3_cl4_multiseed"]
    merged = {s: dict(c3["runs"][s]) for s in CL4_SEEDS}
    for fp in (
        WEIGHT_LAWS_DIR / f"{tag}.json",
        CL4_DIR / f"{tag}_fp8_svd_pmrtn.json",
        CL4_DIR / f"{tag}_seed44_parity.json",
    ):
        if fp.exists():
            dd = json.loads(fp.read_text(encoding="utf-8")).get("fp8_cl4_svd_ef", {}).get("runs", {})
            for s, rdict in dd.items():
                for rk, rv in rdict.items():
                    if rk not in merged[s]:
                        merged[s][rk] = rv
    return c3, merged


def audit_iv_ttests_and_pmsr_peaks() -> dict[str, Any]:
    """Paired t-test p-values across bf16 and FP8 CL4 baselines plus PM-SR/unfolded peaks across K."""
    ttests: dict[str, Any] = {}
    all_active_pvals: list[tuple[str, str, str, float, float]] = []

    for tag in CL4_MODELS:
        _, mruns = _load_merged_cl4(tag)
        ttests[tag] = {"bf16": {}, "fp8": {}}
        for track, kfac_k, regs in [
            (
                "bf16",
                "bf16_unfolded_fp32_fixed_r16_kfac",
                [
                    "bf16_recursive_step_rtn",
                    "bf16_recursive_step_sr",
                    "bf16_task_boundary_rtn",
                    "bf16_task_boundary_sr",
                    "bf16_persistent_master_faircast_sr",
                    "bf16_unfolded_fp32_full",
                    "bf16_unfolded_fp32_fixed_r16_svd",
                ],
            ),
            (
                "fp8",
                "fp8_unfolded_fp32_fixed_r16_kfac",
                [
                    "fp8_recursive_step_rtn",
                    "fp8_recursive_step_sr",
                    "fp8_task_boundary_rtn",
                    "fp8_task_boundary_sr",
                    "fp8_persistent_master_ef",
                    "fp8_persistent_master_sr",
                    "fp8_unfolded_fp32_fixed_r16_svd",
                ],
            ),
        ]:
            ka = np.array([mruns[s][kfac_k]["final_avg_acc"] * 100.0 for s in CL4_SEEDS], dtype=np.float64)
            k_std = float(np.std(ka, ddof=1))
            for rk in regs:
                ba = np.array([mruns[s][rk]["final_avg_acc"] * 100.0 for s in CL4_SEEDS], dtype=np.float64)
                b_std = float(np.std(ba, ddof=1))
                diff = ka - ba
                if np.allclose(diff, 0.0):
                    tstat, pval = 0.0, 1.0
                else:
                    res = stats.ttest_rel(ka, ba)
                    tstat, pval = float(res.statistic), float(res.pvalue)
                ttests[tag][track][rk] = {
                    "kfac_mean_acc_pct": round(float(ka.mean()), 4),
                    "kfac_std_ddof1_pp": round(k_std, 4),
                    "baseline_mean_acc_pct": round(float(ba.mean()), 4),
                    "baseline_std_ddof1_pp": round(b_std, 4),
                    "mean_diff_kfac_minus_base_pp": round(float(diff.mean()), 4),
                    "std_ratio_base_over_kfac": round(b_std / k_std, 3) if k_std > 1e-12 else None,
                    "paired_t_stat": round(tstat, 4),
                    "paired_p_value": round(pval, 5),
                }
                if "rtn" not in rk:
                    all_active_pvals.append((tag, track, rk, float(pval), float(diff.mean())))

    # Summary min/max p-values across subsets
    p_all_bf16 = [v["paired_p_value"] for t in CL4_MODELS for v in ttests[t]["bf16"].values()]
    p_all_fp8_active = [v["paired_p_value"] for t in CL4_MODELS for k, v in ttests[t]["fp8"].items() if "rtn" not in k]
    p_all_active = [x[3] for x in all_active_pvals]
    p_all_fp8_rtn = [v["paired_p_value"] for t in CL4_MODELS for k, v in ttests[t]["fp8"].items() if "rtn" in k]

    # Exact PM-SR / Unf and Rec-SR / Unf ratios across all K in bf16 & FP8
    pmsr_peaks: dict[str, Any] = {}
    for tag in CL4_MODELS:
        o = json.loads((ISOLATION_DIR / f"{tag}.json").read_text(encoding="utf-8"))
        m1 = json.loads((STRESS_LATENCY_DIR / f"{tag}.json").read_text(encoding="utf-8"))
        wl = json.loads((WEIGHT_LAWS_DIR / f"{tag}.json").read_text(encoding="utf-8"))

        p1a = o["pillar_1a_long_horizon"]["regimes"]
        pm_bf = m1["pillar_c1_fp8_and_master"]["bf16_persistent_master_k500"]
        fp8 = m1["pillar_c1_fp8_and_master"]["fp8_continual_k100"]
        a32 = wl["fp8_k100_ef_and_actfp32"]["act_fp32_at_k100"]

        bf_pm = {str(k): round(pm_bf[str(k)]["mmlu_kl_vocab_vs_base"] / p1a["unfolded_fp32_bank"][str(k)]["mmlu_kl_vocab_vs_base"], 4) for k in (1, 10, 50, 100, 250, 500)}
        bf_sr = {str(k): round(p1a["folded_bf16_faircast_sr"][str(k)]["mmlu_kl_vocab_vs_base"] / p1a["unfolded_fp32_bank"][str(k)]["mmlu_kl_vocab_vs_base"], 4) for k in (1, 10, 50, 100, 250, 500)}
        fp8_pm = {str(k): round(fp8["fp8_persistent_master_sr"][str(k)]["mmlu_kl_vocab_vs_fp8_base"] / fp8["fp8_unfolded_fp32_bank"][str(k)]["mmlu_kl_vocab_vs_fp8_base"], 4) for k in (1, 10, 50, 100)}
        fp8_sr = {str(k): round(fp8["fp8_recursive_sr"][str(k)]["mmlu_kl_vocab_vs_fp8_base"] / fp8["fp8_unfolded_fp32_bank"][str(k)]["mmlu_kl_vocab_vs_fp8_base"], 4) for k in (1, 10, 50, 100)}

        bf_pm_peak_k = max(bf_pm, key=lambda k: bf_pm[k])
        fp8_pm_peak_k = max(fp8_pm, key=lambda k: fp8_pm[k])
        pmsr_peaks[tag] = {
            "bf16_act_bf16_pm_sr_over_unf_by_K": bf_pm,
            "bf16_act_bf16_pm_sr_peak": {"K": int(bf_pm_peak_k), "ratio": bf_pm[bf_pm_peak_k]},
            "bf16_act_bf16_pm_sr_at_K500": bf_pm["500"],
            "bf16_act_bf16_rec_sr_over_unf_by_K": bf_sr,
            "fp8_act_bf16_pm_sr_over_unf_by_K": fp8_pm,
            "fp8_act_bf16_pm_sr_peak": {"K": int(fp8_pm_peak_k), "ratio": fp8_pm[fp8_pm_peak_k]},
            "fp8_act_bf16_pm_sr_at_K100": fp8_pm["100"],
            "fp8_act_bf16_rec_sr_over_unf_by_K": fp8_sr,
            "fp8_act_fp32_at_K100": {
                "pm_sr_over_unf": round(a32["fp8_persistent_master_sr"]["mmlu_kl_vocab_vs_fp8_base"] / a32["fp8_unfolded_fp32_bank"]["mmlu_kl_vocab_vs_fp8_base"], 4),
                "rec_sr_over_unf": round(a32["fp8_recursive_sr"]["mmlu_kl_vocab_vs_fp8_base"] / a32["fp8_unfolded_fp32_bank"]["mmlu_kl_vocab_vs_fp8_base"], 4),
            },
        }

    return {
        "cl4_paired_ttests_kfac_vs_all_baselines": ttests,
        "cl4_pvalue_summary": {
            "bf16_all_baselines_min_p": round(min(p_all_bf16), 5),
            "bf16_all_baselines_max_p": round(max(p_all_bf16), 5),
            "bf16_min_p_detail": "qwen7b bf16_task_boundary_rtn (p=0.0571, K-FAC +0.889 pp); active non-RTN min is qwen7b bf16_persistent_master_faircast_sr (p=0.0732, K-FAC -0.389 pp)",
            "fp8_active_non_rtn_min_p": round(min(p_all_fp8_active), 5),
            "fp8_active_non_rtn_max_p": round(max(p_all_fp8_active), 5),
            "fp8_active_min_p_detail": "qwen35_9b fp8_persistent_master_ef (p=0.0954, K-FAC -1.000 pp)",
            "all_active_non_rtn_both_tracks_min_p": round(min(p_all_active), 5),
            "all_active_non_rtn_both_tracks_max_p": round(max(p_all_active), 5),
            "fp8_vs_rtn_p_range": [round(min(p_all_fp8_rtn), 5), round(max(p_all_fp8_rtn), 5)],
        },
        "pmsr_over_unf_peaks_across_all_K": pmsr_peaks,
    }


def audit_v_sha256_manifest() -> dict[str, Any]:
    """SHA-256 digests (8-char and 64-char) across saved GPU result JSONs and calibration caches."""
    groups: dict[str, list[Path]] = {
        "isolation_and_dolly": [ISOLATION_DIR / f"{t}.json" for t in CL4_MODELS],
        "stress_and_latency": [STRESS_LATENCY_DIR / f"{t}.json" for t in CL4_MODELS],
        "continual_dolly": [DOLLY_DIR / f"{t}.json" for t in CL4_MODELS],
        "continual_cl4": [
            *(CL4_DIR / f"{t}.json" for t in CL4_MODELS),
            *(CL4_DIR / f"{t}_fp8_svd_pmrtn.json" for t in CL4_MODELS),
            CL4_DIR / "qwen35_9b_seed44_parity.json",
        ],
        "weight_laws": [
            WEIGHT_LAWS_DIR / "qwen7b.json",
            WEIGHT_LAWS_DIR / "llama8b.json",
            WEIGHT_LAWS_DIR / "qwen35_9b.json",
            WEIGHT_LAWS_DIR / "ministral3_8b.json",
        ],
        "fp8_exports": [FP8_EXPORTS_DIR / f"{t}.json" for t in CL4_MODELS],
        "calib_caches": [CALIB_DIR / f"calib_cache_{t}_T3.0.pt" for t in ALL_FOUR_MODELS],
    }

    manifest: dict[str, Any] = {}
    for gname, paths in groups.items():
        entries = []
        for p in paths:
            if not p.exists():
                if gname == "calib_caches":
                    entries.append({
                        "filename": p.name,
                        "path": str(p),
                        "status": "not_present",
                    })
                    continue
            assert p.exists(), f"Missing artifact: {p}"
            sha = sha256_file_full(p)
            rec: dict[str, Any] = {
                "filename": p.name,
                "path": str(p),
                "bytes": int(p.stat().st_size),
                "sha256_8": sha[:8],
                "sha256_full": sha,
            }
            if p.suffix == ".json":
                d = json.loads(p.read_text(encoding="utf-8"))
                if "code_sha256" in d:
                    rec["code_sha256_8"] = str(d["code_sha256"])[:8]
                    rec["code_sha256_full"] = str(d["code_sha256"])
            entries.append(rec)
        manifest[gname] = entries
    return manifest


def audit_vi_code_sha_and_base_shift() -> dict[str, Any]:
    """Verify code_sha256 consistency across cohorts, Qwen3.5-9B base_fp8_cl4 shift, and unified-base Fig 4(b) Delta ACC."""
    from experiments.common_utils import compute_repo_code_sha256

    def _code_sha(p: Path) -> dict[str, str]:
        cs = str(json.loads(p.read_text(encoding="utf-8")).get("code_sha256", "missing"))
        return {"sha8": cs[:8], "sha_full": cs}

    cur_code_sha = compute_repo_code_sha256()
    code_hashes: dict[str, Any] = {
        "isolation_and_dolly": _code_sha(ISOLATION_DIR / "qwen7b.json"),
        "stress_and_latency": _code_sha(STRESS_LATENCY_DIR / "qwen7b.json"),
        "continual_dolly": _code_sha(DOLLY_DIR / "qwen7b.json"),
        "continual_cl4": _code_sha(CL4_DIR / "qwen7b.json"),
        "weight_laws": _code_sha(WEIGHT_LAWS_DIR / "qwen7b.json"),
        "correlated_rounding": {"sha8": cur_code_sha[:8], "sha_full": cur_code_sha},
    }

    # Verify all 3 models share identical code_sha256 within each cohort
    for tag in CL4_MODELS:
        assert _code_sha(ISOLATION_DIR / f"{tag}.json") == code_hashes["isolation_and_dolly"]
        assert _code_sha(STRESS_LATENCY_DIR / f"{tag}.json") == code_hashes["stress_and_latency"]
        assert _code_sha(DOLLY_DIR / f"{tag}.json") == code_hashes["continual_dolly"]
        assert _code_sha(CL4_DIR / f"{tag}.json") == code_hashes["continual_cl4"]
        assert _code_sha(WEIGHT_LAWS_DIR / f"{tag}.json") == code_hashes["weight_laws"]
        assert _code_sha(CL4_DIR / f"{tag}_fp8_svd_pmrtn.json") == code_hashes["weight_laws"]
    assert _code_sha(WEIGHT_LAWS_DIR / "ministral3_8b.json") == code_hashes["weight_laws"]
    assert _code_sha(CL4_DIR / "qwen35_9b_seed44_parity.json") == code_hashes["weight_laws"]

    # Base FP8 CL4 shift across all 3 models + exact Qwen3.5-9B shift (84.1668% vs 84.0000%)
    base_shift: dict[str, Any] = {}
    unified_fig4b: dict[str, Any] = {}
    fp8_regimes = (
        "fp8_recursive_step_rtn",
        "fp8_recursive_step_sr",
        "fp8_task_boundary_rtn",
        "fp8_task_boundary_sr",
        "fp8_persistent_master_ef",
        "fp8_persistent_master_sr",
        "fp8_unfolded_fp32_fixed_r16_svd",
        "fp8_unfolded_fp32_fixed_r16_kfac",
    )

    for tag in CL4_MODELS:
        c3, mruns = _load_merged_cl4(tag)
        wl_main = json.loads((WEIGHT_LAWS_DIR / f"{tag}.json").read_text(encoding="utf-8"))["fp8_cl4_svd_ef"]
        b_cl4_main = float(np.mean([c3["base_fp8_cl4"][tk]["acc"] for tk in CL4_TASKS])) * 100.0
        b_weight_laws = float(np.mean([wl_main["base_fp8_cl4"][tk]["acc"] for tk in CL4_TASKS])) * 100.0
        base_shift[tag] = {
            "continual_cl4_base_fp8_acc_pct": round(b_cl4_main, 4),
            "weight_laws_base_fp8_acc_pct": round(b_weight_laws, 4),
            "shift_cl4_minus_weight_laws_pp": round(b_cl4_main - b_weight_laws, 4),
            "continual_cl4_per_task_acc_pct": {tk: round(c3["base_fp8_cl4"][tk]["acc"] * 100.0, 4) for tk in CL4_TASKS},
            "weight_laws_per_task_acc_pct": {tk: round(wl_main["base_fp8_cl4"][tk]["acc"] * 100.0, 4) for tk in CL4_TASKS},
            "continual_cl4_base_fp8_mmlu_pct": round(c3["base_fp8_mmlu_acc"] * 100.0, 2),
            "weight_laws_base_fp8_mmlu_pct": round(wl_main["base_fp8_mmlu_acc"] * 100.0, 2),
            "continual_cl4_base_fp8_wt2_ppl": c3["base_fp8_wt2_ppl"],
            "weight_laws_base_fp8_wt2_ppl": wl_main["base_fp8_wt2_ppl"],
        }

        fig4b_model: dict[str, Any] = {}
        for rk in fp8_regimes:
            raw_accs = [mruns[s][rk]["final_avg_acc"] * 100.0 for s in CL4_SEEDS]
            stored_deltas = [mruns[s][rk]["final_avg_acc_delta_vs_track_base"] * 100.0 for s in CL4_SEEDS]
            mean_acc = float(np.mean(raw_accs))
            std_acc = float(np.std(raw_accs, ddof=1))
            fig4b_model[rk] = {
                "source_cohort": "weight_laws (833d3303)" if rk in ("fp8_persistent_master_ef", "fp8_unfolded_fp32_fixed_r16_svd") else "continual_cl4 (1e220772)",
                "per_seed_acc_pct": [round(x, 4) for x in raw_accs],
                "mean_acc_pct": round(mean_acc, 4),
                "std_ddof1_pp": round(std_acc, 4),
                "stored_per_file_delta_acc_pp": round(float(np.mean(stored_deltas)), 4),
                "unified_delta_vs_continual_cl4_base_pp": round(mean_acc - b_cl4_main, 4),
                "unified_delta_vs_weight_laws_base_pp": round(mean_acc - b_weight_laws, 4),
                "fig4b_stored_minus_unified_cl4_bias_pp": round(float(np.mean(stored_deltas)) - (mean_acc - b_cl4_main), 4),
            }
        unified_fig4b[tag] = fig4b_model

    # Seed-44 parity check
    f_svd_pmrtn = json.loads((CL4_DIR / "qwen35_9b_fp8_svd_pmrtn.json").read_text(encoding="utf-8"))["fp8_cl4_svd_ef"]["runs"]["44"]["fp8_unfolded_fp32_fixed_r16_svd"]
    f_parity = json.loads((CL4_DIR / "qwen35_9b_seed44_parity.json").read_text(encoding="utf-8"))["fp8_cl4_svd_ef"]["runs"]["44"]["fp8_unfolded_fp32_fixed_r16_svd"]

    return {
        "code_sha256_by_cohort": code_hashes,
        "cl4_144_runs_breakdown": {
            "continual_cl4_runs": 126,
            "weight_laws_unique_runs": 18,
            "seed44_parity_extra_record": 1,
            "identical_code_sha256_across_144_runs": False,
            "reason": "126 runs in continual_cl4 have code_sha256=1e220772, while 18 runs (+1 identical seed-44 fp8_svd parity record) in the weight-law cohort have code_sha256=833d3303.",
        },
        "base_fp8_cl4_shift_by_model": base_shift,
        "qwen35_9b_seed44_parity_fp8_svd_audit": {
            "fp8_svd_pmrtn_record": {k: f_svd_pmrtn[k] for k in ("final_avg_acc", "backward_transfer_bwt", "mmlu_acc", "wikitext2_ppl", "elapsed_sec")},
            "seed44_parity_record": {k: f_parity[k] for k in ("final_avg_acc", "backward_transfer_bwt", "mmlu_acc", "wikitext2_ppl", "elapsed_sec")},
            "metrics_bit_identical": (
                f_svd_pmrtn["final_avg_acc"] == f_parity["final_avg_acc"]
                and f_svd_pmrtn["backward_transfer_bwt"] == f_parity["backward_transfer_bwt"]
                and f_svd_pmrtn["mmlu_acc"] == f_parity["mmlu_acc"]
                and f_svd_pmrtn["wikitext2_ppl"] == f_parity["wikitext2_ppl"]
            ),
        },
        "figure4b_unified_base_delta_acc": unified_fig4b,
    }


def update_single_sha256sums_entry(out_dir: Path, target_rel: str, sha_full: str) -> None:
    """Update target_rel in out_dir/SHA256SUMS.txt without modifying other entries."""
    sums_path = out_dir / "SHA256SUMS.txt"
    lines: dict[str, str] = {}
    if sums_path.exists():
        for raw in sums_path.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split(None, 1)
            if len(parts) == 2:
                lines[parts[1].strip()] = parts[0].strip()
    lines[target_rel] = sha_full
    content = "\n".join(f"{lines[k]}  {k}" for k in sorted(lines.keys())) + "\n"
    tmp = sums_path.with_suffix(".txt.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    tmp.replace(sums_path)


def main() -> None:
    global RESULTS_DIR, CALIB_DIR, ISOLATION_DIR, STRESS_LATENCY_DIR, DOLLY_DIR, CL4_DIR, WEIGHT_LAWS_DIR, CORRELATED_DIR, FP8_EXPORTS_DIR

    ap = argparse.ArgumentParser(
        description="CPU unbiased block-correlated rounding (GSW and greedy coupling) and cross-artifact consistency suite."
    )
    ap.add_argument(
        "--results-dir",
        type=str,
        default=str(REPO_ROOT / "results"),
        help="Root directory containing the 7 result subdirectories.",
    )
    ap.add_argument(
        "--calib-dir",
        type=str,
        default="",
        help="Directory containing calibration cache .pt files (defaults to <results-dir>/calib_cache).",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="",
        help="Output JSON path (defaults to <results-dir>/correlated_rounding/block_correlated_quantizers.json).",
    )
    args = ap.parse_args()

    RESULTS_DIR = Path(args.results_dir)
    CALIB_DIR = Path(args.calib_dir) if args.calib_dir else (RESULTS_DIR / "calib_cache")
    ISOLATION_DIR = RESULTS_DIR / "isolation_and_dolly"
    STRESS_LATENCY_DIR = RESULTS_DIR / "stress_and_latency"
    DOLLY_DIR = RESULTS_DIR / "continual_dolly"
    CL4_DIR = RESULTS_DIR / "continual_cl4"
    WEIGHT_LAWS_DIR = RESULTS_DIR / "weight_laws"
    CORRELATED_DIR = RESULTS_DIR / "correlated_rounding"
    FP8_EXPORTS_DIR = RESULTS_DIR / "fp8_exports"
    out_path = Path(args.out) if args.out else (CORRELATED_DIR / "block_correlated_quantizers.json")

    from experiments.common_utils import atomic_write_json, compute_repo_code_sha256

    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    corr_res = run_correlated_rounding(k0=128, n_layers_per_model=12, n_rows=64, tau=15.0, greedy_M=200)
    print("[AUDIT] Running cross-artifact verification checks...", flush=True)
    audits = {
        "i_captured_input_energy_nystrom_vs_exact_gram": audit_i_captured_input_energy(k0=128),
        "ii_surviving_fraction_1_minus_p_zero": audit_ii_surviving_fraction(),
        "iii_vram_accounting_dual_denominators": audit_iii_vram_dual_denominators(),
        "iv_cl4_paired_ttests_and_pmsr_peaks": audit_iv_ttests_and_pmsr_peaks(),
        "v_artifact_sha256_manifest": audit_v_sha256_manifest(),
        "vi_code_sha256_and_qwen35_base_fp8_shift": audit_vi_code_sha_and_base_shift(),
    }

    payload = {
        "schema_version": "precision_trap_block_correlated_v1",
        "code_sha256": compute_repo_code_sha256(),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "correlated_rounding": corr_res,
        "raw_disk_audits": audits,
    }
    out_sha = atomic_write_json(out_path, payload)
    results_root = RESULTS_DIR.resolve()
    out_resolved = out_path.resolve()
    try:
        target_rel = out_resolved.relative_to(results_root).as_posix()
        manifest_dir = RESULTS_DIR
    except ValueError:
        manifest_dir = out_path.parent
        target_rel = out_path.name
    update_single_sha256sums_entry(manifest_dir, target_rel, out_sha)
    print(f"[DONE] Wrote {out_path} ({out_path.stat().st_size:,} B, SHA-256={out_sha}) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
