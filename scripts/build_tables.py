#!/usr/bin/env python3
"""Generate the 12 data-driven LaTeX tables for The Precision Trap from results/*.json.

Each table is formatted at \\footnotesize (8.0 pt) without \\resizebox scaling.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(os.environ.get("PRECISION_TRAP_RESULTS_DIR", str(REPO_ROOT / "results")))

TABLES_DIR = Path(os.environ.get("PRECISION_TRAP_TABLES_DIR", str(REPO_ROOT / "generated" / "tables")))
TABLES_DIR.mkdir(parents=True, exist_ok=True)

ISOLATION_DIR = RESULTS_DIR / "isolation_and_dolly"
STRESS_LATENCY_DIR = RESULTS_DIR / "stress_and_latency"
DOLLY_DIR = RESULTS_DIR / "continual_dolly"
CL4_DIR = RESULTS_DIR / "continual_cl4"
WEIGHT_LAWS_DIR = RESULTS_DIR / "weight_laws"
FP8_EXPORTS_DIR = RESULTS_DIR / "fp8_exports"

MODELS = [
    ("qwen7b", "Qwen2.5-7B"),
    ("llama8b", "Llama-3.1-8B"),
    ("qwen35_9b", "Qwen3.5-9B"),
]
LAW2_MODELS = [
    ("qwen35_9b", "Qwen3.5-9B"),
    ("ministral3_8b", "Ministral-3-8B"),
    ("llama8b", r"Llama-3.1-8B$^\dagger$"),
    ("qwen7b", "Qwen2.5-7B"),
]

TARGET_LINEAR_BF16_MIB = {
    "qwen7b": 12446.0,
    "llama8b": 13312.0,
    "qwen35_9b": 13184.0,
}

TOTAL_PARAMS_BF16_MIB = {
    "qwen7b": 14526,
    "llama8b": 15317,
    "qwen35_9b": 17948,
}


def _fmt_sci(val: float, digits: int = 1) -> str:
    s = f"{val:.{digits}e}"
    mant, exp_s = s.split("e")
    exp_i = int(exp_s)
    return f"${mant}{{\\times}}10^{{{exp_i}}}$"


def _fmt_sci_bold(val: float, digits: int = 2) -> str:
    s = f"{val:.{digits}e}"
    mant, exp_s = s.split("e")
    exp_i = int(exp_s)
    return f"$\\mathbf{{{mant}{{\\times}}10^{{{exp_i}}}}}$"


def _fmt_u0_mean(val: float, bold: bool = False) -> str:
    """Format 3-model arithmetic mean U_0 leak compactly (decimal if >=1, sci if <1)."""
    if val >= 1.0:
        return f"$\\mathbf{{{val:.2f}}}$" if bold else f"{val:.2f}"
    return _fmt_sci_bold(val, 2) if bold else _fmt_sci(val, 2)


def _fmt_sci_range(lo: float, hi: float) -> str:
    """Format a compact range of positive numbers in scientific notation."""
    elo = int(np.floor(np.log10(lo)))
    ehi = int(np.floor(np.log10(hi)))
    if elo == ehi:
        mlo = lo / (10.0 ** elo)
        mhi = hi / (10.0 ** ehi)
        return f"${mlo:.1f}\\text{{--}}{mhi:.1f}{{\\times}}10^{{{elo}}}$"
    return f"{_fmt_sci(lo, 1)}--{_fmt_sci(hi, 1)}"


def _fmt_sci_range_bold(lo: float, hi: float) -> str:
    """Format a bold scientific-notation range."""
    elo = int(np.floor(np.log10(lo)))
    ehi = int(np.floor(np.log10(hi)))
    if elo == ehi:
        mlo = lo / (10.0 ** elo)
        mhi = hi / (10.0 ** ehi)
        return f"$\\mathbf{{{mlo:.1f}\\text{{--}}{mhi:.1f}{{\\times}}10^{{{elo}}}}}$"
    s_lo = f"{lo:.1e}".split("e")
    s_hi = f"{hi:.1e}".split("e")
    return (
        f"$\\mathbf{{{s_lo[0]}{{\\times}}10^{{{int(s_lo[1])}}}}}$--"
        f"$\\mathbf{{{s_hi[0]}{{\\times}}10^{{{int(s_hi[1])}}}}}$"
    )


def _fmt_signed(val: float, fmt: str) -> str:
    s = format(val, fmt)
    return s.replace("-", "$-$") if s.startswith("-") else s


def _load_merged_cl4(tag: str) -> dict:
    c = json.loads((CL4_DIR / f"{tag}.json").read_text(encoding="utf-8"))
    c3 = c["pillar_c3_cl4_multiseed"]
    merged_runs = {s: dict(c3["runs"][s]) for s in ("42", "43", "44")}
    for fp in (
        WEIGHT_LAWS_DIR / f"{tag}.json",
        CL4_DIR / f"{tag}_fp8_svd_pmrtn.json",
        CL4_DIR / f"{tag}_seed44_parity.json",
    ):
        if not fp.exists():
            continue
        dd = json.loads(fp.read_text(encoding="utf-8")).get("fp8_cl4_svd_ef", {}).get("runs", {})
        for s, rdict in dd.items():
            for rk, rv in rdict.items():
                if rk not in merged_runs[s]:
                    merged_runs[s][rk] = rv
    return {
        "base_bf16_cl4": c3["base_bf16_cl4"],
        "base_fp8_cl4": c3["base_fp8_cl4"],
        "runs": merged_runs,
    }


def _load_all_data() -> dict:
    opt1 = {t: json.loads((ISOLATION_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in MODELS}
    cmain = {t: json.loads((STRESS_LATENCY_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in MODELS}
    c3 = {t: json.loads((DOLLY_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in MODELS}
    p2 = {t: json.loads((WEIGHT_LAWS_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in MODELS}
    cl4 = {t: _load_merged_cl4(t) for t, _ in MODELS}
    colab = {t: json.loads((FP8_EXPORTS_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in MODELS}
    return {
        "opt1": opt1,
        "cmain": cmain,
        "c3": c3,
        "p2": p2,
        "cl4": cl4,
        "colab": colab,
    }


def build_table_paradigm_taxonomy(data: dict) -> None:
    """Table 1 (Sec. 2): Single-column paradigm taxonomy."""
    vram_r16_tgt = [
        100.0 * data["cmain"][t]["pillar_c4_compiled_latency"]["configs"]["minimal_static_r16"]["adapter_vram_mb"] / TARGET_LINEAR_BF16_MIB[t]
        for t, _ in MODELS
    ]
    vram_avg = float(np.mean(vram_r16_tgt))

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\caption{\textbf{Only an unfolded fp32 bank avoids update erasure and $U_0$ leakage at $O(1)$ memory.} Percentages report extra serving VRAM over adapted bf16 linear weights.}",
        r"\label{tab:paradigm_taxonomy}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}lccl@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Paradigm}} & \textbf{No} & \textbf{No} & \textbf{Extra VRAM /} \\",
        r" & \textbf{Erasure} & \textbf{Leakage} & \textbf{Mechanism} \\",
        r"\midrule",
        r"Per-step RTN & $\times$ & $\times$ & 0\%; erasure, tail leak \\",
        r"Per-step SR & \checkmark & $\times$ & 0\%; variance blowup \\",
        r"Task-boundary RTN & bf16 only & $\times$ & 0\%; FP8 stalls \\",
        r"PM-RTN & $\times$ & $\times$ & 0\%; rounding dead zone \\",
        r"PM-SR / EF / Dither & \checkmark & $\times$ & 0\%; export / grid noise \\",
        r"Unbounded LoRA & \checkmark & \checkmark & $O(T{\cdot}r)$; linear growth \\",
        f"\\rowcolor{{unfoldtint}}Unfolded $r{{=}}16$ SVD & \\checkmark & \\checkmark & {vram_avg:.1f}\\%; $O(1)$ fp32 bank \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    out = TABLES_DIR / "tab_paradigm_taxonomy.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {out}")


def build_table_weight_law() -> None:
    """Table 6 (Appendix B.2): 858-layer erasure and spectral-floor summary table."""
    mae_frexp, mae_fp8 = [], []
    body_rows = []
    for tag, lbl in LAW2_MODELS:
        fp = WEIGHT_LAWS_DIR / f"{tag}.json"
        d = json.loads(fp.read_text(encoding="utf-8"))
        al = d["all_layers_law2"]
        n_lay = int(al["n_layers_swept"])
        fr = al["frexp_all_layers"]
        ocp = al["ocp_e4m3_e8m0_all_layers"]
        eq4 = al["real_weight_block_correlated_eq4"]["by_block_size"]
        bf_all = fr["summary"]["bc_fits"]["p_le_14"]
        obf = ocp["summary"]["bc_fits"]["ocp_e4m3_e8m0"]
        sl = fr["summary"]["sr_slopes"]["tau_ge_5"]
        mae_frexp.append(float(bf_all["mae_exact_bc_pp"]))
        mae_fp8.append(float(obf["mae_exact_bc_pp"]))
        r_bf16_50 = [r for r in fr["records"] if r["p"] == 7 and abs(r["tau7_target"] - 50.0) < 0.1][0]
        r_ocp_max = max(ocp["records"], key=lambda r: r["tau_p"])
        unf = r_bf16_50["unfolded_drift_over_orth"]
        exp_u = f"{unf:.1e}".replace("e-0", "{\\times}10^{-").replace("e-", "{\\times}10^{-") + "}"
        body_rows.append(
            f"{lbl} ({n_lay}) & "
            f"{bf_all['r2_exact_bc']:.4f} & "
            f"{obf['r2_exact_bc']:.4f} & "
            f"{sl['slope']:.3f} & "
            f"{r_bf16_50['sr_D_raw']:.1f}$\\times$ & "
            f"{r_ocp_max['sr_D_raw']:.0f}$\\times$ & "
            f"${exp_u}$ & "
            f"{eq4['16']['real_w_eq4_over_indep_sr']*100:.1f}\\% & "
            f"{eq4['32']['real_w_eq4_over_indep_sr']*100:.1f}\\% & "
            f"{eq4['64']['real_w_eq4_over_indep_sr']*100:.1f}\\% \\\\"
        )

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{1.14}",
        r"\caption{\textbf{Across 858 real LLM layers, RTN erasure obeys Proposition~\ref{prop:bc} ($R^2{\ge}0.9906$) and block rounding enforces positive spectral floors.} Left columns report Benford--Cauchy $R^2$ on idealized unbounded-exponent grids ($p{\le}14$, via \texttt{frexp} mantissa extraction) and per-row E8M0 FP8-E4M3. Center columns report the PM-SR log--log slope, normalized leakage $D_{\mathrm{raw}}$ (Eq.~\ref{eq:draw}) in bf16 ($\tau_7{=}50$) and FP8 ($\tau_3{\approx}799$), and unfolded fp32 output ratio. Right columns list Theorem~\ref{thm:block_floor} (Eq.~\eqref{eq:block_lb}) floors by block width $B_{\mathrm{corr}}$ (bf16 ULPs, $\tau_7{=}15$; all drop below $0.01\%$ [$0.0\%$] at $B_{\mathrm{corr}}{=}k_0{=}128$).}",
        r"\label{tab:weight_law}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{@{}lccccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{\textbf{RTN Erasure $R^2$}} & \multicolumn{4}{c}{\textbf{Null-Space Leakage ($U_0, k_0{=}128$)}} & \multicolumn{3}{c}{\textbf{Eq.~\eqref{eq:block_lb} Floor (\% SR)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(l){8-10}",
        r"\textbf{Model (Layers)} & \textbf{$p{\le}14$} & \textbf{FP8} & \textbf{Slope} & \textbf{bf16 $D_{\mathrm{raw}}$} & \textbf{FP8 $D_{\mathrm{raw}}$} & \textbf{Unfolded} & \textbf{$B_{\mathrm{corr}}{=}16$} & \textbf{$B_{\mathrm{corr}}{=}32$} & \textbf{$B_{\mathrm{corr}}{=}64$} \\",
        r"\midrule",
    ]
    lines.extend(body_rows)
    lines.extend([
        r"\midrule",
        r"Isotropic Mar\v{c}enko--Pastur & --- & --- & 1.000 & --- & --- & $0$ & 41.8\% & 25.0\% & 8.6\% \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{0.6mm}",
        r"\begin{flushleft}",
        r"\fontsize{8.4}{9.8}\selectfont",
        (
            f"$^\\dagger$Ungated mirror \\texttt{{NousResearch/Meta-Llama-3.1-8B-Instruct}}. "
            f"Ministral-3-8B uses \\texttt{{<bos>}}-anchored calibration (WikiText-2 perplexity 7.97, MMLU 73.3\\%). "
            f"Benford--Cauchy MAE spans {min(mae_frexp):.2f}--{max(mae_frexp):.2f}\\,pp ($p{{\\le}}14$) and {min(mae_fp8):.2f}--{max(mae_fp8):.2f}\\,pp (FP8); all PM-SR slope fits have $R^2{{=}}0.998$. "
            f"Unfolded fp32 reports $\\sum_\\ell\\|\\mathrm{{fl}}_7(B_\\ell A_\\ell X_{{U_0,\\ell}})\\|_F^2 / \\sum_\\ell\\|\\mathrm{{fl}}_7(B_\\ell A_\\ell X_{{\\perp,\\ell}})\\|_F^2$ (max $9.15{{\\times}}10^{{-14}}$; Appendix~\\ref{{app:sha256}})."
        ),
        r"\end{flushleft}",
        r"\end{table}",
    ])
    out = TABLES_DIR / "tab_weight_law.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {out}")


def build_table_main_continual_summary(data: dict) -> None:
    """Table 2 (Sec. 5): Main continual-adaptation summary with 3-model arithmetic means."""
    opt1, cmain, c3, cl4 = data["opt1"], data["cmain"], data["c3"], data["cl4"]
    seeds = ("42", "43", "44")
    tasks = ("arc_challenge", "boolq", "sst2", "ag_news")

    ref_dnll = {
        t: opt1[t]["pillar_1b_learned_continual"]["regimes"]["unfolded_fp32_bank"]["checkpoints"]["8"]["seen_tasks_val_nll_delta_vs_base"]
        for t, _ in MODELS
    }
    base_fp8_accs = [float(np.mean([cl4[t]["base_fp8_cl4"][tk]["acc"] * 100.0 for tk in tasks])) for t, _ in MODELS]
    base_fp8_mean = float(np.mean(base_fp8_accs))

    vram_r16_bf16 = [
        100.0 * cmain[t]["pillar_c4_compiled_latency"]["configs"]["minimal_static_r16"]["adapter_vram_mb"] / TARGET_LINEAR_BF16_MIB[t]
        for t, _ in MODELS
    ]
    vram_r16_mean = float(np.mean(vram_r16_bf16))
    vram_r16_fp8_mean = 2.0 * vram_r16_mean
    vram_r128_bf16 = [8.0 * v for v in vram_r16_bf16]
    vram_r128_mean = float(np.mean(vram_r128_bf16))

    # K-FAC ablation stats for 2-sentence footnote (dynamically verified across all 6 tracks)
    kfac_cl4_fp8 = float(np.mean([
        np.mean([cl4[t]["runs"][s]["fp8_unfolded_fp32_fixed_r16_kfac"]["final_avg_acc"] * 100.0 for s in seeds])
        for t, _ in MODELS
    ]))
    kfac_6track_diffs = []
    for t, _ in MODELS:
        for kk, ks in [
            ("bf16_unfolded_fp32_fixed_r16_kfac", "bf16_unfolded_fp32_fixed_r16_svd"),
            ("fp8_unfolded_fp32_fixed_r16_kfac", "fp8_unfolded_fp32_fixed_r16_svd"),
        ]:
            ak = float(np.mean([cl4[t]["runs"][s][kk]["final_avg_acc"] * 100.0 for s in seeds]))
            asvd = float(np.mean([cl4[t]["runs"][s][ks]["final_avg_acc"] * 100.0 for s in seeds]))
            kfac_6track_diffs.append(ak - asvd)
    kfac_6track_mean = float(np.mean(kfac_6track_diffs))

    row_specs = [
        ("Per-step RTN", "folded_bf16_rtn", "opt1", "fp8_recursive_step_rtn", "0 / 0\\%", False),
        ("Per-step SR", "folded_bf16_faircast_sr", "opt1", "fp8_recursive_step_sr", "0 / 0\\%", False),
        ("Task-boundary RTN", "task_boundary_fold_bf16_rtn", "c3", "fp8_task_boundary_rtn", "0 / 0\\%", False),
        ("Task-boundary SR", "task_boundary_fold_bf16_sr", "opt1", "fp8_task_boundary_sr", "0 / 0\\%", False),
        ("PM-RTN (FP8)", None, None, "fp8_persistent_master_ef", "400 / 0\\%", False),
        ("PM-SR (Fair Cast)", "persistent_master_bf16_faircast_sr", "c3", "fp8_persistent_master_sr", "200--400 / 0\\%", False),
        ("Unfolded Full ($r{=}128$)", "unfolded_fp32_bank", "opt1", None, f"{vram_r128_mean:.1f} / {vram_r128_mean:.1f}\\%", False),
        ("Unfolded $r{=}16$ SVD (ours)", "unfolded_fp32_fixed_r16_svd", "c3", "fp8_unfolded_fp32_fixed_r16_svd", f"{vram_r16_mean:.1f}--{vram_r16_fp8_mean:.1f} / {vram_r16_mean:.1f}--{vram_r16_fp8_mean:.1f}\\%", True),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\caption{\textbf{An unfolded fp32 bank ($r{=}16$) matches the strongest persistent-master baselines in continual gain while cutting $U_0$ leakage by over $10^{12}\times$ without a master copy.} Dolly NLL Gain reports 3-model min--max ranges; all other metrics report 3-model means (per-model spreads in Appendix~\ref{app:continual_tables}; bold marks the lowest $U_0$ leakage among adapted models).}",
        r"\label{tab:main_continual_summary}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{Eight-Task Dolly-15k (bf16)}} & \multicolumn{3}{c}{\textbf{Four-Task CL4 (W8A16 FP8)}} & \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Regime} & \textbf{NLL Gain} & \textbf{$U_0$ Leak} & \textbf{$\KL^{4\text{w}}$} & \textbf{ACC} & \textbf{$U_0$ Leak} & \textbf{$\KL^{4\text{w}}$} & \textbf{VRAM (T/S)} \\",
        r" & \textbf{(\% of $r{=}128$, $\uparrow$)} & \textbf{(mean, $\downarrow$)} & \textbf{(MMLU, $\downarrow$)} & \textbf{(mean, $\Delta$\,pp, $\uparrow$)} & \textbf{(mean, $\downarrow$)} & \textbf{(MMLU, $\downarrow$)} & \textbf{(\% adapted, $\downarrow$)} \\",
        r"\midrule",
        f"Zero-shot FP8 base & --- & --- & --- & {base_fp8_mean:.2f}\\% (0.00) & $0$ & $0$ & 0 / 0\\% \\\\",
    ]

    for lbl, dk, dsrc, ck, vram_s, is_ours in row_specs:
        if dk is not None:
            d_rets, d_u0s, d_kl4s = [], [], []
            for t, _ in MODELS:
                rec = (opt1[t]["pillar_1b_learned_continual"]["regimes"][dk]["checkpoints"]["8"]
                       if dsrc == "opt1"
                       else c3[t]["pillar_c2_dolly_extension"]["regimes"][dk]["checkpoints"]["8"])
                d_rets.append(100.0 * rec["seen_tasks_val_nll_delta_vs_base"] / ref_dnll[t])
                d_u0s.append(rec["cum_probe_u0_leak_sq"])
                d_kl4s.append(rec["mmlu_kl_4way_vs_base"])
            d_gain_s = "100.0\\%" if abs(min(d_rets) - 100.0) < 1e-6 else f"{min(d_rets):.1f}--{max(d_rets):.1f}\\%"
            d_u0_s = _fmt_u0_mean(float(np.mean(d_u0s)), bold=is_ours)
            # Plain font on KL^4w since stalled RTN lowers raw KL via update erasure.
            d_kl4_s = f"{float(np.mean(d_kl4s)):.4f}"
        else:
            d_gain_s = "---"
            d_u0_s = "---"
            d_kl4_s = "---"

        if ck is not None:
            c_accs, c_u0s, c_kl4s = [], [], []
            for t, _ in MODELS:
                c_accs.append(float(np.mean([cl4[t]["runs"][s][ck]["final_avg_acc"] * 100.0 for s in seeds])))
                c_u0s.append(float(np.mean([cl4[t]["runs"][s][ck]["cum_probe_u0_leak_sq"] for s in seeds])))
                c_kl4s.append(float(np.mean([cl4[t]["runs"][s][ck]["mmlu_kl_4way_vs_track_base"] for s in seeds])))
            c_mean = float(np.mean(c_accs))
            c_delta = c_mean - base_fp8_mean
            c_acc_s = f"{c_mean:.2f}\\% ($+${c_delta:.2f})"
            c_u0_s = _fmt_u0_mean(float(np.mean(c_u0s)), bold=is_ours)
            # Plain font on KL^4w since stalled RTN lowers raw KL via update erasure.
            c_kl4_s = f"{float(np.mean(c_kl4s)):.4f}"
        else:
            c_acc_s = "---"
            c_u0_s = "---"
            c_kl4_s = "---"

        prefix = r"\rowcolor{unfoldtint}" if is_ours else ""
        lbl_s = f"\\textbf{{{lbl}}}" if is_ours else lbl
        lines.append(f"{prefix}{lbl_s} & {d_gain_s} & {d_u0_s} & {d_kl4_s} & {c_acc_s} & {c_u0_s} & {c_kl4_s} & {vram_s} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{0.6mm}",
        r"\begin{flushleft}",
        r"\fontsize{8.4}{9.8}\selectfont",
        (
            f"On Dolly-15k, \\textnormal{{Unfolded $r{{=}}16$ SVD}} has the lowest $\\KL^{{4\\text{{w}}}}$ among non-stalled methods; "
            f"on FP8 CL4, it beats all stochastic rules, whereas \\textnormal{{PM-RTN}} damps $\\KL^{{4\\text{{w}}}}$ at $400\\%$ host VRAM and stalls below half a ULP (Section~\\ref{{sec:isolation_fp8}}). "
            f"Unfolded $r{{=}}16$ adds $1.2\\%$ VRAM in bf16 ($2.4\\%$ in FP8), and K-FAC reaches ${kfac_cl4_fp8:.2f}\\%$ on FP8 CL4 "
            f"(${kfac_6track_mean:+.2f}$\\,pp across 6 model--precision pairs; Appendix~\\ref{{app:continual_tables}}, Appendix Table~\\ref{{tab:systems_latency}})."
        ),
        r"\end{flushleft}",
        r"\end{table*}",
    ])
    out = TABLES_DIR / "tab_main_continual_summary.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {out}")


def build_table_deployment_guide(data: dict) -> None:
    """Appendix D: Practical deployment guide."""
    opt1, cmain, c3, p2, cl4, colab = (
        data["opt1"], data["cmain"], data["c3"], data["p2"], data["cl4"], data["colab"]
    )
    seeds = ("42", "43", "44")
    pm_sr_d100 = [cmain[t]["pillar_c1_fp8_and_master"]["fp8_continual_k100"]["fp8_persistent_master_sr"]["100"]["weight_probe_D_raw"] for t, _ in MODELS]
    ef_k100_probe_d = [colab[t]["fp8_ef_cast_genuine"]["horizons"]["100"]["instantaneous_probe_set"]["D_raw"] for t, _ in MODELS]
    pmsr_below_ef_pct = [(1.0 - pm / ef) * 100.0 for ef, pm in zip(ef_k100_probe_d, pm_sr_d100)]

    ref_dnll = {t: opt1[t]["pillar_1b_learned_continual"]["regimes"]["unfolded_fp32_bank"]["checkpoints"]["8"]["seen_tasks_val_nll_delta_vs_base"] for t, _ in MODELS}
    dolly_tb_ret = [100.0 * (c3[t]["pillar_c2_dolly_extension"]["regimes"]["task_boundary_fold_bf16_rtn"]["checkpoints"]["8"]["seen_tasks_val_nll_delta_vs_base"] / ref_dnll[t]) for t, _ in MODELS]
    dolly_tb_leak = [c3[t]["pillar_c2_dolly_extension"]["regimes"]["task_boundary_fold_bf16_rtn"]["checkpoints"]["8"]["cum_probe_u0_leak_sq"] for t, _ in MODELS]
    dolly_tb_mmlu = [c3[t]["pillar_c2_dolly_extension"]["regimes"]["task_boundary_fold_bf16_rtn"]["checkpoints"]["8"]["mmlu_delta_acc_vs_base"] * 100.0 for t, _ in MODELS]
    dolly_step_loss = [100.0 * (1.0 - opt1[t]["pillar_1b_learned_continual"]["regimes"]["folded_bf16_rtn"]["checkpoints"]["8"]["seen_tasks_val_nll_delta_vs_base"] / ref_dnll[t]) for t, _ in MODELS]
    dolly_svd_ret = [100.0 * (c3[t]["pillar_c2_dolly_extension"]["regimes"]["unfolded_fp32_fixed_r16_svd"]["checkpoints"]["8"]["seen_tasks_val_nll_delta_vs_base"] / ref_dnll[t]) for t, _ in MODELS]
    dolly_kfac_ret = [100.0 * (c3[t]["pillar_c2_dolly_extension"]["regimes"]["unfolded_fp32_fixed_r16_kfac"]["checkpoints"]["8"]["seen_tasks_val_nll_delta_vs_base"] / ref_dnll[t]) for t, _ in MODELS]

    diffs = []
    for t, _ in MODELS:
        for kk, ks in [
            ("bf16_unfolded_fp32_fixed_r16_kfac", "bf16_unfolded_fp32_fixed_r16_svd"),
            ("fp8_unfolded_fp32_fixed_r16_kfac", "fp8_unfolded_fp32_fixed_r16_svd"),
        ]:
            ak = np.mean([cl4[t]["runs"][s][kk]["final_avg_acc"] * 100.0 for s in seeds])
            asvd = np.mean([cl4[t]["runs"][s][ks]["final_avg_acc"] * 100.0 for s in seeds])
            diffs.append(ak - asvd)
    kfac_mean_diff = float(np.mean(diffs))

    vram_r16_mib = [cmain[t]["pillar_c4_compiled_latency"]["configs"]["minimal_static_r16"]["adapter_vram_mb"] for t, _ in MODELS]
    vram_r16_tgt = [100.0 * cmain[t]["pillar_c4_compiled_latency"]["configs"]["minimal_static_r16"]["adapter_vram_mb"] / TARGET_LINEAR_BF16_MIB[t] for t, _ in MODELS]
    cmp_oh = [cmain[t]["pillar_c4_compiled_latency"]["configs"]["minimal_static_r16"]["l1_compiled_overhead_pct"] for t in ("qwen7b", "llama8b")]

    kl_unf = {t: p2[t]["fp8_k100_ef_and_actfp32"]["act_fp32_at_k100"]["fp8_unfolded_fp32_bank"]["mmlu_kl_vocab_vs_fp8_base"] for t, _ in MODELS}
    r_pmsr = [p2[t]["fp8_k100_ef_and_actfp32"]["act_fp32_at_k100"]["fp8_persistent_master_sr"]["mmlu_kl_vocab_vs_fp8_base"] / kl_unf[t] for t, _ in MODELS]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\caption{\textbf{A constant-memory unfolded fp32 bank with Euclidean PM-LoRA SVD eliminates grid erasure and protected-subspace leakage across bf16 and FP8 workloads.} Shaded rows mark unfolded defaults; VRAM shares are measured relative to adapted linear base weights, and bf16 latency overheads cover Qwen2.5-7B and Llama-3.1-8B (Table~\ref{tab:systems_latency}).}",
        r"\label{tab:deployment_guide}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{} >{\raggedright\arraybackslash}p{3.05cm} >{\raggedright\arraybackslash}p{3.25cm} >{\raggedright\arraybackslash}p{5.05cm} >{\raggedright\arraybackslash}p{4.95cm} @{}}",
        r"\toprule",
        r"\textbf{Deployment Scenario} & \textbf{Recommended Architecture} & \textbf{Mechanism / Why} & \textbf{VRAM / Latency / Retention} \\",
        r"\midrule",
        (
            r"bf16 episodic merge (large task deltas, few tasks) & "
            r"Task-boundary RTN (bf16; fp32 per-task sum, single fold) & "
            f"Full-task sums cross $\\frac{{1}}{{2}}\\ulp_{{\\mathrm{{bf16}}}}$ and retain {min(dolly_tb_ret):.1f}--{max(dolly_tb_ret):.1f}\\% of Dolly NLL gain. & "
            f"It adds 0\\% serving VRAM, yet incurs ${min(dolly_tb_leak):.3f}\\text{{--}}{max(dolly_tb_leak):.3f}$ $U_0$ leakage and ${max(dolly_tb_mmlu):.1f}$ to ${min(dolly_tb_mmlu):.1f}$\\,pp MMLU shift."
            r" \\"
        ),
        (
            r"\rowcolor{unfoldtint}"
            r"Multi-step bf16 adaptation or small steps ($\tau_7 \gg 1$) & "
            r"Unfolded $r{=}16$ SVD bank (PM-LoRA, fp32) & "
            f"This bank avoids Per-step RTN erasure ({min(dolly_step_loss):.1f}--{max(dolly_step_loss):.1f}\\% NLL loss) and Per-step SR drift ($D_{{\\mathrm{{raw}}}}{{=}}4.33\\text{{--}}4.82$). & "
            f"It uses {min(vram_r16_mib):.0f}--{max(vram_r16_mib):.0f}\\,MiB ({min(vram_r16_tgt):.2f}--{max(vram_r16_tgt):.2f}\\%) serving VRAM and adds $+{min(cmp_oh):.1f}\\text{{--}}{max(cmp_oh):.1f}\\%$ compiled $L{{=}}1$ latency at ${{\\sim}}10^{{-15}}$ $U_0$ leakage."
            r" \\"
        ),
        (
            r"\rowcolor{unfoldtint}"
            r"Simulated W8A16 FP8 adaptation (any horizon) & "
            r"Unfolded $r{=}16$ SVD bank (PM-LoRA, fp32) on $W_0^{\mathrm{fp8}}$ & "
            r"FP8 grid rules either stall (RTN 91--99.6\%, PM-RTN 76--80\% erased) or inject $9.7\text{--}121\times$ $\KL^{\mathrm{voc}}$. & "
            r"It uses 2.3--2.5\% FP8 serving VRAM with 0\% erasure, holds $U_0$ leakage near $10^{-15}$, and beats PM-SR on CL4."
            r" \\"
        ),
        (
            r"Zero serving adapter budget (trainer host allowed) & "
            r"PM-SR (Fair Cast; PM-RTN only if task offsets cross $\frac{1}{2}\ulp$) & "
            f"It prevents Per-step SR growth and PM-EF exponent-boundary oscillation ({min(pmsr_below_ef_pct):.1f}--{max(pmsr_below_ef_pct):.1f}\\% lower weight-probe $D_{{\\mathrm{{raw}}}}$). & "
            f"It uses 200\\% (bf16) or 400\\% (FP8) host VRAM and 0\\% serving VRAM, but inflates FP8 $\\KL^{{\\mathrm{{voc}}}}$ to ${min(r_pmsr):.1f}\\text{{--}}{max(r_pmsr):.1f}\\times$ baseline."
            r" \\"
        ),
        (
            r"\rowcolor{unfoldtint}"
            r"Capacity-constrained banks ($T \le r_{\mathrm{cap}}$ vs.\ $T \gg r_{\mathrm{cap}}$) & "
            r"Unfolded fp32 bank ($r_{\mathrm{cap}}{=}16$; widen $r_{\mathrm{cap}}$ for $T \gg r_{\mathrm{cap}}$) & "
            f"The bank retains {min(dolly_svd_ret):.1f}--{max(dolly_svd_ret):.1f}\\% of $r{{=}}128$ Dolly NLL gain at $T{{=}}8$ (no $T$-independent bound holds without spectral decay). & "
            r"It keeps $O(1)$ serving VRAM (1.2\% in bf16, 2.4\% in FP8) versus $O(T{\cdot}r)$ growth (9.3--9.9\% at $T{=}8$)."
            r" \\"
        ),
        (
            r"\rowcolor{unfoldtint}"
            r"Consolidation operator (PM-LoRA SVD vs.\ K-FAC) & "
            r"Default: parameter-free Euclidean PM-LoRA SVD & "
            f"K-FAC differs by ${kfac_mean_diff:+.2f}$\\,pp mean ACC across 6 CL4 model--precision pairs ({min(dolly_kfac_ret):.1f}--{max(dolly_kfac_ret):.1f}\\% on Dolly) via $m_C{{=}}k_0$ collapse. & "
            r"It requires zero cache or extra calibration pass and avoids the 657.5--691.8\,MiB offline K-FAC cache."
            r" \\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    out = TABLES_DIR / "tab_deployment_guide.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {out}")


def build_table_hyperparams(data: dict) -> None:
    """Appendix B: Stacked two-panel hyperparameter and dataset-split table."""
    opt1, c3 = data["opt1"], data["c3"]
    p2_law = {t: json.loads((WEIGHT_LAWS_DIR / f"{t}.json").read_text(encoding="utf-8"))["all_layers_law2"] for t, _ in LAW2_MODELS}

    dolly_audit = c3["qwen7b"]["pillar_c2_dolly_extension"]["dolly_audit"]
    cl4_hp = json.loads((CL4_DIR / "qwen7b.json").read_text(encoding="utf-8"))["pillar_c3_cl4_multiseed"]["hyperparams"]
    cl4_audit = json.loads((CL4_DIR / "qwen7b.json").read_text(encoding="utf-8"))["pillar_c3_cl4_multiseed"]["cl4_audit"]
    mmlu_meta = opt1["qwen7b"]["mmlu_meta"]
    wt2_meta = opt1["qwen7b"]["wikitext2_meta"]
    p1a = opt1["qwen7b"]["pillar_1a_long_horizon"]
    colab_cfg = data["colab"]["qwen7b"]["config"]

    n_lay = {t: int(p2_law[t]["n_layers_swept"]) for t, _ in LAW2_MODELS}
    k0_val = int(opt1["qwen7b"]["nullspace_pool_meta"]["k0"])
    pool_rank = int(opt1["qwen7b"]["nullspace_pool_meta"]["pool_rank"])
    step_rank = int(p1a["step_rank"])
    tau7_val = float(p1a["tau7"])
    per_m = int(p1a["periodic_m"])
    lr_val = float(cl4_hp["train_lr"])
    lr_tex = f"{lr_val:.0e}".replace("e-0", "{\\times}10^{-") + "}"
    scale_m = float(cl4_hp["scale_mult"])
    gclip = float(cl4_hp["grad_clip"])
    bs_val = int(cl4_hp["train_bs"])
    cl4_steps = int(cl4_hp["steps_per_task"])

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\caption{\textbf{Benchmark splits, calibration parameters, and optimizer settings are held fixed across models.} Panel~A summarizes evaluated architectures, continual datasets, and decontaminated held-out splits; Panel~B lists shared AdamW, subspace-calibration, K-FAC, and synthetic stress-test parameters used across Sections~\ref{sec:weight_law}--\ref{sec:continual}.}",
        r"\label{tab:hyperparams}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{} >{\raggedright\arraybackslash}p{4.2cm} >{\raggedright\arraybackslash}p{12.4cm} @{}}",
        r"\toprule",
        r"\multicolumn{2}{@{}l}{\textbf{Panel A: Models, Benchmarks \& Decontaminated Splits}} \\",
        r"\midrule",
        f"Qwen2.5-7B-Instruct & {n_lay['qwen7b']} linear layers, 112 unique subspaces; 12,446 / 14,526\\,MiB (adapted linear / total bf16) \\\\",
        f"Llama-3.1-8B-Instruct$^\\dagger$ & {n_lay['llama8b']} linear layers, 128 unique subspaces; 13,312 / 15,317\\,MiB (adapted linear / total bf16) \\\\",
        f"Qwen3.5-9B & {n_lay['qwen35_9b']} linear layers, 128 unique subspaces; 13,184 / 17,948\\,MiB (adapted linear / total bf16) \\\\",
        f"Ministral-3-8B (Sec.~\\ref{{sec:weight_law}}) & {n_lay['ministral3_8b']} linear layers, 136 unique subspaces; \\texttt{{<bos>}}-anchored 735.0\\,MiB calibration cache \\\\",
        f"Dolly-15k (bf16) & {dolly_audit['n_tasks']} instruction categories; {dolly_audit['n_train_per_task']} train / {dolly_audit['n_val_per_task']} val per task; 25 steps; max length {dolly_audit['max_seq_len']} \\\\",
        f"CL4 (bf16 \\& FP8) & 4 tasks (ARC$\\to$BoolQ$\\to$SST-2$\\to$AG-News); {cl4_audit['n_train']} train / {cl4_audit['n_val']} val; {cl4_steps} steps; max length {cl4_audit['max_seq_len']} \\\\",
        f"Held-out MMLU / WikiText-2 & {mmlu_meta['n_items']} items ({mmlu_meta['n_subjects']} subjects, seed {mmlu_meta['seed']}); {wt2_meta['n_blocks']}$\\times${wt2_meta['seq_len']} tokens ({wt2_meta['n_tokens']:,}) \\\\",
        r"13-gram decontamination & 0 overlap against 1,192,647 evaluation 13-grams (MMLU, WikiText-2, GSM8K, IFEval) \\",
        r"\midrule",
        r"\multicolumn{2}{@{}l}{\textbf{Panel B: Training, Subspace Calibration \& Stress-Test Parameters}} \\",
        r"\midrule",
        f"Subspace calibration & FineWeb-Edu 2.1M tokens ($2{{,}}048{{\\times}}1{{,}}024$), protected rank $k_0{{=}}{k0_val}$ \\\\",
        f"Nystr\\\"om wide layers & Sketch rank $r_{{\\mathrm{{sketch}}}}{{=}}160$ ($k_0{{+}}32$) on 126 MLP down-projections ($d_{{\\mathrm{{in}}}}{{>}}4{{,}}096$) \\\\",
        f"K-FAC consolidation & Output rank $m_G{{=}}32$, input rank $m_C{{=}}{k0_val}$, temperature $T_{{\\mathrm{{temp}}}}{{=}}3.0$ (131,072 tok); 657.5--691.8\\,MiB cache \\\\",
        f"AdamW LoRA schedule & Learning rate $\\eta{{=}}{lr_tex}$, batch size {bs_val}, $r{{=}}r_{{\\mathrm{{cap}}}}{{=}}16$, LoRA scale {scale_m:.1f}, weight decay 0.0, grad clip {gclip:.1f} \\\\",
        r"Subspace orthogonality & Two-pass Classical Gram--Schmidt (CGS), numerical residual $<10^{-6}$ \\",
        f"Synthetic stress tests & bf16 $K{{=}}500$, FP8 $K{{=}}100$; $\\tau_7{{=}}{tau7_val:.0f}$, step rank $r_{{\\mathrm{{step}}}}{{=}}{step_rank}$, bank $r{{=}}{pool_rank}$, buffer $M_{{\\mathrm{{buf}}}}{{=}}{per_m}$ \\\\",
        f"FP8 \\& eval settings & Per-row E8M0 FP8-E4M3; eval batch {colab_cfg['eval_bs_bf16']} (\\textsc{{Act-BF16}}), 1 or {colab_cfg['eval_bs_fp32']} (\\textsc{{Act-FP32}}) \\\\",
        r"Seeds \& probe stride & CL4 seeds $\{42,43,44\}$; stress-test seed 42; deterministic weight probe ($1/16$ layer stride) \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    out = TABLES_DIR / "tab_hyperparams.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {out}")


def build_table_isolation_fp8(data: dict) -> None:
    """Appendix C: Full bf16 (K=500) and FP8 (K=100) stress-test summary table."""
    opt1, cmain, p2, colab = data["opt1"], data["cmain"], data["p2"], data["colab"]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\caption{\textbf{Stress tests in bf16 ($K{=}500$) and simulated W8A16 FP8 ($K{=}100$) quantify folding drift, while \textsc{Act-FP32} isolates FP8 export distortion.} Columns report extra memory relative to adapted linear weights (Trainer / Serving, \%), weight-probe leakage $D_{\mathrm{raw}}$, retention $\alpha$, \textsc{Act-BF16} $\KL^{\mathrm{voc}}$, \textsc{Act-FP32} $\KL^{\mathrm{voc}}$ ($10^{-3}$ nats and ratio vs.\ the unfolded fp32 bank in Panel~B; $K{=}10,100$ bf16 isolation appears in Table~\ref{tab:actfp32_diagnostic}), MMLU $\Delta\text{Acc}$ (\textsc{Act-BF16}), and WikiText-2 $\Delta\text{PPL}$. $^*$A 1-in-16 layer stride lowers Llama-3.1-8B $D_{\mathrm{raw}}^*$ by 15--16\% (Appendix~\ref{app:protocol}).}",
        r"\label{tab:isolation_fp8}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Precision / Regime} & \textbf{VRAM} & \textbf{$D_{\mathrm{raw}}$} & \textbf{$\alpha$} & \textbf{\textsc{Act-BF16}} & \textbf{\textsc{Act-FP32} $\KL^{\mathrm{voc}}$} & \textbf{$\Delta\text{Acc}$} & \textbf{$\Delta\text{PPL}$} \\",
        r" & \textbf{(T/S, \%)} & & & \textbf{$\KL^{\mathrm{voc}}$} & \textbf{($10^{-3}$, $\times$ unfolded)} & \textbf{(pp)} & \\",
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\rule{0pt}{10pt}\textit{Panel A: bf16 horizon $K{=}500$ (vs.\ bf16 base; MMLU: 71.4 / 69.2 / 79.0\%, WikiText-2: 9.23 / 7.98 / 9.30)}} \\",
    ]

    bf16_rows = [
        ("Per-step RTN", "0 / 0", "folded_bf16_rtn", "opt1", False),
        ("Per-step SR", "0 / 0", "folded_bf16_faircast_sr", "opt1", False),
        ("Periodic-10 fp32+RTN ($r{=}256$)", "19--20 / 0", "periodic10_fp32_acc_bf16_rtn", "opt1", False),
        ("Periodic-10 fp32+SR ($r{=}256$)", "19--20 / 0", "periodic10_fp32_acc_bf16_sr", "opt1", False),
        ("PM-SR (Fair Cast)", "200 / 0", "bf16_persistent_master_k500", "cmain", False),
        ("Unfolded fp32 Bank ($r{=}256$)", "19--20 / 19--20", "unfolded_fp32_bank", "opt1", True),
    ]
    for t, lbl in MODELS:
        d_tag = "$D_{\\mathrm{raw}}^*$" if t == "llama8b" else "$D_{\\mathrm{raw}}$"
        lbl_disp = f"{lbl}$^*$" if t == "llama8b" else lbl
        lines.append(f"\\rowcolor{{headergray}} \\multicolumn{{8}}{{@{{}}l}}{{\\textbf{{{lbl_disp}}} \\quad (probe metric: {d_tag})}} \\\\")
        for rlbl, vram, key, src, is_unf in bf16_rows:
            r = opt1[t]["pillar_1a_long_horizon"]["regimes"][key]["500"] if src == "opt1" else cmain[t]["pillar_c1_fp8_and_master"][key]["500"]
            draw = r["weight_probe_D_raw"]
            al = r["weight_probe_alpha"]
            klv = r["mmlu_kl_vocab_vs_base"]
            dacc = r["mmlu_delta_acc_vs_base"] * 100.0
            dppl = r["wikitext2_delta_ppl_vs_base"]
            d_str = f"{draw:.2f}" if draw >= 0.01 else "0.00"
            prefix = r"\rowcolor{unfoldtint}" if is_unf else ""
            lines.append(
                f"{prefix}{rlbl} & {vram} & {d_str} & {al:.3f} & {klv:.4f} & --- & "
                f"{_fmt_signed(dacc, '+.1f')} & {_fmt_signed(dppl, '+.3f')} \\\\"
            )

    lines.extend([
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\rule{0pt}{10pt}\textit{Panel B: Horizon $K{=}100$ under simulated W8A16 (OCP FP8-E4M3; identical $W_0^{\mathrm{fp8}}$; MMLU: 70.1 / 69.2 / 78.5--78.6\%, WikiText-2: 9.34 / 8.01 / 9.46)}} \\",
    ])
    fp8_rows = [
        ("Per-step RTN (FP8)", "0 / 0", "fp8_recursive_rtn", "cmain", "fp8_recursive_rtn", "p2", False),
        ("Per-step SR (FP8)", "0 / 0", "fp8_recursive_sr", "cmain", "fp8_recursive_sr", "p2", False),
        ("PM-RTN (FP8)", "400 / 0", "fp8_persistent_master_ef_k100", "p2", "fp8_persistent_master_ef", "p2", False),
        ("PM-SR (FP8)", "400 / 0", "fp8_persistent_master_sr", "cmain", "fp8_persistent_master_sr", "p2", False),
        ("PM-EF (\\citealp{gao2026faircast})", "800 / 0", "fp8_ef_cast_genuine", "colab_ef", "fp8_ef_cast_genuine", "colab", False),
        ("PM-Dither (FP8)", "400 / 0", "fp8_frozen_dither", "colab_fd", "fp8_frozen_dither", "colab", False),
        ("Unfolded fp32 Bank ($r{=}256$ on $W_0^{\\mathrm{fp8}}$)", "37--40 / 37--40", "fp8_unfolded_fp32_bank", "cmain", "fp8_unfolded_fp32_bank", "p2", True),
    ]
    for t, lbl in MODELS:
        d_tag = "$D_{\\mathrm{raw}}^*$" if t == "llama8b" else "$D_{\\mathrm{raw}}$"
        lbl_disp = f"{lbl}$^*$" if t == "llama8b" else lbl
        lines.append(f"\\rowcolor{{headergray}} \\multicolumn{{8}}{{@{{}}l}}{{\\textbf{{{lbl_disp}}} \\quad (probe metric: {d_tag})}} \\\\")
        unf_kl32 = p2[t]["fp8_k100_ef_and_actfp32"]["act_fp32_at_k100"]["fp8_unfolded_fp32_bank"]["mmlu_kl_vocab_vs_fp8_base"]
        for rlbl, vram, key, src, a32_key, a32_src, is_unf in fp8_rows:
            if src == "cmain":
                r = cmain[t]["pillar_c1_fp8_and_master"]["fp8_continual_k100"][key]["100"]
                draw, al = r["weight_probe_D_raw"], r["weight_probe_alpha"]
            elif src == "p2":
                r = p2[t]["fp8_k100_ef_and_actfp32"][key]["100"]
                draw, al = r["weight_probe_D_raw"], r["weight_probe_alpha"]
            elif src == "colab_ef":
                r = colab[t][key]["horizons"]["100"]
                draw, al = r["instantaneous_probe_set"]["D_raw"], r["instantaneous_probe_set"]["alpha"]
            else:
                r = colab[t][key]["horizons"]["100"]
                draw, al = r["probe_set"]["D_raw"], r["probe_set"]["alpha"]
            klv = r["mmlu_kl_vocab_vs_fp8_base"]
            dacc = r["mmlu_delta_acc_vs_fp8_base"] * 100.0
            dppl = r["wikitext2_delta_ppl_vs_fp8_base"]
            if abs(dppl) < 5e-4:
                dppl = 0.0
            if a32_src == "p2":
                kl32 = p2[t]["fp8_k100_ef_and_actfp32"]["act_fp32_at_k100"][a32_key]["mmlu_kl_vocab_vs_fp8_base"]
            else:
                kl32 = colab[t][a32_key]["act_fp32_at_k100"]["mmlu_kl_vocab_vs_fp8_base"]
            ratio32 = kl32 / unf_kl32
            kl32_m = kl32 * 1e3
            kl32_val_s = f"{kl32_m:.2f}" if kl32_m >= 10.0 else f"{kl32_m:.3f}"
            rat_s = f"{ratio32:.1f}" if ratio32 >= 20.0 else f"{ratio32:.2f}"
            kl32_s = f"{kl32_val_s} ({rat_s}$\\times$)"
            d_str = f"{draw:.1f}" if draw >= 10 else (f"{draw:.2f}" if draw >= 0.01 else "0.00")
            prefix = r"\rowcolor{unfoldtint}" if is_unf else ""
            lines.append(
                f"{prefix}{rlbl} & {vram} & {d_str} & {al:.3f} & {klv:.4f} & {kl32_s} & "
                f"{_fmt_signed(dacc, '+.1f')} & {_fmt_signed(dppl, '+.3f')} \\\\"
            )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out = TABLES_DIR / "tab_isolation_fp8.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {out}")


def build_table_actfp32_diagnostic(data: dict) -> None:
    """Appendix C companion table: Base Act-BF16 floor, bf16 K=10/100 isolation, and FP8 K=100 logit-noise diagnostic."""
    opt1, cmain, p2, colab = data["opt1"], data["cmain"], data["p2"], data["colab"]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\caption{\textbf{Evaluating with fp32 activations (\textsc{Act-FP32}) isolates bf16 activation noise and links FP8 export KL drift to a $>3\times$ wider logit spread ($\sigma_{\delta z} = \sqrt{2\,\KL^{\mathrm{voc}}}$ under $P_{\mathrm{base}}$).} Panel~A quantifies the \textsc{Act-BF16} activation-rounding floor on frozen bf16 weights and its masking effect at $K{=}10$ and $K{=}100$. Panel~B maps \textsc{Act-FP32} KL values from the 100-step FP8 test to RMS logit spread under $P_{\mathrm{base}}$ alongside actual MMLU (\textsc{Act-FP32}) and WikiText-2 (\textsc{Act-BF16}) shifts; softmax margin buffering keeps top-1 accuracy intact (Section~\ref{sec:isolation_margins}).}",
        r"\label{tab:actfp32_diagnostic}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textit{Panel A: Pure {\normalfont\textsc{Act-BF16}} Activation Floor on Base bf16 Weights and bf16 SR/Unfolded Isolation ($K{=}10, 100$)}} \\",
        r"\midrule",
        r"\textbf{Model} & \textbf{Base $\KL^{\mathrm{voc}}$} & \textbf{4-Way} & \textbf{Base MMLU} & \textbf{WikiText-2} & \textbf{$K{=}10$ SR/Unfolded} & \textbf{$K{=}100$ SR/Unfolded} \\",
        r" & \textbf{Mean (Med.)} & \textbf{Skew} & \textbf{\textsc{FP32}$\to$\textsc{BF16}} & \textbf{$\Delta\text{PPL}$} & \textbf{\textsc{BF16}$\to$\textsc{FP32}} & \textbf{\textsc{BF16}$\to$\textsc{FP32}} \\",
        r"\midrule",
    ]
    for t, lbl in MODELS:
        cells = opt1[t]["pillar_1c_base_isolation"]["cells"]
        pw = opt1[t]["pillar_1c_base_isolation"]["pairwise_kl"]["pure_activation_floor_ActFp32_vs_ActBf16"]
        iso = opt1[t]["pillar_1a_long_horizon"]["act_fp32_isolation_summary"]
        n32 = int(cells["Wbf16_ActFp32"]["mmlu_n_correct"])
        n16 = int(cells["Wbf16_ActBf16"]["mmlu_n_correct"])
        dppl = cells["Wbf16_ActBf16"]["wikitext2_ppl"] - cells["Wbf16_ActFp32"]["wikitext2_ppl"]
        klm = pw["kl_vocab_mean"]
        klmed = pw["kl_vocab_median"]
        skew = pw["kl_4way_skew_mean_over_median"]
        r10_16 = iso["K10"]["sr_over_unfolded_ActBf16_with_act_floor"]
        r10_32 = iso["K10"]["sr_over_unfolded_ActFp32_pure_weight"]
        r100_16 = iso["K100"]["sr_over_unfolded_ActBf16_with_act_floor"]
        r100_32 = iso["K100"]["sr_over_unfolded_ActFp32_pure_weight"]
        skew_s = f"{skew:.1f}" if skew >= 10.0 else f"{skew:.2f}"
        lines.append(
            f"{lbl} & {klm:.4f} ({klmed:.4f}) & {skew_s}$\\times$ & "
            f"{n32}$\\to${n16}/1000 & {_fmt_signed(dppl, '+.3f')} & "
            f"{r10_16:.2f}$\\to$\\textbf{{{r10_32:.2f}$\\times$}} & "
            f"{r100_16:.2f}$\\to$\\textbf{{{r100_32:.2f}$\\times$}} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2.2mm}",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textit{Panel B: {\normalfont\textsc{Act-FP32}} KL, RMS Logit Spread $\sigma_{\delta z} = \sqrt{2\,\KL^{\mathrm{voc}}}$ under $P_{\mathrm{base}}$, and Downstream Shifts under Simulated W8A16 ($K{=}100$, FP8)}} \\",
        r"\midrule",
        r"\textbf{Model / Export Rule} & \textbf{\textsc{Act-FP32} $\KL^{\mathrm{voc}}$} & \textbf{Ratio} & \textbf{\textsc{Act-FP32} $\KL^{4\text{w}}$} & \textbf{Implied $\sigma_{\delta z}$} & \textbf{MMLU $\Delta\text{Acc}$} & \textbf{WikiText-2 $\Delta\text{PPL}$} \\",
        r" & \textbf{($10^{-3}$ nats)} & \textbf{($\times$ bank)} & \textbf{($10^{-3}$ nats)} & \textbf{($\sqrt{2\,\KL^{\mathrm{voc}}}$)} & \textbf{(\textsc{Act-FP32}, pp)} & \textbf{(\textsc{Act-BF16})} \\",
        r"\midrule",
    ])

    diag_rules = [
        ("Unfolded fp32 Bank ($r{=}256$)", "fp8_unfolded_fp32_bank", "p2", "fp8_unfolded_fp32_bank", "cmain", True),
        ("PM-RTN (stalled)", "fp8_persistent_master_ef", "p2", "fp8_persistent_master_ef_k100", "p2", False),
        ("PM-SR", "fp8_persistent_master_sr", "p2", "fp8_persistent_master_sr", "cmain", False),
        ("PM-EF", "fp8_ef_cast_genuine", "colab", "fp8_ef_cast_genuine", "colab", False),
        ("PM-Dither", "fp8_frozen_dither", "colab", "fp8_frozen_dither", "colab", False),
        ("Per-step SR (FP8, compounding)", "fp8_recursive_sr", "p2", "fp8_recursive_sr", "cmain", False),
    ]
    for t, lbl in MODELS:
        lines.append(f"\\rowcolor{{headergray}} \\multicolumn{{7}}{{@{{}}l}}{{\\textbf{{{lbl}}}}} \\\\")
        unf_kl = p2[t]["fp8_k100_ef_and_actfp32"]["act_fp32_at_k100"]["fp8_unfolded_fp32_bank"]["mmlu_kl_vocab_vs_fp8_base"]
        for rlbl, a32_k, a32_src, wt_k, wt_src, is_unf in diag_rules:
            if a32_src == "p2":
                ra = p2[t]["fp8_k100_ef_and_actfp32"]["act_fp32_at_k100"][a32_k]
            else:
                ra = colab[t][a32_k]["act_fp32_at_k100"]
            if wt_src == "cmain":
                dppl = cmain[t]["pillar_c1_fp8_and_master"]["fp8_continual_k100"][wt_k]["100"]["wikitext2_delta_ppl_vs_fp8_base"]
            elif wt_src == "p2":
                dppl = p2[t]["fp8_k100_ef_and_actfp32"][wt_k]["100"]["wikitext2_delta_ppl_vs_fp8_base"]
            else:
                dppl = colab[t][wt_k]["horizons"]["100"]["wikitext2_delta_ppl_vs_fp8_base"]
            if abs(dppl) < 5e-4:
                dppl = 0.0
            klv = ra["mmlu_kl_vocab_vs_fp8_base"]
            kl4 = ra["mmlu_kl_4way_vs_fp8_base"]
            rat = klv / unf_kl
            sig = float(np.sqrt(2.0 * klv))
            dacc = ra["mmlu_delta_acc_vs_fp8_base"] * 100.0
            klv_s = f"{klv*1e3:.2f}" if klv * 1e3 >= 10.0 else f"{klv*1e3:.3f}"
            kl4_s = f"{kl4*1e3:.2f}" if kl4 * 1e3 >= 10.0 else f"{kl4*1e3:.3f}"
            rat_s = f"{rat:.1f}$\\times$" if rat >= 20.0 else f"{rat:.2f}$\\times$"
            prefix = r"\rowcolor{unfoldtint}" if is_unf else ""
            lines.append(
                f"{prefix}{rlbl} & {klv_s} & {rat_s} & {kl4_s} & {sig:.3f} & "
                f"{_fmt_signed(dacc, '+.1f')} & {_fmt_signed(dppl, '+.3f')} \\\\"
            )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out = TABLES_DIR / "tab_actfp32_diagnostic.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {out}")


def build_table_systems_latency(data: dict) -> None:
    """Appendix D: A100 serving VRAM and latency table."""
    cmain = data["cmain"]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\caption{\textbf{A fixed-rank ($r{=}16$) unfolded fp32 bank uses 153--160\,MiB ($1.16\text{--}1.24\%$ of adapted bf16 linear weights) and adds $+21.8\text{--}24.9\%$ compiled $L{=}1$ (1-token forward) latency on Qwen2.5-7B and Llama-3.1-8B.} Timings measure A100-40GB bf16 backbones without KV caching or the output head; the $+21.8\text{--}24.9\%$ headline range excludes Qwen3.5-9B's unfused reference causal-convolution fallback (Section~\ref{sec:continual_systems}).}",
        r"\label{tab:systems_latency}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Serving Config} & \textbf{Serving VRAM} & \textbf{Eager $L{=}1$} & \textbf{Compiled $L{=}1$} & \textbf{64-tok Gen.} & \textbf{Prefill 1024} \\",
        r" & & MiB (\% tot./adap.) & ms ($\Delta\%$) & ms ($\Delta\%$) & ms/tok ($\Delta\%$) & ms ($\Delta\%$) \\",
        r"\midrule",
    ]
    for idx, (t, lbl) in enumerate(MODELS):
        cfgs = cmain[t]["pillar_c4_compiled_latency"]["configs"]
        b = cfgs["base_bf16"]
        b_eag = b["l1_eager_step"]["l1_step_ms"]
        b_cmp = b["l1_compiled_step"]["l1_step_ms"]
        b_gen = b["decode_generate_64tok_ms_per_tok"]
        b_pre = b["prefill_bs1_l1024_ms"]
        lines.append(
            f"\\multirow{{3}}{{*}}{{{lbl}}} & Base bf16 & 0 (0.00/0.00\\%) & "
            f"{b_eag:.2f} (---) & {b_cmp:.2f} (---) & {b_gen:.2f} (---) & {b_pre:.1f} (---) \\\\"
        )
        for rk_key, rk_lbl in [
            ("minimal_static_r16", "Unfolded fp32 ($r{=}16$)"),
            ("minimal_static_r32", "Unfolded fp32 ($r{=}32$)"),
        ]:
            c = cfgs[rk_key]
            eag = c["l1_eager_step"]["l1_step_ms"]
            cmp_ms = c["l1_compiled_step"]["l1_step_ms"]
            gen = c["decode_generate_64tok_ms_per_tok"]
            pre = c["prefill_bs1_l1024_ms"]
            v_mib = c["adapter_vram_mb"]
            pct_tot = c["adapter_vram_pct_of_base"]
            pct_tgt = 100.0 * v_mib / TARGET_LINEAR_BF16_MIB[t]
            ct = r"\cellcolor{unfoldtint}"
            lines.append(
                f" & {ct}{rk_lbl} & {ct}{v_mib:.0f} ({pct_tot:.2f}/{pct_tgt:.2f}\\%) & "
                f"{ct}{eag:.2f} ($+${c['l1_eager_overhead_pct']:.1f}\\%) & "
                f"{ct}{cmp_ms:.2f} ($+${c['l1_compiled_overhead_pct']:.1f}\\%) & "
                f"{ct}{gen:.2f} ($+${c['decode_generate_overhead_pct']:.1f}\\%) & "
                f"{ct}{pre:.1f} ($+${c['prefill_overhead_pct']:.1f}\\%) \\\\"
            )
        if idx < len(MODELS) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out = TABLES_DIR / "tab_systems_latency.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {out}")


def build_table_dolly_full(data: dict) -> None:
    """Appendix D: Full 8-task Dolly-15k continual-adaptation table."""
    opt1, c3 = data["opt1"], data["c3"]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        r"\caption{\textbf{Fixed-rank ($r{=}16$) unfolded fp32 banks retain 96.0--98.4\% of uncompressed Dolly-15k NLL gain with ${\sim}10^{-15}$ $U_0$ leakage.} Across eight sequential tasks ($T{=}8/8$, bf16), columns report extra memory (\% of adapted linear weights, Trainer / Serving), $\Delta\mathrm{NLL}$, share of $r{=}128$ NLL gain, $U_0$ leakage, and MMLU $\KL$ and accuracy. $^\ddagger$Requires an offline 657.5--691.8\,MiB K-FAC cache.}",
        r"\label{tab:dolly_full}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Regime} & \textbf{VRAM (T / S)} & \textbf{$\Delta\mathrm{NLL}$} & \textbf{\% Gain} & \textbf{$U_0$ Leak} & \textbf{$\KL^{4\text{w}}$} & \textbf{$\KL^{\mathrm{voc}}$} & \textbf{MMLU (\%)} \\",
        r"\midrule",
    ]

    rows = [
        ("Per-step RTN", "0 / 0\\%", "folded_bf16_rtn", "opt1", False),
        ("Per-step SR", "0 / 0\\%", "folded_bf16_faircast_sr", "opt1", False),
        ("Task-boundary RTN", "0 / 0\\%", "task_boundary_fold_bf16_rtn", "c3", False),
        ("Task-boundary SR", "0 / 0\\%", "task_boundary_fold_bf16_sr", "opt1", False),
        ("PM-SR (Fair Cast)", "200 / 0\\%", "persistent_master_bf16_faircast_sr", "c3", False),
        ("Unfolded Full ($r{=}128$, $O(T)$)", "9.3--9.9 / 9.3--9.9\\%", "unfolded_fp32_bank", "opt1", True),
        ("Unfolded $r{=}16$ SVD", "1.2 / 1.2\\%", "unfolded_fp32_fixed_r16_svd", "c3", True),
        ("Unfolded $r{=}16$ K-FAC$^\\ddagger$", "1.2 / 1.2\\%$^\\ddagger$", "unfolded_fp32_fixed_r16_kfac", "c3", True),
    ]

    ref_dnll = {t: opt1[t]["pillar_1b_learned_continual"]["regimes"]["unfolded_fp32_bank"]["checkpoints"]["8"]["seen_tasks_val_nll_delta_vs_base"] for t, _ in MODELS}
    base_info = {
        "qwen7b": "71.4\\%",
        "llama8b": "69.2\\%",
        "qwen35_9b": "79.0--79.1\\%",
    }

    for t, lbl in MODELS:
        lines.append(f"\\rowcolor{{headergray}} \\multicolumn{{8}}{{@{{}}l}}{{\\textbf{{{lbl}}} \\quad (Base MMLU: {base_info[t]})}} \\\\")
        for rlbl, vram, key, src, is_unf in rows:
            if src == "opt1":
                r = opt1[t]["pillar_1b_learned_continual"]["regimes"][key]["checkpoints"]["8"]
            else:
                r = c3[t]["pillar_c2_dolly_extension"]["regimes"][key]["checkpoints"]["8"]
            dnll = r["seen_tasks_val_nll_delta_vs_base"]
            rel = 100.0 * (dnll / ref_dnll[t])
            u0 = r["cum_probe_u0_leak_sq"]
            kl4 = r["mmlu_kl_4way_vs_base"]
            klv = r["mmlu_kl_vocab_vs_base"]
            mmlu = r["mmlu_acc"] * 100.0
            u0_str = _fmt_sci(u0, 1)
            dnll_s = _fmt_signed(dnll, "+.3f")
            prefix = r"\rowcolor{unfoldtint}" if is_unf else ""
            lines.append(
                f"{prefix}{rlbl} & {vram} & {dnll_s} & {rel:.1f}\\% & {u0_str} & "
                f"{kl4:.4f} & {klv:.3f} & {mmlu:.1f} \\\\"
            )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out = TABLES_DIR / "tab_dolly_full.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {out}")


def _build_table_cl4_single(
    data: dict,
    out_name: str,
    label: str,
    takeaway: str,
    setup_note: str,
    base_key: str,
    rows: list[tuple[str, str, str, bool]],
) -> None:
    cl4 = data["cl4"]
    seeds = ("42", "43", "44")
    tasks = ("arc_challenge", "boolq", "sst2", "ag_news")

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        (
            f"\\caption{{\\textbf{{{takeaway}}} Results report 3-seed mean$\\pm$std (unbiased sample std) on 4-task continual classification {setup_note} across final accuracy (ACC), backward transfer (BWT), MMLU accuracy, and WikiText-2 $\\Delta\\text{{PPL}}$ (per-task breakdown in Table~\\ref{{tab:cl4_pertask}}). $^\\ddagger$Requires an offline K-FAC calibration cache.}}"
        ),
        f"\\label{{{label}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{6.0pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{Regime} & \textbf{VRAM (T / S)} & \textbf{ACC $\pm$ std (\%)} & \textbf{BWT (pp)} & \textbf{MMLU (\%)} & \textbf{$\Delta\text{PPL}$} \\",
        r"\midrule",
    ]

    for t, lbl in MODELS:
        b_acc = float(np.mean([cl4[t][base_key][tk]["acc"] * 100.0 for tk in tasks]))
        lines.append(f"\\rowcolor{{headergray}} \\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{{lbl}}} \\quad (Zero-shot 4-task base ACC: {b_acc:.2f}\\%)}} \\\\")
        runs = cl4[t]["runs"]
        for rlbl, vram, key, is_unf in rows:
            accs = [runs[s][key]["final_avg_acc"] * 100.0 for s in seeds]
            bwts = [runs[s][key]["backward_transfer_bwt"] * 100.0 for s in seeds]
            mmlus = [runs[s][key]["mmlu_acc"] * 100.0 for s in seeds]
            wt2s = [runs[s][key]["wikitext2_delta_ppl_vs_track_base"] for s in seeds]
            acc_s = f"{np.mean(accs):.2f}$\\pm${np.std(accs, ddof=1):.2f}"
            bwt_m = float(np.mean(bwts))
            if abs(bwt_m) < 0.005:
                bwt_m = 0.0
            bwt_s = _fmt_signed(bwt_m, "+.2f")
            wt2_m = float(np.mean(wt2s))
            if abs(wt2_m) < 0.0005:
                wt2_m = 0.0
            wt2_s = _fmt_signed(wt2_m, "+.3f")
            prefix = r"\rowcolor{unfoldtint}" if is_unf else ""
            lines.append(
                f"{prefix}{rlbl} & {vram} & {acc_s} & {bwt_s} & {np.mean(mmlus):.2f} & {wt2_s} \\\\"
            )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out = TABLES_DIR / out_name
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {out}")


def build_table_cl4_split(data: dict) -> None:
    _build_table_cl4_single(
        data=data,
        out_name="tab_cl4_bf16.tex",
        label="tab:cl4_bf16",
        takeaway=r"In bf16 CL4, Task-boundary RTN avoids the 93--95\% coordinate erasure of Per-step RTN, while Unfolded $r{=}16$ SVD keeps $U_0$ leakage near $10^{-15}$.",
        setup_note=r"in bf16",
        base_key="base_bf16_cl4",
        rows=[
            ("Per-step RTN (93--95\\% erased)", "0 / 0\\%", "bf16_recursive_step_rtn", False),
            ("Per-step SR", "0 / 0\\%", "bf16_recursive_step_sr", False),
            ("Task-boundary RTN", "0 / 0\\%", "bf16_task_boundary_rtn", False),
            ("Task-boundary SR", "0 / 0\\%", "bf16_task_boundary_sr", False),
            ("PM-SR (Fair Cast)", "200 / 0\\%", "bf16_persistent_master_faircast_sr", False),
            ("Unfolded Full ($r{=}64$)", "4.6--5.0 / 4.6--5.0\\%", "bf16_unfolded_fp32_full", True),
            ("Unfolded $r{=}16$ SVD", "1.2 / 1.2\\%", "bf16_unfolded_fp32_fixed_r16_svd", True),
            ("Unfolded $r{=}16$ K-FAC$^\\ddagger$", "1.2 / 1.2\\%$^\\ddagger$", "bf16_unfolded_fp32_fixed_r16_kfac", True),
        ],
    )
    _build_table_cl4_single(
        data=data,
        out_name="tab_cl4_fp8.tex",
        label="tab:cl4_fp8",
        takeaway=r"In simulated W8A16 FP8 CL4, Unfolded $r{=}16$ SVD eliminates the 99.4--99.6\% coordinate erasure suffered by Per-step RTN.",
        setup_note=r"on FP8-E4M3",
        base_key="base_fp8_cl4",
        rows=[
            ("Per-step RTN (99.4--99.6\\% erased)", "0 / 0\\%", "fp8_recursive_step_rtn", False),
            ("Per-step SR", "0 / 0\\%", "fp8_recursive_step_sr", False),
            ("Task-boundary RTN (91--92\\% erased)", "0 / 0\\%", "fp8_task_boundary_rtn", False),
            ("Task-boundary SR", "0 / 0\\%", "fp8_task_boundary_sr", False),
            ("PM-RTN (85--87\\% erased)", "400 / 0\\%", "fp8_persistent_master_ef", False),
            ("PM-SR (Fair Cast)", "400 / 0\\%", "fp8_persistent_master_sr", False),
            ("Unfolded $r{=}16$ SVD", "2.3--2.5 / 2.3--2.5\\%", "fp8_unfolded_fp32_fixed_r16_svd", True),
            ("Unfolded $r{=}16$ K-FAC$^\\ddagger$", "2.3--2.5 / 2.3--2.5\\%$^\\ddagger$", "fp8_unfolded_fp32_fixed_r16_kfac", True),
        ],
    )


def build_table_cl4_pertask_appendix(data: dict) -> None:
    """Appendix D: Full CL4 per-task breakdown."""
    cl4 = data["cl4"]
    seeds = ("42", "43", "44")
    tasks = ("arc_challenge", "boolq", "sst2", "ag_news")

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{0.93}",
        r"\caption{\textbf{Per-task CL4 accuracy gains concentrate on AG-News ($+0.7$ to $+41.8$\,pp) while fixed-rank ($r{=}16$) unfolded fp32 banks hold $U_0$ leakage near $10^{-15}$.} Columns list 3-seed final task accuracies, MMLU $\KL$ vs.\ the corresponding base model, cumulative $U_0$ leakage, and per-step erased coordinate fraction (Section~\ref{sec:continual_cl4}).}",
        r"\label{tab:cl4_pertask}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{@{}llrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Regime} & \multicolumn{4}{c}{\textbf{Final Per-Task Acc (\%)}} & \textbf{Mean} & \textbf{Std} & \textbf{$\KL^{4\text{w}}/\KL^{\mathrm{voc}}$} & \textbf{$U_0$ Leak} & \textbf{Zero} \\",
        r"\cmidrule(lr){3-6}",
        r" & & ARC & BoolQ & SST-2 & AG-N. & ACC & & (MMLU) & & \textbf{Frac} \\",
        r"\midrule",
    ]
    key_regimes = [
        ("Zero-shot FP8 base", "BASE_FP8", False),
        ("Per-step RTN (FP8)", "fp8_recursive_step_rtn", False),
        ("Per-step SR (FP8)", "fp8_recursive_step_sr", False),
        ("PM-RTN (FP8, 400\\%)", "fp8_persistent_master_ef", False),
        ("PM-SR (FP8, 400\\%)", "fp8_persistent_master_sr", False),
        ("Unfolded $r{=}16$ SVD (FP8)", "fp8_unfolded_fp32_fixed_r16_svd", True),
        ("Unfolded $r{=}16$ K-FAC (FP8)", "fp8_unfolded_fp32_fixed_r16_kfac", True),
        ("Zero-shot bf16 base", "BASE_BF16", False),
        ("Per-step RTN (bf16)", "bf16_recursive_step_rtn", False),
        ("Per-step SR (bf16)", "bf16_recursive_step_sr", False),
        ("Unfolded $r{=}16$ SVD (bf16)", "bf16_unfolded_fp32_fixed_r16_svd", True),
        ("Unfolded $r{=}16$ K-FAC (bf16)", "bf16_unfolded_fp32_fixed_r16_kfac", True),
    ]
    short_m = {
        "qwen7b": "Qwen2.5-7B",
        "llama8b": "Llama-3.1-8B",
        "qwen35_9b": "Qwen3.5-9B",
    }
    ct = r"\cellcolor{unfoldtint}"
    for mi, (t, _) in enumerate(MODELS):
        c3 = cl4[t]
        for ri, (rlbl, rkey, is_unf) in enumerate(key_regimes):
            mcol = f"\\multirow{{{len(key_regimes)}}}{{*}}{{{short_m[t]}}}" if ri == 0 else ""
            cpre = ct if is_unf else ""
            if rkey in ("BASE_FP8", "BASE_BF16"):
                b = c3["base_fp8_cl4"] if rkey == "BASE_FP8" else c3["base_bf16_cl4"]
                vals = [b[tk]["acc"] * 100.0 for tk in tasks]
                lines.append(
                    f"{mcol} & {cpre}{rlbl} & {cpre}{vals[0]:.1f} & {cpre}{vals[1]:.1f} & {cpre}{vals[2]:.1f} & {cpre}{vals[3]:.1f} & "
                    f"{cpre}{np.mean(vals):.2f} & {cpre}--- & {cpre}0/0 & {cpre}0 & {cpre}--- \\\\"
                )
            else:
                rows = [c3["runs"][s][rkey]["acc_matrix_4x4"][-1] for s in seeds]
                per_t = [float(np.mean([row[j] * 100.0 for row in rows])) for j in range(4)]
                accs = [c3["runs"][s][rkey]["final_avg_acc"] * 100.0 for s in seeds]
                kl4 = float(np.mean([c3["runs"][s][rkey]["mmlu_kl_4way_vs_track_base"] for s in seeds]))
                klv = float(np.mean([c3["runs"][s][rkey]["mmlu_kl_vocab_vs_track_base"] for s in seeds]))
                u0 = float(np.mean([c3["runs"][s][rkey]["cum_probe_u0_leak_sq"] for s in seeds]))
                zf = float(np.mean([c3["runs"][s][rkey]["mean_fold_zero_frac"] * 100.0 for s in seeds]))
                u0_s = _fmt_sci(u0, 1) if u0 < 1e-4 else f"{u0:.3f}"
                zf_s = "---" if rkey in ("fp8_persistent_master_sr", "bf16_persistent_master_faircast_sr") else f"{zf:.1f}\\%"
                klv_s = f"{klv:.2f}" if klv >= 1.0 else f"{klv:.3f}"
                lines.append(
                    f"{mcol} & {cpre}{rlbl} & {cpre}{per_t[0]:.1f} & {cpre}{per_t[1]:.1f} & {cpre}{per_t[2]:.1f} & {cpre}{per_t[3]:.1f} & "
                    f"{cpre}{np.mean(accs):.2f} & {cpre}{np.std(accs, ddof=1):.2f} & {cpre}{kl4:.3f}/{klv_s} & {cpre}{u0_s} & {cpre}{zf_s} \\\\"
                )
        if mi < len(MODELS) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out = TABLES_DIR / "tab_cl4_pertask.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {out}")


if __name__ == "__main__":
    loaded = _load_all_data()
    build_table_paradigm_taxonomy(loaded)
    build_table_weight_law()
    build_table_main_continual_summary(loaded)
    build_table_deployment_guide(loaded)
    build_table_hyperparams(loaded)
    build_table_isolation_fp8(loaded)
    build_table_actfp32_diagnostic(loaded)
    build_table_dolly_full(loaded)
    build_table_cl4_split(loaded)
    build_table_cl4_pertask_appendix(loaded)
    build_table_systems_latency(loaded)
