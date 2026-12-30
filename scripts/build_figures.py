#!/usr/bin/env python3
"""Generate vector PDF and 300-DPI PNG figures for The Precision Trap from results/*.json.

Each figure is sized to two-column print geometry (full width 6.70 in, single column 3.25 in)
using the saved experimental JSON artifacts and closed-form IEEE / theorem formulas.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib as mpl
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = Path(os.environ.get("PRECISION_TRAP_RESULTS_DIR", str(REPO_ROOT / "results")))
OUT_DIR = Path(os.environ.get("PRECISION_TRAP_FIGURES_DIR", str(REPO_ROOT / "generated" / "figures")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

WEIGHT_LAWS_DIR = RESULTS_ROOT / "weight_laws"
RAW_LAW2_FILES = {
    "Qwen3.5-9B": WEIGHT_LAWS_DIR / "qwen35_9b.json",
    "Ministral-3-8B": WEIGHT_LAWS_DIR / "ministral3_8b.json",
    "Llama-3.1-8B": WEIGHT_LAWS_DIR / "llama8b.json",
    "Qwen2.5-7B": WEIGHT_LAWS_DIR / "qwen7b.json",
}
TAG_TO_LABEL = {
    "qwen35_9b": "Qwen3.5-9B",
    "ministral3_8b": "Ministral-3-8B",
    "llama8b": "Llama-3.1-8B",
    "qwen7b": "Qwen2.5-7B",
}
CORRELATED_ROUNDING_FILE = RESULTS_ROOT / "correlated_rounding" / "block_correlated_quantizers.json"
ISOLATION_DIR = RESULTS_ROOT / "isolation_and_dolly"
STRESS_LATENCY_DIR = RESULTS_ROOT / "stress_and_latency"
DOLLY_DIR = RESULTS_ROOT / "continual_dolly"
CL4_DIR = RESULTS_ROOT / "continual_cl4"
FP8_EXPORTS_DIR = RESULTS_ROOT / "fp8_exports"

TARGET_LINEAR_BF16_MIB = {
    "qwen7b": 12446.0,
    "llama8b": 13312.0,
    "qwen35_9b": 13184.0,
}

# Two-column print widths (textwidth=6.75in, columnwidth=3.25in)
FULL_W = 6.70
COL_W = 3.25
APP_HORIZON_W = 5.50
APP_SYSTEMS_W = 6.50

# Okabe-Ito-derived colorblind-safe academic palette (APCA Lc >= 60 on white)
C_RTN = "#0072B2"       # blue — deterministic RTN / erasure
C_SR = "#D55E00"        # vermilion — unbiased SR / variance injection
C_LEAK = "#C53030"      # crimson — null-space leak / recursive FP8 SR / GSW
C_UNF = "#009E73"       # emerald teal — unfolded fp32 bank / zero-leak reference
C_UNF_DARK = "#006B4F"  # deep emerald text ink
C_EF = "#6B46C1"        # purple — residual error feedback (PM-EF) / FP8 grid
C_FD = "#2B6CB0"        # cobalt — Frozen Dither
C_GREEDY = "#975A16"    # ochre — sequential greedy
C_SKY = "#56B4E9"       # sky blue — task-boundary RTN marker fill
C_SKY_TXT = "#0284C7"   # accessible sky blue text ink
C_DARK = "#1A202C"      # charcoal ink
C_GRAY = "#52606D"      # accessible neutral slate
C_GOLD = "#C27803"      # accessible amber-gold — Qwen2.5-7B model identity

MODEL_STYLE = {
    "Qwen3.5-9B": (C_UNF, "o"),
    "Ministral-3-8B": (C_RTN, "s"),
    "Llama-3.1-8B": (C_EF, "^"),
    "Qwen2.5-7B": (C_GOLD, "D"),
}


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.7,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.75,
        "xtick.labelsize": 8.65,
        "ytick.labelsize": 8.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "grid.color": "#E2E8F0",
        "grid.linestyle": ":",
        "grid.linewidth": 0.65,
        "legend.fontsize": 8.65,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E0",
        "legend.framealpha": 0.96,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save_both(fig: plt.Figure, stem: str, exact_canvas: bool = True) -> None:
    """Save vector PDF and 300-DPI PNG at exact 1:1 physical print dimensions."""
    if exact_canvas:
        for ext in ("pdf", "png"):
            fig.savefig(OUT_DIR / f"{stem}.{ext}")
    else:
        for ext in ("pdf", "png"):
            fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[OK] {stem}.pdf ({(OUT_DIR / f'{stem}.pdf').stat().st_size:,} B)")


def p_zero_exact_bc(tau: float) -> float:
    val, _ = integrate.quad(
        lambda m: (2.0 / math.pi) * math.atan(float(tau) / (2.0 * (1.0 + m))) / ((1.0 + m) * math.log(2.0)),
        0.0, 1.0, epsabs=1e-11, epsrel=1e-11,
    )
    return float(val)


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


def _clean_axes(ax: plt.Axes) -> None:
    """Hide top and right spines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.spines["left"].set_linewidth(0.80)
    ax.spines["bottom"].set_linewidth(0.80)


def _halo(lw: float = 2.6) -> list:
    """White stroke halo behind text labels for legibility."""
    return [pe.withStroke(linewidth=lw, foreground="white")]


# =============================================================================
# Figure 1: Geometry of coarse-grid rounding and physical scale diagram
# (6.70 x 2.38 in, width_ratios=[1.08, 1.12])
# =============================================================================
def build_fig1_hero_precision_trap() -> None:
    fig = plt.figure(figsize=(FULL_W, 2.38))
    gs = GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.08, 1.12], wspace=0.08,
        left=0.012, right=0.988, top=0.865, bottom=0.045,
    )

    # --- Panel (a): Geometry of Coarse-Grid Rounding (upright weight grid) ---
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(-2.22, 2.38)
    ax0.set_ylim(-1.18, 1.62)
    ax0.set_aspect("equal")
    ax0.set_anchor("N")
    ax0.set_xticks([])
    ax0.set_yticks([])
    for sp in ax0.spines.values():
        sp.set_visible(False)
    ax0.set_title("(a) Geometry of Coarse-Grid Rounding", pad=6, fontsize=9.15, fontweight="bold")

    # Upright weight grid (horizontal & vertical lines centered on W_0 = (0, 0))
    for gx in (-1, 0, 1):
        ax0.plot([gx, gx], [-1.05, 1.16], color="#CBD5E0", lw=0.65, alpha=0.78, zorder=1)
    for gy in (-1, 0, 1):
        ax0.plot([-1.16, 1.24], [gy, gy], color="#CBD5E0", lw=0.65, alpha=0.78, zorder=1)
    gxx, gyy = np.meshgrid([-1, 0, 1], [-1, 0, 1])
    ax0.scatter(gxx.ravel(), gyy.ravel(), s=15, color="#94A3B8", alpha=0.80, zorder=2)

    # Upright soft blue-outline +/- 1/2 ULP rounding cell around W_0
    cell = Rectangle((-0.5, -0.5), 1.0, 1.0, facecolor="#EFF6FF", edgecolor=C_RTN,
                     lw=1.0, ls="--", alpha=0.85, zorder=2.2)
    ax0.add_patch(cell)
    ax0.text(-0.10, -0.59, r"$\pm\frac{1}{2}$ ULP cell", fontsize=8.65, color=C_RTN,
             ha="center", va="top", path_effects=_halo(2.4), zorder=6)

    # Slanted protected direction (U_0) and orthogonal update direction (U_0^\perp)
    phi = math.radians(34.0)
    u0 = np.array([math.cos(phi), math.sin(phi)])
    up = np.array([-math.sin(phi), math.cos(phi)])

    # Finite crisp axis rays so lines never collide with margin labels
    u0_a, u0_b = -0.56 * u0, 1.32 * u0
    up_a, up_b = -0.52 * up, 1.24 * up
    ax0.annotate("", xy=(u0_b[0], u0_b[1]), xytext=(u0_a[0], u0_a[1]),
                 arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.10, mutation_scale=8.5,
                                 shrinkA=0, shrinkB=0), zorder=3)
    ax0.plot([up_a[0], up_b[0]], [up_a[1], up_b[1]], color="#64748B", lw=0.95, ls="--", zorder=3)

    # Tiny right-angle marker at W_0 between U_0 and U_0^\perp
    ra = 0.11
    sq = np.array([ra * u0, ra * (u0 + up), ra * up])
    ax0.plot(sq[:, 0], sq[:, 1], color="#64748B", lw=0.72, zorder=3.2)

    ax0.text(u0_b[0] + 0.04, u0_b[1] + 0.06, "Protected\n" + r"direction ($U_0$)",
             fontsize=8.65, color=C_DARK, ha="left", va="center", linespacing=1.02,
             path_effects=_halo(2.4), zorder=7)
    ax0.text(up_b[0] - 0.02, up_b[1] + 0.05, "Orthogonal\n" + r"update ($U_0^\perp$)",
             fontsize=8.65, color="#475569", ha="center", va="bottom", linespacing=1.02,
             path_effects=_halo(2.4), zorder=7)

    # Frozen base weight W_0
    ax0.scatter([0.0], [0.0], s=28, color=C_DARK, edgecolor="white", lw=0.65, zorder=8)
    ax0.text(0.11, -0.11, r"$W_0$", fontsize=8.75, fontweight="bold", color=C_DARK,
             ha="left", va="top", path_effects=_halo(2.5), zorder=9)

    # Intended orthogonal update Delta W inside +/- 1/2 ULP cell
    dw = 0.42 * up
    ax0.annotate("", xy=(dw[0], dw[1]), xytext=(0.0, 0.0),
                 arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=2.10, mutation_scale=10.0,
                                 shrinkA=0, shrinkB=0), zorder=8)
    ax0.scatter([dw[0]], [dw[1]], s=30, color=C_UNF, edgecolor="white", lw=0.65, zorder=9)

    # Fate 3 (Emerald): Unfolded fp32 bank
    ax0.annotate("Unfolded fp32 bank:\n" + r"off-grid, $\sim 10^{-15}$ leak",
                 xy=(dw[0] - 0.05, dw[1] + 0.04), xytext=(-2.18, 0.72),
                 fontsize=8.65, fontweight="bold", color=C_UNF_DARK,
                 ha="left", va="center", linespacing=1.08, path_effects=_halo(2.4),
                 arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=0.95,
                                 connectionstyle="arc3,rad=0.10", shrinkA=2, shrinkB=3), zorder=9)

    # Fate 1 (Blue): Nearest rounding (RTN) snaps back to W_0
    rtn_arc = FancyArrowPatch((dw[0] - 0.04, dw[1] - 0.02), (-0.06, 0.02),
                              connectionstyle="arc3,rad=0.58",
                              arrowstyle="-|>", mutation_scale=9.0,
                              color=C_RTN, lw=1.55, zorder=8.5)
    ax0.add_patch(rtn_arc)
    ax0.annotate("Nearest rounding\n" + r"(RTN): snaps to $W_0$",
                 xy=(-0.27, 0.13), xytext=(-2.18, -0.32),
                 fontsize=8.65, fontweight="bold", color=C_RTN,
                 ha="left", va="center", linespacing=1.08, path_effects=_halo(2.4),
                 arrowprops=dict(arrowstyle="-", color=C_RTN, lw=0.90,
                                 connectionstyle="arc3,rad=-0.12", shrinkA=2, shrinkB=2), zorder=9)

    # Fate 2 (Vermilion jump + Crimson projection onto U_0): Stochastic rounding (SR)
    jump = np.array([0.0, 1.0])
    ax0.annotate("", xy=(jump[0], jump[1]), xytext=(dw[0], dw[1]),
                 arrowprops=dict(arrowstyle="-|>", color=C_SR, lw=1.65, ls="--",
                                 mutation_scale=9.5, shrinkA=2, shrinkB=3), zorder=7.5)
    ax0.scatter([jump[0]], [jump[1]], s=34, color=C_SR, edgecolor="white", lw=0.65, zorder=9)

    proj_len = float(np.dot(jump, u0))
    proj_pt = proj_len * u0
    ax0.plot([jump[0], proj_pt[0]], [jump[1], proj_pt[1]], color=C_LEAK, lw=1.15, ls=":", zorder=6)
    ra_p = 0.095
    drop_dir = (jump - proj_pt) / np.linalg.norm(jump - proj_pt)
    sq_p = np.array([proj_pt - ra_p * u0, proj_pt - ra_p * u0 + ra_p * drop_dir, proj_pt + ra_p * drop_dir])
    ax0.plot(sq_p[:, 0], sq_p[:, 1], color=C_LEAK, lw=0.72, zorder=6)

    ax0.annotate("", xy=(proj_pt[0], proj_pt[1]), xytext=(0.0, 0.0),
                 arrowprops=dict(arrowstyle="-|>", color=C_LEAK, lw=2.30, mutation_scale=10.5,
                                 shrinkA=2, shrinkB=0), zorder=8.2)
    ax0.annotate("Stochastic rounding (SR):\n" + r"grid jump leaks into $U_0$",
                 xy=(proj_pt[0] * 0.78, proj_pt[1] * 0.78 - 0.03), xytext=(0.56, -0.60),
                 fontsize=8.65, fontweight="bold", color=C_LEAK,
                 ha="left", va="center", linespacing=1.08, path_effects=_halo(2.4),
                 arrowprops=dict(arrowstyle="-|>", color=C_LEAK, lw=0.95,
                                 connectionstyle="arc3,rad=0.10", shrinkA=2, shrinkB=3), zorder=9)

    # --- Panel (b): Two-Tier Physical Grid-Interval Scale Diagram (8B LLM) ---
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_xlim(0.0, 10.6)
    ax1.set_ylim(0.0, 5.45)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_visible(False)
    ax1.set_title("(b) Update Scale vs. Weight-Grid Spacing (8B LLM)", pad=6, fontsize=9.15, fontweight="bold")

    # Subtle context subtitle centered above top grid strip
    x_c = 5.35
    dx_ulp = 3.15
    x_l, x_r = x_c - dx_ulp, x_c + dx_ulp

    ax1.text(x_c, 5.18, r"Grid levels near typical weight $|W_{ij}| \approx 0.02$",
             fontsize=8.65, color="#475569", ha="center", va="center")

    # ---- Tier 1: FP8 grid interval (y = 3.84) ----
    y1 = 3.84
    ax1.plot([1.45, 9.35], [y1, y1], color="#64748B", lw=1.05, zorder=2)
    ax1.text(0.08, y1, "FP8\ngrid", fontsize=8.65, fontweight="bold", color=C_LEAK,
             ha="left", va="center", linespacing=1.00)

    for xt in (x_l, x_c, x_r):
        ax1.plot([xt, xt], [y1 - 0.20, y1 + 0.20], color=C_LEAK if xt != x_c else C_DARK,
                 lw=1.35 if xt != x_c else 1.55, zorder=3)
    ax1.scatter([x_c], [y1], s=26, color=C_DARK, edgecolor="white", lw=0.6, zorder=5)
    ax1.text(x_c - 0.16, y1 + 0.24, r"$W_0$", fontsize=8.65, fontweight="bold", color=C_DARK,
             ha="right", va="bottom")

    # Bracket spanning [W_0, W_0 + 1 FP8 ULP]
    yb1 = y1 + 0.50
    ax1.plot([x_c, x_c], [y1 + 0.22, yb1 + 0.06], color="#94A3B8", lw=0.65, ls=":", zorder=2)
    ax1.plot([x_r, x_r], [y1 + 0.22, yb1 + 0.06], color="#94A3B8", lw=0.65, ls=":", zorder=2)
    ax1.annotate("", xy=(x_r, yb1), xytext=(x_c, yb1),
                 arrowprops=dict(arrowstyle="<->", color=C_LEAK, lw=1.0, shrinkA=0, shrinkB=0), zorder=4)
    ax1.text(0.5 * (x_c + x_r), yb1 + 0.09, r"$1.95{\times}10^{-3}$ (651$\times$ step)",
             fontsize=8.65, fontweight="bold", color=C_LEAK, ha="center", va="bottom")

    # Exact 1/16 neighborhood bracket around W_0 on FP8 strip (+/- 1 bf16 ULP)
    z_half = dx_ulp / 16.0  # exact 16x zoom ratio
    ax1.add_patch(Rectangle((x_c - z_half, y1 - 0.14), 2.0 * z_half, 0.28,
                            facecolor="#DBEAFE", edgecolor=C_RTN, lw=0.85, zorder=3.5))

    # ---- Subtle 16x zoom guide lines from Tier 1 to Tier 2 ----
    y2 = 2.10
    ax1.plot([x_c - z_half, x_l], [y1 - 0.16, y2 + 0.28], color="#94A3B8", lw=0.85, ls="--", zorder=1.5)
    ax1.plot([x_c + z_half, x_r], [y1 - 0.16, y2 + 0.28], color="#94A3B8", lw=0.85, ls="--", zorder=1.5)
    ax1.text(3.75, 3.34, r"16$\times$ zoom", fontsize=8.65, color="#475569", style="italic",
             ha="right", va="center", path_effects=_halo(2.2))

    # ---- Tier 2: bf16 grid interval (y = 2.10) ----
    ax1.plot([1.45, 9.35], [y2, y2], color="#64748B", lw=1.05, zorder=2)
    ax1.text(0.08, y2, "bf16\ngrid", fontsize=8.65, fontweight="bold", color=C_RTN,
             ha="left", va="center", linespacing=1.00)

    # Subtle +/- 1/2 ULP dead-zone interval around W_0
    x_hl, x_hr = x_c - 0.5 * dx_ulp, x_c + 0.5 * dx_ulp
    ax1.add_patch(Rectangle((x_hl, y2 - 0.18), dx_ulp, 0.36,
                            facecolor="#EFF6FF", edgecolor=C_RTN, lw=0.85, ls="--", zorder=2.5))
    ax1.text(x_hl + 0.06, y2 - 0.28, r"$-\frac{1}{2}$ ULP", fontsize=8.65, color=C_RTN, ha="center", va="top")
    ax1.text(x_hr - 0.06, y2 - 0.28, r"$+\frac{1}{2}$ ULP", fontsize=8.65, color=C_RTN, ha="center", va="top")

    for xt in (x_l, x_c, x_r):
        ax1.plot([xt, xt], [y2 - 0.22, y2 + 0.22], color=C_RTN if xt != x_c else C_DARK,
                 lw=1.35 if xt != x_c else 1.55, zorder=3)
    ax1.scatter([x_c], [y2], s=26, color=C_DARK, edgecolor="white", lw=0.6, zorder=6)

    # Real AdamW LoRA step (3e-6 = 1/40.7 of bf16 ULP) sitting deep inside dead zone
    dx_step = dx_ulp / 40.7
    ax1.plot([x_c, x_c + dx_step], [y2, y2], color=C_UNF, lw=3.0, zorder=7)
    ax1.scatter([x_c + dx_step], [y2], s=28, color=C_UNF, edgecolor="white", lw=0.5, zorder=8)
    ax1.annotate("AdamW LoRA step\n" + r"($3{\times}10^{-6}$)",
                 xy=(x_c + dx_step, y2 + 0.14), xytext=(x_c + 0.05, y2 + 0.74),
                 fontsize=8.65, fontweight="bold", color=C_UNF_DARK, ha="center", va="center",
                 linespacing=0.98, path_effects=_halo(2.4),
                 arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=0.90, shrinkA=2, shrinkB=2), zorder=9)

    # bf16 spacing bracket below right half [W_0, W_0 + 1 bf16 ULP]
    yb2 = y2 - 0.88
    ax1.plot([x_c, x_c], [y2 - 0.22, yb2 - 0.06], color="#94A3B8", lw=0.65, ls=":", zorder=2)
    ax1.plot([x_r, x_r], [y2 - 0.22, yb2 - 0.06], color="#94A3B8", lw=0.65, ls=":", zorder=2)
    ax1.annotate("", xy=(x_r, yb2), xytext=(x_c, yb2),
                 arrowprops=dict(arrowstyle="<->", color=C_RTN, lw=1.0, shrinkA=0, shrinkB=0), zorder=4)
    ax1.text(0.5 * (x_c + x_r), yb2 - 0.08, r"$1.22{\times}10^{-4}$ (41$\times$ step)",
             fontsize=8.65, fontweight="bold", color=C_RTN, ha="center", va="top")

    # ---- Tier 3: Unfolded fp32 resolution strip below (y = 0.34) ----
    y3 = 0.34
    ax1.plot([1.45, 2.65], [y3, y3], color=C_UNF, lw=1.35, zorder=3)
    for ft in np.linspace(1.48, 2.62, 23):
        ax1.plot([ft, ft], [y3 - 0.08, y3 + 0.08], color=C_UNF, lw=0.55, alpha=0.85, zorder=3)
    ax1.text(0.08, y3, "fp32", fontsize=8.65, fontweight="bold", color=C_UNF_DARK, ha="left", va="center")
    ax1.text(2.85, y3, r"fp32 grid ($1.86{\times}10^{-9}$, 1,611$\times$ finer)",
             fontsize=8.65, fontweight="bold", color=C_UNF_DARK, ha="left", va="center")

    save_both(fig, "fig1_hero_precision_trap")


# =============================================================================
# Figure 2: 858-layer laws, broken-axis noise, and block correlation
# (6.70 x 2.40 in, 3 panels with wide (a)-(b) gutter and broken y-axis)
# =============================================================================
def build_fig2_universal_laws_858() -> None:
    all_data = {name: json.loads(p.read_text(encoding="utf-8")) for name, p in RAW_LAW2_FILES.items()}
    corr_doc = json.loads(CORRELATED_ROUNDING_FILE.read_text(encoding="utf-8"))
    corr_sec = corr_doc.get("correlated_rounding") or corr_doc["honest_correlated_rounding"]
    ms = corr_sec["models_simulated_clean_bos_disk_cache"]

    fig = plt.figure(figsize=(FULL_W, 2.40))
    # Explicit asymmetric gutters: generous (a)->(b) room for broken y-label + ticks
    y_bot, y_top = 0.205, 0.785
    h_full = y_top - y_bot
    ax0 = fig.add_axes([0.068, y_bot, 0.228, h_full])

    gap_b = 0.030
    h_b_bot = 0.118
    h_b_top = h_full - h_b_bot - gap_b
    ax1_bot = fig.add_axes([0.416, y_bot, 0.236, h_b_bot])
    ax1_top = fig.add_axes([0.416, y_bot + h_b_bot + gap_b, 0.236, h_b_top], sharex=ax1_bot)

    ax2 = fig.add_axes([0.746, y_bot, 0.242, h_full])

    for ax in (ax0, ax1_top, ax1_bot, ax2):
        _clean_axes(ax)

    # --- Panel (a): Nearest-Rounding Erasure (858 Layers) ---
    tau_grid = np.logspace(-3.3, 3.15, 180)
    bc_curve = np.array([p_zero_exact_bc(t) * 100.0 for t in tau_grid])
    ax0.plot(tau_grid, bc_curve, color=C_DARK, lw=1.70, zorder=5)

    for name, d in all_data.items():
        col, mk = MODEL_STYLE[name]
        recs = [r for r in d["all_layers_law2"]["frexp_all_layers"]["records"] if r["tau_p"] > 0 and r["p"] <= 14]
        ax0.scatter([r["tau_p"] for r in recs], [r["rtn_zero_frac"] * 100.0 for r in recs],
                    s=12, color=col, marker=mk, edgecolors="white", linewidths=0.28, alpha=0.75, zorder=4)

    adamw_bf_taus, adamw_bf_ys = [], []
    adamw_fp_taus, adamw_fp_ys = [], []
    for idx_m, name in enumerate(("Qwen2.5-7B", "Qwen3.5-9B", "Llama-3.1-8B")):
        col, mk = MODEL_STYLE[name]
        ad = all_data[name]["fp8_cl4_svd_ef"]["real_adamw_benford_cauchy"]
        t_bf, y_bf = ad["bf16_unscaled_1x_median_tau7"], ad["bf16_unscaled_1x_mean_emp_pct"]
        t_fp, y_fp = ad["ocp_fp8_unscaled_1x_median_tau3"], ad["ocp_fp8_unscaled_1x_mean_emp_pct"]
        adamw_bf_taus.append(t_bf)
        adamw_bf_ys.append(y_bf)
        adamw_fp_taus.append(t_fp)
        adamw_fp_ys.append(y_fp)
        ax0.scatter([t_bf, t_fp], [y_bf, y_fp], s=58, color="white", marker=mk, zorder=7 + idx_m * 0.1)
        ax0.scatter([t_bf, t_fp], [y_bf, y_fp], s=36, color=col, marker=mk,
                    edgecolors=C_DARK, linewidths=0.85, alpha=0.95, zorder=8 + idx_m * 0.1)

    ax0.axvspan(10, 80, color="#F1F5F9", alpha=0.85, zorder=0)
    ax0.axvspan(180, 1250, color="#FEF2F2", alpha=0.72, zorder=0)
    ax0.text(28, 2.5, "bf16", fontsize=8.65, color="#475569", ha="center", va="bottom")
    ax0.text(470, 2.5, "FP8", fontsize=8.65, color=C_LEAK, ha="center", va="bottom")

    ax0.text(7.0e-4, 108.5, "Benford–Cauchy\n" + r"Eq. 6 ($R^2{\geq}0.999$)",
             fontsize=8.65, color=C_DARK, fontweight="bold", ha="left", va="top", linespacing=1.02)

    ax0.annotate("Real 1× AdamW\nbf16: 92–93%",
                 xy=(float(np.min(adamw_bf_taus)) * 0.72, float(np.mean(adamw_bf_ys)) + 0.5),
                 xytext=(5.8e-4, 61.5),
                 fontsize=8.50, color=C_DARK, fontweight="bold",
                 ha="left", va="center", linespacing=1.04, path_effects=_halo(2.4),
                 arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=0.85,
                                 connectionstyle="arc3,rad=-0.16", shrinkA=2, shrinkB=3), zorder=9)
    ax0.annotate("FP8:\n99.3–99.5%",
                 xy=(float(np.mean(adamw_fp_taus)), float(np.mean(adamw_fp_ys)) - 3.0),
                 xytext=(1050.0, 36.0),
                 fontsize=8.55, color=C_LEAK, fontweight="bold",
                 ha="right", va="center", linespacing=1.04, path_effects=_halo(2.4),
                 arrowprops=dict(arrowstyle="-|>", color=C_LEAK, lw=0.85,
                                 connectionstyle="arc3,rad=-0.12", shrinkA=2, shrinkB=3), zorder=9)

    ax0.set_xscale("log")
    ax0.set_xlim(4.5e-4, 1.6e3)
    ax0.set_ylim(-4, 112)
    ax0.set_xticks([1e-3, 1e-1, 1e1, 1e3])
    ax0.set_yticks([0, 25, 50, 75, 100])
    ax0.set_xlabel(r"Grid-to-update ratio $\tau_p$")
    ax0.set_ylabel("Updates erased by RTN (%)")
    ax0.set_title("(a) Nearest-Rounding Erasure (858 Layers)", pad=6, fontsize=8.80, x=0.46)
    ax0.grid(True, which="major")

    # --- Panel (b): Subspace Noise vs. Grid Ratio (Broken y-axis //) ---
    for name, d in all_data.items():
        _, mk = MODEL_STYLE[name]
        recs = sorted([r for r in d["all_layers_law2"]["frexp_all_layers"]["records"] if r["tau_p"] >= 0.30],
                      key=lambda r: r["tau_p"])
        xs = [r["tau_p"] for r in recs]
        ax1_top.scatter(xs, [r["sr_D_raw"] for r in recs], s=14, color=C_SR, marker=mk,
                        edgecolors=C_DARK, linewidths=0.28, alpha=0.86, zorder=4)
        ax1_top.plot(xs, [r["rtn_D_raw"] for r in recs], color=C_RTN, lw=1.05, alpha=0.60, zorder=2)
        unf_pts = [(r["tau_p"], r["unfolded_drift_over_orth"])
                   for r in recs if r.get("unfolded_drift_over_orth") is not None]
        if unf_pts:
            ax1_bot.scatter([u[0] for u in unf_pts], [u[1] for u in unf_pts], s=26, color=C_UNF,
                            marker=mk, edgecolors=C_DARK, linewidths=0.35, alpha=0.95, zorder=5)

    tx = np.logspace(0.4, 2.95, 50)
    ax1_top.plot(tx, 0.36 * tx, color=C_SR, lw=1.30, ls="--", zorder=3)

    for ax_sub in (ax1_top, ax1_bot):
        ax_sub.axvspan(10, 80, color="#F1F5F9", alpha=0.85, zorder=0)
        ax_sub.axvspan(180, 1250, color="#FEF2F2", alpha=0.72, zorder=0)

    # Place bf16 / FP8 band tags cleanly below the descending blue RTN curve
    ax1_top.text(28, 5.2e-4, "bf16", fontsize=8.65, color="#475569", ha="center", va="bottom")
    ax1_top.text(520, 5.2e-4, "FP8", fontsize=8.65, color=C_LEAK, ha="center", va="bottom")

    ax1_top.text(0.34, 1.55e4, "PM-SR (slope 1.07,\n289–317× in FP8)",
                 fontsize=8.65, color=C_SR, fontweight="bold", va="top", ha="left", linespacing=1.04,
                 path_effects=_halo(2.2))
    ax1_top.annotate("RTN (erased)", xy=(38.0, 0.14), xytext=(240.0, 0.85),
                     fontsize=8.65, color=C_RTN, fontweight="bold", ha="center", va="center",
                     path_effects=_halo(2.2),
                     arrowprops=dict(arrowstyle="-|>", color=C_RTN, lw=0.85,
                                     connectionstyle="arc3,rad=0.14", shrinkA=2, shrinkB=2))

    ax1_bot.axhline(9.15e-14, color=C_UNF, lw=1.25, ls="--", alpha=0.92, zorder=3)
    ax1_bot.text(0.42, 2.3e-13, r"Unfolded fp32 ($<10^{-13}$)",
                 fontsize=8.65, color=C_UNF_DARK, fontweight="bold", ha="left", va="bottom",
                 path_effects=_halo(2.2))

    ax1_top.set_xscale("log")
    ax1_top.set_yscale("log")
    ax1_top.set_xlim(0.28, 1.5e3)
    ax1_top.set_ylim(3.5e-4, 2.4e4)
    ax1_top.set_yticks([1e-2, 1e0, 1e2])
    ax1_top.spines["bottom"].set_visible(False)
    ax1_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax1_top.grid(True, which="major")
    ax1_top.set_title("(b) Subspace Noise vs. Grid Ratio", pad=6, fontsize=8.65, x=0.43)

    ax1_bot.set_xscale("log")
    ax1_bot.set_yscale("log")
    ax1_bot.set_xlim(0.28, 1.5e3)
    ax1_bot.set_ylim(5.5e-15, 1.2e-12)
    ax1_bot.set_yticks([1e-13])
    ax1_bot.set_xticks([1e0, 1e1, 1e2, 1e3])
    ax1_bot.set_xlabel(r"Grid-to-update ratio $\tau_p$")
    ax1_bot.grid(True, which="major")

    # Crisp diagonal // break marks on left edge of broken y-axis
    d_x = 0.028
    d_y_top = 0.042
    d_y_bot = 0.150
    for x_pos in (0.0,):
        ax1_top.plot((x_pos - d_x, x_pos + d_x), (-d_y_top, d_y_top),
                     transform=ax1_top.transAxes, color="#334155", lw=0.95, clip_on=False, zorder=10)
        ax1_bot.plot((x_pos - d_x, x_pos + d_x), (1.0 - d_y_bot, 1.0 + d_y_bot),
                     transform=ax1_bot.transAxes, color="#334155", lw=0.95, clip_on=False, zorder=10)

    # Compact two-line plain y-label centered across combined broken-axis height with generous gutter
    ax1_top.set_ylabel("Protected-subspace\nnoise (Eq. 7)", labelpad=2, linespacing=1.02)
    ax1_top.yaxis.set_label_coords(-0.29, 0.34)

    # --- Panel (c): Block-Correlated Rounding (k_0 = 128) ---
    bs_all = np.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=np.float64)
    bs_sim = np.array([2, 4, 8, 16, 32, 64, 128], dtype=np.float64)
    mp = np.array([(1.0 - math.sqrt(b / 128.0)) ** 2 * 100.0 for b in bs_all])

    gsw_vals = np.array([
        [ms[t]["by_block_size"][str(int(b))]["gsw_achieved_over_indep_sr"] * 100.0 for b in bs_sim]
        for t in ("qwen35_9b", "llama8b", "qwen7b")
    ])
    grd_vals = np.array([
        [ms[t]["by_block_size"][str(int(b))]["greedy_exact_M200_over_indep_sr"] * 100.0 for b in bs_sim]
        for t in ("qwen35_9b", "llama8b", "qwen7b")
    ])

    ax2.fill_between(bs_sim, gsw_vals.min(axis=0), gsw_vals.max(axis=0), color="#FEE2E2", alpha=0.55, zorder=1)
    ax2.plot(bs_sim, gsw_vals.mean(axis=0), color=C_LEAK, lw=1.45, ls="-.", marker="o", markersize=2.8, zorder=3)

    ax2.fill_between(bs_sim, grd_vals.min(axis=0), grd_vals.max(axis=0), color="#FEF3C7", alpha=0.60, zorder=1)
    ax2.plot(bs_sim, grd_vals.mean(axis=0), color=C_GREEDY, lw=1.45, ls=":", marker="s", markersize=2.8, zorder=3)

    ax2.plot(bs_all[1:], mp[1:], color=C_DARK, lw=1.35, ls="--", zorder=5)

    for tag in ("ministral3_8b", "llama8b", "qwen7b", "qwen35_9b"):
        label = TAG_TO_LABEL[tag]
        col, mk = MODEL_STYLE[label]
        eq4 = all_data[label]["all_layers_law2"]["real_weight_block_correlated_eq4"]["by_block_size"]
        ys = np.array([100.0] + [eq4[str(int(b))]["real_w_eq4_over_indep_sr"] * 100.0 for b in bs_all[1:]])
        ax2.plot(bs_all, ys, color=col, marker=mk, markersize=3.1, markeredgecolor="white",
                 markeredgewidth=0.35, lw=1.30, alpha=0.94, zorder=4)

    ax2.plot([16, 16], [0, 100], color="#94A3B8", lw=0.80, ls=":", zorder=2)

    ax2.text(20.0, 106.0, "GSW (64–71%)", fontsize=8.35, color=C_LEAK, fontweight="bold",
             ha="center", va="bottom", path_effects=_halo(2.2))
    ax2.annotate("Greedy\n(52–59%)", xy=(26.0, 81.5), xytext=(24.0, 62.5),
                 fontsize=8.15, color=C_GREEDY, fontweight="bold", ha="center", va="center",
                 linespacing=0.94, path_effects=_halo(2.2),
                 arrowprops=dict(arrowstyle="-|>", color=C_GREEDY, lw=0.80, shrinkA=2, shrinkB=2))
    ax2.annotate("MP edge", xy=(48.0, 15.5), xytext=(158.0, 30.5),
                 fontsize=8.20, color=C_DARK, fontweight="bold", ha="right", va="center",
                 path_effects=_halo(2.2),
                 arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=0.80,
                                 connectionstyle="arc3,rad=0.14", shrinkA=2, shrinkB=2))
    # Placed strictly below y=0 and left of x=64 so zero curve/marker collision
    ax2.annotate("Thm. 2 floor (15–38%)", xy=(16.0, 13.0), xytext=(1.05, -20.0),
                 fontsize=8.30, color=C_DARK, fontweight="bold",
                 ha="left", va="bottom", path_effects=_halo(2.2),
                 arrowprops=dict(arrowstyle="-|>", color="#475569", lw=0.80,
                                 connectionstyle="arc3,rad=0.16", shrinkA=2, shrinkB=3))

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 4, 16, 128])
    ax2.set_xticklabels(["1", "4", "16", "128"])
    ax2.set_xticks([2, 8, 32, 64], minor=True)
    ax2.set_xticklabels([], minor=True)
    ax2.set_xlim(0.82, 165)
    ax2.set_ylim(-23.0, 125.0)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Correlation block width")
    ax2.set_ylabel("Remaining SR leakage (%)")
    ax2.set_title(r"(c) Block-Correlated Rounding ($k_0{=}128$)", pad=6, fontsize=8.55, x=0.40)
    ax2.grid(True, which="major")

    # Clean 4-model shared top legend (curves directly labeled on panels)
    shared_handles = [
        Line2D([0], [0], color=MODEL_STYLE[nm][0], marker=MODEL_STYLE[nm][1], lw=1.4,
               markersize=4.8, markeredgecolor="white", markeredgewidth=0.35, label=nm)
        for nm in ("Qwen3.5-9B", "Ministral-3-8B", "Llama-3.1-8B", "Qwen2.5-7B")
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=4,
        frameon=False,
        fontsize=8.65,
        handlelength=1.25,
        handletextpad=0.30,
        columnspacing=1.10,
        borderpad=0.05,
    )

    save_both(fig, "fig2_universal_laws_858")


# =============================================================================
# Figure 3: Activation isolation and FP8 retention-KL frontier
# (6.70 x 2.38 in, width_ratios=[0.96, 1.16])
# =============================================================================
def build_fig3_isolation_and_fp8_pareto() -> None:
    models = [("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"), ("qwen35_9b", "Qwen3.5-9B")]
    opt1 = {t: json.loads((ISOLATION_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}
    p2 = {t: json.loads((WEIGHT_LAWS_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}
    colab = {t: json.loads((FP8_EXPORTS_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}
    cmain = {t: json.loads((STRESS_LATENCY_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(FULL_W, 2.38),
        gridspec_kw={"wspace": 0.27, "width_ratios": [0.96, 1.16]},
    )
    fig.subplots_adjust(top=0.865, bottom=0.205, left=0.095, right=0.985)
    _clean_axes(ax0)
    _clean_axes(ax1)

    # --- Panel (a): Activation vs. Weight-Rounding KL (bf16) ---
    x = np.arange(len(models))
    w = 0.24
    act_fl = [opt1[t]["pillar_1c_base_isolation"]["pairwise_kl"]["pure_activation_floor_ActFp32_vs_ActBf16"]["kl_vocab_mean"] for t, _ in models]
    sr_k10 = [opt1[t]["pillar_1a_long_horizon"]["act_fp32_isolation_summary"]["K10"]["sr_KLv_ActFp32"] for t, _ in models]
    unf_k10 = [opt1[t]["pillar_1a_long_horizon"]["act_fp32_isolation_summary"]["K10"]["unfolded_KLv_ActFp32"] for t, _ in models]

    ax0.bar(x - w, act_fl, width=w, color="#94A3B8", edgecolor=C_DARK, linewidth=0.55,
            label=r"bf16 act. floor (frozen $W_0$)", zorder=3)
    ax0.bar(x, sr_k10, width=w, color=C_SR, edgecolor=C_DARK, linewidth=0.55,
            label="bf16 SR fold (fp32 act.)", zorder=3)
    ax0.bar(x + w, unf_k10, width=w, color=C_UNF, edgecolor=C_DARK, linewidth=0.55,
            label="Unfolded fp32 (fp32 act.)", zorder=3)

    for i in range(len(models)):
        ratio = sr_k10[i] / unf_k10[i]
        xl = x[i]
        xr = x[i] + w
        yb = sr_k10[i] * 2.55
        ax0.plot([xl, xl, xr, xr], [sr_k10[i] * 1.32, yb, yb, unf_k10[i] * 1.65],
                 color=C_SR, lw=1.05, zorder=5)
        ax0.text(x[i] + 0.5 * w, yb * 1.24, f"{ratio:.1f}×",
                 fontsize=8.60, fontweight="bold", color=C_SR, ha="center", va="bottom")

    ax0.annotate("666–790×\nbf16 floor",
                 xy=(0 - w + 0.12, act_fl[0] * 0.22), xytext=(0.14, 0.011),
                 fontsize=8.55, color="#334155", fontweight="bold", ha="left", va="center",
                 linespacing=1.02, path_effects=_halo(2.2),
                 arrowprops=dict(arrowstyle="-|>", color="#475569", lw=0.90,
                                 connectionstyle="arc3,rad=-0.16", shrinkA=2, shrinkB=2))

    ax0.set_yscale("log")
    ax0.set_xlim(-0.52, 2.52)
    ax0.set_ylim(4e-6, 16.0)
    ax0.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0])
    ax0.set_yticklabels([r"$10^{-5}$", "", r"$10^{-3}$", "", r"$10^{-1}$", ""])
    ax0.set_xticks(x)
    ax0.set_xticklabels(["Qwen2.5-7B", "Llama-3.1-8B", "Qwen3.5-9B"], fontsize=8.45)
    ax0.set_ylabel("Output KL divergence\n" + r"$D_{\mathrm{KL}}^{\mathrm{voc}}$ (nats)", linespacing=1.04)
    ax0.set_title("(a) Activation vs. Weight-Rounding KL (bf16)", pad=7, fontsize=9.00)
    ax0.grid(True, which="major", axis="y")

    ax0.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E0",
               framealpha=0.96, fontsize=8.25, handlelength=0.85, handletextpad=0.30,
               borderpad=0.25, labelspacing=0.20)

    # --- Panel (b): Update Retention vs. Output KL (FP8, 100 steps) ---
    regimes = [
        ("Per-step RTN", "rec_rtn", C_SKY_TXT, "o"),
        ("PM-RTN", "pm_rtn", C_RTN, "s"),
        ("Unfolded fp32 (ours)", "unfolded", C_UNF, "*"),
        ("PM-SR", "pm_sr", C_SR, "o"),
        ("PM-EF", "ef_cast", C_EF, "D"),
        ("PM-Dither", "fd", C_FD, "^"),
        ("Per-step SR", "rec_sr", C_LEAK, "s"),
    ]
    data_pts = {rkey: [] for _, rkey, _, _ in regimes}
    for t, _ in models:
        af_p2 = p2[t]["fp8_k100_ef_and_actfp32"]["act_fp32_at_k100"]
        unf_p2 = af_p2["fp8_unfolded_fp32_bank"]["mmlu_kl_vocab_vs_fp8_base"]
        unf_cb = colab[t]["fp8_unfolded_fp32_bank_k100"]["act_fp32"]["mmlu_kl_vocab_vs_fp8_base"]
        c1 = cmain[t]["pillar_c1_fp8_and_master"]["fp8_continual_k100"]

        data_pts["rec_rtn"].append((af_p2["fp8_recursive_rtn"]["mmlu_kl_vocab_vs_fp8_base"] / unf_p2,
                                    c1["fp8_recursive_rtn"]["100"]["weight_probe_alpha"]))
        data_pts["pm_rtn"].append((af_p2["fp8_persistent_master_ef"]["mmlu_kl_vocab_vs_fp8_base"] / unf_p2,
                                   p2[t]["fp8_k100_ef_and_actfp32"]["fp8_persistent_master_ef_k100"]["100"]["weight_probe_alpha"]))
        data_pts["unfolded"].append((1.0, colab[t]["fp8_unfolded_fp32_bank_k100"]["probe_set"]["alpha"]))
        data_pts["pm_sr"].append((af_p2["fp8_persistent_master_sr"]["mmlu_kl_vocab_vs_fp8_base"] / unf_p2,
                                  c1["fp8_persistent_master_sr"]["100"]["weight_probe_alpha"]))
        data_pts["ef_cast"].append((colab[t]["fp8_ef_cast_genuine"]["act_fp32_at_k100"]["mmlu_kl_vocab_vs_fp8_base"] / unf_cb,
                                    colab[t]["fp8_ef_cast_genuine"]["horizons"]["100"]["instantaneous_probe_set"]["alpha"]))
        data_pts["fd"].append((colab[t]["fp8_frozen_dither"]["act_fp32_at_k100"]["mmlu_kl_vocab_vs_fp8_base"] / unf_cb,
                               colab[t]["fp8_frozen_dither"]["horizons"]["100"]["probe_set"]["alpha"]))
        data_pts["rec_sr"].append((af_p2["fp8_recursive_sr"]["mmlu_kl_vocab_vs_fp8_base"] / unf_p2,
                                   c1["fp8_recursive_sr"]["100"]["weight_probe_alpha"]))

    # Subtle lower-left rounding dead zone tint (alpha < 0.35, x < 1.0)
    ax1.add_patch(Rectangle((0.014, -0.08), 0.986, 0.43,
                            facecolor="#EFF6FF", edgecolor="none", alpha=0.68, zorder=0))
    ax1.plot([0.014, 1.0], [0.35, 0.35], color="#93C5FD", lw=0.75, ls="--", zorder=1)
    ax1.text(0.017, 0.385, "Rounding dead zone (erased)",
             fontsize=8.15, color="#1E40AF", style="italic", ha="left", va="bottom",
             path_effects=_halo(2.0), zorder=5)

    ax1.axvline(1.0, color=C_UNF, lw=0.85, ls=":", alpha=0.75, zorder=1)
    ax1.axhline(1.0, color="#CBD5E0", lw=0.80, ls=":", zorder=1)
    ax1.annotate("1× (unfolded ref.)",
                 xy=(0.95, 0.72), xytext=(0.68, 0.72),
                 fontsize=8.35, color=C_UNF_DARK, style="italic", ha="right", va="center",
                 path_effects=_halo(2.0),
                 arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=0.80, shrinkA=2, shrinkB=2), zorder=5)

    stats_3b = {}
    for _, rkey, rcol, rmk in regimes:
        xs = np.array([p[0] for p in data_pts[rkey]], dtype=np.float64)
        ys = np.array([p[1] for p in data_pts[rkey]], dtype=np.float64)
        gx = float(math.exp(float(np.mean(np.log(xs)))))
        my = float(np.mean(ys))
        stats_3b[rkey] = (gx, my, float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max()))

        ax1.scatter(xs, ys, s=15, color=rcol, marker="o", alpha=0.22, linewidths=0.0, zorder=3)

        xerr = [[gx - float(xs.min())], [float(xs.max()) - gx]]
        yerr = [[my - float(ys.min())], [float(ys.max()) - my]]
        if (float(xs.max()) - float(xs.min()) > 1e-6) or (float(ys.max()) - float(ys.min()) > 1e-6):
            ax1.errorbar([gx], [my], xerr=xerr, yerr=yerr, fmt="none", ecolor=rcol,
                         elinewidth=1.05, capsize=2.0, capthick=0.90, alpha=0.82, zorder=4)

        if rkey == "unfolded":
            ax1.scatter([gx], [my], s=125, color=rcol, marker="*",
                        edgecolor=C_DARK, linewidths=0.55, zorder=8)
        elif rkey == "ef_cast":
            ax1.scatter([gx], [my], s=66, color=rcol, marker="D",
                        edgecolor="white", linewidths=0.65, zorder=6)
        elif rkey == "pm_sr":
            ax1.scatter([gx], [my], s=32, color=rcol, marker="o",
                        edgecolor="white", linewidths=0.60, zorder=7)
        else:
            ax1.scatter([gx], [my], s=44, color=rcol, marker=rmk,
                        edgecolor="white", linewidths=0.65, zorder=6)

    # Clean unified regime labels with zero collisions
    ax1.text(stats_3b["rec_rtn"][0] * 1.15, 0.105, "Per-step RTN",
             fontsize=8.55, color=C_SKY_TXT, fontweight="bold", ha="center", va="bottom",
             path_effects=_halo(2.2))
    ax1.text(stats_3b["pm_rtn"][0] * 1.52, 0.22, "PM-RTN",
             fontsize=8.55, color=C_RTN, fontweight="bold", ha="left", va="center",
             path_effects=_halo(2.2))

    ax1.text(0.019, 1.12, "Unfolded fp32 (ours)",
             fontsize=8.65, color=C_UNF_DARK, fontweight="bold", ha="left", va="bottom",
             path_effects=_halo(2.2))

    ax1.annotate("PM-Dither",
                 xy=(stats_3b["fd"][0] * 1.04, 1.035), xytext=(250.0, 1.165),
                 fontsize=8.60, color=C_FD, fontweight="bold", ha="right", va="center",
                 path_effects=_halo(2.2),
                 arrowprops=dict(arrowstyle="-|>", color=C_FD, lw=0.85,
                                 connectionstyle="arc3,rad=0.10", shrinkA=2, shrinkB=2))
    ax1.annotate("PM-SR",
                 xy=(stats_3b["pm_sr"][0] * 0.90, 0.965), xytext=(4.8, 0.78),
                 fontsize=8.60, color=C_SR, fontweight="bold", ha="right", va="center",
                 path_effects=_halo(2.2),
                 arrowprops=dict(arrowstyle="-|>", color=C_SR, lw=0.85,
                                 connectionstyle="arc3,rad=-0.12", shrinkA=2, shrinkB=2))
    ax1.annotate("PM-EF",
                 xy=(stats_3b["ef_cast"][0] * 1.04, 0.945), xytext=(22.0, 0.45),
                 fontsize=8.60, color=C_EF, fontweight="bold", ha="center", va="top",
                 path_effects=_halo(2.2),
                 arrowprops=dict(arrowstyle="-|>", color=C_EF, lw=0.85, shrinkA=2, shrinkB=2))

    ax1.annotate("Per-step SR\n(77–121×)",
                 xy=(stats_3b["rec_sr"][0], 0.955), xytext=(105.0, 0.62),
                 fontsize=8.60, color=C_LEAK, fontweight="bold", ha="center", va="top",
                 linespacing=1.02, path_effects=_halo(2.2),
                 arrowprops=dict(arrowstyle="-|>", color=C_LEAK, lw=0.85, shrinkA=2, shrinkB=2))

    ax1.text(270.0, -0.02, "3-LLM mean, min–max bars", fontsize=8.45, color="#64748B",
             ha="right", va="bottom", style="italic")

    ax1.set_xscale("log")
    ax1.set_xlim(0.014, 300.0)
    ax1.set_ylim(-0.08, 1.28)
    ax1.set_xticks([0.03, 0.1, 1, 10, 100])
    ax1.set_xticklabels(["0.03×", "0.1×", "1×", "10×", "100×"])
    ax1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax1.set_yticklabels(["0.0", "0.25", "0.50", "0.75", "1.0"])
    ax1.set_xlabel("Output KL shift vs. unfolded (fp32 activations)")
    ax1.set_ylabel(r"Update retention $\alpha$")
    ax1.set_title("(b) Update Retention vs. Output KL (FP8, 100 steps)", pad=7, fontsize=9.00)
    ax1.grid(True, which="major")

    save_both(fig, "fig3_isolation_and_fp8_pareto")


# =============================================================================
# Figure 4: Continual frontier on Dolly-15k and FP8 CL4 (Table 2 parity)
# (6.70 x 2.40 in, Panel (a) broken y-axis + Panel (b) broken log x-axis)
# =============================================================================
def build_fig4_continual_frontier() -> None:
    models = [("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"), ("qwen35_9b", "Qwen3.5-9B")]
    opt1 = {t: json.loads((ISOLATION_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}
    cdolly = {t: json.loads((DOLLY_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}
    ccl4 = {t: _load_merged_cl4(t) for t, _ in models}

    fig = plt.figure(figsize=(FULL_W, 2.40))
    outer = GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.00, 1.12], wspace=0.28,
        left=0.088, right=0.985, top=0.865, bottom=0.205,
    )

    # Panel (a): broken y-axis (//) zooming the 95-101.6% full-plasticity band above erased RTN
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[2.65, 1.0], hspace=0.11)
    ax0_top = fig.add_subplot(gs_a[0, 0])
    ax0_bot = fig.add_subplot(gs_a[1, 0], sharex=ax0_top)

    # Panel (b): broken horizontal log axis (//) unpacking 6 clustered folded/PM regimes
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], width_ratios=[1.02, 2.98], wspace=0.09)
    ax1_l = fig.add_subplot(gs_b[0, 0])
    ax1_r = fig.add_subplot(gs_b[0, 1], sharey=ax1_l)
    ax1_r.patch.set_alpha(0.0)

    for ax in (ax0_top, ax0_bot, ax1_l, ax1_r):
        _clean_axes(ax)

    # --- Panel (a): Instruction-Tuning Gain vs. MMLU KL (bf16) ---
    dolly_regimes = [
        ("Per-step RTN", "folded_bf16_rtn", "opt1", C_RTN, "o"),
        ("Task-boundary RTN", "task_boundary_fold_bf16_rtn", "c3", C_SKY_TXT, "s"),
        ("Per-step SR", "folded_bf16_faircast_sr", "opt1", C_SR, "^"),
        ("PM-SR", "persistent_master_bf16_faircast_sr", "c3", C_LEAK, "D"),
        ("Unfolded Full (r=128)", "unfolded_fp32_bank", "opt1", C_DARK, "o"),
        ("Unfolded r=16 SVD (ours)", "unfolded_fp32_fixed_r16_svd", "c3", C_UNF, "*"),
    ]

    ax0_top.axhline(100.0, color="#CBD5E0", lw=0.80, ls=":", zorder=1)
    for ax_sub in (ax0_top, ax0_bot):
        ax_sub.axvline(1.0, color="#CBD5E0", lw=0.80, ls="--", zorder=1)

    stats_4a = {}
    for _, rkey, rsrc, rcol, rmk in dolly_regimes:
        xs, ys = [], []
        for t, _ in models:
            ref_kl4 = cdolly[t]["pillar_c2_dolly_extension"]["regimes"]["persistent_master_bf16_faircast_sr"]["checkpoints"]["8"]["mmlu_kl_4way_vs_base"]
            ref_nll = opt1[t]["pillar_1b_learned_continual"]["regimes"]["unfolded_fp32_bank"]["checkpoints"]["8"]["seen_tasks_val_nll_delta_vs_base"]
            r = (opt1[t]["pillar_1b_learned_continual"]["regimes"][rkey]["checkpoints"]["8"]
                 if rsrc == "opt1"
                 else cdolly[t]["pillar_c2_dolly_extension"]["regimes"][rkey]["checkpoints"]["8"])
            xs.append(r["mmlu_kl_4way_vs_base"] / ref_kl4)
            ys.append(100.0 * r["seen_tasks_val_nll_delta_vs_base"] / ref_nll)
        xs_a = np.array(xs, dtype=np.float64)
        ys_a = np.array(ys, dtype=np.float64)
        mx, my = float(xs_a.mean()), float(ys_a.mean())
        stats_4a[rkey] = (mx, my, float(xs_a.min()), float(xs_a.max()), float(ys_a.min()), float(ys_a.max()))

        target_ax = ax0_bot if rkey == "folded_bf16_rtn" else ax0_top
        is_ours = (rkey == "unfolded_fp32_fixed_r16_svd")

        target_ax.scatter(xs_a, ys_a, s=14, color=rcol, marker="o",
                          alpha=0.28 if is_ours else 0.18, linewidths=0.0, zorder=3)

        xerr = [[mx - float(xs_a.min())], [float(xs_a.max()) - mx]]
        yerr = [[my - float(ys_a.min())], [float(ys_a.max()) - my]]
        if (float(xs_a.max()) - float(xs_a.min()) > 1e-6) or (float(ys_a.max()) - float(ys_a.min()) > 1e-6):
            target_ax.errorbar([mx], [my], xerr=xerr, yerr=yerr, fmt="none", ecolor=rcol,
                               elinewidth=1.20 if is_ours else 0.78,
                               capsize=2.0 if is_ours else 1.4,
                               capthick=1.00 if is_ours else 0.65,
                               alpha=0.88 if is_ours else 0.36, zorder=4)

        if is_ours:
            target_ax.scatter([mx], [my], s=135, color=rcol, marker="*",
                              edgecolor=C_DARK, linewidths=0.55, zorder=8)
        elif rkey == "unfolded_fp32_bank":
            target_ax.scatter([mx], [my], s=48, facecolor="white", marker="o",
                              edgecolor=C_DARK, linewidths=1.35, zorder=7)
        else:
            target_ax.scatter([mx], [my], s=44, color=rcol, marker=rmk,
                              edgecolor="white", linewidths=0.60, zorder=6)

    # Labels on zoomed full-plasticity band (94.2-102.0%)
    u16 = stats_4a["unfolded_fp32_fixed_r16_svd"]
    ax0_top.annotate("Unfolded r=16 SVD\n(ours; lowest KL)",
                     xy=(u16[0] - 0.015, u16[1] - 0.25), xytext=(0.295, 94.55),
                     fontsize=8.15, color=C_UNF_DARK, fontweight="bold", ha="left", va="bottom",
                     linespacing=0.96, path_effects=_halo(2.2),
                     arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=0.95,
                                     connectionstyle="arc3,rad=0.14", shrinkA=2, shrinkB=2))

    f128 = stats_4a["unfolded_fp32_bank"]
    ax0_top.annotate("Unfolded Full (r=128)",
                     xy=(f128[0] - 0.01, f128[1] + 0.14), xytext=(0.30, 101.25),
                     fontsize=8.45, color=C_DARK, fontweight="bold", ha="left", va="center",
                     path_effects=_halo(2.2),
                     arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=0.80,
                                     connectionstyle="arc3,rad=-0.08", shrinkA=2, shrinkB=2))

    ssr = stats_4a["folded_bf16_faircast_sr"]
    ax0_top.annotate("Per-step SR",
                     xy=(ssr[0], ssr[1] + 0.22), xytext=(0.94, 101.25),
                     fontsize=8.45, color=C_SR, fontweight="bold", ha="center", va="center",
                     path_effects=_halo(2.2),
                     arrowprops=dict(arrowstyle="-|>", color=C_SR, lw=0.80, shrinkA=2, shrinkB=2))

    # Placed below Unfolded r=16 SVD green bar (y=97.41%) to avoid crossing the error bar
    tbr = stats_4a["task_boundary_fold_bf16_rtn"]
    ax0_top.annotate("Task-boundary\nRTN",
                     xy=(tbr[0], tbr[1] - 0.24), xytext=(0.84, 95.65),
                     fontsize=8.15, color=C_SKY_TXT, fontweight="bold", ha="center", va="center",
                     linespacing=0.95, path_effects=_halo(2.2),
                     arrowprops=dict(arrowstyle="-|>", color=C_SKY_TXT, lw=0.80, shrinkA=2, shrinkB=2))

    pms = stats_4a["persistent_master_bf16_faircast_sr"]
    ax0_top.annotate("PM-SR\n(1× ref.)",
                     xy=(pms[0], pms[1] - 0.24), xytext=(1.05, 96.45),
                     fontsize=8.20, color=C_LEAK, fontweight="bold", ha="center", va="center",
                     linespacing=0.95, path_effects=_halo(2.2),
                     arrowprops=dict(arrowstyle="-|>", color=C_LEAK, lw=0.80, shrinkA=2, shrinkB=2))

    srtn = stats_4a["folded_bf16_rtn"]
    ax0_bot.text(srtn[0] + 0.04, srtn[1] - 1.5, "Per-step RTN (erased: 79.2%)",
                 fontsize=8.45, color=C_RTN, fontweight="bold", ha="left", va="center",
                 path_effects=_halo(2.2))

    ax0_top.set_xlim(0.28, 1.15)
    ax0_top.set_ylim(94.2, 102.0)
    ax0_top.set_yticks([96, 98, 100])
    ax0_top.spines["bottom"].set_visible(False)
    ax0_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax0_top.grid(True, which="major")
    ax0_top.set_title("(a) Instruction-Tuning Gain vs. MMLU KL (bf16)", pad=7, fontsize=8.95)

    ax0_bot.set_xlim(0.28, 1.15)
    ax0_bot.set_ylim(67.0, 88.0)
    ax0_bot.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax0_bot.set_yticks([70, 80])
    ax0_bot.set_xlabel(r"MMLU $D_{\mathrm{KL}}^{4\mathrm{w}}$ vs. PM-SR (lower better)")
    ax0_bot.grid(True, which="major")

    # Diagonal // break marks on left spine of Panel (a)
    d_xa = 0.022
    ax0_top.plot((-d_xa, d_xa), (-0.038, 0.038), transform=ax0_top.transAxes,
                 color="#334155", lw=0.95, clip_on=False, zorder=10)
    ax0_bot.plot((-d_xa, d_xa), (1.0 - 0.105, 1.0 + 0.105), transform=ax0_bot.transAxes,
                 color="#334155", lw=0.95, clip_on=False, zorder=10)

    ax0_top.set_ylabel("Dolly-15k NLL gain (% of r=128)", labelpad=4)
    ax0_top.yaxis.set_label_coords(-0.175, 0.30)

    # --- Panel (b): Continual Classification Gain vs. Subspace Leakage (FP8) ---
    # Exact 3-LLM, 3-seed Delta ACC (pp) over 82.44% FP8 base — 1:1 parity with Table 2
    seeds = ("42", "43", "44")
    tasks = ("arc_challenge", "boolq", "sst2", "ag_news")
    base_fp8 = {
        t: float(np.mean([ccl4[t]["base_fp8_cl4"][tk]["acc"] * 100.0 for tk in tasks]))
        for t, _ in models
    }

    cl4_specs = [
        ("Per-step RTN", "fp8_recursive_step_rtn", C_RTN, "o"),
        ("Task-boundary RTN", "fp8_task_boundary_rtn", C_SKY_TXT, "s"),
        ("PM-RTN", "fp8_persistent_master_ef", C_EF, "D"),
        ("PM-SR", "fp8_persistent_master_sr", C_LEAK, "^"),
        ("Task-boundary SR", "fp8_task_boundary_sr", C_GREEDY, "v"),
        ("Per-step SR", "fp8_recursive_step_sr", C_SR, "s"),
        ("Unfolded r=16 SVD (ours)", "fp8_unfolded_fp32_fixed_r16_svd", C_UNF, "*"),
    ]

    ax1_l.axvspan(4.0e-16, 2.2e-14, color="#ECFDF5", alpha=0.55, zorder=0)
    for ax_sub in (ax1_l, ax1_r):
        ax_sub.axhline(0.0, color="#CBD5E0", lw=0.75, ls=":", zorder=1)

    stats_4b = {}
    for _, bkey, bcol, bmk in cl4_specs:
        xs, ys = [], []
        for t, _ in models:
            acc_m = float(np.mean([ccl4[t]["runs"][s][bkey]["final_avg_acc"] * 100.0 for s in seeds]))
            u0_m = float(np.mean([ccl4[t]["runs"][s][bkey]["cum_probe_u0_leak_sq"] for s in seeds]))
            xs.append(u0_m)
            ys.append(acc_m - base_fp8[t])
        xs_a = np.array(xs, dtype=np.float64)
        ys_a = np.array(ys, dtype=np.float64)
        # Arithmetic 3-model mean: exact 1:1 parity with Table 2
        mx = float(np.mean(xs_a))
        my = float(np.mean(ys_a))
        stats_4b[bkey] = (mx, my, float(xs_a.min()), float(xs_a.max()), float(ys_a.min()), float(ys_a.max()))

        is_ours = (bkey == "fp8_unfolded_fp32_fixed_r16_svd")
        target_ax = ax1_l if is_ours else ax1_r

        target_ax.scatter(xs_a, ys_a, s=14, color=bcol, marker="o",
                          alpha=0.28 if is_ours else 0.20, linewidths=0.0, zorder=3)

        xerr = [[mx - float(xs_a.min())], [float(xs_a.max()) - mx]]
        yerr = [[my - float(ys_a.min())], [float(ys_a.max()) - my]]
        target_ax.errorbar([mx], [my], xerr=xerr, yerr=yerr, fmt="none", ecolor=bcol,
                           elinewidth=1.10 if is_ours else 0.85,
                           capsize=2.0 if is_ours else 1.5,
                           capthick=0.90 if is_ours else 0.70,
                           alpha=0.86 if is_ours else 0.42, zorder=4)

        if is_ours:
            target_ax.scatter([mx], [my], s=135, color=bcol, marker="*",
                              edgecolor=C_DARK, linewidths=0.55, zorder=8)
        else:
            target_ax.scatter([mx], [my], s=44, color=bcol, marker=bmk,
                              edgecolor="white", linewidths=0.60, zorder=6)

    # Unfolded callout cleanly above emerald star on left shard (unclipped above transparent ax1_r)
    u_pt = stats_4b["fp8_unfolded_fp32_fixed_r16_svd"]
    ax1_l.text(4.8e-16, 10.65, f"Unfolded r=16 SVD\n(ours): +{u_pt[1]:.2f} pp",
               fontsize=8.25, color=C_UNF_DARK, fontweight="bold", ha="left", va="bottom",
               linespacing=0.96, clip_on=False, path_effects=_halo(2.2), zorder=12)

    # All 6 vertical min-max error bars lie inside y in [+0.50, +9.89].
    # Place all 6 labels in the upper (>10.5) and lower (<0.2) bands to avoid crossing bars.
    st_rtn = stats_4b["fp8_recursive_step_rtn"]
    ax1_r.annotate("Per-step\nRTN",
                   xy=(st_rtn[0] * 0.92, st_rtn[1] - 0.50), xytext=(0.0068, -0.75),
                   fontsize=8.15, color=C_RTN, fontweight="bold", ha="center", va="center",
                   linespacing=0.92, path_effects=_halo(2.2),
                   arrowprops=dict(arrowstyle="-|>", color=C_RTN, lw=0.78,
                                   connectionstyle="arc3,rad=-0.10", shrinkA=2, shrinkB=2))

    tb_rtn = stats_4b["fp8_task_boundary_rtn"]
    ax1_r.annotate("Task-boundary\nRTN",
                   xy=(tb_rtn[0] * 1.05, tb_rtn[1] - 0.48), xytext=(0.15, -1.65),
                   fontsize=8.15, color=C_SKY_TXT, fontweight="bold", ha="center", va="center",
                   linespacing=0.92, path_effects=_halo(2.2),
                   arrowprops=dict(arrowstyle="-|>", color=C_SKY_TXT, lw=0.78,
                                   connectionstyle="arc3,rad=-0.12", shrinkA=2, shrinkB=2))

    pm_rtn = stats_4b["fp8_persistent_master_ef"]
    ax1_r.annotate("PM-RTN\n(400% host)",
                   xy=(pm_rtn[0], pm_rtn[1] + 0.48), xytext=(0.068, 11.95),
                   fontsize=8.20, color=C_EF, fontweight="bold", ha="center", va="center",
                   linespacing=0.94, path_effects=_halo(2.2),
                   arrowprops=dict(arrowstyle="-|>", color=C_EF, lw=0.78, shrinkA=2, shrinkB=2))

    pm_sr = stats_4b["fp8_persistent_master_sr"]
    ax1_r.annotate("PM-SR",
                   xy=(pm_sr[0], pm_sr[1] + 0.48), xytext=(0.95, 11.20),
                   fontsize=8.30, color=C_LEAK, fontweight="bold", ha="center", va="center",
                   path_effects=_halo(2.2),
                   arrowprops=dict(arrowstyle="-|>", color=C_LEAK, lw=0.78, shrinkA=2, shrinkB=2))

    st_sr = stats_4b["fp8_recursive_step_sr"]
    ax1_r.annotate("Per-step SR",
                   xy=(st_sr[0], st_sr[1] + 0.48), xytext=(22.0, 12.40),
                   fontsize=8.30, color=C_SR, fontweight="bold", ha="right", va="center",
                   path_effects=_halo(2.2),
                   arrowprops=dict(arrowstyle="-|>", color=C_SR, lw=0.78, shrinkA=2, shrinkB=2))

    tb_sr = stats_4b["fp8_task_boundary_sr"]
    ax1_r.annotate("Task-boundary\nSR",
                   xy=(tb_sr[0] * 1.06, tb_sr[1] - 0.50), xytext=(6.2, -0.80),
                   fontsize=8.15, color=C_GREEDY, fontweight="bold", ha="center", va="center",
                   linespacing=0.92, path_effects=_halo(2.2),
                   arrowprops=dict(arrowstyle="-|>", color=C_GREEDY, lw=0.78,
                                   connectionstyle="arc3,rad=0.10", shrinkA=2, shrinkB=2))

    # Subtle 10^12-10^15x gap callout cleanly inside the open lower-left interior of ax1_l
    ax1_l.text(2.9e-15, 0.85, "$10^{12}\\text{–}10^{15}\\times$\nlower leak",
               fontsize=7.85, color=C_UNF_DARK, fontweight="bold", ha="center", va="center",
               linespacing=0.92, path_effects=_halo(2.0), zorder=12)

    ax1_l.set_xscale("log")
    ax1_l.set_xlim(4.0e-16, 2.2e-14)
    ax1_l.set_ylim(-3.15, 13.85)
    ax1_l.set_xticks([1e-15])
    ax1_l.set_yticks([0, 2, 4, 6, 8, 10])
    ax1_l.set_yticklabels(["0", "+2", "+4", "+6", "+8", "+10"])
    ax1_l.set_ylabel(r"Accuracy gain $\Delta\mathrm{ACC}$ (pp)")
    ax1_l.grid(True, which="major")

    ax1_r.set_xscale("log")
    ax1_r.set_xlim(2.0e-3, 25.0)
    ax1_r.set_xticks([1e-2, 1e-1, 1e0, 1e1])
    ax1_r.spines["left"].set_visible(False)
    ax1_r.tick_params(axis="y", which="both", left=False, labelleft=False)
    ax1_r.grid(True, which="major")

    # Crisp diagonal // break marks on bottom spine between left and right shards
    d_xb_l = 0.055
    d_xb_r = 0.017
    d_yb = 0.032
    ax1_l.plot((1.0 - d_xb_l, 1.0 + d_xb_l), (-d_yb, d_yb),
               transform=ax1_l.transAxes, color="#334155", lw=0.95, clip_on=False, zorder=10)
    ax1_r.plot((-d_xb_r, d_xb_r), (-d_yb, d_yb),
               transform=ax1_r.transAxes, color="#334155", lw=0.95, clip_on=False, zorder=10)

    # Combined centered title and x-label across the broken-x Panel (b)
    b_pos_l = ax1_l.get_position()
    b_pos_r = ax1_r.get_position()
    b_xc = 0.5 * (b_pos_l.x0 + b_pos_r.x1)
    fig.text(b_xc, 0.892, "(b) Continual Classification Gain vs. Leakage (FP8)",
             fontsize=8.95, fontweight="bold", ha="center", va="bottom")
    fig.text(b_xc, 0.045, "Protected-subspace leakage (log scale)",
             fontsize=8.8, ha="center", va="bottom")

    save_both(fig, "fig4_continual_frontier")


# =============================================================================
# Figure 1 (alternate): 2D lattice geometry and 8B LLM scale ruler (6.70 x 2.00 in)
# =============================================================================
def build_fig1_lattice_trap() -> None:
    fig = plt.figure(figsize=(FULL_W, 2.00))
    gs = GridSpec(
        2, 3, figure=fig,
        height_ratios=[1.34, 0.96],
        hspace=0.33, wspace=0.14,
        left=0.015, right=0.985, top=0.90, bottom=0.185,
    )

    phi = math.radians(30.0)
    u0 = np.array([math.cos(phi), math.sin(phi)])
    up = np.array([-math.sin(phi), math.cos(phi)])
    dw = 0.38 * up

    titles = [
        "(a) Round-to-Nearest (RTN)",
        "(b) Stochastic Rounding (SR)",
        "(c) Unfolded fp32 Bank",
    ]

    for idx in range(3):
        ax = fig.add_subplot(gs[0, idx])
        ax.set_xlim(-1.68, 2.08)
        ax.set_ylim(-1.22, 1.56)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#CBD5E0")
            sp.set_linewidth(0.80)
        ax.set_title(titles[idx], pad=4, fontsize=9.0)

        grid_alpha = 0.16 if idx == 2 else 0.48
        dot_alpha = 0.20 if idx == 2 else 0.65
        for g in (-1, 0, 1):
            ax.axhline(g, color="#CBD5E0", lw=0.65, alpha=grid_alpha, zorder=1)
            ax.axvline(g, color="#CBD5E0", lw=0.65, alpha=grid_alpha, zorder=1)
        gx, gy = np.meshgrid([-1, 0, 1], [-1, 0, 1])
        ax.scatter(gx.ravel(), gy.ravel(), s=12, color=C_GRAY, alpha=dot_alpha, zorder=2)

        t_line = np.linspace(-2.1, 2.4, 60)
        ax.plot(t_line * u0[0], t_line * u0[1], color="#334155", lw=1.10, zorder=2)
        ax.plot(t_line * up[0], t_line * up[1], color="#94A3B8", lw=0.90, ls="--", zorder=2)
        ra = 0.13
        sq = np.array([ra * u0, ra * (u0 + up), ra * up])
        ax.plot(sq[:, 0], sq[:, 1], color=C_GRAY, lw=0.75, zorder=2)

        ax.text(1.30, 0.56, r"$U_0$", fontsize=8.8, fontweight="bold", color=C_DARK, ha="left", va="top")
        ax.text(-0.92, 1.24, r"$U_0^\perp$", fontsize=8.8, color=C_GRAY, ha="right", va="center")

        ax.scatter([0], [0], s=20, color=C_DARK, zorder=6)
        w0_xy = (-0.17, -0.22) if idx == 0 else (-0.15, -0.27)
        ax.text(w0_xy[0], w0_xy[1], r"$W_0$", fontsize=8.55, color=C_DARK, ha="center", va="center",
                bbox=dict(boxstyle="square,pad=0.01", facecolor="white", edgecolor="none", alpha=0.76), zorder=8)

        dw_lw = 2.0 if idx == 0 else 1.85
        ax.annotate("", xy=(dw[0], dw[1]), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=dw_lw, shrinkA=0, shrinkB=0), zorder=7)
        if idx == 0:
            ax.text(-0.56, 0.36, r"$\Delta W$", fontsize=8.7, fontweight="bold",
                    color=C_UNF_DARK, ha="right", va="center", zorder=8)
        elif idx == 1:
            ax.text(-0.34, 0.36, r"$\Delta W$", fontsize=8.7, fontweight="bold",
                    color=C_UNF_DARK, ha="right", va="center",
                    bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.82), zorder=8)

        if idx == 0:
            cell = Rectangle((-0.5, -0.5), 1.0, 1.0, facecolor="#E6F2FA", edgecolor=C_RTN,
                             lw=1.0, ls="--", alpha=0.68, zorder=1.5)
            ax.add_patch(cell)
            ax.text(0.56, -0.22, r"$\pm\frac{1}{2}$ ULP", fontsize=8.55,
                    color=C_RTN, fontweight="bold", ha="left", va="top",
                    bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.88), zorder=8)
            arc = FancyArrowPatch((dw[0] + 0.04, dw[1] + 0.03), (0.06, 0.06),
                                  connectionstyle="arc3,rad=-0.52",
                                  arrowstyle="-|>", mutation_scale=8.5,
                                  color=C_RTN, lw=1.40, zorder=8)
            ax.add_patch(arc)
            ax.set_xlabel("Snaps to $W_0$ (erased)", fontsize=8.65, color=C_RTN, labelpad=3)

        elif idx == 1:
            jump = np.array([0.0, 1.0])
            for alt in [(-1.0, 0.0), (-1.0, 1.0)]:
                ax.plot([dw[0], alt[0]], [dw[1], alt[1]], color=C_SR, lw=0.75, ls=":", alpha=0.45, zorder=3)
            ax.annotate("", xy=(jump[0], jump[1]), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=C_SR, lw=1.70, ls="--", shrinkA=0, shrinkB=0), zorder=7)
            ax.scatter([jump[0]], [jump[1]], s=26, color=C_SR, edgecolor="white", lw=0.7, zorder=8)
            ax.text(0.12, 1.08, "Grid jump", fontsize=8.60, color=C_SR, fontweight="bold",
                    ha="left", va="bottom", zorder=8)

            proj_pt = float(np.dot(jump, u0)) * u0
            ax.plot([jump[0], proj_pt[0]], [jump[1], proj_pt[1]], color=C_LEAK, lw=1.0, ls=":", zorder=5)
            ax.annotate("", xy=(proj_pt[0], proj_pt[1]), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=C_LEAK, lw=1.95, shrinkA=0, shrinkB=0), zorder=8)
            ax.text(0.46, -0.14, "Leak", fontsize=8.65, fontweight="bold", color=C_LEAK,
                    ha="left", va="top",
                    bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.85), zorder=8)
            ax.set_xlabel("Unbiased, leaks into $U_0$", fontsize=8.65, color=C_SR, labelpad=3)

        elif idx == 2:
            circle = mpatches.Circle((dw[0], dw[1]), 0.12, facecolor="none", edgecolor=C_UNF,
                                     lw=1.0, ls=":", zorder=6)
            ax.add_patch(circle)
            ax.scatter([dw[0]], [dw[1]], s=26, color=C_UNF, edgecolor="white", lw=0.7, zorder=8)
            ax.text(0.12, 0.90, "Exact fp32", fontsize=8.60, fontweight="bold", color=C_UNF_DARK,
                    ha="left", va="bottom", zorder=8)
            ax.annotate("", xy=(dw[0] + 0.08, dw[1] + 0.09), xytext=(0.12, 0.85),
                        arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=0.95))
            ax.text(0.42, -0.14, "Zero leak", fontsize=8.65, fontweight="bold", color=C_UNF_DARK,
                    ha="left", va="top", zorder=8)
            ax.set_xlabel("Decoupled from $W_0$ grid", fontsize=8.65, color=C_UNF_DARK, labelpad=3)

    # --- Bottom panel (d): Real 8B LLM Coordinate Scale Ruler ---
    ax_r = fig.add_subplot(gs[1, :])
    ax_r.set_xscale("log")
    ax_r.set_xlim(1.3e-6, 4.4e-2)
    ax_r.set_ylim(-0.22, 7.10)
    ax_r.set_yticks([])
    for sp in ("top", "left", "right"):
        ax_r.spines[sp].set_visible(False)
    ax_r.spines["bottom"].set_position(("data", 0.0))
    ax_r.spines["bottom"].set_color(C_DARK)
    ax_r.spines["bottom"].set_linewidth(0.85)
    ax_r.set_xticks([1e-5, 1e-4, 1e-3, 1e-2])
    ax_r.set_xticklabels([r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$"], fontsize=8.55)
    ax_r.set_xlabel(r"(d) Real 8B LLM coordinate scale (typical $|W_{ij}| \approx 0.02$)",
                    fontsize=8.65, fontweight="bold", color=C_DARK, labelpad=2)

    step_dw = 3.0e-6
    bf16_ulp = 2.0 ** -13       # 1.2207e-4
    fp8_ulp = 2.0 ** -9         # 1.9531e-3
    w_mag = 0.02

    stems = [
        (step_dw, C_UNF_DARK, "o", "AdamW step\n" + r"($3{\times}10^{-6}$)", 0.28, "left"),
        (bf16_ulp, C_RTN, "s", "bf16 ULP\n" + r"($1.22{\times}10^{-4}$)", 0.28, "center"),
        (fp8_ulp, C_LEAK, "^", "FP8 ULP\n" + r"($1.95{\times}10^{-3}$)", 0.28, "center"),
        (w_mag, C_DARK, "D", "Weight\n" + r"($0.02$)", 0.28, "center"),
    ]
    for xv, col, mk, lbl, sh, ha in stems:
        ax_r.plot([xv, xv], [0.0, sh], color=col, lw=1.25, zorder=4)
        ax_r.scatter([xv], [0.0], s=30, color=col, marker=mk, edgecolor="white", lw=0.65, zorder=6, clip_on=False)
        ax_r.text(xv, sh + 0.12, lbl, fontsize=8.50, color=col, fontweight="bold",
                  ha=ha, va="bottom", linespacing=0.92)

    ax_r.annotate("", xy=(bf16_ulp, 3.75), xytext=(step_dw, 3.75),
                  arrowprops=dict(arrowstyle="<->", color=C_RTN, lw=1.10, shrinkA=1, shrinkB=1), zorder=5)
    ax_r.text(math.sqrt(step_dw * bf16_ulp), 3.95, "~41× below bf16",
              fontsize=8.50, color=C_RTN, fontweight="bold", ha="center", va="bottom")

    ax_r.annotate("", xy=(fp8_ulp, 5.80), xytext=(step_dw, 5.80),
                  arrowprops=dict(arrowstyle="<->", color=C_LEAK, lw=1.10, shrinkA=1, shrinkB=1), zorder=5)
    ax_r.text(math.sqrt(step_dw * fp8_ulp) * 1.15, 6.00, "~651× below FP8",
              fontsize=8.50, color=C_LEAK, fontweight="bold", ha="center", va="bottom")

    save_both(fig, "fig1_precision_trap_geometry")


# =============================================================================
# Figure 2 (theory): Eq. (2) Pareto frontier and FP8 exponent-boundary oscillation (6.70 x 1.72 in)
# =============================================================================
def build_fig2_pareto_and_binade_ringing() -> None:
    fig = plt.figure(figsize=(FULL_W, 1.72))
    outer = GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.0, 1.12], wspace=0.35,
        left=0.084, right=0.985, top=0.875, bottom=0.23,
    )

    # --- Panel (a): Update Retention vs. Rounding Error (Eq. 2) ---
    ax0 = fig.add_subplot(outer[0, 0])
    _clean_axes(ax0)
    alphas_sub = np.linspace(0.0, 2.0, 200)
    mse_tau50 = 1.0 + alphas_sub * (50.0 - 2.0)
    alphas_above = np.linspace(0.0, 4.0 / 3.0, 100)
    mse_above = 1.0 + alphas_above * (4.0 / 3.0 - 2.0)

    ax0.axvspan(1.0, 2.08, color="#FFF5F5", alpha=0.55, zorder=0)
    ax0.axhline(1.0, color=C_GRAY, lw=0.90, ls=":", zorder=2)
    ax0.axvline(1.0, color=C_DARK, lw=0.80, ls="--", alpha=0.45, zorder=2)

    ax0.plot(alphas_sub, mse_tau50, color=C_SR, lw=1.85, zorder=4, label=r"$<\frac{1}{2}$ ULP ($\tau{=}50$)")
    ax0.plot(alphas_above, mse_above, color=C_UNF, lw=1.85, zorder=4, label=r"$>\frac{1}{2}$ ULP ($0.75$)")

    ax0.scatter([0.0], [1.0], s=34, color=C_RTN, edgecolor="white", lw=0.7, zorder=6)
    ax0.scatter([1.0], [49.0], s=36, color=C_SR, edgecolor="white", lw=0.7, zorder=6)
    ax0.scatter([1.0], [1.0 / 3.0], s=34, color=C_UNF, marker="s", edgecolor="white", lw=0.7, zorder=6)

    ax0.text(0.09, 1.50, "RTN (0, 1×)", fontsize=8.55, color=C_RTN, fontweight="bold", ha="left", va="bottom")
    ax0.text(0.92, 50.0, "SR (1, 49×)", fontsize=8.55, color=C_SR, fontweight="bold", ha="right", va="bottom")
    ax0.text(0.92, 0.22, "SR (1, 0.33×)", fontsize=8.50, color=C_UNF_DARK, fontweight="bold",
             ha="right", va="top")
    ax0.text(1.55, 16.5, "Over-stepping", fontsize=8.55, color=C_LEAK, fontweight="bold", ha="center", va="center")

    ax0.set_yscale("log")
    ax0.set_xlim(-0.12, 2.05)
    ax0.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax0.set_xticklabels(["0", "0.5", "1.0", "1.5", "2.0"])
    ax0.set_ylim(0.06, 140.0)
    ax0.set_yticks([0.1, 0.33, 1, 10, 49, 97])
    ax0.set_yticklabels(["0.1×", "0.33×", "1×", "10×", "49×", "97×"])
    ax0.set_xlabel(r"Update retention $\alpha_{ij}$ (0=erased, 1=unbiased)")
    ax0.set_ylabel("MSE / signal energy")
    ax0.set_title("(a) Retention vs. Error (Eq. 2)", pad=4)
    ax0.grid(True, which="major")
    ax0.legend(loc="lower right", bbox_to_anchor=(0.985, 0.25), fontsize=8.50,
               borderpad=0.20, labelspacing=0.16, handlelength=1.15)

    # --- Panel (b): FP8-E4M3 Exponent-Boundary Oscillation (Example 2: W=1, d=3/256) ---
    inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[0.95, 1.45], hspace=0.58)
    ax_v = fig.add_subplot(inner[0])
    ax_t = fig.add_subplot(inner[1])
    _clean_axes(ax_t)

    ax_v.set_xlim(0.92, 1.15)
    ax_v.set_ylim(-0.24, 2.50)
    ax_v.set_yticks([])
    for sp in ("top", "left", "right"):
        ax_v.spines[sp].set_visible(False)
    ax_v.spines["bottom"].set_position(("data", 0.0))
    ax_v.spines["bottom"].set_color(C_DARK)

    ax_v.add_patch(Rectangle((0.96875, 0.0), 1.0625 - 0.96875, 1.45, facecolor="#EDE9FE",
                             edgecolor=C_EF, lw=1.0, zorder=2))
    ax_v.text(1.022, 1.60, r"Asymmetric cell ($u_-{=}16, u_+{=}32$)/256",
              fontsize=8.55, color=C_EF, fontweight="bold", ha="center", va="bottom")

    for px in (0.9375, 1.0, 1.125):
        ax_v.scatter([px], [0.0], s=24, color=C_DARK, zorder=5, clip_on=False)
    ax_v.scatter([1.0 + 3.0 / 256.0], [0.58], s=20, color=C_SR, marker="v", zorder=6)
    ax_v.text(1.0 + 3.0 / 256.0 + 0.005, 0.72, r"$W{+}d$", fontsize=8.50, color=C_SR, fontweight="bold",
              va="center", path_effects=_halo(1.8), zorder=7)
    ax_v.plot([1.0625, 1.0625], [0.0, 1.45], color=C_LEAK, lw=1.0, ls=":", zorder=4)

    ax_v.set_xticks([0.9375, 1.0, 1.0625, 1.125])
    ax_v.set_xticklabels(["0.9375", "1.0", "1.0625", "1.125"], fontsize=8.65)
    ax_v.set_title("(b) FP8 Exponent-Boundary Oscillation", pad=6)

    def q_rtn_fp8_w1(x256: int) -> int:
        if x256 < 248:
            return 240
        if x256 <= 272:
            return 256
        return 288

    r = 0
    ts = np.arange(1, 23)
    steps_256 = []
    for _ in ts:
        q = q_rtn_fp8_w1(256 + 3 + r)
        r = 256 + 3 + r - q
        steps_256.append(q - 256)
    steps_256 = np.array(steps_256, dtype=float)

    ax_t.axvspan(0.5, 6.5, color="#F1F5F9", alpha=0.88, zorder=0)
    ax_t.axvspan(6.5, 22.5, color="#FAF5FF", alpha=0.78, zorder=0)
    ax_t.axvline(6.5, color=C_GRAY, lw=0.90, ls="--", zorder=2)
    ax_t.axhline(0.0, color="#CBD5E0", lw=0.75, zorder=1)
    ax_t.axhline(3.0, color=C_SR, lw=1.15, ls=":", zorder=3)

    ax_t.plot(ts, steps_256, color=C_EF, lw=1.35, marker="o", markersize=3.3,
              markeredgecolor="white", markeredgewidth=0.45, zorder=5)

    ax_t.text(3.2, 66.0, "Transient", fontsize=8.50, color=C_GRAY, fontweight="bold", ha="center", va="top")
    ax_t.text(14.6, 66.0, r"Period-16 (PM-EF: 2.66× SR)",
              fontsize=8.50, color=C_EF, fontweight="bold", ha="center", va="top")
    ax_t.text(2.85, 6.5, "Mean\n+3/256", fontsize=8.45, color=C_SR, fontweight="bold",
              ha="center", va="bottom", linespacing=0.90)

    ax_t.set_xlim(0.5, 22.5)
    ax_t.set_ylim(-26.0, 72.0)
    ax_t.set_xticks([1, 7, 13, 19, 22])
    ax_t.set_yticks([-16, 0, 32])
    ax_t.set_yticklabels(["-16/256", "0", "+32/256"], fontsize=8.65)
    ax_t.set_xlabel("Export step")
    ax_t.set_ylabel("Exported offset")
    ax_t.grid(True, which="major", axis="y")

    save_both(fig, "fig2_pareto_and_binade_ringing")


# =============================================================================
# Method schematic: Unfolded fp32 bank and O(1) consolidation (3.25 x 1.85 in)
# =============================================================================
def build_fig_method_unfolded_bank() -> None:
    fig = plt.figure(figsize=(COL_W, 1.85))
    ax = fig.add_axes([0.008, 0.01, 0.984, 0.98])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 6.35)
    ax.axis("off")

    def rbox(x: float, y: float, w: float, h: float, fc: str, ec: str, lw: float = 0.95, z: int = 3) -> None:
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
        )
        ax.add_patch(p)

    # Title
    ax.text(5.0, 6.28, "Unfolded fp32 Bank & $O(1)$ Consolidation",
            fontsize=8.9, fontweight="bold", color=C_DARK, ha="center", va="top")

    # Input x node
    rbox(0.14, 4.18, 0.72, 0.68, "#F8FAFC", "#475569", lw=0.90)
    ax.text(0.50, 4.52, r"$x$", fontsize=9.0, fontweight="bold", color=C_DARK, ha="center", va="center", zorder=5)

    # Top path: Frozen backbone W0
    rbox(1.56, 4.96, 5.56, 0.72, "#F1F5F9", "#475569", lw=0.95)
    ax.text(4.34, 5.32, r"Frozen $W_0$ (bf16 / FP8 grid)",
            fontsize=8.55, fontweight="bold", color=C_DARK, ha="center", va="center", zorder=5)

    # Anti-fold cue cleanly centered in open air between parallel branches
    ax.text(4.34, 4.56, "Never folded onto $W_0$ grid",
            fontsize=8.35, fontweight="bold", color=C_LEAK, ha="center", va="center")

    # Bottom path: Parallel unfolded fp32 bank + active task branch
    rbox(1.56, 3.04, 5.56, 1.16, "#ECFDF5", C_UNF, lw=1.18)
    ax.text(4.34, 3.85, "fp32 Bank + Active Branch",
            fontsize=8.50, fontweight="bold", color=C_UNF_DARK, ha="center", va="center", zorder=5)
    ax.text(4.34, 3.38, r"$s B_{\mathrm{bank}}A_{\mathrm{bank}}x + s B_t A_t x \;\;(A U_0{=}0)$",
            fontsize=8.35, color=C_DARK, ha="center", va="center", zorder=5)

    # Split routing lines from x to top and bottom branches
    ax.plot([0.90, 1.22], [4.52, 4.52], color="#475569", lw=1.0, zorder=4)
    ax.plot([1.22, 1.22], [3.62, 5.32], color="#475569", lw=1.0, zorder=4)
    ax.annotate("", xy=(1.52, 5.32), xytext=(1.22, 5.32),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.0, mutation_scale=8.2, shrinkA=0, shrinkB=0), zorder=5)
    ax.annotate("", xy=(1.52, 3.62), xytext=(1.22, 3.62),
                arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=1.15, mutation_scale=8.2, shrinkA=0, shrinkB=0), zorder=5)

    # Sum node (+)
    sum_x, sum_y = 8.18, 4.52
    sum_c = Circle((sum_x, sum_y), 0.34, facecolor="white", edgecolor=C_DARK, linewidth=1.0, zorder=5)
    ax.add_patch(sum_c)
    ax.text(sum_x, sum_y - 0.02, "+", fontsize=10.8, fontweight="bold", color=C_DARK, ha="center", va="center", zorder=6)
    ax.text(8.84, sum_y - 0.56, "fp32 sum", fontsize=8.20, color=C_GRAY, fontweight="bold", ha="center", va="top")

    # Arrows into (+)
    ax.plot([7.16, 7.56], [5.32, 5.32], color="#475569", lw=1.0, zorder=4)
    ax.annotate("", xy=(sum_x - 0.25, sum_y + 0.24), xytext=(7.56, 5.32),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.0, mutation_scale=8.2, shrinkA=0, shrinkB=0), zorder=5)

    ax.plot([7.16, 7.56], [3.62, 3.62], color=C_UNF, lw=1.15, zorder=4)
    ax.annotate("", xy=(sum_x - 0.25, sum_y - 0.24), xytext=(7.56, 3.62),
                arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=1.15, mutation_scale=8.2, shrinkA=0, shrinkB=0), zorder=5)

    # Output y(x)
    ax.annotate("", xy=(9.02, sum_y), xytext=(sum_x + 0.35, sum_y),
                arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.1, mutation_scale=8.2, shrinkA=0, shrinkB=0), zorder=5)
    ax.text(9.50, sum_y, r"$y(x)$", fontsize=8.7, fontweight="bold", color=C_DARK, ha="center", va="center")

    # Subtle hairline separator (no nested outer box)
    ax.plot([0.14, 9.86], [2.74, 2.74], color="#CBD5E0", lw=0.75, ls="--", zorder=2)

    # Down-arrow on left from bank into Step 1
    ax.annotate("", xy=(1.88, 1.72), xytext=(1.88, 3.00),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.0, mutation_scale=8.2, shrinkA=0, shrinkB=0), zorder=5)
    ax.text(1.70, 2.28, "end of\ntask $t$", fontsize=8.20, color=C_GRAY, fontweight="bold",
            ha="right", va="center", linespacing=0.94, zorder=6)

    # Consolidation header cleanly in open middle corridor
    ax.text(4.42, 2.34, "Consolidate in fp32 (Alg. 1)",
            fontsize=8.35, fontweight="bold", color=C_UNF_DARK, ha="center", va="center", zorder=6)

    # Step 1: Concat
    rbox(0.12, 0.12, 2.86, 1.56, "#F8FAFC", "#475569", lw=0.90)
    ax.text(1.55, 1.38, "1. Concat", fontsize=8.40, fontweight="bold", color=C_DARK, ha="center", va="center", zorder=5)
    ax.text(1.55, 0.68, "$[B_{\\mathrm{bank}}\\!\\mid\\!B_t]$\n$[A_{\\mathrm{bank}}; A_t]$",
            fontsize=8.15, color=C_DARK, ha="center", va="center", linespacing=1.14, zorder=5)

    # Arrow 1 -> 2
    ax.annotate("", xy=(3.38, 0.90), xytext=(3.02, 0.90),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.0, mutation_scale=8.0, shrinkA=0, shrinkB=0), zorder=5)

    # Step 2: Thin QR + SVD
    rbox(3.42, 0.12, 3.24, 1.56, "#F0FDF4", C_UNF, lw=1.00)
    ax.text(5.04, 1.38, "2. Thin QR+SVD", fontsize=8.40, fontweight="bold", color=C_UNF_DARK, ha="center", va="center", zorder=5)
    ax.text(5.04, 0.68, "$Q_B R_B,\\, Q_A R_A$\ntop-$r_{\\mathrm{cap}}$ core",
            fontsize=8.15, color=C_DARK, ha="center", va="center", linespacing=1.14, zorder=5)

    # Arrow 2 -> 3
    ax.annotate("", xy=(7.06, 0.90), xytext=(6.70, 0.90),
                arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=1.05, mutation_scale=8.0, shrinkA=0, shrinkB=0), zorder=5)

    # Step 3: CGS & Cap
    rbox(7.10, 0.12, 2.78, 1.56, "#ECFDF5", C_UNF, lw=1.15)
    ax.text(8.49, 1.38, "3. CGS & Cap", fontsize=8.40, fontweight="bold", color=C_UNF_DARK, ha="center", va="center", zorder=5)
    ax.text(8.49, 0.68, "$A U_0 = 0$\n$r \\leq r_{\\mathrm{cap}} = 16$",
            fontsize=8.25, fontweight="bold", color=C_DARK, ha="center", va="center", linespacing=1.14, zorder=5)

    # Return arrow from Step 3 up-left into fp32 Bank
    ax.plot([8.49, 8.49], [1.72, 2.04], color=C_UNF, lw=1.15, zorder=4)
    ax.plot([8.49, 6.84], [2.04, 2.04], color=C_UNF, lw=1.15, zorder=4)
    ax.annotate("", xy=(6.84, 3.00), xytext=(6.84, 2.04),
                arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=1.15, mutation_scale=8.2, shrinkA=0, shrinkB=0), zorder=5)
    ax.text(7.72, 2.38, r"$O(1)$ bank", fontsize=8.35, fontweight="bold", color=C_UNF_DARK, ha="center", va="center", zorder=6)

    save_both(fig, "fig_method_unfolded_bank")


# =============================================================================
# Figure 3 (legacy): 858-layer Benford-Cauchy erasure and SR leakage (6.70 x 1.68 in)
# =============================================================================
def build_fig3_weight_law_858layers() -> None:
    all_data = {name: json.loads(p.read_text(encoding="utf-8")) for name, p in RAW_LAW2_FILES.items()}

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(FULL_W, 1.68), gridspec_kw={"wspace": 0.28})
    fig.subplots_adjust(top=0.735, bottom=0.25, left=0.082, right=0.985)

    # --- Panel (a): Benford-Cauchy RTN Erasure ---
    tau_grid = np.logspace(-3.3, 3.1, 180)
    bc_curve = np.array([p_zero_exact_bc(t) * 100.0 for t in tau_grid])
    ax0.plot(tau_grid, bc_curve, color=C_DARK, lw=1.75, zorder=5)

    for name, d in all_data.items():
        col, mk = MODEL_STYLE[name]
        recs = [r for r in d["all_layers_law2"]["frexp_all_layers"]["records"] if r["tau_p"] > 0 and r["p"] <= 14]
        ax0.scatter([r["tau_p"] for r in recs], [r["rtn_zero_frac"] * 100.0 for r in recs],
                    s=16, color=col, marker=mk, edgecolors="white", linewidths=0.35, alpha=0.90, zorder=4)

    ax0.axvspan(10, 80, color="#EDF2F7", alpha=0.88, zorder=0)
    ax0.axvspan(180, 1200, color="#FFF5F5", alpha=0.88, zorder=0)
    ax0.text(28, 7.0, "bf16", fontsize=8.65, color=C_GRAY, fontweight="bold", ha="center")
    ax0.text(460, 7.0, "FP8", fontsize=8.65, color=C_LEAK, fontweight="bold", ha="center")

    ax0.set_xscale("log")
    ax0.set_xlim(4e-4, 1.4e3)
    ax0.set_ylim(-4, 108)
    ax0.set_xticks([1e-3, 1e-1, 1e1, 1e3])
    ax0.set_xlabel(r"Grid-to-update ratio $\tau_p$")
    ax0.set_ylabel("RTN erased (%)")
    ax0.set_title("(a) RTN Erasure (Eq. 6, R²≥0.9991)", pad=4)
    ax0.grid(True, which="major")

    # --- Panel (b): SR Normalized Leakage ---
    for name, d in all_data.items():
        _, mk = MODEL_STYLE[name]
        recs = sorted([r for r in d["all_layers_law2"]["frexp_all_layers"]["records"] if r["tau_p"] >= 0.08],
                      key=lambda r: r["tau_p"])
        xs = [r["tau_p"] for r in recs]
        ax1.scatter(xs, [r["sr_D_raw"] for r in recs], s=16, color=C_SR, marker=mk,
                    edgecolors=C_DARK, linewidths=0.35, alpha=0.86, zorder=4)
        ax1.plot(xs, [r["rtn_D_raw"] for r in recs], color=C_RTN, lw=1.05, alpha=0.60, zorder=2)
        unf_pts = [(r["tau_p"], max(r["unfolded_drift_over_orth"], 3e-14))
                   for r in recs if r.get("unfolded_drift_over_orth") is not None]
        if unf_pts:
            ax1.scatter([u[0] for u in unf_pts], [u[1] for u in unf_pts], s=20, color=C_UNF,
                        marker="_", linewidths=1.5, alpha=0.92, zorder=3)

    tx = np.logspace(0.7, 2.95, 50)
    ax1.plot(tx, 0.36 * tx, color=C_SR, lw=1.3, ls="--", zorder=3)

    ax1.axvspan(10, 80, color="#EDF2F7", alpha=0.88, zorder=0)
    ax1.axvspan(180, 1200, color="#FFF5F5", alpha=0.88, zorder=0)
    ax1.text(28, 1.5e-7, "bf16", fontsize=8.65, color=C_GRAY, fontweight="bold", ha="center")
    ax1.text(460, 1.5e-7, "FP8", fontsize=8.65, color=C_LEAK, fontweight="bold", ha="center")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.08, 1.4e3)
    ax1.set_ylim(2e-14, 9.0e5)
    ax1.set_yticks([1e-13, 1e-9, 1e-5, 1e-1, 1e3])
    ax1.set_xlabel(r"Grid-to-update ratio $\tau_p$")
    ax1.set_ylabel(r"Null-space leak $D_{\mathrm{raw}}$")
    ax1.set_title("(b) Null-Space Leakage (858 Layers)", pad=4)
    ax1.grid(True, which="major")

    ax1.text(0.11, 5.2e5, "PM-SR (slope 1.07–1.08)\n289–317× in FP8",
             fontsize=8.55, color=C_SR, fontweight="bold", va="top", ha="left", linespacing=1.08)
    ax1.annotate("RTN (erased)", xy=(3.0, 0.14), xytext=(0.13, 2.2e-5),
                 fontsize=8.65, color=C_RTN, fontweight="bold", ha="left", va="top",
                 arrowprops=dict(arrowstyle="-|>", color=C_RTN, lw=0.85, connectionstyle="arc3,rad=0.14"))
    ax1.axhline(9.15e-14, color=C_UNF, lw=1.1, ls=":", alpha=0.90, zorder=2)
    ax1.text(0.11, 2.2e-12, r"Unfolded fp32 ($\leq 9.2{\times}10^{-14}$)",
             fontsize=8.65, color=C_UNF_DARK, fontweight="bold", va="bottom")

    shared_handles = [
        Line2D([0], [0], color=MODEL_STYLE[nm][0], marker=MODEL_STYLE[nm][1], lw=1.3,
               markersize=4.4, markeredgecolor="white", markeredgewidth=0.35, label=nm)
        for nm in ("Qwen3.5-9B", "Ministral-3-8B", "Llama-3.1-8B", "Qwen2.5-7B")
    ] + [Line2D([0], [0], color=C_DARK, lw=1.7, ls="-", label="Eq. 6 (BC)")]

    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.995),
        ncol=5,
        frameon=False,
        fontsize=8.65,
        handlelength=1.15,
        handletextpad=0.25,
        columnspacing=0.65,
        borderpad=0.10,
    )

    save_both(fig, "fig3_weight_law_858layers")


# =============================================================================
# Figure 4 (legacy): Single-column block floor (Eq. 5) vs. samplers (3.25 x 1.56 in)
# =============================================================================
def build_fig4_block_floor_and_quantizers() -> None:
    all_data = {name: json.loads(p.read_text(encoding="utf-8")) for name, p in RAW_LAW2_FILES.items()}
    corr_doc = json.loads(CORRELATED_ROUNDING_FILE.read_text(encoding="utf-8"))
    corr_sec = corr_doc.get("correlated_rounding") or corr_doc["honest_correlated_rounding"]
    ms = corr_sec["models_simulated_clean_bos_disk_cache"]

    fig, ax = plt.subplots(figsize=(COL_W, 1.56))
    fig.subplots_adjust(top=0.66, bottom=0.25, left=0.19, right=0.975)

    bs_all = np.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=np.float64)
    bs_sim = np.array([2, 4, 8, 16, 32, 64, 128], dtype=np.float64)
    mp = np.array([(1.0 - math.sqrt(b / 128.0)) ** 2 * 100.0 for b in bs_all])

    gsw_vals = np.array([
        [ms[t]["by_block_size"][str(int(b))]["gsw_achieved_over_indep_sr"] * 100.0 for b in bs_sim]
        for t in ("qwen35_9b", "llama8b", "qwen7b")
    ])
    grd_vals = np.array([
        [ms[t]["by_block_size"][str(int(b))]["greedy_exact_M200_over_indep_sr"] * 100.0 for b in bs_sim]
        for t in ("qwen35_9b", "llama8b", "qwen7b")
    ])

    ax.fill_between(bs_sim, gsw_vals.min(axis=0), gsw_vals.max(axis=0), color="#FED7D7", alpha=0.55, zorder=1)
    ax.plot(bs_sim, gsw_vals.mean(axis=0), color=C_LEAK, lw=1.55, ls="-.", marker="o", markersize=2.9, zorder=3)

    ax.fill_between(bs_sim, grd_vals.min(axis=0), grd_vals.max(axis=0), color="#FEFCBF", alpha=0.60, zorder=1)
    ax.plot(bs_sim, grd_vals.mean(axis=0), color=C_GREEDY, lw=1.55, ls=":", marker="s", markersize=2.9, zorder=3)

    ax.plot(bs_all[1:], mp[1:], color=C_DARK, lw=1.3, ls="--", label="MP bound", zorder=5)

    short_lbl = {
        "Ministral-3-8B": "Ministral",
        "Llama-3.1-8B": "Llama-8B",
        "Qwen2.5-7B": "Qwen2.5",
        "Qwen3.5-9B": "Qwen3.5",
    }
    for tag in ("ministral3_8b", "llama8b", "qwen7b", "qwen35_9b"):
        label = TAG_TO_LABEL[tag]
        col, mk = MODEL_STYLE[label]
        eq4 = all_data[label]["all_layers_law2"]["real_weight_block_correlated_eq4"]["by_block_size"]
        ys = np.array([100.0] + [eq4[str(int(b))]["real_w_eq4_over_indep_sr"] * 100.0 for b in bs_all[1:]])
        ax.plot(bs_all, ys, color=col, marker=mk, markersize=3.2, markeredgecolor="white",
                markeredgewidth=0.35, lw=1.35, alpha=0.94, label=short_lbl[label], zorder=4)

    # Clean, non-colliding direct annotations with generous breathing room
    ax.text(44.0, 100.5, "GSW (64–71%)", fontsize=8.50, color=C_LEAK, fontweight="bold", ha="center", va="bottom")
    ax.text(21.5, 67.5, "Greedy (52–59%)", fontsize=8.50, color=C_GREEDY, fontweight="bold", ha="center", va="center")

    ax.axvline(16, color=C_GRAY, lw=0.75, ls=":", alpha=0.65, zorder=2)
    ax.text(13.2, -5.0, "B=16: 15–38%", fontsize=8.50, color=C_DARK, fontweight="bold", ha="right", va="bottom")
    ax.annotate("Eq. 5\n≤0.003%", xy=(128.0, 1.5), xytext=(154.0, 9.5),
                fontsize=8.50, color=C_DARK, fontweight="bold", ha="right", va="bottom", linespacing=0.84,
                arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=0.78, shrinkA=1, shrinkB=1))

    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
    ax.set_xlim(0.82, 165)
    ax.set_ylim(-10.0, 130)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel(r"Block width $B_{\mathrm{corr}}$ ($k_0{=}128$)")
    ax.set_ylabel("Leak (% SR)")
    fig.text(0.56, 0.985, "Spectral Floor (Eq. 5) vs. Samplers", fontsize=9.0, fontweight="bold", ha="center", va="top")
    ax.grid(True, which="major")
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=3, frameon=False,
              fontsize=8.50, handlelength=1.05, handletextpad=0.20, columnspacing=0.45,
              borderpad=0.04, labelspacing=0.08)

    save_both(fig, "fig4_block_floor_and_quantizers")


# =============================================================================
# Figure 5 (Sec. 4.1 standalone): Act-FP32 activation isolation (3.25 x 1.60 in)
# =============================================================================
def build_fig5_act_isolation() -> None:
    models = [("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"), ("qwen35_9b", "Qwen3.5-9B")]
    opt1 = {t: json.loads((ISOLATION_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}

    fig, ax = plt.subplots(figsize=(COL_W, 1.60))
    fig.subplots_adjust(top=0.72, bottom=0.195, left=0.215, right=0.975)

    x = np.arange(len(models))
    w = 0.24
    act_fl = [opt1[t]["pillar_1c_base_isolation"]["pairwise_kl"]["pure_activation_floor_ActFp32_vs_ActBf16"]["kl_vocab_mean"] for t, _ in models]
    sr_k10 = [opt1[t]["pillar_1a_long_horizon"]["act_fp32_isolation_summary"]["K10"]["sr_KLv_ActFp32"] for t, _ in models]
    unf_k10 = [opt1[t]["pillar_1a_long_horizon"]["act_fp32_isolation_summary"]["K10"]["unfolded_KLv_ActFp32"] for t, _ in models]

    ax.bar(x - w, act_fl, width=w, color="#94A3B8", edgecolor=C_DARK, linewidth=0.55, label="bf16 act. floor")
    ax.bar(x, sr_k10, width=w, color=C_SR, edgecolor=C_DARK, linewidth=0.55, label="bf16 SR K=10")
    ax.bar(x + w, unf_k10, width=w, color=C_UNF, edgecolor=C_DARK, linewidth=0.55, label="Unfolded K=10")

    for i in range(len(models)):
        ratio = sr_k10[i] / unf_k10[i]
        xl = x[i]
        xr = x[i] + w
        yb = sr_k10[i] * 2.15
        ax.plot([xl, xl, xr, xr], [sr_k10[i] * 1.25, yb, yb, unf_k10[i] * 1.60],
                color=C_SR, lw=1.05, zorder=5)
        ax.text(x[i] + 0.5 * w, yb * 1.22, f"{ratio:.1f}×",
                fontsize=8.65, fontweight="bold", color=C_SR, ha="center", va="bottom")

    ax.annotate("666–790× bf16\nact. floor", xy=(0 - w + 0.08, act_fl[0] * 0.90), xytext=(0.44, 0.26),
                fontsize=8.65, color="#334155", fontweight="bold", ha="left", va="center", linespacing=1.02,
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=0.95, connectionstyle="arc3,rad=0.10"))

    ax.set_yscale("log")
    ax.set_xlim(-0.48, 2.48)
    ax.set_ylim(5e-6, 2.2)
    ax.set_yticks([1e-5, 1e-3, 1e-1])
    ax.set_xticks(x)
    ax.set_xticklabels(["Qwen2.5-7B", "Llama-8B", "Qwen3.5-9B"], fontsize=8.65)
    ax.set_ylabel(r"MMLU $D_{\mathrm{KL}}^{\mathrm{voc}}$")
    fig.text(0.56, 0.985, "Activation Noise Isolation (K=10)", fontsize=9.1, fontweight="bold", ha="center", va="top")
    ax.grid(True, which="major", axis="y")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.505, 0.875), ncol=3,
               frameon=False, fontsize=8.50, handlelength=0.80, handletextpad=0.18,
               columnspacing=0.45, borderpad=0.04)

    save_both(fig, "fig5_act_isolation")


# =============================================================================
# Figure 6 (legacy): W8A16 FP8-E4M3 K=100 Pareto plane and ratio bars (6.70 x 1.78 in)
# =============================================================================
def build_fig6_fp8_pareto_and_bars() -> None:
    models = [("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"), ("qwen35_9b", "Qwen3.5-9B")]
    p2 = {t: json.loads((WEIGHT_LAWS_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}
    colab = {t: json.loads((FP8_EXPORTS_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}
    cmain = {t: json.loads((STRESS_LATENCY_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(FULL_W, 1.78), gridspec_kw={"wspace": 0.28, "width_ratios": [1.06, 1.00]})
    fig.subplots_adjust(top=0.685, bottom=0.235, left=0.080, right=0.985)

    regimes = [
        ("Rec. RTN", "rec_rtn", C_SKY),
        ("PM-RTN", "pm_rtn", C_RTN),
        ("Unfolded fp32", "unfolded", C_UNF),
        ("PM-SR", "pm_sr", C_SR),
        ("PM-EF", "ef_cast", C_EF),
        ("Frozen Dither", "fd", C_FD),
        ("Rec. SR", "rec_sr", C_LEAK),
    ]

    data_pts = {rkey: [] for _, rkey, _ in regimes}
    for t, lbl in models:
        af_p2 = p2[t]["fp8_k100_ef_and_actfp32"]["act_fp32_at_k100"]
        unf_p2 = af_p2["fp8_unfolded_fp32_bank"]["mmlu_kl_vocab_vs_fp8_base"]
        unf_cb = colab[t]["fp8_unfolded_fp32_bank_k100"]["act_fp32"]["mmlu_kl_vocab_vs_fp8_base"]
        c1 = cmain[t]["pillar_c1_fp8_and_master"]["fp8_continual_k100"]

        data_pts["rec_rtn"].append((t, lbl, af_p2["fp8_recursive_rtn"]["mmlu_kl_vocab_vs_fp8_base"] / unf_p2,
                                    c1["fp8_recursive_rtn"]["100"]["weight_probe_alpha"]))
        data_pts["pm_rtn"].append((t, lbl, af_p2["fp8_persistent_master_ef"]["mmlu_kl_vocab_vs_fp8_base"] / unf_p2,
                                   p2[t]["fp8_k100_ef_and_actfp32"]["fp8_persistent_master_ef_k100"]["100"]["weight_probe_alpha"]))
        data_pts["unfolded"].append((t, lbl, 1.0, colab[t]["fp8_unfolded_fp32_bank_k100"]["probe_set"]["alpha"]))
        data_pts["pm_sr"].append((t, lbl, af_p2["fp8_persistent_master_sr"]["mmlu_kl_vocab_vs_fp8_base"] / unf_p2,
                                  c1["fp8_persistent_master_sr"]["100"]["weight_probe_alpha"]))
        data_pts["ef_cast"].append((t, lbl, colab[t]["fp8_ef_cast_genuine"]["act_fp32_at_k100"]["mmlu_kl_vocab_vs_fp8_base"] / unf_cb,
                                    colab[t]["fp8_ef_cast_genuine"]["horizons"]["100"]["instantaneous_probe_set"]["alpha"]))
        data_pts["fd"].append((t, lbl, colab[t]["fp8_frozen_dither"]["act_fp32_at_k100"]["mmlu_kl_vocab_vs_fp8_base"] / unf_cb,
                               colab[t]["fp8_frozen_dither"]["horizons"]["100"]["probe_set"]["alpha"]))
        data_pts["rec_sr"].append((t, lbl, af_p2["fp8_recursive_sr"]["mmlu_kl_vocab_vs_fp8_base"] / unf_p2,
                                   c1["fp8_recursive_sr"]["100"]["weight_probe_alpha"]))

    # --- Panel (a): 2D Pareto plane ---
    ax0.axhspan(-0.08, 0.30, color="#EFF6FF", alpha=0.72, zorder=0)
    ax0.axvspan(5.5, 320.0, color="#FEF2F2", alpha=0.68, zorder=0)
    ax0.axvline(1.0, color=C_UNF, lw=0.80, ls=":", alpha=0.60, zorder=1)
    ax0.axhline(1.0, color="#CBD5E0", lw=0.75, ls=":", zorder=1)

    ax0.text(4.6, -0.02, "Erased", fontsize=8.50, color=C_RTN, fontweight="bold", ha="right", va="bottom", alpha=0.85)
    ax0.text(265.0, -0.02, "Leak (≥9×)", fontsize=8.50, color=C_LEAK, fontweight="bold", ha="right", va="bottom", alpha=0.85)

    for rlbl, rkey, rcol in regimes:
        for t, lbl, xval, yval in data_pts[rkey]:
            _, mk = MODEL_STYLE[lbl]
            sz = 76 if rkey == "unfolded" else 30
            mk_use = "*" if rkey == "unfolded" else mk
            zord = 6 if rkey == "unfolded" else 5
            ax0.scatter([xval], [yval], s=sz, color=rcol, marker=mk_use,
                        edgecolor=C_DARK, linewidths=0.45, alpha=0.95, zorder=zord)

    # Clean, non-colliding direct labels in spacious open canvas
    ax0.text(0.056, 0.13, "Rec. RTN", fontsize=8.50, color=C_RTN, fontweight="bold", ha="center", va="bottom")
    ax0.text(0.32, 0.35, "PM-RTN", fontsize=8.50, color=C_RTN, fontweight="bold", ha="center", va="bottom")

    ax0.text(0.92, 1.10, "Unfolded fp32 (1×)", fontsize=8.50, color=C_UNF_DARK, fontweight="bold", ha="center", va="bottom")

    ax0.annotate("PM-SR / PM-EF\nPM-Dither (9.7–15.7×)",
                 xy=(11.6, 0.93), xytext=(6.2, 0.68),
                 fontsize=8.50, color=C_DARK, fontweight="bold", ha="center", va="top", linespacing=1.00,
                 arrowprops=dict(arrowstyle="-|>", color="#475569", lw=0.80, connectionstyle="arc3,rad=-0.12"))

    ax0.annotate("Rec. SR\n77–121×",
                 xy=(104.0, 0.93), xytext=(120.0, 0.68),
                 fontsize=8.50, color=C_LEAK, fontweight="bold", ha="center", va="top", linespacing=1.00,
                 arrowprops=dict(arrowstyle="-|>", color=C_LEAK, lw=0.80))

    ax0.set_xscale("log")
    ax0.set_xlim(0.015, 310.0)
    ax0.set_ylim(-0.08, 1.35)
    ax0.set_xticks([0.03, 0.1, 1, 10, 100])
    ax0.set_xticklabels(["0.03×", "0.1×", "1×", "10×", "100×"])
    ax0.set_yticks([0.0, 0.5, 1.0])
    ax0.set_xlabel("KL shift (Act-FP32, vs. unfolded)")
    ax0.set_ylabel(r"Retention $\alpha$")
    fig.text(0.285, 0.985, "(a) FP8 K=100: Retention vs. Shift", fontsize=9.1, fontweight="bold", ha="center", va="top")
    ax0.grid(True, which="major")

    shape_handles = [
        Line2D([0], [0], color="none", marker=MODEL_STYLE[lbl][1], markersize=4.6,
               markerfacecolor="#64748B", markeredgecolor=C_DARK, markeredgewidth=0.45, label=lbl)
        for _, lbl in models
    ] + [
        Line2D([0], [0], color="none", marker="*", markersize=6.6,
               markerfacecolor=C_UNF, markeredgecolor=C_DARK, markeredgewidth=0.45, label="Unfolded fp32"),
    ]
    ax0.legend(handles=shape_handles, loc="lower center", bbox_to_anchor=(0.49, 1.01), ncol=2, frameon=False,
               fontsize=8.50, handletextpad=0.18, columnspacing=0.55, borderpad=0.05, labelspacing=0.14)

    # --- Panel (b): Per-Model Distortion Ratio Bars ---
    x = np.arange(len(models))
    fp8_bars = [
        ("PM-RTN", "pm_rtn", C_RTN),
        ("PM-SR", "pm_sr", C_SR),
        ("PM-EF", "ef_cast", C_EF),
        ("Dither", "fd", C_FD),
        ("Rec. SR", "rec_sr", C_LEAK),
    ]
    bw5 = 0.155
    for bi, (blbl, bkey, bcol) in enumerate(fp8_bars):
        ratios = [pt[2] for pt in data_pts[bkey]]
        offs = x + (bi - 2.0) * bw5
        ax1.bar(offs, ratios, width=bw5, color=bcol, edgecolor=C_DARK, linewidth=0.50, label=blbl, zorder=3)
        if bkey == "rec_sr":
            for xi, rv in enumerate(ratios):
                ax1.text(offs[xi], rv * 1.18, f"{rv:.0f}×", fontsize=8.55, color=C_LEAK,
                         fontweight="bold", ha="center", va="bottom")

    for xi in range(len(models)):
        trio = [data_pts[k][xi][2] for k in ("pm_sr", "ef_cast", "fd")]
        top_v = max(trio)
        x_mid = x[xi] - 0.19
        ax1.text(x_mid, top_v * 1.48, f"{min(trio):.1f}–{top_v:.1f}×",
                 fontsize=8.50, color=C_DARK, fontweight="bold", ha="center", va="bottom")

    ax1.axhline(1.0, color=C_UNF, lw=1.35, ls=":", zorder=4, label="Unf. (1×)")
    ax1.text(-0.46, 1450.0, "PM-RTN: 0.23–0.44×", fontsize=8.50, color=C_RTN,
             fontweight="bold", ha="left", va="top")

    ax1.set_yscale("log")
    ax1.set_xlim(-0.54, 2.52)
    ax1.set_ylim(0.11, 2400.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Qwen2.5-7B", "Llama-8B", "Qwen3.5-9B"], fontsize=8.65)
    ax1.set_yticks([0.2, 1, 10, 100])
    ax1.set_yticklabels(["0.2×", "1×", "10×", "100×"])
    ax1.set_ylabel("KL ratio vs. unfolded")
    fig.text(0.76, 0.985, "(b) Per-Model Shift (W8A16 FP8)", fontsize=9.1, fontweight="bold", ha="center", va="top")
    ax1.grid(True, which="major", axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False,
               fontsize=8.50, handlelength=0.95, handletextpad=0.20, columnspacing=0.48, borderpad=0.05, labelspacing=0.14)

    save_both(fig, "fig6_fp8_pareto_and_bars")


# =============================================================================
# Figure 7 (legacy): Dolly-15k frontier and FP8 CL4 Pareto plane (6.70 x 1.96 in)
# =============================================================================
def build_fig7_dolly_pareto_and_cl4_fp8() -> None:
    models = [("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"), ("qwen35_9b", "Qwen3.5-9B")]
    opt1 = {t: json.loads((ISOLATION_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}
    cdolly = {t: json.loads((DOLLY_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}
    ccl4 = {t: _load_merged_cl4(t) for t, _ in models}

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(FULL_W, 1.96), gridspec_kw={"wspace": 0.27, "width_ratios": [1.00, 1.08]})
    fig.subplots_adjust(top=0.68, bottom=0.22, left=0.082, right=0.985)

    # --- Panel (a): Continuous Dolly-15k frontier ---
    dolly_regimes = [
        ("Step RTN", "folded_bf16_rtn", "opt1", C_RTN),
        ("TB-RTN", "task_boundary_fold_bf16_rtn", "c3", C_SKY),
        ("Step SR", "folded_bf16_faircast_sr", "opt1", C_SR),
        ("PM-SR", "persistent_master_bf16_faircast_sr", "c3", C_LEAK),
        ("Full r=128", "unfolded_fp32_bank", "opt1", C_DARK),
        ("Unf. r=16", "unfolded_fp32_fixed_r16_svd", "c3", C_UNF),
    ]

    ax0.axhspan(66.0, 87.5, color="#EFF6FF", alpha=0.58, zorder=0)
    ax0.axhline(100.0, color="#CBD5E0", lw=0.80, ls=":", zorder=1)
    ax0.axvline(1.0, color=C_LEAK, lw=0.85, ls="--", alpha=0.55, zorder=2)

    for rlbl, rkey, rsrc, rcol in dolly_regimes:
        for t, lbl in models:
            _, mk = MODEL_STYLE[lbl]
            ref_kl4 = cdolly[t]["pillar_c2_dolly_extension"]["regimes"]["persistent_master_bf16_faircast_sr"]["checkpoints"]["8"]["mmlu_kl_4way_vs_base"]
            ref_nll = opt1[t]["pillar_1b_learned_continual"]["regimes"]["unfolded_fp32_bank"]["checkpoints"]["8"]["seen_tasks_val_nll_delta_vs_base"]
            r = (opt1[t]["pillar_1b_learned_continual"]["regimes"][rkey]["checkpoints"]["8"]
                 if rsrc == "opt1"
                 else cdolly[t]["pillar_c2_dolly_extension"]["regimes"][rkey]["checkpoints"]["8"])
            xval = r["mmlu_kl_4way_vs_base"] / ref_kl4
            yval = 100.0 * r["seen_tasks_val_nll_delta_vs_base"] / ref_nll
            if rkey == "unfolded_fp32_fixed_r16_svd":
                ax0.scatter([xval], [yval], s=38, color=rcol, marker=mk,
                            edgecolor=C_DARK, linewidths=0.65, alpha=0.98, zorder=7)
            elif rkey == "unfolded_fp32_bank":
                ax0.scatter([xval], [yval], s=28, facecolor="white", marker=mk,
                            edgecolor=C_DARK, linewidths=1.15, alpha=0.98, zorder=6)
            elif rkey == "task_boundary_fold_bf16_rtn":
                ax0.scatter([xval], [yval], s=24, color=rcol, marker=mk,
                            edgecolor="#0369A1", linewidths=0.65, alpha=0.96, zorder=5)
            elif rkey == "persistent_master_bf16_faircast_sr":
                ax0.scatter([xval], [yval], s=25, color=rcol, marker=mk,
                            edgecolor="white", linewidths=0.55, alpha=0.96, zorder=6)
            else:
                ax0.scatter([xval], [yval], s=24, color=rcol, marker=mk,
                            edgecolor="white", linewidths=0.50, alpha=0.95, zorder=5)

    ax0.annotate("Unf. r=16\n(lower KL)", xy=(0.359, 96.7), xytext=(0.295, 89.7),
                 fontsize=8.50, color=C_UNF_DARK, fontweight="bold", ha="left", va="center", linespacing=0.96,
                 arrowprops=dict(arrowstyle="-|>", color=C_UNF, lw=0.90, shrinkA=1, shrinkB=2))
    ax0.annotate("Full r=128", xy=(0.474, 99.1), xytext=(0.59, 92.4),
                 fontsize=8.50, color=C_DARK, fontweight="bold", ha="center", va="center",
                 arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=0.80, shrinkA=1, shrinkB=2))
    ax0.annotate("TB-RTN", xy=(0.882, 98.0), xytext=(0.84, 90.0),
                 fontsize=8.50, color=C_SKY_TXT, fontweight="bold", ha="center", va="center",
                 arrowprops=dict(arrowstyle="-|>", color=C_SKY_TXT, lw=0.85, shrinkA=1, shrinkB=2))
    ax0.text(0.98, 80.0, "PM-SR\n(1× ref.)", fontsize=8.50, color=C_LEAK, fontweight="bold",
             ha="right", va="center", linespacing=0.96)
    ax0.text(0.51, 75.5, "Step RTN\n(70–85% gain)", fontsize=8.50, color=C_RTN, fontweight="bold",
             ha="left", va="center", linespacing=0.98)

    ax0.set_xlim(0.28, 1.15)
    ax0.set_ylim(66.0, 103.8)
    ax0.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax0.set_yticks([70, 80, 90, 100])
    ax0.set_xlabel(r"MMLU $D_{\mathrm{KL}}^{4\mathrm{w}}$ vs. PM-SR (lower better)")
    ax0.set_ylabel("Dolly NLL gain (% of r=128)")
    ax0.set_title("(a) Dolly-15k Frontier (bf16, T=8)", pad=5, fontsize=9.1)
    ax0.grid(True, which="major")

    # --- Panel (b): 2D Pareto Frontier — FP8 CL4 Mean ACC (%) vs. U_0 Leakage (Log) ---
    seeds = ("42", "43", "44")
    cl4_specs = [
        ("Step RTN", "fp8_recursive_step_rtn", C_RTN),
        ("PM-RTN", "fp8_persistent_master_ef", C_EF),
        ("PM-SR", "fp8_persistent_master_sr", C_LEAK),
        ("Step SR", "fp8_recursive_step_sr", C_SR),
        ("Unf. r=16", "fp8_unfolded_fp32_fixed_r16_svd", C_UNF),
    ]

    ax1.axvspan(1.8e-16, 4.5e-14, color="#ECFDF5", alpha=0.88, zorder=0)

    # Subtle per-model horizontal guide lines connecting Unf. r=16 ACC across the 10^14x canyon
    short_m = {"qwen35_9b": "Qwen3.5-9B", "qwen7b": "Qwen2.5-7B", "llama8b": "Llama-8B"}
    lbl_dy = {"qwen35_9b": 0.22, "qwen7b": 0.30, "llama8b": 0.38}
    for t, lbl in models:
        unf_acc = float(np.mean([ccl4[t]["runs"][s]["fp8_unfolded_fp32_fixed_r16_svd"]["final_avg_acc"] * 100.0 for s in seeds]))
        ax1.axhline(unf_acc, color="#CBD5E0", lw=0.70, ls=":", zorder=1)
        ax1.text(3.5e-10, unf_acc + lbl_dy[t], short_m[t], fontsize=8.50, color="#64748B",
                 ha="left", va="bottom", style="italic")

    for blbl, bkey, bcol in cl4_specs:
        for t, lbl in models:
            _, mk = MODEL_STYLE[lbl]
            acc_mean = float(np.mean([ccl4[t]["runs"][s][bkey]["final_avg_acc"] * 100.0 for s in seeds]))
            u0_mean = float(np.mean([ccl4[t]["runs"][s][bkey]["cum_probe_u0_leak_sq"] for s in seeds]))
            if bkey == "fp8_unfolded_fp32_fixed_r16_svd":
                ax1.scatter([u0_mean], [acc_mean], s=42, color=bcol, marker=mk,
                            edgecolor=C_DARK, linewidths=0.60, alpha=0.98, zorder=7)
            else:
                ax1.scatter([u0_mean], [acc_mean], s=27, color=bcol, marker=mk,
                            edgecolor="white", linewidths=0.50, alpha=0.96, zorder=5)

    # Highlight the ~10^14x orthogonality chasm cleanly in open whitespace (strictly left of Step RTN)
    ax1.annotate("", xy=(3.5e-14, 85.20), xytext=(2.8e-4, 85.20),
                 arrowprops=dict(arrowstyle="<->", color=C_UNF_DARK, lw=1.0, shrinkA=1, shrinkB=1), zorder=5)
    ax1.text(3.2e-9, 85.40, r"$\sim 10^{13}\text{–}10^{15}\times$ lower $U_0$ leak",
             fontsize=8.50, color=C_UNF_DARK, fontweight="bold", ha="center", va="bottom")

    ax1.text(4.5e-16, 92.65, "Unf. r=16\n(top-left Pareto)", fontsize=8.50, color=C_UNF_DARK,
             fontweight="bold", ha="left", va="bottom", linespacing=0.90)
    ax1.annotate("Step RTN (lower ACC)", xy=(4.6e-3, 84.35), xytext=(2.2e-3, 82.95),
                 fontsize=8.50, color=C_RTN, fontweight="bold", ha="right", va="center",
                 arrowprops=dict(arrowstyle="-|>", color=C_RTN, lw=0.85, shrinkA=2, shrinkB=2))
    ax1.annotate("PM-RTN\n(400% host)", xy=(0.085, 92.30), xytext=(0.014, 93.85),
                 fontsize=8.50, color=C_EF, fontweight="bold", ha="right", va="center", linespacing=0.90,
                 arrowprops=dict(arrowstyle="-|>", color=C_EF, lw=0.85, shrinkA=2, shrinkB=2))
    ax1.text(26.0, 82.10, "PM-SR /\nStep SR", fontsize=8.50, color=C_LEAK,
             fontweight="bold", ha="right", va="bottom", linespacing=0.90)

    ax1.set_xscale("log")
    ax1.set_xlim(2.0e-16, 35.0)
    ax1.set_ylim(81.8, 95.8)
    ax1.set_xticks([1e-15, 1e-10, 1e-5, 1e0])
    ax1.set_yticks([84, 86, 88, 90, 92, 94])
    ax1.set_xlabel(r"Protected-subspace $U_0$ leak (log, lower better)")
    ax1.set_ylabel("FP8 CL4 Mean ACC (%)")
    ax1.set_title("(b) FP8 CL4 Frontier: ACC vs. $U_0$ Leak (3 Seeds)", pad=5, fontsize=9.0)
    ax1.grid(True, which="major")

    # Unified, frameless 2-row figure-top legend (3 model shapes + 4 shared methods only)
    shape_handles = [
        Line2D([0], [0], color="none", marker=MODEL_STYLE[lbl][1], markersize=4.6,
               markerfacecolor="#64748B", markeredgecolor=C_DARK, markeredgewidth=0.45, label=lbl)
        for _, lbl in models
    ]
    method_handles = [
        Line2D([0], [0], color="none", marker="o", markersize=5.0, markerfacecolor=C_UNF,
               markeredgecolor=C_DARK, markeredgewidth=0.50, label="Unf. r=16 (ours)"),
        Line2D([0], [0], color="none", marker="o", markersize=4.8, markerfacecolor=C_RTN,
               markeredgecolor=C_DARK, markeredgewidth=0.45, label="Step RTN"),
        Line2D([0], [0], color="none", marker="o", markersize=4.8, markerfacecolor=C_LEAK,
               markeredgecolor=C_DARK, markeredgewidth=0.45, label="PM-SR"),
        Line2D([0], [0], color="none", marker="o", markersize=4.8, markerfacecolor=C_SR,
               markeredgecolor=C_DARK, markeredgewidth=0.45, label="Step SR"),
    ]
    fig.legend(handles=shape_handles, loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=3, frameon=False,
               fontsize=8.60, handletextpad=0.22, columnspacing=1.15, borderpad=0.04)
    fig.legend(handles=method_handles, loc="upper center", bbox_to_anchor=(0.52, 0.905), ncol=4, frameon=False,
               fontsize=8.60, handletextpad=0.22, columnspacing=1.05, borderpad=0.04)

    save_both(fig, "fig7_dolly_pareto_and_cl4_fp8")


# =============================================================================
# Figure 8 (compact single-column): A100 L=1 serving latency (3.25 x 2.15 in)
# =============================================================================
def build_fig8_latency_compact() -> None:
    models = [("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"), ("qwen35_9b", "Qwen3.5-9B")]
    cmain = {t: json.loads((STRESS_LATENCY_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}

    fig = plt.figure(figsize=(COL_W, 2.15))
    gs = GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.82, 1.04], wspace=0.28,
        left=0.18, right=0.975, top=0.68, bottom=0.15,
    )
    ax_l1 = fig.add_subplot(gs[0])
    ax_l2 = fig.add_subplot(gs[1])

    lat_specs = [
        ("Eager base", "base_bf16", "l1_eager_step", "#CBD5E0"),
        ("Eager r=16", "minimal_static_r16", "l1_eager_step", C_SR),
        ("Comp. base", "base_bf16", "l1_compiled_step", "#4A5568"),
        ("Comp. r=16", "minimal_static_r16", "l1_compiled_step", C_UNF),
    ]
    bw4 = 0.19

    x_left = np.arange(2)
    for bi, (blbl, ckey, mkey, bcol) in enumerate(lat_specs):
        vals = [cmain[t]["pillar_c4_compiled_latency"]["configs"][ckey][mkey]["l1_step_ms"] for t, _ in models[:2]]
        offs = x_left + (bi - 1.5) * bw4
        ax_l1.bar(offs, vals, width=bw4, color=bcol, edgecolor=C_DARK, linewidth=0.50, label=blbl, zorder=3)
        if ckey == "minimal_static_r16" and mkey == "l1_compiled_step":
            for xi, (t, _) in enumerate(models[:2]):
                ov = cmain[t]["pillar_c4_compiled_latency"]["configs"][ckey]["l1_compiled_overhead_pct"]
                ax_l1.text(offs[xi] - 0.01, vals[xi] + 3.0, f"+{ov:.1f}%", fontsize=8.65, color=C_UNF_DARK,
                           fontweight="bold", ha="center", va="bottom")

    ax_l1.set_xticks(x_left)
    ax_l1.set_xticklabels(["Qwen2.5", "Llama-8B"], fontsize=8.65)
    ax_l1.set_xlim(-0.52, 1.64)
    ax_l1.set_ylim(0.0, 96.0)
    ax_l1.set_yticks([0, 30, 60, 90])
    ax_l1.set_ylabel("L=1 latency (ms)", fontsize=8.7)
    ax_l1.grid(True, which="major", axis="y")

    x_right = np.arange(1)
    for bi, (blbl, ckey, mkey, bcol) in enumerate(lat_specs):
        val = cmain["qwen35_9b"]["pillar_c4_compiled_latency"]["configs"][ckey][mkey]["l1_step_ms"]
        off = x_right + (bi - 1.5) * bw4
        ax_l2.bar(off, [val], width=bw4, color=bcol, edgecolor=C_DARK, linewidth=0.50, zorder=3)
        if ckey == "minimal_static_r16" and mkey == "l1_compiled_step":
            ov = cmain["qwen35_9b"]["pillar_c4_compiled_latency"]["configs"][ckey]["l1_compiled_overhead_pct"]
            ax_l2.text(off[0] - 0.02, val + 3.5, f"+{ov:.1f}%", fontsize=8.65, color=C_UNF_DARK,
                       fontweight="bold", ha="center", va="bottom")

    ax_l2.text(0.03, 168.0, "PyTorch\nfallback", fontsize=8.65, color=C_GRAY,
               fontweight="bold", ha="center", va="top", linespacing=1.0)
    ax_l2.set_xticks(x_right)
    ax_l2.set_xticklabels(["Qwen3.5"], fontsize=8.65)
    ax_l2.set_xlim(-0.52, 0.56)
    ax_l2.set_ylim(0.0, 176.0)
    ax_l2.set_yticks([0, 60, 120])
    ax_l2.grid(True, which="major", axis="y")

    handles_b, labels_b = ax_l1.get_legend_handles_labels()
    fig.legend(handles=handles_b, labels=labels_b, loc="upper center", bbox_to_anchor=(0.56, 0.89), ncol=2,
               fontsize=8.65, handlelength=1.0, handletextpad=0.22, columnspacing=0.55, borderpad=0.18, labelspacing=0.14)
    fig.text(0.56, 0.985, "A100 L=1 Serving Latency (bf16)", fontsize=9.1, fontweight="bold", ha="center", va="top")

    save_both(fig, "fig8_latency_compact")


# =============================================================================
# Appendix C Figure: Long-horizon bf16 K=1-500 folding drift (5.50 x 2.38 in)
# =============================================================================
def build_fig_app_bf16_horizon() -> None:
    models = [("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"), ("qwen35_9b", "Qwen3.5-9B")]
    opt1 = {t: json.loads((ISOLATION_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}
    cmain = {t: json.loads((STRESS_LATENCY_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}

    fig, ax = plt.subplots(figsize=(APP_HORIZON_W, 2.38))
    fig.subplots_adjust(top=0.75, bottom=0.19, left=0.115, right=0.975)
    _clean_axes(ax)

    ks_bf16 = [1, 10, 50, 100, 250, 500]
    sr_k500, pm_k500 = [], []
    for t, lbl in models:
        col, mk = MODEL_STYLE[lbl]
        p1a = opt1[t]["pillar_1a_long_horizon"]["regimes"]
        pm = cmain[t]["pillar_c1_fp8_and_master"]["bf16_persistent_master_k500"]
        r_sr = [p1a["folded_bf16_faircast_sr"][str(k)]["mmlu_kl_vocab_vs_base"] /
                p1a["unfolded_fp32_bank"][str(k)]["mmlu_kl_vocab_vs_base"] for k in ks_bf16]
        r_pm = [pm[str(k)]["mmlu_kl_vocab_vs_base"] /
                p1a["unfolded_fp32_bank"][str(k)]["mmlu_kl_vocab_vs_base"] for k in ks_bf16]
        sr_k500.append(r_sr[-1])
        pm_k500.append(r_pm[-1])
        ax.plot(ks_bf16, r_sr, color=col, marker=mk, markersize=4.8, markeredgecolor="white",
                markeredgewidth=0.40, lw=1.75, label=lbl, zorder=4)
        ax.plot(ks_bf16, r_pm, color=col, marker=mk, markersize=4.0, markerfacecolor="white",
                markeredgewidth=1.0, lw=1.30, ls="--", alpha=0.92, zorder=3)

    ax.axhline(1.0, color=C_UNF, lw=1.35, ls=":", zorder=2)
    ax.text(0.95, 0.87, "Unfolded fp32 (1.0×)", fontsize=8.65, color=C_UNF_DARK,
            fontweight="bold", va="top", ha="left")

    ax.text(12.0, 11.4,
            f"Solid: Per-step bf16 SR (grows to {min(sr_k500):.1f}–{max(sr_k500):.1f}×)",
            fontsize=8.65, color=C_DARK, fontweight="bold", ha="left")
    ax.text(620.0, 0.65,
            f"Dashed: PM-SR (200% host, {min(pm_k500):.1f}–{max(pm_k500):.1f}× at K=500)",
            fontsize=8.65, color="#334155", fontweight="bold", ha="right")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.82, 720)
    ax.set_ylim(0.55, 16.5)
    ax.set_xticks([1, 10, 50, 100, 250, 500])
    ax.set_xticklabels(["1", "10", "50", "100", "250", "500"], fontsize=8.65)
    ax.set_yticks([1, 2, 4, 8, 16])
    ax.set_yticklabels(["1×", "2×", "4×", "8×", "16×"])
    ax.set_xlabel("Sequential orthogonal updates (K)")
    ax.set_ylabel(r"MMLU $D_{\mathrm{KL}}^{\mathrm{voc}}$ ratio vs. unfolded")
    fig.text(0.54, 0.985, "Long-Horizon bf16 Folding Under Act-BF16 (K=1–500)",
             fontsize=9.2, fontweight="bold", ha="center", va="top")
    ax.grid(True, which="major")

    handles, _ = ax.get_legend_handles_labels()
    handles.extend([
        Line2D([0], [0], color=C_DARK, lw=1.6, ls="-", label="Per-step SR"),
        Line2D([0], [0], color=C_DARK, lw=1.3, ls="--", label="PM-SR"),
    ])
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=5, frameon=False,
              fontsize=8.55, handlelength=1.2, handletextpad=0.22, columnspacing=0.48, borderpad=0.10)

    save_both(fig, "fig_app_bf16_horizon")


# =============================================================================
# Appendix D Figure: Extra memory and A100 L=1 serving latency (6.50 x 2.62 in)
# =============================================================================
def build_fig_app_systems_vram_latency() -> None:
    models = [("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"), ("qwen35_9b", "Qwen3.5-9B")]
    cmain = {t: json.loads((STRESS_LATENCY_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}

    fig = plt.figure(figsize=(APP_SYSTEMS_W, 2.62))
    outer = GridSpec(
        1, 2, figure=fig,
        width_ratios=[0.96, 1.32], wspace=0.28,
        left=0.220, right=0.985, top=0.745, bottom=0.205,
    )

    # --- Panel (a): Extra Memory by Host Location (Horizontal Log Bars) ---
    ax_v = fig.add_subplot(outer[0, 0])
    _clean_axes(ax_v)
    r16_bf16 = [100.0 * cmain[t]["pillar_c4_compiled_latency"]["configs"]["minimal_static_r16"]["adapter_vram_mb"] / TARGET_LINEAR_BF16_MIB[t] for t, _ in models]
    r16_fp8 = [2.0 * v for v in r16_bf16]

    cats = [
        ("Unfolded r=16 (bf16)", float(np.mean(r16_bf16)), C_UNF, False, f"{min(r16_bf16):.2f}–{max(r16_bf16):.2f}%"),
        ("Unfolded r=16 (FP8)", float(np.mean(r16_fp8)), "#66C2A5", False, f"{min(r16_fp8):.2f}–{max(r16_fp8):.2f}%"),
        ("PM-SR (bf16)", 200.0, C_SR, True, "200% host"),
        ("PM-SR / PM-Dither (FP8)", 400.0, C_FD, True, "400% host"),
        ("PM-EF (FP8)", 800.0, C_EF, True, "800% host"),
    ]
    ys = np.arange(len(cats))
    for yi, (lbl, val, col, is_host, txt) in enumerate(cats):
        hatch = "///" if is_host else ""
        ax_v.barh([yi], [val], height=0.60, color=col, edgecolor=C_DARK, lw=0.55, hatch=hatch, zorder=3)
        txt_col = C_UNF_DARK if col in (C_UNF, "#66C2A5") else col
        ax_v.text(val * 1.25, yi, txt, fontsize=8.55, fontweight="bold",
                  color=txt_col, va="center", ha="left")

    ax_v.set_xscale("log")
    ax_v.set_xlim(0.7, 26000.0)
    ax_v.set_xticks([1, 10, 100, 1000])
    ax_v.set_xticklabels(["1%", "10%", "100%", "1000%"])
    ax_v.set_yticks(ys)
    ax_v.set_yticklabels([c[0] for c in cats], fontsize=8.45)
    ax_v.set_xlabel("Extra memory (% adapted linear;\nPM = 0% serving)", fontsize=8.45, linespacing=1.02)
    ax_v.grid(True, which="major", axis="x")

    vram_leg = [
        mpatches.Patch(facecolor=C_UNF, edgecolor=C_DARK, label="Serving GPU"),
        mpatches.Patch(facecolor=C_SR, edgecolor=C_DARK, hatch="///", label="Trainer host"),
    ]
    ax_v.legend(handles=vram_leg, loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=2, frameon=False,
                fontsize=8.60, handlelength=1.0, handletextpad=0.22, columnspacing=0.50, borderpad=0.10)
    fig.text(0.32, 0.985, "(a) Extra Memory: Serving vs. Host", fontsize=9.1, fontweight="bold", ha="center", va="top")

    # --- Panel (b): Split-Scale A100 L=1 Latency (r=16 & r=32) ---
    inner_l = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], width_ratios=[1.92, 1.06], wspace=0.28)
    ax_l1 = fig.add_subplot(inner_l[0])
    ax_l2 = fig.add_subplot(inner_l[1])
    _clean_axes(ax_l1)
    _clean_axes(ax_l2)

    lat_specs = [
        ("Eager base", "base_bf16", "l1_eager_step", "#CBD5E0"),
        ("Eager r=16", "minimal_static_r16", "l1_eager_step", C_SR),
        ("Comp. base", "base_bf16", "l1_compiled_step", "#4A5568"),
        ("Comp. r=16", "minimal_static_r16", "l1_compiled_step", C_UNF),
        ("Comp. r=32", "minimal_static_r32", "l1_compiled_step", C_RTN),
    ]
    bw5 = 0.155

    x_left = np.arange(2)
    for bi, (blbl, ckey, mkey, bcol) in enumerate(lat_specs):
        vals = [cmain[t]["pillar_c4_compiled_latency"]["configs"][ckey][mkey]["l1_step_ms"] for t, _ in models[:2]]
        offs = x_left + (bi - 2.0) * bw5
        ax_l1.bar(offs, vals, width=bw5, color=bcol, edgecolor=C_DARK, linewidth=0.50, label=blbl, zorder=3)
        if ckey == "minimal_static_r16" and mkey == "l1_compiled_step":
            for xi, (t, _) in enumerate(models[:2]):
                ov = cmain[t]["pillar_c4_compiled_latency"]["configs"][ckey]["l1_compiled_overhead_pct"]
                ax_l1.text(offs[xi] + 0.08, vals[xi] + 3.0, f"+{ov:.1f}%", fontsize=8.60, color=C_UNF_DARK,
                           fontweight="bold", ha="center", va="bottom")

    ax_l1.set_xticks(x_left)
    ax_l1.set_xticklabels(["Qwen2.5-7B", "Llama-3.1-8B"], fontsize=8.35)
    ax_l1.set_xlim(-0.56, 1.62)
    ax_l1.set_ylim(0.0, 96.0)
    ax_l1.set_yticks([0, 30, 60, 90])
    ax_l1.set_ylabel("L=1 latency (ms)", fontsize=8.65)
    ax_l1.grid(True, which="major", axis="y")

    x_right = np.arange(1)
    for bi, (blbl, ckey, mkey, bcol) in enumerate(lat_specs):
        val = cmain["qwen35_9b"]["pillar_c4_compiled_latency"]["configs"][ckey][mkey]["l1_step_ms"]
        off = x_right + (bi - 2.0) * bw5
        ax_l2.bar(off, [val], width=bw5, color=bcol, edgecolor=C_DARK, linewidth=0.50, zorder=3)
        if ckey == "minimal_static_r16" and mkey == "l1_compiled_step":
            ov = cmain["qwen35_9b"]["pillar_c4_compiled_latency"]["configs"][ckey]["l1_compiled_overhead_pct"]
            ax_l2.text(off[0] + 0.06, val + 3.5, f"+{ov:.1f}%", fontsize=8.60, color=C_UNF_DARK,
                       fontweight="bold", ha="center", va="bottom")

    ax_l2.text(0.04, 168.0, "PyTorch\nfallback", fontsize=8.60, color=C_GRAY,
               fontweight="bold", ha="center", va="top", linespacing=1.0)
    ax_l2.set_xticks(x_right)
    ax_l2.set_xticklabels(["Qwen3.5-9B"], fontsize=8.45)
    ax_l2.set_xlim(-0.54, 0.56)
    ax_l2.set_ylim(0.0, 176.0)
    ax_l2.set_yticks([0, 60, 120])
    ax_l2.grid(True, which="major", axis="y")

    handles_b, labels_b = ax_l1.get_legend_handles_labels()
    fig.legend(handles=handles_b, labels=labels_b, loc="upper center", bbox_to_anchor=(0.77, 0.90), ncol=3, frameon=False,
               fontsize=8.55, handlelength=0.95, handletextpad=0.18, columnspacing=0.38, borderpad=0.10, labelspacing=0.14)
    fig.text(0.77, 0.985, "(b) A100 L=1 Serving Latency (bf16)", fontsize=9.1, fontweight="bold", ha="center", va="top")

    save_both(fig, "fig_app_systems_vram_latency")


# =============================================================================
# Appendix Figure A1: AdamW Benford-Cauchy validation (6.70 x 2.58 in)
# =============================================================================
def build_fig_app_adamw_bc() -> None:
    models = [("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"), ("qwen35_9b", "Qwen3.5-9B")]
    p2 = {t: json.loads((WEIGHT_LAWS_DIR / f"{t}.json").read_text(encoding="utf-8")) for t, _ in models}
    corr_doc = json.loads(CORRELATED_ROUNDING_FILE.read_text(encoding="utf-8"))
    surv_audit = corr_doc["raw_disk_audits"]["ii_surviving_fraction_1_minus_p_zero"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(FULL_W, 2.58), gridspec_kw={"wspace": 0.28, "width_ratios": [1.04, 1.0]})
    fig.subplots_adjust(top=0.73, bottom=0.20, left=0.082, right=0.985)
    _clean_axes(ax0)
    _clean_axes(ax1)

    # --- Panel (a): Real Unscaled 1x AdamW Erasure vs. Exact Benford-Cauchy Curve ---
    tau_grid = np.logspace(0.0, 3.05, 180)
    bc_curve = np.array([p_zero_exact_bc(t) * 100.0 for t in tau_grid])
    ax0.plot(tau_grid, bc_curve, color=C_DARK, lw=1.8, zorder=3, label="Eq. 6")

    for t, lbl in models:
        recs = [r for r in p2[t]["all_layers_law2"]["frexp_all_layers"]["records"]
                if r["tau_p"] >= 1.0 and r["p"] <= 14]
        ax0.scatter([r["tau_p"] for r in recs], [r["rtn_zero_frac"] * 100.0 for r in recs],
                    s=12, color="#CBD5E0", marker="o", alpha=0.75, zorder=2)

    for t, lbl in models:
        col, mk = MODEL_STYLE[lbl]
        ad = p2[t]["fp8_cl4_svd_ef"]["real_adamw_benford_cauchy"]
        ax0.scatter([ad["bf16_unscaled_1x_median_tau7"]], [ad["bf16_unscaled_1x_mean_emp_pct"]],
                    s=50, color=col, marker=mk, edgecolor=C_DARK, lw=0.7, zorder=6, label=lbl)
        ax0.scatter([ad["ocp_fp8_unscaled_1x_median_tau3"]], [ad["ocp_fp8_unscaled_1x_mean_emp_pct"]],
                    s=50, color=col, marker=mk, edgecolor=C_DARK, lw=0.7, zorder=6)

    ax0.axvspan(20, 60, color="#EDF2F7", alpha=0.80, zorder=0)
    ax0.axvspan(380, 900, color="#FFF5F5", alpha=0.80, zorder=0)
    ax0.text(36, 50.0, "bf16 1×\nAdamW\n(92.0–92.8%)", fontsize=8.65, color=C_DARK,
             fontweight="bold", ha="center", va="bottom", linespacing=1.04)
    ax0.text(560, 50.0, "FP8 1×\nAdamW\n(99.3–99.5%)", fontsize=8.65, color=C_LEAK,
             fontweight="bold", ha="center", va="bottom", linespacing=1.04)

    ax0.set_xscale("log")
    ax0.set_xlim(1.0, 1100.0)
    ax0.set_ylim(20.0, 105.0)
    ax0.set_xticks([1, 10, 100, 1000])
    ax0.set_xlabel(r"Median grid-to-update ratio ($\tau_7$ or $\tau_3$)")
    ax0.set_ylabel("RTN erased (%)")
    ax0.set_title("(a) Unscaled 1× AdamW vs. Eq. 6", pad=4)
    ax0.grid(True, which="major")

    # --- Panel (b): Tail Surviving Fraction (1 - p_zero) & Rescaled 0.25x-16x R2 ---
    x = np.arange(len(models))
    bw = 0.19
    bf_emp = [surv_audit[t]["real_adamw_unscaled_1x"]["bf16_1x_surviving_emp_pct"] for t, _ in models]
    bf_bc = [surv_audit[t]["real_adamw_unscaled_1x"]["bf16_1x_surviving_bc_pct"] for t, _ in models]
    fp_emp = [surv_audit[t]["real_adamw_unscaled_1x"]["ocp_fp8_1x_surviving_emp_pct"] for t, _ in models]
    fp_bc = [surv_audit[t]["real_adamw_unscaled_1x"]["ocp_fp8_1x_surviving_bc_pct"] for t, _ in models]

    ax1.bar(x - 1.5 * bw, bf_emp, width=bw, color=C_RTN, edgecolor=C_DARK, lw=0.50, label="bf16 Emp.", zorder=3)
    ax1.bar(x - 0.5 * bw, bf_bc, width=bw, color="#93C5FD", edgecolor=C_DARK, lw=0.50, hatch="///", label="bf16 Eq. 6", zorder=3)
    ax1.bar(x + 0.5 * bw, fp_emp, width=bw, color=C_LEAK, edgecolor=C_DARK, lw=0.50, label="FP8 Emp.", zorder=3)
    ax1.bar(x + 1.5 * bw, fp_bc, width=bw, color="#FEB2B2", edgecolor=C_DARK, lw=0.50, hatch="///", label="FP8 Eq. 6", zorder=3)

    for i, (t, _) in enumerate(models):
        ad = surv_audit[t]["real_adamw_unscaled_1x"]
        r_bf = ad["bf16_1x_surviving_rel_err_vs_emp_pct"]
        r_fp = ad["ocp_fp8_1x_surviving_rel_err_vs_emp_pct"]
        ax1.text(x[i] - 1.0 * bw, max(bf_emp[i], bf_bc[i]) * 1.20, f"{r_bf:.0f}%",
                 fontsize=8.65, color=C_RTN, fontweight="bold", ha="center", va="bottom")
        ax1.text(x[i] + 1.0 * bw, max(fp_emp[i], fp_bc[i]) * 1.24, f"{r_fp:.0f}%",
                 fontsize=8.65, color=C_LEAK, fontweight="bold", ha="center", va="bottom")

    x_lbls = []
    for t, lbl in models:
        ad = p2[t]["fp8_cl4_svd_ef"]["real_adamw_benford_cauchy"]
        x_lbls.append(f"{lbl}\n" + r"($R^2$=" + f"{ad['bf16_scaled_r2_bc']:.3f})")

    ax1.set_yscale("log")
    ax1.set_ylim(0.18, 32.0)
    ax1.set_yticks([0.2, 0.5, 1, 2, 5, 10])
    ax1.set_yticklabels(["0.2%", "0.5%", "1%", "2%", "5%", "10%"])
    ax1.text(0.98, 0.96, "% = rel. err.", transform=ax1.transAxes,
             fontsize=8.65, color=C_GRAY, ha="right", va="top")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_lbls, fontsize=8.45)
    ax1.set_ylabel(r"Surviving $1{-}p_{\mathrm{zero}}$ (%)")
    ax1.set_title("(b) Tail Survival & 0.25×–16× Fit", pad=4)
    ax1.grid(True, which="major", axis="y")

    handles0, _ = ax0.get_legend_handles_labels()
    handles0.append(Line2D([0], [0], color="none", marker="o", markersize=4.2,
                           markerfacecolor="#CBD5E0", markeredgecolor="#94A3B8", label="Synth."))
    ax0.legend(handles=handles0, loc="lower center", bbox_to_anchor=(0.48, 1.15), ncol=3, frameon=False,
               fontsize=8.45, handlelength=0.95, handletextpad=0.18, columnspacing=0.40, borderpad=0.10, labelspacing=0.14)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.15), ncol=2, frameon=False,
               fontsize=8.55, handlelength=1.0, handletextpad=0.20, columnspacing=0.45, borderpad=0.10, labelspacing=0.14)

    save_both(fig, "fig_app_adamw_bc")


# =============================================================================
# Appendix Figure A2: CL4 per-task breakdown across 3 models (6.70 x 2.58 in)
# =============================================================================
def build_fig_app_cl4_pertask() -> None:
    models = [("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"), ("qwen35_9b", "Qwen3.5-9B")]
    ccl4 = {t: _load_merged_cl4(t) for t, _ in models}
    seeds = ("42", "43", "44")
    tasks = ("arc_challenge", "boolq", "sst2", "ag_news")
    task_lbls = ["ARC", "BoolQ", "SST-2", "AG-News"]

    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.58), sharey=True, gridspec_kw={"wspace": 0.10})
    fig.subplots_adjust(top=0.71, bottom=0.16, left=0.082, right=0.985)

    regimes = [
        ("FP8 Base", "BASE_FP8", "#94A3B8"),
        ("Per-step RTN", "fp8_recursive_step_rtn", "#93C5FD"),
        ("PM-RTN", "fp8_persistent_master_ef", "#B794F4"),
        ("PM-SR", "fp8_persistent_master_sr", C_SR),
        ("Unfolded r=16 SVD", "fp8_unfolded_fp32_fixed_r16_svd", C_UNF),
    ]
    bw = 0.155
    x = np.arange(len(tasks))

    for mi, (t, lbl) in enumerate(models):
        ax = axes[mi]
        _clean_axes(ax)
        ax.axhspan(84.0, 95.3, color="#F1F5F9", alpha=0.85, zorder=0)
        for bi, (rlbl, rkey, rcol) in enumerate(regimes):
            offs = x + (bi - 2.0) * bw
            if rkey == "BASE_FP8":
                means = [ccl4[t]["base_fp8_cl4"][tk]["acc"] * 100.0 for tk in tasks]
                ax.bar(offs, means, width=bw, color=rcol, edgecolor=C_DARK, lw=0.45, label=rlbl, zorder=3)
            else:
                mat = np.array([[ccl4[t]["runs"][s][rkey]["acc_matrix_4x4"][-1][j] * 100.0 for j in range(4)] for s in seeds])
                means = mat.mean(axis=0)
                stds = mat.std(axis=0, ddof=1)
                ax.bar(offs, means, yerr=stds, width=bw, color=rcol, edgecolor=C_DARK, lw=0.45,
                       capsize=1.4, error_kw={"elinewidth": 0.75, "ecolor": C_DARK}, label=rlbl, zorder=3)

        ax.set_xticks(x)
        ax.set_xticklabels(task_lbls, fontsize=8.65)
        ax.set_ylim(40.0, 102.0)
        ax.set_yticks([45, 60, 75, 90, 100])
        ax.set_title(f"({chr(97+mi)}) {lbl}", pad=4, fontsize=9.1)
        ax.grid(True, which="major", axis="y")
        if mi == 0:
            ax.set_ylabel("Final task accuracy (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(mpatches.Patch(facecolor="#E2E8F0", edgecolor="#CBD5E0", label="84–95% base ceiling"))
    labels.append("84–95% base ceiling")
    fig.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=3, frameon=False,
               fontsize=8.55, handlelength=1.1, handletextpad=0.22, columnspacing=0.58, borderpad=0.10, labelspacing=0.14)

    save_both(fig, "fig_app_cl4_pertask")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", type=str, default="hero1,laws2,iso3,cont4,2,method,a1,a2,a3,a4")
    args = ap.parse_args()
    setup_style()
    wanted = {x.strip().lower() for x in args.figs.split(",") if x.strip()}
    if "v2" in wanted or "hero1" in wanted:
        build_fig1_hero_precision_trap()
    if "v2" in wanted or "laws2" in wanted:
        build_fig2_universal_laws_858()
    if "v2" in wanted or "iso3" in wanted:
        build_fig3_isolation_and_fp8_pareto()
    if "v2" in wanted or "cont4" in wanted:
        build_fig4_continual_frontier()
    if "1" in wanted:
        build_fig1_lattice_trap()
    if "2" in wanted:
        build_fig2_pareto_and_binade_ringing()
    if "method" in wanted or "m" in wanted:
        build_fig_method_unfolded_bank()
    if "3" in wanted:
        build_fig3_weight_law_858layers()
    if "4" in wanted:
        build_fig4_block_floor_and_quantizers()
    if "5" in wanted:
        build_fig5_act_isolation()
    if "6" in wanted:
        build_fig6_fp8_pareto_and_bars()
    if "7" in wanted:
        build_fig7_dolly_pareto_and_cl4_fp8()
    if "8" in wanted:
        build_fig8_latency_compact()
    if "a1" in wanted:
        build_fig_app_adamw_bc()
    if "a2" in wanted:
        build_fig_app_cl4_pertask()
    if "a3" in wanted or "horizon" in wanted:
        build_fig_app_bf16_horizon()
    if "a4" in wanted or "systems" in wanted:
        build_fig_app_systems_vram_latency()


if __name__ == "__main__":
    main()
