#!/usr/bin/env python3
"""Generate publication-quality charts for 'The Missing Axis' blog post.

Outputs:
  1. anthropic_eci_vs_training_spend.png
       Public Epoch ECI vs. linear & log annualized training/R&D compute spend,
       with Fable 5.2 (out-of-sample) and Model 7 (calibrated via ECI-from-AECI OLS).
  2. anthropic_aeci_vs_training_spend.png
       Anthropic's internal AECI (all 18 frontier models extracted from Working Paper
       2026-04 Figure 1) vs. linear & log annualized training/R&D compute spend.
"""

from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# =========================================================================
# DATASETS
# =========================================================================

# 1. Public Epoch ECI vs. Form S-1/A annualized non-inference compute (FY2024-Q3 2026)
ECI_IN_SAMPLE = [
    ("Claude 3 Opus",     date(2024, 3, 4),  125.6,  1.00),
    ("Claude 3.5 Sonnet", date(2024, 6, 20), 130.0,  1.56),
    ("Claude 3.7 Sonnet", date(2025, 2, 19), 141.0,  2.45),
    ("Claude Opus 4",     date(2025, 5, 22), 142.9,  3.31),
    ("Claude Opus 4.5",   date(2025, 11, 24), 151.8, 8.08),
    ("Claude Opus 4.6",   date(2026, 2, 5),  156.2, 10.57),
    ("Claude Opus 4.7",   date(2026, 4, 16), 157.3, 14.03),
    ("Claude Opus 4.8",   date(2026, 5, 28), 159.7, 18.05),
    ("Claude Opus 5.5",   date(2026, 9, 22), 168.5, 29.72),
]

# Public out-of-sample check (Q4 2026 spend projected via 3.95x/yr ramp to Nov 9 release)
FABLE_52 = ("Fable 5.2", date(2026, 11, 9), 173.1, 40.50)

# 2. All 18 frontier AECI points extracted from vector paths in WP 2026-04 Figure 1
#    (AECI as of Dec 4, 2026; dated by internal release)
AECI_FRONTIER = [
    ("Claude 3 Opus",           date(2024, 2, 29), 123.71),
    ("Claude 3.5 Sonnet",       date(2024, 6, 16), 129.55),
    ("Claude 3.5 Sonnet (new)", date(2024, 10, 10), 132.49),
    ("Claude 3.7 Sonnet",       date(2025, 2, 19), 140.02),
    ("Claude Opus 4",           date(2025, 5, 19), 143.04),
    ("Claude Sonnet 4.5",       date(2025, 9, 22), 147.52),
    ("Claude Opus 4.5",         date(2025, 11, 19), 151.30),
    ("Claude Opus 4.6",         date(2026, 1, 24), 157.18),
    ("Mythos Prev. (early)",    date(2026, 2, 24), 163.52),
    ("Claude Mythos Preview",   date(2026, 4, 1),  167.50),
    ("Internal (Jun 2026)",     date(2026, 6, 1),  169.46),
    ("Model 2 early",           date(2026, 7, 10), 171.60),
    ("Model 2",                 date(2026, 8, 7),  175.30),
    ("Claude Opus 5.5",         date(2026, 9, 9),  176.92),
    ("Claude Mythos 5.2",       date(2026, 9, 22), 178.99),
    ("Model 4",                 date(2026, 9, 25), 181.36),
    ("Model 6",                 date(2026, 11, 6), 183.14),
    ("Model 7",                 date(2026, 11, 10), 185.87),
]

# Overlapping public models for ECI-from-AECI calibration (n = 7)
OVERLAP_NAMES = [
    "Claude 3 Opus",
    "Claude 3.5 Sonnet",
    "Claude 3.7 Sonnet",
    "Claude Opus 4",
    "Claude Opus 4.5",
    "Claude Opus 4.6",
    "Claude Opus 5.5",
]


# =========================================================================
# HELPERS
# =========================================================================

def setup_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
    })


def fit_log_linear(spend_b: np.ndarray, score: np.ndarray) -> dict[str, float | np.ndarray]:
    log_x = np.log10(spend_b)
    slope, intercept = np.polyfit(log_x, score, 1)
    y_hat = intercept + slope * log_x
    residuals = score - y_hat
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((score - np.mean(score)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    per_doubling = float(slope * np.log10(2.0))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": r2,
        "rmse": rmse,
        "per_doubling": per_doubling,
        "residuals": residuals,
    }


def fit_eci_from_aeci() -> dict[str, float]:
    eci_map = {m: eci for m, _, eci, _ in ECI_IN_SAMPLE}
    aeci_map = {m: aeci for m, _, aeci in AECI_FRONTIER}
    x = np.array([aeci_map[m] for m in OVERLAP_NAMES])
    y = np.array([eci_map[m] for m in OVERLAP_NAMES])
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = intercept + slope * x
    r2 = 1.0 - float(np.sum((y - y_hat) ** 2) / np.sum((y - np.mean(y)) ** 2))
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": r2,
        "rmse": rmse,
    }


def build_spend_interpolator():
    anchors = [(d, s) for _, d, _, s in ECI_IN_SAMPLE] + [(FABLE_52[1], FABLE_52[3])]
    d_ref = date(2024, 1, 1)
    t_anc = np.array([(d - d_ref).days for d, _ in anchors], dtype=float)
    ls_anc = np.log10([s for _, s in anchors])

    def est_spend(d: date) -> float:
        t = (d - d_ref).days
        if t <= t_anc[0]:
            sl = (ls_anc[1] - ls_anc[0]) / (t_anc[1] - t_anc[0])
            return float(10.0 ** (ls_anc[0] + sl * (t - t_anc[0])))
        if t >= t_anc[-1]:
            return float(FABLE_52[3] * (3.95 ** ((t - t_anc[-1]) / 365.25)))
        return float(10.0 ** np.interp(t, t_anc, ls_anc))

    return est_spend


# =========================================================================
# CHART 1: PUBLIC ECI VS. TRAINING SPEND (WITH CALIBRATED MODEL 7)
# =========================================================================

def make_eci_chart(
    df: pd.DataFrame,
    fit: dict,
    cal: dict[str, float],
    m7_spend: float,
    m7_aeci: float,
    out_path: str,
) -> None:
    setup_rcparams()

    bg_color = "#FFFFFF"
    panel_bg = "#FCFBF9"
    grid_color = "#E2E8F0"
    line_color = "#C2410C"
    band_color = "#FDBA74"
    point_color = "#1E293B"
    oos_color = "#0F766E"
    m7_color = "#7C3AED"
    muted_text = "#475569"

    slope = fit["slope"]
    intercept = fit["intercept"]
    rmse = fit["rmse"]
    r2 = fit["r2"]
    per_doubling = fit["per_doubling"]

    _, _, oos_eci, oos_spend = FABLE_52
    oos_pred = intercept + slope * np.log10(oos_spend)

    m7_eci_cal = cal["intercept"] + cal["slope"] * m7_aeci
    m7_pred = intercept + slope * np.log10(m7_spend)

    fig, (ax_lin, ax_log) = plt.subplots(
        1, 2,
        figsize=(14.8, 7.0),
        dpi=300,
        sharey=True,
        gridspec_kw={"wspace": 0.10},
    )
    fig.patch.set_facecolor(bg_color)

    x_grid_lin = np.linspace(0.85, 45.5, 400)
    y_grid_lin = intercept + slope * np.log10(x_grid_lin)

    x_grid_log = np.logspace(np.log10(0.82), np.log10(52.0), 400)
    y_grid_log = intercept + slope * np.log10(x_grid_log)

    for ax in (ax_lin, ax_log):
        ax.set_facecolor(panel_bg)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, which="major", color=grid_color, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.set_ylim(120, 193.5)
        ax.tick_params(axis="both", labelsize=10.5, length=4, color="#94A3B8")

    # ---- Panel A: Linear ----
    ax_lin.fill_between(x_grid_lin, y_grid_lin - rmse, y_grid_lin + rmse,
                        color=band_color, alpha=0.25, linewidth=0, zorder=1)
    ax_lin.plot(x_grid_lin, y_grid_lin, color=line_color, linewidth=2.3, zorder=2)
    ax_lin.scatter(df["spend_b"], df["eci"], s=62, color=point_color,
                   edgecolor="#FFFFFF", linewidth=1.2, zorder=4)
    ax_lin.scatter([oos_spend], [oos_eci], s=78, marker="D", color=oos_color,
                   edgecolor="#FFFFFF", linewidth=1.2, zorder=5)

    # Model 7: calibrated ECI (filled purple star) + raw AECI reference (hollow purple star)
    ax_lin.plot([m7_spend, m7_spend], [m7_eci_cal, m7_aeci],
                color=m7_color, linestyle=":", linewidth=1.4, alpha=0.85, zorder=4)
    ax_lin.scatter([m7_spend], [m7_eci_cal], s=135, marker="*", color=m7_color,
                   edgecolor="#FFFFFF", linewidth=0.8, zorder=6)
    ax_lin.scatter([m7_spend], [m7_aeci], s=78, marker="*", facecolor="#FFFFFF",
                   edgecolor=m7_color, linewidth=1.3, zorder=5)

    ax_lin.set_xlim(-1.0, 46.5)
    ax_lin.set_xticks([0, 10, 20, 30, 40])
    ax_lin.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${int(x)}B"))
    ax_lin.set_xlabel("Annualized Training / R&D Compute Spend ($B, linear scale)", fontsize=11, labelpad=9, color="#1E293B")
    ax_lin.set_ylabel("Epoch Capabilities Index (ECI)", fontsize=11, labelpad=9, color="#1E293B")
    ax_lin.set_title("A. Linear spend: diminishing returns per dollar", fontsize=12.5, fontweight="bold", loc="left", pad=12, color="#0F172A")

    lin_labels = {
        "Claude 3 Opus":     (5.0,  123.5, "left",   "center"),
        "Claude 3.7 Sonnet": (6.2,  139.2, "left",   "center"),
        "Claude Opus 4.5":   (10.8, 149.2, "left",   "center"),
        "Claude Opus 4.6":   (10.5, 160.2, "center", "bottom"),
        "Claude Opus 4.8":   (20.6, 156.8, "left",   "center"),
        "Claude Opus 5.5":   (29.7, 171.6, "center", "bottom"),
    }
    for _, row in df.iterrows():
        name = row["model"]
        if name not in lin_labels:
            continue
        tx, ty, ha, va = lin_labels[name]
        ax_lin.annotate(
            name.replace("Claude ", ""),
            xy=(row["spend_b"], row["eci"]), xytext=(tx, ty),
            ha=ha, va=va, fontsize=8.7, color="#334155",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=2, shrinkB=4),
            zorder=6,
        )

    ax_lin.annotate(
        "Fable 5.2\n(public ECI 173.1,\nest. $40.5B)",
        xy=(oos_spend, oos_eci), xytext=(38.0, 161.2),
        ha="center", va="top", fontsize=8.4, fontweight="bold", color=oos_color,
        arrowprops=dict(arrowstyle="-", color=oos_color, lw=0.9, shrinkA=2, shrinkB=5),
        zorder=6,
    )
    ax_lin.annotate(
        f"Model 7 (calibrated ECI ≈ {m7_eci_cal:.1f})\nproj. ~${m7_spend:.1f}B (Nov 10)",
        xy=(m7_spend, m7_eci_cal), xytext=(29.5, 179.5),
        ha="right", va="center", fontsize=8.5, fontweight="bold", color=m7_color,
        arrowprops=dict(arrowstyle="-", color=m7_color, lw=0.9, shrinkA=2, shrinkB=6),
        zorder=6,
    )
    ax_lin.annotate(
        f"Raw internal AECI ({m7_aeci:.1f})",
        xy=(m7_spend, m7_aeci), xytext=(29.5, 187.0),
        ha="right", va="center", fontsize=8.0, color=m7_color,
        arrowprops=dict(arrowstyle="-", color=m7_color, lw=0.75, ls=":", shrinkA=2, shrinkB=5),
        zorder=6,
    )
    ax_lin.text(
        0.96, 0.08,
        "Each additional $10B buys\nfewer ECI points than the last",
        transform=ax_lin.transAxes, ha="right", va="bottom",
        fontsize=9.2, style="italic", color=muted_text,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFFFF", edgecolor="#E2E8F0", alpha=0.92),
        zorder=6,
    )

    # ---- Panel B: Log ----
    ax_log.set_xscale("log")
    ax_log.fill_between(x_grid_log, y_grid_log - rmse, y_grid_log + rmse,
                        color=band_color, alpha=0.25, linewidth=0, zorder=1)
    ax_log.plot(x_grid_log, y_grid_log, color=line_color, linewidth=2.3, zorder=2)
    ax_log.scatter(df["spend_b"], df["eci"], s=62, color=point_color,
                   edgecolor="#FFFFFF", linewidth=1.2, zorder=4)
    ax_log.scatter([oos_spend], [oos_eci], s=78, marker="D", color=oos_color,
                   edgecolor="#FFFFFF", linewidth=1.2, zorder=5)

    ax_log.plot([m7_spend, m7_spend], [m7_eci_cal, m7_aeci],
                color=m7_color, linestyle=":", linewidth=1.4, alpha=0.85, zorder=4)
    ax_log.scatter([m7_spend], [m7_eci_cal], s=135, marker="*", color=m7_color,
                   edgecolor="#FFFFFF", linewidth=0.8, zorder=6)
    ax_log.scatter([m7_spend], [m7_aeci], s=78, marker="*", facecolor="#FFFFFF",
                   edgecolor=m7_color, linewidth=1.3, zorder=5)

    ax_log.set_xlim(0.80, 56.0)
    ax_log.set_xticks([1, 2, 5, 10, 20, 40])
    ax_log.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${int(x)}B"))
    ax_log.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_log.set_xlabel("Annualized Training / R&D Compute Spend ($B, log scale)", fontsize=11, labelpad=9, color="#1E293B")
    ax_log.set_title(f"B. Log spend: straight line ($R^2 = {r2:.3f}$, no public takeoff)", fontsize=12.5, fontweight="bold", loc="left", pad=12, color="#0F172A")

    log_labels = {
        "Claude 3 Opus":     (1.06, 122.4, "left",   "center", False),
        "Claude 3.5 Sonnet": (1.82, 127.6, "left",   "center", False),
        "Claude 3.7 Sonnet": (1.85, 147.2, "center", "center", True),
        "Claude Opus 4":     (3.90, 140.2, "left",   "center", False),
        "Claude Opus 4.5":   (6.40, 154.8, "right",  "center", False),
        "Claude Opus 4.6":   (8.30, 160.2, "right",  "center", False),
        "Claude Opus 4.7":   (17.5, 154.0, "left",   "center", False),
        "Claude Opus 4.8":   (23.5, 157.8, "left",   "center", False),
        "Claude Opus 5.5":   (20.0, 170.8, "right",  "center", False),
    }
    for _, row in df.iterrows():
        name = row["model"]
        tx, ty, ha, va, highlight = log_labels[name]
        short = name.replace("Claude ", "")
        label_text = f"{short}\n(+3.36 ECI, RL peak)" if highlight else short
        ax_log.annotate(
            label_text,
            xy=(row["spend_b"], row["eci"]), xytext=(tx, ty),
            ha=ha, va=va, fontsize=8.5,
            fontweight="bold" if highlight else "normal",
            color="#9A3412" if highlight else "#334155",
            arrowprops=dict(arrowstyle="-", color="#C2410C" if highlight else "#94A3B8", lw=0.75, shrinkA=2, shrinkB=4),
            zorder=6,
        )

    ax_log.annotate(
        f"Fable 5.2 (out-of-sample)\nActual {oos_eci:.1f} vs. pred {oos_pred:.1f}",
        xy=(oos_spend, oos_eci), xytext=(19.5, 176.2),
        ha="right", va="center", fontsize=8.4, fontweight="bold", color=oos_color,
        arrowprops=dict(arrowstyle="-", color=oos_color, lw=0.9, shrinkA=2, shrinkB=5),
        zorder=6,
    )
    ax_log.annotate(
        f"Model 7 (calibrated ECI ≈ {m7_eci_cal:.1f})\n+{m7_eci_cal - m7_pred:.1f} above trend (proj. ~${m7_spend:.1f}B)",
        xy=(m7_spend, m7_eci_cal), xytext=(19.5, 183.4),
        ha="right", va="center", fontsize=8.4, fontweight="bold", color=m7_color,
        arrowprops=dict(arrowstyle="-", color=m7_color, lw=0.9, shrinkA=2, shrinkB=6),
        zorder=6,
    )
    ax_log.annotate(
        f"Raw internal AECI ({m7_aeci:.1f})",
        xy=(m7_spend, m7_aeci), xytext=(19.5, 189.6),
        ha="right", va="center", fontsize=8.0, color=m7_color,
        arrowprops=dict(arrowstyle="-", color=m7_color, lw=0.75, ls=":", shrinkA=2, shrinkB=5),
        zorder=6,
    )

    stats_text = (
        f"Public ECI log-linear fit (n = {len(df)}, 2024–Q3 2026)\n"
        f"Slope: +{slope:.1f} ECI / 10× spend (+{per_doubling:.1f} / doubling)\n"
        f"Fit: R² = {r2:.3f}  |  RMSE = {rmse:.2f} ECI\n"
        f"Calibration (n = 7): ECI ≈ {cal['intercept']:.2f} + {cal['slope']:.3f} × AECI (R² = {cal['r2']:.3f})\n"
        f"ECI = 300 extrapolation: $1.80 quadrillion / yr"
    )
    ax_log.text(
        0.97, 0.05, stats_text,
        transform=ax_log.transAxes, ha="right", va="bottom", multialignment="left",
        fontsize=8.3, color="#1E293B", linespacing=1.42,
        bbox=dict(boxstyle="round,pad=0.52", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.9, alpha=0.96),
        zorder=7,
    )

    fig.suptitle(
        "Public ECI Collapses Onto a Log-Linear Spend Curve",
        x=0.06, y=0.965, ha="left", fontsize=16.5, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.06, 0.913,
        "Epoch Capabilities Index (ECI) vs. estimated annualized non-inference (training & R&D) compute spend, FY2024–Q4 2026",
        ha="left", fontsize=10.8, color=muted_text,
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Public models (FY2024–Q3 2026)",
               markerfacecolor=point_color, markeredgecolor="#FFFFFF", markersize=7.5),
        Line2D([0], [0], color=line_color, lw=2.3, label=f"OLS log-linear fit (+{slope:.1f} ECI / 10× spend)"),
        Patch(facecolor=band_color, alpha=0.35, edgecolor="none", label=f"±1 RMSE (±{rmse:.2f} ECI)"),
        Line2D([0], [0], marker="D", color="w", label="Fable 5.2 (public ECI, est. $40.5B)",
               markerfacecolor=oos_color, markeredgecolor="#FFFFFF", markersize=7.0),
        Line2D([0], [0], marker="*", color="w", label=f"Model 7 calibrated ECI ({m7_eci_cal:.1f}; hollow = raw AECI {m7_aeci:.1f})",
               markerfacecolor=m7_color, markeredgecolor="#FFFFFF", markersize=10.5),
    ]
    fig.legend(
        handles=legend_handles, loc="upper left", bbox_to_anchor=(0.057, 0.892),
        ncol=3, frameon=False, fontsize=8.9, handletextpad=0.45, columnspacing=1.35,
    )

    fig.text(
        0.06, 0.014,
        "Sources: Anthropic Form S-1/A (through Q3 2026) via Epoch AI; Epoch ECI; Anthropic WP 2026-04 Fig. 1 (Model 7 AECI = 185.9 on Nov 10, 2026).\n"
        f"Q4 2026 spend is unreported (Fable 5.2 & Model 7 project the 3.95×/yr ramp). Model 7 ECI calibrated via ECI ≈ {cal['intercept']:.2f} + {cal['slope']:.3f}×AECI across 7 overlapping models.",
        ha="left", va="bottom", fontsize=7.9, color="#64748B", linespacing=1.35,
    )

    fig.subplots_adjust(left=0.06, right=0.985, top=0.77, bottom=0.14)
    fig.savefig(out_path, dpi=300, facecolor=bg_color, metadata={"Software": None})
    plt.close(fig)


# =========================================================================
# CHART 2: ANTHROPIC INTERNAL AECI VS. LOG COMPUTE SPEND (ALL 18 MODELS)
# =========================================================================

def make_aeci_chart(df_aeci: pd.DataFrame, fit_q3: dict, fit_all: dict, out_path: str) -> None:
    setup_rcparams()

    bg_color = "#FFFFFF"
    panel_bg = "#FCFBF9"
    grid_color = "#E2E8F0"
    line_color = "#B45309"       # Warm amber-rust for AECI fit
    band_color = "#FDE68A"       # Soft gold for +/- 1 RMSE
    pub_color = "#1E293B"        # Deep slate for public models
    int_color = "#6D28D9"        # Purple for internal models (through Q3 2026)
    q4_color = "#059669"         # Emerald for Q4 2026 out-of-sample (Model 6, Model 7)
    muted_text = "#475569"

    slope = fit_q3["slope"]
    intercept = fit_q3["intercept"]
    rmse = fit_q3["rmse"]
    r2_q3 = fit_q3["r2"]
    r2_all = fit_all["r2"]
    per_doubling = fit_q3["per_doubling"]

    spend_300_t = (10.0 ** ((300.0 - intercept) / slope)) / 1e3  # $B -> $T

    fig, (ax_lin, ax_log) = plt.subplots(
        1, 2,
        figsize=(14.8, 7.0),
        dpi=300,
        sharey=True,
        gridspec_kw={"wspace": 0.10},
    )
    fig.patch.set_facecolor(bg_color)

    x_grid_lin = np.linspace(0.85, 44.5, 400)
    y_grid_lin = intercept + slope * np.log10(x_grid_lin)

    x_grid_log = np.logspace(np.log10(0.82), np.log10(52.0), 400)
    y_grid_log = intercept + slope * np.log10(x_grid_log)

    df_pub = df_aeci[df_aeci["kind"] == "public"]
    df_int = df_aeci[df_aeci["kind"] == "internal_q3"]
    df_q4  = df_aeci[df_aeci["kind"] == "internal_q4"]

    for ax in (ax_lin, ax_log):
        ax.set_facecolor(panel_bg)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, which="major", color=grid_color, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.set_ylim(118, 193.5)
        ax.tick_params(axis="both", labelsize=10.5, length=4, color="#94A3B8")

    # ---- Panel A: Linear ----
    ax_lin.fill_between(x_grid_lin, y_grid_lin - rmse, y_grid_lin + rmse,
                        color=band_color, alpha=0.40, linewidth=0, zorder=1)
    ax_lin.plot(x_grid_lin, y_grid_lin, color=line_color, linewidth=2.3, zorder=2)
    ax_lin.scatter(df_pub["spend_b"], df_pub["aeci"], s=58, color=pub_color,
                   edgecolor="#FFFFFF", linewidth=1.1, zorder=4)
    ax_lin.scatter(df_int["spend_b"], df_int["aeci"], s=60, marker="s", color=int_color,
                   edgecolor="#FFFFFF", linewidth=1.0, zorder=4)
    ax_lin.scatter(df_q4["spend_b"], df_q4["aeci"], s=95, marker="D", color=q4_color,
                   edgecolor="#FFFFFF", linewidth=1.1, zorder=5)

    ax_lin.set_xlim(-1.0, 46.0)
    ax_lin.set_xticks([0, 10, 20, 30, 40])
    ax_lin.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${int(x)}B"))
    ax_lin.set_xlabel("Annualized Training / R&D Compute Spend ($B, linear scale)", fontsize=11, labelpad=9, color="#1E293B")
    ax_lin.set_ylabel("Anthropic Epoch Capabilities Index (AECI)", fontsize=11, labelpad=9, color="#1E293B")
    ax_lin.set_title("A. Linear spend: diminishing returns even on AECI", fontsize=12.5, fontweight="bold", loc="left", pad=12, color="#0F172A")

    lin_ann = {
        "Claude 3 Opus":         (5.0,  122.0, "left",   "center", "#334155", "normal"),
        "Claude 3.7 Sonnet":     (6.5,  139.0, "left",   "center", "#334155", "normal"),
        "Claude Opus 4.6":       (13.5, 154.0, "left",   "center", "#334155", "normal"),
        "Claude Mythos Preview": (12.8, 171.2, "center", "bottom", int_color, "normal"),
        "Claude Opus 5.5":       (26.5, 171.0, "center", "top",    "#334155", "normal"),
        "Model 4":               (29.8, 186.2, "right",  "center", int_color, "normal"),
        "Model 6":               (38.0, 175.0, "center", "top",    q4_color,  "bold"),
        "Model 7":               (35.0, 189.2, "right",  "center", q4_color,  "bold"),
    }
    for _, row in df_aeci.iterrows():
        nm = row["model"]
        if nm not in lin_ann:
            continue
        tx, ty, ha, va, col, wt = lin_ann[nm]
        short = nm.replace("Claude ", "")
        ax_lin.annotate(
            short, xy=(row["spend_b"], row["aeci"]), xytext=(tx, ty),
            ha=ha, va=va, fontsize=8.5, fontweight=wt, color=col,
            arrowprops=dict(arrowstyle="-", color=col if col != "#334155" else "#94A3B8", lw=0.8, shrinkA=2, shrinkB=4),
            zorder=6,
        )

    ax_lin.text(
        0.96, 0.08,
        "Even Anthropic’s internal AECI\nshows diminishing returns per $10B",
        transform=ax_lin.transAxes, ha="right", va="bottom",
        fontsize=9.1, style="italic", color=muted_text,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFFFF", edgecolor="#E2E8F0", alpha=0.92),
        zorder=6,
    )

    # ---- Panel B: Log ----
    ax_log.set_xscale("log")
    ax_log.fill_between(x_grid_log, y_grid_log - rmse, y_grid_log + rmse,
                        color=band_color, alpha=0.40, linewidth=0, zorder=1)
    ax_log.plot(x_grid_log, y_grid_log, color=line_color, linewidth=2.3, zorder=2)
    ax_log.scatter(df_pub["spend_b"], df_pub["aeci"], s=58, color=pub_color,
                   edgecolor="#FFFFFF", linewidth=1.1, zorder=4)
    ax_log.scatter(df_int["spend_b"], df_int["aeci"], s=60, marker="s", color=int_color,
                   edgecolor="#FFFFFF", linewidth=1.0, zorder=4)
    ax_log.scatter(df_q4["spend_b"], df_q4["aeci"], s=95, marker="D", color=q4_color,
                   edgecolor="#FFFFFF", linewidth=1.1, zorder=5)

    ax_log.set_xlim(0.80, 56.0)
    ax_log.set_xticks([1, 2, 5, 10, 20, 40])
    ax_log.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${int(x)}B"))
    ax_log.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_log.set_xlabel("Annualized Training / R&D Compute Spend ($B, log scale)", fontsize=11, labelpad=9, color="#1E293B")
    ax_log.set_title(f"B. Log spend: straight line across all 18 models ($R^2 = {r2_all:.3f}$)", fontsize=12.5, fontweight="bold", loc="left", pad=12, color="#0F172A")

    log_ann = {
        "Claude 3 Opus":         (1.06, 120.5, "left",   "center", "#334155", "normal", "3 Opus"),
        "Claude 3.5 Sonnet":     (1.85, 126.2, "left",   "center", "#334155", "normal", "3.5 Sonnet"),
        "Claude 3.7 Sonnet":     (1.75, 145.5, "center", "center", "#9A3412", "bold",   "3.7 Sonnet\n(+2.9 AECI)"),
        "Claude Opus 4":         (3.95, 139.2, "left",   "center", "#334155", "normal", "Opus 4"),
        "Claude Opus 4.5":       (10.0, 148.2, "left",   "center", "#334155", "normal", "Opus 4.5"),
        "Claude Opus 4.6":       (13.0, 154.0, "left",   "center", "#334155", "normal", "Opus 4.6"),
        "Claude Mythos Preview": (9.2,  171.2, "right",  "center", int_color, "normal", "Mythos Preview"),
        "Claude Opus 5.5":       (34.5, 169.5, "left",   "center", "#334155", "normal", "Opus 5.5"),
        "Model 4":               (18.5, 183.4, "right",  "center", int_color, "normal", "Model 4 (+3.1)"),
        "Model 6":               (42.0, 175.0, "center", "top",    q4_color,  "bold",   "Model 6\n(+0.5)"),
        "Model 7":               (21.5, 189.2, "right",  "center", q4_color,  "bold",   "Model 7 (185.9, +2.8 AECI)"),
    }
    for _, row in df_aeci.iterrows():
        nm = row["model"]
        if nm not in log_ann:
            continue
        tx, ty, ha, va, col, wt, lbl = log_ann[nm]
        ax_log.annotate(
            lbl, xy=(row["spend_b"], row["aeci"]), xytext=(tx, ty),
            ha=ha, va=va, fontsize=8.4, fontweight=wt, color=col,
            arrowprops=dict(arrowstyle="-", color=col if col != "#334155" else "#94A3B8", lw=0.8, shrinkA=2, shrinkB=4),
            zorder=6,
        )

    stats_text = (
        f"AECI log-linear fit (n = 16, through Q3 2026)\n"
        f"Slope: +{slope:.1f} AECI / 10× spend (+{per_doubling:.1f} / doubling)\n"
        f"Fit: R² = {r2_q3:.3f} (Q3)  |  R² = {r2_all:.3f} (all 18)  |  RMSE = {rmse:.2f}\n"
        f"Model 7 residual: +2.8 AECI (1.2× RMSE, < 3.7 Sonnet)\n"
        f"AECI = 300 extrapolation: ~${spend_300_t:.0f} trillion / yr"
    )
    ax_log.text(
        0.97, 0.05, stats_text,
        transform=ax_log.transAxes, ha="right", va="bottom", multialignment="left",
        fontsize=8.3, color="#1E293B", linespacing=1.42,
        bbox=dict(boxstyle="round,pad=0.52", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.9, alpha=0.96),
        zorder=7,
    )

    fig.suptitle(
        "Even Anthropic’s Own Internal AECI Is Log-Linear in Training Spend",
        x=0.06, y=0.965, ha="left", fontsize=16.5, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.06, 0.913,
        "All 18 frontier AECI models from Anthropic Working Paper 2026-04 (Figure 1) plotted against estimated annualized training & R&D compute spend",
        ha="left", fontsize=10.6, color=muted_text,
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Public models (through Q3 2026)",
               markerfacecolor=pub_color, markeredgecolor="#FFFFFF", markersize=7.2),
        Line2D([0], [0], marker="s", color="w", label="Internal models (through Q3 2026)",
               markerfacecolor=int_color, markeredgecolor="#FFFFFF", markersize=6.8),
        Line2D([0], [0], marker="D", color="w", label="Q4 2026 internal (Model 6 & 7, proj. spend)",
               markerfacecolor=q4_color, markeredgecolor="#FFFFFF", markersize=7.2),
        Line2D([0], [0], color=line_color, lw=2.3, label=f"OLS fit through Q3 2026 (+{slope:.1f} AECI / 10×)"),
        Patch(facecolor=band_color, alpha=0.55, edgecolor="none", label=f"±1 RMSE (±{rmse:.2f} AECI)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper left", bbox_to_anchor=(0.057, 0.892),
        ncol=3, frameon=False, fontsize=8.9, handletextpad=0.45, columnspacing=1.35,
    )

    fig.text(
        0.06, 0.014,
        "Sources: AECI scores and internal release dates extracted from vector paths in Anthropic Working Paper 2026-04 Fig. 1 (as of Dec 4, 2026);\n"
        "annualized non-inference compute spend from Anthropic Form S-1/A via Epoch AI (log-linearly interpolated by date; Q4 2026 projected at 3.95×/yr).",
        ha="left", va="bottom", fontsize=7.9, color="#64748B", linespacing=1.35,
    )

    fig.subplots_adjust(left=0.06, right=0.985, top=0.77, bottom=0.14)
    fig.savefig(out_path, dpi=300, facecolor=bg_color, metadata={"Software": None})
    plt.close(fig)


# =========================================================================
# CHART 3: TRAINING ENERGY (% OF SPEND -> TWh) & 2028 / COSMIC EXTRAPOLATION
# =========================================================================

def make_energy_extrapolation_chart(
    df_aeci: pd.DataFrame,
    fit_q3: dict,
    fit_all: dict,
    out_path: str,
) -> None:
    setup_rcparams()

    bg_color = "#FFFFFF"
    panel_bg = "#FCFBF9"
    grid_color = "#E2E8F0"
    line_color = "#B45309"
    band_color = "#FDE68A"
    pub_color = "#1E293B"
    int_color = "#6D28D9"
    q4_color = "#059669"
    target_color = "#DC2626"
    muted_text = "#475569"

    # Energy conversion: 6% of training compute spend goes to direct electricity
    # (sensitivity range 5%-10%) at $0.075/kWh ($75M/TWh) -> 0.80 TWh/yr per $1B spend.
    elec_share = 0.06
    price_b_per_twh = 0.075  # $75M per TWh ($0.075/kWh)
    twh_per_b = elec_share / price_b_per_twh  # 0.80 TWh / $B
    twh_per_b_lo = 0.05 / price_b_per_twh     # 0.667 TWh / $B
    twh_per_b_hi = 0.10 / price_b_per_twh     # 1.333 TWh / $B

    slope = fit_q3["slope"]
    intercept_spend = fit_q3["intercept"]
    rmse = fit_q3["rmse"]
    r2_all = fit_all["r2"]

    # AECI = intercept_spend + slope * log10(spend_B)
    #      = intercept_spend + slope * log10(TWh / twh_per_b)
    #      = intercept_twh + slope * log10(TWh)
    intercept_twh = intercept_spend - slope * np.log10(twh_per_b)

    df_e = df_aeci.copy()
    df_e["twh"] = df_e["spend_b"] * twh_per_b
    df_pub = df_e[df_e["kind"] == "public"]
    df_int = df_e[df_e["kind"] == "internal_q3"]
    df_q4  = df_e[df_e["kind"] == "internal_q4"]

    fig, (ax_hist, ax_ext) = plt.subplots(
        1, 2,
        figsize=(15.0, 7.2),
        dpi=300,
        gridspec_kw={"wspace": 0.17, "width_ratios": [1.0, 1.12]},
    )
    fig.patch.set_facecolor(bg_color)

    for ax in (ax_hist, ax_ext):
        ax.set_facecolor(panel_bg)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, which="major", color=grid_color, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=10.2, length=4, color="#94A3B8")

    # =====================================================================
    # PANEL A: HISTORICAL AECI VS. LOG(TWh/yr) + TCO ELECTRICITY SHARE BAR
    # =====================================================================
    ax_hist.set_xscale("log")
    x_e = np.logspace(np.log10(0.60), np.log10(45.0), 300)
    y_e = intercept_twh + slope * np.log10(x_e)

    # Shaded sensitivity band for 5%-10% electricity share + +/-1 RMSE
    y_e_lo = (intercept_spend - slope * np.log10(twh_per_b_hi)) + slope * np.log10(x_e)
    y_e_hi = (intercept_spend - slope * np.log10(twh_per_b_lo)) + slope * np.log10(x_e)

    ax_hist.fill_between(x_e, y_e_lo, y_e_hi, color="#CBD5E1", alpha=0.35, linewidth=0, zorder=1)
    ax_hist.fill_between(x_e, y_e - rmse, y_e + rmse, color=band_color, alpha=0.45, linewidth=0, zorder=2)
    ax_hist.plot(x_e, y_e, color=line_color, linewidth=2.3, zorder=3)

    ax_hist.scatter(df_pub["twh"], df_pub["aeci"], s=54, color=pub_color, edgecolor="#FFFFFF", linewidth=1.0, zorder=4)
    ax_hist.scatter(df_int["twh"], df_int["aeci"], s=56, marker="s", color=int_color, edgecolor="#FFFFFF", linewidth=0.9, zorder=4)
    ax_hist.scatter(df_q4["twh"], df_q4["aeci"], s=90, marker="D", color=q4_color, edgecolor="#FFFFFF", linewidth=1.0, zorder=5)

    ax_hist.set_xlim(0.60, 46.0)
    ax_hist.set_ylim(118, 194)
    ax_hist.set_xticks([1, 2, 5, 10, 20, 40])
    ax_hist.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x)} TWh"))
    ax_hist.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_hist.set_xlabel("Est. Annual Training / R&D Energy (TWh/yr, log scale)", fontsize=10.8, labelpad=9, color="#1E293B")
    ax_hist.set_ylabel("Anthropic Epoch Capabilities Index (AECI)", fontsize=10.8, labelpad=9, color="#1E293B")
    ax_hist.set_title("A. Historical AECI vs. training energy (2024–2026)", fontsize=12.2, fontweight="bold", loc="left", pad=12, color="#0F172A")

    hist_ann = {
        "Claude 3 Opus":     (0.95, 120.8, "left",   "center", "#334155", "normal", "3 Opus (~0.8 TWh)"),
        "Claude 3.7 Sonnet": (1.40, 146.0, "center", "center", "#9A3412", "bold",   "3.7 Sonnet"),
        "Claude Opus 4.6":   (11.0, 153.5, "left",   "center", "#334155", "normal", "Opus 4.6"),
        "Claude Opus 5.5":   (24.0, 170.5, "center", "top",    "#334155", "normal", "Opus 5.5\n(~22 TWh)"),
        "Model 7":           (14.5, 189.2, "right",  "center", q4_color,  "bold",   "Model 7 (~33 TWh,\n~3.7 GW continuous)"),
    }
    for _, row in df_e.iterrows():
        nm = row["model"]
        if nm not in hist_ann:
            continue
        tx, ty, ha, va, col, wt, lbl = hist_ann[nm]
        ax_hist.annotate(
            lbl, xy=(row["twh"], row["aeci"]), xytext=(tx, ty),
            ha=ha, va=va, fontsize=8.3, fontweight=wt, color=col,
            arrowprops=dict(arrowstyle="-", color=col if col != "#334155" else "#94A3B8", lw=0.8, shrinkA=2, shrinkB=4),
            zorder=6,
        )

    # Inset: Horizontal stacked bar showing % of training compute spend going to electricity
    ax_in = ax_hist.inset_axes([0.36, 0.08, 0.61, 0.21])
    ax_in.set_facecolor("#FFFFFF")
    for sp in ax_in.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.8)
    ax_in.barh([0], [60], color="#334155", height=0.52)
    ax_in.barh([0], [34], left=[60], color="#94A3B8", height=0.52)
    ax_in.barh([0], [6],  left=[94], color="#D97706", height=0.52)
    ax_in.text(30, 0, "60% Servers", ha="center", va="center", fontsize=7.6, color="#FFFFFF", fontweight="bold")
    ax_in.text(77, 0, "34% Infra", ha="center", va="center", fontsize=7.6, color="#FFFFFF", fontweight="bold")
    ax_in.annotate(
        "6% Power", xy=(97, 0.26), xytext=(86, 0.56),
        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#B45309",
        arrowprops=dict(arrowstyle="-", color="#B45309", lw=0.8),
    )
    ax_in.set_xlim(0, 100)
    ax_in.set_ylim(-0.48, 0.92)
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    ax_in.set_title("Training Compute TCO Share (~0.80 TWh / $1B)", fontsize=8.0, fontweight="bold", color="#1E293B", pad=4)

    # =====================================================================
    # PANEL B: EXTRAPOLATION TO RESEARCHERS' 2028 ESTIMATE (AECI = 300)
    # =====================================================================
    ax_ext.set_xscale("log")
    twh_300 = 10.0 ** ((300.0 - intercept_twh) / slope)  # ~41,600 TWh/yr
    spend_300_t = (twh_300 / twh_per_b) / 1e3            # ~$51.9T/yr

    x_ext = np.logspace(np.log10(0.8), np.log10(twh_300), 300)
    y_ext = intercept_twh + slope * np.log10(x_ext)

    ax_ext.plot(x_ext, y_ext, color=line_color, linestyle="--", linewidth=2.2, zorder=2)

    # Historical range highlighted solid
    x_h = np.logspace(np.log10(0.8), np.log10(33.0), 80)
    ax_ext.plot(x_h, intercept_twh + slope * np.log10(x_h), color=pub_color, linewidth=3.2, zorder=3)
    ax_ext.scatter(df_e["twh"], df_e["aeci"], s=28, color=pub_color, zorder=4)

    # Key real-world milestones up to AECI = 300
    milestones = [
        ("U.S. Electricity Grid\n(4,300 TWh/yr)",                     4.3e3,  "#475569", (-18,  40), "right", False),
        ("All World Electricity\n(30,000 TWh/yr)",                   3.0e4,  "#1D4ED8", (-12, -74), "right", False),
        (f"Researchers’ 2028 Estimate: AECI = 300\n~{twh_300/1e3:.1f}k TWh/yr (1.4× World Grid, ~10× U.S. Grid)\n~${spend_300_t:.0f}T/yr (41% of World GDP, 1.6× U.S. GDP)",
                                                                     twh_300, target_color, (-18,  26), "right", True),
    ]

    for label, twh_val, col, (dx_pt, dy_pt), ha, is_target in milestones:
        aeci_val = intercept_twh + slope * np.log10(twh_val)
        ax_ext.axvline(twh_val, color=col, linestyle=":", linewidth=0.95, alpha=0.5, zorder=1)
        ax_ext.scatter(
            [twh_val], [aeci_val],
            s=145 if is_target else 62,
            marker="*" if is_target else "o",
            color=col, edgecolor="#FFFFFF", linewidth=1.1, zorder=6,
        )
        txt = f"{label}\n→ AECI ≈ {aeci_val:.0f}" if not is_target else label
        bbox_kw = dict(boxstyle="round,pad=0.42", facecolor="#FEF2F2", edgecolor=target_color, linewidth=1.0, alpha=0.96) if is_target else dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#E2E8F0", linewidth=0.75, alpha=0.92)
        ax_ext.annotate(
            txt,
            xy=(twh_val, aeci_val),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            ha=ha, va="center",
            fontsize=8.3 if is_target else 8.1,
            fontweight="bold" if is_target else "normal",
            color=col,
            bbox=bbox_kw,
            arrowprops=dict(arrowstyle="-", color=col, lw=1.0 if is_target else 0.8, shrinkA=2, shrinkB=5),
            zorder=7,
        )

    ax_ext.annotate(
        "2024–2026 actuals\n(124–186 AECI)",
        xy=(4.5, 152), xytext=(16, -24), textcoords="offset points",
        ha="left", va="top", fontsize=8.2, fontweight="bold", color=pub_color,
        arrowprops=dict(arrowstyle="-", color=pub_color, lw=0.8),
        zorder=6,
    )

    ax_ext.set_xlim(0.5, 1.2e5)
    ax_ext.set_ylim(115, 345)
    ax_ext.set_xticks([1e0, 1e1, 1e2, 1e3, 1e4, 1e5])
    ax_ext.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}" if x < 1000 else f"{int(x/1000)}k"))
    ax_ext.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_ext.set_xlabel("Annual Training Energy (TWh/yr, log scale)", fontsize=10.8, labelpad=9, color="#1E293B")
    ax_ext.set_ylabel("Extrapolated AECI (at +37.6 / 10× energy)", fontsize=10.8, labelpad=8, color="#1E293B")
    ax_ext.set_title("B. Extrapolating the log-linear law to AECI = 300 (2028)", fontsize=12.2, fontweight="bold", loc="left", pad=12, color="#0F172A")

    fig.suptitle(
        "What the Researchers’ 2028 Estimate (AECI = 300) Costs in Energy & GDP",
        x=0.055, y=0.965, ha="left", fontsize=16.0, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.055, 0.913,
        r"Converting training compute spend into electricity (~6% of TCO at \$0.075/kWh = 0.80 TWh/\$B) exposes the scale required by AECI = 300",
        ha="left", fontsize=10.4, color=muted_text,
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Public models (through Q3 2026)",
               markerfacecolor=pub_color, markeredgecolor="#FFFFFF", markersize=7.0),
        Line2D([0], [0], marker="s", color="w", label="Internal models (through Q3 2026)",
               markerfacecolor=int_color, markeredgecolor="#FFFFFF", markersize=6.6),
        Line2D([0], [0], marker="D", color="w", label="Q4 2026 (Model 6 & 7, proj.)",
               markerfacecolor=q4_color, markeredgecolor="#FFFFFF", markersize=7.0),
        Patch(facecolor=band_color, alpha=0.55, edgecolor="none", label="±1 RMSE (±2.32 AECI)"),
        Patch(facecolor="#CBD5E1", alpha=0.45, edgecolor="none", label="5%–10% electricity share band"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper left", bbox_to_anchor=(0.052, 0.892),
        ncol=5, frameon=False, fontsize=8.5, handletextpad=0.4, columnspacing=1.1,
    )

    fig.text(
        0.055, 0.014,
        "Sources: AECI from Anthropic WP 2026-04 Fig. 1 (p. 2); compute spend from Anthropic Form S-1/A (Note 8) via Epoch AI; TCO power share (~6% at $0.075/kWh) from Epoch AI 1 GW TCO model;\n"
        r"world electricity (~30,000 TWh/yr, IEA/Ember 2026), U.S. electricity (~4,300 TWh/yr), global GDP (\$128T) & U.S. GDP (\$32.6T, IMF WEO 2026).",
        ha="left", va="bottom", fontsize=7.8, color="#64748B", linespacing=1.35,
    )

    fig.subplots_adjust(left=0.055, right=0.985, top=0.78, bottom=0.14)
    fig.savefig(out_path, dpi=300, facecolor=bg_color, metadata={"Software": None})
    plt.close(fig)


# =========================================================================
# MAIN
# =========================================================================

def main() -> None:
    df_eci = pd.DataFrame(ECI_IN_SAMPLE, columns=["model", "date", "eci", "spend_b"])
    fit_eci = fit_log_linear(df_eci["spend_b"].to_numpy(), df_eci["eci"].to_numpy())
    cal = fit_eci_from_aeci()
    est_spend = build_spend_interpolator()

    # Build full 18-model AECI DataFrame
    public_set = {
        "Claude 3 Opus", "Claude 3.5 Sonnet", "Claude 3.5 Sonnet (new)",
        "Claude 3.7 Sonnet", "Claude Opus 4", "Claude Sonnet 4.5",
        "Claude Opus 4.5", "Claude Opus 4.6", "Claude Opus 5.5",
    }
    aeci_rows = []
    for nm, dt, val in AECI_FRONTIER:
        sp = est_spend(dt)
        if dt > date(2026, 9, 30):
            kind = "internal_q4"
        elif nm in public_set:
            kind = "public"
        else:
            kind = "internal_q3"
        aeci_rows.append((nm, dt, val, sp, kind))
    df_aeci = pd.DataFrame(aeci_rows, columns=["model", "date", "aeci", "spend_b", "kind"])

    df_aeci_q3 = df_aeci[df_aeci["kind"] != "internal_q4"]
    fit_aeci_q3 = fit_log_linear(df_aeci_q3["spend_b"].to_numpy(), df_aeci_q3["aeci"].to_numpy())
    fit_aeci_all = fit_log_linear(df_aeci["spend_b"].to_numpy(), df_aeci["aeci"].to_numpy())

    m7_row = df_aeci[df_aeci["model"] == "Model 7"].iloc[0]
    m7_spend = float(m7_row["spend_b"])
    m7_aeci = float(m7_row["aeci"])
    m7_eci_cal = cal["intercept"] + cal["slope"] * m7_aeci

    print("=== 1. Public ECI vs log10(spend) (n=9) ===")
    print(f"Slope: +{fit_eci['slope']:.2f} / 10x (+{fit_eci['per_doubling']:.2f} / 2x), R^2={fit_eci['r2']:.4f}, RMSE={fit_eci['rmse']:.2f}")

    print("\n=== 2. ECI-from-AECI Calibration (n=7) ===")
    print(f"Formula: ECI = {cal['intercept']:.2f} + {cal['slope']:.4f} * AECI (R^2={cal['r2']:.4f}, RMSE={cal['rmse']:.2f})")
    print(f"Model 7 (2026-11-10, spend=${m7_spend:.2f}B, AECI={m7_aeci:.2f}) -> calibrated ECI = {m7_eci_cal:.2f}")

    print("\n=== 3. AECI vs log10(spend) ===")
    print(f"Through Q3 2026 (n=16): Slope=+{fit_aeci_q3['slope']:.2f} / 10x, R^2={fit_aeci_q3['r2']:.4f}, RMSE={fit_aeci_q3['rmse']:.2f}")
    print(f"All 18 frontier models: Slope=+{fit_aeci_all['slope']:.2f} / 10x, R^2={fit_aeci_all['r2']:.4f}, RMSE={fit_aeci_all['rmse']:.2f}")

    make_eci_chart(df_eci, fit_eci, cal, m7_spend, m7_aeci, "anthropic_eci_vs_training_spend.png")
    make_aeci_chart(df_aeci, fit_aeci_q3, fit_aeci_all, "anthropic_aeci_vs_training_spend.png")
    make_energy_extrapolation_chart(df_aeci, fit_aeci_q3, fit_aeci_all, "anthropic_aeci_energy_extrapolation.png")
    print("\nSaved all 3 charts with stripped PNG metadata.")


if __name__ == "__main__":
    main()
