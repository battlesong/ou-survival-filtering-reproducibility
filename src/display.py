"""Generate all manuscript figures, tables and numeric macros from simulation output."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paper_figure_style import use_paper_style, figsize_mm, save_figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


RES_DIR = Path("results")
PAPER_DIR = Path("output")
FIG_EN_DIR = PAPER_DIR / "figures_en"
TAB_DIR = PAPER_DIR / "tables"

for _d in (FIG_EN_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Distinct Okabe-Ito / Tol palettes
C_NAVY = "#005D9B"      # b > mu regime
C_RUST = "#BF5000"      # b < mu regime
C_TEAL = "#00745B"      # Three tangents / CN-PDE
C_AMBER = "#B07100"     # Secant / PT-KF
C_PURPLE = "#974477"    # One tangent / Gaussian baselines
C_SLATE = "#555555"     # No bridge / observations
C_BLACK = "#111111"     # Grid-Reference
C_CRIMSON = "#B22222"   # Absorbing barrier
C_DARKTEAL = "#1F6E75"  # True state


def set_rc_en() -> None:
    plt.rcdefaults()
    use_paper_style(family="serif")
    plt.rcParams.update({"axes.grid": False, "xtick.labelsize": 9.2, "ytick.labelsize": 9.2, "axes.axisbelow": True,
                         "grid.color": "#DBDFE2", "grid.linewidth": 0.45,
                         "legend.fontsize": 8, "legend.handletextpad": 0.45,
                         "axes.titlepad": 7, "axes.titleweight": "bold",
                         "figure.constrained_layout.w_pad": 0.06,
                         "figure.constrained_layout.h_pad": 0.07,
                         "figure.constrained_layout.wspace": 0.07})


def format_number(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if abs(exp) <= 2 and abs(val) >= 0.005:
        return f"{val:.4f}"
    return rf"\ensuremath{{{mant:.{digits}f}\times 10^{{{exp}}}}}"


def fmt_sci_tex(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "$0$"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if abs(exp) <= 2 and abs(val) >= 0.005:
        return f"${val:.4f}$"
    return rf"${mant:.{digits}f}\times 10^{{{exp}}}$"


def fmt_exp_only_tex(val: float, digits: int = 2, signed: bool = False) -> str:
    if val == 0.0:
        return "$0$"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    m_str = f"{mant:+.{digits}f}" if signed else f"{mant:.{digits}f}"
    return rf"${m_str}\times 10^{{{exp}}}$"


def fmt_signed_sci_tex(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "$0$"
    return fmt_exp_only_tex(val, digits=digits, signed=True)


def fmt_int_tex(val: int) -> str:
    return f"{val:,}".replace(",", "{,}")


# ---------------------------------------------------------------------------
# Figure 1: Bridge survival bounds and global rate verification
# ---------------------------------------------------------------------------
def plot_fig1_bridge(df_t1: pd.DataFrame, df_rates: pd.DataFrame) -> None:
    set_rc_en()
    fig, axes = plt.subplots(1, 2, figsize=figsize_mm(158, 81))

    ax = axes[0]
    cfg_a = [
        ("Super-Near", C_NAVY, "o", r"$b=1.5>\mu$: bracket", r"$b=1.5>\mu$: 3-tangent", r"$b=1.5>\mu$: Volterra"),
        ("Sub-Near", C_RUST, "s", r"$b=-1.0<\mu$: bracket", r"$b=-1.0<\mu$: 3-tangent", r"$b=-1.0<\mu$: Volterra"),
    ]
    for reg, col, mk, l_band, l_mid, l_vol in cfg_a:
        sub = df_t1[df_t1["regime"] == reg].sort_values("kappa_delta")
        kd = sub["kappa_delta"].to_numpy()
        q_low = 1.0 - sub["p_high"].to_numpy()
        q_high = 1.0 - sub["p_low"].to_numpy()
        q_mid = 1.0 - sub["p_mid"].to_numpy()
        q_vol = 1.0 - sub["p_vol"].to_numpy()
        ax.fill_between(kd, q_low, q_high, color=col, alpha=0.18, label=l_band)
        ax.plot(kd, q_mid, color=col, lw=1.3, ls="-" if mk=="o" else "--", label=l_mid)
        ax.scatter(
            kd, q_vol, color=col, marker=mk, s=20, edgecolor="white", linewidth=0.6, zorder=5,
            label=l_vol,
        )
    ax.set_xlabel(r"Dimensionless step $\kappa\Delta$")
    ax.set_ylabel(r"Bridge survival $q_\Delta(x,y)$")
    ax.set_title("(a) Bridge survival bounds")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(handles=[
        Line2D([], [], marker="o", color=C_NAVY, ms=4, label=r"$b=1.5$"),
        Line2D([], [], marker="s", ls="--", color=C_RUST, ms=4, label=r"$b=-1.0$")],
        loc="upper right", ncol=1)
    ax.set_xticks([0,0.5,1,1.5,2])
    ax.text(0.96, 0.76, "Bounds (shading)\nMidpoint (lines)\nVolterra (symbols)",
            ha="right", va="top", transform=ax.transAxes, fontsize=8, linespacing=1.35, bbox=dict(facecolor="white",edgecolor="none",pad=1.5))
    ax = axes[1]
    cfg_b = [
        ("b_gt_mu (+1.5)", C_NAVY, "o", r"$b-\mu=+1.5$"),
        ("b_lt_mu (-1.0)", C_RUST, "s", r"$b-\mu=-1.0$"),
    ]
    s_bnd, s_srch, s_vol, s_slp = "Thm. 3.1(iii)", "max half-width", "Error vs. Volterra", r"Slope $(\kappa\Delta)^{3/2}$"

    for case_name, col, mk, lbl in cfg_b:
        sub = df_rates[df_rates["case"] == case_name].sort_values("kappa_delta")
        kd = sub["kappa_delta"].to_numpy()
        ax.loglog(kd, sub["proved_bound_capped"], color=col, ls="--", lw=1.1, marker=mk, ms=2.4, label=f"{lbl}: {s_bnd}")
        ax.loglog(
            kd, sub["grid_searched_max_half_gap"], color=col, marker=mk, ms=4.8, lw=1.15,
            label=f"{lbl}: {s_srch}",
        )
        ax.loglog(
            kd, sub["max_vol_point_err"], color=col, marker=mk, ms=4.0, mfc="white", ls=":", lw=1.3,
            label=f"{lbl}: {s_vol}",
        )
    kd_ref = np.array([0.02, 0.05, 0.10, 0.20, 0.50, 1.00])
    anchor = 0.0042 * (kd_ref / 0.10) ** 1.5
    ax.loglog(kd_ref, anchor, color=C_BLACK, ls="-.", lw=1.25, label=s_slp)
    ax.set_xlabel(r"Dimensionless step $\kappa\Delta$")
    ax.set_ylabel("Bound or absolute error")
    ax.set_title("(b) Error and interval half-width")
    ax.set_ylim(4e-8, 2.5)
    ax.legend(handles=[
        Line2D([],[],color=C_SLATE,ls="--",label="Upper bound"),
        Line2D([],[],color=C_SLATE,marker="o",ms=3.6,label="Max. half-width"),
        Line2D([],[],color=C_SLATE,ls=":",marker="o",ms=3.4,mfc="white",label="Error vs. Volterra"),
        Line2D([],[],color=C_BLACK,ls="-.",label="Slope 3/2")],loc="lower right")
    save_figure(fig, FIG_EN_DIR / "Figure_1_Bridge", formats=("pdf", "png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Representative trajectory and posterior variance contraction
# ---------------------------------------------------------------------------
def plot_fig2_trajectory(df_traj: pd.DataFrame, b: float = 1.15) -> None:
    set_rc_en()
    fig, axes = plt.subplots(2, 1, figsize=figsize_mm(153, 106), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})

    t = df_traj["t"].to_numpy()
    ax = axes[0]
    l_bar = rf"Barrier $b={b:.2f}$"
    l_obs = r"Readings"
    l_true = r"Simulated state"
    l_kf = r"Standard-KF"
    l_grid = "Grid-Ref (PDE)"
    l_bc = r"BC-SKF"
    t_a = r"(a) State estimates along a simulated path"
    y_a = "State and observation"

    h_bar = ax.axhline(b, color=C_CRIMSON, ls="-.", lw=1.55, zorder=2)
    h_obs = ax.scatter(t, df_traj["Y_obs"], color="#808080", s=14, alpha=0.92, zorder=3)

    sd_kf = np.sqrt(df_traj["P_kf"].to_numpy())
    sd_bc = np.sqrt(df_traj["P_bc"].to_numpy())
    ax.fill_between(
        t, df_traj["m_kf"] - 1.96 * sd_kf, df_traj["m_kf"] + 1.96 * sd_kf,
        color="#F4A582", alpha=0.28, linewidth=0, zorder=1,
    )
    ax.fill_between(
        t, df_traj["m_bc"] - 1.96 * sd_bc, np.minimum(df_traj["m_bc"] + 1.96 * sd_bc, b),
        color="#74ADD1", alpha=0.30, linewidth=0, zorder=2,
    )

    (h_true,) = ax.plot(t, df_traj["X_true"], color=C_DARKTEAL, lw=1.45, marker="o", ms=2.9, zorder=4)
    (h_kf,) = ax.plot(t, df_traj["m_kf"], color=C_RUST, lw=1.25, ls=":", zorder=5)
    (h_grid,) = ax.plot(t, df_traj["m_grid"], color=C_BLACK, lw=1.2, ls="-", zorder=6)
    (h_bc,) = ax.plot(t, df_traj["m_bc"], color=C_NAVY, lw=1.25, ls="--", zorder=7)

    p_kf = Patch(facecolor="#F4A582", alpha=0.38, edgecolor="none")
    p_bc = Patch(facecolor="#74ADD1", alpha=0.42, edgecolor="none")

    ax.grid(axis="y", linewidth=0.42)
    ax.set_ylabel(y_a)
    ax.set_title(t_a, pad=36)
    ax.legend(
        handles=[h_bar, h_obs, h_true, (p_kf, h_kf), h_grid, (p_bc, h_bc)],
        labels=[l_bar, l_obs, l_true, l_kf, l_grid, l_bc],
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
        frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=8.0, columnspacing=1.05, handlelength=1.85,
    )

    ax = axes[1]
    l_pkf = r"Standard-KF"
    l_pt = "PT-KF"
    l_nb = r"No bridge ($q\equiv 1$)"
    l_pgr = "Grid-Ref (PDE)"
    l_pbc = "BC-SKF"
    t_b = "(b) Posterior variances"
    x_b = r"Observation time $t_k$"
    y_b = r"Posterior variance $P_k$"

    ax.plot(t, df_traj["P_kf"], color=C_RUST, lw=1.15, ls=":", label=l_pkf)
    ax.plot(t, df_traj["P_pt"], color=C_AMBER, lw=1.4, ls="-.", marker="s", mfc="white", markevery=4, ms=3.1, label=l_pt)
    ax.plot(t, df_traj["P_nb"], color=C_TEAL, lw=1.1, ls="-", marker="x", markevery=3, ms=3.3, alpha=0.95, label=l_nb)
    ax.plot(t, df_traj["P_grid"], color=C_BLACK, lw=1.25, ls="-", label=l_pgr)
    ax.plot(t, df_traj["P_bc"], color=C_NAVY, lw=1.25, ls="--", label=l_pbc)
    ax.set_xlabel(x_b)
    ax.grid(axis="y", linewidth=0.42)
    ax.set_ylabel(y_b)
    ax.set_ylim(0.022, 0.212)
    ax.set_title(t_b)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.48, 0.03),
        frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, ncol=2, fontsize=8.0, columnspacing=1.1, handlelength=1.8,
    )

    save_figure(fig, FIG_EN_DIR / "Figure_2_Path", formats=("pdf", "png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Computational cost and accuracy
# ---------------------------------------------------------------------------
def plot_fig3_cost_accuracy(df_pareto: pd.DataFrame) -> None:
    set_rc_en()
    fig, ax = plt.subplots(1, 1, figsize=figsize_mm(153, 100))

    fam_styles = {
        "PDE-CN": (C_TEAL, "s", "-", r"CN-PDE (scaled substeps $s$)"),
        "PDE-CN-FixedSub": ("#518268", "s", ":", r"CN-PDE (fixed $s=4$)"),
        "BC-SKF": (C_NAVY, "o", "none", "BC-SKF (grid-free)"),
        "PF-Bridge": (C_RUST, "^", "-", "PF-Bridge"),
        "Gaussian-Approx": (C_PURPLE, "D", "none", "Standard, PT and UKF"),
    }
    ref_lbl_tpl = "Grid-Ref $M=680$ ({:.0f} $\\mu$s)"
    xlab = r"Median time per step ($\mu$s)"
    ylab = r"Mean absolute discrepancy at high readings"
    title = r"Cost and accuracy at $\Delta = 0.25$"

    for fam, (col, mk, ls, lbl) in fam_styles.items():
        sub = df_pareto[(df_pareto["family"] == fam) & (df_pareto["alert_mean_err"] > 0)].sort_values("time_median_us")
        if sub.empty:
            continue
        x_med = sub["time_median_us"].to_numpy()
        x_half = 0.5 * sub["time_iqr_us"].to_numpy()
        xerr_lo = x_half
        if np.any(x_half >= x_med):
            raise ValueError("Symmetric half-IQR reaches zero. Inspect timing data.")
        ax.errorbar(
            x_med, sub["alert_mean_err"], xerr=[xerr_lo, x_half],
            color=col, marker=mk, ms=4.8, lw=1.55, ls=ls, capsize=1.9, label=lbl, zorder=5,
            mfc="white" if fam == "PDE-CN-FixedSub" else col,
        )

    callouts = {
        "Standard-KF": ("Standard-KF", (7, -3), "left", C_PURPLE, False),
        "PT-KF": ("PT-KF", (7, -3), "left", C_PURPLE, False),
        "UKF-Surv": ("UKF-Surv", (0, 8), "center", C_PURPLE, False),
        "BC-SKF (Hybrid GL-5)": ("BL-GL-(5+6)", (-8, -2), "right", C_NAVY, False),
        "BC-SKF (Untrunc GH-7)": ("GH-7", (-8, 3), "right", C_NAVY, False),
        "BC-SKF (Hybrid GL-7)": ("BL-GL-(7+6)", (18, 12), "left", C_NAVY, True),
        "BC-SKF (Hybrid GL-9)": ("BL-GL-(9+6)", (18, -1), "left", C_NAVY, True),
        "CN-PDE (M=50, s=4)": ("M=50", (-9, -7), "right", C_TEAL, False),
        "CN-PDE (M=100, s=4)": ("M=100", (-7, -4), "right", C_TEAL, False),
        "CN-PDE (M=200, s=8)": ("M=200, s=8", (-7, -4), "right", C_TEAL, False),
        "CN-PDE (M=400, s=16)": ("M=400, s=16", (-9, -2), "right", C_TEAL, False),
        "CN-PDE (M=200, s=4)": ("M=200, s=4", (4, 9), "left", "#315E49", False),
        "CN-PDE (M=400, s=4)": ("M=400, s=4", (8, -3), "left", "#315E49", False),
        "PF-Bridge (N=50)": ("N=50", (6, 7), "left", C_RUST, False),
        "PF-Bridge (N=200)": ("N=200", (6, 7), "left", C_RUST, False),
        "PF-Bridge (N=1000)": ("N=1000", (-6, -12), "right", C_RUST, False),
    }

    for _, row in df_pareto.iterrows():
        mname = row["method"]
        if mname not in callouts:
            continue
        txt, ofs, ha_al, col, use_arrow = callouts[mname]
        ap = dict(arrowstyle="-", color=col, lw=0.65, alpha=0.75, shrinkA=1, shrinkB=4) if use_arrow else None
        ax.annotate(
            txt,
            xy=(row["time_median_us"], row["alert_mean_err"]),
            xytext=ofs,
            textcoords="offset points",
            fontsize=8.0,
            color="#17212B",
            ha=ha_al,
            va="center",
            arrowprops=ap,
            zorder=7,
        )

    ref_row = df_pareto[df_pareto["family"] == "PDE-expm"].iloc[0]
    ax.axvline(
        ref_row["time_median_us"], color=C_BLACK, ls=":", lw=1.15,
        label=ref_lbl_tpl.format(ref_row["time_median_us"]),
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.set_xlim(0.0035, 1400)
    ax.set_ylim(4.3e-5, 0.42)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=8.0, handlelength=1.7, labelspacing=0.4)

    save_figure(fig, FIG_EN_DIR / "Figure_4_Cost", formats=("pdf", "png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Appendix Figure B.1: Quadrature accuracy under spikes & small-Delta layer
# ---------------------------------------------------------------------------
def plot_Figure_B1_Quadrature(df_spike: pd.DataFrame, df_fs: pd.DataFrame) -> None:
    set_rc_en()
    fig, axes = plt.subplots(1, 2, figsize=figsize_mm(155, 75))

    ax = axes[0]
    zs = df_spike["spike_sigma_above_b"].to_numpy()
    l_gh, l_bl = "Untruncated GH-7", "BL-GL-(9+6)"
    x_a = r"Observation spike $(Y_1 - b)/\sqrt{r}$"
    y_a = r"Absolute error in the mean"
    t_a = "(a) Readings above the boundary"

    ax.semilogy(zs, df_spike["gh7_abs_err"], color=C_RUST, marker="s", lw=1.25, ms=4.2, label=l_gh)
    ax.semilogy(zs, df_spike["hybrid_abs_err"], color=C_NAVY, marker="o", lw=1.25, ms=4.2, label=l_bl)
    ax.set_xlabel(x_a)
    ax.grid(axis="y", linewidth=0.42)
    ax.set_ylabel(y_a)
    ax.set_title(t_a)
    ax.set_xlim(-0.3, 7.3)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax.set_ylim(5e-6, 0.25)
    ax.legend(loc="center right", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=8.0)

    ax = axes[1]
    dts = df_fs["delta"].to_numpy()
    l_gl1, l_bl2 = "Single-panel GL-9", "BL-GL-(9+6)"
    x_b = r"Step size $\Delta$ ($b=\mu=0$)"
    y_b = r"Absolute error in the mean"
    t_b = r"(b) Short observation intervals"

    ax.loglog(dts, df_fs["gl9_mean_err"], color=C_RUST, marker="s", ms=5.7, mfc="white", lw=1.25, label=l_gl1)
    ax.loglog(dts, df_fs["bl_gl_mean_err"], color=C_NAVY, marker="o", ms=4.2, lw=1.25, label=l_bl2)
    ax.set_xlabel(x_b)
    ax.grid(axis="y", linewidth=0.42)
    ax.set_ylabel(y_b)
    ax.set_title(t_b)
    ax.set_ylim(1.5e-7, 2e-2)
    ax.legend(loc="center left", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=8.0)

    save_figure(fig, FIG_EN_DIR / "Figure_B1_Quadrature", formats=("pdf", "png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Paired kernel comparison and 13-regime parameter sweep
# ---------------------------------------------------------------------------
def plot_fig4_kernel_and_regimes(df_kabl: pd.DataFrame, df_sweep: pd.DataFrame) -> None:
    set_rc_en()
    fig, axes = plt.subplots(1, 2, figsize=figsize_mm(158, 99), gridspec_kw={"width_ratios": [1.06, 1.0]})

    # (a) Grouped log-scale dot plot of mean absolute discrepancy |x_hat - x_hat^ref|
    ax = axes[0]
    cohorts = [
        ("Main (b=1.15, kd=0.20)", "Baseline\n$\\kappa\\Delta=0.2$"),
        ("Coarse (b=1.15, kd=1.00)", "Coarse\n$\\kappa\\Delta=1.0$"),
        ("Coarse (b=1.15, kd=2.00)", "Coarse\n$\\kappa\\Delta=2.0$"),
        ("Sub-eq (b=-0.50, kd=0.50)", "$b=-0.5$\n$\\kappa\\Delta=0.5$"),
        ("Sub-eq (b=-0.50, kd=1.00)", "$b=-0.5$\n$\\kappa\\Delta=1.0$"),
    ]
    kernels = [
        ("BA-NoBridge (q=1)", C_SLATE, "s", "No bridge"),
        ("BC-SKF-Secant", C_AMBER, "^", "Secant"),
        ("BC-SKF-1Tan", C_PURPLE, "D", "One tangent"),
        ("BC-SKF (3-Tan Opt)", C_TEAL, "o", "Three tangents"),
    ]
    ylab_a = r"Mean absolute discrepancy"
    title_a = "(a) Four-kernel comparison"

    x_pos = np.arange(len(cohorts))
    offsets = [-0.24, -0.08, 0.08, 0.24]
    for g_idx in range(len(cohorts) - 1):
        ax.axvline(g_idx + 0.5, ymax=0.82, color="#CCCCCC", lw=0.8, ls="-", zorder=1)

    for (k_key, col, mk, klbl), ofs in zip(kernels, offsets):
        vals = []
        for c_key, _ in cohorts:
            sub = df_kabl[(df_kabl["cohort"] == c_key) & (df_kabl["kernel"] == k_key)]
            vals.append(float(sub["alert_mae_ref"].iloc[0]))
        xs = x_pos + ofs
        ax.scatter(
            xs, vals, color=col, marker=mk, s=19,
            facecolors="white" if k_key == "BA-NoBridge (q=1)" else col,
            edgecolors=col, linewidths=0.9, label=klbl, zorder=5,
        )

    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["1.15\n0.20", "1.15\n1.00", "1.15\n2.00", "−0.50\n0.50", "−0.50\n1.00"], fontsize=8.0)
    ax.set_xlabel(r"Barrier $b$ (top) and step $\kappa\Delta$ (bottom)")
    ax.set_xlim(-0.50, len(cohorts) - 0.50)
    ax.set_ylim(1.2e-4, 1.85)
    ax.set_ylabel(ylab_a)
    ax.set_title(title_a)
    ax.grid(False)
    ax.grid(False, axis="x")
    ax.grid(axis="y", linewidth=0.42)
    ax.legend(
        loc="upper center", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=8.0, ncol=2,
        columnspacing=0.9, handletextpad=0.35,
    )

    # Paired intervals across the thirteen regimes.
    ax = axes[1]
    all_13_settings = [
        "Low SNR r=0.80 (D=0.25)",
        "Fast kappa=2.00 (D=0.5)",
        "High SNR r=0.12 (D=0.25)",
        "Coarse kd=0.50",
        "Slow kappa=0.20 (D=0.5)",
        "High SNR r=0.12 (D=0.625)",
        "Coarse kd=1.00",
        "Coarse kd=2.00",
        "Coarse kd=1.50",
        "Sub-eq b=-0.50 (kd=0.20)",
        "Sub-eq b=-0.50 (kd=0.50)",
        "Sub-eq b=-0.80 (kd=0.50)",
        "Sub-eq b=-0.50 (kd=1.00)",
    ]
    pretty_map = {
        "Low SNR r=0.80 (D=0.25)": r"$r=0.80,\ \Delta=0.25$",
        "Fast kappa=2.00 (D=0.5)": r"$\kappa=2.0,\ \Delta=0.50$",
        "High SNR r=0.12 (D=0.25)": r"$r=0.12,\ \Delta=0.25$",
        "Coarse kd=0.50": r"$\kappa\Delta=0.50$",
        "Slow kappa=0.20 (D=0.5)": r"$\kappa=0.2,\ \Delta=0.50$",
        "High SNR r=0.12 (D=0.625)": r"$r=0.12,\ \Delta=0.625$",
        "Coarse kd=1.00": r"$\kappa\Delta=1.00$",
        "Coarse kd=2.00": r"$\kappa\Delta=2.00$",
        "Coarse kd=1.50": r"$\kappa\Delta=1.50$",
        "Sub-eq b=-0.50 (kd=0.20)": r"$b=-0.50,\ \kappa\Delta=0.20$",
        "Sub-eq b=-0.50 (kd=0.50)": r"$b=-0.50,\ \kappa\Delta=0.50$",
        "Sub-eq b=-0.80 (kd=0.50)": r"$b=-0.80,\ \kappa\Delta=0.50$",
        "Sub-eq b=-0.50 (kd=1.00)": r"$b=-0.50,\ \kappa\Delta=1.00$",
    }
    xlab_b = "RMSE reduction vs PT-KF (%)"
    title_b = "(b) Paired 95% confidence intervals"
    leg_sup = r"$b > \mu$ ($b=1.15$)"
    leg_sub = r"$b < \mu$ ($b<0$)"

    sub = df_sweep.copy()
    assert set(sub["setting"]) == set(all_13_settings), "Mismatch in 13 regime settings!"
    sub["order"] = sub["setting"].apply(lambda s: all_13_settings.index(s))
    sub = sub.sort_values("order")
    y_pos = np.arange(len(sub))
    vals = sub["bc_gain_vs_pt_pct"].to_numpy()
    ci_lo = sub["gain_vs_pt_ci95_lo"].to_numpy()
    ci_hi = sub["gain_vs_pt_ci95_hi"].to_numpy()

    ax.grid(False)
    ax.axhline(8.5, color="#CCCCCC", lw=0.85, ls="--", zorder=1)
    for yi, s_name, v, lo, hi in zip(y_pos, sub["setting"], vals, ci_lo, ci_hi):
        is_sub = "Sub-eq" in s_name
        col = C_RUST if is_sub else C_NAVY
        mk = "s" if is_sub else "o"
        ax.errorbar(
            v, yi, xerr=[[max(v - lo, 0.0)], [max(hi - v, 0.0)]],
            fmt=mk, color=col, ms=4.2, lw=1.4, capsize=2.5, zorder=4,
        )
        ax.text(21.75, yi, f"{v:.1f}%", va="center", ha="right", fontsize=8.0, color="#222222")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([pretty_map[s] for s in sub["setting"]], fontsize=8.0)
    ax.set_xlabel(xlab_b)
    ax.set_title(title_b)
    ax.set_xlim(0.0, 22.0)
    ax.set_xticks([0,5,10,15,20])
    ax.axvspan(18.2,22.0, color="#F1F4F6", lw=0, zorder=0)
    ax.set_ylim(-0.65, len(sub) - 0.35)
    ax.legend(
        handles=[
            Line2D([0], [0], color=C_NAVY, marker="o", lw=1.4, ms=4.2, label=leg_sup),
            Line2D([0], [0], color=C_RUST, marker="s", lw=1.4, ms=4.2, label=leg_sub),
        ],
        loc="lower right", bbox_to_anchor=(0.82,0.015), frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=8.0,
    )

    save_figure(fig, FIG_EN_DIR / "Figure_3_Kernels", formats=("pdf", "png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main-text tables (4) and appendix tables (6)
# ---------------------------------------------------------------------------
def write_all_tables_and_macros(
    df_t1: pd.DataFrame,
    df_rates: pd.DataFrame,
    df_fs: pd.DataFrame,
    df_nw: pd.DataFrame,
    df_qaudit: pd.DataFrame,
    df_bmu: pd.DataFrame,
    df_main: pd.DataFrame,
    df_boot: pd.DataFrame,
    df_pde: pd.DataFrame,
    df_kabl: pd.DataFrame,
    df_pareto: pd.DataFrame,
    df_spike: pd.DataFrame,
    df_abl: pd.DataFrame,
    df_sweep: pd.DataFrame,
    ce_info: dict,
    thm3_info: dict,
    tv5: dict,
    manifest: dict,
) -> None:
    bmu_map = {r["method"]: r for _, r in df_bmu.iterrows()}
    main_map = {r["method"]: r for _, r in df_main.iterrows()}
    order_main = [
        "Grid-Reference",
        "BC-SKF",
        "BC-SKF-Secant",
        "BC-SKF-GaussProp",
        "BA-NoBridge",
        "UKF-Surv",
        "PT-KF",
        "Standard-KF",
    ]

    # ==== MAIN TABLE 1: Core filtering comparison ====
    cap = (
        r"\caption{Step-pooled filtering accuracy on the baseline super-equilibrium cohort "
        r"($b=1.15>\mu=0$, $N_{\mathrm{init}}=8{,}000$, \BCohortSteps{} surviving steps, "
        r"\BCohortAlertSteps{} high-observation steps $Y_k\ge b-0.25$ across \BCohortAlertTrajs{} trajectories, "
        r"$\Delta=0.25,\kappa=0.8,r=0.36$) and the exact-kernel equilibrium cohort ($b=\mu=0$, \BBmuSteps{} surviving steps). "
        r"Parentheses report trajectory-clustered Monte Carlo standard errors (MCSE); $\Delta\mathrm{MSE}$ is the signed high-observation MSE difference relative to Grid-Reference.}"
    )
    hdr = r"Filter & High-obs.\ RMSE (MCSE) & High-obs.\ Bias (MCSE) & Signed $\Delta\mathrm{MSE}$ & $|\hat x-\hat x^{\mathrm{ref}}|$ (All / High) & High-obs.\ CRPS & $b=\mu$ RMSE \\"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        cap,
        r"\label{tab:filter_main}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        hdr,
        r"\midrule",
    ]
    for m in order_main:
        row = main_map[m]
        bmu_r = bmu_map[m]["alert_rmse"]
        dmse_s = "$0$" if m == "Grid-Reference" else fmt_signed_sci_tex(row["alert_signed_excess_mse"], 2)
        lines.append(
            f"{m} & "
            f"${row['alert_rmse']:.4f}$ (${row['alert_rmse_mcse']:.4f}$) & "
            f"${row['alert_bias']:+.4f}$ (${row['alert_bias_mcse']:.4f}$) & "
            f"{dmse_s} & "
            f"${row['mean_diff_to_ref']:.4f}$ / ${row['alert_diff_to_ref']:.4f}$ & "
            f"${row['alert_crps']:.4f}$ & "
            f"${bmu_r:.4f}$ \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    (TAB_DIR / "tab_main1_filter_en.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ==== MAIN TABLE 2: Paired Four-Kernel Comparison ====
    cap = (
        r"\caption{Paired four-kernel comparison in the high-observation region ($Y_k\ge b-0.25$) under identical "
        r"$\overline{\mathcal{F}}_{\mathrm{TG}}$ propagation, BL-GL-(9+6) quadrature, trajectories, and step sets "
        r"against the refined $M=1{,}360$ Fokker--Planck PDE reference. Rightmost columns report trajectory-paired $95\%$ bootstrap CIs "
        r"(scaled by $10^{3}$) for Three tangents minus Secant in reference-mean discrepancy $\mathrm{RMSE}_{\mathrm{ref}}$ and empirical state RMSE; "
        r"bias and signed $\Delta\mathrm{MSE}$ appear in Table~\ref{tab:app_kabl_full}.}"
    )
    hdr = r"Cohort ($N_{\mathrm{high}}$) & Bridge kernel & $|\hat x-\hat x^{\mathrm{ref}}|$ & $\mathrm{RMSE}_{\mathrm{ref}}$ & State RMSE & $\Delta\mathrm{RMSE}_{\mathrm{ref}}$ ($10^{-3}$) & $\Delta\mathrm{RMSE}$ ($10^{-3}$) \\"
    c_order = [
        ("Main (b=1.15, kd=0.20)", r"Baseline ($b=1.15,\ \kappa\Delta=0.20$)"),
        ("Coarse (b=1.15, kd=1.00)", r"Coarse ($b=1.15,\ \kappa\Delta=1.00$)"),
        ("Coarse (b=1.15, kd=2.00)", r"Coarse ($b=1.15,\ \kappa\Delta=2.00$)"),
        ("Sub-eq (b=-0.50, kd=0.50)", r"Sub-eq.\ ($b=-0.50,\ \kappa\Delta=0.50$)"),
        ("Sub-eq (b=-0.50, kd=1.00)", r"Sub-eq.\ ($b=-0.50,\ \kappa\Delta=1.00$)"),
    ]
    k_show = [
        ("BA-NoBridge (q=1)", "No bridge"),
        ("BC-SKF-Secant", "Secant"),
        ("BC-SKF-1Tan", "One tangent"),
        ("BC-SKF (3-Tan Opt)", "Three tangents"),
    ]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        cap,
        r"\label{tab:kernel_ablation}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        hdr,
        r"\midrule",
    ]
    for c_i, (c_key, c_lbl) in enumerate(c_order):
        sub_c = df_kabl[df_kabl["cohort"] == c_key]
        n_al = int(sub_c["n_alert_steps"].iloc[0])
        for k_i, (k_key, k_lbl) in enumerate(k_show):
            r = sub_c[sub_c["kernel"] == k_key].iloc[0]
            col0 = f"{c_lbl} (${fmt_int_tex(n_al)}$)" if k_i == 0 else ""
            if k_key == "BC-SKF (3-Tan Opt)":
                r_lo, r_hi = r["d_rmse_ref_vs_sec_lo"] * 1e3, r["d_rmse_ref_vs_sec_hi"] * 1e3
                e_lo, e_hi = r["d_emp_rmse_vs_sec_lo"] * 1e3, r["d_emp_rmse_vs_sec_hi"] * 1e3
                ci_ref = f"$[{r_lo:+.2f}, {r_hi:+.2f}]$"
                ci_emp = f"$[{e_lo:+.3f}, {e_hi:+.3f}]$" if abs(e_lo) < 0.1 else f"$[{e_lo:+.2f}, {e_hi:+.2f}]$"
            else:
                ci_ref, ci_emp = "---", "---"
            lines.append(
                f"{col0} & {k_lbl} & ${r['alert_mae_ref']:.4f}$ & ${r['alert_rmse_ref']:.4f}$ & "
                f"${r['alert_rmse']:.4f}$ & {ci_ref} & {ci_emp} \\\\"
            )
        if c_i < len(c_order) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    (TAB_DIR / "tab_main2_kernels_en.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ==== MAIN TABLE 3: Near-wall probability and central intervals ====
    cap = (
        r"\caption{Near-wall probability $\Prob(b-\epsilon<X_{t_k}<b\mid y_{1:k},\tau_b>t_k)$, $95\%$ upper-quantile discrepancy, "
        r"and nominal $90\%$ central interval coverage ($\mathrm{PICP}_{90}$) and width ($\mathrm{MPIW}_{90}$) in the high-observation region. "
        r"Empirical frequencies on realized latent states appear on dedicated rows separately from model posterior predictions; "
        r"``quad.\ atoms'' denotes the discrete quadrature measure prior to $\overline{\mathcal{F}}_{\mathrm{TG}}$ projection.}"
    )
    hdr = r"Cohort & Quantity / Posterior & $\epsilon=0.02$ & $\epsilon=0.05$ & $\epsilon=0.10$ & $|q_{0.95}-q_{0.95}^{\mathrm{ref}}|$ & $\mathrm{PICP}_{90}$ & $\mathrm{MPIW}_{90}$ \\"
    emp_lbl = "Empirical frequency"
    d_map = {
        "Grid-Reference": r"Grid-Reference (PDE)",
        "BC-SKF (F_TG_bar)": r"BC-SKF ($\overline{\mathcal{F}}_{\mathrm{TG}}$)",
        "BC-SKF (Quad-Atoms)": r"BC-SKF (quad.\ atoms)",
    }
    c_names = [
        ("b=mu", r"$b=\mu=0$ (exact bridge)"),
        ("Main", r"Baseline ($b=1.15$)"),
    ]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        cap,
        r"\label{tab:near_wall}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.3pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        hdr,
        r"\midrule",
    ]
    for c_idx, (c_sub, c_disp) in enumerate(c_names):
        sub_nw = df_nw[df_nw["cohort"].str.contains(c_sub)]
        r0 = sub_nw.iloc[0]
        lines.append(
            f"{c_disp} & {emp_lbl} & ${r0['emp_eps02']:.4f}$ & ${r0['emp_eps05']:.4f}$ & ${r0['emp_eps10']:.4f}$ & --- & --- & --- \\\\"
        )
        for _, r in sub_nw.iterrows():
            lines.append(
                f" & {d_map[r['distribution']]} & "
                f"${r['mean_pred_eps02']:.4f}$ & ${r['mean_pred_eps05']:.4f}$ & ${r['mean_pred_eps10']:.4f}$ & "
                f"${r['q95_mae_to_ref']:.4f}$ & ${r['picp_90']:.3f}$ & ${r['mpiw_90']:.3f}$ \\\\"
            )
        if c_idx == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    (TAB_DIR / "tab_main3_nearwall_en.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ==== MAIN TABLE 4: Concise Cost & Accuracy Trade-Off (Uniform + Alternating Steps) ====
    keep_cost = [
        "Grid-Ref (expm M=680)",
        "CN-PDE (M=50, s=4)",
        "CN-PDE (M=100, s=4)",
        "CN-PDE (M=400, s=4)",
        "CN-PDE (M=400, s=16)",
        "BC-SKF (Hybrid GL-9)",
        "BC-SKF (Untrunc GH-7)",
        "PF-Bridge (N=1000)",
        "PT-KF",
        "CN-PDE (M=100, var-dt refactor)",
        "BC-SKF (GL-9, var-dt)",
    ]
    disp_cost_name = {
        "Grid-Ref (expm M=680)": r"Grid-Ref (matrix exp., $M=680$)",
        "CN-PDE (M=50, s=4)": r"CN-PDE ($M=50, s=4$)",
        "CN-PDE (M=100, s=4)": r"CN-PDE ($M=100, s=4$)",
        "CN-PDE (M=200, s=4)": r"CN-PDE ($M=200, s=4$)",
        "CN-PDE (M=200, s=8)": r"CN-PDE ($M=200, s=8$)",
        "CN-PDE (M=400, s=4)": r"CN-PDE ($M=400, s=4$)",
        "CN-PDE (M=400, s=16)": r"CN-PDE ($M=400, s=16$)",
        "BC-SKF (Hybrid GL-5)": r"BC-SKF (BL-GL-(5+6))",
        "BC-SKF (Hybrid GL-7)": r"BC-SKF (BL-GL-(7+6))",
        "BC-SKF (Hybrid GL-9)": r"BC-SKF (BL-GL-(9+6))",
        "BC-SKF (Untrunc GH-7)": r"BC-SKF (Untrunc.\ GH-7)",
        "PF-Bridge (N=50)": r"PF-Bridge ($N_p=50$)",
        "PF-Bridge (N=200)": r"PF-Bridge ($N_p=200$)",
        "PF-Bridge (N=1000)": r"PF-Bridge ($N_p=1{,}000$)",
        "UKF-Surv": "UKF-Surv",
        "PT-KF": "PT-KF",
        "Standard-KF": "Standard-KF",
        "CN-PDE (M=100, var-dt refactor)": r"CN-PDE ($M=100$, variable $\Delta_k$)",
        "BC-SKF (GL-9, var-dt)": r"BC-SKF (BL-GL-(9+6), variable $\Delta_k$)",
    }
    comp_en = {
        "Grid-Ref (expm M=680)": r"$O(M^2)$ dense, fixed $\Delta$",
        "CN-PDE (M=50, s=4)": r"$O(Ms)$ tridiag., fixed $\Delta$",
        "CN-PDE (M=100, s=4)": r"$O(Ms)$ tridiag., fixed $\Delta$",
        "CN-PDE (M=200, s=4)": r"$O(Ms)$ tridiag., fixed $\Delta$",
        "CN-PDE (M=200, s=8)": r"$O(Ms)$ tridiag., fixed $\Delta$",
        "CN-PDE (M=400, s=4)": r"$O(Ms)$ tridiag., fixed $\Delta$",
        "CN-PDE (M=400, s=16)": r"$O(Ms)$ tridiag., fixed $\Delta$",
        "BC-SKF (Hybrid GL-5)": r"$O(1)$ 2-param., any $\Delta_k$",
        "BC-SKF (Hybrid GL-7)": r"$O(1)$ 2-param., any $\Delta_k$",
        "BC-SKF (Hybrid GL-9)": r"$O(1)$ 2-param., any $\Delta_k$",
        "BC-SKF (Untrunc GH-7)": r"$O(1)$ 2-param., any $\Delta_k$",
        "PF-Bridge (N=50)": r"$O(N_p)$ particles, any $\Delta_k$",
        "PF-Bridge (N=200)": r"$O(N_p)$ particles, any $\Delta_k$",
        "PF-Bridge (N=1000)": r"$O(N_p)$ particles, any $\Delta_k$",
        "UKF-Surv": r"$O(1)$ 2-param., any $\Delta_k$",
        "PT-KF": r"$O(1)$ Gaussian, any $\Delta_k$",
        "Standard-KF": r"$O(1)$ Gaussian, any $\Delta_k$",
        "CN-PDE (M=100, var-dt refactor)": r"$O(Ms)$ re-factor., $\Delta_k\in\{0.15,0.35\}$",
        "BC-SKF (GL-9, var-dt)": r"$O(1)$ 2-param., $\Delta_k\in\{0.15,0.35\}$",
    }
    p_map_df = {r["method"]: r for _, r in df_pareto.iterrows()}
    cap = (
        r"\caption{Computational cost and accuracy on Ryzen~9~3900X (double precision, single thread, $15$ timed replications "
        r"with sample sizes given in Section~\ref{sec:exp_pareto}, median and IQR in $\mu$s/step). Bottom rows compare alternating observation intervals "
        r"$\Delta_k\in\{0.15,0.35\}$; all $19$ tested configurations appear in Table~\ref{tab:app_pareto_full}.}"
    )
    hdr = r"Method & Complexity \& Sampling & All $|\hat x-\hat x^{\mathrm{ref}}|$ & High-obs.\ $|\hat x-\hat x^{\mathrm{ref}}|$ & High-obs.\ CRPS & Median [IQR] ($\mu$s) \\"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        cap,
        r"\label{tab:pareto}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        hdr,
        r"\midrule",
    ]
    for m in keep_cost:
        row = p_map_df[m]
        if m == "CN-PDE (M=100, var-dt refactor)":
            lines.append(r"\midrule")
        crps_s = "---" if pd.isna(row["alert_crps"]) else f"${row['alert_crps']:.4f}$"
        lines.append(
            f"{disp_cost_name[m]} & {comp_en[m]} & ${row['all_mean_err']:.4f}$ & ${row['alert_mean_err']:.4f}$ & "
            f"{crps_s} & ${row['time_median_us']:.3f}$ $[{row['time_iqr_us']:.3f}]$ \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    (TAB_DIR / "tab_main4_cost_en.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- APPENDIX TABLE B.2: Full 40-row Bridge Verification ----
    cap = (
        r"\caption{Complete $40$-configuration verification of Theorem~\ref{thm:bridge} crossing-probability bounds "
        r"$p_\Delta^{\mathrm{L}} < p_\Delta < p_\Delta^{\mathrm{U}}$ ($p_\Delta := 1 - q_\Delta$, whereas Fig.~\ref{fig:bridge}(a) plots $q_\Delta$) "
        r"against BNR-Volterra ($M=1{,}600$, mesh difference $\delta_{\mathrm{mesh}}=|p_{1600}-p_{800}|$) and $4\times 10^5$-path Rao--Blackwellized bridge Monte Carlo (MC, with standard error SE; $\kappa=1,\mu=0,\sigma=1$; "
        r"``Super'' has $b=1.5>\mu$ and ``Sub'' has $b=-1.0<\mu$). Rows marked ``RE ($0$ hits)'' denote rare-event regimes with $N_{\mathrm{MC}}p_\Delta^{\mathrm{Vol}} < 20$ in which no simulated bridge hit the barrier at a sampling knot.}"
    )
    hdr = r"Regime $(x,y)$ & $\kappa\Delta$ & $p_\Delta^{\mathrm{L}}$ & $p_\Delta^{\mathrm{Vol}}$ ($\delta_{\mathrm{mesh}}$) & $p_\Delta^{\mathrm{U}}$ & $p_\Delta^{\mathrm{MC}}$ (SE) & Width & $|\hat p^{\mathrm{opt}}-p^{\mathrm{Vol}}|$ \\"
    reg_labels = [
        ("Super-Near", r"Super-Near ($b=1.5$; $1.15,1.25$)"),
        ("Super-Mod", r"Super-Mod ($b=1.5$; $0.50,0.80$)"),
        ("Sub-Near", r"Sub-Near ($b=-1.0$; $-1.35,-1.25$)"),
        ("Sub-Mod", r"Sub-Mod ($b=-1.0$; $-2.00,-1.70$)"),
    ]
    re_str = r"RE ($0$ hits)"

    lines = [
        r"\begin{table}[p]",
        r"\centering",
        cap,
        r"\label{tab:app_bridge_full}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        hdr,
        r"\midrule",
    ]
    for r_idx, (rkey, rlbl) in enumerate(reg_labels):
        sub = df_t1[df_t1["regime"] == rkey].sort_values("kappa_delta")
        for row_i, (_, row) in enumerate(sub.iterrows()):
            pl = fmt_sci_tex(row["p_low"], 2)
            pv = fmt_sci_tex(row["p_vol"], 2)
            pu = fmt_sci_tex(row["p_high"], 2)
            md = fmt_exp_only_tex(row["mesh_diff"], 1)
            mc_str = f"{fmt_sci_tex(row['p_mc'], 2)} ({fmt_exp_only_tex(row['mc_se'], 1)})" if row["mc_informative"] else re_str
            c0 = rlbl if row_i == 0 else ""
            lines.append(
                f"{c0} & ${row['kappa_delta']:.2f}$ & {pl} & {pv} ({md}) & {pu} & {mc_str} & {fmt_exp_only_tex(row['gap'], 2)} & {fmt_exp_only_tex(row['mid_err'], 2)} \\\\"
            )
        if r_idx < len(reg_labels) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    (TAB_DIR / "tab_app1_bridge40_en.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- APPENDIX TABLE B.1: Finite-Delta Analytical Reflection Quadrature Check ----
    cap = (
        r"\caption{Single-step finite-$\Delta$ analytical reflection quadrature benchmark ($b=\mu=m_0=y_1=0$, $P_0=r=\kappa=\sigma=1$, "
        r"$50$-digit numerical integration of \eqref{eq:exact_first_step}), comparing single-panel GL-9 against "
        r"boundary-layer split BL-GL-(9+6) in normalizing mass $Z_1$, posterior mean, and variance (zero-step limit: mean $-0.56418958$, variance $0.18169011$).}"
    )
    hdr = r"$\Delta$ & Exact Mean & Exact Variance & GL-9 $|e_Z|$ & GL-9 $|e_m|$ & BL-GL-(9+6) $|e_Z|$ & BL-GL-(9+6) $|e_m|$ & BL-GL-(9+6) $|e_P|$ \\"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        cap,
        r"\label{tab:app_first_step}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        hdr,
        r"\midrule",
    ]
    for _, r in df_fs.iterrows():
        dt_s = rf"$10^{{-6}}$" if r["delta"] < 1e-5 else (rf"$10^{{-4}}$" if r["delta"] < 1e-3 else f"${r['delta']:.2f}$")
        lines.append(
            f"{dt_s} & ${r['exact_mean']:.8f}$ & ${r['exact_var']:.8f}$ & "
            f"{fmt_exp_only_tex(r['gl9_Z_err'], 2)} & {fmt_exp_only_tex(r['gl9_mean_err'], 2)} & "
            f"{fmt_exp_only_tex(r['bl_gl_Z_err'], 2)} & {fmt_exp_only_tex(r['bl_gl_mean_err'], 2)} & {fmt_exp_only_tex(r['bl_gl_var_err'], 2)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    (TAB_DIR / "tab_app2_firststep_en.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- APPENDIX TABLE B.3 & B.4: Full 19-row Timing + Fixed-Horizon Step-Size Ablation ----
    cap_p = (
        r"\caption{Complete $19$-configuration latency and accuracy table on Ryzen~9~3900X (double precision, $15$ timed replications; median [IQR] in $\mu$s/step) "
        r"for $b=1.15>\mu=0$ (sample sizes in Section~\ref{sec:exp_pareto}), including all quadrature orders, particle counts, fixed-$s=4$ vs.\ scaled-$s$ CN-PDE grids, "
        r"and alternating intervals $\Delta_k\in\{0.15,0.35\}$.}"
    )
    hdr_p = r"Method & Complexity \& Sampling & All $|\hat x-\hat x^{\mathrm{ref}}|$ & High-obs.\ $|\hat x-\hat x^{\mathrm{ref}}|$ & High-obs.\ CRPS & Median [IQR] ($\mu$s) \\"
    cap_a = (
        r"\caption{Fixed-horizon ($T=10.0$) step-size comparison across $\Delta\in\{0.10, 0.25, 0.50\}$ ($K=100, 40, 20$; $N_{\mathrm{init}}=4{,}000$ paths per $\Delta$, $b=1.15>\mu=0$), "
        r"reporting high-observation RMSE, signed state bias, and positive percentage RMSE reductions of BC-SKF relative to BA-NoBridge and PT-KF.}"
    )
    hdr_a = r"$\Delta$ ($K$) & Grid-Ref (Bias) & BC-SKF (Bias) & GaussProp (Bias) & NoBridge (Bias) & PT-KF (Bias) & Red.\ vs.\ NoBridge & Red.\ vs.\ PT-KF \\"

    lines_p = [
        r"\begin{table}[t]",
        r"\centering",
        cap_p,
        r"\label{tab:app_pareto_full}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        hdr_p,
        r"\midrule",
    ]
    for _, row in df_pareto.iterrows():
        m = row["method"]
        if m == "CN-PDE (M=100, var-dt refactor)":
            lines_p.append(r"\midrule")
        crps_s = "---" if pd.isna(row["alert_crps"]) else f"${row['alert_crps']:.4f}$"
        lines_p.append(
            f"{disp_cost_name.get(m, m)} & {comp_en.get(m, '')} & ${row['all_mean_err']:.4f}$ & ${row['alert_mean_err']:.4f}$ & "
            f"{crps_s} & ${row['time_median_us']:.3f}$ $[{row['time_iqr_us']:.3f}]$ \\\\"
        )
    lines_p.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    (TAB_DIR / "tab_app3_pareto19_en.tex").write_text("\n".join(lines_p) + "\n", encoding="utf-8")

    lines_a = [
        r"\begin{table}[t]",
        r"\centering",
        cap_a,
        r"\label{tab:app_ablation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        hdr_a,
        r"\midrule",
    ]
    for _, r in df_abl.iterrows():
        lines_a.append(
            f"${r['delta']:.2f}$ (${int(r['K'])}$) & "
            f"${r['grid_rmse']:.4f}$ (${r['grid_bias']:+.4f}$) & "
            f"${r['bc_rmse']:.4f}$ (${r['bc_bias']:+.4f}$) & "
            f"${r['gp_rmse']:.4f}$ (${r['gp_bias']:+.4f}$) & "
            f"${r['nb_rmse']:.4f}$ (${r['nb_bias']:+.4f}$) & "
            f"${r['pt_rmse']:.4f}$ (${r['pt_bias']:+.4f}$) & "
            f"${r['gain_vs_nb_pct']:.2f}\\%$ & ${r['gain_vs_pt_pct']:.2f}\\%$ \\\\"
        )
    lines_a.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    (TAB_DIR / "tab_app4_horizon_en.tex").write_text("\n".join(lines_a) + "\n", encoding="utf-8")

    # ---- APPENDIX TABLE B.5: Extended kernel comparison ----
    cap = (
        r"\caption{Extended metrics for the paired bridge-kernel comparison of Table~\ref{tab:kernel_ablation} against the $M=1{,}360$ PDE reference, "
        r"including signed bias $\operatorname{mean}(\hat x_k-\hat x_k^{\mathrm{ref}})$ relative to the reference mean, unclipped signed empirical $\Delta\mathrm{MSE}$, CRPS, and individual lower/upper envelope runs ($q_\Delta^{\mathrm{L}}, q_\Delta^{\mathrm{U}}$).}"
    )
    hdr = r"Cohort & Bridge kernel & Bias vs.\ Ref & Signed $\Delta\mathrm{MSE}$ & High-obs.\ CRPS & $\max_k \rho_k$ \\"
    c_order = [
        ("Main (b=1.15, kd=0.20)", r"Baseline ($b=1.15,\ \kappa\Delta=0.20$)"),
        ("Coarse (b=1.15, kd=1.00)", r"Coarse ($b=1.15,\ \kappa\Delta=1.00$)"),
        ("Coarse (b=1.15, kd=2.00)", r"Coarse ($b=1.15,\ \kappa\Delta=2.00$)"),
        ("Sub-eq (b=-0.50, kd=0.50)", r"Sub-eq.\ ($b=-0.50,\ \kappa\Delta=0.50$)"),
        ("Sub-eq (b=-0.50, kd=1.00)", r"Sub-eq.\ ($b=-0.50,\ \kappa\Delta=1.00$)"),
    ]
    k_full = [
        ("BA-NoBridge (q=1)", "No bridge"),
        ("BC-SKF-Secant", "Secant"),
        ("BC-SKF-1Tan", "One tangent"),
        ("BC-SKF (3-Tan Opt)", "Three tangents"),
        ("BC-SKF-Lower (q_L)", r"Lower envelope $q_\Delta^{\mathrm{L}}$"),
        ("BC-SKF-Upper (q_U)", r"Upper envelope $q_\Delta^{\mathrm{U}}$"),
    ]

    lines = [
        r"\begin{table}[p]",
        r"\centering",
        cap,
        r"\label{tab:app_kabl_full}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.14}",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        hdr,
        r"\midrule",
    ]
    for c_i, (c_key, c_lbl) in enumerate(c_order):
        sub_c = df_kabl[df_kabl["cohort"] == c_key]
        for k_i, (k_key, k_lbl) in enumerate(k_full):
            r = sub_c[sub_c["kernel"] == k_key].iloc[0]
            col0 = c_lbl if k_i == 0 else ""
            lines.append(
                f"{col0} & {k_lbl} & ${r['alert_bias_ref']:+.4f}$ & "
                f"{fmt_signed_sci_tex(r['alert_signed_dmse'], 2)} & ${r['alert_crps']:.4f}$ & ${r['max_rho']:.3f}$ \\\\"
            )
        if c_i < len(c_order) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    (TAB_DIR / "tab_app5_kabl_ext_en.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- APPENDIX TABLE B.6: Complete 13-Regime Parameter Sweep ----
    regime_tex_en = {
        "Coarse kd=0.50": r"Coarse ($\kappa\Delta=0.50$)",
        "Coarse kd=1.00": r"Coarse ($\kappa\Delta=1.00$)",
        "Coarse kd=1.50": r"Coarse ($\kappa\Delta=1.50$)",
        "Coarse kd=2.00": r"Coarse ($\kappa\Delta=2.00$)",
        "Slow kappa=0.20 (D=0.5)": r"Slow ($\kappa=0.20,\ \Delta=0.50$)",
        "Fast kappa=2.00 (D=0.5)": r"Fast ($\kappa=2.00,\ \Delta=0.50$)",
        "Sub-eq b=-0.50 (kd=0.20)": r"Sub-eq.\ ($b=-0.50,\ \kappa\Delta=0.20$)",
        "Sub-eq b=-0.50 (kd=0.50)": r"Sub-eq.\ ($b=-0.50,\ \kappa\Delta=0.50$)",
        "Sub-eq b=-0.50 (kd=1.00)": r"Sub-eq.\ ($b=-0.50,\ \kappa\Delta=1.00$)",
        "Sub-eq b=-0.80 (kd=0.50)": r"Sub-eq.\ ($b=-0.80,\ \kappa\Delta=0.50$)",
        "High SNR r=0.12 (D=0.25)": r"High SNR ($r=0.12,\ \Delta=0.25$)",
        "Low SNR r=0.80 (D=0.25)": r"Low SNR ($r=0.80,\ \Delta=0.25$)",
        "High SNR r=0.12 (D=0.625)": r"High SNR ($r=0.12,\ \Delta=0.625$)",
    }
    cap = (
        r"\caption{Complete $13$-regime parameter sweep evaluated against the $M=680$ Fokker--Planck PDE reference "
        r"(accounting for $0.0001$ fourth-decimal differences from the $M=1{,}360$ reference in Table~\ref{tab:kernel_ablation}, e.g., $0.0435$ vs.\ $0.0436$ at $\kappa\Delta=2.00$). "
        r"Parentheses in the third column give trajectory-clustered Monte Carlo standard errors (MCSE); the sixth column reports positive percentage RMSE reductions of BC-SKF over PT-KF with trajectory-paired $95\%$ bootstrap CIs. "
        r"The final columns compare mean discrepancy $|\hat x-\hat x^{\mathrm{ref}}|$ of Three tangents vs.\ Secant and the paired $95\%$ CI ($10^{-3}$) of their state-RMSE difference.}"
    )
    hdr = r"Regime ($N_{\mathrm{high}}$) & Grid-Ref & BC-SKF (MCSE) & NoBridge & PT-KF & Red.\ vs.\ PT-KF (\%) & $|\hat x-\hat x^{\mathrm{ref}}|$ (3-Tan / Sec) & $\Delta\mathrm{RMSE}_{3\text{-}\mathrm{Sec}}$ ($10^{-3}$) \\"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        cap,
        r"\label{tab:app_regimes}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        hdr,
        r"\midrule",
    ]
    for idx_r, r in df_sweep.iterrows():
        s_clean = regime_tex_en[r["setting"]]
        dlo, dhi = r["diff_vs_sec_ci95_lo"] * 1e3, r["diff_vs_sec_ci95_hi"] * 1e3
        d_ci = f"$[{dlo:+.3f}, {dhi:+.3f}]$" if max(abs(dlo), abs(dhi)) < 0.1 else f"$[{dlo:+.2f}, {dhi:+.2f}]$"
        lines.append(
            f"{s_clean} (${fmt_int_tex(int(r['alert_steps']))}$) & "
            f"${r['grid_alert_rmse']:.4f}$ & "
            f"${r['bc_alert_rmse']:.4f}$ (${r['bc_alert_rmse_mcse']:.4f}$) & "
            f"${r['nb_alert_rmse']:.4f}$ & ${r['pt_alert_rmse']:.4f}$ & "
            f"${r['bc_gain_vs_pt_pct']:.2f}\\%$ $[{r['gain_vs_pt_ci95_lo']:.2f}, {r['gain_vs_pt_ci95_hi']:.2f}]$ & "
            f"${r['bc_alert_diff_ref']:.4f}$ / ${r['sec_alert_diff_ref']:.4f}$ & "
            f"{d_ci} \\\\"
        )
        if idx_r in (3, 5, 9):
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"])
    (TAB_DIR / "tab_app6_regimes13_en.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # =========================================================================
    # ---- Numeric values used in the text ----
    m_map = {r["method"]: r for _, r in df_main.iterrows()}
    p_map = {r["method"]: r for _, r in df_pareto.iterrows()}
    b_map = {r["comparison"]: r for _, r in df_boot.iterrows()}
    sw_map = {r["setting"]: r for _, r in df_sweep.iterrows()}
    pde_map = {r["config"]: r for _, r in df_pde.iterrows()}
    qa_main = df_qaudit.iloc[0]
    qa_sub = df_qaudit.iloc[1]
    fs_1e6 = df_fs[df_fs["delta"] < 1e-5].iloc[0]
    fs_1e4 = df_fs[(df_fs["delta"] > 1e-5) & (df_fs["delta"] < 1e-3)].iloc[0]
    fs_1e2 = df_fs[(df_fs["delta"] > 1e-3) & (df_fs["delta"] < 0.05)].iloc[0]
    fs_025 = df_fs[df_fs["delta"] > 0.1].iloc[0]

    def gain_pct(base: float, new: float) -> float:
        return 100.0 * (base - new) / base

    bc_r = m_map["BC-SKF"]
    sec_r = m_map["BC-SKF-Secant"]
    gp_r = m_map["BC-SKF-GaussProp"]
    nb_r = m_map["BA-NoBridge"]
    pt_r = m_map["PT-KF"]
    kf_r = m_map["Standard-KF"]
    gr_r = m_map["Grid-Reference"]
    uk_r = m_map["UKF-Surv"]

    kf_drop = kf_r["alert_rmse"] - bc_r["alert_rmse"]
    pt_share_of_kf = 100.0 * (kf_r["alert_rmse"] - pt_r["alert_rmse"]) / kf_drop
    max_vol_mesh = float(df_t1["mesh_diff"].max())
    max_mc_z = float(df_t1.loc[df_t1["mc_informative"], "mc_z"].max())
    n_mc_inf = int(df_t1["mc_informative"].sum())
    n_t1_ok = int(df_t1["strict_bracket_valid"].sum())

    super_tiny = df_t1[(df_t1["regime"] == "Super-Near") & (df_t1["kappa_delta"] == 0.02)].iloc[0]
    super_02 = df_t1[(df_t1["regime"] == "Super-Near") & (df_t1["kappa_delta"] == 0.20)].iloc[0]
    sub_02 = df_t1[(df_t1["regime"] == "Sub-Near") & (df_t1["kappa_delta"] == 0.20)].iloc[0]
    sub_mod_01 = df_t1[(df_t1["regime"] == "Sub-Mod") & (df_t1["kappa_delta"] == 0.10)].iloc[0]

    r_filt_sup = df_rates[(df_rates["case"] == "b_gt_mu (+1.5)") & (df_rates["kappa_delta"] == 0.20)].iloc[0]
    r_kd2_sup = df_rates[(df_rates["case"] == "b_gt_mu (+1.5)") & (df_rates["kappa_delta"] == 2.00)].iloc[0]

    def fmt_ci_rmse(comp_name: str, scale: float = 1.0, sci: bool = False) -> str:
        row = b_map[comp_name]
        lo, hi = row["ci95_rmse_lo"] * scale, row["ci95_rmse_hi"] * scale
        if sci:
            return rf"\ensuremath{{[{lo:+.2f},\,{hi:+.2f}]\times 10^{{-4}}}}"
        return rf"\ensuremath{{[{lo:+.4f},\,{hi:+.4f}]}}"

    def fmt_ci_mse(comp_name: str, scale: float = 1e5) -> str:
        row = b_map[comp_name]
        lo, hi = row["ci95_mse_lo"] * scale, row["ci95_mse_hi"] * scale
        exp = int(round(math.log10(scale)))
        return rf"\ensuremath{{[{lo:+.2f},\,{hi:+.2f}]\times 10^{{-{exp}}}}}"

    # Kernel ablation highlights
    def krow(c_key: str, k_key: str):
        return df_kabl[(df_kabl["cohort"] == c_key) & (df_kabl["kernel"] == k_key)].iloc[0]

    ka_c1_sec = krow("Coarse (b=1.15, kd=1.00)", "BC-SKF-Secant")
    ka_c1_opt = krow("Coarse (b=1.15, kd=1.00)", "BC-SKF (3-Tan Opt)")
    ka_c2_sec = krow("Coarse (b=1.15, kd=2.00)", "BC-SKF-Secant")
    ka_c2_opt = krow("Coarse (b=1.15, kd=2.00)", "BC-SKF (3-Tan Opt)")
    ka_s05_sec = krow("Sub-eq (b=-0.50, kd=0.50)", "BC-SKF-Secant")
    ka_s05_opt = krow("Sub-eq (b=-0.50, kd=0.50)", "BC-SKF (3-Tan Opt)")
    ka_s10_sec = krow("Sub-eq (b=-0.50, kd=1.00)", "BC-SKF-Secant")
    ka_s10_opt = krow("Sub-eq (b=-0.50, kd=1.00)", "BC-SKF (3-Tan Opt)")

    pde680 = pde_map["Domain-xmin-5.0 (M=680, main)"]
    pde1360 = pde_map["Spatial-M1360 (xmin=-5.5)"]
    pde340 = pde_map["Spatial-M340 (xmin=-5.5)"]
    pde_x4 = pde_map["Domain-xmin-4.0 (h=0.009)"]
    pde_x65 = pde_map["Domain-xmin-6.5 (h=0.009)"]

    nw_bmu_gr = df_nw[(df_nw["cohort"].str.contains("b=mu")) & (df_nw["distribution"] == "Grid-Reference")].iloc[0]
    nw_bmu_tg = df_nw[(df_nw["cohort"].str.contains("b=mu")) & (df_nw["distribution"].str.contains("F_TG"))].iloc[0]

    gh_err = tv5["gh7_switch_tail_error"]
    cf_max_rho_err = tv5["prop2_closed_cone_and_cf"]["cf_max_rho_abs_err"]
    ambig_audit = json.loads((RES_DIR / "ambiguity_audit.json").read_text(encoding="utf-8"))
    sharp_info = json.loads((RES_DIR / "sharpened_bound_bgemu.json").read_text(encoding="utf-8"))
    sharp_kd02 = [r for r in sharp_info["rows"] if abs(r["kd"] - 0.2) < 1e-9][0]

    macros = [
        "% Auto-generated from simulation outputs -- DO NOT EDIT MANUALLY",
        rf"\newcommand{{\BVolBmuErr}}{{{format_number(ce_info['vol_bmu_err'], 2)}}}",
        rf"\newcommand{{\BVolMaxMeshDiff}}{{{format_number(max_vol_mesh, 2)}}}",
        rf"\newcommand{{\BBridgeValidCount}}{{{n_t1_ok}}}",
        rf"\newcommand{{\BBridgeTotalCount}}{{{len(df_t1)}}}",
        rf"\newcommand{{\BBridgeMcInfCount}}{{{n_mc_inf}}}",
        rf"\newcommand{{\BBridgeMaxMcZ}}{{{max_mc_z:.2f}}}",
        rf"\newcommand{{\BBridgeSuperTinyGap}}{{{format_number(super_tiny['gap'], 2)}}}",
        rf"\newcommand{{\BBridgeSuperTinyErr}}{{{format_number(super_tiny['mid_err'], 2)}}}",
        rf"\newcommand{{\BBridgeSuperModErr}}{{{super_02['mid_err']:.4f}}}",
        rf"\newcommand{{\BBridgeSubModErr}}{{{sub_02['mid_err']:.4f}}}",
        rf"\newcommand{{\BBridgeSubRarePVol}}{{{format_number(sub_mod_01['p_vol'], 2)}}}",
        rf"\newcommand{{\BBridgeSubRareGap}}{{{format_number(sub_mod_01['gap'], 2)}}}",
        rf"\newcommand{{\BCeSuperSingleMid}}{{{ce_info['super_ce_single_mid']:.4f}}}",
        rf"\newcommand{{\BCeSuperOptThree}}{{{format_number(ce_info['super_ce_opt3'], 2)}}}",
        rf"\newcommand{{\BCeSubSingleMid}}{{{ce_info['sub_ce_single_mid']:.4f}}}",
        rf"\newcommand{{\BCeSubOptThree}}{{{ce_info['sub_ce_opt3']:.4f}}}",
        rf"\newcommand{{\BGlobalRatioKdZeroTwo}}{{\ensuremath{{{r_filt_sup['ratio_bound_over_searched']:.2f}\times}}}}",
        rf"\newcommand{{\BGlobalRatioKdTwo}}{{\ensuremath{{{r_kd2_sup['ratio_bound_over_searched']:.2f}\times}}}}",
        rf"\newcommand{{\BSharpRatioKdZeroTwo}}{{\ensuremath{{{sharp_kd02['ratio_new_to_searched']:.2f}\times}}}}",
        # Finite-step reflection benchmark
        rf"\newcommand{{\BFsZeroMean}}{{{tv5['exact_finite_step_reflection']['zero_step_limit_mean']:.8f}}}",
        rf"\newcommand{{\BFsZeroVar}}{{{tv5['exact_finite_step_reflection']['zero_step_limit_var']:.8f}}}",
        rf"\newcommand{{\BFsExactMean}}{{{fs_1e6['exact_mean']:.8f}}}",
        rf"\newcommand{{\BFsExactVar}}{{{fs_1e6['exact_var']:.8f}}}",
        rf"\newcommand{{\BFsGlMeanErrTiny}}{{{format_number(fs_1e6['gl9_mean_err'], 2)}}}",
        rf"\newcommand{{\BFsBlMeanErrTiny}}{{{format_number(fs_1e6['bl_gl_mean_err'], 2)}}}",
        rf"\newcommand{{\BFsGlZErrTiny}}{{{format_number(fs_1e6['gl9_Z_err'], 2)}}}",
        rf"\newcommand{{\BFsBlZErrTiny}}{{{format_number(fs_1e6['bl_gl_Z_err'], 2)}}}",
        rf"\newcommand{{\BFsOldMean}}{{{fs_1e6['preproj_mean']:.5f}}}",
        rf"\newcommand{{\BFsRegMeanErr}}{{{format_number(fs_025['bl_gl_mean_err'], 2)}}}",
        # GH-7 switch & CF precision
        rf"\newcommand{{\BGhTailMass}}{{{format_number(gh_err['tail_mass_1_minus_Phi_c'], 2)}}}",
        rf"\newcommand{{\BGhMeanErr}}{{{format_number(gh_err['norm_mean_err'], 2)}}}",
        rf"\newcommand{{\BGhVarErr}}{{{format_number(gh_err['norm_var_err'], 2)}}}",
        rf"\newcommand{{\BCfMaxErr}}{{{format_number(cf_max_rho_err, 2)}}}",
        # Quadrature 40x40 audit & max rho
        rf"\newcommand{{\BQuadMainMeanDiff}}{{{format_number(qa_main['mean_abs_mean_quad_diff'], 2)}}}",
        rf"\newcommand{{\BQuadMainMaxDiff}}{{{format_number(qa_main['max_abs_mean_quad_diff'], 2)}}}",
        rf"\newcommand{{\BQuadSubMeanDiff}}{{{format_number(qa_sub['mean_abs_mean_quad_diff'], 2)}}}",
        rf"\newcommand{{\BMainMaxRho}}{{{bc_r['max_rho']:.3f}}}",
        rf"\newcommand{{\BMainMaxVrepErr}}{{{format_number(bc_r['max_var_rep_rel_err'], 2)}}}",
        # b = mu exact cohort & near-wall
        rf"\newcommand{{\BBmuSteps}}{{{manifest['bmu_alive_steps']:,}}}",
        rf"\newcommand{{\BBmuGridAlert}}{{{bmu_map['Grid-Reference']['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BBmuBcAlert}}{{{bmu_map['BC-SKF']['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BBmuNbAlert}}{{{bmu_map['BA-NoBridge']['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BBmuPtAlert}}{{{bmu_map['PT-KF']['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BBmuBcGainNb}}{{{gain_pct(bmu_map['BA-NoBridge']['alert_rmse'], bmu_map['BC-SKF']['alert_rmse']):.2f}\%}}",
        rf"\newcommand{{\BNwBmuRefFive}}{{{nw_bmu_gr['mean_pred_eps05']:.4f}}}",
        rf"\newcommand{{\BNwBmuTgFive}}{{{nw_bmu_tg['mean_pred_eps05']:.4f}}}",
        rf"\newcommand{{\BNwBmuEmpFive}}{{{nw_bmu_gr['emp_eps05']:.4f}}}",
        rf"\newcommand{{\BNwBmuPicpRef}}{{{nw_bmu_gr['picp_90']:.3f}}}",
        rf"\newcommand{{\BNwBmuPicpTg}}{{{nw_bmu_tg['picp_90']:.3f}}}",
        # Main cohort counts & PDE decoupled audit
        rf"\newcommand{{\BCohortSteps}}{{{manifest['main_alive_steps']:,}}}",
        rf"\newcommand{{\BCohortAlertSteps}}{{{int(bc_r['n_alert_steps']):,}}}",
        rf"\newcommand{{\BCohortAlertTrajs}}{{{int(bc_r['n_alert_trajs']):,}}}",
        rf"\newcommand{{\BAmbigSteps}}{{{ambig_audit['total_ambiguous_intervals']}}}",
        rf"\newcommand{{\BAmbigCohorts}}{{{ambig_audit['n_cohorts']}}}",
        rf"\newcommand{{\BConvMeanDiff}}{{{format_number(pde680['mean_abs_mean_diff'], 2)}}}",
        rf"\newcommand{{\BConvMaxMeanDiff}}{{{format_number(pde680['max_abs_mean_diff'], 2)}}}",
        rf"\newcommand{{\BConvVarDiff}}{{{format_number(pde680['mean_abs_var_diff'], 2)}}}",
        rf"\newcommand{{\BConvMaxVarDiff}}{{{format_number(pde680['max_abs_var_diff'], 2)}}}",
        rf"\newcommand{{\BConvCrpsDiff}}{{{format_number(pde680['mean_abs_crps_diff'], 2)}}}",
        rf"\newcommand{{\BPdeFineMeanDiff}}{{{format_number(pde1360['mean_abs_mean_diff'], 2)}}}",
        rf"\newcommand{{\BPdeFineMaxDiff}}{{{format_number(pde1360['max_abs_mean_diff'], 2)}}}",
        rf"\newcommand{{\BPdeLeftLoss}}{{{format_number(pde680['step1_left_xmin_loss'], 2)}}}",
        rf"\newcommand{{\BPdeXFourMaxDiff}}{{{format_number(pde_x4['max_abs_mean_diff'], 2)}}}",
        rf"\newcommand{{\BPdeMinExpm}}{{{format_number(pde680['min_raw_expm_entry'], 2)}}}",
        # Main metrics
        rf"\newcommand{{\BGridRMSE}}{{{gr_r['overall_rmse']:.4f}}}",
        rf"\newcommand{{\BBcRMSE}}{{{bc_r['overall_rmse']:.4f}}}",
        rf"\newcommand{{\BKfRMSE}}{{{kf_r['overall_rmse']:.4f}}}",
        rf"\newcommand{{\BGridAlertRMSE}}{{{gr_r['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BBcAlertRMSE}}{{{bc_r['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BSecAlertRMSE}}{{{sec_r['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BGpAlertRMSE}}{{{gp_r['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BNbAlertRMSE}}{{{nb_r['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BUkfAlertRMSE}}{{{uk_r['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BPtAlertRMSE}}{{{pt_r['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BKfAlertRMSE}}{{{kf_r['alert_rmse']:.4f}}}",
        rf"\newcommand{{\BGridAlertBias}}{{{gr_r['alert_bias']:+.4f}}}",
        rf"\newcommand{{\BBcAlertBias}}{{{bc_r['alert_bias']:+.4f}}}",
        rf"\newcommand{{\BGpAlertBias}}{{{gp_r['alert_bias']:+.4f}}}",
        rf"\newcommand{{\BNbAlertBias}}{{{nb_r['alert_bias']:+.4f}}}",
        rf"\newcommand{{\BPtAlertBias}}{{{pt_r['alert_bias']:+.4f}}}",
        rf"\newcommand{{\BKfAlertBias}}{{{kf_r['alert_bias']:+.4f}}}",
        rf"\newcommand{{\BGridAlertCRPS}}{{{gr_r['alert_crps']:.4f}}}",
        rf"\newcommand{{\BBcAlertCRPS}}{{{bc_r['alert_crps']:.4f}}}",
        rf"\newcommand{{\BBcAlertCRPSDisc}}{{{bc_r['alert_crps_disc']:.4f}}}",
        rf"\newcommand{{\BNbAlertCRPS}}{{{nb_r['alert_crps']:.4f}}}",
        rf"\newcommand{{\BPtAlertCRPS}}{{{pt_r['alert_crps']:.4f}}}",
        rf"\newcommand{{\BKfAlertCRPS}}{{{kf_r['alert_crps']:.4f}}}",
        rf"\newcommand{{\BBcRefDiff}}{{{bc_r['mean_diff_to_ref']:.4f}}}",
        rf"\newcommand{{\BBcAlertRefDiff}}{{{bc_r['alert_diff_to_ref']:.4f}}}",
        rf"\newcommand{{\BSecAlertRefDiff}}{{{sec_r['alert_diff_to_ref']:.4f}}}",
        rf"\newcommand{{\BBcAlertMseRef}}{{{format_number(bc_r['alert_mse_to_ref'], 2)}}}",
        rf"\newcommand{{\BSecAlertMseRef}}{{{format_number(sec_r['alert_mse_to_ref'], 2)}}}",
        rf"\newcommand{{\BBcSignedDmse}}{{{format_number(bc_r['alert_signed_excess_mse'], 2)}}}",
        rf"\newcommand{{\BGpRefDiff}}{{{gp_r['mean_diff_to_ref']:.4f}}}",
        rf"\newcommand{{\BGpAlertRefDiff}}{{{gp_r['alert_diff_to_ref']:.4f}}}",
        rf"\newcommand{{\BNbAlertRefDiff}}{{{nb_r['alert_diff_to_ref']:.4f}}}",
        rf"\newcommand{{\BBcAlertGainKF}}{{{gain_pct(kf_r['alert_rmse'], bc_r['alert_rmse']):.1f}\%}}",
        rf"\newcommand{{\BBcAlertGainPT}}{{{gain_pct(pt_r['alert_rmse'], bc_r['alert_rmse']):.2f}\%}}",
        rf"\newcommand{{\BBcAlertGainNB}}{{{gain_pct(nb_r['alert_rmse'], bc_r['alert_rmse']):.2f}\%}}",
        rf"\newcommand{{\BBcOverallGainPT}}{{{gain_pct(pt_r['overall_rmse'], bc_r['overall_rmse']):.2f}\%}}",
        rf"\newcommand{{\BPtShareOfKf}}{{{pt_share_of_kf:.1f}\%}}",
        rf"\newcommand{{\BBcAlertVarRatio}}{{{bc_r['alert_var_ratio']:.3f}}}",
        rf"\newcommand{{\BGridAlertVarRatio}}{{{gr_r['alert_var_ratio']:.3f}}}",
        rf"\newcommand{{\BBcMaxVarRatio}}{{{bc_r['max_var_ratio']:.4f}}}",
        rf"\newcommand{{\BGridMaxVarRatio}}{{{gr_r['max_var_ratio']:.4f}}}",
        rf"\newcommand{{\BGridMaxVarRatioFine}}{{{thm3_info['thm2_max_var_ratio_M1360']:.5f}}}",
        rf"\newcommand{{\BKfAlertForb}}{{{kf_r['alert_forb_pct']:.2f}\%}}",
        # Bootstrap CIs
        rf"\newcommand{{\BBootBcVsRefAlert}}{{{fmt_ci_rmse('BC-SKF vs Grid-Ref', scale=1e4, sci=True)}}}",
        rf"\newcommand{{\BBootBcVsRefMse}}{{{fmt_ci_mse('BC-SKF vs Grid-Ref', scale=1e5)}}}",
        rf"\newcommand{{\BBootBcVsNbAlert}}{{{fmt_ci_rmse('BC-SKF vs BA-NoBridge')}}}",
        rf"\newcommand{{\BBootBcVsPtAlert}}{{{fmt_ci_rmse('BC-SKF vs PT-KF')}}}",
        rf"\newcommand{{\BBootBcVsKfAlert}}{{{fmt_ci_rmse('BC-SKF vs Standard-KF')}}}",
        # Theorem 3(ii) audit + refined M=1360 check
        rf"\newcommand{{\BThmThreeViolTol}}{{{thm3_info['n_violations_beyond_1e4_M680']}}}",
        rf"\newcommand{{\BThmThreeMinMargin}}{{{format_number(thm3_info['min_margin_M680'], 2)}}}",
        rf"\newcommand{{\BThmThreeMinMarginFine}}{{{format_number(thm3_info['thm3_min_margin_M1360'], 2)}}}",
        rf"\newcommand{{\BThmThreeAlertGap}}{{{thm3_info['mean_kf_gap_alert']:.4f}}}",
        rf"\newcommand{{\BThmThreeAlertLB}}{{{thm3_info['mean_mills_lb_alert']:.4f}}}",
        rf"\newcommand{{\BThmThreeAlertRatio}}{{\ensuremath{{{thm3_info['mean_ratio_gap_to_lb_alert']:.2f}\times}}}}",
        # Kernel ablation highlights
        rf"\newcommand{{\BKaCoarseOneSec}}{{{ka_c1_sec['alert_mae_ref']:.4f}}}",
        rf"\newcommand{{\BKaCoarseOneOpt}}{{{ka_c1_opt['alert_mae_ref']:.4f}}}",
        rf"\newcommand{{\BKaCoarseTwoSec}}{{{ka_c2_sec['alert_mae_ref']:.4f}}}",
        rf"\newcommand{{\BKaCoarseTwoOpt}}{{{ka_c2_opt['alert_mae_ref']:.4f}}}",
        rf"\newcommand{{\BKaSubHalfSec}}{{{ka_s05_sec['alert_mae_ref']:.4f}}}",
        rf"\newcommand{{\BKaSubHalfOpt}}{{{ka_s05_opt['alert_mae_ref']:.4f}}}",
        rf"\newcommand{{\BKaSubOneSec}}{{{ka_s10_sec['alert_mae_ref']:.4f}}}",
        rf"\newcommand{{\BKaSubOneOpt}}{{{ka_s10_opt['alert_mae_ref']:.4f}}}",
        # Pareto & Timing (including scaled CN & variable-step)
        rf"\newcommand{{\BBcTimeUs}}{{{p_map['BC-SKF (Hybrid GL-9)']['time_median_us']:.2f}}}",
        rf"\newcommand{{\BBcTimeIqrUs}}{{{p_map['BC-SKF (Hybrid GL-9)']['time_iqr_us']:.3f}}}",
        rf"\newcommand{{\BGhTimeUs}}{{{p_map['BC-SKF (Untrunc GH-7)']['time_median_us']:.2f}}}",
        rf"\newcommand{{\BGridTimeUs}}{{{p_map['Grid-Ref (expm M=680)']['time_median_us']:.1f}}}",
        rf"\newcommand{{\BCnFiftyTimeUs}}{{{p_map['CN-PDE (M=50, s=4)']['time_median_us']:.2f}}}",
        rf"\newcommand{{\BCnHunTimeUs}}{{{p_map['CN-PDE (M=100, s=4)']['time_median_us']:.2f}}}",
        rf"\newcommand{{\BCnHunAlertErr}}{{{p_map['CN-PDE (M=100, s=4)']['alert_mean_err']:.4f}}}",
        rf"\newcommand{{\BCnFourSixteenErr}}{{{p_map['CN-PDE (M=400, s=16)']['alert_mean_err']:.5f}}}",
        rf"\newcommand{{\BCnVarTimeUs}}{{{p_map['CN-PDE (M=100, var-dt refactor)']['time_median_us']:.2f}}}",
        rf"\newcommand{{\BBcVarTimeUs}}{{{p_map['BC-SKF (GL-9, var-dt)']['time_median_us']:.2f}}}",
        rf"\newcommand{{\BVarDtSpeedup}}{{\ensuremath{{{p_map['CN-PDE (M=100, var-dt refactor)']['time_median_us'] / p_map['BC-SKF (GL-9, var-dt)']['time_median_us']:.2f}\times}}}}",
        rf"\newcommand{{\BPfThousTimeUs}}{{{p_map['PF-Bridge (N=1000)']['time_median_us']:.1f}}}",
        rf"\newcommand{{\BPfThousAlertErr}}{{{p_map['PF-Bridge (N=1000)']['alert_mean_err']:.4f}}}",
        rf"\newcommand{{\BPtTimeUs}}{{{p_map['PT-KF']['time_median_us']:.3f}}}",
        rf"\newcommand{{\BUkfTimeUs}}{{{p_map['UKF-Surv']['time_median_us']:.2f}}}",
        rf"\newcommand{{\BBcSpeedupExpm}}{{\ensuremath{{{int(round(p_map['Grid-Ref (expm M=680)']['time_median_us'] / p_map['BC-SKF (Hybrid GL-9)']['time_median_us']))}\times}}}}",
        rf"\newcommand{{\BBcSpeedupPf}}{{\ensuremath{{{int(round(p_map['PF-Bridge (N=1000)']['time_median_us'] / p_map['BC-SKF (Hybrid GL-9)']['time_median_us']))}\times}}}}",
        # Spike quadrature stress
        rf"\newcommand{{\BSpikeGhMaxErr}}{{{df_spike['gh7_abs_err'].max():.4f}}}",
        rf"\newcommand{{\BSpikeHybMaxErr}}{{{format_number(df_spike['hybrid_abs_err'].max(), 2)}}}",
        # Step-size ablation & Sub-equilibrium sweep highlights
        rf"\newcommand{{\BAblGainPtLow}}{{{df_abl.iloc[0]['gain_vs_pt_pct']:.2f}\%}}",
        rf"\newcommand{{\BAblGainPtMid}}{{{df_abl.iloc[1]['gain_vs_pt_pct']:.2f}\%}}",
        rf"\newcommand{{\BAblGainPtHigh}}{{{df_abl.iloc[2]['gain_vs_pt_pct']:.2f}\%}}",
        rf"\newcommand{{\BSubEqLowGain}}{{{sw_map['Sub-eq b=-0.50 (kd=0.20)']['bc_gain_vs_pt_pct']:.2f}\%}}",
        rf"\newcommand{{\BSubEqMidGain}}{{{sw_map['Sub-eq b=-0.50 (kd=0.50)']['bc_gain_vs_pt_pct']:.2f}\%}}",
        rf"\newcommand{{\BSubEqHighGain}}{{{sw_map['Sub-eq b=-0.50 (kd=1.00)']['bc_gain_vs_pt_pct']:.2f}\%}}",
        rf"\newcommand{{\BCoarseGainHalf}}{{{sw_map['Coarse kd=0.50']['bc_gain_vs_pt_pct']:.2f}\%}}",
        rf"\newcommand{{\BCoarseGainOneHalf}}{{{sw_map['Coarse kd=1.50']['bc_gain_vs_pt_pct']:.2f}\%}}",
    ]
    v5_text = "\n".join(macros).strip()
    nw_bmu_gr = df_nw[(df_nw["cohort"].str.contains("b=mu")) & (df_nw["distribution"] == "Grid-Reference")].iloc[0]
    nw_bmu_tg = df_nw[(df_nw["cohort"].str.contains("b=mu")) & (df_nw["distribution"].str.contains("F_TG"))].iloc[0]
    sw_map = {r["setting"]: r for _, r in df_sweep.iterrows()}
    r_max = sw_map["Sub-eq b=-0.50 (kd=1.00)"]
    r_min = sw_map["Low SNR r=0.80 (D=0.25)"]
    r_fast = sw_map["Fast kappa=2.00 (D=0.5)"]
    r_sub_fine = sw_map["Sub-eq b=-0.50 (kd=0.20)"]

    extra_macros = [
        rf"\newcommand{{\BBcMaxRatio}}{{{bc_r['max_var_ratio']:.5f}}}",
        rf"\newcommand{{\BBcTimingErr}}{{{p_map['BC-SKF (Hybrid GL-9)']['alert_mean_err']:.4f}}}",
        "% --- Additional values from unrounded data ---",
        rf"\newcommand{{\BNwBmuRefTwo}}{{{nw_bmu_gr['mean_pred_eps02']:.4f}}}",
        rf"\newcommand{{\BNwBmuTgTwo}}{{{nw_bmu_tg['mean_pred_eps02']:.4f}}}",
        rf"\newcommand{{\BNwBmuEmpTwo}}{{{nw_bmu_gr['emp_eps02']:.4f}}}",
        rf"\newcommand{{\BSweepMinGainOneDec}}{{{r_min['bc_gain_vs_pt_pct']:.1f}\%}}",
        rf"\newcommand{{\BSweepMaxGainOneDec}}{{{r_max['bc_gain_vs_pt_pct']:.1f}\%}}",
        rf"\newcommand{{\BSweepMinGainTwoDec}}{{{r_min['bc_gain_vs_pt_pct']:.2f}\%}}",
        rf"\newcommand{{\BSweepMaxGainTwoDec}}{{{r_max['bc_gain_vs_pt_pct']:.2f}\%}}",
        rf"\newcommand{{\BFastRevGainTwoDec}}{{{r_fast['bc_gain_vs_pt_pct']:.2f}\%}}",
        rf"\newcommand{{\BFastRevSecRmseDiff}}{{{(r_fast['bc_alert_rmse'] - r_fast['sec_alert_rmse']):+.4f}}}",
        rf"\newcommand{{\BFastRevSecRmseCi}}{{\ensuremath{{[{r_fast['diff_vs_sec_ci95_lo']:+.4f},\,{r_fast['diff_vs_sec_ci95_hi']:+.4f}]}}}}",
        rf"\newcommand{{\BSubFineOptDiff}}{{{r_sub_fine['bc_alert_diff_ref']:.4f}}}",
        rf"\newcommand{{\BSubFineSecDiff}}{{{r_sub_fine['sec_alert_diff_ref']:.4f}}}",
    ]
    full_macros = v5_text + "\n" + "\n".join(extra_macros) + "\n"
    (TAB_DIR / "numbers_mathB_v6.tex").write_text(full_macros, encoding="utf-8")


def main() -> None:
    df_t1 = pd.read_csv(RES_DIR / "table1_bridge_sandwich_v5.csv")
    df_rates = pd.read_csv(RES_DIR / "table1b_global_rates_v5.csv")
    df_fs = pd.read_csv(RES_DIR / "table2_first_step_bl_v5.csv")
    df_nw = pd.read_csv(RES_DIR / "table2_near_wall_diag_v5.csv")
    df_qaudit = pd.read_csv(RES_DIR / "table2_quad_ref_audit_v5.csv")
    df_bmu = pd.read_csv(RES_DIR / "table2_b_equals_mu_v5.csv")
    df_main = pd.read_csv(RES_DIR / "table2_survival_filtering_v5.csv")
    df_boot = pd.read_csv(RES_DIR / "table2_bootstrap_cis_v5.csv")
    df_pde = pd.read_csv(RES_DIR / "table2a_pde_decoupled_audit_v5.csv")
    df_kabl = pd.read_csv(RES_DIR / "table2c_kernel_ablation_v5.csv")
    df_traj = pd.read_csv(RES_DIR / "representative_trajectory_v5.csv")
    df_pareto = pd.read_csv(RES_DIR / "table3_pareto_timing_v5.csv")
    df_spike = pd.read_csv(RES_DIR / "table3b_spike_quadrature_stress_v5.csv")
    df_abl = pd.read_csv(RES_DIR / "table4a_delta_ablation_v5.csv")
    df_sweep = pd.read_csv(RES_DIR / "table4b_regime_sweep_v5.csv")
    ce_info = json.loads((RES_DIR / "exp1_summary_v5.json").read_text(encoding="utf-8"))
    thm3_info = json.loads((RES_DIR / "thm3_inverse_mills_audit_v5.json").read_text(encoding="utf-8"))
    tv5 = json.loads((RES_DIR / "theory_verification_v5.json").read_text(encoding="utf-8"))
    manifest = json.loads((RES_DIR / "run_manifest_v5.json").read_text(encoding="utf-8"))

    plot_fig1_bridge(df_t1, df_rates)
    plot_fig2_trajectory(df_traj)
    plot_fig3_cost_accuracy(df_pareto)
    plot_Figure_B1_Quadrature(df_spike, df_fs)
    plot_fig4_kernel_and_regimes(df_kabl, df_sweep)

    write_all_tables_and_macros(
        df_t1, df_rates, df_fs, df_nw, df_qaudit, df_bmu, df_main, df_boot,
        df_pde, df_kabl, df_pareto, df_spike, df_abl, df_sweep,
        ce_info, thm3_info, tv5, manifest,
    )
    print("Generated five figures, ten tables and the manuscript macros.")


if __name__ == "__main__":
    main()
