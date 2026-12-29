"""Publication-grade matplotlib figures for PinnSurance experiments.

Generates four multi-panel figures using pure matplotlib and an Okabe-Ito
colorblind-safe palette at 300 DPI:
    - Fig 1: 2D Black-Scholes exact FD verification & optimal control regions
    - Fig 2: 4D Heston+HW & 5D stochastic-mortality scaling, OOS & Greeks
    - Fig 3: Self-financing dynamic hedging P&L distributions (2D & 4D)
    - Fig 4: Parameter-conditioned FiLM-PINO generalization & Solvency II SCR
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np


# Okabe-Ito colorblind-safe palette
OKABE_ITO: dict[str, str] = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#111111",
    "yellow": "#F0E442",
    "grey": "#6E6E6E",
}

_PUBLICATION_RC: dict[str, Any] = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "semibold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "grid.linewidth": 0.6,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}


def _scalar(val: Any) -> float:
    return float(np.asarray(val).item())


def _has_keys(data: Mapping[str, Any], keys: tuple[str, ...]) -> bool:
    return all(k in data and data[k] is not None for k in keys)


def _save_fig(fig: matplotlib.figure.Figure, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _summarize_pnl_bps(pnl: np.ndarray) -> tuple[float, float, float]:
    """Return (std_bps, rmse_bps, cvar95_bps) from normalized hedging P&L."""
    arr = np.asarray(pnl, dtype=np.float64).reshape(-1)
    std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    rmse_val = float(np.sqrt(np.mean(arr * arr)))
    q05 = float(np.quantile(arr, 0.05))
    tail = arr[arr <= q05]
    cvar95 = float(np.mean(-tail)) if tail.size > 0 else float(-q05)
    return 1e4 * std_val, 1e4 * rmse_val, 1e4 * cvar95


# ---------------------------------------------------------------------------
# Figure 1: 2D Black-Scholes Exact FD Verification
# ---------------------------------------------------------------------------
def plot_fig1_2d_verification(data: Mapping[str, Any], out_path: str | Path) -> Path:
    """Plot 2x2 verification against exact 2D Crank-Nicolson FD solver."""
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), constrained_layout=True)
        slice_colors = [OKABE_ITO["blue"], OKABE_ITO["vermillion"], OKABE_ITO["green"]]

        # (a) Value slices across w at a in {0.3, 0.6, 1.0}
        ax = axes[0, 0]
        w_sl = np.asarray(data["fig1_w_slice"], dtype=np.float64)
        a_sls = np.asarray(data["fig1_a_slices"], dtype=np.float64)
        fd_sls = np.asarray(data["fig1_fd_slices"], dtype=np.float64)
        pinn_sls = np.asarray(data["fig1_pinn_slices"], dtype=np.float64)

        for i, a_val in enumerate(a_sls):
            col = slice_colors[i % len(slice_colors)]
            ax.plot(w_sl, fd_sls[i], color=col, lw=2.0, linestyle="-", label=f"FD ($a={a_val:.1f}$)")
            ax.plot(
                w_sl,
                pinn_sls[i],
                color=col,
                lw=1.8,
                linestyle="--",
                label=f"PINN ($a={a_val:.1f}$)",
            )
        ax.set_title("(a) Value Function Slices at $t = 0$")
        ax.set_xlabel("Normalized Wealth $w = W / A_0$")
        ax.set_ylabel("Normalized Value $V / A_0$")
        ax.legend(ncol=2, loc="upper left", frameon=True)

        # (b) Pointwise absolute error heatmap in bps
        ax = axes[0, 1]
        ew = np.asarray(data["fig1_err_w"], dtype=np.float64)
        ea = np.asarray(data["fig1_err_a"], dtype=np.float64)
        err_bps = np.asarray(data["fig1_err_bps"], dtype=np.float64)
        if err_bps.shape == (ew.size, ea.size):
            err_plot = err_bps.T
        elif err_bps.shape == (ea.size, ew.size):
            err_plot = err_bps
        else:
            raise ValueError(
                f"fig1_err_bps shape {err_bps.shape} incompatible with ({ew.size}, {ea.size})"
            )

        ax.grid(False)
        vmax = max(float(np.percentile(err_plot, 99.5)), float(np.max(err_plot)), 1.0)
        pcm = ax.pcolormesh(ew, ea, err_plot, shading="auto", cmap="viridis", vmin=0.0, vmax=vmax)
        cbar = fig.colorbar(pcm, ax=ax, pad=0.02)
        cbar.set_label("|PINN − FD| (bps of $A_0$)")
        med_bps = float(np.median(err_plot))
        max_bps = float(np.max(err_plot))
        ax.text(
            0.97,
            0.95,
            f"Median: {med_bps:.1f} bps\nMax: {max_bps:.1f} bps",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="#CCCCCC"),
        )
        ax.set_title("(b) Pointwise Surface Error over $(w, a)$")
        ax.set_xlabel("Normalized Wealth $w$")
        ax.set_ylabel("Benefit Base $a = A / A_0$")

        # (c) Delta and Gamma at a = 1.0
        ax = axes[1, 0]
        gw = np.asarray(data["fig1_greek_w"], dtype=np.float64)
        fd_d = np.asarray(data["fig1_fd_delta"], dtype=np.float64)
        pinn_d = np.asarray(data["fig1_pinn_delta"], dtype=np.float64)
        fd_g = np.asarray(data["fig1_fd_gamma"], dtype=np.float64)
        pinn_g = np.asarray(data["fig1_pinn_gamma"], dtype=np.float64)

        l1 = ax.plot(gw, fd_d, color=OKABE_ITO["blue"], lw=2.0, linestyle="-", label=r"FD $\Delta$")
        l2 = ax.plot(gw, pinn_d, color=OKABE_ITO["sky"], lw=1.9, linestyle="--", label=r"PINN $\Delta$")
        ax.set_xlabel("Normalized Wealth $w$")
        ax.set_ylabel(r"Delta ($\partial V / \partial w$)", color=OKABE_ITO["blue"])
        ax.tick_params(axis="y", labelcolor=OKABE_ITO["blue"])

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.grid(False)
        l3 = ax_r.plot(gw, fd_g, color=OKABE_ITO["vermillion"], lw=1.8, linestyle="-", label=r"FD $\Gamma$")
        l4 = ax_r.plot(
            gw, pinn_g, color=OKABE_ITO["orange"], lw=1.8, linestyle=":", label=r"PINN $\Gamma$"
        )
        ax_r.set_ylabel(r"Gamma ($\partial^2 V / \partial w^2$)", color=OKABE_ITO["vermillion"])
        ax_r.tick_params(axis="y", labelcolor=OKABE_ITO["vermillion"])

        lines = l1 + l2 + l3 + l4
        labels = [ln.get_label() for ln in lines]
        ax.legend(lines, labels, loc="center right", ncol=2, frameon=True)
        ax.set_title(r"(c) Autodiff vs FD Greeks ($t = 0$, $a = 1.0$)")

        # (d) Optimal withdrawal/surrender control regime map at t_1
        ax = axes[1, 1]
        rw = np.asarray(data["fig1_regime_w"], dtype=np.float64)
        ra = np.asarray(data["fig1_regime_a"], dtype=np.float64)
        rmap = np.asarray(data["fig1_regime_map"], dtype=np.int64)
        if rmap.shape == (rw.size, ra.size):
            rmap_plot = rmap.T
        elif rmap.shape == (ra.size, rw.size):
            rmap_plot = rmap
        else:
            raise ValueError(
                f"fig1_regime_map shape {rmap.shape} incompatible with ({rw.size}, {ra.size})"
            )

        ax.grid(False)
        regime_colors = [
            OKABE_ITO["sky"],       # 0: Hold
            OKABE_ITO["green"],     # 1: Guaranteed
            OKABE_ITO["orange"],    # 2: Excess
            OKABE_ITO["vermillion"] # 3: Surrender
        ]
        cmap = ListedColormap(regime_colors)
        norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
        ax.pcolormesh(rw, ra, rmap_plot, cmap=cmap, norm=norm, shading="nearest")
        ax.set_xlim(float(rw.min()), min(float(rw.max()), 3.0))
        ax.set_ylim(float(ra.min()), float(ra.max()))
        patches = [
            Patch(facecolor=regime_colors[0], edgecolor="#333333", linewidth=0.4, label="Hold ($\\gamma = 0$)"),
            Patch(facecolor=regime_colors[1], edgecolor="#333333", linewidth=0.4, label="Guaranteed ($\\gamma \\leq G$)"),
            Patch(facecolor=regime_colors[2], edgecolor="#333333", linewidth=0.4, label="Excess ($\\gamma > G$)"),
            Patch(facecolor=regime_colors[3], edgecolor="#333333", linewidth=0.4, label="Full Surrender"),
        ]
        ax.legend(handles=patches, loc="upper right", frameon=True, ncol=2)
        ax.set_title("(d) Optimal Control Regions at Anniversary $t_1$")
        ax.set_xlabel("Normalized Wealth $w$")
        ax.set_ylabel("Benefit Base $a = A / A_0$")

        fig.suptitle("2D Black-Scholes GMWB: QVI-PINN vs Exact Finite-Difference Verification", fontsize=12.0, fontweight="bold")
        return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 2: 4D & 5D Scaling, OOS Lower Bounds & Greeks
# ---------------------------------------------------------------------------
def plot_fig2_4d_5d_scaling(data: Mapping[str, Any], out_path: str | Path) -> Path:
    """Plot 2x2 high-dimensional 4D Heston+HW and 5D stochastic-mortality results."""
    with plt.rc_context(_PUBLICATION_RC):
        fig = plt.figure(figsize=(12.6, 9.5), constrained_layout=True)
        outer = fig.add_gridspec(2, 2)
        colors_3 = [OKABE_ITO["blue"], OKABE_ITO["green"], OKABE_ITO["vermillion"]]

        # (a) 4D Heston+HW prices across w for low/mid/high v
        ax_a = fig.add_subplot(outer[0, 0])
        w4 = np.asarray(data["fig2_4d_w"], dtype=np.float64)
        v_lvls = np.asarray(data["fig2_4d_v_levels"], dtype=np.float64)
        pinn_v = np.asarray(data["fig2_4d_pinn_v"], dtype=np.float64)
        has_lsm = _has_keys(data, ("fig2_4d_lsm_w", "fig2_4d_lsm_v"))
        has_nmc = _has_keys(data, ("fig2_4d_nmc_w", "fig2_4d_nmc_v"))

        for i, v_val in enumerate(v_lvls):
            col = colors_3[i % len(colors_3)]
            ax_a.plot(w4, pinn_v[i], color=col, lw=2.0, label=f"PINN ($v={v_val:.3f}$)")
            if has_lsm:
                lsm_w = np.asarray(data["fig2_4d_lsm_w"], dtype=np.float64)
                lsm_v = np.asarray(data["fig2_4d_lsm_v"], dtype=np.float64)
                ax_a.plot(
                    lsm_w,
                    lsm_v[i],
                    linestyle="None",
                    marker="o",
                    markersize=5.2,
                    markerfacecolor="white",
                    markeredgewidth=1.4,
                    color=col,
                    label="LSM" if i == 0 else None,
                )
            if has_nmc:
                nmc_w = np.asarray(data["fig2_4d_nmc_w"], dtype=np.float64)
                nmc_v = np.asarray(data["fig2_4d_nmc_v"], dtype=np.float64)
                ax_a.plot(
                    nmc_w,
                    nmc_v[i],
                    linestyle="None",
                    marker="^",
                    markersize=6.0,
                    color=col,
                    label="Nested MC" if i == 0 else None,
                )
        ax_a.set_title("(a) 4D Heston+HW Value Across Variance Levels")
        ax_a.set_xlabel("Normalized Wealth $w$")
        ax_a.set_ylabel("Normalized Value $V / A_0$")
        ax_a.legend(loc="upper left", ncol=2, frameon=True)

        # (b) OOS policy lower-bound grouped bar chart (4D & 5D)
        ax_b = fig.add_subplot(outer[0, 1])
        m4 = np.asarray(data["fig2_oos_4d_means"], dtype=np.float64)
        s4 = np.asarray(data["fig2_oos_4d_se"], dtype=np.float64)
        m5 = np.asarray(data["fig2_oos_5d_means"], dtype=np.float64)
        s5 = np.asarray(data["fig2_oos_5d_se"], dtype=np.float64)

        x = np.arange(2)
        width = 0.24
        strat_names = ["PINN Policy", "LSM Policy", "Static Guaranteed"]
        strat_cols = [OKABE_ITO["blue"], OKABE_ITO["green"], OKABE_ITO["orange"]]

        all_means = np.vstack([m4, m5])  # (2, 3)
        all_ses = np.vstack([s4, s5])
        for j in range(3):
            offset = (j - 1) * width
            bars = ax_b.bar(
                x + offset,
                all_means[:, j],
                width=width * 0.92,
                yerr=all_ses[:, j],
                capsize=3.5,
                color=strat_cols[j],
                edgecolor="#222222",
                linewidth=0.6,
                label=strat_names[j],
            )
            for bar in bars:
                h = bar.get_height()
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + max(float(np.max(all_ses)) * 1.4, 0.002),
                    f"{h:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                )

        ymin = max(0.0, float(np.min(all_means - all_ses)) - 0.04)
        ymax = float(np.max(all_means + all_ses)) + 0.04
        ax_b.set_ylim(ymin, ymax)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(["4D Heston + HW", "5D Heston + HW + Mortality"])
        ax_b.set_ylabel("OOS Lower-Bound Price ($V / A_0$)")
        ax_b.set_title(r"(b) Out-of-Sample Policy Lower Bounds ($\pm 1$ SE)")
        ax_b.legend(loc="upper right", frameon=True)

        # (c) Smooth PINN autodiff Greeks vs CRN MC bump markers (3-row nested subgridspec)
        sub = outer[1, 0].subgridspec(3, 1, hspace=0.14)
        gw = np.asarray(data["fig2_greek_w"], dtype=np.float64)
        mc_w = np.asarray(data["fig2_mc_w"], dtype=np.float64)
        greek_specs = [
            ("fig2_pinn_delta", "fig2_mc_delta", r"$\Delta = \partial V / \partial w$", OKABE_ITO["blue"]),
            ("fig2_pinn_vega_v", "fig2_mc_vega_v", r"$\mathcal{V}_v = \partial V / \partial v$", OKABE_ITO["green"]),
            ("fig2_pinn_rho", "fig2_mc_rho", r"$\rho = \partial V / \partial r$", OKABE_ITO["vermillion"]),
        ]
        for idx, (pk, mk, ylabel, col) in enumerate(greek_specs):
            ax_g = fig.add_subplot(sub[idx, 0], sharex=None if idx == 0 else ax_g0)
            if idx == 0:
                ax_g0 = ax_g
                ax_g.set_title("(c) 4D Autodiff Greeks vs CRN MC Bump-and-Revalue")
            ax_g.plot(gw, np.asarray(data[pk], dtype=np.float64), color=col, lw=1.9, label="PINN Autodiff")
            ax_g.plot(
                mc_w,
                np.asarray(data[mk], dtype=np.float64),
                linestyle="None",
                marker="o",
                markersize=4.8,
                color=OKABE_ITO["black"],
                markerfacecolor="white",
                markeredgewidth=1.3,
                label="CRN MC Bump",
            )
            ax_g.set_ylabel(ylabel, fontsize=8.5)
            if idx == 0:
                ax_g.legend(loc="lower right", ncol=2, frameon=True, fontsize=7.5)
            if idx < 2:
                plt.setp(ax_g.get_xticklabels(), visible=False)
            else:
                ax_g.set_xlabel("Normalized Wealth $w$")

        # (d) 5D stochastic mortality impact across w for 3 mortality levels
        ax_d = fig.add_subplot(outer[1, 1])
        w5 = np.asarray(data["fig2_5d_w"], dtype=np.float64)
        mu_lvls = np.asarray(data["fig2_5d_mu_levels"], dtype=np.float64)
        pinn_mu = np.asarray(data["fig2_5d_pinn_mu"], dtype=np.float64)
        has_5d_lsm = _has_keys(data, ("fig2_5d_lsm_w", "fig2_5d_lsm_mu"))

        for i, mu_val in enumerate(mu_lvls):
            col = colors_3[i % len(colors_3)]
            ax_d.plot(w5, pinn_mu[i], color=col, lw=2.0, label=f"PINN ($\\mu_0={mu_val:.3f}$)")
            if has_5d_lsm:
                lsm5_w = np.asarray(data["fig2_5d_lsm_w"], dtype=np.float64)
                lsm5_mu = np.asarray(data["fig2_5d_lsm_mu"], dtype=np.float64)
                ax_d.plot(
                    lsm5_w,
                    lsm5_mu[i],
                    linestyle="None",
                    marker="s",
                    markersize=4.5,
                    markerfacecolor="white",
                    markeredgewidth=1.3,
                    color=col,
                    label="5D LSM" if i == 0 else None,
                )
        ax_d.set_title(r"(d) 5D Stochastic Mortality Impact Across $\mu_0$")
        ax_d.set_xlabel("Normalized Wealth $w$")
        ax_d.set_ylabel("Normalized Value $V / A_0$")
        ax_d.legend(loc="upper left", frameon=True)

        fig.suptitle("4D Heston+HW & 5D Stochastic-Mortality Scaling Verification", fontsize=12.0, fontweight="bold")
        return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 3: Dynamic Hedging P&L Distributions (2D & 4D)
# ---------------------------------------------------------------------------
def _plot_pnl_hist(
    ax: matplotlib.axes.Axes,
    series: list[tuple[str, np.ndarray, str]],
    title: str,
) -> None:
    """Plot overlapping density histograms in bps with smart tail clipping + std in legend."""
    bps_arrays = [(label, 1e4 * np.asarray(arr, dtype=np.float64).reshape(-1), col) for label, arr, col in series]

    # Focus x-window on hedged strategies when unhedged tail is orders of magnitude wider
    hedged_vals = np.concatenate([vals for _, vals, _ in bps_arrays[1:]]) if len(bps_arrays) > 1 else bps_arrays[0][1]
    lo_h, hi_h = np.quantile(hedged_vals, [0.005, 0.995])
    span = max(float(hi_h - lo_h), 50.0)
    x_min = float(lo_h - 0.35 * span)
    x_max = float(hi_h + 0.35 * span)

    # Expand moderately if unhedged is already comparable
    un_lo, un_hi = np.quantile(bps_arrays[0][1], [0.01, 0.99])
    if (un_hi - un_lo) <= 2.5 * (x_max - x_min):
        x_min = min(x_min, float(un_lo))
        x_max = max(x_max, float(un_hi))

    bins = np.linspace(x_min, x_max, 52)
    for idx, (label, vals, col) in enumerate(bps_arrays):
        std_bps = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        clipped = vals[(vals >= x_min) & (vals <= x_max)]
        weights = np.full(clipped.shape, 1.0 / max(vals.size * (bins[1] - bins[0]), 1e-12))
        alpha_fill = 0.25 if idx == 0 else 0.42
        ax.hist(
            clipped,
            bins=bins,
            weights=weights,
            color=col,
            alpha=alpha_fill,
            edgecolor=col,
            linewidth=1.1,
            histtype="stepfilled",
            label=f"{label} (std={std_bps:.0f} bps)",
        )
    ax.axvline(0.0, color=OKABE_ITO["black"], linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlim(x_min, x_max)
    ax.set_title(title)
    ax.set_xlabel("Discounted Hedge P&L (bps of $A_0$)")
    ax.set_ylabel("Probability Density")
    ax.legend(loc="upper right", frameon=True)


def plot_fig3_hedging_pnl(data: Mapping[str, Any], out_path: str | Path) -> Path:
    """Plot 1x3 self-financing dynamic hedging P&L and tail-risk summary."""
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)

        # (a) 2D Black-Scholes P&L
        p2_un = np.asarray(data["fig3_2d_pnl_unhedged"], dtype=np.float64)
        p2_fd = np.asarray(data["fig3_2d_pnl_fd_delta"], dtype=np.float64)
        p2_pi = np.asarray(data["fig3_2d_pnl_pinn_delta"], dtype=np.float64)
        _plot_pnl_hist(
            axes[0],
            [
                ("Unhedged", p2_un, OKABE_ITO["grey"]),
                ("FD Delta", p2_fd, OKABE_ITO["blue"]),
                ("PINN Delta", p2_pi, OKABE_ITO["green"]),
            ],
            "(a) 2D BS Hedge P&L Distribution",
        )

        # (b) 4D Heston+HW P&L
        p4_un = np.asarray(data["fig3_4d_pnl_unhedged"], dtype=np.float64)
        p4_de = np.asarray(data["fig3_4d_pnl_pinn_delta"], dtype=np.float64)
        p4_dvr = np.asarray(data["fig3_4d_pnl_pinn_dvr"], dtype=np.float64)
        _plot_pnl_hist(
            axes[1],
            [
                ("Unhedged", p4_un, OKABE_ITO["grey"]),
                ("PINN Delta", p4_de, OKABE_ITO["orange"]),
                ("PINN Delta-Vega-Rho", p4_dvr, OKABE_ITO["blue"]),
            ],
            "(b) 4D Heston+HW Hedge P&L Distribution",
        )

        # (c) Summary bar chart: RMSE (bps) and CVaR 95% (bps) on log scale
        ax = axes[2]
        if _has_keys(data, ("fig3_summary_labels", "fig3_summary_rmse_bps", "fig3_summary_cvar95_bps")):
            labels = [str(x) for x in data["fig3_summary_labels"]]
            rmses = np.asarray(data["fig3_summary_rmse_bps"], dtype=np.float64)
            cvars = np.asarray(data["fig3_summary_cvar95_bps"], dtype=np.float64)
        else:
            raw_list = [("2D Cash", p2_un)]
            if "fig3_2d_pnl_separate_account" in data:
                raw_list.append(("2D Fund ($E=W$)", np.asarray(data["fig3_2d_pnl_separate_account"], dtype=np.float64)))
            raw_list.extend([
                ("2D FD $\\Delta$", p2_fd),
                ("2D PINN $\\Delta$", p2_pi),
                ("4D Cash", p4_un),
            ])
            if "fig3_4d_pnl_separate_account" in data:
                raw_list.append(("4D Fund ($E=W$)", np.asarray(data["fig3_4d_pnl_separate_account"], dtype=np.float64)))
            raw_list.extend([
                ("4D PINN $\\Delta$", p4_de),
                ("4D PINN DVR", p4_dvr),
            ])
            labels = [lbl for lbl, _ in raw_list]
            stats = [_summarize_pnl_bps(arr) for _, arr in raw_list]
            rmses = np.array([s[1] for s in stats], dtype=np.float64)
            cvars = np.array([s[2] for s in stats], dtype=np.float64)

        x = np.arange(len(labels))
        w = 0.36
        b1 = ax.bar(
            x - w / 2,
            np.maximum(rmses, 1.0),
            width=w,
            color=OKABE_ITO["blue"],
            edgecolor="#222222",
            linewidth=0.6,
            label="RMSE (bps)",
        )
        b2 = ax.bar(
            x + w / 2,
            np.maximum(cvars, 1.0),
            width=w,
            color=OKABE_ITO["vermillion"],
            edgecolor="#222222",
            linewidth=0.6,
            label="CVaR 95% (bps)",
        )
        ax.set_yscale("log")
        ymax = max(float(np.max(rmses)), float(np.max(cvars)), 10.0) * 2.6
        ax.set_ylim(1.0, ymax)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h * 1.12,
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right")
        ax.set_ylabel("Error / Tail Loss (bps, log scale)")
        ax.set_title("(c) Hedging RMSE & 95% CVaR Comparison")
        ax.legend(loc="upper right", frameon=True)

        fig.suptitle("Self-Financing Dynamic Hedging Backtest: 2D BS & 4D Heston+HW", fontsize=12.0, fontweight="bold")
        return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 4: FiLM-PINO Generalization & Solvency II SCR
# ---------------------------------------------------------------------------
def plot_fig4_pino_portfolio_solvency2(data: Mapping[str, Any], out_path: str | Path) -> Path:
    """Plot 1x3 PINO unseen generalization, Solvency II loss distribution, and runtime speedup."""
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)

        # (a) PINO vs 4D LSM across unseen contracts in dollars
        ax = axes[0]
        pino_usd = np.asarray(data["fig4_pino_dollars"], dtype=np.float64)
        lsm_usd = np.asarray(data["fig4_lsm_dollars"], dtype=np.float64)
        err_bps = np.asarray(data["fig4_unseen_err_bps"], dtype=np.float64)

        lo = float(min(np.min(pino_usd), np.min(lsm_usd))) * 0.96
        hi = float(max(np.max(pino_usd), np.max(lsm_usd))) * 1.04
        ax.plot([lo, hi], [lo, hi], color=OKABE_ITO["black"], linestyle="--", lw=1.3, label="$y = x$")
        ax.scatter(
            lsm_usd,
            pino_usd,
            s=46,
            color=OKABE_ITO["blue"],
            edgecolor="white",
            linewidth=0.7,
            alpha=0.9,
            zorder=3,
            label=f"Unseen Contracts ($N={pino_usd.size}$)",
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        bias_txt = ""
        if "fig4_signed_err_bps" in data:
            sb = np.asarray(data["fig4_signed_err_bps"], dtype=np.float64)
            bias_txt = f"\nBias: {np.mean(sb):+.1f} bps"
        ax.text(
            0.04,
            0.94,
            f"Median: {np.median(err_bps):.1f} bps\nMean: {np.mean(err_bps):.1f} bps{bias_txt}\nMax: {np.max(err_bps):.1f} bps",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor="#CCCCCC"),
        )
        ax.set_title("(a) FiLM-PINO vs 4D LSM (Unseen Contracts)")
        ax.set_xlabel("4D LSM Reference Price ($)")
        ax.set_ylabel("FiLM-PINO Predicted Price ($)")
        ax.legend(loc="lower right", frameon=True)

        # (b) Solvency II portfolio net guarantee liability loss distribution
        ax = axes[1]
        losses = np.asarray(data["fig4_s2_losses"], dtype=np.float64)
        base_nav = _scalar(data["fig4_s2_base_nav"])
        base_aum = _scalar(data["fig4_s2_base_aum"]) if "fig4_s2_base_aum" in data else abs(base_nav)
        var_995 = _scalar(data["fig4_s2_var_995"])
        cvar_995 = _scalar(data["fig4_s2_cvar_995"]) if "fig4_s2_cvar_995" in data else None
        cvar_99 = _scalar(data["fig4_s2_cvar_99"]) if "fig4_s2_cvar_99" in data else None

        # Plot in USD thousands if AUM >= 50k for clean axis ticks and valid mathtext
        use_k = abs(base_aum) >= 5e4
        scale = 1e-3 if use_k else 1.0
        suffix = "k" if use_k else ""
        axis_unit = "USD thousands" if use_k else "USD"
        losses_s = losses * scale
        var_s = var_995 * scale
        scr_pct = (100.0 * var_995 / base_aum) if abs(base_aum) > 1e-12 else 0.0

        ax.hist(
            losses_s,
            bins=42,
            color=OKABE_ITO["sky"],
            edgecolor=OKABE_ITO["blue"],
            alpha=0.72,
            linewidth=0.7,
        )
        ax.axvline(0.0, color=OKABE_ITO["grey"], linestyle=":", lw=1.1, label="Base Net Liab. (Loss = 0)")
        ax.axvline(
            var_s,
            color=OKABE_ITO["vermillion"],
            linestyle="--",
            lw=2.0,
            label=f"99.5% VaR SCR: ${var_s:,.1f}{suffix} ({scr_pct:.1f}% AUM)",
        )
        if cvar_995 is not None:
            cvar_s = cvar_995 * scale
            ax.axvline(
                cvar_s,
                color=OKABE_ITO["purple"],
                linestyle="-.",
                lw=1.7,
                label=f"99.5% ES (CVaR): ${cvar_s:,.1f}{suffix}",
            )
        elif cvar_99 is not None:
            cvar_s = cvar_99 * scale
            ax.axvline(
                cvar_s,
                color=OKABE_ITO["purple"],
                linestyle="-.",
                lw=1.7,
                label=f"99% ES (CVaR): ${cvar_s:,.1f}{suffix}",
            )
        ax.set_title("(b) Solvency II Net Guarantee Loss (t=0 Shock)")
        ax.set_xlabel(rf"Net Guarantee Loss $\Delta(V - W)$ ({axis_unit})")
        ax.set_ylabel("Scenario Count")
        ax.legend(loc="upper right", frameon=True, fontsize=7.4)

        # (c) Log-scale wall-clock runtime comparison
        ax = axes[2]
        t_pino = _scalar(data["fig4_time_pino_price_sec"])
        t_greeks = _scalar(data["fig4_time_pino_greeks_sec"])
        t_nmc = _scalar(data["fig4_time_nmc_sec"])
        greeks_extrap = bool(_scalar(data["fig4_time_pino_greeks_extrap"])) if "fig4_time_pino_greeks_extrap" in data else True
        speedup = _scalar(data["fig4_speedup_price"]) if "fig4_speedup_price" in data else (t_nmc / max(t_pino, 1e-12))

        bar_labels = [
            "PINO GPU\nPrices\n(Measured)",
            "PINO GPU\nPrices+Greeks\n(" + ("Extrapolated)" if greeks_extrap else "Measured)"),
            "Nested MC\n(Extrapolated\nfrom Subset)",
        ]
        times = np.array([max(t_pino, 1e-4), max(t_greeks, 1e-4), max(t_nmc, 1e-4)], dtype=np.float64)
        bar_cols = [OKABE_ITO["green"], OKABE_ITO["blue"], OKABE_ITO["vermillion"]]
        hatches = ["", "//" if greeks_extrap else "", "//"]

        bars = ax.bar(
            np.arange(3),
            times,
            width=0.55,
            color=bar_cols,
            edgecolor="#222222",
            linewidth=0.8,
        )
        for bar, hatch in zip(bars, hatches):
            if hatch:
                bar.set_hatch(hatch)

        ax.set_yscale("log")
        ax.set_ylim(min(times) * 0.35, max(times) * 6.0)
        for bar, t_val in zip(bars, times):
            txt = f"{t_val:.2f} s" if t_val < 120.0 else (f"{t_val / 60.0:.1f} min" if t_val < 7200.0 else f"{t_val / 3600.0:.1f} hr")
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                t_val * 1.25,
                txt,
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="semibold",
            )
        ax.text(
            0.05,
            0.93,
            f"Speedup: {speedup:,.0f}× faster",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color=OKABE_ITO["green"],
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor=OKABE_ITO["green"]),
        )
        legend_handles = [
            Patch(facecolor="#CCCCCC", edgecolor="#222222", label="Measured"),
            Patch(facecolor="#CCCCCC", edgecolor="#222222", hatch="//", label="Extrapolated"),
        ]
        ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=7.6)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(bar_labels, fontsize=8.0)
        ax.set_ylabel("Wall-Clock Time (seconds, log scale)")
        ax.set_title("(c) Balance-Sheet Stress Runtime Comparison")

        fig.suptitle("Stage 3: Parameter-Conditioned FiLM-PINO & Solvency II Stress Test", fontsize=12.0, fontweight="bold")
        return _save_fig(fig, out_path)


def generate_all_figures(
    plot_data: Mapping[str, Any],
    out_dir: str | Path = "results/figures",
) -> list[Path]:
    """Generate all figures whose required data keys are present in ``plot_data``."""
    out_base = Path(out_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    fig1_req = (
        "fig1_w_slice",
        "fig1_a_slices",
        "fig1_fd_slices",
        "fig1_pinn_slices",
        "fig1_err_w",
        "fig1_err_a",
        "fig1_err_bps",
        "fig1_greek_w",
        "fig1_fd_delta",
        "fig1_pinn_delta",
        "fig1_fd_gamma",
        "fig1_pinn_gamma",
        "fig1_regime_w",
        "fig1_regime_a",
        "fig1_regime_map",
    )
    if _has_keys(plot_data, fig1_req):
        generated.append(plot_fig1_2d_verification(plot_data, out_base / "fig1_2d_verification.png"))

    fig2_req = (
        "fig2_4d_w",
        "fig2_4d_v_levels",
        "fig2_4d_pinn_v",
        "fig2_oos_4d_means",
        "fig2_oos_4d_se",
        "fig2_oos_5d_means",
        "fig2_oos_5d_se",
        "fig2_greek_w",
        "fig2_pinn_delta",
        "fig2_pinn_vega_v",
        "fig2_pinn_rho",
        "fig2_mc_w",
        "fig2_mc_delta",
        "fig2_mc_vega_v",
        "fig2_mc_rho",
        "fig2_5d_w",
        "fig2_5d_mu_levels",
        "fig2_5d_pinn_mu",
    )
    if _has_keys(plot_data, fig2_req):
        generated.append(plot_fig2_4d_5d_scaling(plot_data, out_base / "fig2_4d_5d_scaling.png"))

    fig3_req = (
        "fig3_2d_pnl_unhedged",
        "fig3_2d_pnl_fd_delta",
        "fig3_2d_pnl_pinn_delta",
        "fig3_4d_pnl_unhedged",
        "fig3_4d_pnl_pinn_delta",
        "fig3_4d_pnl_pinn_dvr",
    )
    if _has_keys(plot_data, fig3_req):
        generated.append(plot_fig3_hedging_pnl(plot_data, out_base / "fig3_hedging_pnl.png"))

    fig4_req = (
        "fig4_pino_dollars",
        "fig4_lsm_dollars",
        "fig4_unseen_err_bps",
        "fig4_s2_losses",
        "fig4_s2_base_nav",
        "fig4_s2_var_995",
        "fig4_time_pino_price_sec",
        "fig4_time_pino_greeks_sec",
        "fig4_time_nmc_sec",
    )
    if _has_keys(plot_data, fig4_req):
        generated.append(
            plot_fig4_pino_portfolio_solvency2(plot_data, out_base / "fig4_pino_portfolio_solvency2.png")
        )

    return generated


__all__ = [
    "OKABE_ITO",
    "plot_fig1_2d_verification",
    "plot_fig2_4d_5d_scaling",
    "plot_fig3_hedging_pnl",
    "plot_fig4_pino_portfolio_solvency2",
    "generate_all_figures",
]
