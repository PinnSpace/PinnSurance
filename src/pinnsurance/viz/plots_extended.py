"""Extended publication-grade matplotlib figures (Fig 5 - Fig 7) for PinnSurance upgrades.

Generates three multi-panel figures at 300 DPI using pure matplotlib and the
Okabe-Ito colorblind-safe palette consistent with ``pinnsurance.viz.plots``:
    - Fig 5: Certified primal-dual bounds, behavioral lapse spectrum & product ladder
    - Fig 6: Dynamic hedging efficiency frontier, misspecification stress & Ito waterfall
    - Fig 7: Solvency II 500M-valuation streaming convergence, 1-yr BOF & attribution
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from pinnsurance.viz.plots import OKABE_ITO, _PUBLICATION_RC, _save_fig


# ---------------------------------------------------------------------------
# Defensive Extraction Helpers
# ---------------------------------------------------------------------------
def _first_present(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _as_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return float(default)
    try:
        arr = np.asarray(val, dtype=np.float64)
        if arr.size == 0:
            return float(default)
        out = float(arr.reshape(-1)[0])
        return out if np.isfinite(out) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _draw_missing_panel(ax: matplotlib.axes.Axes, title: str, msg: str) -> None:
    ax.set_title(title)
    ax.text(
        0.5,
        0.5,
        msg,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9.0,
        color=OKABE_ITO["grey"],
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _extract_dual_entries(upgrades_metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    dual = upgrades_metrics.get("dual") or {}
    if not isinstance(dual, Mapping):
        return []
    container = dual.get("dimensions", dual.get("summary", dual))
    if not isinstance(container, Mapping):
        return []

    specs = [
        (("2d", "dim2", "2D"), "2D BS"),
        (("4d", "dim4", "4D"), "4D Heston+HW"),
        (("5d", "dim5", "5D"), "5D Mortality"),
    ]
    entries: list[dict[str, Any]] = []
    for keys, default_label in specs:
        raw = _first_present(container, keys)
        if not isinstance(raw, Mapping):
            continue
        lb_mean = _as_float(_first_present(raw, ("lb_mean", "oos_lb", "lb", "primal_mean", "oos_price")))
        lb_se = _as_float(_first_present(raw, ("lb_se", "oos_se", "primal_se", "oos_std_err")), 0.0)
        lb_low = _as_float(
            _first_present(raw, ("lb_95", "lb_ci_low", "oos_lb_95", "ci_low")),
            lb_mean - 1.96 * lb_se,
        )
        ub_mean = _as_float(_first_present(raw, ("ub_mean", "dual_ub", "ub", "upper_bound")))
        ub_se = _as_float(_first_present(raw, ("ub_se", "dual_se", "upper_se", "std_err")), 0.0)
        ub_high = _as_float(
            _first_present(raw, ("ub_95", "ub_ci_high", "dual_ub_95", "ci_high")),
            ub_mean + 1.96 * ub_se,
        )
        point = _as_float(
            _first_present(raw, ("point_estimate", "pinn_price", "primal_pinn")),
            0.5 * (lb_mean + ub_mean),
        )
        fd_oracle = _first_present(raw, ("fd_oracle", "fd_price", "oracle_price"))
        gap_bps = _as_float(
            _first_present(raw, ("gap_bps", "ci_gap_bps", "duality_gap_bps")),
            1e4 * max(ub_high - lb_low, 0.0),
        )
        entries.append(
            {
                "label": str(raw.get("label", default_label)),
                "lb_mean": lb_mean,
                "lb_se": lb_se,
                "lb_low": lb_low,
                "ub_mean": ub_mean,
                "ub_se": ub_se,
                "ub_high": ub_high,
                "point": point,
                "fd_oracle": _as_float(fd_oracle) if fd_oracle is not None else None,
                "gap_bps": gap_bps,
            }
        )
    return entries


def _extract_behavioral_entries(
    upgrades_metrics: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], float | None]:
    ext = upgrades_metrics.get("extensions") or {}
    beh = _first_present(
        ext if isinstance(ext, Mapping) else {},
        ("behavioral_lapse", "behavioral_spectrum", "lapse_spectrum"),
    )
    if beh is None:
        beh = _first_present(upgrades_metrics, ("behavioral_lapse", "behavioral_spectrum"))
    if not isinstance(beh, Mapping):
        return [], None

    strat_map = beh.get("policies", beh.get("strategies", beh.get("regimes", beh)))
    order = [
        ("static_guaranteed", "Static\nGuar."),
        ("naive_lapse", "Naive\nLapse"),
        ("behavioral_logit", "Behavioral\nLogit"),
        ("optimal_qvi", "Optimal\nQVI"),
    ]
    rows: list[dict[str, Any]] = []
    if isinstance(strat_map, Mapping):
        for key, label in order:
            item = strat_map.get(key)
            if isinstance(item, Mapping):
                rows.append(
                    {
                        "key": key,
                        "label": label,
                        "price": _as_float(_first_present(item, ("price", "mean", "value"))),
                        "se": _as_float(_first_present(item, ("std_err", "se")), 0.0),
                    }
                )
            elif isinstance(item, (int, float, np.floating)):
                rows.append({"key": key, "label": label, "price": float(item), "se": 0.0})
    elif isinstance(strat_map, list):
        by_key = {str(r.get("regime", r.get("strategy", r.get("name", "")))): r for r in strat_map if isinstance(r, Mapping)}
        for key, label in order:
            if key in by_key:
                item = by_key[key]
                rows.append(
                    {
                        "key": key,
                        "label": label,
                        "price": _as_float(_first_present(item, ("price", "mean", "value"))),
                        "se": _as_float(_first_present(item, ("std_err", "se")), 0.0),
                    }
                )

    charge_bps = _first_present(
        beh, ("cost_of_rationality_bps", "dynamic_lapse_risk_charge_bps", "lapse_risk_charge_bps")
    )
    if charge_bps is not None:
        charge_val = _as_float(charge_bps)
    elif len(rows) >= 2:
        price_by_k = {r["key"]: r["price"] for r in rows}
        if "optimal_qvi" in price_by_k and "static_guaranteed" in price_by_k:
            charge_val = 1e4 * (price_by_k["optimal_qvi"] - price_by_k["static_guaranteed"])
        else:
            charge_val = 1e4 * (rows[-1]["price"] - rows[0]["price"])
    else:
        charge_val = None
    return rows, charge_val


def _extract_product_ladder(
    upgrades_metrics: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], float | None]:
    ext = upgrades_metrics.get("extensions") or {}
    ladder = _first_present(
        ext if isinstance(ext, Mapping) else {},
        ("product_ladder", "gmwb_ratchet_glwb", "products"),
    )
    if ladder is None:
        ladder = _first_present(upgrades_metrics, ("product_ladder", "gmwb_ratchet_glwb"))
    if not isinstance(ladder, Mapping):
        return [], None

    prod_map = ladder.get("products", ladder)
    specs = [
        (("gmwb", "plain_gmwb", "Plain GMWB"), "Plain GMWB", "gmwb"),
        (("ratchet_gmwb", "annual_ratchet", "ratchet", "Annual Ratchet GMWB"), "Annual Ratchet\nGMWB", "ratchet"),
        (("glwb", "glwb_lifetime", "GLWB Lifetime"), "GLWB\nLifetime", "glwb"),
    ]
    rows: list[dict[str, Any]] = []
    if isinstance(prod_map, Mapping):
        for keys, label, canon in specs:
            raw = _first_present(prod_map, keys)
            if isinstance(raw, Mapping):
                rows.append(
                    {
                        "key": canon,
                        "label": label,
                        "price": _as_float(_first_present(raw, ("optimal_price", "price", "value", "inception_price"))),
                        "se": _as_float(_first_present(raw, ("std_err", "se")), 0.0),
                    }
                )
            elif isinstance(raw, (int, float, np.floating)):
                rows.append({"key": canon, "label": label, "price": float(raw), "se": 0.0})
    elif isinstance(prod_map, list):
        for item in prod_map:
            if not isinstance(item, Mapping):
                continue
            name = str(_first_present(item, ("name", "product", "label"), "Product"))
            rows.append(
                {
                    "key": name.lower(),
                    "label": name,
                    "price": _as_float(_first_present(item, ("optimal_price", "price", "value", "inception_price"))),
                    "se": _as_float(_first_present(item, ("std_err", "se")), 0.0),
                }
            )
    if not rows:
        for top_key, label, canon in (
            ("plain_price", "Plain GMWB", "gmwb"),
            ("ratchet_price", "Annual Ratchet\nGMWB", "ratchet"),
            ("glwb_optimal_price", "GLWB\nLifetime", "glwb"),
        ):
            if ladder.get(top_key) is not None:
                rows.append({"key": canon, "label": label, "price": _as_float(ladder[top_key]), "se": 0.0})

    ratchet_bps = _first_present(ladder, ("ratchet_option_value_bps", "ratchet_value_bps"))
    if ratchet_bps is not None:
        ratchet_val = _as_float(ratchet_bps)
    else:
        by_k = {r["key"]: r["price"] for r in rows}
        if "ratchet" in by_k and "gmwb" in by_k:
            ratchet_val = 1e4 * (by_k["ratchet"] - by_k["gmwb"])
        elif len(rows) >= 2:
            ratchet_val = 1e4 * (rows[1]["price"] - rows[0]["price"])
        else:
            ratchet_val = None
    return rows, ratchet_val


# ---------------------------------------------------------------------------
# Figure 5: Primal-Dual Certification, Behavioral Spectrum & Product Ladder
# ---------------------------------------------------------------------------
def plot_fig5_primal_dual_and_behavior(
    upgrades_metrics: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot 1x3 certified primal-dual intervals, behavioral lapse spectrum, and product ladder."""
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

        # (a) Certified Primal-Dual Price Intervals across 2D, 4D, 5D
        ax = axes[0]
        dual_entries = _extract_dual_entries(upgrades_metrics)
        if dual_entries:
            x = np.arange(len(dual_entries))
            all_vals: list[float] = []
            for idx, entry in enumerate(dual_entries):
                lo, hi = entry["lb_low"], entry["ub_high"]
                lb_m, ub_m, pt = entry["lb_mean"], entry["ub_mean"], entry["point"]
                all_vals.extend([lo, hi, lb_m, ub_m, pt])

                ax.vlines(idx, lo, hi, color=OKABE_ITO["blue"], lw=6.0, alpha=0.28, zorder=2)
                ax.plot([idx - 0.14, idx + 0.14], [lo, lo], color=OKABE_ITO["green"], lw=2.0, zorder=3)
                ax.plot([idx - 0.14, idx + 0.14], [hi, hi], color=OKABE_ITO["vermillion"], lw=2.0, zorder=3)
                ax.scatter(
                    [idx],
                    [lb_m],
                    marker="^",
                    s=54,
                    color=OKABE_ITO["green"],
                    edgecolor="#222222",
                    linewidth=0.6,
                    zorder=4,
                    label="OOS Lower Bound" if idx == 0 else None,
                )
                ax.scatter(
                    [idx],
                    [ub_m],
                    marker="v",
                    s=54,
                    color=OKABE_ITO["vermillion"],
                    edgecolor="#222222",
                    linewidth=0.6,
                    zorder=4,
                    label="Dual Upper Bound" if idx == 0 else None,
                )
                ax.scatter(
                    [idx],
                    [pt],
                    marker="D",
                    s=46,
                    color=OKABE_ITO["black"],
                    zorder=5,
                    label="PINN Point Est." if idx == 0 else None,
                )
                if entry["fd_oracle"] is not None:
                    fd_val = entry["fd_oracle"]
                    all_vals.append(fd_val)
                    ax.scatter(
                        [idx + 0.16],
                        [fd_val],
                        marker="*",
                        s=95,
                        color=OKABE_ITO["orange"],
                        edgecolor="#222222",
                        linewidth=0.5,
                        zorder=6,
                        label="2D FD Oracle",
                    )
                ax.text(
                    idx,
                    hi + 0.0015,
                    f"Gap: {entry['gap_bps']:.1f} bps",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="semibold",
                    color=OKABE_ITO["blue"],
                )

            span = max(max(all_vals) - min(all_vals), 0.015)
            ax.set_ylim(min(all_vals) - 0.22 * span, max(all_vals) + 0.35 * span)
            ax.set_xticks(x)
            ax.set_xticklabels([e["label"] for e in dual_entries])
            ax.set_xlim(-0.55, len(dual_entries) - 0.45)
            ax.set_ylabel(r"Normalized Price $V / A_0$")
            ax.set_title("(a) Certified Primal-Dual 95% Intervals")
            ax.legend(loc="lower right", frameon=True, fontsize=7.5)
        else:
            _draw_missing_panel(ax, "(a) Certified Primal-Dual 95% Intervals", "No dual bound data")

        # (b) Policyholder Behavioral Rationality Spectrum
        ax = axes[1]
        beh_rows, charge_bps = _extract_behavioral_entries(upgrades_metrics)
        if beh_rows:
            x = np.arange(len(beh_rows))
            prices = np.array([r["price"] for r in beh_rows], dtype=np.float64)
            ses = np.array([r["se"] for r in beh_rows], dtype=np.float64)
            cols = [OKABE_ITO["grey"], OKABE_ITO["orange"], OKABE_ITO["sky"], OKABE_ITO["blue"]]
            bars = ax.bar(
                x,
                prices,
                width=0.58,
                yerr=ses,
                capsize=4.0,
                color=cols[: len(beh_rows)],
                edgecolor="#222222",
                linewidth=0.7,
                zorder=3,
            )
            pad = max(float(np.max(ses)) * 1.3, 0.0008)
            for bar, p_val in zip(bars, prices):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + pad,
                    f"{p_val:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )
            lo_y = max(0.0, float(np.min(prices - ses)) - 0.015)
            hi_y = float(np.max(prices + ses)) + 0.018
            ax.set_ylim(lo_y, hi_y)
            ax.set_xticks(x)
            ax.set_xticklabels([r["label"] for r in beh_rows])
            ax.set_ylabel(r"OOS Value $V / A_0$ ($\pm 1$ SE)")
            ax.set_title("(b) Behavioral Rationality Spectrum (4D)")
            if charge_bps is not None:
                ax.text(
                    0.04,
                    0.95,
                    f"Dynamic Lapse Risk Charge:\n{charge_bps:+.1f} bps",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8.2,
                    fontweight="semibold",
                    color=OKABE_ITO["vermillion"],
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor=OKABE_ITO["vermillion"]),
                )
        else:
            _draw_missing_panel(ax, "(b) Behavioral Rationality Spectrum (4D)", "No behavioral lapse data")

        # (c) Actuarial Product Ladder
        ax = axes[2]
        ladder_rows, ratchet_bps = _extract_product_ladder(upgrades_metrics)
        if ladder_rows:
            x = np.arange(len(ladder_rows))
            prices = np.array([r["price"] for r in ladder_rows], dtype=np.float64)
            ses = np.array([r["se"] for r in ladder_rows], dtype=np.float64)
            cols = [OKABE_ITO["blue"], OKABE_ITO["green"], OKABE_ITO["purple"]]
            bars = ax.bar(
                x,
                prices,
                width=0.54,
                yerr=ses if np.any(ses > 0.0) else None,
                capsize=4.0,
                color=cols[: len(ladder_rows)],
                edgecolor="#222222",
                linewidth=0.7,
                zorder=3,
            )
            span = max(float(np.max(prices) - np.min(prices)), 0.02)
            for bar, p_val in zip(bars, prices):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.04 * span,
                    f"{p_val:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="semibold",
                )
            ax.set_ylim(max(0.0, float(np.min(prices)) - 0.35 * span), float(np.max(prices)) + 0.38 * span)
            ax.set_xticks(x)
            ax.set_xticklabels([r["label"] for r in ladder_rows])
            ax.set_ylabel(r"Inception Value $V / A_0$")
            ax.set_title("(c) Actuarial Product Ladder")
            if ratchet_bps is not None:
                ax.text(
                    0.04,
                    0.95,
                    f"Ratchet Option Value:\n{ratchet_bps:+.1f} bps",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8.2,
                    fontweight="semibold",
                    color=OKABE_ITO["green"],
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor=OKABE_ITO["green"]),
                )
        else:
            _draw_missing_panel(ax, "(c) Actuarial Product Ladder", "No product ladder data")

        fig.suptitle("Primal-Dual Certification, Behavioral Risk & Product Extensions", fontsize=12.0, fontweight="bold")
        return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 6: Hedging Frontier, Misspecification Stress & Ito Attribution
# ---------------------------------------------------------------------------
def _extract_frontier_points(
    hedging: Mapping[str, Any],
) -> tuple[dict[float, list[dict[str, float]]], dict[float, list[dict[str, float]]]]:
    raw = _first_present(hedging, ("frontier", "efficiency_frontier", "hedging_frontier"))
    dvr_by_tc: dict[float, list[dict[str, float]]] = {}
    delta_by_tc: dict[float, list[dict[str, float]]] = {}

    if isinstance(raw, Mapping):
        records = _first_present(raw, ("rows", "records", "points", "grid"))
        if isinstance(records, Mapping) and ("pinn_dvr" in records or "pinn_delta" in records):
            for rec in records.get("pinn_dvr", []):
                if not isinstance(rec, Mapping):
                    continue
                tc = _as_float(_first_present(rec, ("tc_bps", "tc", "transaction_cost_bps")), 0.0)
                freq = _as_float(_first_present(rec, ("substeps", "rebal_freq", "freq", "substeps_per_year")), 12.0)
                rmse = _as_float(_first_present(rec, ("rmse_bps", "dvr_rmse_bps", "std_bps")), 0.0)
                cum_tc = _as_float(_first_present(rec, ("mean_tc_bps", "cum_tc_bps", "tc_cost_bps", "total_tc_bps")), 0.0)
                dvr_by_tc.setdefault(tc, []).append({"freq": freq, "rmse_bps": rmse, "cum_tc_bps": cum_tc})
            for rec in records.get("pinn_delta", []):
                if not isinstance(rec, Mapping):
                    continue
                tc = _as_float(_first_present(rec, ("tc_bps", "tc", "transaction_cost_bps")), 0.0)
                freq = _as_float(_first_present(rec, ("substeps", "rebal_freq", "freq", "substeps_per_year")), 12.0)
                rmse = _as_float(_first_present(rec, ("rmse_bps", "std_bps")), 0.0)
                cum_tc = _as_float(_first_present(rec, ("mean_tc_bps", "cum_tc_bps", "tc_cost_bps", "total_tc_bps")), 0.0)
                delta_by_tc.setdefault(tc, []).append({"freq": freq, "rmse_bps": rmse, "cum_tc_bps": cum_tc})
            for grp in (dvr_by_tc, delta_by_tc):
                for tc in grp:
                    grp[tc].sort(key=lambda r: r["freq"])
            return dvr_by_tc, delta_by_tc
        if records is None and all(isinstance(v, Mapping) for v in raw.values()):
            # Possibly keyed by tc_bps string or "tc_0_freq_4"
            records = []
            for k, v in raw.items():
                rec = dict(v)
                if "tc_bps" not in rec:
                    try:
                        rec["tc_bps"] = float(str(k).replace("bps", "").strip())
                    except ValueError:
                        pass
                records.append(rec)
    elif isinstance(raw, list):
        records = raw
    else:
        return dvr_by_tc, delta_by_tc

    if not isinstance(records, list):
        return dvr_by_tc, delta_by_tc

    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        tc = _as_float(_first_present(rec, ("tc_bps", "tc", "transaction_cost_bps")), 0.0)
        freq = _as_float(_first_present(rec, ("rebal_freq", "freq", "substeps_per_year")), 12.0)

        # Nested strategy structure or flat keys
        dvr_src = rec.get("pinn_dvr", rec)
        if isinstance(dvr_src, Mapping) and ("rmse_bps" in dvr_src or "dvr_rmse_bps" in rec):
            rmse = _as_float(_first_present(dvr_src, ("rmse_bps", "dvr_rmse_bps", "std_bps")))
            cum_tc = _as_float(
                _first_present(dvr_src, ("cum_tc_bps", "tc_cost_bps", "mean_tc_bps", "dvr_cum_tc_bps", "total_tc_bps")),
                0.0,
            )
            dvr_by_tc.setdefault(tc, []).append({"freq": freq, "rmse_bps": rmse, "cum_tc_bps": cum_tc})

        delta_src = rec.get("pinn_delta")
        if isinstance(delta_src, Mapping) and "rmse_bps" in delta_src:
            d_rmse = _as_float(_first_present(delta_src, ("rmse_bps", "std_bps")))
            d_tc = _as_float(_first_present(delta_src, ("cum_tc_bps", "tc_cost_bps", "mean_tc_bps", "total_tc_bps")), 0.0)
            delta_by_tc.setdefault(tc, []).append({"freq": freq, "rmse_bps": d_rmse, "cum_tc_bps": d_tc})
        elif "delta_rmse_bps" in rec:
            d_rmse = _as_float(rec["delta_rmse_bps"])
            d_tc = _as_float(_first_present(rec, ("delta_cum_tc_bps", "cum_tc_bps")), 0.0)
            delta_by_tc.setdefault(tc, []).append({"freq": freq, "rmse_bps": d_rmse, "cum_tc_bps": d_tc})

    for grp in (dvr_by_tc, delta_by_tc):
        for tc in grp:
            grp[tc].sort(key=lambda r: r["freq"])
    return dvr_by_tc, delta_by_tc


def _extract_misspec_regimes(hedging: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = _first_present(hedging, ("misspecification", "stress_regimes", "misspec_stress"))
    if not isinstance(raw, Mapping) and not isinstance(raw, list):
        return []
    reg_container = raw.get("regimes", raw) if isinstance(raw, Mapping) else raw

    order = [
        ("base", "Base\nModel"),
        ("high_vol_of_vol", "High\nVol-of-Vol"),
        ("crash_correlation", "Crash\nCorr."),
        ("rate_volatility_shock", "Rate Vol\nShock"),
    ]
    rows: list[dict[str, Any]] = []
    if isinstance(reg_container, Mapping):
        for key, label in order:
            entry = reg_container.get(key)
            if not isinstance(entry, Mapping):
                continue
            strats = entry.get("strategies", entry)
            vals = {}
            for sk in ("separate_account", "pinn_delta", "pinn_dvr"):
                s_obj = strats.get(sk, {})
                if isinstance(s_obj, Mapping):
                    s_sum = s_obj.get("summary", s_obj)
                    vals[sk] = _as_float(_first_present(s_sum, ("std_bps", "rmse_bps")), 0.0)
                else:
                    vals[sk] = _as_float(s_obj, 0.0)
            rows.append({"key": key, "label": label, **vals})
    elif isinstance(reg_container, list):
        by_k = {str(r.get("regime", r.get("name", ""))): r for r in reg_container if isinstance(r, Mapping)}
        for key, label in order:
            if key not in by_k:
                continue
            entry = by_k[key]
            strats = entry.get("strategies", entry)
            vals = {}
            for sk in ("separate_account", "pinn_delta", "pinn_dvr"):
                s_obj = strats.get(sk, {})
                if isinstance(s_obj, Mapping):
                    s_sum = s_obj.get("summary", s_obj)
                    vals[sk] = _as_float(_first_present(s_sum, ("std_bps", "rmse_bps")), 0.0)
                else:
                    vals[sk] = _as_float(s_obj, 0.0)
            rows.append({"key": key, "label": label, **vals})
    return rows


def _ito_val(src: Mapping[str, Any], keys: Sequence[str], default: float = 0.0) -> float:
    val = _first_present(src, keys)
    if val is None:
        return float(default)
    if isinstance(val, Mapping):
        return _as_float(_first_present(val, ("mean_bps", "mean", "value")), default)
    return _as_float(val, default)


def _extract_ito_attribution(hedging: Mapping[str, Any]) -> list[tuple[str, float]]:
    raw = _first_present(hedging, ("pnl_attribution", "ito_attribution", "decompose", "decomposition"))
    if not isinstance(raw, Mapping):
        return []
    src = raw.get("components", raw.get("mean_bps", raw.get("components_bps", raw)))
    if not isinstance(src, Mapping):
        return []

    gamma_theta = _ito_val(
        src, ("discrete_gamma_theta", "gamma_theta_bps", "gamma_theta", "gamma_theta_mean_bps"), 0.0
    )
    vanna_volga = _ito_val(
        src,
        (
            "vanna_volga_higher_order",
            "vanna_volga_bps",
            "vanna_volga_higher_bps",
            "higher_order_bps",
            "vanna_volga",
            "residual_higher_bps",
        ),
        0.0,
    )
    anniv_jump = _ito_val(
        src, ("anniversary_jump", "anniversary_jump_bps", "anniv_jump_bps", "jump_bps"), 0.0
    )
    tc_cost = _ito_val(
        src, ("transaction_cost", "transaction_cost_bps", "tc_cost_bps", "tc_bps"), 0.0
    )
    total_default = gamma_theta + vanna_volga + anniv_jump + tc_cost
    total_net = _ito_val(
        src,
        ("total_pnl", "total_net_pnl_bps", "total_bps", "net_pnl_bps", "total_net_pnl"),
        total_default,
    )
    return [
        ("Gamma-\nTheta", gamma_theta),
        ("Vanna/Volga\n& Higher", vanna_volga),
        ("Anniv.\nJump", anniv_jump),
        ("Trans.\nCost", tc_cost),
        ("Total Net\nP&L", total_net),
    ]


def plot_fig6_hedging_frontier_and_attribution(
    upgrades_metrics: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot 1x3 hedging efficiency frontier, misspecification stress, and Ito attribution."""
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)
        hedging = upgrades_metrics.get("hedging") or {}

        # (a) Hedging Efficiency Frontier
        ax = axes[0]
        dvr_by_tc, delta_by_tc = _extract_frontier_points(hedging)
        if dvr_by_tc:
            tc_colors = [OKABE_ITO["blue"], OKABE_ITO["green"], OKABE_ITO["vermillion"], OKABE_ITO["purple"]]
            sorted_tcs = sorted(dvr_by_tc.keys())
            for i, tc in enumerate(sorted_tcs):
                col = tc_colors[i % len(tc_colors)]
                pts = dvr_by_tc[tc]
                xs = [p["cum_tc_bps"] for p in pts]
                ys = [p["rmse_bps"] for p in pts]
                ax.plot(
                    xs,
                    ys,
                    color=col,
                    lw=2.0,
                    marker="o",
                    markersize=5.5,
                    label=f"PINN DVR (TC={tc:g} bps)",
                    zorder=4,
                )
                if i == len(sorted_tcs) - 1 or tc > 0.0:
                    for p in pts:
                        ax.annotate(
                            f"{int(round(p['freq']))}/yr",
                            (p["cum_tc_bps"], p["rmse_bps"]),
                            textcoords="offset points",
                            xytext=(4, 4),
                            fontsize=7.3,
                            color=col,
                        )
                if tc in delta_by_tc:
                    dpts = delta_by_tc[tc]
                    ax.plot(
                        [p["cum_tc_bps"] for p in dpts],
                        [p["rmse_bps"] for p in dpts],
                        color=col,
                        lw=1.4,
                        linestyle="--",
                        marker="^",
                        markersize=4.8,
                        alpha=0.8,
                        label=f"PINN Delta (TC={tc:g} bps)",
                        zorder=3,
                    )
            ax.set_xlabel("Cumulative Transaction Cost (bps of A_0)")
            ax.set_ylabel("Hedging P&L RMSE (bps of A_0)")
            ax.set_title("(a) Hedging Efficiency Frontier")
            ax.legend(loc="upper right", frameon=True, fontsize=7.2)
        else:
            _draw_missing_panel(ax, "(a) Hedging Efficiency Frontier", "No frontier data")

        # (b) Model-Misspecification Stress Regimes
        ax = axes[1]
        reg_rows = _extract_misspec_regimes(hedging)
        if reg_rows:
            x = np.arange(len(reg_rows))
            w = 0.25
            strat_specs = [
                ("separate_account", "Separate Acct", OKABE_ITO["orange"]),
                ("pinn_delta", "PINN Delta", OKABE_ITO["sky"]),
                ("pinn_dvr", "PINN DVR", OKABE_ITO["blue"]),
            ]
            max_h = 1.0
            for j, (skey, slabel, col) in enumerate(strat_specs):
                vals = np.array([r.get(skey, 0.0) for r in reg_rows], dtype=np.float64)
                max_h = max(max_h, float(np.max(vals)))
                bars = ax.bar(
                    x + (j - 1) * w,
                    vals,
                    width=w * 0.92,
                    color=col,
                    edgecolor="#222222",
                    linewidth=0.6,
                    label=slabel,
                )
                for bar in bars:
                    h = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        h * 1.03 + 2.0,
                        f"{h:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.0,
                        rotation=90 if len(reg_rows) >= 4 else 0,
                    )
            ax.set_ylim(0.0, max_h * 1.28)
            ax.set_xticks(x)
            ax.set_xticklabels([r["label"] for r in reg_rows])
            ax.set_ylabel("Hedging P&L Std (bps)")
            ax.set_title("(b) Model-Misspecification Stress Regimes")
            ax.legend(loc="upper right", frameon=True, fontsize=7.5)
        else:
            _draw_missing_panel(ax, "(b) Model-Misspecification Stress Regimes", "No misspecification data")

        # (c) Residual Hedging P&L Ito Attribution Waterfall
        ax = axes[2]
        wf_items = _extract_ito_attribution(hedging)
        if wf_items:
            x = np.arange(len(wf_items))
            running = 0.0
            tops: list[float] = []
            bottoms: list[float] = []
            for idx, (lbl, val) in enumerate(wf_items):
                is_total = idx == len(wf_items) - 1
                if is_total:
                    bot = min(0.0, val)
                    h = abs(val)
                    col = OKABE_ITO["blue"]
                else:
                    nxt = running + val
                    bot = min(running, nxt)
                    h = abs(val)
                    col = OKABE_ITO["green"] if val >= 0.0 else OKABE_ITO["vermillion"]
                    ax.plot(
                        [idx + 0.28, idx + 1.0 - 0.28],
                        [nxt, nxt],
                        color="#666666",
                        linestyle=":",
                        linewidth=1.0,
                    )
                    running = nxt

                ax.bar(
                    idx,
                    max(h, 1e-6),
                    bottom=bot,
                    width=0.56,
                    color=col,
                    edgecolor="#222222",
                    linewidth=0.7,
                    zorder=3,
                )
                top_y = bot + h
                tops.append(top_y)
                bottoms.append(bot)
                y_txt = top_y if val >= 0.0 else bot
                va_txt = "bottom" if val >= 0.0 else "top"
                offset_y = 2.5 if val >= 0.0 else -2.5
                ax.annotate(
                    f"{val:+.1f}",
                    (idx, y_txt),
                    textcoords="offset points",
                    xytext=(0, offset_y),
                    ha="center",
                    va=va_txt,
                    fontsize=7.8,
                    fontweight="semibold",
                )
            ax.axhline(0.0, color=OKABE_ITO["black"], linewidth=0.9)
            lo_y = min(min(bottoms), 0.0)
            hi_y = max(max(tops), 0.0)
            span = max(hi_y - lo_y, 20.0)
            ax.set_ylim(lo_y - 0.18 * span, hi_y + 0.20 * span)
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for lbl, _ in wf_items], fontsize=8.0)
            ax.set_ylabel("Mean P&L Contribution (bps)")
            ax.set_title("(c) Residual P&L Ito Attribution Waterfall")
        else:
            _draw_missing_panel(ax, "(c) Residual P&L Ito Attribution Waterfall", "No attribution data")

        fig.suptitle("Dynamic Hedging Efficiency, Model Misspecification & Ito Attribution", fontsize=12.0, fontweight="bold")
        return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 7: Solvency II 500M-Valuation Deep Dive
# ---------------------------------------------------------------------------
def _extract_convergence_curve(s2: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    streaming = s2.get("streaming") or {}
    raw = _first_present(
        streaming if isinstance(streaming, Mapping) else {},
        ("convergence_curve", "convergence", "scr_convergence", "bootstrap_convergence"),
    )
    if raw is None:
        raw = _first_present(s2, ("convergence_curve", "convergence", "scr_convergence"))

    if isinstance(raw, list) and raw:
        n_arr = np.array([_as_float(_first_present(r, ("n_scenarios", "n", "scenarios"))) for r in raw], dtype=np.float64)
        var_arr = np.array([_as_float(_first_present(r, ("var_995", "scr_var_995", "scr"))) for r in raw], dtype=np.float64)
        se_arr = np.array([_as_float(_first_present(r, ("bootstrap_var_995_se", "bootstrap_se", "var_995_se", "se"))) for r in raw], dtype=np.float64)
        order = np.argsort(n_arr)
        return n_arr[order], var_arr[order], se_arr[order]
    if isinstance(raw, Mapping):
        n_arr = np.asarray(_first_present(raw, ("n_scenarios", "n"), []), dtype=np.float64)
        var_arr = np.asarray(_first_present(raw, ("var_995", "scr_var_995", "scr"), []), dtype=np.float64)
        se_arr = np.asarray(_first_present(raw, ("bootstrap_var_995_se", "bootstrap_se", "var_995_se", "se"), []), dtype=np.float64)
        if n_arr.size > 0 and n_arr.size == var_arr.size:
            if se_arr.size != n_arr.size:
                se_arr = np.zeros_like(n_arr)
            order = np.argsort(n_arr)
            return n_arr[order], var_arr[order], se_arr[order]
    return np.array([]), np.array([]), np.array([])


def _extract_risk_attribution(s2: Mapping[str, Any]) -> tuple[list[tuple[str, float]], float | None]:
    raw = _first_present(s2, ("attribution", "risk_attribution"))
    if not isinstance(raw, Mapping):
        return [], None
    merged: dict[str, Any] = {}
    for sub in (raw.get("standalone"), raw.get("factors"), raw):
        if isinstance(sub, Mapping):
            merged.update(sub)
    specs = [
        (("equity_only", "equity", "Equity"), "Equity"),
        (("vol_only", "vol", "volatility", "Vol"), "Vol"),
        (("rate_only", "rates", "interest_rate", "rate", "Rates"), "Rates"),
        (("mortality_longevity", "longevity", "mortality", "Longevity"), "Longevity"),
        (("sum_market_standalone_scr", "sum_market", "sum_standalone", "sum_standalone_scr", "sum_undiversified", "Sum Market"), "Sum\nStandalone"),
        (("combined_scr", "combined_diversified", "combined", "diversified", "Combined Diversified"), "Combined\nDiversified"),
    ]
    rows: list[tuple[str, float]] = []
    for keys, label in specs:
        val = _first_present(merged, keys)
        if isinstance(val, Mapping):
            val = _first_present(val, ("var_995", "scr", "value", "scr_usd"))
        if val is not None:
            rows.append((label, _as_float(val)))

    div_pct = _first_present(raw, ("diversification_benefit_pct", "div_benefit_pct"))
    if div_pct is not None:
        div_val = _as_float(div_pct)
    else:
        by_lbl = dict(rows)
        s_val = by_lbl.get("Sum\nStandalone")
        c_val = by_lbl.get("Combined\nDiversified")
        if s_val and c_val and abs(s_val) > 1e-12:
            div_val = 100.0 * (s_val - c_val) / s_val
        else:
            div_val = None
    return rows, div_val


def plot_fig7_solvency2_deep_dive(
    upgrades_metrics: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot 2x2 Solvency II streaming SCR convergence, 1-yr BOF comparison, attribution & cohort tail heatmap."""
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), constrained_layout=True)
        s2 = upgrades_metrics.get("solvency2") or {}

        # (a) 50,000-Scenario Streaming SCR Convergence
        ax = axes[0, 0]
        n_arr, var_arr, se_arr = _extract_convergence_curve(s2)
        if n_arr.size > 0:
            use_k = float(np.max(np.abs(var_arr))) >= 5e3
            scale = 1e-3 if use_k else 1.0
            unit = "USD thousands" if use_k else "USD"
            v_s = var_arr * scale
            se_s = se_arr * scale

            ax.plot(n_arr, v_s, color=OKABE_ITO["blue"], lw=2.2, marker="o", markersize=5.5, label="99.5% VaR SCR")
            if np.any(se_s > 0.0):
                ax.fill_between(n_arr, v_s - se_s, v_s + se_s, color=OKABE_ITO["sky"], alpha=0.28, label="Bootstrap +/- 1 SE")
                ax.errorbar(n_arr, v_s, yerr=se_s, fmt="none", ecolor=OKABE_ITO["blue"], capsize=3.5, lw=1.2)
                if se_s[0] > 0.0:
                    drop_pct = 100.0 * (1.0 - se_s[-1] / se_s[0])
                    suffix = "k" if use_k else ""
                    ax.text(
                        0.96,
                        0.94,
                        f"Bootstrap SE:\n{se_s[0]:.1f}{suffix} -> {se_s[-1]:.1f}{suffix} ({unit})\n({drop_pct:.0f}% reduction)",
                        transform=ax.transAxes,
                        ha="right",
                        va="top",
                        fontsize=8.0,
                        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor="#CCCCCC"),
                    )
            ax.set_xscale("log")
            ax.set_xlabel("Streaming Scenarios N (log scale)")
            ax.set_ylabel(f"99.5% VaR SCR ({unit})")
            ax.set_title("(a) Streaming SCR Convergence (99.5% VaR +/- Bootstrap SE)")
            ax.legend(loc="lower right", frameon=True, fontsize=8.0)
        else:
            _draw_missing_panel(ax, "(a) Streaming SCR Convergence", "No convergence data")

        # (b) Instantaneous t=0 Stress vs Full 1-Year Forward-Evolved BOF Loss Distributions
        ax = axes[0, 1]
        inst_losses = _first_present(
            upgrades_metrics,
            ("s2_inst_losses", "fig4_s2_losses"),
        )
        if inst_losses is None and isinstance(s2, Mapping):
            inst_losses = _first_present(s2, ("inst_losses", "s2_inst_losses"))
            if inst_losses is None and isinstance(s2.get("streaming"), Mapping):
                inst_losses = s2["streaming"].get("losses")

        fwd_losses = _first_present(upgrades_metrics, ("s2_1yr_losses", "s2_forward_1yr_losses"))
        if fwd_losses is None and isinstance(s2, Mapping):
            fwd_obj = _first_present(s2, ("forward_1yr", "one_year", "bof_1yr"))
            if isinstance(fwd_obj, Mapping):
                fwd_losses = _first_present(fwd_obj, ("losses", "bof_losses", "scenario_losses"))

        inst_arr = np.asarray(inst_losses, dtype=np.float64).reshape(-1) if inst_losses is not None else np.array([])
        fwd_arr = np.asarray(fwd_losses, dtype=np.float64).reshape(-1) if fwd_losses is not None else np.array([])

        series_list: list[tuple[str, np.ndarray, str, float | None]] = []
        if inst_arr.size > 0:
            stream_obj = s2.get("streaming") if isinstance(s2.get("streaming"), Mapping) else s2
            stream_scr = stream_obj.get("scr_metrics", stream_obj) if isinstance(stream_obj, Mapping) else s2
            inst_var = _as_float(
                _first_present(stream_scr if isinstance(stream_scr, Mapping) else {}, ("var_995",)),
                float(np.quantile(inst_arr, 0.995)),
            )
            series_list.append(("Instantaneous t=0", inst_arr, OKABE_ITO["sky"], inst_var))
        if fwd_arr.size > 0:
            fwd_obj = _first_present(s2, ("forward_1yr", "one_year", "bof_1yr"), {})
            fwd_scr = fwd_obj.get("scr_metrics", fwd_obj) if isinstance(fwd_obj, Mapping) else {}
            fwd_var = _as_float(
                _first_present(fwd_scr if isinstance(fwd_scr, Mapping) else {}, ("var_995", "bof_var_995")),
                float(np.quantile(fwd_arr, 0.995)),
            )
            series_list.append(("1-Yr Forward BOF", fwd_arr, OKABE_ITO["vermillion"], fwd_var))

        if series_list:
            combined_vals = np.concatenate([arr for _, arr, _, _ in series_list])
            use_k = float(np.max(np.abs(combined_vals))) >= 5e3
            scale = 1e-3 if use_k else 1.0
            unit = "USD thousands" if use_k else "USD"
            unit_short = "k USD" if use_k else "USD"

            lo_q, hi_q = np.quantile(combined_vals * scale, [0.002, 0.998])
            span = max(float(hi_q - lo_q), 1.0)
            bins = np.linspace(lo_q - 0.08 * span, hi_q + 0.08 * span, 48)
            for label, arr, col, var_v in series_list:
                arr_s = arr * scale
                ax.hist(
                    arr_s,
                    bins=bins,
                    density=True,
                    color=col,
                    alpha=0.35,
                    edgecolor=col,
                    linewidth=1.3,
                    histtype="stepfilled",
                    label=label,
                )
                if var_v is not None:
                    var_s = var_v * scale
                    ax.axvline(
                        var_s,
                        color=col,
                        linestyle="--",
                        linewidth=1.9,
                        label=f"{label} 99.5% VaR: {var_s:,.1f} {unit_short}",
                    )
            ax.axvline(0.0, color=OKABE_ITO["black"], linestyle=":", linewidth=1.0)
            ax.set_xlabel(f"Net Guarantee / BOF Loss ({unit})")
            ax.set_ylabel("Probability Density")
            ax.set_title("(b) Instantaneous t=0 vs 1-Yr Forward BOF Loss")
            ax.legend(loc="upper right", frameon=True, fontsize=7.5)
        else:
            _draw_missing_panel(ax, "(b) Instantaneous t=0 vs 1-Yr Forward BOF Loss", "No BOF loss arrays")

        # (c) Solvency II Risk-Factor Attribution
        ax = axes[1, 0]
        attr_rows, div_pct = _extract_risk_attribution(s2)
        if attr_rows:
            labels = [lbl for lbl, _ in attr_rows]
            vals = np.array([v for _, v in attr_rows], dtype=np.float64)
            use_k = float(np.max(np.abs(vals))) >= 5e3
            scale = 1e-3 if use_k else 1.0
            unit = "USD thousands" if use_k else "USD"
            vals_s = vals * scale

            cols = [
                OKABE_ITO["blue"],
                OKABE_ITO["green"],
                OKABE_ITO["orange"],
                OKABE_ITO["purple"],
                OKABE_ITO["grey"],
                OKABE_ITO["vermillion"],
            ]
            x = np.arange(len(labels))
            bars = ax.bar(
                x,
                vals_s,
                width=0.58,
                color=cols[: len(labels)],
                edgecolor="#222222",
                linewidth=0.7,
            )
            max_v = max(float(np.max(vals_s)), 1.0)
            for bar, v_s in zip(bars, vals_s):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max(v_s, 0.0) + 0.025 * max_v,
                    f"{v_s:,.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="semibold",
                )
            ax.set_ylim(0.0, max_v * 1.24)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8.0)
            ax.set_ylabel(f"99.5% VaR SCR ({unit})")
            ax.set_title("(c) Solvency II Risk-Factor Attribution")
            if div_pct is not None:
                ax.text(
                    0.04,
                    0.94,
                    f"Diversification Benefit:\n{div_pct:.1f}%",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8.3,
                    fontweight="semibold",
                    color=OKABE_ITO["green"],
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor=OKABE_ITO["green"]),
                )
        else:
            _draw_missing_panel(ax, "(c) Solvency II Risk-Factor Attribution", "No attribution data")

        # (d) Cohort Tail Risk Heatmap
        ax = axes[1, 1]
        cohort = _first_present(s2, ("cohort_tail_risk", "cohort_heatmap"))
        if cohort is None and isinstance(s2.get("attribution"), Mapping):
            cohort = _first_present(s2["attribution"], ("cohort_heatmap", "cohort_tail_risk"))
        if cohort is None and isinstance(s2.get("forward_1yr"), Mapping):
            cohort = s2["forward_1yr"].get("cohort_tail_risk")
        if cohort is None and isinstance(s2.get("streaming"), Mapping):
            cohort = s2["streaming"].get("cohort_tail_risk")

        mat_raw = _first_present(cohort, ("mean_tail_loss_per_dollar", "matrix", "values", "tail_loss_matrix")) if isinstance(cohort, Mapping) else None
        if isinstance(cohort, Mapping) and mat_raw is not None:
            mat = np.asarray(mat_raw, dtype=np.float64)
            if "mean_tail_loss_per_dollar" in cohort and cohort["mean_tail_loss_per_dollar"] is not None:
                mat = mat * 100.0  # convert per-$1 notional to USD per $100 policy
            age_edges = cohort.get("age_edges")
            g_edges = cohort.get("g_edges")
            age_labels = cohort.get("age_labels")
            g_labels = cohort.get("g_labels")

            if age_labels is None:
                if age_edges is not None and len(age_edges) == mat.shape[0] + 1:
                    age_labels = [f"{age_edges[i]:.0f}-{age_edges[i+1]:.0f}" for i in range(mat.shape[0])]
                else:
                    age_labels = [f"Age {i+1}" for i in range(mat.shape[0])]
            if g_labels is None:
                if g_edges is not None and len(g_edges) == mat.shape[1] + 1:
                    g_labels = [f"{100*g_edges[j]:.1f}-{100*g_edges[j+1]:.1f}%" for j in range(mat.shape[1])]
                else:
                    g_labels = [f"g {j+1}" for j in range(mat.shape[1])]

            ax.grid(False)
            im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", origin="lower")
            cbar = fig.colorbar(im, ax=ax, pad=0.02)
            cbar.set_label("Worst-1% Mean Loss per Policy (USD)")

            vmin = float(np.nanmin(mat))
            vmax = float(np.nanmax(mat))
            thresh = vmin + 0.58 * max(vmax - vmin, 1e-12)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    val = mat[i, j]
                    txt_col = "white" if val >= thresh else "#111111"
                    ax.text(
                        j,
                        i,
                        f"{val:.1f}",
                        ha="center",
                        va="center",
                        fontsize=8.2,
                        fontweight="semibold",
                        color=txt_col,
                    )

            ax.set_xticks(np.arange(len(g_labels)))
            ax.set_xticklabels(g_labels, rotation=18, ha="right", fontsize=8.0)
            ax.set_yticks(np.arange(len(age_labels)))
            ax.set_yticklabels(age_labels, fontsize=8.0)
            ax.set_xlabel("Guaranteed Withdrawal Rate Cohort")
            ax.set_ylabel("Entry Age Cohort (years)")
            ax.set_title("(d) Cohort Tail Risk (Worst-1% Mean Loss, USD)")
        else:
            _draw_missing_panel(ax, "(d) Cohort Tail Risk (Worst-1% Mean Loss, USD)", "No cohort tail matrix")

        fig.suptitle("Solvency II 500M-Valuation Stress, 1-Yr Forward BOF & Risk Attribution", fontsize=12.0, fontweight="bold")
        return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def generate_extended_figures(
    upgrades_metrics: Mapping[str, Any],
    figures_dir: str | Path = "results/figures",
) -> list[Path]:
    """Generate whichever of fig5, fig6, fig7 have matching keys in ``upgrades_metrics``."""
    out_base = Path(figures_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    has_dual = bool(upgrades_metrics.get("dual"))
    has_ext = bool(upgrades_metrics.get("extensions")) or bool(
        upgrades_metrics.get("behavioral_lapse") or upgrades_metrics.get("product_ladder")
    )
    if has_dual and has_ext:
        generated.append(
            plot_fig5_primal_dual_and_behavior(upgrades_metrics, out_base / "fig5_primal_dual_and_behavior.png")
        )

    hedging = upgrades_metrics.get("hedging")
    if isinstance(hedging, Mapping) and hedging:
        generated.append(
            plot_fig6_hedging_frontier_and_attribution(
                upgrades_metrics, out_base / "fig6_hedging_frontier_and_attribution.png"
            )
        )

    s2 = upgrades_metrics.get("solvency2")
    if isinstance(s2, Mapping) and s2:
        generated.append(
            plot_fig7_solvency2_deep_dive(upgrades_metrics, out_base / "fig7_solvency2_deep_dive.png")
        )

    return generated


__all__ = [
    "plot_fig5_primal_dual_and_behavior",
    "plot_fig6_hedging_frontier_and_attribution",
    "plot_fig7_solvency2_deep_dive",
    "generate_extended_figures",
]
