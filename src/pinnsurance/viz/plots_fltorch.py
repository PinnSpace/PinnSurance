"""Publication-grade Figure 8 for fltorch Levenberg-Marquardt upgrades.

Generates a 2x2 summary figure at 300 DPI using pure matplotlib and the
Okabe-Ito colorblind-safe palette from ``pinnsurance.viz.plots``:
    - (a) 2D Exact FD Verification (Adam vs fltorch FP64 LM)
    - (b) PDE Residual Reduction across 2D / 4D / 5D (log scale)
    - (c) FiLM-PINO v2 vs v3 Unseen Error (paired verdict) + Dual Gap
    - (d) 4D Heston + Hull-White Annual Ratchet GMWB Pricing Curves

The QVI-PINN panels use FP64 throughout. FiLM-PINO v3 uses FP32 residuals with an FP64
LM solve. The paired PINO v2/v3 statistics defined here are shared with the benchmark
runner and the dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from pinnsurance.viz.plots import OKABE_ITO, _PUBLICATION_RC, _save_fig


# ---------------------------------------------------------------------------
# Defensive Extraction & Annotation Helpers
# ---------------------------------------------------------------------------
def _first_present(mapping: Mapping[str, Any] | None, keys: Sequence[str], default: Any = None) -> Any:
    if not isinstance(mapping, Mapping):
        return default
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _as_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        arr = np.asarray(val, dtype=np.float64)
        if arr.size == 0:
            return None
        out = float(arr.reshape(-1)[0])
        return out if np.isfinite(out) else None
    except (TypeError, ValueError):
        return None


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


def _fmt_bps(val: float) -> str:
    return f"{val:.2f}" if abs(val) < 10.0 else f"{val:.1f}"


def _annotate_bars(
    ax: matplotlib.axes.Axes,
    bars: matplotlib.container.BarContainer,
    values: Sequence[float | None],
    formatter: Callable[[float], str],
    offset: float,
    fontsize: float = 7.4,
) -> None:
    for bar, val in zip(bars, values):
        if val is None or not np.isfinite(val):
            continue
        x_pos = bar.get_x() + bar.get_width() / 2.0
        if val >= 0.0:
            ax.text(
                x_pos,
                val + offset,
                formatter(val),
                ha="center",
                va="bottom",
                fontsize=fontsize,
                fontweight="semibold",
            )
        else:
            ax.text(
                x_pos,
                val - offset,
                formatter(val),
                ha="center",
                va="top",
                fontsize=fontsize,
                fontweight="semibold",
            )


# ---------------------------------------------------------------------------
# FiLM-PINO v2 / v3 Paired Statistics (shared with the runner and dashboard)
# ---------------------------------------------------------------------------
_PAIR_KEYS: tuple[str, ...] = ("alpha", "g", "kappa", "x0", "rho_sv")


def _mapping_or_empty(val: Any) -> Mapping[str, Any]:
    return val if isinstance(val, Mapping) else {}


def _signed_err_bps(row: Any) -> float | None:
    """Signed unseen error ``1e4 * (pino - lsm)`` for one policy row."""
    if not isinstance(row, Mapping):
        return None
    pino = _as_float(row.get("pino_norm"))
    lsm = _as_float(row.get("lsm_norm"))
    if pino is not None and lsm is not None:
        return 1e4 * (pino - lsm)
    return _as_float(row.get("signed_err_bps"))


def pino_unseen_error_stats(rows: Any) -> dict[str, Any]:
    """Error statistics over ``unseen_policies`` rows; empty when no signed errors exist.

    ``n_below_lsm_2se`` counts policies priced more than two standard errors below the LSM
    lower bound, which the true price cannot plausibly be.
    """
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return {}
    errs = [e for e in (_signed_err_bps(r) for r in rows) if e is not None]
    if not errs:
        return {}
    signed = np.asarray(errs, dtype=np.float64)
    out: dict[str, Any] = {
        "n_unseen": int(signed.size),
        "median_err_bps": float(np.median(np.abs(signed))),
        "mean_err_bps": float(np.mean(np.abs(signed))),
        "mean_signed_err_bps": float(np.mean(signed)),
        "max_err_bps": float(np.max(np.abs(signed))),
        "rmse_bps": float(np.sqrt(np.mean(signed**2))),
        "signed_std_bps": float(np.std(signed, ddof=1)) if signed.size >= 2 else 0.0,
    }
    triples = [
        tuple(_as_float(r.get(k)) for k in ("pino_norm", "lsm_norm", "lsm_se_norm"))
        for r in rows
        if isinstance(r, Mapping)
    ]
    usable = [t for t in triples if None not in t]
    if usable:
        out["n_below_lsm_2se"] = int(sum(p < l - 2.0 * se for p, l, se in usable))
    return out


def _same_contract(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> bool:
    for key in _PAIR_KEYS:
        a, b = _as_float(row_a.get(key)), _as_float(row_b.get(key))
        if a is not None and b is not None and not np.isclose(a, b, rtol=1e-9, atol=1e-12):
            return False
    return True


def _paired_pino_comparison(
    v3_rows: Any,
    v2_rows: Any,
    train_time_ratio: float | None,
) -> dict[str, Any]:
    """Paired change in absolute error over contracts that both versions priced."""
    v2_by_idx = {
        r.get("policy_idx", i): r for i, r in enumerate(v2_rows or []) if isinstance(r, Mapping)
    }
    diffs: list[float] = []
    for i, row in enumerate(v3_rows or []):
        if not isinstance(row, Mapping):
            continue
        other = v2_by_idx.get(row.get("policy_idx", i))
        if other is None or not _same_contract(row, other):
            continue
        e3, e2 = _signed_err_bps(row), _signed_err_bps(other)
        if e3 is not None and e2 is not None:
            diffs.append(abs(e3) - abs(e2))
    n = len(diffs)
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "n_pairs": n,
        "paired_abs_diff_mean_bps": float(np.mean(arr)) if n else None,
        "paired_abs_diff_se_bps": float(np.std(arr, ddof=1) / np.sqrt(n)) if n >= 2 else None,
        "n_v3_wins": int(np.sum(arr < 0.0)),
        "train_time_ratio": train_time_ratio,
    }


def enrich_pino_v3_metrics(
    fltorch_metrics: Mapping[str, Any] | None,
    base_metrics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return a copy of ``fltorch_metrics`` with v2/v3 error statistics and their pairing.

    v2 comes from ``base_metrics["stage3"]``. Without its per-policy rows, any previously
    stored ``v2_ref`` and ``paired_comparison`` values are kept. Inputs are not modified.
    """
    out = dict(_mapping_or_empty(fltorch_metrics))
    pino = _mapping_or_empty(out.get("pino_v3"))
    if not pino:
        return out
    stage3 = _mapping_or_empty(_mapping_or_empty(base_metrics).get("stage3"))
    v3_hist = _mapping_or_empty(pino.get("pino_history"))
    v2_hist = _mapping_or_empty(stage3.get("pino_history"))
    v3_rows, v2_rows = pino.get("unseen_policies"), stage3.get("unseen_policies")

    new_pino = dict(pino)
    v3_sum = {**_mapping_or_empty(pino.get("unseen_summary")), **pino_unseen_error_stats(v3_rows)}
    v2_sum = {**_mapping_or_empty(pino.get("v2_ref"))}
    if not v2_sum:
        v2_sum.update(_mapping_or_empty(stage3.get("unseen_summary")))
    v2_sum.update(pino_unseen_error_stats(v2_rows))
    for summ, hist in ((v3_sum, v3_hist), (v2_sum, v2_hist)):
        pde = _as_float(hist.get("mean_pde_rmse"))
        if summ and pde is not None:
            summ["mean_pde_rmse"] = pde
    if v3_sum:
        new_pino["unseen_summary"] = v3_sum
    if v2_sum:
        new_pino["v2_ref"] = v2_sum

    v3_sec = _as_float(v3_hist.get("total_elapsed_sec"))
    v2_sec = _as_float(v2_hist.get("total_elapsed_sec"))
    if v2_sec is None:
        v2_sec = _as_float(pino.get("v2_train_elapsed_sec"))
    ratio = v3_sec / v2_sec if v3_sec is not None and v2_sec else None
    paired = _paired_pino_comparison(v3_rows, v2_rows, ratio)
    if paired["n_pairs"] > 0 or not isinstance(pino.get("paired_comparison"), Mapping):
        new_pino["paired_comparison"] = paired
    out["pino_v3"] = new_pino
    return out


def pino_comparison_blocks(metrics: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prefer checkpoint repricings without modifying historical stage results."""
    v3 = dict(_mapping_or_empty(metrics.get("pino_v3")))
    v4 = dict(_mapping_or_empty(metrics.get("pino_v4")))
    if v4:
        v4["unseen_summary"] = {
            **_mapping_or_empty(v4.get("unseen_summary")),
            **pino_unseen_error_stats(v4.get("unseen_policies")),
        }
        if v4.get("v2_ref"):
            v3["v2_ref"] = v4["v2_ref"]
        if v4.get("v3_ref"):
            v3["unseen_summary"] = v4["v3_ref"]
        if v4.get("v3_vs_v2"):
            v3["paired_comparison"] = v4["v3_vs_v2"]
    return v3, v4


def format_pino_v4_verdict(paired: Mapping[str, Any] | None) -> str:
    """Summarize paired absolute errors relative to the same v2 reference."""
    verdict = _pino_v3_verdict(paired)
    if verdict is None:
        return "PINO v4 vs v2 has insufficient paired data for an accuracy claim."
    assert isinstance(paired, Mapping)
    n = int(paired["n_pairs"])
    wins = paired.get("n_v4_wins", paired.get("n_v3_wins"))
    rate = f" · wins {wins}/{n} ({wins / n:.0%})" if wins is not None else ""
    return (
        f"PINO v4 is {verdict}. "
        f"Δ|error| vs v2 = {paired['paired_abs_diff_mean_bps']:+.1f} ± "
        f"{paired['paired_abs_diff_se_bps']:.1f} bps (SE){rate}"
    )


def _pino_v3_verdict(paired: Mapping[str, Any] | None) -> str | None:
    """Verdict phrase from a two-standard-error rule, or ``None`` without paired data."""
    paired = _mapping_or_empty(paired)
    mean = _as_float(paired.get("paired_abs_diff_mean_bps"))
    se = _as_float(paired.get("paired_abs_diff_se_bps"))
    n = int(_as_float(paired.get("n_pairs")) or 0)
    if mean is None or se is None or n < 2:
        return None
    if n < 5:
        return "not separable from v2 with so few contracts"
    if abs(mean) <= 2.0 * se:
        return "statistically indistinguishable from v2"
    return "more accurate than v2" if mean < 0.0 else "less accurate than v2"


def format_pino_v3_verdict(paired: Mapping[str, Any] | None) -> str:
    """One-sentence v3-vs-v2 conclusion computed from ``paired_comparison``."""
    verdict = _pino_v3_verdict(paired)
    if verdict is None:
        return "No paired v2/v3 comparison is available, so no accuracy claim is made for FiLM-PINO v3."
    assert isinstance(paired, Mapping)
    n = int(paired["n_pairs"])
    text = (
        f"FiLM-PINO v3 is {verdict} overall: the paired change in absolute error is "
        f"{float(paired['paired_abs_diff_mean_bps']):+.1f} ± {float(paired['paired_abs_diff_se_bps']):.1f} bps "
        f"(mean ± SE), and v3 is closer to LSM on {int(paired.get('n_v3_wins') or 0)} of {n} contracts"
    )
    ratio = _as_float(paired.get("train_time_ratio"))
    return text + (f", at {ratio:.2f}x the training time." if ratio is not None else ".")


# ---------------------------------------------------------------------------
# Dual Certificates (shared with the dashboard)
# ---------------------------------------------------------------------------
def format_dual_method(method: Any) -> str:
    """Display name for a dual bound's ``method_used``; empty when unrecorded."""
    text = str(method or "").strip()
    known = {"ito": "Ito", "nested_mc": "Nested MC", "nested": "Nested MC", "unknown": ""}
    return known.get(text.lower().replace("-", "_").replace(" ", "_"), text)


def primal_dual_interval(raw: Any, primal: Any = None) -> dict[str, Any]:
    """Normalize one primal-dual record; empty when it has no upper bound or gap.

    ``primal`` is an out-of-sample block (``price``, ``std_err``) used when the record has
    no lower bound. ``gap_bps`` is the 95% width ``ub_95 - lb_95``. A stored ``gap_bps``
    is only a fallback because some producers store the gap between the means there. The
    width is signed, so crossed bounds stay visible.
    """
    raw, primal = _mapping_or_empty(raw), _mapping_or_empty(primal)
    ci = raw.get("ci95_interval")
    lo, hi = ci if isinstance(ci, Sequence) and not isinstance(ci, str) and len(ci) == 2 else (None, None)

    ub_mean = _as_float(_first_present(raw, ("ub_mean", "upper_bound", "dual_ub", "ub")))
    ub_se = _as_float(_first_present(raw, ("ub_se", "upper_se", "dual_se", "std_err")))
    ub_95 = _as_float(_first_present(raw, ("ub_95", "ci95_high", "ub_ci_high"), hi))
    if ub_95 is None and ub_mean is not None and ub_se is not None:
        ub_95 = ub_mean + 1.96 * ub_se

    lb_mean = _as_float(_first_present(raw, ("lb_mean", "lower_bound", "oos_lb", "lb")))
    lb_se = _as_float(_first_present(raw, ("lb_se", "lower_se", "oos_se")))
    lb_95 = _as_float(_first_present(raw, ("lb_95", "lb_ci_low"), lo))
    if lb_mean is None and lb_95 is None:
        lb_mean = _as_float(primal.get("price"))
        lb_se = _as_float(_first_present(primal, ("std_err", "se")))
    if lb_95 is None and lb_mean is not None and lb_se is not None:
        lb_95 = lb_mean - 1.96 * lb_se

    if ub_95 is not None and lb_95 is not None:
        gap = 1e4 * (ub_95 - lb_95)
    else:
        gap = _as_float(_first_present(raw, ("ci95_gap_bps", "ci_gap_bps", "gap_bps")))
    if gap is None and ub_mean is None and ub_95 is None:
        return {}
    return {
        "lb_mean": lb_mean, "lb_se": lb_se, "lb_95": lb_95,
        "ub_mean": ub_mean, "ub_se": ub_se, "ub_95": ub_95, "gap_bps": gap,
        "method": format_dual_method(_first_present(raw, ("method_used", "dual_method_used"))),
        "seed": raw.get("seed"),
    }


def ratchet_dual_interval(r4d: Any) -> dict[str, Any]:
    """4D ratchet dual interval, using the ratchet's own-policy OOS price as lower bound."""
    r4d = _mapping_or_empty(r4d)
    primal = _first_present(r4d, ("fl_4d_ratchet_oos", "fl_4d_fd_policy_oos"))
    return primal_dual_interval(r4d.get("fl_4d_ratchet_dual"), primal)


# ---------------------------------------------------------------------------
# Panel (a): 2D Exact FD Verification
# ---------------------------------------------------------------------------
def _extract_2d_fd_metrics(raw: Mapping[str, Any] | None) -> list[float | None] | None:
    if not isinstance(raw, Mapping):
        return None
    inception = _as_float(
        _first_present(raw, ("pinn_vs_fd_bps", "inception_err_bps", "inception_vs_fd_bps", "abs_err_bps"))
    )
    if inception is None:
        pinn_p = _as_float(_first_present(raw, ("pinn_price", "price")))
        fd_p = _as_float(_first_present(raw, ("fd_price", "fd_2d_price")))
        if pinn_p is not None and fd_p is not None:
            inception = 1e4 * abs(pinn_p - fd_p)

    median = _as_float(_first_present(raw, ("surface_err_median_bps", "surface_median_bps", "median_err_bps")))
    max_err = _as_float(_first_present(raw, ("surface_err_max_bps", "surface_max_bps", "max_err_bps")))
    vals = [inception, median, max_err]
    return vals if any(v is not None for v in vals) else None


def _plot_panel_a_2d_fd(
    ax: matplotlib.axes.Axes,
    fltorch_metrics: Mapping[str, Any],
    base_metrics: Mapping[str, Any],
) -> None:
    title = "(a) 2D Exact FD Verification (Adam vs fltorch FP64 LM)"
    adam_ref = fltorch_metrics.get("adam_ref") if isinstance(fltorch_metrics.get("adam_ref"), Mapping) else {}
    adam_vals = _extract_2d_fd_metrics(base_metrics.get("stage1") if isinstance(base_metrics.get("stage1"), Mapping) else None)
    if adam_vals is None:
        adam_vals = _extract_2d_fd_metrics(adam_ref.get("2d") if isinstance(adam_ref, Mapping) else None)
    else:
        fallback_adam = _extract_2d_fd_metrics(adam_ref.get("2d") if isinstance(adam_ref, Mapping) else None)
        if fallback_adam is not None:
            adam_vals = [a if a is not None else b for a, b in zip(adam_vals, fallback_adam)]

    fl_vals = _extract_2d_fd_metrics(
        fltorch_metrics.get("pinn2d") if isinstance(fltorch_metrics.get("pinn2d"), Mapping) else None
    )

    series: list[tuple[str, str, list[float | None]]] = []
    if adam_vals is not None:
        series.append(("BackwardQVIPINN (Adam)", OKABE_ITO["orange"], adam_vals))
    if fl_vals is not None:
        series.append(("FLBackwardQVIPINN (fltorch LM)", OKABE_ITO["blue"], fl_vals))

    if not series:
        _draw_missing_panel(ax, title, "No 2D FD verification data")
        return

    categories = ["Inception Err", "Surface Median", "Surface Max"]
    x = np.arange(len(categories), dtype=np.float64)
    n_s = len(series)
    width = 0.34 if n_s == 2 else 0.46
    all_pos = [v for _, _, vals in series for v in vals if v is not None]
    max_v = max(max(all_pos), 1.0)
    offset = 0.022 * max_v

    for idx, (label, color, vals) in enumerate(series):
        shift = (idx - 0.5 * (n_s - 1)) * width
        heights = [v if v is not None else 0.0 for v in vals]
        bars = ax.bar(
            x + shift,
            heights,
            width=width * 0.92,
            color=color,
            edgecolor="#222222",
            linewidth=0.7,
            label=label,
        )
        _annotate_bars(ax, bars, vals, _fmt_bps, offset)

    ax.set_ylim(0.0, max_v * 1.26)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Error vs Exact 2D FD (bps)")
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)


# ---------------------------------------------------------------------------
# Panel (b): PDE Residual Reduction (Log Scale)
# ---------------------------------------------------------------------------
def _extract_pde_rmse(raw: Mapping[str, Any] | None) -> float | None:
    if not isinstance(raw, Mapping):
        return None
    val = _as_float(_first_present(raw, ("mean_pde_rmse", "pde_rmse", "max_pde_rmse")))
    if val is not None:
        return val
    for sub_key in ("pinn_history", "history", "metrics"):
        sub = raw.get(sub_key)
        if isinstance(sub, Mapping):
            val = _as_float(_first_present(sub, ("mean_pde_rmse", "pde_rmse", "max_pde_rmse")))
            if val is not None:
                return val
    return None


def _plot_panel_b_pde_residuals(
    ax: matplotlib.axes.Axes,
    fltorch_metrics: Mapping[str, Any],
    base_metrics: Mapping[str, Any],
) -> None:
    title = "(b) PDE Residual Reduction (2D / 4D / 5D, Log Scale)"
    adam_ref = fltorch_metrics.get("adam_ref") if isinstance(fltorch_metrics.get("adam_ref"), Mapping) else {}
    specs = [
        ("2D BS", "stage1", "2d", "pinn2d"),
        ("4D Heston+HW", "stage2a", "4d", "pinn4d"),
        ("5D Mortality", "stage2b", "5d", "pinn5d"),
    ]

    rows: list[tuple[str, float | None, float | None]] = []
    for label, stage_key, ref_key, fl_key in specs:
        adam_val = _extract_pde_rmse(base_metrics.get(stage_key) if isinstance(base_metrics.get(stage_key), Mapping) else None)
        if adam_val is None and isinstance(adam_ref, Mapping):
            adam_val = _extract_pde_rmse(adam_ref.get(ref_key) if isinstance(adam_ref.get(ref_key), Mapping) else None)
        fl_val = _extract_pde_rmse(fltorch_metrics.get(fl_key) if isinstance(fltorch_metrics.get(fl_key), Mapping) else None)
        if (adam_val is not None and adam_val > 0.0) or (fl_val is not None and fl_val > 0.0):
            rows.append((label, adam_val, fl_val))

    if not rows:
        _draw_missing_panel(ax, title, "No PDE residual RMSE data")
        return

    x = np.arange(len(rows), dtype=np.float64)
    width = 0.34
    adam_vals = [r[1] if (r[1] is not None and r[1] > 0.0) else np.nan for r in rows]
    fl_vals = [r[2] if (r[2] is not None and r[2] > 0.0) else np.nan for r in rows]

    # Work in axis-height fractions of the log range so that the value labels, the ratio
    # badges and the legend stay separate whatever the number of decades: bars end at 0.68,
    # badges span about 0.74 to 0.81, and the legend starts above 0.84.
    pos_vals = [v for v in (adam_vals + fl_vals) if np.isfinite(v) and v > 0.0]
    y_lo = min(pos_vals) * 0.3
    decades = float(np.log10(max(pos_vals) / y_lo)) / 0.68
    label_gap, badge_gap = 10.0 ** (0.010 * decades), 10.0 ** (0.068 * decades)

    has_adam = any(np.isfinite(v) for v in adam_vals)
    has_fl = any(np.isfinite(v) for v in fl_vals)

    if has_adam:
        a_plot = [v if np.isfinite(v) else 0.0 for v in adam_vals]
        shift_a = -width / 2.0 if has_fl else 0.0
        bars_a = ax.bar(
            x + shift_a,
            a_plot,
            width=width * 0.92,
            color=OKABE_ITO["orange"],
            edgecolor="#222222",
            linewidth=0.7,
            label="Adam QVI-PINN",
        )
        for bar, v in zip(bars_a, adam_vals):
            if np.isfinite(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v * label_gap,
                    f"{v:.1e}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="semibold",
                )

    if has_fl:
        f_plot = [v if np.isfinite(v) else 0.0 for v in fl_vals]
        shift_f = width / 2.0 if has_adam else 0.0
        bars_f = ax.bar(
            x + shift_f,
            f_plot,
            width=width * 0.92,
            color=OKABE_ITO["blue"],
            edgecolor="#222222",
            linewidth=0.7,
            label="fltorch FP64 LM",
        )
        for bar, v, a_v in zip(bars_f, fl_vals, adam_vals):
            if np.isfinite(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v * label_gap,
                    f"{v:.1e}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="semibold",
                )
            if np.isfinite(v) and np.isfinite(a_v) and v > 0.0:
                ratio = a_v / v
                ratio_str = f"{ratio:,.0f}x lower" if ratio >= 10.0 else f"{ratio:.1f}x lower"
                top_y = max(a_v, v) * badge_gap
                ax.text(
                    bar.get_x(),
                    top_y,
                    ratio_str,
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color=OKABE_ITO["green"],
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.9, edgecolor=OKABE_ITO["green"]),
                )

    ax.set_yscale("log")
    ax.set_ylim(y_lo, y_lo * 10.0**decades)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylabel("Mean PDE Residual RMSE (log scale)")
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)


# ---------------------------------------------------------------------------
# Panel (c): FiLM-PINO v2 vs v3 (optional v1) Unseen Error + Dual Gap Callout
# ---------------------------------------------------------------------------
def _extract_pino_summary(raw: Mapping[str, Any] | None) -> list[float | None] | None:
    """Return ``[median, RMSE, bias, max]``, deriving RMSE from ``unseen_policies`` if needed."""
    if not isinstance(raw, Mapping):
        return None
    sub = raw.get("unseen_summary") if isinstance(raw.get("unseen_summary"), Mapping) else raw
    if not isinstance(sub, Mapping):
        return None
    med = _as_float(_first_present(sub, ("median_err_bps", "median_bps", "median")))
    rmse = _as_float(_first_present(sub, ("rmse_bps", "rmse_err_bps", "rmse")))
    if rmse is None:
        rmse = pino_unseen_error_stats(raw.get("unseen_policies")).get("rmse_bps")
    bias = _as_float(_first_present(sub, ("mean_signed_err_bps", "bias_bps", "signed_err_bps", "bias")))
    max_err = _as_float(_first_present(sub, ("max_err_bps", "max_bps", "max")))
    vals = [med, rmse, bias, max_err]
    return vals if any(v is not None for v in vals) else None


def _extract_dual_gap_lines(
    fltorch_metrics: Mapping[str, Any],
    upgrades_metrics: Mapping[str, Any],
) -> list[str]:
    dual_fl = fltorch_metrics.get("dual_fl")
    dual_base = upgrades_metrics.get("dual")
    if not isinstance(dual_fl, Mapping) or not isinstance(dual_base, Mapping):
        return []

    fl_cont = dual_fl.get("dimensions", dual_fl.get("summary", dual_fl))
    base_cont = dual_base.get("dimensions", dual_base.get("summary", dual_base))
    if not isinstance(fl_cont, Mapping) or not isinstance(base_cont, Mapping):
        return []

    lines: list[str] = []
    for key, label in (("2d", "2D"), ("4d", "4D"), ("5d", "5D")):
        raw_fl = fl_cont.get(key)
        raw_base = base_cont.get(key)
        if not isinstance(raw_fl, Mapping) or not isinstance(raw_base, Mapping):
            continue
        gap_fl = _as_float(_first_present(raw_fl, ("gap_bps", "ci95_gap_bps", "duality_gap_bps")))
        gap_base = _as_float(_first_present(raw_base, ("gap_bps", "ci95_gap_bps", "duality_gap_bps")))
        if gap_fl is not None and gap_base is not None:
            lines.append(f"{label}: {gap_base:.1f} -> {gap_fl:.1f} bps")
    return lines


def _plot_panel_c_pino_unseen(
    ax: matplotlib.axes.Axes,
    fltorch_metrics: Mapping[str, Any],
    base_metrics: Mapping[str, Any],
    upgrades_metrics: Mapping[str, Any],
) -> None:
    fltorch_metrics = enrich_pino_v3_metrics(fltorch_metrics, base_metrics)
    pino_v3, v4 = pino_comparison_blocks(fltorch_metrics)
    v1_raw = _first_present(pino_v3, ("v1_ref",))
    if v1_raw is None:
        v1_raw = _first_present(fltorch_metrics, ("pino_v1_ref", "v1_ref"))

    v2_raw = base_metrics.get("stage3") if isinstance(base_metrics.get("stage3"), Mapping) else None
    if v2_raw is None:
        v2_raw = _first_present(pino_v3, ("v2_ref",))
    if v2_raw is None:
        v2_raw = _first_present(fltorch_metrics, ("pino_v2_ref", "v2_ref"))

    v1_vals = _extract_pino_summary(v1_raw if isinstance(v1_raw, Mapping) else None)
    title = (
        f"(c) PINO {'v1 / v2 / v3' if v1_vals is not None else 'v2 vs v3'} Unseen Error "
        "(v3 LM: FP32 Residuals, FP64 Solve)"
    )
    if v4:
        title = "(c) PINO v2 / v3 / v4 Unseen Error"
        v1_vals = None
        v2_raw = pino_v3.get("v2_ref") or v2_raw
    v2_vals = _extract_pino_summary(v2_raw if isinstance(v2_raw, Mapping) else None)
    v3_vals = _extract_pino_summary(pino_v3)

    versions: list[tuple[str, str, list[float | None]]] = []
    if v1_vals is not None:
        versions.append(("PINO v1 (Base)", OKABE_ITO["grey"], v1_vals))
    if v2_vals is not None:
        versions.append(("PINO v2 (Enhanced)", OKABE_ITO["orange"], v2_vals))
    if v3_vals is not None:
        versions.append(("PINO v3 (fltorch LM)", OKABE_ITO["blue"], v3_vals))

    v4_vals = _extract_pino_summary(v4)
    if v4_vals is not None:
        versions.append(("PINO v4 (direct LM)", OKABE_ITO["green"], v4_vals))

    if not versions:
        _draw_missing_panel(ax, title, "No FiLM-PINO unseen evaluation data")
        return

    metrics_labels = ["Median", "RMSE", "Bias", "Max"]
    x = np.arange(len(metrics_labels), dtype=np.float64)
    n_v = len(versions)
    width = 0.25 if n_v == 3 else (0.34 if n_v == 2 else 0.48)

    all_vals = [v for _, _, vals in versions for v in vals if v is not None]
    min_v = min(min(all_vals), 0.0)
    max_v = max(max(all_vals), 1.0)
    span = max(max_v - min_v, 1.0)
    offset = 0.020 * span

    for idx, (label, color, vals) in enumerate(versions):
        shift = (idx - 0.5 * (n_v - 1)) * width
        heights = [v if v is not None else 0.0 for v in vals]
        bars = ax.bar(
            x + shift,
            heights,
            width=width * 0.90,
            color=color,
            edgecolor="#222222",
            linewidth=0.65,
            label=label,
        )
        _annotate_bars(ax, bars, vals, _fmt_bps, offset, fontsize=7.0)
        for bar, val in zip(bars, vals):
            if val is None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    offset,
                    "n/a",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    color=OKABE_ITO["grey"],
                )

    if min_v < 0.0:
        ax.axhline(0.0, color=OKABE_ITO["black"], linewidth=0.8)
    paired = _mapping_or_empty(pino_v3.get("paired_comparison"))
    verdict = _pino_v3_verdict(paired)
    # Reserve a header band: legend and dual box on top, verdict note below them, bars last.
    bar_top = 0.60 if (v4 or verdict is not None) else 0.74
    y_lo = min_v - 0.16 * span if min_v < 0.0 else 0.0
    ax.set_ylim(y_lo, y_lo + (max_v - y_lo) / bar_top)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylabel("Unseen LHS Error vs 4D LSM (bps)")
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=True, fontsize=7.6)

    if v4:
        v3_note = "v3 ≈ v2" if verdict == "statistically indistinguishable from v2" else (
            f"v3 is {verdict}" if verdict else "v3 vs v2 unavailable"
        )
        ax.text(0.015, 0.785, v3_note + "\n" + format_pino_v4_verdict(v4.get("paired_vs_v2")).replace(". Δ", "\nΔ"),
                transform=ax.transAxes, ha="left", va="top", fontsize=7.0, color="#444444")
    elif verdict is not None:
        note = (
            f"v3 is {verdict}\n"
            f"paired change in |error|: {float(paired['paired_abs_diff_mean_bps']):+.1f} ± "
            f"{float(paired['paired_abs_diff_se_bps']):.1f} bps (SE), "
            f"wins {int(paired.get('n_v3_wins') or 0)}/{int(paired['n_pairs'])}"
        )
        std_v2 = _as_float(_mapping_or_empty(pino_v3.get("v2_ref")).get("signed_std_bps"))
        std_v3 = _as_float(_mapping_or_empty(pino_v3.get("unseen_summary")).get("signed_std_bps"))
        if std_v2 is not None and std_v3 is not None:
            note += f"\nsigned-error std: {std_v2:.1f} (v2), {std_v3:.1f} (v3) bps"
        ax.text(
            0.015,
            0.785,
            note,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.0,
            fontstyle="italic",
            color="#444444",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.85, edgecolor="none"),
        )

    gap_lines = _extract_dual_gap_lines(fltorch_metrics, upgrades_metrics)
    if gap_lines:
        box_txt = "Primal-Dual 95% Gap:\n" + "\n".join(gap_lines)
        ax.text(
            0.985,
            0.975,
            box_txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.4,
            fontweight="semibold",
            color=OKABE_ITO["blue"],
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", alpha=0.92, edgecolor=OKABE_ITO["blue"]),
        )


# ---------------------------------------------------------------------------
# Panel (d): 4D Heston + Hull-White Annual Ratchet GMWB Pricing Curves
# ---------------------------------------------------------------------------
def _plot_panel_d_ratchet_curves(
    ax: matplotlib.axes.Axes,
    fltorch_metrics: Mapping[str, Any],
) -> None:
    title = "(d) 4D Heston+HW Annual Ratchet GMWB Pricing Curves"
    r4d = fltorch_metrics.get("ratchet4d")
    if not isinstance(r4d, Mapping):
        _draw_missing_panel(ax, title, "No 4D Annual Ratchet data")
        return

    slices = r4d.get("value_slices") if isinstance(r4d.get("value_slices"), Mapping) else r4d
    w_raw = _first_present(slices, ("w", "w_grid", "wealth"))
    plain_raw = _first_present(slices, ("plain_4d", "plain", "gmwb_4d", "plain_gmwb", "plain_values", "v_plain"))
    ratchet_raw = _first_present(
        slices, ("ratchet_4d", "ratchet", "annual_ratchet", "ratchet_gmwb", "ratchet_values", "v_ratchet")
    )
    fd_ref_raw = _first_present(slices, ("fd_2d_ratchet", "ratchet_2d_fd", "fd_ratchet", "ratchet_2d", "fd_2d"))

    if w_raw is None or (plain_raw is None and ratchet_raw is None):
        _draw_missing_panel(ax, title, "No 4D ratchet wealth slices")
        return

    w = np.asarray(w_raw, dtype=np.float64).reshape(-1)
    if w.size == 0:
        _draw_missing_panel(ax, title, "Empty 4D ratchet wealth grid")
        return

    # Curves come from one seed; say which when the callout averages several.
    summary = _mapping_or_empty(r4d.get("multi_seed_summary"))
    n_seeds = int(_as_float(summary.get("n_seeds")) or 1)
    primary_seed = r4d.get("primary_seed")
    curve_tag = f"fltorch LM, seed {primary_seed}" if n_seeds >= 2 and primary_seed is not None else "fltorch LM"

    plotted = False
    plain_arr: np.ndarray | None = None
    ratchet_arr: np.ndarray | None = None

    if plain_raw is not None:
        plain_arr = np.asarray(plain_raw, dtype=np.float64).reshape(-1)
        if plain_arr.size == w.size:
            ax.plot(
                w,
                plain_arr,
                color=OKABE_ITO["blue"],
                lw=2.1,
                linestyle="-",
                label=f"4D Plain GMWB ({curve_tag})",
            )
            plotted = True

    if ratchet_raw is not None:
        ratchet_arr = np.asarray(ratchet_raw, dtype=np.float64).reshape(-1)
        if ratchet_arr.size == w.size:
            ax.plot(
                w,
                ratchet_arr,
                color=OKABE_ITO["vermillion"],
                lw=2.2,
                linestyle="-",
                label=f"4D Annual Ratchet GMWB ({curve_tag})",
            )
            plotted = True

    if not plotted:
        _draw_missing_panel(ax, title, "Incompatible slice array shapes")
        return

    if fd_ref_raw is not None:
        fd_arr = np.asarray(fd_ref_raw, dtype=np.float64).reshape(-1)
        if fd_arr.size == w.size:
            ax.plot(
                w,
                fd_arr,
                color=OKABE_ITO["green"],
                lw=1.8,
                linestyle="--",
                label="2D FD Ratchet (ref)",
            )

    if plain_arr is not None and ratchet_arr is not None and plain_arr.size == ratchet_arr.size:
        ax.fill_between(
            w,
            plain_arr,
            ratchet_arr,
            color=OKABE_ITO["orange"],
            alpha=0.14,
        )

    opt_bps = _as_float(
        _first_present(r4d, ("ratchet_option_value_bps", "option_value_bps", "ratchet_value_bps", "ratchet_spread_bps"))
    )
    if opt_bps is None:
        p_in = _as_float(_first_present(r4d, ("plain_price", "plain_inception")))
        r_in = _as_float(_first_present(r4d, ("ratchet_price", "ratchet_inception")))
        if p_in is not None and r_in is not None:
            opt_bps = 1e4 * (r_in - p_in)
        elif plain_arr is not None and ratchet_arr is not None and w[0] <= 1.0 <= w[-1]:
            p_at_1 = float(np.interp(1.0, w, plain_arr))
            r_at_1 = float(np.interp(1.0, w, ratchet_arr))
            opt_bps = 1e4 * (r_at_1 - p_at_1)

    opt_rows: list[str] = []
    for label, key, fallback in (
        ("PINN", "ratchet_option_value_4d_pinn_bps", opt_bps),
        ("own OOS", "ratchet_option_value_4d_oos_bps", _as_float(r4d.get("ratchet_option_value_4d_oos_bps"))),
        (
            "2D-FD-policy OOS",
            "ratchet_option_value_4d_fd_oos_bps",
            _as_float(r4d.get("ratchet_option_value_4d_fd_oos_bps")),
        ),
    ):
        stat = _mapping_or_empty(summary.get(key))
        mean, std = _as_float(stat.get("mean")), _as_float(stat.get("std"))
        if n_seeds >= 2 and mean is not None and std is not None:
            opt_rows.append(f"{label}: {mean:+.1f} ± {std:.1f} bps")
        elif fallback is not None:
            opt_rows.append(f"{label}: {fallback:+.1f} bps")
    callout: list[str] = []
    if opt_rows:
        callout.append("4D Ratchet Option Value")
        if n_seeds >= 2:
            callout.append(f"(mean ± std, {n_seeds} seeds)")
        callout.extend(opt_rows)
    dual = ratchet_dual_interval(r4d)
    if dual.get("gap_bps") is not None:
        # The dual is run for one seed, unlike the seed means above it.
        seed_tag = f" (seed {dual['seed']})" if n_seeds >= 2 and dual["seed"] is not None else ""
        callout.append(f"4D Dual 95% Gap: {dual['gap_bps']:.1f} bps{seed_tag}")
    if callout:
        ax.text(
            0.97,
            0.06,
            "\n".join(callout),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            fontweight="semibold",
            color=OKABE_ITO["vermillion"],
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor=OKABE_ITO["vermillion"]),
        )

    ax.set_xlim(float(np.min(w)), float(np.max(w)))
    ax.set_xlabel("Normalized Wealth w = W / A0")
    ax.set_ylabel("Normalized Value V(0, w, a=1) / A0")
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------
def plot_fig8_fltorch_breakthrough(
    fltorch_metrics: Mapping[str, Any],
    base_metrics: Mapping[str, Any] | None = None,
    upgrades_metrics: Mapping[str, Any] | None = None,
    out_path: str | Path = "results/figures/fig8_fltorch_breakthrough.png",
) -> Path:
    """Plot 2x2 summary figure for fltorch Levenberg-Marquardt results."""
    fl_m = fltorch_metrics if isinstance(fltorch_metrics, Mapping) else {}
    base_m = base_metrics if isinstance(base_metrics, Mapping) else {}
    upg_m = upgrades_metrics if isinstance(upgrades_metrics, Mapping) else {}

    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), constrained_layout=True)

        _plot_panel_a_2d_fd(axes[0, 0], fl_m, base_m)
        _plot_panel_b_pde_residuals(axes[0, 1], fl_m, base_m)
        _plot_panel_c_pino_unseen(axes[1, 0], fl_m, base_m, upg_m)
        _plot_panel_d_ratchet_curves(axes[1, 1], fl_m)

        fig.suptitle(
            "fltorch Second-Order LM: 2D FD Accuracy, PDE Residuals, PINO v2 / v3 / v4 & 4D Ratchet"
            if fl_m.get("pino_v4") else
            "fltorch Second-Order LM: 2D FD Accuracy, PDE Residuals, PINO v3 & 4D Ratchet",
            fontsize=11.8,
            fontweight="bold",
        )
        return _save_fig(fig, out_path)


__all__ = [
    "enrich_pino_v3_metrics",
    "format_dual_method",
    "format_pino_v3_verdict",
    "format_pino_v4_verdict",
    "pino_comparison_blocks",
    "pino_unseen_error_stats",
    "plot_fig8_fltorch_breakthrough",
    "primal_dual_interval",
    "ratchet_dual_interval",
]
