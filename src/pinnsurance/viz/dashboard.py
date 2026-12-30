"""Self-contained offline HTML5 research dashboard generator for PinnSurance.

Generates a single zero-CDN HTML5 + CSS + vanilla JS file embedding all
available PNG figures (fig1..fig8) as base64 data URIs, dynamic
KPI cards, 6 tabbed views (including fltorch 2nd-Order LM), sortable tables,
dark/light theme toggle, and an interactive client-side Fair-Fee & Risk
Explorer interpolated from measured JSON arrays.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any, Mapping

from pinnsurance.viz.plots_extended import (
    _extract_behavioral_entries,
    _extract_convergence_curve,
    _extract_dual_entries,
    _extract_frontier_points,
    _extract_ito_attribution,
    _extract_misspec_regimes,
    _extract_product_ladder,
    _extract_risk_attribution,
    _first_present,
)
from pinnsurance.viz.plots_fltorch import (
    FD_REFERENCE_NOTE, _as_float, dual_inclusion_status, enrich_pino_v3_metrics, format_dual_method,
    format_pino_v3_verdict, format_pino_v4_verdict, pino_certificate_provenance, pino_comparison_blocks,
    plain_seed_inclusion, primal_dual_interval, ratchet_dual_by_seed, ratchet_dual_interval, sr26_rows,
)


_FIGURE_SPECS: list[tuple[str, str, str]] = [
    ("fig1_2d_verification.png", "Fig 1: Fine-grid 2D FD Verification (Black-Scholes)", "pricing"),
    ("fig2_4d_5d_scaling.png", "Fig 2: 4D Heston+HW & 5D Stochastic Mortality", "pricing"),
    ("fig3_hedging_pnl.png", "Fig 3: Self-Financing Dynamic Hedging P&L", "hedging"),
    ("fig4_pino_portfolio_solvency2.png", "Fig 4: 10D PINO Generalization & Solvency II Stress", "solvency2"),
    ("fig5_primal_dual_and_behavior.png", "Fig 5: Certified Primal-Dual Bounds & Behavioral Extensions", "extensions"),
    ("fig6_hedging_frontier_and_attribution.png", "Fig 6: Hedging Frontier, Misspecification & Ito Attribution", "hedging"),
    ("fig7_solvency2_deep_dive.png", "Fig 7: Solvency II 500M-Valuation Deep Dive", "solvency2"),
    ("fig8_fltorch_breakthrough.png", "Fig 8: fltorch Second-Order LM, 10D PINO & 4D Ratchet", "fltorch"),
]

_SCOPE_NOTE = (
    "Scope: a focused research prototype and quantitative benchmark, not a validated system for "
    "reserving, capital or trading decisions. Contracts, portfolios and market parameters are "
    "illustrative. The repository's IFRS 17 and market calibration modules are synthetic "
    "demonstrations and are not reported here."
)
_PINO_NOTE = (
    "10D PINO = 4 states (3 stochastic: W, v, r + piecewise-constant A) + time τ + "
    "4 contract/holder parameters (α, g, κ, x0) + correlation ρ_sv."
)


def _encode_png_b64(path: Path) -> str | None:
    if not path.is_file():
        return None
    raw = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _safe_json_for_script(obj: Any) -> str:
    text = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    return text.replace("</", "<\\/")


def _fmt(val: Any, spec: str = ".2f", suffix: str = "", default: str = "N/A") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if not (f == f):  # NaN check
            return default
        return f"{f:{spec}}{suffix}"
    except (TypeError, ValueError):
        return default


def _v2_train_sec(metrics: Mapping[str, Any], fltorch_metrics: Mapping[str, Any]) -> float | None:
    """Training time of PINO v2, which also prices the 500M streaming run."""
    s3 = metrics.get("stage3") or {}
    for val in (
        (s3.get("pino_history") or {}).get("total_elapsed_sec"),
        (s3.get("solvency2") or {}).get("pino_train_elapsed_sec"),
        (fltorch_metrics.get("pino_v3") or {}).get("v2_train_elapsed_sec"),
    ):
        if val is not None:
            return _as_float(val)
    return None


def _build_speed_section(
    metrics: Mapping[str, Any],
    upgrades_metrics: Mapping[str, Any],
    fltorch_metrics: Mapping[str, Any],
) -> str:
    """Solvency II run times with training included, plus the Nested MC comparison caveat."""
    s3 = metrics.get("stage3") or {}
    base_s2 = s3.get("solvency2") or {}
    v2_sec = _v2_train_sec(metrics, fltorch_metrics)
    v3 = fltorch_metrics.get("pino_v3") or {}
    v4 = fltorch_metrics.get("pino_v4") or {}

    rows: list[list[str]] = []
    for label, run, train in (
        ("10D PINO v2", base_s2, v2_sec),
        ("10D PINO v2 (streaming)", (upgrades_metrics.get("solvency2") or {}).get("streaming"), v2_sec),
        ("10D PINO v3", v3.get("solvency2"), (v3.get("pino_history") or {}).get("total_elapsed_sec")),
        ("10D PINO v4", v4.get("solvency2"), (v4.get("pino_history") or {}).get("total_elapsed_sec")),
    ):
        if not isinstance(run, Mapping):
            continue
        timing = {**run, **(run.get("pino_price_only") or {})}
        rate = _as_float(_first_present(timing, ("throughput_val_per_sec", "throughput")))
        n_vals = _as_float(timing.get("total_valuations"))
        eval_sec = _as_float(timing.get("elapsed_sec"))
        if rate is None and eval_sec is None:
            continue
        train = _as_float(train)
        total = train + eval_sec if train is not None and eval_sec is not None else None
        rows.append([
            label,
            _fmt(n_vals, ",.0f"),
            _fmt(train, ",.1f"),
            _fmt(eval_sec, ",.2f"),
            _fmt(total, ",.1f"),
            _fmt(rate, ",.0f"),
            _fmt(n_vals / total if n_vals is not None and total else None, ",.0f"),
            "Measured",
        ])

    nmc = base_s2.get("nmc_benchmark") or {}
    nmc_sec = _as_float(nmc.get("extrapolated_target_sec"))
    if nmc_sec is not None:
        rows.append([
            "Nested MC",
            _fmt(nmc.get("target_valuations"), ",.0f"),
            "N/A",
            _fmt(nmc_sec, ",.0f"),
            "N/A",
            _fmt(nmc.get("throughput_val_per_sec"), ",.1f"),
            "N/A",
            f"Extrapolated from {_fmt(nmc.get('measured_valuations'), ',.0f')} valuations "
            f"({_fmt(nmc.get('inner_paths'), ',.0f')} inner paths); LSM policy fit not timed",
        ])

    table = _render_sortable_table(
        "tbl-s2-speed",
        [
            ("Method", "str"),
            ("Valuations", "num"),
            ("Training (s)", "num"),
            ("Evaluation (s)", "num"),
            ("Training + Evaluation (s)", "num"),
            ("Raw Inference (val/s)", "num"),
            ("Incl. Training (val/s)", "num"),
            ("Basis", "str"),
        ],
        rows,
    )
    caveat = (
        "Any speedup over extrapolated Nested MC depends on the accuracy budget and on amortization. "
        "The two methods were not run at equal accuracy, and a Nested MC time falls with fewer inner paths. "
        "Training is a one-off cost for the trained parameter ranges, so its share shrinks only as more "
        "valuations reuse the same network."
    )
    raw_x = _as_float(base_s2.get("speedup_price_only"))
    full_x = _as_float(base_s2.get("speedup_end_to_end_incl_training"))
    if raw_x is not None and full_x is not None:
        caveat += (
            f" For the {_fmt(base_s2.get('total_valuations'), ',.0f')}-valuation v2 run, the ratio to extrapolated "
            f"Nested MC is {full_x:,.0f}x with training and {raw_x:,.0f}x for inference alone."
        )
    return table + f'<div class="note-pill">{html.escape(caveat)}</div>'


def _build_kpi_cards(
    metrics: Mapping[str, Any],
    upgrades_metrics: Mapping[str, Any],
    fltorch_metrics: Mapping[str, Any],
) -> list[dict[str, str]]:
    s1 = metrics.get("stage1") or {}
    s2a = metrics.get("stage2a") or {}
    s2b = metrics.get("stage2b") or {}
    s3 = metrics.get("stage3") or {}

    # 1. 2D FD Verification
    fd_bps = s1.get("pinn_vs_fd_bps")
    surf_med = s1.get("surface_err_median_bps")
    kpi1 = {
        "label": "Error vs Fine-grid 2D FD",
        "value": _fmt(fd_bps, ".1f", " bps"),
        "sub": f"Surface median: {_fmt(surf_med, '.1f', ' bps')} | FD: {_fmt(s1.get('fd_price'), '.4f')}",
        "tone": "blue",
    }

    # 2. 4D DVR Hedging Std Reduction
    dvr_sum = (
        (s2a.get("hedging") or {})
        .get("strategies", {})
        .get("pinn_dvr", {})
        .get("summary", {})
    )
    kpi2 = {
        "label": "4D DVR Std Reduction",
        "value": _fmt(dvr_sum.get("std_reduction_pct"), ".1f", "%"),
        "sub": f"Std: {_fmt(dvr_sum.get('std_bps'), '.1f', ' bps')} | CVaR95: {_fmt(dvr_sum.get('cvar_95_bps'), '.1f', ' bps')}",
        "tone": "green",
    }

    # 3. 5D Stochastic Mortality OOS
    oos5 = (s2b.get("oos") or {}).get("pinn") or {}
    kpi3 = {
        "label": "5D Mortality OOS Price",
        "value": _fmt(oos5.get("price"), ".4f"),
        "sub": f"SE: +/- {_fmt(oos5.get('std_err'), '.4f')} | PINN: {_fmt(s2b.get('pinn_price'), '.4f')}",
        "tone": "sky",
    }

    # 4. 10D PINO Unseen Median Error
    unseen = s3.get("unseen_summary") or {}
    repriced = bool((fltorch_metrics.get("pino_v4") or {}).get("v2_ref"))
    kpi4 = {
        "label": "10D PINO v2 Unseen Med. Err" + (" (historical run)" if repriced else ""),
        "value": _fmt(unseen.get("median_err_bps"), ".1f", " bps"),
        "sub": f"N={unseen.get('n_unseen', 'N/A')} LHS contracts | Max: {_fmt(unseen.get('max_err_bps'), '.1f', ' bps')}",
        "tone": "purple",
    }

    # 5. Primal-Dual Gaps
    dual_entries = _extract_dual_entries(upgrades_metrics)
    if dual_entries:
        gaps_txt = " / ".join(f"{e['label'].split()[0]}:{e['gap_bps']:.1f}" for e in dual_entries)
        avg_gap = sum(e["gap_bps"] for e in dual_entries) / len(dual_entries)
        kpi5 = {
            "label": "Primal-Dual Gaps (95% CI)",
            "value": f"{avg_gap:.1f} bps avg",
            "sub": f"{gaps_txt} bps",
            "tone": "orange",
        }
    else:
        kpi5 = {
            "label": "Primal-Dual Gaps (95% CI)",
            "value": "Pending",
            "sub": "Run --stages dual to certify bounds",
            "tone": "orange",
        }

    # 6. Solvency II 500M Throughput & 1-Yr SCR
    up_s2 = upgrades_metrics.get("solvency2") or {}
    streaming = up_s2.get("streaming") or {}
    fwd = up_s2.get("forward_1yr") or {}
    base_s2 = s3.get("solvency2") or {}

    thru = _first_present(
        streaming if isinstance(streaming, Mapping) else {},
        ("throughput_val_per_sec", "throughput"),
    )
    eval_sec = streaming.get("elapsed_sec") if isinstance(streaming, Mapping) else None
    if thru is None:
        base_run = base_s2.get("pino_price_only") or {}
        thru, eval_sec = base_run.get("throughput_val_per_sec"), base_run.get("elapsed_sec")
    total_vals = _first_present(
        streaming if isinstance(streaming, Mapping) else {},
        ("total_valuations",),
    ) or base_s2.get("total_valuations")
    scr_1yr = _first_present(
        fwd.get("scr_metrics", fwd) if isinstance(fwd, Mapping) else {},
        ("var_995", "bof_var_995"),
    )
    if scr_1yr is None:
        scr_1yr = (base_s2.get("scr_metrics") or {}).get("var_995")

    thru_m = float(thru) / 1e6 if thru is not None else None
    scr_k = float(scr_1yr) / 1e3 if scr_1yr is not None else None
    val_label = f"{float(total_vals)/1e6:.0f}M vals" if total_vals is not None else "Solvency II"
    kpi6 = {
        "label": f"Solvency II ({val_label}): Raw Inference | SCR",
        "value": f"{_fmt(thru_m, '.2f', 'M val/s')} | {_fmt(scr_k, ',.1f', 'k')}",
        "sub": (
            f"Training {_fmt(_v2_train_sec(metrics, fltorch_metrics), '.1f', ' s')} + "
            f"evaluation {_fmt(eval_sec, '.1f', ' s')} | 1-Yr/Stress 99.5% VaR SCR (USD thousands)"
        ),
        "tone": "vermillion",
    }

    return [kpi1, kpi2, kpi3, kpi4, kpi5, kpi6]


def _extract_explorer_payload(
    metrics: Mapping[str, Any],
    upgrades_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    s3 = metrics.get("stage3") or {}
    fair_fee_demo = list(s3.get("fair_fee_demo") or [])
    if not fair_fee_demo:
        fair_fee_demo = [
            {"g": 0.06, "x0": 60.0, "fair_alpha_bps": 195.0, "v_at_fair_alpha": 1.0},
            {"g": 0.08, "x0": 65.0, "fair_alpha_bps": 206.4, "v_at_fair_alpha": 1.0},
            {"g": 0.10, "x0": 65.0, "fair_alpha_bps": 222.0, "v_at_fair_alpha": 1.0},
            {"g": 0.12, "x0": 65.0, "fair_alpha_bps": 240.2, "v_at_fair_alpha": 1.0},
            {"g": 0.10, "x0": 72.0, "fair_alpha_bps": 215.0, "v_at_fair_alpha": 1.0},
        ]

    hedging = upgrades_metrics.get("hedging") or {}
    dvr_by_tc, delta_by_tc = _extract_frontier_points(hedging)
    frontier_rows: list[dict[str, float]] = []
    for tc, pts in sorted(dvr_by_tc.items()):
        delta_map = {p["freq"]: p for p in delta_by_tc.get(tc, [])}
        for p in pts:
            d_pt = delta_map.get(p["freq"])
            frontier_rows.append(
                {
                    "tc_bps": float(tc),
                    "freq": float(p["freq"]),
                    "dvr_rmse_bps": float(p["rmse_bps"]),
                    "dvr_cum_tc_bps": float(p["cum_tc_bps"]),
                    "delta_rmse_bps": float(d_pt["rmse_bps"]) if d_pt else float("nan"),
                }
            )
    # Clean NaNs for strict JSON
    for row in frontier_rows:
        if not (row["delta_rmse_bps"] == row["delta_rmse_bps"]):
            row["delta_rmse_bps"] = None  # type: ignore[assignment]

    s2 = upgrades_metrics.get("solvency2") or {}
    n_arr, var_arr, se_arr = _extract_convergence_curve(s2)
    conv_rows = [
        {"n": float(n), "var_995": float(v), "se": float(s)}
        for n, v, s in zip(n_arr.tolist(), var_arr.tolist(), se_arr.tolist())
    ]

    return {
        "fair_fee_points": fair_fee_demo,
        "frontier_points": frontier_rows,
        "convergence_points": conv_rows,
    }


def _render_sortable_table(
    table_id: str,
    columns: list[tuple[str, str]],
    rows: list[list[Any]],
) -> str:
    ths = "".join(
        f'<th data-col="{idx}" data-type="{html.escape(col_type)}" onclick="sortTable(\'{table_id}\', {idx}, \'{html.escape(col_type)}\')">'
        f'{html.escape(label)} <span class="sort-ind">&#8597;</span></th>'
        for idx, (label, col_type) in enumerate(columns)
    )
    if not rows:
        body = f'<tr><td colspan="{len(columns)}" class="empty-cell">No records available for this stage.</td></tr>'
    else:
        trs = []
        for row in rows:
            tds = "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row)
            trs.append(f"<tr>{tds}</tr>")
        body = "".join(trs)
    return (
        f'<div class="table-wrap">'
        f'<table id="{html.escape(table_id)}" class="data-table">'
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{body}</tbody>"
        f"</table></div>"
    )


def _render_figure_cards(
    encoded_figs: dict[str, str | None],
    section: str | None = None,
) -> str:
    cards: list[str] = []
    for fname, title, sec in _FIGURE_SPECS:
        if section is not None and sec != section:
            continue
        b64 = encoded_figs.get(fname)
        if b64:
            cards.append(
                f'<article class="fig-card">'
                f'<header class="fig-head"><h3>{html.escape(title)}</h3><code>{html.escape(fname)}</code></header>'
                f'<div class="fig-body"><img src="{b64}" alt="{html.escape(title)}" loading="lazy" /></div>'
                f"</article>"
            )
        else:
            cards.append(
                f'<article class="fig-card fig-missing">'
                f'<header class="fig-head"><h3>{html.escape(title)}</h3><code>{html.escape(fname)}</code></header>'
                f'<div class="fig-placeholder">Figure not generated yet in figures directory.</div>'
                f"</article>"
            )
    return '<div class="fig-grid">' + "".join(cards) + "</div>"


def _fmt_oos_pm(oos_blk: Any) -> str:
    if not isinstance(oos_blk, Mapping) or oos_blk.get("price") is None:
        return "N/A"
    price_s = _fmt(oos_blk.get("price"), ".5f")
    se_val = oos_blk.get("std_err", oos_blk.get("se"))
    if se_val is None:
        return price_s
    return f"{price_s} +/- {_fmt(se_val, '.5f')}"


def _fmt_mean_std(stat: Any, spec: str, suffix: str = "") -> str:
    """Format a ``multi_seed_summary`` entry as ``mean ± std``."""
    if not isinstance(stat, Mapping) or stat.get("mean") is None:
        return "N/A"
    return f"{_fmt(stat.get('mean'), spec)} ± {_fmt(stat.get('std'), spec.replace('+', ''))}{suffix}"


def _dual_methods(dual: Mapping[str, Any]) -> list[str]:
    """Method names in the order in which ``_extract_dual_entries`` lists the dimensions."""
    container = dual.get("dimensions", dual.get("summary", dual))
    if not isinstance(container, Mapping):
        return []
    blocks = (
        _first_present(container, keys)
        for keys in (("2d", "dim2", "2D"), ("4d", "dim4", "4D"), ("5d", "dim5", "5D"))
    )
    return [format_dual_method(blk.get("method_used")) for blk in blocks if isinstance(blk, Mapping)]


def _render_pino_certificate_note(report: Any) -> str:
    """Summarize PINO v4 dual certificates: a suite with ``rows``, a list, or one record."""
    suite = report if isinstance(report, Mapping) else {}
    rows = suite.get("rows", [suite] if suite else report)
    rows = [r for r in rows if isinstance(r, Mapping)] if isinstance(rows, (list, tuple)) else []
    pairs = [(row, primal_dual_interval(row)) for row in rows]
    pairs = [(row, interval) for row, interval in pairs if interval]
    if not pairs:
        return ""

    n = len(pairs)
    parts = [f"PINO v4 dual certificates: {n} contract{'s' if n != 1 else ''}"]
    widths = [i["gap_bps"] for _, i in pairs if None not in (i["lb_95"], i["ub_95"])]
    if widths:
        parts.append(f"mean 95% gap {sum(widths) / len(widths):.1f} bps (max {max(widths):.1f})")
    mids = [1e4 * (i["ub_mean"] - i["lb_mean"]) for _, i in pairs if None not in (i["lb_mean"], i["ub_mean"])]
    if mids:
        parts.append(f"mean UB - LB {sum(mids) / len(mids):+.1f} bps")
    inside = [bool(row["point_in_interval"]) for row, _ in pairs if row.get("point_in_interval") is not None]
    if inside:
        parts.append(f"PINO price inside {sum(inside)}/{len(inside)}")
    methods = sorted({i["method"] for _, i in pairs if i["method"]})
    if methods:
        parts.append(f"method {' / '.join(methods)}")
    text = " | ".join(parts) + ". Intervals cover sampling error only."
    return f'<div class="note-pill">{html.escape(text)}</div>'


def _render_pino_certificate_cohort(v4: Mapping[str, Any]) -> str:
    """Say which contracts the certificates cover, and list them by evaluation index."""
    cohort = pino_certificate_provenance(v4)
    if not cohort:
        return ""
    gaps = (
        f" Mean UB - LB {_fmt(cohort['mean_gap_bps'], '+.1f', ' bps')}, "
        f"mean 95% gap {_fmt(cohort['mean_ci95_gap_bps'], '.1f', ' bps')}."
    )
    text = ("" if cohort["is_current"] else "Warning: ") + cohort["text"] + gaps
    rows = [
        [
            str(row.get("eval_index", "N/A")) if row.get("eval_index") is not None else "N/A (historical)",
            ", ".join(f"{float(x):.4g}" for x in row.get("psi") or []) or "N/A",
            _fmt(row.get("pino_point"), ".5f"),
            _fmt(row.get("lb_95"), ".5f"),
            _fmt(row.get("ub_95"), ".5f"),
            _fmt(primal_dual_interval(row).get("gap_bps"), ".1f"),
            {None: "N/A", True: "Yes", False: "No"}[row.get("point_in_interval")],
        ]
        for row in v4["dual_certificates"]["rows"] if isinstance(row, Mapping)
    ]
    table = _render_sortable_table(
        "tbl-fl-pino-certs",
        [
            ("Eval Index", "num"), ("ψ (α, g, κ, x0, ρ_sv)", "str"), ("PINO v4", "num"),
            ("LB 95%", "num"), ("UB 95%", "num"), ("95% Gap (bps)", "num"), ("Inside", "str"),
        ],
        rows,
    )
    return f'<div class="note-pill">{html.escape(text)}</div>' + table


def _render_pino_own_oos(v4: Mapping[str, Any]) -> str:
    """Every PINO version against the v4 own-policy OOS value of the same contracts."""
    common = v4.get("common_reference")
    versions = common.get("versions") if isinstance(common, Mapping) else None
    if not versions:
        return ""
    rows = [
        [
            f"PINO {version}", str(s["n"]), _fmt(s["rmse_bps"], ".1f"), _fmt(s["mae_bps"], ".1f"),
            _fmt(s["mean_bps"], "+.1f"), str(s["n_below_own_2se"]), str(s["n_below_own_bonferroni"]),
            f"{s['worst_policy_idx']} ({_fmt(s['worst_diff_bps'], '+.1f', ' bps')}, "
            f"z = {_fmt(s['worst_z_score'], '.1f')})",
        ]
        for version, s in ((v, versions[v]) for v in sorted(versions))
    ]
    note = (
        f"Reference: {common['reference']}. {common.get('caveat', '')} A price below a policy's own value by "
        "more than sampling error is a pricing error, whatever the quality of the policy."
    )
    return (
        "<h3>Same contracts vs PINO v4 own-policy OOS value</h3>"
        + _render_sortable_table(
            "tbl-fl-pino-own",
            [
                ("Model", "str"), ("N", "num"), ("RMSE (bps)", "num"), ("MAE (bps)", "num"),
                ("Mean (bps)", "num"), ("Below by > 2 SE", "num"), ("Below, Bonferroni", "num"),
                ("Most Underpriced Contract", "str"),
            ],
            rows,
        )
        + f'<div class="note-pill">{html.escape(note)}</div>'
    )


def _build_fltorch_tables(
    metrics: Mapping[str, Any],
    fltorch_metrics: Mapping[str, Any],
) -> tuple[str, str, str, str, str]:
    """Build sortable HTML tables and note pills for the 6th tab (fltorch 2nd-Order LM)."""
    fltorch_metrics = enrich_pino_v3_metrics(fltorch_metrics, metrics)

    # 1. Head-to-head Adam QVI-PINN vs fltorch FP64 LM across 2D, 4D, 5D
    h2h_rows: list[list[str]] = []
    for dim_label, base_key, fl_key in (
        ("2D BS", "stage1", "pinn2d"),
        ("4D Heston+HW", "stage2a", "pinn4d"),
        ("5D Mortality", "stage2b", "pinn5d"),
    ):
        b_blk = metrics.get(base_key)
        if isinstance(b_blk, Mapping) and b_blk:
            bh = b_blk.get("pinn_history") or {}
            boos = (b_blk.get("oos") or {}).get("pinn")
            h2h_rows.append([
                dim_label,
                "Adam QVI-PINN",
                _fmt(b_blk.get("pinn_price"), ".5f"),
                _fmt_oos_pm(boos),
                _fmt(bh.get("mean_pde_rmse"), ".2e"),
                _fmt(bh.get("max_pde_rmse"), ".2e"),
                _fmt(bh.get("total_elapsed_sec"), ".1f"),
            ])
        f_blk = fltorch_metrics.get(fl_key)
        if isinstance(f_blk, Mapping) and f_blk:
            fh = f_blk.get("pinn_history") or {}
            foos = (f_blk.get("oos") or {}).get("pinn")
            h2h_rows.append([
                dim_label,
                "fltorch FP64 LM",
                _fmt(f_blk.get("pinn_price"), ".5f"),
                _fmt_oos_pm(foos),
                _fmt(fh.get("mean_pde_rmse"), ".2e"),
                _fmt(fh.get("max_pde_rmse"), ".2e"),
                _fmt(fh.get("total_elapsed_sec"), ".1f"),
            ])

    h2h_table_html = _render_sortable_table(
        "tbl-fl-h2h",
        [
            ("Dimension", "str"),
            ("Solver", "str"),
            ("Inception Price", "num"),
            ("OOS LB +/- SE", "num"),
            ("Mean PDE RMSE", "num"),
            ("Max PDE RMSE", "num"),
            ("Train Time (s)", "num"),
        ],
        h2h_rows,
    )

    # 2. fltorch Primal-Dual Gaps (2D, 4D, 5D)
    fl_dual_src = fltorch_metrics.get("dual_fl") or fltorch_metrics.get("dual") or {}
    fl_dual_entries = _extract_dual_entries({"dual": fl_dual_src}) if isinstance(fl_dual_src, Mapping) else []
    fl_dual_rows = [
        [
            e["label"],
            _fmt(e["lb_low"], ".5f"),
            _fmt(e["lb_mean"], ".5f"),
            _fmt(e["point"], ".5f"),
            _fmt(e["ub_mean"], ".5f"),
            _fmt(e["ub_high"], ".5f"),
            _fmt(e["gap_bps"], ".1f"),
        ]
        for e in fl_dual_entries
    ]
    dual_methods = _dual_methods(fl_dual_src) if isinstance(fl_dual_src, Mapping) else []
    show_method = any(dual_methods)
    if show_method:
        for row, method in zip(fl_dual_rows, dual_methods):
            row.append(method or "N/A")
    fl_dual_table_html = _render_sortable_table(
        "tbl-fl-dual",
        [
            ("Dimension", "str"),
            ("OOS LB 95%", "num"),
            ("OOS LB Mean", "num"),
            ("fltorch Est.", "num"),
            ("Dual UB Mean", "num"),
            ("Dual UB 95%", "num"),
            ("Gap (bps)", "num"),
            *([("Method", "str")] if show_method else []),
        ],
        fl_dual_rows,
    )

    # 3. FiLM-PINO v2 vs FiLM-PINO v3 (fltorch LM Polish)
    pino_v3, v4 = pino_comparison_blocks(fltorch_metrics)
    s3_base = metrics.get("stage3") if isinstance(metrics.get("stage3"), Mapping) else {}
    v2_unseen = (pino_v3.get("v2_ref") if isinstance(pino_v3.get("v2_ref"), Mapping) else None) or (
        s3_base.get("unseen_summary") if isinstance(s3_base.get("unseen_summary"), Mapping) else None
    )
    v2_time = pino_v3.get("v2_train_elapsed_sec")
    if v2_time is None and isinstance(s3_base.get("pino_history"), Mapping):
        v2_time = s3_base["pino_history"].get("total_elapsed_sec")

    v3_unseen = pino_v3.get("unseen_summary")
    v3_time = (pino_v3.get("pino_history") or {}).get("total_elapsed_sec")
    pino_cmp_rows = [
        [
            label,
            str(summ.get("n_unseen", "N/A")),
            _fmt(summ.get("rmse_bps"), ".1f"),
            _fmt(summ.get("median_err_bps"), ".1f"),
            _fmt(summ.get("mean_err_bps"), ".1f"),
            _fmt(summ.get("mean_signed_err_bps"), "+.1f"),
            _fmt(summ.get("signed_std_bps"), ".1f"),
            _fmt(summ.get("max_err_bps"), ".1f"),
            _fmt(summ.get("n_below_lsm_2se"), ".0f"),
            _fmt(train_sec, ".1f"),
        ]
        for label, summ, train_sec in (
            ("FiLM-PINO v2 (Adam)", v2_unseen, v2_time),
            ("FiLM-PINO v3 (fltorch LM Polish)", v3_unseen, v3_time),
            ("FLParametricPINO v4", v4.get("unseen_summary"), (v4.get("pino_history") or {}).get("total_elapsed_sec")),
        )
        if isinstance(summ, Mapping) and summ
    ]

    pino_cmp_table_html = _render_sortable_table(
        "tbl-fl-pino",
        [
            ("Model", "str"),
            ("N Unseen", "num"),
            ("RMSE (bps)", "num"),
            ("Median (bps)", "num"),
            ("Mean Abs (bps)", "num"),
            ("Bias (bps)", "num"),
            ("Signed Std (bps)", "num"),
            ("Max (bps)", "num"),
            ("< LSM - 2 SE", "num"),
            ("Train Time (s)", "num"),
        ],
        pino_cmp_rows,
    )
    if pino_v3:
        pino_cmp_table_html += (
            f'<div class="note-pill">{html.escape(format_pino_v3_verdict(pino_v3.get("paired_comparison")))}</div>'
        )

    if v4:
        pino_cmp_table_html += (
            f'<div class="note-pill">{html.escape(format_pino_v4_verdict(v4.get("paired_vs_v2")))}</div>'
        )
        pino_cmp_table_html += _render_pino_own_oos(v4)
        pino_cmp_table_html += _render_pino_certificate_note(v4.get("dual_certificates"))
        pino_cmp_table_html += _render_pino_certificate_cohort(v4)
        historical = s3_base.get("unseen_summary") if v4.get("v2_ref") else None
        if isinstance(historical, Mapping) and historical:
            text = (
                f"The table above reprices every version on the same {v4['unseen_summary'].get('n_unseen', 'N/A')} "
                f"contracts. The original v2 run used a different sample of n={historical.get('n_unseen', 'N/A')} "
                f"contracts (median {_fmt(historical.get('median_err_bps'), '.1f', ' bps')}, "
                f"max {_fmt(historical.get('max_err_bps'), '.1f', ' bps')}) and is not comparable with it."
            )
            pino_cmp_table_html += f'<div class="note-pill">{html.escape(text)}</div>'

    # 4. 4D Heston+HW Ratchet GMWB Summary Table
    r4d = fltorch_metrics.get("ratchet4d") if isinstance(fltorch_metrics.get("ratchet4d"), Mapping) else {}
    seed_summary = r4d.get("multi_seed_summary") if isinstance(r4d.get("multi_seed_summary"), Mapping) else {}
    n_seeds = int(seed_summary.get("n_seeds") or 1)
    multi_seed = n_seeds >= 2

    def _seed_stat(key: str, spec: str, suffix: str = "") -> str:
        if multi_seed and isinstance(seed_summary.get(key), Mapping):
            return _fmt_mean_std(seed_summary[key], spec, suffix)
        return _fmt(r4d.get(key), spec, suffix)

    ratchet_rows: list[list[str]] = []
    if r4d:
        if r4d.get("fd_2d_plain_price") is not None:
            ratchet_rows.append([
                "2D BS Plain GMWB (FD)",
                _fmt(r4d.get("fd_2d_plain_price"), ".5f"),
                "N/A",
                f"Gompertz x0={_fmt(r4d.get('mortality_age_x0', 65.0), '.0f')}",
            ])
        if r4d.get("fd_2d_ratchet_price") is not None:
            ratchet_rows.append([
                "2D BS Ratchet GMWB (FD)",
                _fmt(r4d.get("fd_2d_ratchet_price"), ".5f"),
                "N/A",
                f"2D Ratchet Opt: {_fmt(r4d.get('fd_2d_ratchet_option_value_bps'), '+.1f', ' bps')}",
            ])
        if r4d.get("fl_2d_ratchet_price") is not None:
            ratchet_rows.append([
                "2D BS Ratchet GMWB (fltorch LM)",
                _seed_stat("fl_2d_ratchet_price", ".5f"),
                "N/A",
                f"{'Mean abs. error' if multi_seed else 'Abs. error'} vs 2D FD: {_fmt(r4d.get('fl_2d_ratchet_vs_fd_bps'), '.2f', ' bps')}",
            ])
        if r4d.get("fl_4d_plain_price") is not None:
            ratchet_rows.append([
                "4D Heston+HW Plain GMWB (fltorch LM)",
                _seed_stat("fl_4d_plain_price", ".5f"),
                _fmt_oos_pm(r4d.get("fl_4d_plain_oos")),
                "4D baseline (no step-up)",
            ])
        if r4d.get("fl_4d_ratchet_price") is not None:
            ratchet_rows.append([
                "4D Heston+HW Ratchet GMWB (fltorch LM)",
                _seed_stat("fl_4d_ratchet_price", ".5f"),
                _fmt_oos_pm(r4d.get("fl_4d_ratchet_oos")),
                f"OOS uses its own policy; cap={_fmt(r4d.get('ratchet_cap', 2.0), '.1f')}x A_0",
            ])
        if isinstance(r4d.get("fl_4d_fd_policy_oos"), Mapping):
            ratchet_rows.append([
                "4D Heston+HW Ratchet GMWB (2D-FD policy)",
                "N/A",
                _fmt_oos_pm(r4d.get("fl_4d_fd_policy_oos")),
                "Second lower bound; policy ignores v and r",
            ])
        r_dual = ratchet_dual_interval(r4d)
        if r_dual:
            dual_note = [f"95% UB: {_fmt(r_dual['ub_95'], '.5f')}", f"95% gap: {_fmt(r_dual['gap_bps'], '.1f', ' bps')}"]
            if r_dual["lb_95"] is not None and r_dual["ub_95"] is not None:
                dual_note.append(f"interval [{r_dual['lb_95']:.5f}, {r_dual['ub_95']:.5f}]")
            if multi_seed and r_dual["seed"] is not None:
                dual_note.append(f"seed {r_dual['seed']} only")
            dual_note.append("sampling error only")
            statuses = {s: dual_inclusion_status(i) for s, i in ratchet_dual_by_seed(r4d).items()}
            if not any(statuses.values()):
                statuses = {r_dual["seed"]: dual_inclusion_status(r_dual)}
            dual_note += [f"seed {s}: {text}" if s is not None else text for s, text in statuses.items() if text]
            ratchet_rows.append([
                "4D Heston+HW Ratchet GMWB (Certified Dual UB" + (f", {r_dual['method']})" if r_dual["method"] else ")"),
                _fmt_oos_pm({"price": r_dual["ub_mean"], "std_err": r_dual["ub_se"]}),
                _fmt_oos_pm({"price": r_dual["lb_mean"], "std_err": r_dual["lb_se"]}),
                "; ".join(dual_note),
            ])

    ratchet_table_html = _render_sortable_table(
        "tbl-fl-ratchet",
        [
            ("Product & Solver", "str"),
            ("Inception Price (mean ± std)" if multi_seed else "Inception Price", "num"),
            ("OOS LB +/- SE", "num"),
            ("Benchmark / Note", "str"),
        ],
        ratchet_rows,
    )

    extra_notes = []
    dominance = r4d.get("ratchet_dominance")
    if isinstance(dominance, Mapping):
        count = dominance["n_violations"]
        note = f"Ratchet dominance: {count}/{dominance['n_grid']} grid points below zero"
        if count:
            note += f" (worst {_fmt(dominance['worst_violation_bps'], '.1f', ' bps')}). Every negative point is a pricing error."
        elif dominance["n_grid"]:
            note += " (PASS)"
        extra_notes.append(note)
        for seed, row in (r4d.get("per_seed") or {}).items():
            check = row.get("ratchet_dominance")
            if check:
                extra_notes.append(f"Seed {seed}: {check['n_violations']}/{check['n_grid']} dominance violations")
    joint = r4d.get("ratchet_option_value_joint")
    if isinstance(joint, Mapping) and joint.get("ci95_bps"):
        lo, hi = joint["ci95_bps"]
        extra_notes.append(
            f"Option value bracket from both duals, seed {joint.get('seed', 'N/A')}: [{_fmt(lo, '+.1f')}, "
            f"{_fmt(hi, '+.1f')}] bps ([L_R - U_P, U_R - L_P] at the 95% bounds)."
        )

    opt_pinn_bps = r4d.get("ratchet_option_value_4d_pinn_bps") if r4d else None
    if opt_pinn_bps is None and r4d and r4d.get("fl_4d_ratchet_price") is not None and r4d.get("fl_4d_plain_price") is not None:
        opt_pinn_bps = 1e4 * (float(r4d["fl_4d_ratchet_price"]) - float(r4d["fl_4d_plain_price"]))
    option_parts = [
        (
            _seed_stat("ratchet_option_value_4d_pinn_bps", "+.1f", " bps")
            if multi_seed
            else _fmt(opt_pinn_bps, "+.1f", " bps"),
            "PINN",
        ),
        (_seed_stat("ratchet_option_value_4d_oos_bps", "+.1f", " bps"), "own OOS"),
        (_seed_stat("ratchet_option_value_4d_fd_oos_bps", "+.1f", " bps"), "2D-FD-policy OOS"),
    ]
    basis = f" (mean ± std over {n_seeds} seeds; OOS SE is for the seed mean)" if multi_seed else ""
    ratchet_note = (
        f'<div class="note-pill">4D Ratchet Option Value{basis}: '
        + " | ".join(f"<strong>{html.escape(val)}</strong> ({lbl})" for val, lbl in option_parts)
        + "</div>"
        + "".join(f'<div class="note-pill">{html.escape(text)}</div>' for text in extra_notes)
    )

    return h2h_table_html, fl_dual_table_html, pino_cmp_table_html, ratchet_table_html, ratchet_note


def build_interactive_dashboard(
    metrics: Mapping[str, Any],
    upgrades_metrics: Mapping[str, Any],
    figures_dir: str | Path,
    out_html: str | Path,
    fltorch_metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Build a completely self-contained offline HTML5 + CSS + vanilla JS research dashboard."""
    fig_dir = Path(figures_dir)
    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fl_metrics: Mapping[str, Any] = fltorch_metrics if isinstance(fltorch_metrics, Mapping) else {}

    encoded_figs: dict[str, str | None] = {
        fname: _encode_png_b64(fig_dir / fname) for fname, _, _ in _FIGURE_SPECS
    }
    embedded_count = sum(1 for v in encoded_figs.values() if v is not None)

    kpis = _build_kpi_cards(metrics, upgrades_metrics, fl_metrics)
    explorer_data = _extract_explorer_payload(metrics, upgrades_metrics)

    # 1. Stage Summary Table
    stage_rows: list[list[str]] = []
    s1 = metrics.get("stage1") or {}
    if s1:
        stage_rows.append([
            "Stage 1: 2D BS",
            "Completed",
            f"PINN={_fmt(s1.get('pinn_price'), '.5f')} vs FD={_fmt(s1.get('fd_price'), '.5f')} ({_fmt(s1.get('pinn_vs_fd_bps'), '.1f', ' bps')})",
            _fmt(s1.get("stage_elapsed_sec"), ".1f", " s"),
        ])
    s2a = metrics.get("stage2a") or {}
    if s2a:
        stage_rows.append([
            "Stage 2a: 4D Heston+HW",
            "Completed",
            f"PINN={_fmt(s2a.get('pinn_price'), '.5f')} | OOS={_fmt((s2a.get('oos') or {}).get('pinn', {}).get('price'), '.5f')}",
            _fmt(s2a.get("stage_elapsed_sec"), ".1f", " s"),
        ])
    s2b = metrics.get("stage2b") or {}
    if s2b:
        stage_rows.append([
            "Stage 2b: 5D Mortality",
            "Completed",
            f"PINN={_fmt(s2b.get('pinn_price'), '.5f')} | OOS={_fmt((s2b.get('oos') or {}).get('pinn', {}).get('price'), '.5f')}",
            _fmt(s2b.get("stage_elapsed_sec"), ".1f", " s"),
        ])
    v3, v4 = pino_comparison_blocks(enrich_pino_v3_metrics(fl_metrics, metrics))
    s3 = metrics.get("stage3") or {}
    if s3 or (v4 and v3.get("v2_ref")):
        stage_rows.append([
            "Stage 3: FiLM-PINO v2 & S2" if v4 else "Stage 3: FiLM-PINO & S2",
            "Completed",
            f"Unseen Med={_fmt(((v4 and v3.get('v2_ref')) or s3.get('unseen_summary') or {}).get('median_err_bps'), '.1f', ' bps')}",
            _fmt(s3.get("stage_elapsed_sec"), ".1f", " s") + (" (historical run)" if v4.get("eval_only") else ""),
        ])
    for up_key, up_label in [
        ("dual", "Upgrade: Primal-Dual Bounds"),
        ("solvency2", "Upgrade: Solvency II 500M"),
        ("hedging", "Upgrade: Dynamic Hedging Lab"),
        ("extensions", "Upgrade: Actuarial Extensions"),
    ]:
        blk = upgrades_metrics.get(up_key)
        if isinstance(blk, Mapping) and blk:
            stage_rows.append([
                up_label,
                "Completed",
                f"{len(blk)} sub-sections recorded",
                _fmt(blk.get("stage_elapsed_sec"), ".1f", " s"),
            ])
    for fl_key, fl_label in [
        ("pinn2d", "fltorch LM: 2D BS QVI-PINN"),
        ("pinn4d", "fltorch LM: 4D Heston+HW QVI-PINN"),
        ("pinn5d", "fltorch LM: 5D Mortality QVI-PINN"),
        ("dual_fl", "fltorch LM: Primal-Dual Bounds"),
        ("pino_v3", "fltorch LM: FiLM-PINO v3 Polish"),
        ("pino_v4", "fltorch LM: FLParametricPINO v4"),
        ("ratchet4d", "fltorch LM: 4D Ratchet GMWB"),
    ]:
        blk = fl_metrics.get(fl_key)
        if fl_key == "pino_v3" and v4.get("v3_ref"):
            blk = v3
        if isinstance(blk, Mapping) and blk:
            if fl_key == "pinn2d":
                headline = f"FL-PINN={_fmt(blk.get('pinn_price'), '.5f')} vs FD ({_fmt(blk.get('pinn_vs_fd_bps'), '.2f', ' bps')})"
            elif fl_key in ("pinn4d", "pinn5d"):
                headline = f"FL-PINN={_fmt(blk.get('pinn_price'), '.5f')} | OOS={_fmt((blk.get('oos') or {}).get('pinn', {}).get('price'), '.5f')}"
            elif fl_key in ("pino_v3", "pino_v4"):
                pino_sum = (v4 if fl_key == "pino_v4" else v3).get("unseen_summary") or {}
                headline = (
                    f"Unseen RMSE={_fmt(pino_sum.get('rmse_bps'), '.1f', ' bps')} | "
                    f"Med={_fmt(pino_sum.get('median_err_bps'), '.1f', ' bps')}"
                )
            elif fl_key == "ratchet4d":
                headline = f"4D Ratchet={_fmt(blk.get('fl_4d_ratchet_price'), '.5f')} ({_fmt(blk.get('ratchet_option_value_4d_pinn_bps'), '+.1f', ' bps')})"
            else:
                headline = f"2D/4D/5D certified gaps recorded"
            # A refreshed evaluation reuses checkpoints, so its time is not the training stage's time.
            refreshed = v4.get("eval_only") and (fl_key == "pino_v4" or (fl_key == "pino_v3" and v4.get("v3_ref")))
            stage_rows.append([
                fl_label,
                "Evaluation refreshed" if refreshed else "Completed",
                headline,
                _fmt(blk.get("stage_elapsed_sec"), ".1f", " s") + (" (historical run)" if refreshed else ""),
            ])
    if v4.get("eval_only"):
        stage_rows.append([
            "fltorch LM: PINO v2/v3/v4 refreshed evaluation",
            "Completed",
            f"Current n={(v4.get('unseen_summary') or {}).get('n_unseen', 'N/A')} contracts, saved checkpoints, no training",
            _fmt(v4.get("eval_elapsed_sec"), ".1f", " s"),
        ])

    stage_table_html = _render_sortable_table(
        "tbl-stages",
        [("Stage", "str"), ("Status", "str"), ("Headline Metric", "str"), ("Elapsed", "num")],
        stage_rows,
    )

    # 2. Unseen FiLM-PINO Contracts Table
    unseen_rows_raw = (s3.get("unseen_policies") or []) if isinstance(s3, Mapping) else []
    unseen_rows = [
        [
            str(r.get("policy_idx", i)),
            _fmt(r.get("alpha"), ".4f"),
            _fmt(r.get("g"), ".4f"),
            _fmt(r.get("kappa"), ".4f"),
            _fmt(r.get("x0"), ".1f"),
            _fmt(r.get("rho_sv"), ".3f"),
            _fmt(r.get("pino_dollars"), ".2f"),
            _fmt(r.get("lsm_dollars"), ".2f"),
            _fmt(r.get("err_bps"), ".1f"),
        ]
        for i, r in enumerate(unseen_rows_raw)
    ]
    unseen_table_html = _render_sortable_table(
        "tbl-unseen",
        [
            ("#", "num"),
            ("alpha", "num"),
            ("g", "num"),
            ("kappa", "num"),
            ("x0", "num"),
            ("rho_sv", "num"),
            ("PINO (USD)", "num"),
            ("LSM (USD)", "num"),
            ("Err (bps)", "num"),
        ],
        unseen_rows,
    )

    unseen_heading = "10D PINO Unseen LHS Generalization Contracts"
    current_unseen_html = ""
    if v4.get("unseen_policies"):
        # The stage 3 rows come from another contract sample, so they get their own table.
        if unseen_rows:
            unseen_heading = f"Historical: PINO v2 Original Run on Its Own Contracts (n={len(unseen_rows)})"
        by_version = {
            v: {r.get("policy_idx", i): r for i, r in enumerate(v4.get(f"{v}_unseen_policies") or [])}
            for v in ("v2", "v3")
        }
        current_rows = [
            [
                str(r.get("policy_idx", i)),
                *(_fmt(r.get(k), spec) for k, spec in
                  (("alpha", ".4f"), ("g", ".4f"), ("kappa", ".4f"), ("x0", ".1f"), ("rho_sv", ".3f"))),
                *(_fmt(by_version[v].get(r.get("policy_idx", i), {}).get("pino_norm"), ".5f") for v in ("v2", "v3")),
                _fmt(r.get("pino_norm"), ".5f"),
                _fmt_oos_pm({"price": r.get("lsm_norm"), "std_err": r.get("lsm_se_norm")}),
                _fmt_oos_pm({"price": r.get("pino_oos_norm"), "std_err": r.get("pino_oos_se_norm")}),
            ]
            for i, r in enumerate(v4["unseen_policies"])
        ]
        current_unseen_html = (
            '<div class="panel-card">'
            f"<h2>Current: PINO v2 / v3 / v4 on the Same Unseen Contracts (n={len(current_rows)})</h2>"
            + _render_sortable_table(
                "tbl-unseen-current",
                [
                    ("#", "num"), ("alpha", "num"), ("g", "num"), ("kappa", "num"), ("x0", "num"),
                    ("rho_sv", "num"), ("PINO v2", "num"), ("PINO v3", "num"), ("PINO v4", "num"),
                    ("LSM OOS +/- SE", "num"), ("v4 Own-policy OOS +/- SE", "num"),
                ],
                current_rows,
            )
            + "</div>"
        )

    # 3. Primal-Dual Table
    dual_entries = _extract_dual_entries(upgrades_metrics)
    dual_rows = [
        [
            e["label"],
            _fmt(e["lb_low"], ".5f"),
            _fmt(e["lb_mean"], ".5f"),
            _fmt(e["point"], ".5f"),
            _fmt(e["ub_mean"], ".5f"),
            _fmt(e["ub_high"], ".5f"),
            _fmt(e["gap_bps"], ".1f"),
        ]
        for e in dual_entries
    ]
    dual_table_html = _render_sortable_table(
        "tbl-dual",
        [
            ("Dimension", "str"),
            ("OOS LB 95%", "num"),
            ("OOS LB Mean", "num"),
            ("PINN Est.", "num"),
            ("Dual UB Mean", "num"),
            ("Dual UB 95%", "num"),
            ("Gap (bps)", "num"),
        ],
        dual_rows,
    )

    # 4. Hedging Frontier & Misspecification Tables
    hedging_up = upgrades_metrics.get("hedging") or {}
    dvr_by_tc, delta_by_tc = _extract_frontier_points(hedging_up)
    frontier_table_rows: list[list[str]] = []
    for tc, pts in sorted(dvr_by_tc.items()):
        d_map = {p["freq"]: p for p in delta_by_tc.get(tc, [])}
        for p in pts:
            dp = d_map.get(p["freq"])
            frontier_table_rows.append([
                _fmt(tc, ".1f"),
                f"{int(round(p['freq']))}",
                _fmt(p["rmse_bps"], ".1f"),
                _fmt(p["cum_tc_bps"], ".1f"),
                _fmt(dp["rmse_bps"], ".1f") if dp else "N/A",
            ])
    frontier_table_html = _render_sortable_table(
        "tbl-frontier",
        [
            ("TC Tier (bps)", "num"),
            ("Rebal Freq (/yr)", "num"),
            ("DVR RMSE (bps)", "num"),
            ("DVR Cum TC (bps)", "num"),
            ("Delta RMSE (bps)", "num"),
        ],
        frontier_table_rows,
    )

    misspec_rows_raw = _extract_misspec_regimes(hedging_up)
    misspec_rows = [
        [
            r["key"],
            _fmt(r.get("separate_account"), ".1f"),
            _fmt(r.get("pinn_delta"), ".1f"),
            _fmt(r.get("pinn_dvr"), ".1f"),
        ]
        for r in misspec_rows_raw
    ]
    misspec_table_html = _render_sortable_table(
        "tbl-misspec",
        [
            ("Regime", "str"),
            ("Separate Acct Std (bps)", "num"),
            ("PINN Delta Std (bps)", "num"),
            ("PINN DVR Std (bps)", "num"),
        ],
        misspec_rows,
    )

    ito_rows = _extract_ito_attribution(hedging_up)
    ito_table_html = _render_sortable_table(
        "tbl-ito",
        [("Ito Component", "str"), ("Mean P&L Contribution (bps)", "num")],
        [[lbl.replace("\n", " "), _fmt(val, "+.2f")] for lbl, val in ito_rows],
    )

    # 5. Solvency II Attribution Table
    s2_up = upgrades_metrics.get("solvency2") or {}
    attr_rows_raw, div_pct = _extract_risk_attribution(s2_up)
    sum_val = dict(attr_rows_raw).get("Sum\nStandalone")
    attr_rows = []
    for lbl, val in attr_rows_raw:
        share = (100.0 * val / sum_val) if (sum_val and abs(sum_val) > 1e-12) else None
        attr_rows.append([
            lbl.replace("\n", " "),
            _fmt(val, ",.1f"),
            _fmt(val / 1e3, ",.2f"),
            _fmt(share, ".1f", "%") if share is not None else "N/A",
        ])
    attr_table_html = _render_sortable_table(
        "tbl-s2-attr",
        [
            ("Risk Factor", "str"),
            ("99.5% VaR SCR (USD)", "num"),
            ("SCR (USD thousands)", "num"),
            ("Share of Sum", "num"),
        ],
        attr_rows,
    )

    speed_section_html = _build_speed_section(metrics, upgrades_metrics, fl_metrics)

    # 6. Behavioral & Product Ladder Tables
    beh_rows_raw, charge_bps = _extract_behavioral_entries(upgrades_metrics)
    beh_table_html = _render_sortable_table(
        "tbl-behavior",
        [("Behavior Regime", "str"), ("OOS Price (V/A_0)", "num"), ("Std Err", "num")],
        [[r["key"], _fmt(r["price"], ".5f"), _fmt(r["se"], ".5f")] for r in beh_rows_raw],
    )
    ladder_rows_raw, ratchet_bps = _extract_product_ladder(upgrades_metrics)
    ladder_table_html = _render_sortable_table(
        "tbl-ladder",
        [("Product Structure", "str"), ("Inception Value (V/A_0)", "num"), ("Std Err", "num")],
        [[r["label"].replace("\n", " "), _fmt(r["price"], ".5f"), _fmt(r["se"], ".5f")] for r in ladder_rows_raw],
    )

    # 7. fltorch 2nd-Order LM Tables
    (
        fl_h2h_table_html,
        fl_dual_table_html,
        fl_pino_cmp_table_html,
        fl_ratchet_table_html,
        fl_ratchet_note_html,
    ) = _build_fltorch_tables(metrics, fl_metrics)

    checks = sr26_rows(fl_metrics)
    if checks:
        fl_h2h_table_html += "<h3>SR 26-2 multi-period validation</h3>" + _render_sortable_table(
            "tbl-fl-sr26", [("Checkpoint", "str"), ("Delta violations", "num"), ("Gamma violations", "num"),
                            ("V_a violations", "num"), ("99% gate", "str"), ("Strict gate", "str")], checks,
        )
    report = plain_seed_inclusion(fl_metrics)
    if report["rows"]:
        fl_dual_table_html += (
            f"<h3>Plain PINN seeds &mdash; {report['n_inside']}/{report['n_total']} INSIDE CI95</h3>"
            + _render_sortable_table(
                "tbl-fl-seeds", [("Dim", "str"), ("Seed", "num"), ("Price", "num"), ("Own OOS", "num"),
                                 ("PINN - own OOS (bps)", "num"), ("Inside CI95", "str"), ("Outside (bps)", "num")],
                [[r["dim"].upper(), r["seed"], _fmt(r["price"], ".7f"), _fmt(r["own_oos"], ".7f"),
                  _fmt(r["pinn_minus_own_oos_bps"], "+.2f"), "Yes" if r["inside_ci95"] else "No",
                  _fmt(r["outside_bps"], "+.2f")] for r in report["rows"]],
            )
        )

    kpi_cards_html = "".join(
        f'<div class="kpi-card tone-{html.escape(k["tone"])}">'
        f'<div class="kpi-label">{html.escape(k["label"])}</div>'
        f'<div class="kpi-val">{html.escape(k["value"])}</div>'
        f'<div class="kpi-sub">{html.escape(k["sub"])}</div>'
        f"</div>"
        for k in kpis
    )

    meta = metrics.get("meta") or {}
    up_meta = upgrades_metrics.get("meta") or {}
    meta_badge = (
        f"Mode: {up_meta.get('mode', meta.get('mode', 'standard'))} | "
        f"Device: {up_meta.get('device', meta.get('device', 'cpu'))} | "
        f"Embedded Figures: {embedded_count}/{len(_FIGURE_SPECS)}"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PinnSurance Research Dashboard</title>
<style>
  :root {{
    --bg: #f4f6f9;
    --surface: #ffffff;
    --surface-2: #f8fafc;
    --text: #0f172a;
    --muted: #475569;
    --border: #dbe2ea;
    --blue: #0072B2;
    --vermillion: #D55E00;
    --green: #009E73;
    --purple: #CC79A7;
    --orange: #E69F00;
    --sky: #56B4E9;
    --shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
  }}
  [data-theme="dark"] {{
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #1e293b;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --border: #2b3950;
    --shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  code, .mono {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.85em;
  }}
  .topbar {{
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 14px 24px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    position: sticky;
    top: 0;
    z-index: 20;
    box-shadow: var(--shadow);
  }}
  .brand h1 {{
    margin: 0;
    font-size: 1.25rem;
    letter-spacing: -0.01em;
  }}
  .brand-sub {{
    font-size: 0.82rem;
    color: var(--muted);
  }}
  .top-actions {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .badge {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.78rem;
    color: var(--muted);
  }}
  .theme-btn {{
    background: var(--blue);
    color: #fff;
    border: none;
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
  }}
  .theme-btn:hover {{ opacity: 0.92; }}
  .container {{
    max-width: 1440px;
    margin: 0 auto;
    padding: 20px 24px 48px;
  }}
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--blue);
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: var(--shadow);
  }}
  .kpi-card.tone-green {{ border-top-color: var(--green); }}
  .kpi-card.tone-sky {{ border-top-color: var(--sky); }}
  .kpi-card.tone-purple {{ border-top-color: var(--purple); }}
  .kpi-card.tone-orange {{ border-top-color: var(--orange); }}
  .kpi-card.tone-vermillion {{ border-top-color: var(--vermillion); }}
  .kpi-label {{
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    font-weight: 600;
  }}
  .kpi-val {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 1.32rem;
    font-weight: 700;
    margin: 4px 0;
  }}
  .kpi-sub {{
    font-size: 0.78rem;
    color: var(--muted);
  }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 20px;
    padding-bottom: 8px;
  }}
  .tab-btn {{
    background: var(--surface);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 16px;
    font-size: 0.88rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .tab-btn.active {{
    background: var(--blue);
    color: #fff;
    border-color: var(--blue);
  }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .panel-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 20px;
    box-shadow: var(--shadow);
  }}
  .panel-card h2 {{
    margin: 0 0 12px;
    font-size: 1.05rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 8px;
  }}
  .fig-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 18px;
  }}
  .fig-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    box-shadow: var(--shadow);
  }}
  .fig-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 14px;
    background: var(--surface-2);
    border-bottom: 1px solid var(--border);
    gap: 8px;
  }}
  .fig-head h3 {{
    margin: 0;
    font-size: 0.92rem;
  }}
  .fig-body {{
    padding: 10px;
    background: #ffffff;
  }}
  .fig-body img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 4px;
  }}
  .fig-placeholder {{
    padding: 36px 16px;
    text-align: center;
    color: var(--muted);
    font-size: 0.88rem;
  }}
  .table-wrap {{
    overflow-x: auto;
  }}
  .data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.86rem;
  }}
  .data-table th, .data-table td {{
    padding: 9px 11px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    white-space: nowrap;
  }}
  .data-table th {{
    background: var(--surface-2);
    font-weight: 600;
    cursor: pointer;
    user-select: none;
  }}
  .data-table th:hover {{
    color: var(--blue);
  }}
  .sort-ind {{
    font-size: 0.75em;
    opacity: 0.6;
    margin-left: 4px;
  }}
  .data-table tbody tr:hover {{
    background: var(--surface-2);
  }}
  .empty-cell {{
    text-align: center !important;
    color: var(--muted);
    padding: 18px !important;
  }}
  .explorer-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 16px;
    margin-bottom: 16px;
  }}
  .slider-box {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
  }}
  .slider-head {{
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    font-weight: 600;
    margin-bottom: 6px;
  }}
  .slider-box input[type="range"] {{
    width: 100%;
    accent-color: var(--blue);
  }}
  .readout-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 12px;
  }}
  .readout {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-left: 4px solid var(--green);
    border-radius: 8px;
    padding: 10px 14px;
  }}
  .readout-lbl {{
    font-size: 0.75rem;
    color: var(--muted);
    text-transform: uppercase;
  }}
  .readout-val {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 1.15rem;
    font-weight: 700;
    margin-top: 2px;
  }}
  .note-pill {{
    display: inline-block;
    margin-top: 8px;
    padding: 4px 10px;
    border-radius: 6px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-size: 0.82rem;
    color: var(--muted);
  }}
  @media (max-width: 640px) {{
    .fig-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <h1>PinnSurance Research Dashboard</h1>
    <div class="brand-sub">Focused research prototype and quantitative benchmark for GMWB pricing: QVI-PINN &bull; 10D PINO &bull; Primal-Dual Bounds &bull; Dynamic Hedging &bull; Solvency II</div>
  </div>
  <div class="top-actions">
    <span class="badge mono">{html.escape(meta_badge)}</span>
    <button id="theme-toggle" class="theme-btn" type="button" onclick="toggleTheme()">Toggle Dark / Light</button>
  </div>
</header>

<main class="container">
  <section class="kpi-strip" aria-label="Headline benchmark results">
    {kpi_cards_html}
  </section>
  <div class="note-pill" id="scope-note">{html.escape(_SCOPE_NOTE)}</div>

  <nav class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="overview" onclick="switchTab('overview', this)">Overview</button>
    <button class="tab-btn" data-tab="pricing" onclick="switchTab('pricing', this)">Pricing &amp; Dual Bounds</button>
    <button class="tab-btn" data-tab="hedging" onclick="switchTab('hedging', this)">Dynamic Hedging Lab</button>
    <button class="tab-btn" data-tab="solvency2" onclick="switchTab('solvency2', this)">Solvency II 500M Stress</button>
    <button class="tab-btn" data-tab="extensions" onclick="switchTab('extensions', this)">Actuarial Extensions</button>
    <button class="tab-btn" data-tab="fltorch" onclick="switchTab('fltorch', this)">fltorch 2nd-Order LM</button>
  </nav>

  <section id="tab-overview" class="tab-panel active">
    <div class="panel-card">
      <h2>Interactive Fair-Fee &amp; Risk Explorer (Client-Side Interpolation)</h2>
      <div class="explorer-grid">
        <div class="slider-box">
          <div class="slider-head"><span>Guarantee Rate g</span><span id="val-g" class="mono">0.100</span></div>
          <input id="slider-g" type="range" min="0.06" max="0.12" step="0.005" value="0.10" oninput="updateExplorer()" />
        </div>
        <div class="slider-box">
          <div class="slider-head"><span>Policyholder Age x0</span><span id="val-x0" class="mono">65</span></div>
          <input id="slider-x0" type="range" min="60" max="72" step="1" value="65" oninput="updateExplorer()" />
        </div>
        <div class="slider-box">
          <div class="slider-head"><span>Transaction Cost Tier (bps)</span><span id="val-tc" class="mono">5</span></div>
          <input id="slider-tc" type="range" min="0" max="15" step="1" value="5" oninput="updateExplorer()" />
        </div>
        <div class="slider-box">
          <div class="slider-head"><span>Rebalance Frequency (/yr)</span><span id="val-freq" class="mono">24</span></div>
          <input id="slider-freq" type="range" min="4" max="52" step="1" value="24" oninput="updateExplorer()" />
        </div>
        <div class="slider-box">
          <div class="slider-head"><span>Streaming Scenarios N</span><span id="val-scenarios" class="mono">10,000</span></div>
          <input id="slider-scenarios" type="range" min="500" max="50000" step="500" value="10000" oninput="updateExplorer()" />
        </div>
      </div>
      <div class="readout-grid">
        <div class="readout">
          <div class="readout-lbl">Interpolated Fair Fee alpha*</div>
          <div id="out-fair-fee" class="readout-val">-- bps</div>
        </div>
        <div class="readout">
          <div class="readout-lbl">DVR Hedge P&amp;L RMSE</div>
          <div id="out-hedge-rmse" class="readout-val">-- bps</div>
        </div>
        <div class="readout">
          <div class="readout-lbl">Cumulative Transaction Cost</div>
          <div id="out-hedge-tc" class="readout-val">-- bps</div>
        </div>
        <div class="readout">
          <div class="readout-lbl">99.5% VaR SCR +/- Bootstrap SE</div>
          <div id="out-scr" class="readout-val">-- USD k</div>
        </div>
      </div>
    </div>

    <div class="panel-card">
      <h2>Execution Stage Summary (Click Headers to Sort)</h2>
      {stage_table_html}
    </div>

    <div class="panel-card">
      <h2>All Figures</h2>
      {_render_figure_cards(encoded_figs, section=None)}
    </div>
  </section>

  <section id="tab-pricing" class="tab-panel">
    <div class="panel-card">
      <h2>Certified Primal-Dual Price Intervals (2D / 4D / 5D)</h2>
      {dual_table_html}
    </div>
    {current_unseen_html}
    <div class="panel-card">
      <h2>{html.escape(unseen_heading)}</h2>
      {unseen_table_html}
      <div class="note-pill">{html.escape(_PINO_NOTE)}</div>
    </div>
    <div class="panel-card">
      <h2>Pricing &amp; Verification Figures</h2>
      <div class="note-pill">{html.escape(FD_REFERENCE_NOTE)}</div>
      {_render_figure_cards(encoded_figs, section="pricing")}
    </div>
  </section>

  <section id="tab-hedging" class="tab-panel">
    <div class="panel-card">
      <h2>Dynamic Hedging Efficiency Frontier</h2>
      {frontier_table_html}
    </div>
    <div class="panel-card">
      <h2>Model-Misspecification Stress Regimes</h2>
      {misspec_table_html}
    </div>
    <div class="panel-card">
      <h2>Residual P&amp;L Ito Attribution</h2>
      {ito_table_html}
    </div>
    <div class="panel-card">
      <h2>Hedging Figures</h2>
      {_render_figure_cards(encoded_figs, section="hedging")}
    </div>
  </section>

  <section id="tab-solvency2" class="tab-panel">
    <div class="panel-card">
      <h2>Solvency II Risk-Factor Attribution</h2>
      {attr_table_html}
      <div class="note-pill">Diversification Benefit: <strong>{_fmt(div_pct, '.1f', '%')}</strong></div>
    </div>
    <div class="panel-card">
      <h2>Solvency II Compute Cost: Training + Evaluation</h2>
      {speed_section_html}
    </div>
    <div class="panel-card">
      <h2>Solvency II Stress Figures</h2>
      {_render_figure_cards(encoded_figs, section="solvency2")}
    </div>
  </section>

  <section id="tab-extensions" class="tab-panel">
    <div class="panel-card">
      <h2>Policyholder Behavioral Rationality Spectrum</h2>
      {beh_table_html}
      <div class="note-pill">Dynamic Lapse Risk Charge: <strong>{_fmt(charge_bps, '+.1f', ' bps')}</strong></div>
    </div>
    <div class="panel-card">
      <h2>Actuarial Product Ladder (GMWB / Annual Ratchet / GLWB)</h2>
      {ladder_table_html}
      <div class="note-pill">Ratchet Option Value: <strong>{_fmt(ratchet_bps, '+.1f', ' bps')}</strong></div>
    </div>
    <div class="panel-card">
      <h2>Primal-Dual &amp; Extension Figures</h2>
      {_render_figure_cards(encoded_figs, section="extensions")}
    </div>
  </section>

  <section id="tab-fltorch" class="tab-panel">
    <div class="panel-card">
      <h2>Head-to-Head: Adam QVI-PINN vs fltorch FP64 LM QVI-PINN (2D / 4D / 5D)</h2>
      {fl_h2h_table_html}
      <div class="note-pill">{html.escape(FD_REFERENCE_NOTE)}</div>
    </div>
    <div class="panel-card">
      <h2>fltorch Certified Primal-Dual Gaps (2D / 4D / 5D)</h2>
      {fl_dual_table_html}
    </div>
    <div class="panel-card">
      <h2>10D PINO: FiLM-PINO v2 vs FiLM-PINO v3 (fltorch LM Polish){" vs FLParametricPINO v4" if v4 else ""} Unseen LHS Generalization</h2>
      {fl_pino_cmp_table_html}
      <div class="note-pill">{html.escape(_PINO_NOTE)}</div>
    </div>
    <div class="panel-card">
      <h2>4D Heston+HW High-Water-Mark Ratchet GMWB Summary</h2>
      {fl_ratchet_table_html}
      {fl_ratchet_note_html}
    </div>
    <div class="panel-card">
      <h2>fltorch Second-Order LM &amp; 4D Ratchet Figure</h2>
      {_render_figure_cards(encoded_figs, section="fltorch")}
    </div>
  </section>
</main>

<script>
const EXPLORER_DATA = {_safe_json_for_script(explorer_data)};

function toggleTheme() {{
  const root = document.documentElement;
  const cur = root.getAttribute("data-theme") || "light";
  root.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
}}

function switchTab(tabId, btn) {{
  document.querySelectorAll(".tab-panel").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach(el => el.classList.remove("active"));
  const target = document.getElementById("tab-" + tabId);
  if (target) target.classList.add("active");
  if (btn) btn.classList.add("active");
}}

const _sortDir = {{}};
function sortTable(tableId, colIdx, colType) {{
  const tbl = document.getElementById(tableId);
  if (!tbl) return;
  const tbody = tbl.querySelector("tbody");
  if (!tbody) return;
  const rows = Array.from(tbody.querySelectorAll("tr"));
  if (rows.length <= 1 && rows[0] && rows[0].querySelector(".empty-cell")) return;

  const key = tableId + ":" + colIdx;
  const asc = !_sortDir[key];
  _sortDir[key] = asc;

  rows.sort((a, b) => {{
    const ta = (a.children[colIdx] ? a.children[colIdx].textContent : "").trim();
    const tb = (b.children[colIdx] ? b.children[colIdx].textContent : "").trim();
    if (colType === "num") {{
      const na = parseFloat(ta.replace(/[^0-9eE.+\\-]/g, ""));
      const nb = parseFloat(tb.replace(/[^0-9eE.+\\-]/g, ""));
      const va = Number.isFinite(na) ? na : -Infinity;
      const vb = Number.isFinite(nb) ? nb : -Infinity;
      return asc ? va - vb : vb - va;
    }}
    return asc ? ta.localeCompare(tb) : tb.localeCompare(ta);
  }});
  rows.forEach(r => tbody.appendChild(r));
}}

function idwInterpolate(points, keys, target, valKey, power = 2.0) {{
  if (!points || points.length === 0) return null;
  let wSum = 0.0;
  let vSum = 0.0;
  for (const pt of points) {{
    const v = pt[valKey];
    if (v === null || v === undefined || !Number.isFinite(v)) continue;
    let d2 = 0.0;
    for (let i = 0; i < keys.length; i++) {{
      const k = keys[i];
      const scale = Math.max(Math.abs(target[i]), 1e-6);
      const diff = (pt[k] - target[i]) / scale;
      d2 += diff * diff;
    }}
    if (d2 < 1e-12) return v;
    const w = 1.0 / Math.pow(d2, power * 0.5);
    wSum += w;
    vSum += w * v;
  }}
  return wSum > 0 ? vSum / wSum : null;
}}

function interp1D(points, xKey, yKey, xTarget) {{
  if (!points || points.length === 0) return null;
  const sorted = [...points].sort((a, b) => a[xKey] - b[xKey]);
  if (xTarget <= sorted[0][xKey]) return sorted[0][yKey];
  if (xTarget >= sorted[sorted.length - 1][xKey]) return sorted[sorted.length - 1][yKey];
  for (let i = 0; i < sorted.length - 1; i++) {{
    const p0 = sorted[i], p1 = sorted[i + 1];
    if (xTarget >= p0[xKey] && xTarget <= p1[xKey]) {{
      const span = Math.max(p1[xKey] - p0[xKey], 1e-12);
      const t = (xTarget - p0[xKey]) / span;
      return p0[yKey] * (1 - t) + p1[yKey] * t;
    }}
  }}
  return sorted[sorted.length - 1][yKey];
}}

function updateExplorer() {{
  const g = parseFloat(document.getElementById("slider-g").value);
  const x0 = parseFloat(document.getElementById("slider-x0").value);
  const tc = parseFloat(document.getElementById("slider-tc").value);
  const freq = parseFloat(document.getElementById("slider-freq").value);
  const scen = parseFloat(document.getElementById("slider-scenarios").value);

  document.getElementById("val-g").textContent = g.toFixed(3);
  document.getElementById("val-x0").textContent = x0.toFixed(0);
  document.getElementById("val-tc").textContent = tc.toFixed(0);
  document.getElementById("val-freq").textContent = freq.toFixed(0);
  document.getElementById("val-scenarios").textContent = scen.toLocaleString("en-US");

  const ff = idwInterpolate(EXPLORER_DATA.fair_fee_points, ["g", "x0"], [g, x0], "fair_alpha_bps");
  document.getElementById("out-fair-fee").textContent = ff !== null ? ff.toFixed(1) + " bps" : "N/A";

  const rmse = idwInterpolate(EXPLORER_DATA.frontier_points, ["tc_bps", "freq"], [tc, freq], "dvr_rmse_bps");
  const cumTc = idwInterpolate(EXPLORER_DATA.frontier_points, ["tc_bps", "freq"], [tc, freq], "dvr_cum_tc_bps");
  document.getElementById("out-hedge-rmse").textContent = rmse !== null ? rmse.toFixed(1) + " bps" : "N/A";
  document.getElementById("out-hedge-tc").textContent = cumTc !== null ? cumTc.toFixed(1) + " bps" : "N/A";

  const var995 = interp1D(EXPLORER_DATA.convergence_points, "n", "var_995", scen);
  const se995 = interp1D(EXPLORER_DATA.convergence_points, "n", "se", scen);
  if (var995 !== null) {{
    const vK = (var995 / 1000.0).toFixed(1);
    const sK = se995 !== null ? (se995 / 1000.0).toFixed(1) : "0.0";
    document.getElementById("out-scr").textContent = vK + "k +/- " + sK + "k USD";
  }} else {{
    document.getElementById("out-scr").textContent = "N/A";
  }}
}}

document.addEventListener("DOMContentLoaded", updateExplorer);
</script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


__all__ = ["build_interactive_dashboard"]
