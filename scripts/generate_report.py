"""Generate CSV tables and Markdown summary report from PinnSurance metrics.json."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _fmt_num(val: Any, fmt: str = ".4f", default: str = "N/A") -> str:
    if val is None:
        return default
    try:
        return format(float(val), fmt)
    except (TypeError, ValueError):
        return default


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return path


def _build_stage_summary_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    if "stage1" in metrics:
        s1 = metrics["stage1"]
        a0 = float(s1.get("a0_dollars", 100.0))
        fd_p = s1.get("fd_price")
        oos = s1.get("oos", {})
        rows.append(
            {
                "stage": "Stage 1",
                "dim": 2,
                "model": "FD2DSolver (Exact)",
                "inception_price_norm": fd_p,
                "inception_price_usd": fd_p * a0 if fd_p is not None else None,
                "ref_price_norm": fd_p,
                "err_bps": 0.0,
                "oos_price_norm": oos.get("fd", {}).get("price"),
                "oos_se_norm": oos.get("fd", {}).get("std_err"),
                "elapsed_sec": s1.get("fd_elapsed_sec"),
            }
        )
        p_p = s1.get("pinn_price")
        rows.append(
            {
                "stage": "Stage 1",
                "dim": 2,
                "model": "BackwardQVIPINN-2D",
                "inception_price_norm": p_p,
                "inception_price_usd": p_p * a0 if p_p is not None else None,
                "ref_price_norm": fd_p,
                "err_bps": s1.get("pinn_vs_fd_bps"),
                "oos_price_norm": oos.get("pinn", {}).get("price"),
                "oos_se_norm": oos.get("pinn", {}).get("std_err"),
                "elapsed_sec": s1.get("pinn_history", {}).get("total_elapsed_sec"),
            }
        )
        l_p = s1.get("lsm_reg_price")
        rows.append(
            {
                "stage": "Stage 1",
                "dim": 2,
                "model": "ControlRandomizedLSM-2D",
                "inception_price_norm": l_p,
                "inception_price_usd": l_p * a0 if l_p is not None else None,
                "ref_price_norm": fd_p,
                "err_bps": s1.get("lsm_vs_fd_bps"),
                "oos_price_norm": oos.get("lsm", {}).get("price"),
                "oos_se_norm": oos.get("lsm", {}).get("std_err"),
                "elapsed_sec": s1.get("lsm_fit_sec"),
            }
        )
        rows.append(
            {
                "stage": "Stage 1",
                "dim": 2,
                "model": "Static Guaranteed",
                "inception_price_norm": s1.get("fd_static_price"),
                "inception_price_usd": s1["fd_static_price"] * a0 if s1.get("fd_static_price") is not None else None,
                "ref_price_norm": fd_p,
                "err_bps": "",
                "oos_price_norm": oos.get("static", {}).get("price"),
                "oos_se_norm": oos.get("static", {}).get("std_err"),
                "elapsed_sec": "",
            }
        )

    for stage_key, stage_lbl, dim in (
        ("stage2a", "Stage 2a", 4),
        ("stage2b", "Stage 2b", 5),
    ):
        if stage_key not in metrics:
            continue
        sd = metrics[stage_key]
        a0 = float(sd.get("a0_dollars", 100.0))
        oos = sd.get("oos", {})
        lsm_oos_p = oos.get("lsm", {}).get("price")
        p_p = sd.get("pinn_price")
        rows.append(
            {
                "stage": stage_lbl,
                "dim": dim,
                "model": f"BackwardQVIPINN-{dim}D",
                "inception_price_norm": p_p,
                "inception_price_usd": p_p * a0 if p_p is not None else None,
                "ref_price_norm": lsm_oos_p,
                "err_bps": sd.get("pinn_vs_lsm_oos_bps"),
                "oos_price_norm": oos.get("pinn", {}).get("price"),
                "oos_se_norm": oos.get("pinn", {}).get("std_err"),
                "elapsed_sec": sd.get("pinn_history", {}).get("total_elapsed_sec"),
            }
        )
        l_p = sd.get("lsm_reg_price")
        rows.append(
            {
                "stage": stage_lbl,
                "dim": dim,
                "model": f"ControlRandomizedLSM-{dim}D",
                "inception_price_norm": l_p,
                "inception_price_usd": l_p * a0 if l_p is not None else None,
                "ref_price_norm": lsm_oos_p,
                "err_bps": 0.0 if lsm_oos_p is not None else "",
                "oos_price_norm": lsm_oos_p,
                "oos_se_norm": oos.get("lsm", {}).get("std_err"),
                "elapsed_sec": sd.get("lsm_fit_sec"),
            }
        )
        rows.append(
            {
                "stage": stage_lbl,
                "dim": dim,
                "model": "Static Guaranteed",
                "inception_price_norm": "",
                "inception_price_usd": "",
                "ref_price_norm": lsm_oos_p,
                "err_bps": "",
                "oos_price_norm": oos.get("static", {}).get("price"),
                "oos_se_norm": oos.get("static", {}).get("std_err"),
                "elapsed_sec": "",
            }
        )

    return rows


def _build_hedging_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for stage_key, stage_lbl, dim in (
        ("stage1", "Stage 1 (2D BS)", 2),
        ("stage2a", "Stage 2a (4D Heston+HW)", 4),
    ):
        if stage_key not in metrics or "hedging" not in metrics[stage_key]:
            continue
        hd = metrics[stage_key]["hedging"]
        for strat_name, payload in hd.get("strategies", {}).items():
            sm = payload.get("summary", {})
            rows.append(
                {
                    "stage": stage_lbl,
                    "dim": dim,
                    "strategy": strat_name,
                    "mean_bps": sm.get("mean_bps"),
                    "std_bps": sm.get("std_bps"),
                    "rmse_bps": sm.get("rmse_bps"),
                    "mae_bps": sm.get("mae_bps"),
                    "q05_bps": sm.get("q05_bps"),
                    "cvar_95_bps": sm.get("cvar_95_bps"),
                    "cvar_99_bps": sm.get("cvar_99_bps"),
                    "std_reduction_pct": sm.get("std_reduction_pct"),
                    "std_reduction_vs_fund_pct": sm.get("std_reduction_vs_fund_pct"),
                    "n_paths": sm.get("n_paths"),
                }
            )
    return rows


def _build_pino_unseen_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    s3 = metrics.get("stage3", {})
    return list(s3.get("unseen_policies", []))


def _render_markdown(metrics: dict[str, Any]) -> str:
    lines: list[str] = ["# PinnSurance Experiment Summary Report", ""]
    meta = metrics.get("meta", {})
    if meta:
        lines.append(
            f"- **Mode:** `{meta.get('mode', 'N/A')}` | "
            f"**Device:** `{meta.get('device', 'N/A')}` | "
            f"**Seed:** `{meta.get('seed', 'N/A')}` | "
            f"**Stages:** `{meta.get('stages_last_run', 'N/A')}`"
        )
        lines.append("")

    # Stage 1
    if "stage1" in metrics:
        s1 = metrics["stage1"]
        oos = s1.get("oos", {})
        lines.extend(
            [
                "## Stage 1: 2D Black-Scholes Exact FD Verification",
                "",
                "| Metric / Model | Value (Norm) | Error vs FD (bps) | OOS Lower Bound ± SE |",
                "|---|---:|---:|---:|",
                f"| FD2DSolver (Exact) | {_fmt_num(s1.get('fd_price'), '.5f')} | 0.0 | {_fmt_num(oos.get('fd', {}).get('price'), '.5f')} ± {_fmt_num(oos.get('fd', {}).get('std_err'), '.5f')} |",
                f"| BackwardQVIPINN-2D | {_fmt_num(s1.get('pinn_price'), '.5f')} | {_fmt_num(s1.get('pinn_vs_fd_bps'), '.2f')} | {_fmt_num(oos.get('pinn', {}).get('price'), '.5f')} ± {_fmt_num(oos.get('pinn', {}).get('std_err'), '.5f')} |",
                f"| ControlRandomizedLSM-2D (value-iter reg.) | {_fmt_num(s1.get('lsm_reg_price'), '.5f')} | {_fmt_num(s1.get('lsm_vs_fd_bps'), '.2f')} | {_fmt_num(oos.get('lsm', {}).get('price'), '.5f')} ± {_fmt_num(oos.get('lsm', {}).get('std_err'), '.5f')} |",
                f"| Static Guaranteed | {_fmt_num(s1.get('fd_static_price'), '.5f')} | N/A | {_fmt_num(oos.get('static', {}).get('price'), '.5f')} ± {_fmt_num(oos.get('static', {}).get('std_err'), '.5f')} |",
                "",
                f"- **2D Surface Error over $(w, a)$:** median `{_fmt_num(s1.get('surface_err_median_bps'), '.2f')}` bps, "
                f"mean `{_fmt_num(s1.get('surface_err_mean_bps'), '.2f')}` bps, "
                f"max `{_fmt_num(s1.get('surface_err_max_bps'), '.2f')}` bps.",
                "",
            ]
        )

    # Stage 2a
    if "stage2a" in metrics:
        s2a = metrics["stage2a"]
        oos = s2a.get("oos", {})
        dg = s2a.get("degen_4d_to_2d", {})
        lines.extend(
            [
                "## Stage 2a: 4D Heston + Hull-White Scaling",
                "",
                f"- **4D → 2D Degenerate Limit Check:** FD Ref = `{_fmt_num(dg.get('fd_2d_ref'), '.5f')}`, "
                f"4D Degenerate OOS = `{_fmt_num(dg.get('lsm_4d_degen_oos'), '.5f')}` ± `{_fmt_num(dg.get('lsm_4d_degen_oos_se'), '.5f')}` "
                f"(diff `{_fmt_num(dg.get('diff_bps'), '.2f')}` bps).",
                "",
                "| Model | Inception Price (Norm) | OOS Lower Bound ± SE | Runtime (s) |",
                "|---|---:|---:|---:|",
                f"| BackwardQVIPINN-4D | {_fmt_num(s2a.get('pinn_price'), '.5f')} | {_fmt_num(oos.get('pinn', {}).get('price'), '.5f')} ± {_fmt_num(oos.get('pinn', {}).get('std_err'), '.5f')} | {_fmt_num(s2a.get('pinn_history', {}).get('total_elapsed_sec'), '.1f')} |",
                f"| ControlRandomizedLSM-4D | {_fmt_num(s2a.get('lsm_reg_price'), '.5f')} | {_fmt_num(oos.get('lsm', {}).get('price'), '.5f')} ± {_fmt_num(oos.get('lsm', {}).get('std_err'), '.5f')} | {_fmt_num(s2a.get('lsm_fit_sec'), '.1f')} |",
                f"| Static Guaranteed | N/A | {_fmt_num(oos.get('static', {}).get('price'), '.5f')} ± {_fmt_num(oos.get('static', {}).get('std_err'), '.5f')} | N/A |",
                "",
            ]
        )

    # Stage 2b
    if "stage2b" in metrics:
        s2b = metrics["stage2b"]
        oos = s2b.get("oos", {})
        lines.extend(
            [
                "## Stage 2b: 5D Heston + Hull-White + CIR Stochastic Mortality",
                "",
                "| Model | Inception Price (Norm) | OOS Lower Bound ± SE | Runtime (s) |",
                "|---|---:|---:|---:|",
                f"| BackwardQVIPINN-5D | {_fmt_num(s2b.get('pinn_price'), '.5f')} | {_fmt_num(oos.get('pinn', {}).get('price'), '.5f')} ± {_fmt_num(oos.get('pinn', {}).get('std_err'), '.5f')} | {_fmt_num(s2b.get('pinn_history', {}).get('total_elapsed_sec'), '.1f')} |",
                f"| ControlRandomizedLSM-5D | {_fmt_num(s2b.get('lsm_reg_price'), '.5f')} | {_fmt_num(oos.get('lsm', {}).get('price'), '.5f')} ± {_fmt_num(oos.get('lsm', {}).get('std_err'), '.5f')} | {_fmt_num(s2b.get('lsm_fit_sec'), '.1f')} |",
                f"| Static Guaranteed | N/A | {_fmt_num(oos.get('static', {}).get('price'), '.5f')} ± {_fmt_num(oos.get('static', {}).get('std_err'), '.5f')} | N/A |",
                "",
            ]
        )

    # Hedging Summary
    hedging_rows = _build_hedging_rows(metrics)
    if hedging_rows:
        lines.extend(
            [
                "## Dynamic Hedging Backtest Summary (Discounted P&L in bps of $A_0$, funded at $V_0$)",
                "",
                "| Stage | Strategy | Mean (bps) | Std (bps) | RMSE (bps) | CVaR 95% (bps) | Std Red. vs Cash (%) | Std Red. vs Fund (%) |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in hedging_rows:
            lines.append(
                f"| {r['stage']} | `{r['strategy']}` | {_fmt_num(r['mean_bps'], '.1f')} | "
                f"{_fmt_num(r['std_bps'], '.1f')} | {_fmt_num(r['rmse_bps'], '.1f')} | "
                f"{_fmt_num(r['cvar_95_bps'], '.1f')} | {_fmt_num(r['std_reduction_pct'], '.1f')} | "
                f"{_fmt_num(r['std_reduction_vs_fund_pct'], '.1f')} |"
            )
        lines.append("")

    # Stage 3: PINO & Solvency II
    if "stage3" in metrics:
        s3 = metrics["stage3"]
        us = s3.get("unseen_summary", {})
        lines.extend(
            [
                "## Stage 3: Parameter-Conditioned FiLM-PINO & Solvency II Benchmark",
                "",
                f"- **Unseen LHS Generalization ($N={us.get('n_unseen', 0)}$ contracts vs 4D LSM):** "
                f"median `{_fmt_num(us.get('median_err_bps'), '.2f')}` bps, "
                f"mean abs `{_fmt_num(us.get('mean_err_bps'), '.2f')}` bps, "
                f"mean signed `{_fmt_num(us.get('mean_signed_err_bps'), '+.2f')}` bps, "
                f"max `{_fmt_num(us.get('max_err_bps'), '.2f')}` bps.",
                "",
            ]
        )

        ff = s3.get("fair_fee_demo", [])
        if ff:
            lines.extend(
                [
                    "### Fair-Fee Solver Verification ($V(0; \\alpha^*) = 1.0$)",
                    "",
                    "| $g$ | Age $x_0$ | Fair Fee $\\alpha^*$ (bps) | $V(0; \\alpha^*)$ | Residual (bps) |",
                    "|---:|---:|---:|---:|---:|",
                ]
            )
            for row in ff:
                lines.append(
                    f"| {_fmt_num(row.get('g'), '.2f')} | {_fmt_num(row.get('x0'), '.1f')} | "
                    f"{_fmt_num(row.get('fair_alpha_bps'), '.1f')} | {_fmt_num(row.get('v_at_fair_alpha'), '.5f')} | "
                    f"{_fmt_num(row.get('residual_bps'), '.2f')} |"
                )
            lines.append("")

        s2 = s3.get("solvency2", {})
        if s2:
            scr = s2.get("scr_metrics", {})
            bg = s2.get("base_greeks", {})
            po = s2.get("pino_price_only", {})
            pg = s2.get("pino_with_greeks") or {}
            nmc = s2.get("nmc_benchmark") or {}

            lines.extend(
                [
                    f"### Solvency II Balance-Sheet Stress Test ({s2.get('n_policies', 0):,} Policies × {s2.get('n_scenarios', 0):,} Scenarios = {s2.get('total_valuations', 0):,} Valuations)",
                    "",
                    f"- **Stress Definition:** {s2.get('stress_horizon_label', 'Instantaneous 1-year-calibrated shock at t=0')}",
                    f"- **Base Fund AUM ($W_0$):** `${_fmt_num(s2.get('base_fund_aum', s2.get('base_nav')), ',.2f')}`",
                    f"- **Base Contract Value ($V_0$):** `${_fmt_num(s2.get('base_contract_value', s2.get('base_nav')), ',.2f')}`",
                    f"- **Base Net Guarantee Liability ($V_0 - W_0$):** `${_fmt_num(s2.get('base_net_guarantee_liability'), ',.2f')}`",
                    f"- **99.5% VaR SCR (Net Loss):** `${_fmt_num(scr.get('var_995'), ',.2f')}` (`{_fmt_num(scr.get('scr_pct_of_aum', scr.get('scr_pct_of_base')), '.2f')}%` of AUM, bootstrap SE `${_fmt_num(scr.get('bootstrap_var_995_se'), ',.0f')}`)",
                    f"- **99.5% Expected Shortfall (CVaR):** `${_fmt_num(scr.get('cvar_995'), ',.2f')}` (`{_fmt_num(scr.get('cvar_995_pct_of_aum'), '.2f')}%` of AUM)",
                    f"- **99% Expected Shortfall (CVaR):** `${_fmt_num(scr.get('cvar_99'), ',.2f')}`",
                    f"- **Loss–Equity Shock Correlation ($\\mathrm{{corr}}(\\Delta(V-W), S_{{mult}})$):** `{_fmt_num(s2.get('loss_s_mult_corr'), '.3f')}`",
                    f"- **Base Portfolio Greeks:** Notional Delta `${_fmt_num(bg.get('total_delta_notional'), ',.2f')}`, "
                    f"Vega_v `${_fmt_num(bg.get('total_vega_v'), ',.2f')}`, Rho `${_fmt_num(bg.get('total_rho'), ',.2f')}`",
                    "",
                    "### Wall-Clock Runtime & Speedup (Measured vs Extrapolated, Fair LSM Nested MC)",
                    "",
                    "| Engine | Mode | Timing Basis | Full Balance-Sheet Time (s) | Throughput (val/s) | Speedup vs Nested MC |",
                    "|---|---|---|---:|---:|---:|",
                    f"| FiLM-PINO GPU | Prices Only (Inference) | **Measured** (all {po.get('total_valuations', 0):,} valuations) | {_fmt_num(po.get('elapsed_sec'), '.3f')} | {_fmt_num(po.get('throughput_val_per_sec'), ',.0f')} | {_fmt_num(s2.get('speedup_price_only'), ',.1f')}× |",
                ]
            )
            if s2.get("pino_train_elapsed_sec") is not None:
                e2e_sec = float(po.get("elapsed_sec", 0.0)) + float(s2["pino_train_elapsed_sec"])
                lines.append(
                    f"| FiLM-PINO GPU | Train + 10M Prices | **Measured** ({_fmt_num(s2['pino_train_elapsed_sec'], '.1f')} s train + {_fmt_num(po.get('elapsed_sec'), '.3f')} s eval) | {_fmt_num(e2e_sec, '.2f')} | {_fmt_num(po.get('total_valuations', 0) / max(e2e_sec, 1e-12), ',.0f')} | {_fmt_num(s2.get('speedup_end_to_end_incl_training'), ',.1f')}× |"
                )
            if pg:
                basis = (
                    f"**Extrapolated** from {pg.get('measured_valuations', 0):,} measured valuations ({_fmt_num(pg.get('measured_elapsed_sec'), '.3f')} s)"
                    if pg.get("is_extrapolated")
                    else f"**Measured** (all {pg.get('measured_valuations', 0):,} valuations)"
                )
                lines.append(
                    f"| FiLM-PINO GPU | Prices + Autodiff Greeks | {basis} | {_fmt_num(pg.get('estimated_full_sec'), '.3f')} | "
                    f"{_fmt_num(pg.get('throughput_val_per_sec'), ',.0f')} | {_fmt_num(s2.get('speedup_with_greeks'), ',.1f')}× |"
                )
            if nmc:
                lines.append(
                    f"| Nested MC | Prices Only ({nmc.get('inner_paths', 0)} inner paths) | **Extrapolated** from {nmc.get('measured_valuations', 0):,} measured valuations ({_fmt_num(nmc.get('measured_elapsed_sec'), '.3f')} s) | "
                    f"{_fmt_num(nmc.get('extrapolated_target_sec'), ',.1f')} | {_fmt_num(nmc.get('throughput_val_per_sec'), ',.1f')} | 1.0× |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate_report(metrics_path: str | Path = "results/metrics.json", out_dir: str | Path = "results/tables") -> dict[str, Path]:
    """Read metrics.json and write stage_summary.csv, hedging_summary.csv, pino_unseen.csv, and summary.md."""
    m_path = Path(metrics_path)
    if not m_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {m_path}")
    with m_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    t_dir = Path(out_dir)
    t_dir.mkdir(parents=True, exist_ok=True)

    stage_csv = _write_csv(
        t_dir / "stage_summary.csv",
        [
            "stage",
            "dim",
            "model",
            "inception_price_norm",
            "inception_price_usd",
            "ref_price_norm",
            "err_bps",
            "oos_price_norm",
            "oos_se_norm",
            "elapsed_sec",
        ],
        _build_stage_summary_rows(metrics),
    )

    hedging_csv = _write_csv(
        t_dir / "hedging_summary.csv",
        [
            "stage",
            "dim",
            "strategy",
            "mean_bps",
            "std_bps",
            "rmse_bps",
            "mae_bps",
            "q05_bps",
            "cvar_95_bps",
            "cvar_99_bps",
            "std_reduction_pct",
            "std_reduction_vs_fund_pct",
            "n_paths",
        ],
        _build_hedging_rows(metrics),
    )

    pino_csv = _write_csv(
        t_dir / "pino_unseen.csv",
        [
            "policy_idx",
            "alpha",
            "g",
            "kappa",
            "x0",
            "rho_sv",
            "pino_norm",
            "lsm_norm",
            "lsm_se_norm",
            "pino_dollars",
            "lsm_dollars",
            "err_bps",
            "signed_err_bps",
        ],
        _build_pino_unseen_rows(metrics),
    )

    summary_md = t_dir / "summary.md"
    summary_md.write_text(_render_markdown(metrics), encoding="utf-8")

    return {
        "stage_summary_csv": stage_csv,
        "hedging_summary_csv": hedging_csv,
        "pino_unseen_csv": pino_csv,
        "summary_md": summary_md,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate CSV and Markdown reports from PinnSurance metrics.json.")
    parser.add_argument("--metrics", type=str, default="results/metrics.json", help="Path to metrics.json.")
    parser.add_argument("--out-dir", type=str, default="results/tables", help="Output directory for tables and summary.md.")
    args = parser.parse_args(argv)

    outputs = generate_report(args.metrics, args.out_dir)
    for name, path in outputs.items():
        print(f"Wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
