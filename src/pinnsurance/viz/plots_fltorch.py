"""Figure 8: benchmark summary for the fltorch Levenberg-Marquardt solvers.

Generates a 2x2 summary figure at 300 DPI using pure matplotlib and the
Okabe-Ito colorblind-safe palette from ``pinnsurance.viz.plots``:
    - (a) 2D Fine-Grid FD Verification (Adam vs fltorch FP64 LM)
    - (b) Interior PDE RMSE across 2D / 4D / 5D (log scale) + plain QVI-PINN dual gaps
    - (c) 10D PINO unseen LSM-relative error by version, paired verdicts and own-policy breaches
    - (d) 4D Heston + Hull-White Annual Ratchet GMWB pricing curves, ratchet-minus-plain inset
      and dual inclusion status

The 2D reference is a fine-grid finite-difference solution, not an exact one; see
``FD_REFERENCE_NOTE`` for its measured discretization error. "10D PINO" counts the network
inputs: 4 states (stochastic W, v, r and the piecewise-constant guarantee A), time tau, 4 contract
and policyholder parameters (alpha, g, kappa, x0) and the equity-variance correlation rho_sv.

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
from scipy.stats import norm

from pinnsurance.viz.plots import OKABE_ITO, _PUBLICATION_RC, _save_fig

# Measured with FD2DSolver on the default plain GMWB contract. The surface maximum is taken over
# the 51x31 (w, a) evaluation grid that the benchmarks use for ``surface_err_max_bps``.
FD_REFERENCE_NOTE = (
    "Fine-grid 2D FD is a numerical reference, not an exact solution. On the standard "
    "161×51×40 (w × a × τ) grid, the plain GMWB price differs by -0.17 bps at inception vs "
    "Richardson extrapolation with an assumed order of 2 (a sensitivity estimate, not a proven error "
    "bound), and by at most 0.79 bps over the (w, a) surface vs a 321×101×80 grid."
)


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


def pino_reference_decomposition(rows: Any) -> dict[str, Any]:
    """Signed differences ``pino_norm - lsm_norm`` with z-scores, for a lower-bound reference.

    The reference of each row is a Monte Carlo policy value, so the true price cannot lie below it
    except by sampling error. Differences below it are therefore pricing failures, while those
    above it are not. The Bonferroni count uses a two-sided 5% family-wise level.
    """
    usable = []
    for i, row in enumerate(rows or []):
        if not isinstance(row, Mapping):
            continue
        price, ref, se = (_as_float(row.get(k)) for k in ("pino_norm", "lsm_norm", "lsm_se_norm"))
        if price is not None and ref is not None and se is not None and se > 0.0:
            usable.append((int(row.get("policy_idx", i)), 1e4 * (price - ref), (price - ref) / se))
    if not usable:
        return {}
    idx = [u[0] for u in usable]
    diff, z = (np.asarray([u[j] for u in usable], dtype=np.float64) for j in (1, 2))
    z_bonf = float(norm.ppf(1.0 - 0.05 / (2.0 * len(usable))))
    worst = int(np.argmin(diff))
    return {
        "n": len(usable),
        "mean_bps": float(np.mean(diff)),
        "mae_bps": float(np.mean(np.abs(diff))),
        "rmse_bps": float(np.sqrt(np.mean(diff**2))),
        "n_below_own_2se": int(np.sum(z < -2.0)),
        "n_below_own_bonferroni": int(np.sum(z < -z_bonf)),
        "n_above_own_2se": int(np.sum(z > 2.0)),
        "bonferroni_z": z_bonf,
        # The most underpriced contract, which need not have the most extreme z-score.
        "worst_policy_idx": idx[worst],
        "worst_diff_bps": float(diff[worst]),
        "worst_z_score": float(z[worst]),
        "failing_2se_indices": [i for i, s in zip(idx, z) if s < -2.0],
        "failing_bonferroni_indices": [i for i, s in zip(idx, z) if s < -z_bonf],
    }


def _rebase_on_own_oos(rows: Any, v4_rows: Any) -> list[dict[str, Any]]:
    """Copy ``rows`` with the v4 own-policy OOS value of the same contract as reference."""
    by_idx = {r.get("policy_idx", i): r for i, r in enumerate(v4_rows or []) if isinstance(r, Mapping)}
    out = []
    for i, row in enumerate(rows or []):
        if not isinstance(row, Mapping):
            continue
        ref = by_idx.get(row.get("policy_idx", i))
        if ref is None or ref.get("pino_oos_norm") is None or not _same_contract(row, ref):
            continue
        out.append({
            **row, "policy_idx": row.get("policy_idx", i),
            "lsm_norm": ref["pino_oos_norm"], "lsm_se_norm": ref.get("pino_oos_se_norm"),
        })
    return out


def pino_own_oos_comparison(rows_by_version: Mapping[str, Any]) -> dict[str, Any]:
    """Compare PINO prices with the v4 own-policy OOS value; empty when it was not recorded.

    ``v4_vs_own_oos`` isolates the v4 value-function error from policy suboptimality.
    ``common_reference`` measures every version against that same reference, with paired changes
    in absolute error (negative: the first version is closer).
    """
    v4_rows = rows_by_version.get("v4")
    rebased = {v: _rebase_on_own_oos(rows, v4_rows) for v, rows in rows_by_version.items() if rows}
    stats = {v: s for v, s in ((v, pino_reference_decomposition(r)) for v, r in sorted(rebased.items())) if s}
    if "v4" not in stats:
        return {}
    paired = {}
    for new, old in (("v4", "v3"), ("v4", "v2"), ("v3", "v2")):
        if new in stats and old in stats:
            pair = _paired_pino_comparison(rebased[new], rebased[old], None)
            paired[f"{new}_vs_{old}"] = {
                "n_pairs": pair["n_pairs"],
                "paired_abs_diff_mean_bps": pair["paired_abs_diff_mean_bps"],
                "paired_abs_diff_se_bps": pair["paired_abs_diff_se_bps"],
                "n_wins": pair["n_v3_wins"],
            }
    return {
        "v4_vs_own_oos": stats["v4"],
        "common_reference": {
            "reference": "PINO v4 own-policy OOS value (Monte Carlo lower bound)",
            "caveat": "The reference policy comes from the v4 network, so it is not neutral between versions.",
            "versions": stats,
            "ranking_by_rmse": sorted(stats, key=lambda v: stats[v]["rmse_bps"]),
            "paired": paired,
        },
    }


def pino_certificate_provenance(v4: Any) -> dict[str, Any]:
    """State which contracts the stored v4 dual certificates cover; empty without certificates.

    ``is_current`` requires every row to name an ``eval_index`` whose parameters match that contract
    of the current evaluation. Certificates without this link are historical: their policy numbers
    must not be read as positions in the current evaluation.
    """
    v4 = _mapping_or_empty(v4)
    cert = _mapping_or_empty(v4.get("dual_certificates"))
    rows = [r for r in cert.get("rows") or [] if isinstance(r, Mapping)]
    if not rows:
        return {}
    by_idx = {
        r.get("policy_idx", i): r
        for i, r in enumerate(v4.get("unseen_policies") or []) if isinstance(r, Mapping)
    }

    def matches(row: Mapping[str, Any]) -> bool:
        policy, psi = by_idx.get(row.get("eval_index")), row.get("psi")
        if row.get("eval_index") is None or policy is None or psi is None or len(psi) != len(_PAIR_KEYS):
            return False
        want = [_as_float(policy.get(k)) for k in _PAIR_KEYS]
        return None not in want and bool(np.allclose(np.asarray(psi, float), want, rtol=1e-9, atol=1e-12))

    hashes = sorted({str(r["checkpoint_sha256"]) for r in rows if r.get("checkpoint_sha256")})
    evaluated = v4.get("checkpoint_sha256")
    same_model = evaluated is None or not hashes or hashes == [evaluated]
    is_current = all(map(matches, rows)) and same_model
    out = {
        "is_current": is_current,
        "n_certs": len(rows),
        "n_eval": len(by_idx),
        "eval_indices": [r.get("eval_index") for r in rows],
        "n_outer": _first_present(cert, ("n_outer",), rows[0].get("n_outer")),
        "n_oos": cert.get("n_oos"),
        "mean_gap_bps": _as_float(cert.get("mean_gap_bps")),
        "mean_ci95_gap_bps": _as_float(cert.get("mean_ci95_gap_bps")),
        "checkpoint_sha256": hashes[0] if len(hashes) == 1 else None,
    }
    settings = [f"n_outer={out['n_outer']}"] if out["n_outer"] is not None else []
    settings += [f"n_oos={out['n_oos']:,}"] if out["n_oos"] is not None else []
    settings += [f"checkpoint sha256 {hashes[0][:12]}"] if len(hashes) == 1 else []
    detail = f" ({', '.join(settings)})" if settings else ""
    if is_current:
        scope = (
            "all of them" if len(rows) >= len(by_idx)
            else "chosen with the most underpriced contracts first, so not a representative sample"
        )
        out["text"] = f"Current cohort: {len(rows)} of {len(by_idx)} evaluated contracts, {scope}{detail}."
    else:
        reason = "eval_index is absent" if any(r.get("eval_index") is None for r in rows) else (
            "parameters differ" if same_model else "the checkpoint has changed"
        )
        out["text"] = (
            f"Historical cohort: {len(rows)} contracts from an earlier run ({reason}), not matched to the "
            f"{len(by_idx)} currently evaluated contracts{detail}."
        )
    return out


def enrich_pino_v3_metrics(
    fltorch_metrics: Mapping[str, Any] | None,
    base_metrics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return a copy of ``fltorch_metrics`` with v2/v3 error statistics and their pairing.

    v2 comes from ``base_metrics["stage3"]``. A v4 block with own-policy OOS values also gains
    :func:`pino_own_oos_comparison`. Without its per-policy rows, any previously
    stored ``v2_ref`` and ``paired_comparison`` values are kept. Inputs are not modified.
    """
    out = dict(_mapping_or_empty(fltorch_metrics))
    v4 = _mapping_or_empty(out.get("pino_v4"))
    own = pino_own_oos_comparison({
        "v4": v4.get("unseen_policies"),
        **{v: v4.get(f"{v}_unseen_policies") for v in ("v2", "v3")},
    })
    if own:
        out["pino_v4"] = {**v4, **own}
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
    verdict = _paired_verdict(paired)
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


def _paired_verdict(paired: Mapping[str, Any] | None, reference: str = "v2") -> str | None:
    """Verdict phrase from a two-standard-error rule, or ``None`` without paired data."""
    paired = _mapping_or_empty(paired)
    mean = _as_float(paired.get("paired_abs_diff_mean_bps"))
    se = _as_float(paired.get("paired_abs_diff_se_bps"))
    n = int(_as_float(paired.get("n_pairs")) or 0)
    if mean is None or se is None or n < 2:
        return None
    if n < 5:
        return f"not separable from {reference} with so few contracts"
    if abs(mean) <= 2.0 * se:
        return f"statistically indistinguishable from {reference}"
    adj = "lower" if mean < 0.0 else "higher"
    # Three pairwise comparisons (v4-v2, v4-v3, v3-v2): two-sided Bonferroni alpha=0.05/3 (|t|>=2.394).
    suffix = " (fails 3-way Bonferroni)" if se > 0.0 and abs(mean) <= 2.40 * se else ""
    return f"shows {adj} LSM-rel. err than {reference}{suffix}"


def _paired_note(version: str, reference: str, paired: Mapping[str, Any] | None) -> str:
    """Compact figure annotation for one paired comparison of absolute errors."""
    verdict = _paired_verdict(paired, reference)
    if verdict is None:
        return f"{version} vs {reference}: no paired data"
    assert isinstance(paired, Mapping)
    n = int(paired["n_pairs"])
    wins = paired.get("n_v4_wins", paired.get("n_v3_wins"))
    rate = f", wins {wins}/{n} ({wins / n:.0%})" if wins is not None else ""
    verb = "" if verdict.startswith("shows ") else "is "
    return (
        f"{version} {verb}{verdict}: Δ|error| = {paired['paired_abs_diff_mean_bps']:+.1f} ± "
        f"{paired['paired_abs_diff_se_bps']:.1f} bps (SE){rate}"
    )


def format_pino_v3_verdict(paired: Mapping[str, Any] | None) -> str:
    """One-sentence v3-vs-v2 conclusion computed from ``paired_comparison``."""
    verdict = _paired_verdict(paired)
    if verdict is None:
        return "No paired v2/v3 comparison is available, so no accuracy claim is made for FiLM-PINO v3."
    assert isinstance(paired, Mapping)
    n = int(paired["n_pairs"])
    verb = "" if verdict.startswith("shows ") else "is "
    text = (
        f"FiLM-PINO v3 {verb}{verdict} overall: the paired change in absolute error is "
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
        "point": _as_float(raw.get("point_estimate")),
    }


def plain_seed_inclusion(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Compare each plain model with the shared primary-model bracket of its dimension."""
    rows = []
    for dim in ("2d", "4d", "5d"):
        bounds = primal_dual_interval((metrics.get("dual_fl") or {}).get(dim))
        lo, hi = bounds.get("lb_95"), bounds.get("ub_95")
        if lo is None or hi is None or lo > hi:
            continue
        per_seed = (metrics.get("pinn" + dim) or {}).get("per_seed") or {}
        for seed, entry in sorted(per_seed.items(), key=lambda item: int(item[0])):
            price = _as_float(entry.get("pinn_price"))
            own = _as_float(entry.get("oos_price"))
            if own is None:
                own = _as_float(((entry.get("oos") or {}).get("pinn") or {}).get("price"))
            if price is None:
                continue
            rows.append(dict(dim=dim, seed=int(seed), price=price, own_oos=own,
                             pinn_minus_own_oos_bps=None if own is None else 1e4 * (price - own),
                             lb_95=lo, ub_95=hi, inside_ci95=lo <= price <= hi,
                             outside_bps=1e4 * (price - min(hi, max(lo, price)))))
    return {"n_inside": sum(r["inside_ci95"] for r in rows), "n_total": len(rows), "rows": rows}


def sr26_rows(metrics: Mapping[str, Any]) -> list[list[Any]]:
    """Keep the Greek counts separate from the validation gates, which also include PDE checks."""
    rows = []
    for models in (metrics.get("sr26_2_multi_period") or {}).get("models", {}).values():
        for name, record in models.items():
            summary = record["summary"]
            counts = [summary[key]["n_violations"] for key in ("delta", "gamma", "va")]
            gates = ["PASS" if record[key] else "FAIL" for key in ("passed_all_gates_99pct", "passed_all_gates")]
            rows.append([name, *counts, *gates])
    return rows


def dual_inclusion_status(interval: Mapping[str, Any]) -> str:
    """Position of the point estimate relative to the 95% interval; empty when either is missing."""
    point, lo, hi = (_as_float(interval.get(k)) for k in ("point", "lb_95", "ub_95"))
    if point is None or lo is None or hi is None:
        return ""
    if point > hi:
        return f"PINN {1e4 * (point - hi):+.1f} bps vs UB_95"
    if point < lo:
        return f"PINN {1e4 * (point - lo):+.1f} bps vs LB_95"
    return "INSIDE CI95"


def ratchet_dual_interval(r4d: Any) -> dict[str, Any]:
    """4D ratchet dual interval, using the ratchet's own-policy OOS price as lower bound."""
    r4d = _mapping_or_empty(r4d)
    primal = _first_present(r4d, ("fl_4d_ratchet_oos", "fl_4d_fd_policy_oos"))
    out = primal_dual_interval(r4d.get("fl_4d_ratchet_dual"), primal)
    if out and out["point"] is None:
        per_seed = _mapping_or_empty(r4d.get("per_seed"))
        # The top-level price can be a seed mean, which the bound of one seed does not bracket.
        owner = _mapping_or_empty(per_seed.get(str(out["seed"]))) if out["seed"] is not None else {}
        if not owner and len(per_seed) <= 1:
            owner = r4d
        out["point"] = _as_float(owner.get("fl_4d_ratchet_price"))
    return out


def ratchet_dual_by_seed(r4d: Any) -> dict[str, dict[str, Any]]:
    """Dual interval of every seed that recorded one, in seed order."""
    per_seed = _mapping_or_empty(_mapping_or_empty(r4d).get("per_seed"))
    out = {}
    for key in sorted(per_seed, key=int):
        entry = _mapping_or_empty(per_seed[key])
        interval = primal_dual_interval(entry.get("fl_4d_ratchet_dual"), entry.get("fl_4d_ratchet_oos"))
        if interval:
            if interval["point"] is None:
                interval["point"] = _as_float(entry.get("fl_4d_ratchet_price"))
            out[key] = interval
    return out


def ratchet_dominance(ratchet: Any, plain: Any) -> dict[str, Any]:
    """Count grid points where the ratchet is priced below the same contract without it."""
    diff = 1e4 * (np.asarray(ratchet, dtype=np.float64) - np.asarray(plain, dtype=np.float64)).reshape(-1)
    if not diff.size or not np.isfinite(diff).all():
        raise ValueError("ratchet and plain values must be nonempty and finite")
    return {
        "n_violations": int(np.sum(diff < 0.0)),
        "worst_violation_bps": float(min(diff.min(), 0.0)),
        "n_grid": int(diff.size),
    }


# ---------------------------------------------------------------------------
# Panel (a): 2D Fine-Grid FD Verification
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
    title = "(a) 2D Fine-Grid FD Verification (Adam vs fltorch FP64 LM)"
    adam_ref = fltorch_metrics.get("adam_ref") if isinstance(fltorch_metrics.get("adam_ref"), Mapping) else {}
    adam_vals = _extract_2d_fd_metrics(base_metrics.get("stage1") if isinstance(base_metrics.get("stage1"), Mapping) else None)
    if adam_vals is None:
        adam_vals = _extract_2d_fd_metrics(adam_ref.get("2d") if isinstance(adam_ref, Mapping) else None)
    else:
        fallback_adam = _extract_2d_fd_metrics(adam_ref.get("2d") if isinstance(adam_ref, Mapping) else None)
        if fallback_adam is not None:
            adam_vals = [a if a is not None else b for a, b in zip(adam_vals, fallback_adam)]

    pinn2d = _mapping_or_empty(fltorch_metrics.get("pinn2d"))
    fl_vals = _extract_2d_fd_metrics(pinn2d)
    seed_vals = [
        vals for vals in map(_extract_2d_fd_metrics, _mapping_or_empty(pinn2d.get("per_seed")).values())
        if vals is not None
    ]
    primary = pinn2d.get("primary_seed")
    fl_tag = "fltorch LM" + (f", seed {primary}" if primary is not None else "")

    series: list[tuple[str, str, list[float | None]]] = []
    if adam_vals is not None:
        series.append(("BackwardQVIPINN (Adam)", OKABE_ITO["orange"], adam_vals))
    if fl_vals is not None:
        series.append((f"FLBackwardQVIPINN ({fl_tag})", OKABE_ITO["blue"], fl_vals))

    if not series:
        _draw_missing_panel(ax, title, "No 2D FD verification data")
        return

    categories = ["Inception Err", "Surface Median", "Surface Max"]
    x = np.arange(len(categories), dtype=np.float64)
    n_s = len(series)
    width = 0.34 if n_s == 2 else 0.46
    # Min-max range over training seeds, drawn on the bars of the primary seed.
    spread: list[tuple[float, float] | None] = [None] * len(categories)
    if len(seed_vals) >= 2 and fl_vals is not None:
        for i in range(len(categories)):
            found = [v[i] for v in seed_vals if v[i] is not None]
            if len(found) >= 2 and fl_vals[i] is not None:
                spread[i] = (min(found), max(found))
    all_pos = [v for _, _, vals in series for v in vals if v is not None]
    all_pos += [s[1] for s in spread if s is not None]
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
        if vals is not fl_vals or not any(spread):
            _annotate_bars(ax, bars, vals, _fmt_bps, offset)
            continue
        first = True
        for bar, val, rng in zip(bars, vals, spread):
            if val is None:
                continue
            x_mid, text, top = bar.get_x() + 0.5 * bar.get_width(), _fmt_bps(val), val
            if rng is not None:
                ax.vlines(x_mid, *rng, color="#222222", lw=1.3, zorder=5,
                          label=f"Min–max over {len(seed_vals)} seeds" if first else None)
                ax.hlines(rng, x_mid - 0.05, x_mid + 0.05, color="#222222", lw=1.3, zorder=5)
                text += f"\n[{_fmt_bps(rng[0])}–{_fmt_bps(rng[1])}]"
                top, first = max(top, rng[1]), False
            ax.text(x_mid, top + offset, text, ha="center", va="bottom", fontsize=7.4, fontweight="semibold")

    ax.set_ylim(0.0, max_v * 1.32)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Error vs Fine-Grid 2D FD (bps)")
    # The measured error belongs to the standard grid; other modes use a different one.
    if _first_present(_mapping_or_empty(fltorch_metrics.get("meta")), ("mode",)) == "standard":
        ax.set_xlabel(
            "FD reference: 161×51×40 grid. Richardson sensitivity at inception ~0.17 bps\n"
            "(2nd order assumed, not a proven error bound)",
            fontsize=7.6,
        )
    ax.set_title(title)
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: labels[i].startswith("Min–max"))
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", frameon=True, fontsize=8.0)


# ---------------------------------------------------------------------------
# Panel (b): Interior PDE RMSE (Log Scale)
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


def _max_pde_change_pct(adam: Any, lm: Any) -> float | None:
    """Percentage change of the largest per-period PDE RMSE from Adam to LM."""
    vals = []
    for raw in (_mapping_or_empty(adam), _mapping_or_empty(lm)):
        sources = (raw, *(_mapping_or_empty(raw.get(k)) for k in ("pinn_history", "history", "metrics")))
        vals.append(next((v for v in (_as_float(s.get("max_pde_rmse")) for s in sources) if v), None))
    return None if None in vals else 100.0 * (vals[1] / vals[0] - 1.0)


def _pde_change_badge(adam: float, lm: float, max_change_pct: float | None = None) -> tuple[str, str]:
    """Badge text and color for the change in PDE RMSE from Adam to LM.

    Green is reserved for a lower mean without a higher maximum. A higher mean is always
    vermillion, and a mixed result orange.
    """
    pct = 100.0 * (lm / adam - 1.0)
    if abs(pct) < 0.05:
        text, color = "no change", "grey"
    elif pct > 0.0:
        text, color = f"{pct:+.1f}% higher", "vermillion"
    else:
        ratio = adam / lm
        if ratio >= 1e4:
            text = f"{ratio:.1e}x lower"
        elif ratio >= 10.0:
            text = f"{ratio:,.0f}x lower"
        else:
            text = f"{ratio:.1f}x lower"
        color = "green"
        if ratio < 1.05:
            text = f"{pct:+.1f}% lower"
    if max_change_pct is not None:
        text += f"\nmax PDE {max_change_pct:+.1f}%"
        if color == "green" and max_change_pct > 0.0:
            color = "orange"
    return text, OKABE_ITO[color]


def _plot_panel_b_pde_residuals(
    ax: matplotlib.axes.Axes,
    fltorch_metrics: Mapping[str, Any],
    base_metrics: Mapping[str, Any],
    upgrades_metrics: Mapping[str, Any] | None = None,
) -> None:
    title = "(b) Interior PDE RMSE: Adam vs FL-LM"
    checks = sr26_rows(fltorch_metrics)
    if checks:
        violations = sum(sum(row[1:4]) for row in checks)
        verdict = "PASS" if all(row[-1] == "PASS" for row in checks) else "FAIL"
        title += f"\nStored SR 26-2 ({len(checks)} checkpoints): {violations} Greek violations, strict {verdict}"
    adam_ref = fltorch_metrics.get("adam_ref") if isinstance(fltorch_metrics.get("adam_ref"), Mapping) else {}
    specs = [
        ("2D BS", "stage1", "2d", "pinn2d"),
        ("4D Heston+HW", "stage2a", "4d", "pinn4d"),
        ("5D Mortality", "stage2b", "5d", "pinn5d"),
    ]

    rows: list[tuple[str, float | None, float | None, float | None]] = []
    for label, stage_key, ref_key, fl_key in specs:
        adam_val = _extract_pde_rmse(base_metrics.get(stage_key) if isinstance(base_metrics.get(stage_key), Mapping) else None)
        if adam_val is None and isinstance(adam_ref, Mapping):
            adam_val = _extract_pde_rmse(adam_ref.get(ref_key) if isinstance(adam_ref.get(ref_key), Mapping) else None)
        fl_val = _extract_pde_rmse(fltorch_metrics.get(fl_key) if isinstance(fltorch_metrics.get(fl_key), Mapping) else None)
        if (adam_val is not None and adam_val > 0.0) or (fl_val is not None and fl_val > 0.0):
            max_change = _max_pde_change_pct(base_metrics.get(stage_key), fltorch_metrics.get(fl_key))
            rows.append((label, adam_val, fl_val, max_change))

    if not rows:
        _draw_missing_panel(ax, title, "No PDE residual RMSE data")
        return

    x = np.arange(len(rows), dtype=np.float64)
    width = 0.34
    adam_vals = [r[1] if (r[1] is not None and r[1] > 0.0) else np.nan for r in rows]
    fl_vals = [r[2] if (r[2] is not None and r[2] > 0.0) else np.nan for r in rows]

    # Work in axis-height fractions of the log range so that the value labels, the ratio
    # badges and the legend stay separate whatever the number of decades: bars end at 0.62,
    # two-line badges span about 0.68 to 0.79, and the legend starts above 0.84.
    pos_vals = [v for v in (adam_vals + fl_vals) if np.isfinite(v) and v > 0.0]
    y_lo = min(pos_vals) * 0.3
    decades = float(np.log10(max(pos_vals) / y_lo)) / 0.62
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
        for bar, v, a_v, row in zip(bars_f, fl_vals, adam_vals, rows):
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
                badge, badge_color = _pde_change_badge(a_v, v, row[3])
                top_y = max(a_v, v) * badge_gap
                ax.text(
                    bar.get_x(),
                    top_y,
                    badge,
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color=badge_color,
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.9, edgecolor=badge_color),
                )

    ax.set_yscale("log")
    ax.set_ylim(y_lo, y_lo * 10.0**decades)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylabel("Mean PDE Residual RMSE (log scale)")
    gaps = _extract_dual_gap_lines(fltorch_metrics, upgrades_metrics or {})
    if gaps:
        # These bounds belong to the plain QVI-PINNs of this panel, not to the PINO in (c).
        ax.set_xlabel(f"Plain QVI-PINN primal-dual 95% gap, Adam → LM (bps)\n{' | '.join(gaps)}", fontsize=7.6)
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)


# ---------------------------------------------------------------------------
# Panel (c): 10D PINO Unseen Error by Version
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


def _count_unseen(raw: Any) -> int | None:
    """Number of unseen contracts behind one version's error statistics."""
    raw = _mapping_or_empty(raw)
    rows = raw.get("unseen_policies")
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)) and len(rows):
        return len(rows)
    n = _as_float(_mapping_or_empty(raw.get("unseen_summary", raw)).get("n_unseen"))
    return int(n) if n else None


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
            lines.append(f"{label}: {gap_base:.1f} → {gap_fl:.1f}")
    return lines


def _plot_panel_c_pino_unseen(
    ax: matplotlib.axes.Axes,
    fltorch_metrics: Mapping[str, Any],
    base_metrics: Mapping[str, Any],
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
    if v4:
        v1_vals = None
        v2_raw = pino_v3.get("v2_ref") or v2_raw
    v2_vals = _extract_pino_summary(v2_raw if isinstance(v2_raw, Mapping) else None)
    v3_vals = _extract_pino_summary(pino_v3)
    # The newest version's sample size; v4 runs reprice v2 and v3 on the same contracts.
    n_unseen = _count_unseen(v4) or _count_unseen(pino_v3) or _count_unseen(v2_raw)
    title = "(c) 10D PINO (4 states + τ + 4 contract/holder + ρ_sv): Unseen" + (
        f" (n={n_unseen})" if n_unseen else ""
    )

    versions: list[tuple[str, str, list[float | None]]] = []
    if v1_vals is not None:
        versions.append(("PINO v1 (Base)", OKABE_ITO["grey"], v1_vals))
    if v2_vals is not None:
        versions.append(("PINO v2 (Adam)", OKABE_ITO["orange"], v2_vals))
    if v3_vals is not None:
        versions.append(("PINO v3 (fltorch LM)", OKABE_ITO["blue"], v3_vals))

    v4_vals = _extract_pino_summary(v4)
    if v4_vals is not None:
        versions.append(("PINO v4 (direct LM)", OKABE_ITO["green"], v4_vals))

    if not versions:
        _draw_missing_panel(ax, title, "No FiLM-PINO unseen evaluation data")
        return

    metrics_labels = ["Median", "RMSE", "Mean signed diff\nvs LSM", "Max"]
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
    verdict = _paired_verdict(paired)
    # Reserve a header band: legend on top, verdict note below it, bars last.
    bar_top = 0.58 if (v4 or verdict is not None) else 0.74
    y_lo = min_v - 0.16 * span if min_v < 0.0 else 0.0
    ax.set_ylim(y_lo, y_lo + (max_v - y_lo) / bar_top)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylabel("Observed LSM-relative error (bps)")
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=True, fontsize=7.6)

    if v4:
        note = "\n".join((
            _paired_note("v4", "v3", v4.get("paired_vs_v3")),
            _paired_note("v4", "v2", v4.get("paired_vs_v2")),
            _paired_note("v3", "v2", paired),
        ))
        own = _mapping_or_empty(v4.get("v4_vs_own_oos"))
        if own:
            note += (
                f"\nv4 vs own-policy OOS: RMSE {own['rmse_bps']:.1f} bps, "
                f"{own['n_below_own_2se']}/{own['n']} priced below it by > 2 SE "
                f"({own['n_below_own_bonferroni']}/{own['n']} Bonferroni)"
            )
        ax.text(0.015, 0.785, note, transform=ax.transAxes, ha="left", va="top", fontsize=7.0, color="#444444")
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


# ---------------------------------------------------------------------------
# Panel (d): 4D Heston + Hull-White Annual Ratchet GMWB Pricing Curves
# ---------------------------------------------------------------------------
def _draw_ratchet_difference_inset(
    ax: matplotlib.axes.Axes, w: np.ndarray, ratchet: np.ndarray, plain: np.ndarray,
    grid: Mapping[str, Any] | None = None,
) -> None:
    """Ratchet minus plain on the plotted slice. A ratchet can never be worth less."""
    diff = 1e4 * (ratchet - plain)
    if not np.isfinite(diff).all():
        return
    check = ratchet_dominance(ratchet, plain)
    inset = ax.inset_axes((0.095, 0.47, 0.34, 0.25))
    inset.plot(w, diff, color=OKABE_ITO["vermillion"], lw=1.5)
    inset.axhline(0.0, color="#222222", lw=0.9)
    inset.fill_between(w, diff, 0.0, where=diff < 0.0, color=OKABE_ITO["vermillion"], alpha=0.5)
    inset.set_xlim(float(w.min()), float(w.max()))
    note = f"{check['n_violations']}/{check['n_grid']} points < 0"
    if check["n_violations"]:
        note += f", worst {check['worst_violation_bps']:.1f}"
    elif grid and grid.get("n_grid") and grid.get("n_violations") == 0:
        note = f"0/{grid['n_grid']} grid (PASS)"
        if grid.get("points_per_seed"):
            note = f"0/{grid['points_per_seed']} per seed (PASS)"
    inset.set_title(f"Ratchet − plain (bps)\n{note}", fontsize=7.2, fontweight="semibold")
    inset.tick_params(labelsize=6.6)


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
        # Each bound belongs to one seed, unlike the seed means above it.
        seed_tag = f" (seed {dual['seed']})" if n_seeds >= 2 and dual["seed"] is not None else ""
        callout.append(f"4D Dual 95% Gap: {dual['gap_bps']:.1f} bps{seed_tag}")
        status = dual_inclusion_status(dual)
        by_seed = [s for s in map(dual_inclusion_status, ratchet_dual_by_seed(r4d).values()) if s]
        if len(by_seed) >= 2:
            status += f" | {by_seed.count('INSIDE CI95')}/{len(by_seed)} seeds inside"
        if status:
            callout.append(status)
    if callout:
        ax.text(
            0.97,
            0.035,
            "\n".join(callout),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.6,
            fontweight="semibold",
            color=OKABE_ITO["vermillion"],
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor=OKABE_ITO["vermillion"]),
        )

    ax.set_xlim(float(np.min(w)), float(np.max(w)))
    # Room below the curves for the callout.
    y_lo, y_hi = ax.get_ylim()
    y_lo -= 0.16 * (y_hi - y_lo)
    if plain_arr is not None and ratchet_arr is not None and plain_arr.size == ratchet_arr.size == w.size:
        # Keep every curve below the inset, whose tick labels start at 0.41 of the axis height.
        left = w <= w.min() + 0.45 * (w.max() - w.min())
        highest = max(float(np.max(np.asarray(line.get_ydata())[left])) for line in ax.lines)
        y_hi = max(y_hi, y_lo + (highest - y_lo) / 0.40)
        grid = r4d.get("ratchet_dominance")
        if grid and grid.get("n_seeds", 1) > 1 and grid.get("n_violations") == 0:
            # Report a per-seed denominator only when the checked grids have equal sizes.
            sizes = {row["ratchet_dominance"]["n_grid"] for row in (r4d.get("per_seed") or {}).values()
                     if row.get("ratchet_dominance")}
            if len(sizes) == 1 and sum(sizes) * grid["n_seeds"] == grid["n_grid"]:
                grid = {**grid, "points_per_seed": sizes.pop()}
        _draw_ratchet_difference_inset(ax, w, ratchet_arr, plain_arr, grid)
    ax.set_ylim(y_lo, y_hi)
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
    """Plot the 2x2 fltorch Levenberg-Marquardt benchmark summary.

    The function and file names are historical and kept for compatibility.
    """
    fl_m = fltorch_metrics if isinstance(fltorch_metrics, Mapping) else {}
    base_m = base_metrics if isinstance(base_metrics, Mapping) else {}
    upg_m = upgrades_metrics if isinstance(upgrades_metrics, Mapping) else {}

    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), constrained_layout=True)

        _plot_panel_a_2d_fd(axes[0, 0], fl_m, base_m)
        _plot_panel_b_pde_residuals(axes[0, 1], fl_m, base_m, upg_m)
        _plot_panel_c_pino_unseen(axes[1, 0], fl_m, base_m)
        _plot_panel_d_ratchet_curves(axes[1, 1], fl_m)

        fig.suptitle(
            "fltorch Second-Order LM: 2D Fine-Grid FD, PDE Residuals, 10D PINO & 4D Ratchet",
            fontsize=11.8,
            fontweight="bold",
        )
        return _save_fig(fig, out_path)


__all__ = [
    "FD_REFERENCE_NOTE",
    "dual_inclusion_status",
    "enrich_pino_v3_metrics",
    "format_dual_method",
    "format_pino_v3_verdict",
    "format_pino_v4_verdict",
    "pino_certificate_provenance",
    "pino_comparison_blocks",
    "pino_own_oos_comparison",
    "pino_reference_decomposition",
    "pino_unseen_error_stats",
    "plot_fig8_fltorch_breakthrough",
    "primal_dual_interval",
    "ratchet_dominance",
    "ratchet_dual_by_seed",
    "ratchet_dual_interval",
]
