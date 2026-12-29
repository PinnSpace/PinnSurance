"""Sensitivity, fair-fee, exercise-boundary, higher-order Greek and behavioral lapse analysis."""

from pinnsurance.analysis.fair_fee_surface import (
    compute_fair_fee_frontier,
    eval_param_sensitivities,
    format_fair_fee_markdown,
    solve_fair_fee_newton,
)
from pinnsurance.analysis.free_boundary import (
    analyze_stochastic_boundary_shift,
    extract_surrender_boundary,
    extract_withdrawal_regime_map,
)
from pinnsurance.analysis.higher_greeks import (
    compare_greeks_with_fd,
    compute_full_hessian_greeks,
    format_sr11_7_report,
    validate_model_pde_sr11_7,
)
from pinnsurance.analysis.sensitivity import (
    run_behavioral_lapse_spectrum,
    run_mortality_longevity_bridge,
    run_rho_vr_sensitivity,
)

__all__ = [
    "analyze_stochastic_boundary_shift",
    "compare_greeks_with_fd",
    "compute_fair_fee_frontier",
    "compute_full_hessian_greeks",
    "eval_param_sensitivities",
    "extract_surrender_boundary",
    "extract_withdrawal_regime_map",
    "format_fair_fee_markdown",
    "format_sr11_7_report",
    "run_behavioral_lapse_spectrum",
    "run_mortality_longevity_bridge",
    "run_rho_vr_sensitivity",
    "solve_fair_fee_newton",
    "validate_model_pde_sr11_7",
]
