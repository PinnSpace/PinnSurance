"""Neural pricing models, parametric operators and Forward-Laplacian PDE residuals."""

from pinnsurance.models.fl_pde_ops import (
    build_diffusion_and_drift,
    fl_a0_homogeneity_residual,
    fl_bs_2d_pde_residual,
    fl_compute_greeks,
    fl_heston_hw_4d_pde_residual,
    fl_heston_hw_mort_5d_pde_residual,
    fl_residual_from_precomputed,
    fl_wmax_gamma_residual,
)
from pinnsurance.models.fl_qvi_pinn import (
    FLBackwardQVIPINN,
    FLPeriodNet,
)
from pinnsurance.models.fl_ratchet_pinn import (
    FLRatchetPeriodNet,
    FLRatchetQVIPINN,
    evaluate_ratchet_policy_oos,
)
from pinnsurance.models.pino_baselines import (
    HWGompertzPutBaseline,
    gompertz_survival_torch,
    hw1f_zcb_price_torch,
)
from pinnsurance.models.pino_policy_polish import (
    polish_pino_on_policy_trajectories,
    sample_on_policy_trajectories,
)
from pinnsurance.models.pino_v4 import (
    FLParametricPINO,
)

__all__ = [
    "FLBackwardQVIPINN",
    "FLParametricPINO",
    "FLPeriodNet",
    "FLRatchetPeriodNet",
    "FLRatchetQVIPINN",
    "HWGompertzPutBaseline",
    "build_diffusion_and_drift",
    "evaluate_ratchet_policy_oos",
    "fl_a0_homogeneity_residual",
    "fl_bs_2d_pde_residual",
    "fl_compute_greeks",
    "fl_heston_hw_4d_pde_residual",
    "fl_heston_hw_mort_5d_pde_residual",
    "fl_residual_from_precomputed",
    "fl_wmax_gamma_residual",
    "gompertz_survival_torch",
    "hw1f_zcb_price_torch",
    "polish_pino_on_policy_trajectories",
    "sample_on_policy_trajectories",
]
