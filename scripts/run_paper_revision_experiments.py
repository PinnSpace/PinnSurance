"""Staged experiments for the revision of the shape-preserving QVI paper.

Stages, always executed in this order (``seeds5`` reads the refined bracket of ``dual_refine``):

``hardware_rwf``  same-hardware reruns of the historical penalized ``rwf_mlp`` baseline (2D, 4D, 5D)
``ablation4d``    matched-budget 4D ablation: three ``rwf_mlp`` controls and a put-basis sweep
``dual_refine``   grid, action and time-step refinement of the Ito dual bound, final bracket
``seeds5``        five training seeds per dimension against the FD and dual references
``regimes4d``     two further 4D market/contract regimes

Outputs below ``--out-dir``::

    controlled_ablation.json     {"hardware_rwf": {"2d", "4d", "5d"}, "ablation4d": {<arm>}}
    shape_dual_refinement.json   {"dimensions": {"2d", "4d", "5d"}}
    robustness_seeds5.json       {"dimensions": {"2d", "4d", "5d"}}
    robustness_regimes4d.json    {"regimes": {"A", "B"}}
    checkpoints/*.pt, dual_pathwise/*.npy

Every completed sub-job is written at once. It stores the exact ``job_config`` it was run with,
including the checkpoint hash, and a later run skips it only if that configuration is unchanged.
A failed sub-job is recorded under ``failures`` and retried by the next run; the others continue
and the exit code is 1.

Examples::

    python scripts/run_paper_revision_experiments.py
    python scripts/run_paper_revision_experiments.py --stages dual_refine seeds5
    python scripts/run_paper_revision_experiments.py --smoke --device cpu --out-dir tmp_smoke
"""

from __future__ import annotations

import os

# Must precede the first import of numpy or torch. An existing value of the caller wins.
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
import gc
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch

from pinnsurance.analysis.higher_greeks import validate_sr11_7_multi_period
from pinnsurance.benchmarks.fltorch_ablation import json_sanitize, sha256_file, stamp_nonfinite_conversions
from pinnsurance.models.fl_qvi_pinn import FLBackwardQVIPINN, _lm_solver
from pinnsurance.models.fl_shape_net import FLShapePeriodNet
from pinnsurance.solvers.dual_bounds import compute_dual_upper_bound, summarize_primal_dual_gap
from pinnsurance.solvers.fd_2d import FD2DSolver
from pinnsurance.solvers.lsm import evaluate_policy_oos, static_guaranteed_policy_fn
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    asymptotic_slopes,
    price_error_bps,
)

STAGES = ("hardware_rwf", "ablation4d", "dual_refine", "seeds5", "regimes4d")
FILES = {
    "hardware_rwf": "controlled_ablation.json",
    "ablation4d": "controlled_ablation.json",
    "dual_refine": "shape_dual_refinement.json",
    "seeds5": "robustness_seeds5.json",
    "regimes4d": "robustness_regimes4d.json",
}
DIMS = (2, 4, 5)
OOS_OFFSET = {2: 102, 4: 321, 5: 511}  # as in run_fltorch_benchmarks.py
AUDIT_SEED = 2026  # plus the dimension, as in run_v3_modules.py
RESULTS = _REPO_ROOT / "results"
OLD_PLAIN = _REPO_ROOT / "results_exp_shape_v2" / "old_plain_backup.json"
GRID_TOLERANCE_BPS = 0.5
RELOAD_TOLERANCE = 1e-8  # price of a reloaded FP64 checkpoint against its training history
MIN_VAL_BATCH = 4096


# ---------------------------------------------------------------------------
# Experiment configurations
# ---------------------------------------------------------------------------
NET_KEYS = ("arch", "hidden_dim", "num_layers", "activation", "net_kwargs")

COMMON: dict[str, Any] = {
    "activation": "silu",
    "n_bc": 256,
    "w_term": 25.0,
    "inception_fraction": 0.10,
    "n_rad_passes": 2,
    "refine_steps": 6,
    "scaling": "identity",
    "n_gamma": 41,
    "use_rad": True,
    "use_ntk_balance": False,
    "geodesic": False,
    "solver": "auto",
    "log_every": 25,
}
PENALTY: dict[str, Any] = {
    "w_no_arb": 0.05,
    "n_no_arb": 1024,
    "no_arb_weights": (1.0, 0.5, 6.0),
    "no_arb_margin": 0.0,
    "no_arb_beta": None,
}
MATCHED: dict[str, Any] = {  # budget shared by the 4D ablation, the 2D/4D seeds and the regimes
    **COMMON,
    "n_pde": 2048,
    "n_term": 2048,
    "reachable_fraction": 0.15,
    "first_period_steps": 70,
    "warm_period_steps": 35,
}
HARDWARE_STEPS = {2: (120, 50), 4: (110, 45), 5: (100, 45)}


def hardware_config(dim: int) -> dict[str, Any]:
    first, warm = HARDWARE_STEPS[dim]
    return {
        **COMMON, **PENALTY, "arch": "rwf_mlp", "hidden_dim": 48, "num_layers": 3,
        "n_pde": 3584, "n_term": 2048, "reachable_fraction": 0.0,
        "first_period_steps": first, "warm_period_steps": warm,
    }


def rwf_config(hidden_dim: int, penalty: bool) -> dict[str, Any]:
    return {**MATCHED, "arch": "rwf_mlp", "hidden_dim": hidden_dim, "num_layers": 3,
            **(PENALTY if penalty else {"w_no_arb": 0.0})}


def shape_config(dim: int = 4, n_strikes: int = 8, n_a_gates: int = 10) -> dict[str, Any]:
    cfg = {**MATCHED, "arch": "shape_convex", "hidden_dim": 32, "num_layers": 2, "w_no_arb": 0.0,
           "net_kwargs": {"n_strikes": n_strikes, "n_a_gates": n_a_gates}}
    if dim == 5:
        cfg.update(hidden_dim=40, first_period_steps=80, warm_period_steps=50, n_pde=2560, n_term=2560)
    return cfg


ABLATION_ARMS: dict[str, dict[str, Any]] = {
    "rwf_47x3_nopen": rwf_config(47, False),
    "rwf_48x3_nopen": rwf_config(48, False),
    "rwf_48x3_pen005": rwf_config(48, True),
    "shape_s8_a10": shape_config(n_strikes=8, n_a_gates=10),
    "shape_s4_a10": shape_config(n_strikes=4, n_a_gates=10),
    "shape_s12_a10": shape_config(n_strikes=12, n_a_gates=10),
    "shape_s8_a6": shape_config(n_strikes=8, n_a_gates=6),
    "shape_s8_a14": shape_config(n_strikes=8, n_a_gates=14),
}


def _expected(params_total: int, rows: int, solver_k: str, solver_m: str, **counts: int) -> dict[str, Any]:
    return {"params_total": params_total, "rows": rows, "solver_k": solver_k, "solver_M": solver_m, **counts}


ABLATION_EXPECTED: dict[str, dict[str, Any]] = {
    "rwf_47x3_nopen": _expected(49_840, 5120, "cholesky", "cholesky", params_k=4984, params_M=4984),
    "rwf_48x3_nopen": _expected(51_860, 5120, "woodbury", "woodbury", params_k=5186, params_M=5186),
    "rwf_48x3_pen005": _expected(51_860, 8192, "cholesky", "cholesky", params_k=5186, params_M=5186),
    "shape_s8_a10": _expected(46_787, 5120, "cholesky", "cholesky", params_k=4979, params_M=1976),
    "shape_s4_a10": _expected(30_947, 5120, "cholesky", "cholesky"),
    "shape_s12_a10": _expected(62_627, 5120, "woodbury", "cholesky"),
    "shape_s8_a6": _expected(36_095, 5120, "cholesky", "cholesky"),
    "shape_s8_a14": _expected(57_479, 5120, "woodbury", "cholesky"),
}

REGIMES: dict[str, dict[str, Any]] = {
    "A": {
        "name": "high_vol_steep_skew",
        "contract": GMWBContract(),
        "market": HestonHWParams(
            v0=0.0625, kappa_v=2.0, theta_v=0.0625, xi=0.32, r0=0.03, kappa_r=0.50, theta_r=0.03,
            sigma_r=0.015, rho_sv=-0.85, rho_sr=0.20, rho_vr=0.0, mortality_age_x0=None,
        ),
        "oos_offset": 10_321, "dual_seed": 52_004, "audit_seed": 21_004,
    },
    "B": {
        "name": "high_fee_penalty_low_rate",
        "contract": GMWBContract(
            a0=100.0, maturity=10.0, n_periods=10, guaranteed_rate=0.10, fee_rate=0.03,
            surrender_penalty=0.20, w0=1.0, a0_norm=1.0,
        ),
        "market": HestonHWParams(
            v0=0.04, kappa_v=2.0, theta_v=0.04, xi=0.30, r0=0.012, kappa_r=0.50, theta_r=0.012,
            sigma_r=0.009, rho_sv=-0.70, rho_sr=0.20, rho_vr=0.0, mortality_age_x0=None,
        ),
        "oos_offset": 20_321, "dual_seed": 53_004, "audit_seed": 22_004,
    },
}


@dataclass(frozen=True)
class Profile:
    """Evaluation budgets. ``SMOKE`` only checks that every stage runs."""

    smoke: bool = False
    # Dual (n_w, n_a) grids: coarse, medium, default, fine, finest.
    grids: tuple[tuple[int, int], ...] = ((51, 21), (65, 31), (101, 51), (161, 81), (201, 101))
    actions: tuple[int, int] = (41, 81)
    substeps: tuple[int, int] = (24, 48)
    outer_ladder: int = 64
    outer_finest: int = 32
    outer_final: int = 512
    outer_regime: int = 256
    n_oos: int = 60_000
    n_oos_final: int = 600_000
    oos_batch: int = 20_000
    refine_steps: int = 6
    audit_points: int = 4096
    audit_ends_only: bool = False  # sweep only the first and last period
    fd_grid: tuple[int, int, int] = (161, 51, 40)
    surface_grid: tuple[int, int] = (51, 31)

    def config(self, cfg: Mapping[str, Any]) -> dict[str, Any]:
        if not self.smoke:
            return dict(cfg)
        tiny = {"hidden_dim": 8, "first_period_steps": 3, "warm_period_steps": 1, "n_pde": 48, "n_term": 48,
                "n_bc": 8, "n_gamma": 9, "refine_steps": 2, "log_every": 0}
        if cfg["w_no_arb"]:
            tiny["n_no_arb"] = 16
        return {**cfg, **tiny}

    def contract(self, contract: GMWBContract) -> GMWBContract:
        return replace(contract, maturity=2.0 * contract.dt, n_periods=2) if self.smoke else contract


SMOKE = Profile(
    smoke=True, grids=((9, 5), (11, 6), (13, 7), (15, 8), (17, 9)), actions=(7, 9), substeps=(2, 4),
    outer_ladder=4, outer_finest=4, outer_final=8, outer_regime=4, n_oos=200, n_oos_final=400, oos_batch=200,
    refine_steps=2, audit_points=32, audit_ends_only=True, fd_grid=(41, 11, 8), surface_grid=(11, 7),
)


def default_market(dim: int) -> tuple[Any, MortalityParams | None]:
    if dim == 2:
        return BlackScholesParams(), None
    return HestonHWParams(), MortalityParams() if dim == 5 else None


# ---------------------------------------------------------------------------
# Hardware, memory and provenance
# ---------------------------------------------------------------------------
def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cuda_mem_reset(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def cuda_mem_peak(device: torch.device) -> dict[str, float] | None:
    """Peak memory since :func:`cuda_mem_reset`, or ``None`` on the CPU."""
    if device.type != "cuda":
        return None
    torch.cuda.synchronize(device)
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cpu_model() -> str:
    """Marketing name if available, together with ``platform.processor()``."""
    identifier = platform.processor() or platform.machine()
    if sys.platform != "win32":
        return identifier
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except OSError:
        return identifier
    return f"{name} ({identifier})"


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, timeout=30, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def source_sha256() -> str:
    """Hash of the package sources. The commit does not identify the code of a dirty work tree."""
    digest = hashlib.sha256()
    for path in sorted((_SRC_DIR / "pinnsurance").rglob("*.py")):
        digest.update(path.relative_to(_SRC_DIR).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build_manifest(device: torch.device, argv: Sequence[str]) -> dict[str, Any]:
    on_cuda = device.type == "cuda"
    status = _git("status", "--porcelain")
    try:
        fltorch_version = version("forward-laplacian-torch")
    except PackageNotFoundError:
        fltorch_version = None
    return {
        "utc_timestamp": utc_now(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "logical_cores": os.cpu_count(),
        "omp_threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "forward_laplacian_torch": fltorch_version,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if on_cuda else None,
        "gpu_total_mem_mib": (
            torch.cuda.get_device_properties(device).total_memory / 2**20 if on_cuda else None
        ),
        "git_head": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "source_sha256": source_sha256(),
        "argv": list(argv),
    }


# ---------------------------------------------------------------------------
# Incremental JSON storage
# ---------------------------------------------------------------------------
def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class Store:
    """One JSON file that is re-read, merged and atomically replaced by every update."""

    def __init__(self, path: Path, manifest: Mapping[str, Any], smoke: bool) -> None:
        self.path, self.manifest, self.smoke = path, manifest, smoke

    def get(self, *keys: str) -> Any:
        node: Any = read_json(self.path)
        for key in keys:
            node = node.get(key) if isinstance(node, dict) else None
        return node

    def update(self, keys: Sequence[str], values: Mapping[str, Any], drop: Sequence[str] = ()) -> None:
        """Merge ``values`` into the object at ``keys``, creating it if needed."""
        data = read_json(self.path)
        old = data.get("manifest")
        if old and old != json_sanitize(self.manifest):
            data.setdefault("manifest_history", []).append(old)
        data.update(smoke=self.smoke, last_update_utc=utc_now(), manifest=self.manifest)
        node = data
        for key in keys:
            node = node.setdefault(key, {})
        node.update(values)
        for key in drop:
            node.pop(key, None)
        self._write(stamp_nonfinite_conversions(data, self.path.stem))

    def _write(self, data: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(10):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:  # Windows: another process has the file open
                if attempt == 9:
                    raise
                time.sleep(0.5)


@dataclass
class Context:
    device: torch.device
    out_dir: Path
    profile: Profile
    manifest: dict[str, Any]
    force: bool = False
    auto_escalate: bool = True
    failures: list[str] = field(default_factory=list)
    fd_cache: dict[GMWBContract, tuple[FD2DSolver, float]] = field(default_factory=dict)

    @property
    def ckpt_dir(self) -> Path:
        return self.out_dir / "checkpoints"

    def store(self, stage: str) -> Store:
        return Store(self.out_dir / FILES[stage], self.manifest, self.profile.smoke)

    def reusable(self, block: Any, job: Mapping[str, Any]) -> bool:
        """Whether a stored result was produced by exactly this job."""
        return not self.force and isinstance(block, dict) and block.get("job_config") == json_sanitize(job)

    def stamp(self, block: Mapping[str, Any], job: Mapping[str, Any]) -> dict[str, Any]:
        return {**block, "job_config": json_sanitize(job), "completed_utc": utc_now(),
                "runtime_device": self.manifest}

    @contextmanager
    def guard(self, store: Store, name: str) -> Iterator[None]:
        """Record a failure of one sub-job and let the remaining ones run."""
        try:
            yield
        except Exception as err:  # noqa: BLE001 - reported, stored and reflected in the exit code
            self.failures.append(name)
            print(f"[{name}] FAILED: {type(err).__name__}: {err}", flush=True)
            store.update(("failures",), {name: {
                "error": f"{type(err).__name__}: {err}", "traceback": traceback.format_exc(), "utc": utc_now(),
            }})
        else:
            if name in (store.get("failures") or {}):
                store.update(("failures",), {}, drop=(name,))
        cleanup()


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------
def run_oos(
    ctx: Context, policy: Callable[..., Any], dim: int, contract: GMWBContract, market: Any, mortality: Any,
    seed: int, n_paths: int,
) -> dict[str, Any]:
    cleanup()
    cuda_mem_reset(ctx.device)
    res = evaluate_policy_oos(
        policy_fn=policy, dim=dim, contract=contract, params=market, mortality_params=mortality,
        n_paths=n_paths, substeps_per_year=ctx.profile.substeps[0], seed=seed, device=ctx.device,
        batch_size=ctx.profile.oos_batch, control_variate=True,
    )
    return {**res, "seed": seed, "memory": cuda_mem_peak(ctx.device)}


def run_audit(ctx: Context, model: Any, dim: int, seed: int) -> dict[str, Any]:
    """Shape and PDE audit with the call convention of ``run_v3_modules.py``."""
    m = model.contract.n_periods
    cleanup()
    cuda_mem_reset(ctx.device)
    started = time.perf_counter()
    res = validate_sr11_7_multi_period(
        model, dim, periods=(1, m) if ctx.profile.audit_ends_only else range(1, m + 1),
        tau_slices=(0.05, 0.25, 0.5, 0.75, 0.95), n_points=ctx.profile.audit_points,
        include_depleted_corner=True, pde_rms_max=5e-3, seed=seed, device=ctx.device,
    )
    if not res["anniversary_checks"]:
        raise RuntimeError("no anniversary checks were run")
    res["elapsed_sec"] = time.perf_counter() - started
    for record in res["slices"] + res["anniversary_checks"]:  # the flags follow from the counts
        record["greeks"] = {
            name: {k: g[k] for k in ("n_violations", "worst_value", "worst_coords")}
            for name, g in record["greeks"].items()
        }
    return {
        "n_ordinary_checks": len(res["slices"]),
        "n_anniversary_checks": len(res["anniversary_checks"]),
        **res,
        "memory": cuda_mem_peak(ctx.device),
    }


def default_chunks(n_w: int, n_a: int) -> tuple[int, int]:
    """Starting ``(outer_chunk, val_batch_size)``, chosen by the size of the state grid."""
    for cells, chunk in ((65 * 31, 16), (101 * 51, 8), (161 * 81, 4)):
        if n_w * n_a <= cells:
            return chunk, 32_768
    return 2, 32_768


def _is_oom(err: RuntimeError) -> bool:
    text = str(err).lower()
    return isinstance(err, torch.OutOfMemoryError) or "out of memory" in text or "alloc_failed" in text


def run_dual_safe(
    ctx: Context, model: Any, dim: int, contract: GMWBContract, market: Any, mortality: Any, *,
    grid: tuple[int, int], n_outer: int, n_gamma: int, substeps: int, seed: int, residual: bool = False,
) -> dict[str, Any]:
    """Ito dual bound that halves its chunks when the GPU runs out of memory.

    The Ito estimator draws all outer paths before chunking, so the chunk sizes do not change
    the sample. The result still contains ``pathwise_bounds``; :func:`strip_pathwise` removes them.
    """
    chunk, batch = default_chunks(*grid)
    chunk = min(chunk, n_outer)
    retries = 0
    while True:
        cleanup()
        cuda_mem_reset(ctx.device)
        try:
            res = compute_dual_upper_bound(
                model, dim, contract=contract, params=market, mortality_params=mortality,
                bounds=DomainBounds(), n_outer=n_outer, n_inner=0, n_w=grid[0], n_a=grid[1],
                n_gamma=n_gamma, substeps_per_year=substeps, seed=seed, device=ctx.device,
                outer_chunk=chunk, val_batch_size=batch, method="ito", antithetic=True,
                use_mixed_innovations=True, use_exact_terminal_hedge=True, strict_finite=True,
                use_residual_interp=residual,
            )
            break
        except RuntimeError as err:  # torch.OutOfMemoryError is a RuntimeError
            if not _is_oom(err) or (chunk == 1 and batch <= MIN_VAL_BATCH):
                raise
        # Outside the handler, so that the failed frames no longer hold GPU tensors.
        retries += 1
        if chunk > 1:
            chunk //= 2
        else:
            batch = max(MIN_VAL_BATCH, batch // 2)
        print(f"[dual {dim}D {grid[0]}x{grid[1]}] out of memory, retrying with outer_chunk={chunk}, "
              f"val_batch_size={batch}", flush=True)
    for key in ("mean_gap_bps", "ci95_gap_bps", "gap_bps"):  # undefined without a lower bound
        res.pop(key)
    res.update(seed=seed, outer_chunk=chunk, val_batch_size=batch, oom_retries=retries,
               memory=cuda_mem_peak(ctx.device))
    print(f"[dual {dim}D {grid[0]}x{grid[1]} g{n_gamma} s{substeps} n{n_outer}{' residual' if residual else ''}] "
          f"UB={res['upper_bound']:.6f} +/- {res['std_err']:.6f}, {res['elapsed_sec']:.1f}s", flush=True)
    return res


def strip_pathwise(res: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "pathwise_bounds"}


def paired_antithetic_diff_bps(a_res: Mapping[str, Any], b_res: Mapping[str, Any]) -> dict[str, Any]:
    """Mean and SE of ``b - a`` in bps over the independent antithetic pairs of common outer paths."""
    a, b = (np.asarray(r["pathwise_bounds"], dtype=np.float64) for r in (a_res, b_res))
    same = all(a_res[k] == b_res[k] for k in ("seed", "substeps_per_year", "n_outer", "dim"))
    if not same or a.shape != b.shape or len(a) < 4 or len(a) % 2:
        raise ValueError("paired differences need the same antithetic outer paths")
    d, half = 1e4 * (b - a), len(a) // 2
    units = 0.5 * (d[:half] + d[half:])
    mean, se = float(units.mean()), float(units.std(ddof=1) / math.sqrt(half))
    return {"mean_diff_bps": mean, "se_diff_bps": se, "n_units": half,
            "abs_diff_plus_1p96_se_bps": abs(mean) + 1.96 * se}


def bracket(lb: float, lb_se: float, ub: float, ub_se: float, point: float) -> dict[str, Any]:
    out = summarize_primal_dual_gap(lb, lb_se, ub, ub_se, point_estimate=point)
    out["point_in_ci95"] = out["point_in_interval"]
    return out


def fd_reference(ctx: Context, contract: GMWBContract) -> tuple[FD2DSolver, float]:
    """FD solution and its run time, shared by all 2D models of one contract."""
    if contract not in ctx.fd_cache:
        started = time.perf_counter()
        n_w, n_a, n_tau = ctx.profile.fd_grid
        fd = FD2DSolver(contract=contract, bs_params=BlackScholesParams(), bounds=DomainBounds(),
                        n_w=n_w, n_a=n_a, n_tau=n_tau).solve()
        ctx.fd_cache[contract] = fd, time.perf_counter() - started
    return ctx.fd_cache[contract]


def surface_errors(ctx: Context, model: Any, contract: GMWBContract) -> dict[str, Any]:
    """Errors against the FD solution at ``t = 0`` on ``[0, 3] x [0, 1]``, with the worst point."""
    fd, fd_elapsed = fd_reference(ctx, contract)
    n_w, n_a = ctx.profile.surface_grid
    ww, aa = np.meshgrid(np.linspace(0.0, 3.0, n_w), np.linspace(0.0, 1.0, n_a), indexing="ij")
    signed = 1e4 * (np.asarray(model.eval_value(0.0, ww, aa), dtype=np.float64)
                    - np.asarray(fd.eval_value(0.0, ww, aa), dtype=np.float64))
    worst = np.unravel_index(int(np.abs(signed).argmax()), signed.shape)
    price, fd_price = float(model.price_at_inception()), float(fd.price_at_inception())
    return {
        "fd_grid": list(ctx.profile.fd_grid), "fd_price": fd_price, "fd_elapsed_sec": fd_elapsed,
        "pinn_vs_fd_bps": price_error_bps(price, fd_price),
        "pinn_minus_fd_bps": 1e4 * (price - fd_price),
        "surface_grid": [n_w, n_a],
        "surface_err_median_bps": float(np.median(np.abs(signed))),
        "surface_err_mean_bps": float(np.abs(signed).mean()),
        "surface_err_max_bps": float(abs(signed[worst])),
        "max_abs_err_at": {"w": float(ww[worst]), "a": float(aa[worst])},
        "max_signed_err_bps": float(signed[worst]),  # signed error at the point above
    }


# ---------------------------------------------------------------------------
# One trained or loaded model with its stored evaluations
# ---------------------------------------------------------------------------
def n_rows(cfg: Mapping[str, Any]) -> int:
    """Rows of the LM least-squares problem, as counted in ``FLBackwardQVIPINN._run_lm``."""
    return cfg["n_pde"] + cfg["n_term"] + 4 * cfg["n_bc"] + (3 * cfg["n_no_arb"] if cfg["w_no_arb"] else 0)


def solver_metadata(model: Any, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Parameter counts and LM solvers. ``_M`` is the last period, ``_k`` every earlier one."""
    m, rows = model.contract.n_periods, n_rows(cfg)

    def count(net: torch.nn.Module) -> int:  # loaded networks are frozen, so requires_grad is ignored
        return sum(p.numel() for p in net.parameters())

    def solver(net: torch.nn.Module) -> str:
        name = _lm_solver(net, rows, cfg["solver"])
        return "cholesky" if name == "auto" else name  # fltorch: exact normal equations if rows >= params

    nets = model.period_nets
    return {
        "params_k": count(nets["1"]), "params_M": count(nets[str(m)]),
        "params_total": sum(p.numel() for p in nets.parameters()),
        "rows": rows, "solver_k": solver(nets["1"]), "solver_M": solver(nets[str(m)]),
    }


def history_summary(history: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    periods = {int(k): p for k, p in history["periods"].items()}
    keys = ("steps", "best_step", "pde_rmse", "term_rmse", "val_loss_initial", "val_loss_final",
            "elapsed_sec", "jacobian")
    modes = {k: p.get("jacobian") for k, p in sorted(periods.items())}
    return {
        **{k: history[k] for k in ("mean_pde_rmse", "max_pde_rmse", "mean_term_rmse", "max_term_rmse")},
        "train_elapsed_sec": history["total_elapsed_sec"],
        "first_period_steps": cfg["first_period_steps"],
        "warm_period_steps": cfg["warm_period_steps"],
        "steps": {k: periods[k]["steps"] for k in modes},
        "jacobian": modes,  # None: the untrained ansatz of the period was already exact
        "jacobian_fallbacks": sum(mode not in (None, "layerwise") for mode in modes.values()),
        "periods": {k: {name: periods[k].get(name) for name in keys} for k in modes},
    }


TOP_LEVEL = (
    "pinn_price", "checkpoint", "checkpoint_sha256", "params_k", "params_M", "params_total", "rows", "solver_k",
    "solver_M", "steps", "first_period_steps", "warm_period_steps", "mean_pde_rmse", "max_pde_rmse",
    "mean_term_rmse", "max_term_rmse", "train_elapsed_sec", "jacobian_fallbacks",
)
PARTS = ("fd2d", "oos", "shape_audit", "dual_screening", "dual_refined")


class ModelRun:
    """JSON entry of one model: training or loading, then independently resumable evaluations."""

    def __init__(
        self, ctx: Context, store: Store, path: Sequence[str], *, dim: int, seed: int,
        checkpoint: Path, config: Mapping[str, Any], contract: GMWBContract | None = None,
        market: Any = None, train: bool = True, expected: Mapping[str, Any] | None = None,
    ) -> None:
        self.ctx, self.store, self.path = ctx, store, tuple(path)
        self.name = "/".join(self.path)
        self.dim, self.seed, self.checkpoint = dim, seed, checkpoint
        self.cfg = dict(config)
        default, self.mortality = default_market(dim)
        self.contract = contract or GMWBContract()
        self.market = market or default
        self._model: FLBackwardQVIPINN | None = None
        self.block = self._train(expected) if train else self._attach()
        self.price = float(self.block["pinn_price"])
        self.sha = self.block["checkpoint_sha256"]

    @property
    def model(self) -> FLBackwardQVIPINN:
        if self._model is None:
            model = FLBackwardQVIPINN.load(self.checkpoint, device=self.ctx.device)
            same = (model.dim, model.contract, model.market_params, model.arch, model.use_depleted_dp) == (
                self.dim, self.contract, self.market, self.cfg["arch"], False)
            if not same or model.bounds != DomainBounds() or model.mortality_params != self.mortality:
                raise ValueError(f"{self.checkpoint} was trained for a different problem")
            self._check_price(model)
            self._model = model
        return self._model

    def _check_price(self, model: FLBackwardQVIPINN) -> None:
        """Detect a change of the network code that reinterprets the stored weights.

        The file hash cannot show this. A smoke run only warns, since it tests no numbers.
        """
        now, then = float(model.price_at_inception()), float(model.history["price_at_inception"])
        if abs(now - then) <= RELOAD_TOLERANCE:
            return
        message = (f"{self.checkpoint} now gives the price {now:.8f}, but {then:.8f} when it was trained: "
                   "the current model code does not reproduce this checkpoint")
        if not self.ctx.profile.smoke:
            raise ValueError(message)
        print(f"[{self.name}] WARNING, an error in a full run: {message}", flush=True)

    def close(self) -> None:
        self._model = None
        cleanup()

    def _job(self) -> dict[str, Any]:
        return {
            "smoke": self.ctx.profile.smoke, "dim": self.dim, "seed": self.seed, "config": self.cfg,
            "contract": self.contract, "market_params": self.market, "mortality_params": self.mortality,
            "bounds": DomainBounds(), "dtype": "float64", "use_depleted_dp": False,
        }

    def _save(self, block: Mapping[str, Any], job: Mapping[str, Any]) -> dict[str, Any]:
        stamped = json_sanitize(self.ctx.stamp(block, job))
        self.store.update(self.path, {
            "dim": self.dim, "seed": self.seed, "config": self.cfg,
            **{k: stamped[k] for k in TOP_LEVEL}, "training": stamped, "runtime_device": self.ctx.manifest,
        })
        return stamped

    def _train(self, expected: Mapping[str, Any] | None) -> dict[str, Any]:
        job = self._job()
        block = self.store.get(*self.path, "training")
        if (
            self.ctx.reusable(block, job) and self.checkpoint.exists()
            and sha256_file(self.checkpoint) == block["checkpoint_sha256"]
        ):
            print(f"[{self.name}] training: already done", flush=True)
            return block

        cleanup()
        cuda_mem_reset(self.ctx.device)
        started = time.perf_counter()
        model = FLBackwardQVIPINN(
            self.dim, contract=self.contract, market_params=self.market, mortality_params=self.mortality,
            bounds=DomainBounds(), dtype=torch.float64, device=self.ctx.device, use_depleted_dp=False,
            **{k: self.cfg[k] for k in NET_KEYS if k in self.cfg},
        )
        meta = solver_metadata(model, self.cfg)
        check_expected(self.name, meta, expected)
        history = model.fit(seed=self.seed, **{k: v for k, v in self.cfg.items() if k not in NET_KEYS})
        memory = cuda_mem_peak(self.ctx.device)
        wall = time.perf_counter() - started
        model.save(self.checkpoint)
        self._model = model
        block = {
            "source": "trained", "pinn_price": float(model.price_at_inception()),
            "checkpoint": str(self.checkpoint), "checkpoint_sha256": sha256_file(self.checkpoint), **meta,
            **history_summary(history, self.cfg), "train_wall_sec": wall, "memory": memory,
        }
        print(f"[{self.name}] trained: price={block['pinn_price']:.6f}, "
              f"{block['train_elapsed_sec']:.1f}s", flush=True)
        return self._save(block, job)

    def _attach(self) -> dict[str, Any]:
        """Use an existing checkpoint. Its training statistics come from its stored history."""
        if not self.checkpoint.exists():
            raise FileNotFoundError(f"required checkpoint {self.checkpoint} does not exist")
        sha = sha256_file(self.checkpoint)
        job = {**self._job(), "loaded_checkpoint_sha256": sha}
        block = self.store.get(*self.path, "training")
        if self.ctx.reusable(block, job):
            return block
        model = self.model
        block = {
            "source": "loaded", "pinn_price": float(model.price_at_inception()),
            "checkpoint": str(self.checkpoint), "checkpoint_sha256": sha,
            **solver_metadata(model, self.cfg), **history_summary(model.history, self.cfg),
            "note": "train_elapsed_sec is the stored time of the original training run, "
                    "runtime_device describes this evaluation run",
        }
        return self._save(block, job)

    def part(self, name: str, job: Mapping[str, Any], compute: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Evaluation ``name``, computed only if it is not stored for this job and checkpoint."""
        job = {"smoke": self.ctx.profile.smoke, "checkpoint_sha256": self.sha, **job}
        block = self.store.get(*self.path, name)
        if self.ctx.reusable(block, job):
            print(f"[{self.name}] {name}: already done", flush=True)
            return block
        started = time.perf_counter()
        block = compute()
        block = json_sanitize(self.ctx.stamp({**block, "wall_sec": time.perf_counter() - started}, job))
        self.store.update(self.path, {name: block})
        return block

    def policy(self) -> Callable[..., Any]:
        return partial(self.model.policy_fn, refine_steps=self.ctx.profile.refine_steps)

    def oos(self, seed: int, name: str = "oos", n_paths: int | None = None) -> dict[str, Any]:
        p = self.ctx.profile
        n_paths = n_paths or p.n_oos
        job = {"n_paths": n_paths, "batch_size": p.oos_batch, "substeps_per_year": p.substeps[0],
               "refine_steps": p.refine_steps, "control_variate": True, "seed": seed}

        def compute() -> dict[str, Any]:
            res = run_oos(self.ctx, self.policy(), self.dim, self.contract, self.market, self.mortality,
                          seed, n_paths)
            res["pinn_minus_oos_bps"] = 1e4 * (self.price - res["price"])
            print(f"[{self.name}] {name}: {res['price']:.6f} +/- {res['std_err']:.6f}", flush=True)
            return res

        return self.part(name, job, compute)

    def audit(self, seed: int) -> dict[str, Any]:
        p = self.ctx.profile
        job = {"n_points": p.audit_points, "ends_only": p.audit_ends_only, "pde_rms_max": 5e-3, "seed": seed}

        def compute() -> dict[str, Any]:
            res = run_audit(self.ctx, self.model, self.dim, seed)
            s = res["summary"]
            print(f"[{self.name}] audit: violations delta/gamma/V_a = "
                  f"{'/'.join(str(s[g]['n_violations']) for g in ('delta', 'gamma', 'va'))}, "
                  f"max PDE RMS={s['max_pde_rms']:.2e}", flush=True)
            return res

        return self.part("shape_audit", job, compute)

    def fd2d(self) -> dict[str, Any]:
        p = self.ctx.profile
        return self.part("fd2d", {"fd_grid": p.fd_grid, "surface_grid": p.surface_grid},
                         lambda: surface_errors(self.ctx, self.model, self.contract))

    def dual(self, name: str, seed: int, n_outer: int, label: str, oos: Mapping[str, Any]) -> dict[str, Any]:
        """Dual bound on the default grid, with its bracket against the policy's own OOS value."""
        p = self.ctx.profile
        settings = {"grid": p.grids[2], "n_outer": n_outer, "n_gamma": p.actions[1],
                    "substeps": p.substeps[0], "seed": seed, "residual": False}
        job = {**settings, "lower_bound": oos["price"], "lower_se": oos["std_err"]}

        def compute() -> dict[str, Any]:
            res = strip_pathwise(run_dual_safe(self.ctx, self.model, self.dim, self.contract, self.market,
                                               self.mortality, **settings))
            return {"label": label, **res, "bracket_vs_own_oos": bracket(
                oos["price"], oos["std_err"], res["upper_bound"], res["std_err"], self.price)}

        return self.part(name, job, compute)

    def screening(self, seed: int, oos: Mapping[str, Any]) -> dict[str, Any]:
        p = self.ctx.profile
        label = f"screening_{p.outer_ladder}_{p.grids[2][0]}x{p.grids[2][1]}"
        return self.dual("dual_screening", seed, p.outer_ladder, label, oos)

    def finish(self) -> None:
        entry = self.store.get(*self.path)
        self.store.update(self.path, {"eval_elapsed_sec": sum(
            entry[name]["wall_sec"] for name in PARTS if name in entry)})
        self.close()


def check_expected(name: str, meta: Mapping[str, Any], expected: Mapping[str, Any] | None) -> None:
    wrong = {k: (meta[k], v) for k, v in (expected or {}).items() if meta[k] != v}
    if wrong:
        raise AssertionError(f"{name}: (actual, expected) differ: {wrong}")


# ---------------------------------------------------------------------------
# Stages A and B: controlled_ablation.json
# ---------------------------------------------------------------------------
def check_hardware_config(dim: int) -> str:
    """Compare :func:`hardware_config` with the stored configuration of the historical runs."""
    if not OLD_PLAIN.exists():
        return "not checked, backup missing"
    old = read_json(OLD_PLAIN)[f"pinn{dim}d"]["per_seed"]["2026"]["config"]
    # Omitted by the old configuration, so the defaults of `fit` were used.
    old = {"reachable_fraction": 0.0, "w_term": 25.0, "n_gamma": 41, **old}
    mine = json_sanitize({**hardware_config(dim), "control_variate": True, "n_oos": Profile.n_oos,
                          "oos_substeps": Profile.substeps[0]})
    ignored = ("fd_nw", "fd_na", "fd_ntau", "hedge_paths", "hedge_substeps")
    wrong = {k: (mine.get(k), v) for k, v in old.items() if k not in ignored and mine.get(k, "absent") != v}
    if wrong:
        raise AssertionError(f"hardware_rwf {dim}D differs from the historical config: {wrong}")
    return "matches results_exp_shape_v2/old_plain_backup.json"


def evaluate(run: ModelRun, oos_seed: int, audit_seed: int, dual_seed: int) -> None:
    if run.dim == 2:
        run.fd2d()
    oos = run.oos(oos_seed)
    run.audit(audit_seed)
    run.screening(dual_seed, oos)
    run.finish()


def stage_hardware_rwf(ctx: Context) -> None:
    store = ctx.store("hardware_rwf")
    for dim in DIMS:
        path = ("hardware_rwf", f"{dim}d")
        with ctx.guard(store, "/".join(path)):
            check = check_hardware_config(dim)
            run = ModelRun(
                ctx, store, path, dim=dim, seed=2026, config=ctx.profile.config(hardware_config(dim)),
                contract=ctx.profile.contract(GMWBContract()), checkpoint=ctx.ckpt_dir / f"hw_rwf_{dim}d.pt",
            )
            store.update(path, {"historical_config_check": check})
            evaluate(run, 2026 + OOS_OFFSET[dim], AUDIT_SEED + dim, 41_000 + dim)


def check_ablation_arms() -> None:
    """Build every full-size arm on the CPU and check its size and solvers before any training."""
    for arm, cfg in ABLATION_ARMS.items():
        model = FLBackwardQVIPINN(4, device="cpu", **{k: cfg[k] for k in NET_KEYS if k in cfg})
        check_expected(arm, solver_metadata(model, cfg), ABLATION_EXPECTED[arm])


def stage_ablation4d(ctx: Context) -> None:
    store = ctx.store("ablation4d")
    check_ablation_arms()
    for arm, cfg in ABLATION_ARMS.items():
        path = ("ablation4d", arm)
        with ctx.guard(store, "/".join(path)):
            run = ModelRun(
                ctx, store, path, dim=4, seed=2026, config=ctx.profile.config(cfg),
                contract=ctx.profile.contract(GMWBContract()), checkpoint=ctx.ckpt_dir / f"abl4d_{arm}.pt",
                expected=None if ctx.profile.smoke else ABLATION_EXPECTED[arm],
            )
            evaluate(run, 2026 + OOS_OFFSET[4], AUDIT_SEED + 4, 41_004)


# ---------------------------------------------------------------------------
# Stage C: shape_dual_refinement.json
# ---------------------------------------------------------------------------
def dual_tag(grid: tuple[int, int], n_gamma: int, substeps: int, n_outer: int, seed: int, residual: bool) -> str:
    return (f"{grid[0]}x{grid[1]}_g{n_gamma}_s{substeps}_n{n_outer}_seed{seed}"
            f"{'_residual' if residual else ''}")


def cached_dual(run: ModelRun, **settings: Any) -> dict[str, Any]:
    """Dual run stored under ``runs``, including ``pathwise_bounds`` for paired differences.

    The pathwise values go to a small ``.npy`` file next to the JSON, so that an interrupted
    stage can still form paired differences with the runs it had completed.
    """
    ctx, tag = run.ctx, dual_tag(**settings)
    job = {"smoke": ctx.profile.smoke, "checkpoint_sha256": run.sha, **settings}
    npy = ctx.out_dir / "dual_pathwise" / f"{run.dim}d_{tag}.npy"
    block = run.store.get(*run.path, "runs", tag)
    if ctx.reusable(block, job) and npy.exists():
        pathwise = np.load(npy)
        if len(pathwise) == block["n_outer"] and abs(pathwise.mean() - block["upper_bound"]) < 1e-12:
            print(f"[{run.name}] {tag}: already done", flush=True)
            return {**block, "pathwise_bounds": pathwise}
    res = run_dual_safe(ctx, run.model, run.dim, run.contract, run.market, run.mortality, **settings)
    npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, res["pathwise_bounds"])
    run.store.update((*run.path, "runs"), {tag: ctx.stamp(strip_pathwise(res), job)})
    return {**res, "tag": tag}


def grid_name(grid: Sequence[int]) -> str:
    return f"{grid[0]}x{grid[1]}"


def dual_brief(res: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    return {"tag": dual_tag(**settings), **{k: res[k] for k in (
        "upper_bound", "std_err", "n_w", "n_a", "n_gamma", "substeps_per_year", "n_outer", "seed",
        "use_residual_interp", "elapsed_sec", "outer_chunk", "val_batch_size", "memory")}}


def refine_dimension(ctx: Context, store: Store, dim: int) -> None:
    p, path = ctx.profile, ("dimensions", f"{dim}d")
    run = ModelRun(ctx, store, path, dim=dim, seed=2026, config=shape_config(dim), train=False,
                   checkpoint=RESULTS / "checkpoints" / f"fl_pinn_{dim}d.pt")
    if not all(isinstance(net, FLShapePeriodNet) for net in run.model.period_nets.values()):
        raise TypeError(f"{run.checkpoint} is not an FLShapePeriodNet model")
    coarse, _, default, fine, finest = p.grids
    few, many = p.actions
    sub, sub_fine = p.substeps
    base = {"n_gamma": many, "substeps": sub, "n_outer": p.outer_ladder, "seed": 41_000 + dim, "residual": False}

    # 1. Grid ladder on common outer paths
    ladder: dict[tuple[int, int], dict[str, Any]] = {}
    briefs: dict[str, Any] = {}
    for grid in p.grids[:4]:
        ladder[grid] = cached_dual(run, grid=grid, **base)
        briefs[grid_name(grid)] = dual_brief(ladder[grid], {"grid": grid, **base})
    pairs = [*zip(p.grids[:3], p.grids[1:4]), (coarse, fine)]
    diffs = {f"{grid_name(b)}_minus_{grid_name(a)}": paired_antithetic_diff_bps(ladder[a], ladder[b])
             for a, b in pairs}
    store.update(path, {"grid_ladder": {"runs": briefs, "paired_diffs": diffs}})

    # 2. Action grid and residual interpolation
    options: dict[str, Any] = {}
    for grid in (coarse, default):
        variants = {}
        for key, change in ((f"g{few}", {"n_gamma": few}), (f"g{many}_residual", {"residual": True})):
            settings = {"grid": grid, **base, **change}
            variants[key] = cached_dual(run, **settings), settings
        fewer, residual = variants[f"g{few}"][0], variants[f"g{many}_residual"][0]
        options[grid_name(grid)] = {
            "runs": {f"g{many}": briefs[grid_name(grid)],
                     **{key: dual_brief(res, settings) for key, (res, settings) in variants.items()}},
            "paired_diffs": {
                f"g{many}_minus_g{few}": paired_antithetic_diff_bps(fewer, ladder[grid]),
                "residual_minus_direct": paired_antithetic_diff_bps(ladder[grid], residual),
            },
        }
    store.update(path, {"action_and_interpolation": options})

    # 3. Time step, on independent paths
    settings = {"grid": default, **base, "substeps": sub_fine, "seed": 42_000 + dim}
    refined, reference = cached_dual(run, **settings), ladder[default]
    diff, se = (1e4 * (refined["upper_bound"] - reference["upper_bound"]),
                1e4 * math.hypot(reference["std_err"], refined["std_err"]))
    store.update(path, {"substep_comparison": {
        "runs": {f"s{sub}": briefs[grid_name(default)], f"s{sub_fine}": dual_brief(refined, settings)},
        "difference": f"s{sub_fine} minus s{sub}", "mean_diff_bps": diff, "unpaired_se_diff_bps": se,
    }})

    # 4. Finest pair of grids
    pair, pair_briefs = {}, {}
    for grid in (fine, finest):
        settings = {"grid": grid, **base, "n_outer": p.outer_finest, "seed": 43_000 + dim}
        pair[grid] = cached_dual(run, **settings)
        pair_briefs[grid_name(grid)] = dual_brief(pair[grid], settings)
    finest_diff = paired_antithetic_diff_bps(pair[fine], pair[finest])
    store.update(path, {"finest_grid_check": {
        "runs": pair_briefs, "paired_diffs": {f"{grid_name(finest)}_minus_{grid_name(fine)}": finest_diff}}})

    # 5. Final bracket on the grid selected by the ladder
    check = diffs[f"{grid_name(fine)}_minus_{grid_name(default)}"]
    passed = check["abs_diff_plus_1p96_se_bps"] < GRID_TOLERANCE_BPS  # False for NaN
    escalate = ctx.auto_escalate and not passed
    selected = fine if escalate else default
    statement = (f"|{grid_name(fine)} - {grid_name(default)}| + 1.96 SE = "
                 f"{check['abs_diff_plus_1p96_se_bps']:.3f} bps, limit {GRID_TOLERANCE_BPS} bps")
    reason = statement + (
        ": escalated" if escalate else ": criterion passed" if passed
        else ": criterion failed, automatic escalation disabled")
    print(f"[{run.name}] final grid {grid_name(selected)}: {reason}", flush=True)
    store.update(path, {
        "selected_grid": selected, "escalated": escalate, "escalation_reason": reason,
        "b_grid_check": {
            "tolerance_bps": GRID_TOLERANCE_BPS, "default_grid": default, "default_grid_passed": passed,
            "fine_minus_default": check,
            "finest_minus_fine": finest_diff,
            "fine_grid_passed": finest_diff["abs_diff_plus_1p96_se_bps"] < GRID_TOLERANCE_BPS,
        },
    })
    lower = run.oos(61_000 + dim, name="final_lower_bound", n_paths=p.n_oos_final)
    settings = {"grid": selected, **base, "n_outer": p.outer_final, "seed": 51_000 + dim}
    upper = cached_dual(run, **settings)
    final = bracket(lower["price"], lower["std_err"], upper["upper_bound"], upper["std_err"], run.price)
    store.update(path, {"final_bracket": {
        **final, "selected_grid": selected, "escalation_reason": reason,
        "nonfinite_greek_count": upper["nonfinite_greek_count"],
        "lower_n_paths": lower["n_paths"], "lower_seed": lower["seed"],
        "variance_reduction_factor": lower["variance_reduction_factor"],
        "upper_run": dual_brief(upper, settings), "checkpoint_sha256": run.sha, "completed_utc": utc_now(),
        "runtime_device": ctx.manifest,
    }})
    print(f"[{run.name}] bracket [{final['ci95_interval'][0]:.6f}, {final['ci95_interval'][1]:.6f}], mean gap "
          f"{final['mean_gap_bps']:.2f} +/- {final['gap_se_bps']:.2f} bps, price inside: "
          f"{final['point_in_ci95']}", flush=True)
    run.close()


def stage_dual_refine(ctx: Context) -> None:
    store = ctx.store("dual_refine")
    for dim in DIMS:
        with ctx.guard(store, f"dimensions/{dim}d"):
            refine_dimension(ctx, store, dim)


# ---------------------------------------------------------------------------
# Stage D: robustness_seeds5.json
# ---------------------------------------------------------------------------
def spread(values: Sequence[float], scale: float = 1.0) -> dict[str, float]:
    x = scale * np.asarray(values, dtype=np.float64)
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else math.nan,
            "min": float(x.min()), "max": float(x.max()), "range": float(np.ptp(x)), "n": len(x)}


def containment(prices: Mapping[str, float], interval: Sequence[float] | None, source: str) -> dict[str, Any]:
    if interval is None:
        return {"available": False, "source": source}
    low, high = interval
    inside = {key: bool(low <= price <= high) for key, price in prices.items()}
    return {"available": True, "source": source, "ci95_interval": [low, high], "price_in_ci95": inside,
            "n_inside": sum(inside.values()), "n": len(inside), "all_inside": all(inside.values())}


def check_stored_seed(metrics: Mapping[str, Any], dim: int, seed: int, sha: str) -> dict[str, Any]:
    """Match a checkpoint in ``results/`` with the metrics and the configuration recorded for it."""
    row = ((metrics.get(f"pinn{dim}d") or {}).get("per_seed") or {}).get(str(seed))
    if row is None:
        return {"available": False}
    if row["checkpoint_sha256"] != sha:
        raise ValueError(f"checkpoint of {dim}D seed {seed} does not match results/fltorch_metrics.json")
    mine = json_sanitize(shape_config(dim))
    # Not comparable: verbosity, and arguments the recorded preset leaves at their defaults.
    keys = set(mine) & set(row["config"]) - {"log_every"}
    wrong = {k: (mine[k], row["config"][k]) for k in keys if mine[k] != row["config"][k]}
    if wrong:
        raise ValueError(f"{dim}D seed {seed} was trained with another configuration: {wrong}")
    oos = row["oos"]["pinn"]
    return {"available": True, "sha256_verified": True, "config_verified": True,
            "stored_oos_price": oos["price"], "stored_oos_std_err": oos["std_err"]}


def summarize_seeds(ctx: Context, store: Store, dim: int, metrics: Mapping[str, Any]) -> None:
    key = f"{dim}d"
    entries = {s: e for s, e in sorted((store.get("dimensions", key, "per_seed") or {}).items())
               if "pinn_price" in e and "oos" in e}
    if not entries:
        return
    prices = {s: e["pinn_price"] for s, e in entries.items()}
    summary: dict[str, Any] = {
        "seeds": list(entries), "complete": len(entries) == 5,
        "pinn_price": spread(list(prices.values())),
        "pinn_price_dispersion_bps": spread(list(prices.values()), 1e4),
        "oos_price": spread([e["oos"]["price"] for e in entries.values()]),
        "oos_dispersion_bps": spread([e["oos"]["price"] for e in entries.values()], 1e4),
        "pinn_minus_oos_bps": {s: e["oos"]["pinn_minus_oos_bps"] for s, e in entries.items()},
        "mean_pde_rmse": spread([e["mean_pde_rmse"] for e in entries.values()]),
    }
    if dim == 2:
        for name in ("pinn_vs_fd_bps", "pinn_minus_fd_bps", "surface_err_median_bps", "surface_err_max_bps"):
            values = [e["fd2d"][name] for e in entries.values() if "fd2d" in e]
            if values:
                summary[name] = spread(values)
    audits = {s: e["shape_audit"] for s, e in entries.items() if "shape_audit" in e}
    summary["shape_audit"] = {
        "passed_strict": {s: a["passed_strict"] for s, a in audits.items()},
        "passed_all_gates": {s: a["passed_all_gates"] for s, a in audits.items()},
        "max_pde_rms": {s: a["summary"]["max_pde_rms"] for s, a in audits.items()},
    }
    standard = ((metrics.get("dual_fl") or {}).get(key) or {}).get("ci95_interval")
    refined = (ctx.store("dual_refine").get("dimensions", key, "final_bracket") or {}).get("ci95_interval")
    summary["containment"] = {
        "standard": containment(prices, standard, "results/fltorch_metrics.json dual_fl"),
        "refined": containment(prices, refined, f"{FILES['dual_refine']} final_bracket"),
    }
    store.update(("dimensions", key), {"summary": summary})
    print(f"[seeds5 {key}] price {summary['pinn_price']['mean']:.6f} +/- {summary['pinn_price']['std']:.6f} "
          f"over {len(entries)} seeds", flush=True)


def stage_seeds5(ctx: Context) -> None:
    store = ctx.store("seeds5")
    metrics = read_json(RESULTS / "fltorch_metrics.json")
    for dim in DIMS:
        for seed in range(2026, 2031):
            path = ("dimensions", f"{dim}d", "per_seed", str(seed))
            with ctx.guard(store, "/".join(path)):
                stored = seed <= 2028
                suffix = "" if seed == 2026 else f"_s{seed}"
                folder = RESULTS / "checkpoints" if stored else ctx.ckpt_dir
                run = ModelRun(
                    ctx, store, path, dim=dim, seed=seed, train=not stored,
                    config=shape_config(dim) if stored else ctx.profile.config(shape_config(dim)),
                    contract=GMWBContract() if stored else ctx.profile.contract(GMWBContract()),
                    checkpoint=folder / f"fl_pinn_{dim}d{suffix}.pt",
                )
                check = check_stored_seed(metrics, dim, seed, run.sha) if stored else None
                oos = run.oos(seed + OOS_OFFSET[dim])
                if check is not None:
                    if check["available"]:
                        check["oos_minus_stored_bps"] = 1e4 * (oos["price"] - check["stored_oos_price"])
                    store.update(path, {"stored_metrics_check": check})
                if dim == 2:
                    run.fd2d()
                run.audit(AUDIT_SEED + dim)
                run.finish()
        # Always recomputed: the refined bracket may have appeared since the seeds were run.
        with ctx.guard(store, f"dimensions/{dim}d/summary"):
            summarize_seeds(ctx, store, dim, metrics)


# ---------------------------------------------------------------------------
# Stage E: robustness_regimes4d.json
# ---------------------------------------------------------------------------
def regime_metadata(contract: GMWBContract, market: HestonHWParams) -> dict[str, Any]:
    slopes = asymptotic_slopes(contract)
    return {
        "feller_lhs_2_kappa_theta": 2.0 * market.kappa_v * market.theta_v,
        "feller_rhs_xi_squared": market.xi**2,
        "feller_satisfied": market.feller_satisfied(),
        "min_correlation_eigenvalue": float(np.linalg.eigvalsh(market.correlation_matrix()).min()),
        "asymptotic_slopes": {k: float(slopes[k]) for k in range(1, contract.n_periods + 1)},
    }


def static_baseline(
    ctx: Context, store: Store, key: str, contract: GMWBContract, market: HestonHWParams, seed: int
) -> dict[str, Any]:
    """OOS value of withdrawing ``min(G, a)`` at every anniversary and never surrendering."""
    p, path = ctx.profile, ("regimes", key)
    job = {"smoke": p.smoke, "contract": contract, "market_params": market, "n_paths": p.n_oos,
           "batch_size": p.oos_batch, "substeps_per_year": p.substeps[0], "control_variate": True, "seed": seed}
    block = store.get(*path, "static_baseline")
    if ctx.reusable(block, job):
        return block
    res = run_oos(ctx, static_guaranteed_policy_fn(contract), 4, contract, market, None, seed, p.n_oos)
    block = json_sanitize(ctx.stamp({"policy": "gamma = min(G, a), never surrender", **res}, job))
    store.update(path, {"static_baseline": block})
    return block


def control_gain(oos: Mapping[str, Any], static: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "gain_bps": 1e4 * (oos["price"] - static["price"]),
        "common_seed": oos["seed"] == static["seed"],
        # Common paths correlate the two estimates, usually positively, which this SE ignores.
        "unpaired_se_bps": 1e4 * math.hypot(oos["std_err"], static["std_err"]),
    }


def summarize_regime(store: Store, key: str) -> None:
    regime = store.get("regimes", key) or {}
    runs = {name: r for name, r in (regime.get("runs") or {}).items() if "oos" in r}
    shapes = {name: r for name, r in runs.items() if name.startswith("shape_")}
    if not shapes:
        return
    prices = {name: r["pinn_price"] for name, r in shapes.items()}
    refined = (shapes.get("shape_s2026") or {}).get("dual_refined") or {}
    interval = (refined.get("bracket_vs_own_oos") or {}).get("ci95_interval")
    summary: dict[str, Any] = {
        "shape_pinn_price": spread(list(prices.values())),
        "shape_pinn_price_dispersion_bps": spread(list(prices.values()), 1e4),
        "shape_oos_price": spread([r["oos"]["price"] for r in shapes.values()]),
        "pinn_minus_oos_bps": {name: r["oos"]["pinn_minus_oos_bps"] for name, r in runs.items()},
        "containment": containment(prices, interval, "dual_refined of shape_s2026"),
    }
    if "static_baseline" in regime:
        summary["optimal_control_gain"] = {
            name: control_gain(r["oos"], regime["static_baseline"]) for name, r in runs.items()}
    store.update(("regimes", key), {
        "summary": summary, "refined_bracket": refined.get("bracket_vs_own_oos")})


def stage_regimes4d(ctx: Context) -> None:
    store, p = ctx.store("regimes4d"), ctx.profile
    for key, regime in REGIMES.items():
        contract, market = p.contract(regime["contract"]), regime["market"]
        store.update(("regimes", key), {
            "name": regime["name"], "contract": contract, "market_params": market, "bounds": DomainBounds(),
            "metadata": regime_metadata(contract, market),
        })
        with ctx.guard(store, f"regimes/{key}/static_baseline"):
            static_baseline(ctx, store, key, contract, market, 2026 + regime["oos_offset"])
        runs = [(f"shape_s{s}", s, shape_config(4)) for s in (2026, 2027, 2028)]
        runs.append(("rwf_s2026", 2026, rwf_config(48, True)))
        for name, seed, cfg in runs:
            path = ("regimes", key, "runs", name)
            with ctx.guard(store, "/".join(path)):
                run = ModelRun(ctx, store, path, dim=4, seed=seed, config=p.config(cfg), contract=contract,
                               market=market, checkpoint=ctx.ckpt_dir / f"regime_{key}_{name}.pt")
                oos = run.oos(seed + regime["oos_offset"])
                run.audit(regime["audit_seed"])
                if name == "shape_s2026":
                    n_w, n_a = p.grids[2]
                    run.dual("dual_refined", regime["dual_seed"], p.outer_regime,
                             f"refined_{p.outer_regime}_{n_w}x{n_a}", oos)
                elif name == "rwf_s2026":
                    run.screening(regime["dual_seed"], oos)
                run.finish()
        with ctx.guard(store, f"regimes/{key}/summary"):
            summarize_regime(store, key)


RUNNERS: dict[str, Callable[[Context], None]] = {
    "hardware_rwf": stage_hardware_rwf,
    "ablation4d": stage_ablation4d,
    "dual_refine": stage_dual_refine,
    "seeds5": stage_seeds5,
    "regimes4d": stage_regimes4d,
}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Staged experiments for the paper revision.")
    parser.add_argument("--stages", nargs="+", choices=(*STAGES, "all"), default=["all"])
    parser.add_argument("--out-dir", type=Path, default=Path("results_exp_paper"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--smoke", action="store_true", help="tiny budgets that only check that all stages run")
    parser.add_argument("--no-auto-escalate", action="store_true",
                        help="keep the final dual bracket on 101x51 even if the grid check fails")
    parser.add_argument("--force", action="store_true", help="recompute results that are already stored")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested, but CUDA is not available")
    name = args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)

    out_dir = args.out_dir.resolve()
    if out_dir == RESULTS.resolve():
        parser.error("--out-dir must not be results/, whose checkpoints are inputs of this script")
    for file in sorted(set(FILES.values())):
        if (out_dir / file).exists() and read_json(out_dir / file).get("smoke") != args.smoke:
            parser.error(f"{out_dir / file} mixes smoke and full results: use another --out-dir")

    manifest = build_manifest(device, sys.argv[1:] if argv is None else argv)
    ctx = Context(device=device, out_dir=out_dir, profile=SMOKE if args.smoke else Profile(),
                  manifest=manifest, force=args.force, auto_escalate=not args.no_auto_escalate)
    print(f"[paper] {manifest['cpu_model']}, {manifest['omp_threads']} threads, device={device}, "
          f"gpu={manifest['gpu_name']}, out={out_dir}", flush=True)
    started = time.perf_counter()
    for stage in STAGES:
        if stage in args.stages or "all" in args.stages:
            stage_start = time.perf_counter()
            RUNNERS[stage](ctx)
            print(f"[paper] stage {stage} finished in {time.perf_counter() - stage_start:.1f}s", flush=True)
    print(f"[paper] total {time.perf_counter() - started:.1f}s, {len(ctx.failures)} failed sub-jobs"
          f"{': ' + ', '.join(ctx.failures) if ctx.failures else ''}", flush=True)
    return 1 if ctx.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
