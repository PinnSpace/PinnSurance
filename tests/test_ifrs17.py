"""CPU unit tests for IFRS 17 Variable Fee Approach (VFA) valuation & CSM amortization."""

from __future__ import annotations

import json
import unittest
from typing import Any

import numpy as np

from pinnsurance.benchmarks.ifrs17 import (
    compute_survival_coverage_units,
    format_ifrs17_markdown,
    generate_nonfinancial_scenarios,
    run_ifrs17_vfa_valuation,
)
from pinnsurance.benchmarks.solvency2 import generate_portfolio, generate_solvency2_scenarios
from pinnsurance.specs import GMWBContract, HestonHWParams, PINOParamRanges


class _MockPINOModel:
    """Fast deterministic duck-typed PINO model exposing ``price_portfolio_scenarios``."""

    def __init__(self, contract: GMWBContract | None = None, hhw: HestonHWParams | None = None) -> None:
        self.contract = contract if contract is not None else GMWBContract()
        self.hhw_params = hhw if hhw is not None else HestonHWParams()

    def price_portfolio_scenarios(
        self,
        policies: dict[str, Any],
        scenarios: dict[str, Any],
        batch_size: int = 100_000,
        compute_greeks: bool = False,
        use_amp: bool = False,
        period_k: int = 1,
    ) -> dict[str, np.ndarray]:
        del batch_size, compute_greeks, use_amp, period_k
        w0 = np.asarray(policies["w0"], dtype=np.float64)
        a0 = np.asarray(policies["a0"], dtype=np.float64)
        g = np.asarray(policies["g"], dtype=np.float64)
        alpha = np.asarray(policies["alpha"], dtype=np.float64)
        x0 = np.asarray(policies["x0"], dtype=np.float64)

        s_mult = np.asarray(scenarios["s_mult"], dtype=np.float64)
        v = np.asarray(scenarios["v"], dtype=np.float64)
        r = np.asarray(scenarios["r"], dtype=np.float64)

        # Synthetic GMWB-like fair value: rises with guarantee rate g, variance v, and lower wealth/rates;
        # falls with 10-year cumulative fee drag alpha*T and older age x0. Produces both profitable and onerous cohorts.
        w_sp = s_mult[:, None] * w0[None, :]
        guarantee_floor = a0[None, :] * (0.68 + 3.40 * g[None, :] - 0.006 * (x0[None, :] - 60.0))
        vol_addon = 0.25 * np.sqrt(np.maximum(v[:, None], 1e-4)) * a0[None, :]
        rate_adj = -1.00 * (r[:, None] - self.hhw_params.r0) * a0[None, :]
        fee_drag = np.exp(-float(self.contract.maturity) * alpha[None, :])
        prices = np.maximum(w_sp * fee_drag, guarantee_floor + vol_addon + rate_adj)
        return {"prices": prices.astype(np.float64)}


class TestIFRS17VFA(unittest.TestCase):
    """Unit tests for IFRS 17 VFA accounting identities, survival units, and CSM schedule."""

    def test_accounting_identity_mixed_portfolio_mock_pino_and_pricer_fn(self) -> None:
        """Exact identity BEL + RA + CSM - Loss_Component == Premium (< 1e-9 rel) on mixed portfolio."""
        contract = GMWBContract()
        hhw = HestonHWParams()
        policies = generate_portfolio(n_policies=240, seed=101, notional_per_policy=contract.a0)
        scenarios = generate_solvency2_scenarios(n_scenarios=80, hhw_params=hhw, seed=102)
        mock_pino = _MockPINOModel(contract=contract, hhw=hhw)

        # 1) Duck-typed pino_model path
        report = run_ifrs17_vfa_valuation(
            mock_pino,
            policies,
            scenarios,
            contract=contract,
            confidence_level=0.75,
            ra_method="var_coc",
            coc_rate=0.06,
            horizon_years=10,
            chunk_size=5_000,
        )

        # Ensure mixed profitable + onerous portfolio
        self.assertGreater(report["profitable_group_count"], 0)
        self.assertGreater(report["onerous_group_count"], 0)
        self.assertGreater(report["csm"], 0.0)
        self.assertGreater(report["loss_component"], 0.0)
        self.assertGreaterEqual(report["ra"], 0.0)
        self.assertGreaterEqual(report["ra_var_based"], 0.0)
        self.assertGreaterEqual(report["ra_coc_based"], 0.0)

        # Portfolio accounting identity to < 1e-9 relative error
        lhs = report["bel"] + report["ra"] + report["csm"] - report["loss_component"]
        rel_err = abs(lhs - report["premium"]) / max(abs(report["premium"]), 1.0)
        self.assertLess(rel_err, 1e-9)
        self.assertLess(report["relative_identity_error"], 1e-9)
        self.assertAlmostEqual(
            report["insurance_liability_total"],
            report["bel"] + report["ra"] + report["csm"],
            places=9,
        )

        # Per-cohort accounting identity
        for ch in report["cohorts"]:
            ch_lhs = ch["bel"] + ch["ra"] + ch["csm"] - ch["loss_component"]
            ch_rel_err = abs(ch_lhs - ch["premium"]) / max(abs(ch["premium"]), 1.0)
            self.assertLess(ch_rel_err, 1e-9)

        # JSON-serializability check
        encoded = json.dumps(report)
        self.assertIsInstance(encoded, str)

        # 2) Callable pricer_fn fallback path (with array scenarios)
        def analytical_pricer(pol: dict[str, np.ndarray], scn: dict[str, np.ndarray]) -> np.ndarray:
            return mock_pino.price_portfolio_scenarios(pol, scn)["prices"]

        scn_array = np.column_stack([scenarios["s_mult"], scenarios["v"], scenarios["r"]])
        report_fn = run_ifrs17_vfa_valuation(
            None,
            policies,
            scn_array,
            contract=contract,
            pricer_fn=analytical_pricer,
            ra_method="var",
        )
        self.assertLess(report_fn["relative_identity_error"], 1e-9)
        self.assertAlmostEqual(report_fn["bel"], report["bel"], places=9)
        self.assertAlmostEqual(report_fn["ra"], report["ra_var_based"], places=9)

    def test_non_offsetting_rule_profitable_and_onerous_groups(self) -> None:
        """One profitable group (+100) and one onerous group (-100) yield CSM == 100 and Loss == 100."""
        # Two policies placed in distinct (age, g) cohorts with deterministic scenario (RA = 0)
        policies = {
            "w0": np.array([1.0, 1.0], dtype=np.float64),
            "a0": np.array([1.0, 1.0], dtype=np.float64),
            "x0": np.array([58.0, 72.0], dtype=np.float64),
            "g": np.array([0.07, 0.11], dtype=np.float64),
            "kappa": np.array([0.10, 0.10], dtype=np.float64),
            "alpha": np.array([0.015, 0.015], dtype=np.float64),
            "notional": np.array([1000.0, 1000.0], dtype=np.float64),
            "premium": np.array([1000.0, 1000.0], dtype=np.float64),
        }
        # Constant scenarios -> zero dispersion -> RA == 0.0
        scenarios = np.ones((10, 1), dtype=np.float64)

        # Policy 0: BEL = 900 -> Net Inflow = +100 (profitable -> CSM = 100)
        # Policy 1: BEL = 1100 -> Net Inflow = -100 (onerous -> Loss_Component = 100)
        def fixed_pricer(pol: dict[str, np.ndarray], scn: dict[str, np.ndarray]) -> np.ndarray:
            n_s = scn["s_mult"].shape[0]
            base = np.array([0.9, 1.1], dtype=np.float64)
            return np.broadcast_to(base[None, :], (n_s, 2)).copy()

        report = run_ifrs17_vfa_valuation(
            None,
            policies,
            scenarios,
            pricer_fn=fixed_pricer,
            age_edges=(55, 65, 76),
            g_edges=(0.06, 0.09, 0.12),
        )

        self.assertAlmostEqual(report["ra"], 0.0, places=12)
        self.assertAlmostEqual(report["bel"], 2000.0, places=12)
        self.assertAlmostEqual(report["premium"], 2000.0, places=12)
        self.assertAlmostEqual(report["csm"], 100.0, places=12)
        self.assertAlmostEqual(report["loss_component"], 100.0, places=12)
        self.assertEqual(report["profitable_group_count"], 1)
        self.assertEqual(report["onerous_group_count"], 1)
        self.assertLess(report["offset_check_err"], 1e-12)

    def test_out_of_range_policies_raise_unless_clipped(self) -> None:
        """Policies outside the cohort edges raise by default and are clipped only on request."""

        def flat_pricer(pol: dict[str, np.ndarray], scn: dict[str, np.ndarray]) -> np.ndarray:
            return np.full((scn["s_mult"].shape[0], pol["w0"].shape[0]), 0.95, dtype=np.float64)

        def run(x0: list[float], g: list[float], **kwargs: Any) -> dict[str, Any]:
            n = len(x0)
            policies = {
                "w0": np.ones(n),
                "a0": np.ones(n),
                "x0": np.array(x0, dtype=np.float64),
                "g": np.array(g, dtype=np.float64),
                "notional": np.full(n, 100.0),
            }
            return run_ifrs17_vfa_valuation(
                None, policies, np.ones((4, 1)), pricer_fn=flat_pricer, **kwargs
            )

        # Values exactly on the default outer edges are in range.
        on_edges = run([55.0, 76.0], [0.05, 0.15])
        self.assertEqual(on_edges["cohort_matrix"]["g_edges"], [0.05, 0.08, 0.11, 0.15])
        self.assertEqual(on_edges["n_policies_clipped"], 0)
        self.assertEqual(on_edges["cohort_matrix"]["n_policies"], [[1, 0, 0], [0, 0, 0], [0, 0, 1]])

        cases = (
            ("g", [60.0, 60.0], [0.04, 0.09], [[1, 1, 0], [0, 0, 0], [0, 0, 0]]),
            ("g", [60.0, 60.0], [0.09, 0.16], [[0, 1, 1], [0, 0, 0], [0, 0, 0]]),
            ("x0", [54.0, 65.0], [0.09, 0.09], [[0, 1, 0], [0, 1, 0], [0, 0, 0]]),
            ("x0", [65.0, 77.0], [0.09, 0.09], [[0, 0, 0], [0, 1, 0], [0, 1, 0]]),
        )
        for field, x0, g, expected_counts in cases:
            with self.subTest(field=field, x0=x0, g=g):
                with self.assertRaisesRegex(ValueError, f"1 of 2 policies have '{field}' outside"):
                    run(x0, g)
                clipped = run(x0, g, clip_out_of_range=True)
                self.assertEqual(clipped["n_policies_clipped"], 1)
                self.assertEqual(clipped["cohort_matrix"]["n_policies"], expected_counts)
                self.assertLess(clipped["relative_identity_error"], 1e-9)
                self.assertIn("1 policies lie outside", format_ifrs17_markdown(clipped))

        # Non-finite values cannot be assigned to a cohort, even with clipping.
        with self.assertRaisesRegex(ValueError, "non-finite"):
            run([60.0], [float("nan")], clip_out_of_range=True)

    def test_survival_coverage_units_monotonic_in_age_and_horizon(self) -> None:
        """Survival S(t) satisfies S(0)==1, 0 < S(t+1) < S(t) <= 1, and decreases strictly with age."""
        ages = np.array([55.0, 62.0, 69.0, 75.0], dtype=np.float64)
        surv = compute_survival_coverage_units(ages, maturities=10)

        self.assertEqual(surv.shape, (4, 11))
        np.testing.assert_allclose(surv[:, 0], 1.0, atol=1e-15)
        self.assertTrue(np.all(surv > 0.0))
        self.assertTrue(np.all(surv <= 1.0))

        # Strictly monotonically decreasing with horizon t
        self.assertTrue(np.all(np.diff(surv, axis=1) < 0.0))
        # Strictly monotonically decreasing with issue age x0 for every t >= 1
        self.assertTrue(np.all(np.diff(surv[:, 1:], axis=0) < 0.0))

        # Custom mortality_fn matches default Gompertz to near machine precision
        from pinnsurance.specs import gompertz_mortality

        surv_quad = compute_survival_coverage_units(ages, maturities=10, mortality_fn=gompertz_mortality)
        np.testing.assert_allclose(surv_quad, surv, rtol=1e-12, atol=1e-12)

    def test_csm_amortization_releases_100_pct_zero_and_positive_accretion(self) -> None:
        """CSM schedule releases 100% of initial CSM over horizon_years, leaving closing_csm == 0."""
        policies = {
            "w0": np.array([1.2, 1.1, 1.3], dtype=np.float64),
            "a0": np.array([1.0, 0.9, 0.8], dtype=np.float64),
            "x0": np.array([58.0, 64.0, 70.0], dtype=np.float64),
            "g": np.array([0.07, 0.08, 0.09], dtype=np.float64),
            "notional": np.array([100.0, 150.0, 200.0], dtype=np.float64),
            "premium": np.array([130.0, 180.0, 250.0], dtype=np.float64),
        }
        scenarios = np.ones((8, 1), dtype=np.float64)

        def profitable_pricer(pol: dict[str, np.ndarray], scn: dict[str, np.ndarray]) -> np.ndarray:
            n_s = scn["s_mult"].shape[0]
            return np.full((n_s, pol["w0"].shape[0]), 0.95, dtype=np.float64)

        # Case A: zero interest accretion (discount_rates=None -> 0.0)
        rep_zero = run_ifrs17_vfa_valuation(
            None,
            policies,
            scenarios,
            pricer_fn=profitable_pricer,
            horizon_years=10,
            discount_rates=None,
        )
        sched_zero = rep_zero["csm_schedule"]
        self.assertEqual(len(sched_zero), 10)
        self.assertGreater(rep_zero["csm"], 0.0)
        total_rel_zero = sum(row["csm_released"] for row in sched_zero)
        self.assertAlmostEqual(total_rel_zero, rep_zero["csm"], delta=1e-10)
        self.assertEqual(sched_zero[-1]["closing_csm"], 0.0)
        self.assertAlmostEqual(
            rep_zero["csm_amortization_summary"]["pv_csm_released"],
            rep_zero["csm"],
            delta=1e-10,
        )

        # Case B: positive accretion rate (3.5% per year)
        rep_pos = run_ifrs17_vfa_valuation(
            None,
            policies,
            scenarios,
            pricer_fn=profitable_pricer,
            horizon_years=10,
            discount_rates=0.035,
        )
        sched_pos = rep_pos["csm_schedule"]
        self.assertEqual(len(sched_pos), 10)
        total_acc_pos = sum(row["interest_accretion"] for row in sched_pos)
        total_rel_pos = sum(row["csm_released"] for row in sched_pos)
        self.assertGreater(total_acc_pos, 0.0)
        # Undiscounted conservation: sum(released) == initial_csm + sum(accretion)
        self.assertAlmostEqual(total_rel_pos, rep_pos["csm"] + total_acc_pos, delta=1e-10)
        # Discounted conservation: PV(released) == initial_csm
        self.assertAlmostEqual(
            rep_pos["csm_amortization_summary"]["pv_csm_released"],
            rep_pos["csm"],
            delta=1e-10,
        )
        self.assertEqual(sched_pos[-1]["closing_csm"], 0.0)

    def test_format_ifrs17_markdown_contains_key_totals(self) -> None:
        """format_ifrs17_markdown produces non-empty markdown with key bridge and schedule totals."""
        contract = GMWBContract()
        hhw = HestonHWParams()
        policies = generate_portfolio(n_policies=60, seed=202, notional_per_policy=contract.a0)
        scenarios = generate_solvency2_scenarios(n_scenarios=40, hhw_params=hhw, seed=203)
        mock_pino = _MockPINOModel(contract=contract, hhw=hhw)

        report = run_ifrs17_vfa_valuation(
            mock_pino,
            policies,
            scenarios,
            contract=contract,
            horizon_years=10,
        )
        md = format_ifrs17_markdown(report)

        self.assertIsInstance(md, str)
        self.assertGreater(len(md), 200)
        self.assertIn("IFRS 17 VFA Valuation Summary", md)
        self.assertIn("Best Estimate Liability (BEL)", md)
        self.assertIn("Risk Adjustment (RA)", md)
        self.assertIn("Contractual Service Margin (CSM)", md)
        self.assertIn("Loss Component", md)
        self.assertIn("CSM Amortization Schedule", md)
        self.assertIn(f"{report['bel']:,.2f}", md)
        self.assertIn(f"{report['premium']:,.2f}", md)


class TestPerGroupCSM(unittest.TestCase):
    def test_group_schedules_reconcile(self) -> None:
        """Each group follows its own coverage units, and the groups add up to the portfolio."""
        policies = {
            "w0": np.ones(4), "a0": np.ones(4),
            "x0": np.array([56.0, 60.0, 75.0, 75.0]), "g": np.array([0.06, 0.07, 0.06, 0.14]),
            "maturity": np.array([10.0, 10.0, 4.0, 10.0]),
            "notional": np.array([100.0, 300.0, 200.0, 50.0]),
            "premium": np.array([130.0, 330.0, 300.0, 40.0]),  # the last group is onerous
        }

        def pricer(pol: dict[str, np.ndarray], scn: dict[str, np.ndarray]) -> np.ndarray:
            return np.full((scn["s_mult"].size, pol["w0"].size), 0.95)

        for rates in (None, 0.035, np.linspace(-0.01, 0.05, 10)):
            rep = run_ifrs17_vfa_valuation(
                None, policies, np.ones((3, 1)), pricer_fn=pricer, discount_rates=rates
            )
            self.assertEqual(rep["csm_amortization_mode"], "per_group")
            self.assertLessEqual(rep["max_group_reconciliation_err"], 1e-10)
            groups = rep["csm_group_schedules"]
            self.assertEqual([grp["initial_csm"] for grp in groups],
                             [ch["csm"] for ch in rep["cohorts"] if not ch["is_onerous"]])
            self.assertEqual(len(groups), 2)
            for key in ("opening_csm", "interest_accretion", "csm_released", "closing_csm", "coverage_units"):
                total = np.sum([grp[key] for grp in groups], axis=0)
                np.testing.assert_allclose(total, [row[key] for row in rep["csm_schedule"]], atol=1e-10)

            # Recompute each release from the definition.
            acc = np.zeros(10) if rates is None else np.broadcast_to(rates, 10)
            surv = compute_survival_coverage_units(policies["x0"], policies["maturity"], horizon_years=10)
            for grp, members in zip(groups, ([0, 1], [2])):
                cu = (policies["notional"][members, None] * surv[members, 1:]).sum(axis=0)
                balance = grp["initial_csm"]
                for yr in range(10):
                    balance *= 1 + acc[yr]
                    release = balance * (cu[yr] / cu[yr:].sum() if cu[yr:].sum() > 0 else 1.0)
                    self.assertAlmostEqual(grp["csm_released"][yr], release, places=10)
                    balance -= release
                self.assertAlmostEqual(balance, 0.0, places=10)
            # The four-year group has earned its whole margin by the end of its own coverage.
            np.testing.assert_allclose(groups[1]["csm_released"][4:], 0.0, atol=1e-10)

            # Pooling the coverage units, as before the fix, gives a different first-year release.
            pooled = (policies["notional"][:3, None] * surv[:3, 1:]).sum(axis=0)
            first = rep["csm"] * (1 + acc[0]) * pooled[0] / pooled.sum()
            self.assertGreater(abs(rep["csm_schedule"][0]["csm_released"] - first), 1.0)


class TestNonFinancialRiskAdjustment(unittest.TestCase):
    def setUp(self) -> None:
        self.policies = generate_portfolio(n_policies=150, seed=7)
        self.financial = generate_solvency2_scenarios(n_scenarios=200, seed=8)
        self.shocks = generate_nonfinancial_scenarios(200, seed=9)
        self.model = _MockPINOModel()

    def _run(self, scenarios: Any, **kwargs: Any) -> dict[str, Any]:
        rep = run_ifrs17_vfa_valuation(self.model, self.policies, scenarios, **kwargs)
        self.assertLess(rep["relative_identity_error"], 1e-9)
        self.assertEqual(rep["vfa_eligibility"], "not_assessed_illustrative_gmm_bridge")
        return rep

    def test_financial_shocks_carry_no_risk_adjustment(self) -> None:
        neutral = dict(mortality_mult=np.ones(200), lapse_fraction=np.zeros(200))
        array = np.column_stack([self.financial[key] for key in ("s_mult", "v", "r")])
        for scenarios, supplied in (
            (self.financial, False), (array, False), ({**self.financial, **neutral}, True),
        ):
            for method in ("var", "coc", "var_coc"):
                rep = self._run(scenarios, ra_risk_type="non_financial", ra_method=method)
                self.assertLessEqual(rep["ra"], 1e-10)
                self.assertEqual(rep["nonfinancial_shocks_supplied"], supplied)
                self.assertEqual("zero by construction" in rep["ra_disclosure"], not supplied)
        self.assertGreater(self._run(self.financial)["ra"], 1.0)

    def test_mortality_and_lapse_shocks_give_positive_ra(self) -> None:
        for keys in (("mortality_mult",), ("lapse_fraction",), ("mortality_mult", "lapse_fraction")):
            with self.subTest(keys=keys):
                shocks = {key: self.shocks[key] for key in keys}
                alone = self._run(shocks, ra_risk_type="non_financial")
                self.assertGreater(alone["ra"], 1.0)
                self.assertGreater(alone["ra_coc_based"], 0.0)
                self.assertEqual(alone["ra_classification"], "non_financial_mortality_lapse_ra")
                # Adding financial shocks changes nothing.
                mixed = self._run({**self.financial, **shocks}, ra_risk_type="non_financial")
                self.assertEqual(mixed["ra"], alone["ra"])
                self.assertEqual(mixed["bel"], alone["bel"])
        json.dumps(alone)
        self.assertIn("non_financial_mortality_lapse_ra", format_ifrs17_markdown(alone))

    def test_shocks_from_first_principles(self) -> None:
        """Mortality enters as the equivalent Gompertz age shift and lapses at surrender value."""
        from pinnsurance.specs import gompertz_mortality, surrender_payoff

        np.testing.assert_allclose(gompertz_mortality(3.0, 65.0 + np.log(1.4) / 0.085),
                                   1.4 * gompertz_mortality(3.0, 65.0), rtol=1e-12)
        pol, scale = self.policies, self.policies["notional"]
        base = {"s_mult": np.ones(1), "v": np.array([0.04]), "r": np.array([0.03])}
        pay = scale * surrender_payoff(pol["w0"], pol["a0"], pol["g"], pol["kappa"])
        totals = []
        for mult, lapse in zip(self.shocks["mortality_mult"], self.shocks["lapse_fraction"]):
            aged = dict(pol, x0=np.clip(pol["x0"] + np.log(mult) / 0.085, 55.0, 75.0))
            value = scale * self.model.price_portfolio_scenarios(aged, base)["prices"][0]
            totals.append(np.sum((1 - lapse) * value + lapse * pay))
        self.model.param_ranges = PINOParamRanges()
        rep = self._run(self.shocks, ra_risk_type="non_financial", ra_method="var")
        self.assertGreater(rep["n_mortality_shifts_clipped"], 0)
        self.assertAlmostEqual(rep["ra"], np.quantile(totals, 0.75) - np.mean(totals), places=7)

        # Chunking the scenarios does not change the result.
        small = self._run(self.shocks, ra_risk_type="non_financial", ra_method="var", chunk_size=700)
        self.assertAlmostEqual(small["ra"], rep["ra"], places=8)

    def test_market_proxy_is_labelled(self) -> None:
        rep = self._run({**self.financial, **self.shocks})
        self.assertEqual(rep["ra"], self._run(self.financial, ra_risk_type="market_proxy")["ra"])
        self.assertEqual(rep["ra_classification"], "illustrative_market_risk_proxy")
        self.assertEqual(rep["ra_disclosure"], (
            "Uses financial market shocks as an illustrative proxy; IFRS 17 B86-B92 requires "
            "non-financial risk."
        ))

    def test_invalid_inputs(self) -> None:
        for scenarios, message in (
            (dict(mortality_mult=np.array([1.0, 0.0])), "strictly positive"),
            (dict(lapse_fraction=np.array([0.1, 1.2])), "lapse_fraction"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                self._run(scenarios, ra_risk_type="non_financial")
        with self.assertRaisesRegex(ValueError, "ra_risk_type"):
            self._run(self.financial, ra_risk_type="other")


if __name__ == "__main__":
    unittest.main()
