# PinnSurance Upgrade Experiments Summary

- **Mode:** `standard` | **Device:** `cuda` | **Seed:** `2026`

## 1. Certified Primal-Dual Bounds

| Dimension | OOS LB Mean | Dual UB Mean | PINN Est. | 95% Certified Gap (bps) |
|---|---:|---:|---:|---:|
| 2D BS | 1.02315 | 1.02239 | 1.02115 | 28.1 |
| 2D FD Oracle | 1.02315 | 1.02281 | 1.02211 | 34.0 |
| 4D Heston+HW | 1.02489 | 1.02744 | 1.02368 | 86.2 |
| 5D Mortality | 1.02041 | 1.02589 | 1.02367 | 109.1 |

## 2. Solvency II 500M-Valuation Stress & Attribution

- **Streaming Stress:** total_valuations=500000000, throughput=7356871.19542576 val/s
- **1-Yr Forward BOF 99.5% VaR SCR:** 274995.39976021147
- **Diversification Benefit:** 6.07%

## 3. Dynamic Hedging Stress Lab

- **Hedging Efficiency Frontier:** completed
- **Model-Misspecification Regimes:** completed
- **5D Stochastic-Mortality Hedging:** completed
- **FiLM-PINO Portfolio Hedging:** completed
- **Ito P&L Attribution:** completed

## 4. Actuarial & Behavioral Extensions

- **Dynamic Lapse Risk Charge:** +78.1 bps
- **Annual Ratchet Option Value:** +1033.0 bps
