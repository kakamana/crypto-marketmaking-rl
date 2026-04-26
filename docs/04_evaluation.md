# Evaluation Plan — Crypto Market-Making (RL)

## 1. Held-out test set
20 fresh simulator sessions (different seed) used as the OOS evaluation set. All hyperparameters frozen at the start of the OOS period.

## 2. Primary scorecard
| Policy | Daily PnL ($) | Sharpe (sec) | Max |q| | Bust rate | Spread capture (bps) |
|--------|---------------|--------------|---------|-----------|---------------------|
| Greedy | – | – | – | – | – |
| Avellaneda-Stoikov | – | – | – | – | – |
| **Tabular Q (notebook)** | – | – | – | – | – |

## 3. Robustness
- Vol regime sweep — train on σ ∈ [0.0005, 0.001], test on σ ∈ [0.0008, 0.0015].
- Trade-arrival rate sweep — λ × {0.5, 1.0, 2.0}.
- Fee tier sweep — maker rebate {0, -1, -2} bps; taker fee {3, 5, 10} bps.

## 4. Stress tests
- **Toxic flow injection:** during 30s windows, force the marketable flow to be one-sided.
- **Sudden vol spike:** double σ for 60s mid-session.
- **Latency injection:** 200ms quote-to-fill lag.

## 5. Inventory analysis
- Time-in-band distribution (% of session in each of the 9 inventory bands).
- Distribution of inventory at session close (should be near-zero for AS and Q).

## 6. Fill economics
- Per-fill spread capture distribution.
- Fill-rate vs quote-distance curve (validation of the AS fill-model assumption).

## 7. Business impact simulation
- Scale a successful policy to N parallel sessions = N independent market-making books.
- At Sharpe 2.0 and daily PnL $2,950 / session, the per-day expectation across 10 books is ~$29,500. Net of fees, infra, and capital cost of holding a $1M margin float — what is the after-cost return?

## 8. Deployment readiness checklist
- [ ] OOS Sharpe ≥ 1.5 for the Q-learning policy
- [ ] Daily PnL ≥ $2,500 in the central regime
- [ ] Max |q| ≤ 0.20 BTC in 99% of sessions
- [ ] Bust rate ≤ 1%
- [ ] `/quote` p95 latency < 50 ms
- [ ] Model card updated with policy + simulator caveats
- [ ] UI inventory chart shows the band in real time
