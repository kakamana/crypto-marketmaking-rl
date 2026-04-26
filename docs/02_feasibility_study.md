# Feasibility Study — Crypto Market-Making (RL)

## 1. Data feasibility

### Primary: Synthetic order book + trades
- **Generator:** `src/cryptomm_rl/data.py::simulate_session`
- **Size:** 1 trading session (8h) sampled at 1s = 28,800 snapshots × ~4 levels per side. With trades + quotes joined, ~**100,000+ rows**.
- **Schema (snapshots):** `t, mid, micro_price, spread, vol_imbalance, queue_depth_bid, queue_depth_ask, sigma_short, last_trade_side, last_trade_size`.
- **Schema (trades):** `t, price, size, side` from a Poisson-arrival generator with size from a mixture of small / medium / large flow.

### Reference benchmarks
- **Avellaneda & Stoikov (2008)** — closed-form quoting under HFT.
- **Cartea, Jaimungal, Penalva (2015)** — *Algorithmic and High-Frequency Trading* (book).
- **Guéant, Lehalle, Fernandez-Tapia (2013)** — risk-neutral inventory adjustments.

## 2. Technical feasibility
- **Algorithmic shortlist**
  - Greedy heuristic: quote at mid ± half-spread, no inventory adjustment.
  - Avellaneda-Stoikov closed-form (production baseline).
  - Tabular Q-learning over inventory bands × vol bands (notebook).
  - PPO via stable-baselines3 (production target, GPU optional).
- **Compute:** CPU for AS + tabular Q; GPU for PPO.
- **Serving:** FastAPI; the AS quote is a one-line formula evaluation.

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small container | ~$8 |
| Storage | ~$1 |
| **Total** | **~$9 / mo** |

**Value:** the framework is the *bench*, not the production policy. Internal value is in iteration speed: drop in a new state representation, retrain Q in 5 minutes, see whether it improves the inventory bust rate.

## 4. Operational feasibility
- **Reproducibility:** simulator is deterministic given seed.
- **Monitoring:** log spread capture, inventory trajectory, fill counts; alert if |q| > 0.20 BTC for > 60 s.
- **Recalibration:** Q-table refit weekly on new sessions.

## 5. Ethical / legal feasibility
- **Data:** synthetic only; no exchange-licensed feeds bundled.
- **Market manipulation:** N/A (no live trading).
- **Reproducibility:** every backtest deterministic from the seed.

## 6. Recommendation
**Go.** The simulator is a faithful enough microstructure for the Avellaneda-Stoikov vs Q comparison to be informative. The PyTorch / PPO leg ships separately as the production target.
