# Business Requirements — Crypto Market-Making (RL)

## 1. Problem Statement
A market maker on a centralized crypto exchange must continuously quote both sides of the book. The classic failure mode is **inventory blowup**: a streak of one-sided fills leaves the maker long (or short) into a moving market, and the resulting mark-to-market loss dwarfs every spread captured beforehand. We need a quoting policy that **explicitly trades off spread capture vs inventory risk**, with a closed-form Avellaneda-Stoikov baseline and a learned RL agent that improves on it under realistic microstructure.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Trader | Net daily PnL | ≥ $2,500 / day per BTC of notional capacity |
| Risk | Bounded inventory | |q| ≤ 0.20 BTC, bust rate ≤ 1% |
| Quant Research | Reproducible benchmark | AS baseline + RL agent on the same simulator |
| Product / UI | Live quote suggestion | < 50 ms per `/quote` call |
| Compliance | Auditable policy | Quote rationale: skew, half-spread, inventory state |

## 3. Business Objectives
1. Quote both sides given a book snapshot + current inventory.
2. Beat the **greedy** quoting heuristic on Sharpe and PnL **net of inventory bust events**.
3. Match or beat the **Avellaneda-Stoikov closed-form** baseline.
4. Stay within a hard inventory band (|q| ≤ 0.20 BTC).

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Daily PnL | Net of fees | ≥ $2,500 | $1,200 (greedy) |
| Sharpe (per-second returns) | (mean - rf) / std × sqrt(86400) | ≥ 1.5 | 0.8 |
| Max inventory | max |q_t| over the day | ≤ 0.20 BTC | 0.45 |
| Inventory bust rate | fraction of episodes with |q| > 0.20 | ≤ 1% | 8% |
| Spread capture | mean realized spread / mid (bps) | ≥ 6.0 | 4.2 |

## 5. Scope
**In scope:** single venue, single pair (BTC/USDT), single agent; synthetic Poisson-arrival simulator; the policy returns a (bid, ask) pair per book snapshot.
**Out of scope:** cross-venue arbitrage, multi-pair inventory netting, smart order routing, adversarial / latency-arbitrage modeling.

## 6. Constraints & Assumptions
- **Latency:** policy must respond < 50 ms.
- **Fees:** maker rebate -1 bps, taker fee +5 bps (configurable).
- **Inventory band:** hard hedge if |q| > 0.20 BTC.
- **Compute:** CPU-only for AS + tabular Q; GPU optional for PPO.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Toxic flow / informed traders | High | High | Inventory-aware skew; widen on imbalance |
| Inventory bust on regime change | Medium | High | Hard hedge above |q| > 0.20 |
| Q-table overfits training regime | High | Medium | State aggregation: 9 inventory bands × 5 vol bands |
| Simulator-to-reality gap | High | High | Document microstructure assumptions; results are research, not live |

## 8. Timeline
- **Week 1** — Synthetic order-book simulator (Poisson arrivals + mean-reverting mid)
- **Week 2** — Avellaneda-Stoikov closed-form baseline
- **Week 3** — Tabular Q-learning over inventory bands (notebook)
- **Week 4** — API + UI order-book viewer + quote suggestion + inventory chart
- **Week 5** — Content; ship
