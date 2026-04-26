# Methodology — Crypto Market-Making (RL)

Three quoting policies, one simulator:
1. **Greedy** — quote at mid ± half-spread; no inventory adjustment.
2. **Avellaneda-Stoikov** — closed-form optimal quoting with inventory penalty.
3. **Tabular Q-learning** — discrete state (inventory band × vol band) → discrete action (skew × half-spread).

> **Production stack:** PPO with continuous actions on a richer state vector.
> **Notebook stand-in (Dataiku-compatible):** AS closed-form + tabular Q over 9 inventory bands × 5 vol bands. Pure numpy / sklearn — no PyTorch.

---

## 1. EDA plan
- Distribution of spread, mid drift per second, trade arrival rate.
- Inventory trajectory under greedy vs AS quoting (sanity).
- Fill probability as a function of quote distance from the mid.

## 2. Order-book simulator

State at time $t$:
- Mid price $S_t$ following a mean-reverting OU process: $dS_t = -\theta (S_t - \bar S) \, dt + \sigma \, dW_t$.
- Micro-price (volume-weighted mid).
- Bid/ask depths drawn from a Gamma distribution.
- Marketable trades arrive as a Poisson process with intensity $\lambda(\delta)$ depending on the quote distance $\delta$ from the mid.

Fill probability for a quote at distance $\delta$ over $\Delta t$:

$$ P(\text{fill}) = 1 - e^{-\lambda(\delta) \Delta t}, \quad \lambda(\delta) = A \cdot \exp(-k \delta) $$

This is the canonical Avellaneda-Stoikov fill model.

## 3. Avellaneda-Stoikov closed-form

Given inventory $q_t$, terminal time horizon $T$, time remaining $\tau = T - t$, vol $\sigma$, risk aversion $\gamma$, fill model parameters $(A, k)$:

**Reservation price:**

$$ r(s, q, t) = s - q \gamma \sigma^2 \tau $$

**Optimal half-spread:**

$$ \delta^* = \frac{1}{\gamma} \log\left(1 + \frac{\gamma}{k}\right) + \frac{\gamma \sigma^2 \tau}{2} $$

**Bid / ask quotes:**

$$ p^{bid} = r - \delta^*, \quad p^{ask} = r + \delta^* $$

The skew $r - s$ is proportional to the inventory — long inventory pulls both quotes down to encourage selling.

## 4. Tabular Q-learning (notebook)

State $s = (b_q, b_\sigma)$ where $b_q \in \{-4, -3, ..., 4\}$ is the inventory band (rounded to 0.05 BTC) and $b_\sigma \in \{0, ..., 4\}$ is the rolling-vol bucket.

Action $a = (\text{skew}, \delta)$ over a discrete grid:
- skew $\in \{-2, -1, 0, +1, +2\} \cdot \sigma$
- $\delta \in \{0.5, 1.0, 1.5, 2.0, 3.0\} \cdot \text{half-spread}$

Reward $r_t$ = realized PnL over the next step minus inventory-risk penalty:

$$ r_t = \Delta \text{cash}_t + q_t \cdot \Delta S_t - \gamma_q \cdot q_t^2 $$

Update:

$$ Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma_d \max_{a'} Q(s', a') - Q(s, a)] $$

with $\alpha = 0.1$, $\gamma_d = 0.95$, $\epsilon$-greedy exploration ($\epsilon = 0.1$ decaying).

## 5. PnL accounting

At each step:
- Update inventory: $q_t = q_{t-1} + \mathbb{1}_{\text{bid filled}} \cdot \text{size} - \mathbb{1}_{\text{ask filled}} \cdot \text{size}$.
- Update cash: $\text{cash}_t = \text{cash}_{t-1} - p^{bid} \cdot \mathbb{1}_{\text{bid filled}} + p^{ask} \cdot \mathbb{1}_{\text{ask filled}}$.
- Mark-to-market PnL: $\text{PnL}_t = \text{cash}_t + q_t \cdot S_t$.
- Fees: maker rebate -1 bps on each filled side; taker fee on the (rare) crossing trades.

## 6. Inventory-risk score (API layer)

For the `/quote` endpoint we return:

$$ \text{inventory\_risk\_score} = \min(|q| / 0.20, 1.0) $$

A score of 1.0 means we are at the hedge band; the UI can show a red badge.

## 7. Evaluation metrics
| Metric | Definition |
|--------|------------|
| Daily PnL | sum of mark-to-market changes over a session |
| Sharpe | annualized via `* sqrt(86400)` for per-second returns |
| Max inventory | max |q_t| over the session |
| Bust rate | fraction of sessions with |q| > 0.20 BTC at any point |
| Spread capture | mean realized spread per fill (bps) |

## 8. References
- Avellaneda & Stoikov, *High-frequency Trading in a Limit Order Book*, 2008.
- Cartea, Jaimungal, Penalva, *Algorithmic and High-Frequency Trading*, 2015.
- Guéant, Lehalle, Fernandez-Tapia, *Dealing with the Inventory Risk*, 2013.
- Schulman et al., *Proximal Policy Optimization Algorithms* (PPO), 2017.
