"""Quoting policies + tabular Q-learning trainer.

Includes:
  - GreedyPolicy
  - AvellanedaStoikovPolicy (closed-form)
  - TabularQAgent (Dataiku-compatible RL stand-in)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import (
    INVENTORY_BANDS,
    VOL_BANDS_QUANTILES,
    discretize_inventory,
    discretize_vol,
)

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

@dataclass
class Quote:
    bid: float
    ask: float
    skew: float
    half_spread: float


class GreedyPolicy:
    """Naive baseline: quote at mid +/- half-spread, no inventory adjustment."""

    def quote(self, mid: float, spread: float, sigma: float, q: float, t_remaining: float) -> Quote:
        hs = spread / 2.0
        return Quote(bid=mid - hs, ask=mid + hs, skew=0.0, half_spread=hs)


@dataclass
class AvellanedaStoikovPolicy:
    """Closed-form Avellaneda-Stoikov quoting.

    Parameters
    ----------
    gamma : risk aversion
    k : fill-intensity decay
    """
    gamma: float = 0.05
    k: float = 1.5e3

    def quote(self, mid: float, spread: float, sigma: float, q: float, t_remaining: float) -> Quote:
        # Reservation price
        r = mid - q * self.gamma * (sigma ** 2) * t_remaining
        # Optimal half-spread
        delta = (1.0 / max(self.gamma, 1e-6)) * np.log(1.0 + self.gamma / max(self.k, 1e-6)) \
                + 0.5 * self.gamma * (sigma ** 2) * t_remaining
        delta = float(max(delta, spread / 2.0))   # never quote tighter than the book
        return Quote(bid=float(r - delta), ask=float(r + delta),
                     skew=float(r - mid), half_spread=delta)


# ---------------------------------------------------------------------------
# Tabular Q-learning
# ---------------------------------------------------------------------------

# Action grid: (skew_mult, half_spread_mult)
SKEW_MULTS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
HS_MULTS = np.array([0.5, 1.0, 1.5, 2.0, 3.0])


@dataclass
class TabularQAgent:
    """Q-learning agent over (inventory_band, vol_band) -> (skew, half_spread)."""
    sigma_quantiles: np.ndarray
    Q: np.ndarray | None = None  # shape (n_inv, n_vol, n_skew, n_hs)
    alpha: float = 0.10
    gamma_d: float = 0.95
    epsilon: float = 0.10

    def init_table(self) -> None:
        n_inv = len(INVENTORY_BANDS)
        n_vol = len(VOL_BANDS_QUANTILES) - 1
        self.Q = np.zeros((n_inv, n_vol, len(SKEW_MULTS), len(HS_MULTS)))

    def discretize(self, q: float, sigma: float) -> tuple[int, int]:
        return discretize_inventory(q), discretize_vol(sigma, self.sigma_quantiles)

    def select_action(self, q: float, sigma: float, rng: np.random.Generator | None = None) -> tuple[int, int]:
        rng = rng or np.random.default_rng()
        s_inv, s_vol = self.discretize(q, sigma)
        if rng.uniform() < self.epsilon:
            return int(rng.integers(0, len(SKEW_MULTS))), int(rng.integers(0, len(HS_MULTS)))
        flat = self.Q[s_inv, s_vol].reshape(-1)
        a = int(np.argmax(flat))
        return a // len(HS_MULTS), a % len(HS_MULTS)

    def quote(self, mid: float, spread: float, sigma: float, q: float, t_remaining: float) -> Quote:
        if self.Q is None:
            self.init_table()
        a_skew, a_hs = self.select_action(q, sigma, rng=np.random.default_rng(0))
        skew = SKEW_MULTS[a_skew] * sigma
        hs = HS_MULTS[a_hs] * (spread / 2.0)
        return Quote(bid=float(mid - skew - hs), ask=float(mid - skew + hs),
                     skew=float(-skew), half_spread=float(hs))

    def update(self, q_prev: float, sigma_prev: float, a_skew: int, a_hs: int,
               reward: float, q_next: float, sigma_next: float) -> None:
        s_inv, s_vol = self.discretize(q_prev, sigma_prev)
        s_inv_n, s_vol_n = self.discretize(q_next, sigma_next)
        max_next = float(self.Q[s_inv_n, s_vol_n].max())
        td = reward + self.gamma_d * max_next - self.Q[s_inv, s_vol, a_skew, a_hs]
        self.Q[s_inv, s_vol, a_skew, a_hs] += self.alpha * td


# ---------------------------------------------------------------------------
# Lightweight session backtest
# ---------------------------------------------------------------------------

def backtest_session(snapshots: pd.DataFrame, policy, fill_A: float = 0.40,
                     fill_k: float = 1.5e3, seed: int = 0) -> dict:
    """Run a quoting policy through a session and report PnL/inventory metrics."""
    rng = np.random.default_rng(seed)
    cash, q = 0.0, 0.0
    pnl_path, q_path = [], []
    spread_capture = []
    for i, row in snapshots.iterrows():
        mid = float(row["mid"])
        spread = float(row["spread"])
        sigma = float(row["sigma_short"])
        t_remaining = max(1.0, len(snapshots) - i)

        quote = policy.quote(mid, spread, sigma, q, t_remaining)

        # Fill probabilities
        delta_bid = max(mid - quote.bid, 0.01)
        delta_ask = max(quote.ask - mid, 0.01)
        p_bid = 1.0 - np.exp(-fill_A * np.exp(-fill_k * delta_bid / max(mid, 1.0)))
        p_ask = 1.0 - np.exp(-fill_A * np.exp(-fill_k * delta_ask / max(mid, 1.0)))

        size = 0.005   # fixed quote size for simplicity
        if rng.uniform() < p_bid:
            cash -= quote.bid * size
            q += size
            spread_capture.append(mid - quote.bid)
        if rng.uniform() < p_ask:
            cash += quote.ask * size
            q -= size
            spread_capture.append(quote.ask - mid)

        pnl = cash + q * mid
        pnl_path.append(pnl)
        q_path.append(q)

    pnl_arr = np.asarray(pnl_path)
    q_arr = np.asarray(q_path)
    returns = np.diff(pnl_arr, prepend=0.0)
    sharpe = (returns.mean() / max(returns.std(ddof=1), 1e-9)) * np.sqrt(86400)

    return dict(
        daily_pnl=float(pnl_arr[-1]),
        sharpe=float(sharpe),
        max_inventory=float(np.max(np.abs(q_arr))),
        bust=bool(np.any(np.abs(q_arr) > 0.20)),
        spread_capture_bps=float(np.mean(spread_capture) / max(snapshots["mid"].mean(), 1.0) * 1e4
                                 if spread_capture else 0.0),
        pnl_path=pnl_arr.tolist(),
        q_path=q_arr.tolist(),
    )


def train_q_agent(snapshots: pd.DataFrame, n_episodes: int = 3, seed: int = 0) -> TabularQAgent:
    """Train a TabularQAgent across multiple sessions of the same panel."""
    sigma_quantiles = snapshots["sigma_short"].quantile(VOL_BANDS_QUANTILES).to_numpy()
    agent = TabularQAgent(sigma_quantiles=sigma_quantiles)
    agent.init_table()
    rng = np.random.default_rng(seed)

    for ep in range(n_episodes):
        cash, q = 0.0, 0.0
        prev_pnl = 0.0
        for i, row in snapshots.iterrows():
            mid = float(row["mid"])
            spread = float(row["spread"])
            sigma = float(row["sigma_short"])
            a_skew, a_hs = agent.select_action(q, sigma, rng=rng)
            skew = SKEW_MULTS[a_skew] * sigma
            hs = HS_MULTS[a_hs] * (spread / 2.0)
            bid = mid - skew - hs
            ask = mid - skew + hs

            delta_bid = max(mid - bid, 0.01)
            delta_ask = max(ask - mid, 0.01)
            p_bid = 1.0 - np.exp(-0.40 * np.exp(-1.5e3 * delta_bid / max(mid, 1.0)))
            p_ask = 1.0 - np.exp(-0.40 * np.exp(-1.5e3 * delta_ask / max(mid, 1.0)))

            size = 0.005
            if rng.uniform() < p_bid:
                cash -= bid * size
                q += size
            if rng.uniform() < p_ask:
                cash += ask * size
                q -= size

            pnl = cash + q * mid
            reward = (pnl - prev_pnl) - 0.20 * (q ** 2)
            sigma_next = sigma  # static within step
            agent.update(q, sigma, a_skew, a_hs, reward, q, sigma_next)
            prev_pnl = pnl

    return agent


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)
