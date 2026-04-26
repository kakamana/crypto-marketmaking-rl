"""Synthetic order-book + trades simulator for the crypto MM project.

Run as:
    python -m cryptomm_rl.data

Writes:
    data/processed/orderbook_session.parquet
    data/processed/trades.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"

# Avellaneda-Stoikov style fill-rate parameters
FILL_A = 0.40   # base intensity
FILL_K = 1.5e3  # decay per dollar of distance from mid
BASE_PRICE = 50_000.0


def simulate_session(n_seconds: int = 28_800, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate a single 8h session of book snapshots and trades.

    Returns
    -------
    snapshots, trades : DataFrames
    """
    rng = np.random.default_rng(seed)

    # Mean-reverting OU mid
    theta = 0.001     # mean-reversion speed (per second)
    sigma = 0.8       # vol of mid in $/sqrt(sec)
    base = BASE_PRICE
    mid = np.empty(n_seconds)
    mid[0] = base
    for i in range(1, n_seconds):
        mid[i] = mid[i - 1] + theta * (base - mid[i - 1]) + sigma * rng.normal()

    # Top-of-book depths
    depth_bid = rng.gamma(2.0, 0.5, size=n_seconds).clip(0.01, 50.0)
    depth_ask = rng.gamma(2.0, 0.5, size=n_seconds).clip(0.01, 50.0)
    spread = rng.gamma(1.5, 1.0, size=n_seconds).clip(0.5, 50.0)

    # Volume imbalance
    vol_imbalance = (depth_bid - depth_ask) / (depth_bid + depth_ask)

    # Micro-price ~= mid + spread/2 * imbalance
    micro_price = mid + (spread / 2.0) * vol_imbalance

    # Rolling 60s vol
    log_r = np.diff(np.log(mid), prepend=np.log(mid[0]))
    sigma_short = pd.Series(log_r).rolling(60, min_periods=10).std().bfill().to_numpy()

    # Trade arrivals (Poisson with intensity ~ 0.7/sec on each side)
    lam_per_side = 0.7
    n_trades_per_sec = rng.poisson(lam=lam_per_side * 2, size=n_seconds)
    trades_rows = []
    for t, n in enumerate(n_trades_per_sec):
        for _ in range(n):
            side = "buy" if rng.uniform() < 0.5 else "sell"
            # Trade-size mixture: 70% small, 25% medium, 5% large
            u = rng.uniform()
            if u < 0.70:
                size = float(rng.uniform(0.001, 0.01))
            elif u < 0.95:
                size = float(rng.uniform(0.02, 0.10))
            else:
                size = float(rng.uniform(0.20, 0.50))
            price = mid[t] + (spread[t] / 2.0) * (1 if side == "buy" else -1)
            trades_rows.append((float(t), float(price), size, side))

    trades = pd.DataFrame(trades_rows, columns=["t", "price", "size", "side"])

    # Track last trade per second for the snapshot frame
    last_side = np.array(["", ] * n_seconds, dtype=object)
    last_size = np.zeros(n_seconds)
    if not trades.empty:
        for ts, g in trades.groupby(trades["t"].astype(int)):
            last_side[ts] = g.iloc[-1]["side"]
            last_size[ts] = float(g.iloc[-1]["size"])

    snapshots = pd.DataFrame({
        "t": np.arange(n_seconds, dtype=float),
        "mid": mid,
        "micro_price": micro_price,
        "spread": spread,
        "vol_imbalance": vol_imbalance,
        "queue_depth_bid": depth_bid,
        "queue_depth_ask": depth_ask,
        "sigma_short": sigma_short,
        "last_trade_side": last_side,
        "last_trade_size": last_size,
    })
    return snapshots, trades


def make_training_frame(n_sessions: int = 5, seed: int = 42) -> pd.DataFrame:
    """Concatenate multiple sessions to comfortably exceed 100k rows."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    snap_frames, trade_frames = [], []
    for s in range(n_sessions):
        snaps, tr = simulate_session(n_seconds=28_800, seed=seed + s)
        snaps["session"] = s
        tr["session"] = s
        snap_frames.append(snaps)
        trade_frames.append(tr)
    snapshots = pd.concat(snap_frames, ignore_index=True)
    trades = pd.concat(trade_frames, ignore_index=True)
    snapshots.to_parquet(PROCESSED / "orderbook_session.parquet", index=False)
    trades.to_parquet(PROCESSED / "trades.parquet", index=False)
    return snapshots


if __name__ == "__main__":
    snaps = make_training_frame()
    print(f"wrote {len(snaps):,} snapshot rows -> data/processed/orderbook_session.parquet")
    print(snaps.head())
