# Data Card — Crypto Market-Making (RL)

## Dataset composition

| Layer | Source | Rows × cols | Purpose |
|-------|--------|-------------|---------|
| Snapshots | `src/cryptomm_rl/data.py::simulate_session` | ~28,800 × 10 | 1s order-book snapshots |
| Trades | same generator | ~70,000 | Poisson-arrival marketable flow |

After concat, the processed parquet is ≥ **100,000 rows**.

## Schema (snapshots)

| Column | Type | Description |
|--------|------|-------------|
| `t` | float | Seconds since session start |
| `mid` | float | Mid price (USD) |
| `micro_price` | float | Volume-weighted mid |
| `spread` | float | Best ask - best bid |
| `vol_imbalance` | float | (depth_bid - depth_ask) / total |
| `queue_depth_bid` | float | Top-of-book bid depth (BTC) |
| `queue_depth_ask` | float | Top-of-book ask depth (BTC) |
| `sigma_short` | float | Rolling 60s vol |
| `last_trade_side` | str | 'buy' / 'sell' / '' |
| `last_trade_size` | float | BTC |

## Schema (trades)

| Column | Type | Description |
|--------|------|-------------|
| `t` | float | Trade timestamp |
| `price` | float | Trade price |
| `size` | float | Trade size (BTC) |
| `side` | str | 'buy' (taker buys at ask) or 'sell' |

## Generation process

1. Mid price follows a mean-reverting OU process around a base price (50,000 USD).
2. Bid / ask depths drawn from a Gamma(2.0, 0.5) at every snapshot.
3. Trades arrive as a Poisson process with intensity λ = A * exp(-k * spread).
4. Trade sizes drawn from a 70/25/5 mixture of small (0.005), medium (0.05), large (0.3) BTC.

## Known biases
- Single-venue, single-pair only.
- No order-book event types other than top-of-book trades.
- No latency in the trade-side (synthetic).

## PII
None.

## Splits
- Train: 5 sessions (seeds 0-4)
- Validation: 2 sessions (seeds 5-6)
- OOS: 20 sessions (seeds 100-119)

## Reproducing
```bash
python -m cryptomm_rl.data  # writes data/processed/orderbook_session.parquet + trades.parquet
```
Deterministic seed = 42.

## Licensing
- Synthetic data — MIT (this repo).
