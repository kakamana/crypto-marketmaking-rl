# Data Sources — Crypto Market-Making (RL)

## Primary

| # | Source | URL | Fields used | License |
|---|--------|-----|-------------|---------|
| 1 | Synthetic order-book simulator | `src/cryptomm_rl/data.py` | All snapshot + trade columns | MIT |

## Secondary / reference

| Source | URL | Use |
|--------|-----|-----|
| Avellaneda & Stoikov (2008) | https://www.math.nyu.edu/~avellane/HighFrequencyTrading.pdf | Closed-form quoting baseline |
| Cartea, Jaimungal, Penalva (2015) | https://www.cambridge.org/core/books/algorithmic-and-highfrequency-trading | Microstructure framework |
| Guéant, Lehalle, Fernandez-Tapia (2013) | https://arxiv.org/abs/1206.4810 | Inventory-risk treatment |
| Binance order-book public API | https://github.com/binance/binance-spot-api-docs | Reference for realistic depth shapes (not used directly) |

## Synthetic generator
`src/cryptomm_rl/data.py::simulate_session(n_seconds=28800, seed=42)` produces a single trading session of book snapshots + trades. The `make_training_frame` helper concatenates 5 sessions (≥ 100k rows total).

## How to download / build
```bash
python -m cryptomm_rl.data
```

## Attribution
If you publish results using this simulator, cite:
- Avellaneda & Stoikov, *High-frequency Trading in a Limit Order Book*, 2008.
- Cartea, Jaimungal, Penalva, *Algorithmic and High-Frequency Trading*, 2015.
