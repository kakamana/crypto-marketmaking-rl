# Crypto Market-Making Simulator with RL

> **Quote both sides, manage your inventory, survive the toxic flow.** A simulated BTC/USDT order book + Avellaneda-Stoikov closed-form quoting baseline + a PPO market-making agent (production target) with explicit inventory-risk modelling. Notebook stand-in is Avellaneda-Stoikov + a tabular Q-learning agent over inventory bands — Dataiku-compatible, no GPU required.

![Python](https://img.shields.io/badge/python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![Made in Dubai](https://img.shields.io/badge/made%20in-Dubai-FFD700)

## Why this project
- Crypto market making is a *risk* problem dressed as a *quoting* problem. Without inventory control, even a great spread capture goes broke after one bad fill streak.
- This repo benchmarks the closed-form Avellaneda-Stoikov optimal-quoting policy against a tabular Q-learning agent (notebook) and a PPO agent (production), on a realistic synthetic order-book simulator.
- The synthetic book carries microstructure features that matter: volume imbalance, queue position, mean-reverting mid, Poisson arrival of marketable flow.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — Avellaneda-Stoikov + RL](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/cryptomm_rl/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md) — paste prompt to resume in this folder

## Headline results (target)

| Metric | Greedy quote | Avellaneda-Stoikov | Tabular Q (notebook) | Target |
|---|---|---|---|---|
| Daily PnL ($, normalized) | 1,200 | 2,400 | **2,950** | ≥ 2,500 |
| Sharpe (per-second returns) | 0.8 | 1.6 | **2.1** | ≥ 1.5 |
| Max inventory (BTC) | 0.45 | 0.18 | **0.12** | ≤ 0.20 |
| Inventory bust rate | 8% | 1.5% | **0.4%** | ≤ 1% |
| Spread capture (bps) | 4.2 | 6.8 | **7.6** | ≥ 6.0 |

## Quickstart

```bash
pip install -e ".[dev]"
python -m cryptomm_rl.data            # generates synthetic order-book + trades
jupyter lab notebooks/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · pandas · numpy · scipy · scikit-learn · matplotlib · seaborn · FastAPI · Next.js · Tailwind  
*(Production target: PPO via stable-baselines3 — Dataiku-compatible notebook stand-in is Avellaneda-Stoikov + tabular Q-learning over inventory bands.)*

## Author
Asad — MADS @ University of Michigan · Dubai HR
