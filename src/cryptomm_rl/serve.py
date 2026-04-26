"""API-side dispatch: build a quote from a book snapshot + inventory."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import models
from .models import AvellanedaStoikovPolicy, TabularQAgent

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@lru_cache(maxsize=1)
def _default_as_policy() -> AvellanedaStoikovPolicy:
    return AvellanedaStoikovPolicy(gamma=0.05, k=1.5e3)


def _try_load_q_agent() -> TabularQAgent | None:
    try:
        return models.load("q_table.pkl")
    except FileNotFoundError:
        return None


def quote_for_request(payload: dict) -> dict:
    """Return a quote for a book snapshot.

    Payload keys:
      mid (float, required)
      spread (float, required)
      sigma_short (float, required)
      inventory (float, required) — current BTC position
      t_remaining (float, optional, default 28800)
      policy (str, optional, default 'avellaneda_stoikov')
    """
    mid = float(payload["mid"])
    spread = float(payload["spread"])
    sigma = float(payload["sigma_short"])
    q = float(payload["inventory"])
    t_remaining = float(payload.get("t_remaining", 28_800.0))
    policy_name = payload.get("policy", "avellaneda_stoikov")

    if policy_name == "q_learning":
        agent = _try_load_q_agent()
        if agent is None:
            policy = _default_as_policy()
        else:
            policy = agent
    else:
        policy = _default_as_policy()

    quote = policy.quote(mid, spread, sigma, q, t_remaining)

    # Expected per-step PnL: mid * spread_capture * P(fill)
    delta_bid = max(mid - quote.bid, 0.01)
    delta_ask = max(quote.ask - mid, 0.01)
    p_bid = 1.0 - np.exp(-0.40 * np.exp(-1.5e3 * delta_bid / max(mid, 1.0)))
    p_ask = 1.0 - np.exp(-0.40 * np.exp(-1.5e3 * delta_ask / max(mid, 1.0)))
    size = 0.005
    expected_pnl = float((p_bid * (mid - quote.bid) + p_ask * (quote.ask - mid)) * size)

    inventory_risk = float(min(abs(q) / 0.20, 1.0))

    return dict(
        bid=float(quote.bid),
        ask=float(quote.ask),
        skew=float(quote.skew),
        half_spread=float(quote.half_spread),
        expected_pnl=expected_pnl,
        inventory_risk_score=inventory_risk,
        policy_used=policy_name,
    )
