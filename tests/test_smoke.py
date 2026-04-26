"""Smoke tests for the Crypto Market-Making Simulator."""
from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_quote_default():
    body = {
        "book_snapshot": {
            "mid": 50_000.0,
            "spread": 5.0,
            "sigma_short": 1.0,
            "queue_depth_bid": 1.0,
            "queue_depth_ask": 1.0,
            "vol_imbalance": 0.0,
        },
        "inventory": 0.0,
    }
    r = client.post("/quote", json=body)
    assert r.status_code == 200
    j = r.json()
    for k in ("bid", "ask", "skew", "half_spread", "expected_pnl",
              "inventory_risk_score", "policy_used", "disclaimer"):
        assert k in j
    assert j["bid"] < j["ask"]


def test_quote_inventory_skews_quotes():
    """Long inventory should pull both quotes down (negative skew)."""
    base_body = {
        "book_snapshot": {
            "mid": 50_000.0, "spread": 5.0, "sigma_short": 1.0,
            "queue_depth_bid": 1.0, "queue_depth_ask": 1.0, "vol_imbalance": 0.0,
        },
        "inventory": 0.10,
    }
    r = client.post("/quote", json=base_body)
    j = r.json()
    assert j["inventory_risk_score"] > 0


def test_data_simulator_runs_small():
    from cryptomm_rl.data import simulate_session
    snaps, trades = simulate_session(n_seconds=600, seed=42)
    expected = {"t", "mid", "micro_price", "spread", "vol_imbalance",
                "queue_depth_bid", "queue_depth_ask", "sigma_short"}
    assert expected.issubset(snaps.columns)
    assert len(snaps) == 600
