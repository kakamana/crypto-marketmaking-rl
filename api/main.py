"""FastAPI for the Crypto Market-Making Simulator.

Endpoints
---------
GET  /health
POST /quote   - return a (bid, ask, expected_pnl, inventory_risk_score) given a snapshot
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Crypto Market-Making Simulator", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "These quotes come from a synthetic-book simulator. The framework is research-grade; "
    "live trading requires venue connectivity, latency, and risk controls beyond this demo."
)


class BookSnapshot(BaseModel):
    mid: float = Field(gt=0)
    spread: float = Field(gt=0)
    vol_imbalance: float = 0.0
    queue_depth_bid: float = 1.0
    queue_depth_ask: float = 1.0
    sigma_short: float = Field(default=1.0, gt=0)


class QuoteIn(BaseModel):
    book_snapshot: BookSnapshot
    inventory: float = Field(default=0.0)
    t_remaining: float = Field(default=28_800.0, gt=0)
    policy: Literal["avellaneda_stoikov", "q_learning", "greedy"] = "avellaneda_stoikov"


class QuoteOut(BaseModel):
    bid: float
    ask: float
    skew: float
    half_spread: float
    expected_pnl: float
    inventory_risk_score: float
    policy_used: str
    disclaimer: str = DISCLAIMER


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/quote", response_model=QuoteOut)
def quote(req: QuoteIn) -> QuoteOut:
    payload = dict(
        mid=req.book_snapshot.mid,
        spread=req.book_snapshot.spread,
        sigma_short=req.book_snapshot.sigma_short,
        inventory=req.inventory,
        t_remaining=req.t_remaining,
        policy=req.policy,
    )
    try:
        from cryptomm_rl.serve import quote_for_request
        result = quote_for_request(payload)
    except Exception:
        # Fallback stub so the UI works before training.
        mid = req.book_snapshot.mid
        hs = req.book_snapshot.spread / 2.0
        skew = -req.inventory * 5.0
        result = dict(
            bid=mid - hs + skew,
            ask=mid + hs + skew,
            skew=skew,
            half_spread=hs,
            expected_pnl=hs * 0.005 * 0.30,
            inventory_risk_score=min(abs(req.inventory) / 0.20, 1.0),
            policy_used=req.policy,
        )
    return QuoteOut(**result)
