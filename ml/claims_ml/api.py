"""Scoring service: called over REST by the Spring Boot backend (planned).

Run: cd ml && ../.venv/bin/uvicorn claims_ml.api:app --port 8001
"""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query

from claims_ml.db import connect
from claims_ml.scoring import FraudScorer

app = FastAPI(title="Claims Copilot scoring", version="0.1.0")


@lru_cache
def get_scorer() -> FraudScorer:
    return FraudScorer()


def load_features(provider_ids: list[str] | None = None, limit: int | None = None) -> pd.DataFrame:
    sql, params = "SELECT * FROM ml.provider_features", []
    if provider_ids:
        sql += " WHERE provider = ANY(%s)"
        params.append(provider_ids)
    if limit:
        sql += " ORDER BY provider LIMIT %s"
        params.append(limit)
    with connect() as conn:
        df = pd.read_sql(sql, conn, params=params)
    return df.drop(columns=["is_fraud"], errors="ignore").set_index("provider")


@app.get("/health")
def health(scorer: FraudScorer = Depends(get_scorer)) -> dict:
    return {"status": "ok", "model": "fraud_xgb", "threshold": scorer.threshold}


@app.get("/providers/{provider_id}/score")
def score_provider(provider_id: str, scorer: FraudScorer = Depends(get_scorer)) -> dict:
    rows = load_features([provider_id])
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"provider {provider_id} not found")
    return asdict(scorer.score(rows)[0])


@app.get("/providers/review-queue")
def review_queue(
    limit: int = Query(20, ge=1, le=200),
    scorer: FraudScorer = Depends(get_scorer),
) -> list[dict]:
    """Highest-risk providers first: what an investigator would open in the morning."""
    scores = scorer.score(load_features())
    scores.sort(key=lambda s: s.probability, reverse=True)
    return [asdict(s) for s in scores[:limit]]
