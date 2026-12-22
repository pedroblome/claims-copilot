"""Unit tests for scoring, reason codes, cost threshold and the API, with no database needed."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

from claims_ml import api
from claims_ml.scoring import FraudScorer, risk_band
from claims_ml.train_fraud import best_threshold_by_cost, precision_recall_at_top

FEATURES = ["n_claims", "mean_reimbursed", "same_day_repeat_share"]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """Tiny model where fraud is driven by mean_reimbursed, so reasons are predictable."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 3)), columns=FEATURES)
    y = (X["mean_reimbursed"] > 0.8).astype(int)
    m = XGBClassifier(n_estimators=30, max_depth=2).fit(X, y)
    d = tmp_path_factory.mktemp("model")
    m.save_model(d / "fraud_xgb.json")
    (d / "fraud_xgb_meta.json").write_text(json.dumps({"features": FEATURES, "threshold": 0.5}))
    return d


@pytest.fixture(scope="module")
def scorer(model_dir):
    return FraudScorer(model_dir)


def rows(**overrides):
    base = {"n_claims": 0.0, "mean_reimbursed": 0.0, "same_day_repeat_share": 0.0}
    return pd.DataFrame([base | overrides], index=["PRV1"])


def test_high_amount_is_flagged_with_amount_as_top_reason(scorer):
    s = scorer.score(rows(mean_reimbursed=3.0))[0]
    assert s.flagged and s.risk_band == "high"
    assert s.reasons[0].feature == "mean_reimbursed"
    assert s.reasons[0].label == "Average reimbursement per claim"
    assert s.reasons[0].impact > 0


def test_low_risk_provider_not_flagged(scorer):
    s = scorer.score(rows(mean_reimbursed=-2.0))[0]
    assert not s.flagged and s.risk_band == "low"
    assert all(r.impact > 0 for r in s.reasons)  # only risk-increasing reasons are reported


def test_missing_feature_is_rejected(scorer):
    with pytest.raises(ValueError, match="missing features"):
        scorer.score(rows().drop(columns=["n_claims"]))


def test_risk_band_edges():
    assert risk_band(0.5, 0.5) == "high"
    assert risk_band(0.25, 0.5) == "medium"
    assert risk_band(0.24, 0.5) == "low"


def test_precision_recall_at_top():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    prec, rec = precision_recall_at_top(y, p, 0.2)  # top 2 -> one fraud
    assert prec == 0.5 and rec == 0.5


def test_cost_threshold_flags_valuable_fraud_and_beats_no_model():
    y = np.array([1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.1, 0.05])
    reimbursed = np.array([1_000_000.0, 10.0, 10.0, 10.0])  # missing it loses 100k
    best = best_threshold_by_cost(y, p, reimbursed)
    assert best["recall"] == 1.0 and best["flagged"] == 1
    assert best["saving_vs_no_model"] > 0


def test_api_score_and_404(scorer, monkeypatch):
    api.app.dependency_overrides[api.get_scorer] = lambda: scorer
    monkeypatch.setattr(
        api, "load_features",
        lambda ids=None, limit=None: rows(mean_reimbursed=3.0) if ids in (None, ["PRV1"]) else pd.DataFrame(),
    )
    client = TestClient(api.app)
    r = client.get("/providers/PRV1/score")
    assert r.status_code == 200
    body = r.json()
    assert body["provider"] == "PRV1" and body["flagged"] is True and body["reasons"]
    assert client.get("/providers/NOPE/score").status_code == 404
    queue = client.get("/providers/review-queue?limit=5").json()
    assert queue[0]["provider"] == "PRV1"
    api.app.dependency_overrides.clear()
