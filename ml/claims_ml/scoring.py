"""Load the trained fraud model and score providers with human-readable reason codes.

A score alone is not usable by a claims investigator in a regulated setting: every score
comes with the top features that pushed it up (SHAP values from the tree model).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from claims_ml.features import FEATURE_LABELS

MODELS = Path(__file__).resolve().parents[1] / "models"


@dataclass
class Reason:
    feature: str
    label: str
    value: float
    impact: float  # SHAP contribution in log-odds; positive = increases risk


@dataclass
class Score:
    provider: str
    probability: float
    flagged: bool
    risk_band: str
    reasons: list[Reason]


def risk_band(p: float, threshold: float) -> str:
    if p >= threshold:
        return "high"
    if p >= threshold / 2:
        return "medium"
    return "low"


class FraudScorer:
    def __init__(self, model_dir: Path = MODELS):
        meta = json.loads((model_dir / "fraud_xgb_meta.json").read_text())
        self.features: list[str] = meta["features"]
        self.threshold: float = meta["threshold"]
        self.model = XGBClassifier()
        self.model.load_model(model_dir / "fraud_xgb.json")

    @cached_property
    def explainer(self) -> shap.TreeExplainer:
        return shap.TreeExplainer(self.model)

    def score(self, rows: pd.DataFrame, top_k: int = 3) -> list[Score]:
        """rows: one row per provider, index = provider id, columns include self.features."""
        missing = set(self.features) - set(rows.columns)
        if missing:
            raise ValueError(f"missing features: {sorted(missing)}")
        X = rows[self.features].astype(float).fillna(0.0)
        probs = self.model.predict_proba(X)[:, 1]
        contrib = self.explainer.shap_values(X)
        out = []
        for i, provider in enumerate(X.index):
            order = np.argsort(-contrib[i])[:top_k]
            reasons = [
                Reason(f, FEATURE_LABELS.get(f, f), float(X.iloc[i][f]), float(contrib[i][j]))
                for j, f in ((j, self.features[j]) for j in order)
                if contrib[i][j] > 0
            ]
            p = float(probs[i])
            out.append(Score(str(provider), p, p >= self.threshold, risk_band(p, self.threshold), reasons))
        return out
