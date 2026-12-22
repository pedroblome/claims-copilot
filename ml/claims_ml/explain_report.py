"""Global and local explanations for the fraud model, on holdout providers only.

Writes reports/fraud_shap_importance.png and reports/fraud_examples.json
(the 5 riskiest holdout providers with their top reason codes and true label).

Usage: python -m claims_ml.explain_report
"""

from __future__ import annotations

import json
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from claims_ml.db import connect
from claims_ml.features import FEATURE_LABELS
from claims_ml.scoring import MODELS, FraudScorer
from claims_ml.train_fraud import REPORTS


def main() -> None:
    meta = json.loads((MODELS / "fraud_xgb_meta.json").read_text())
    holdout = meta["holdout_provider_ids"]
    with connect() as conn:
        df = pd.read_sql("SELECT * FROM ml.provider_features WHERE provider = ANY(%s)", conn, params=[holdout])
    labels = df.set_index("provider")["is_fraud"]
    rows = df.drop(columns=["is_fraud"]).set_index("provider")

    scorer = FraudScorer()
    X = rows[scorer.features].astype(float).fillna(0.0)
    shap_values = scorer.explainer.shap_values(X)

    importance = pd.Series(np.abs(shap_values).mean(axis=0), index=scorer.features).sort_values()
    top = importance.tail(12)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([FEATURE_LABELS.get(f, f) for f in top.index], top.values)
    ax.set(xlabel="Mean |SHAP value| (impact on log-odds)", title="What drives the fraud score (holdout providers)")
    fig.tight_layout()
    fig.savefig(REPORTS / "fraud_shap_importance.png", dpi=120)
    plt.close(fig)

    scores = sorted(scorer.score(rows), key=lambda s: s.probability, reverse=True)[:5]
    examples = [asdict(s) | {"true_label_fraud": bool(labels[s.provider])} for s in scores]
    (REPORTS / "fraud_examples.json").write_text(json.dumps(examples, indent=2))

    print("Top features by mean |SHAP|:")
    for f, v in importance.sort_values(ascending=False).head(8).items():
        print(f"  {FEATURE_LABELS.get(f, f):55s} {v:.3f}")
    print("\nRiskiest holdout providers:")
    for e in examples:
        reasons = "; ".join(f"{r['label']} = {r['value']:,.2f}" for r in e["reasons"])
        print(f"  {e['provider']} p={e['probability']:.2f} fraud={e['true_label_fraud']} | {reasons}")


if __name__ == "__main__":
    main()
