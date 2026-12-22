"""Train and evaluate the provider fraud-risk score.

Pipeline:
  1. Read provider-level features from ml.provider_features (built by claims_ml.features).
  2. Stratified holdout (20%). One row = one provider, so the split is already grouped by
     provider: no provider's claims can appear on both sides.
  3. Baseline: logistic regression (scaled, class-weighted).
     Candidate: XGBoost (scale_pos_weight for the ~10% positive rate).
     Both compared with 5-fold CV on the training part and once on the holdout.
  4. Holdout metrics with bootstrap 95% CIs, precision at investigator capacity,
     threshold chosen by expected cost, calibration (Brier).
  5. Save model, metrics JSON, plots, and an ml.eval_run row.

Usage: python -m claims_ml.train_fraud [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from claims_ml.db import connect

ML_DIR = Path(__file__).resolve().parents[1]
REPORTS = ML_DIR / "reports"
MODELS = ML_DIR / "models"

# Business assumptions for choosing the alert threshold (documented in the report).
COST_REVIEW = 1_000        # USD: cost of auditing one flagged provider (false positive)
RECOVERY_RATE = 0.10       # share of a fraudulent provider's reimbursements recovered when caught
CAPACITY_SHARE = 0.05      # investigators can review the top 5% riskiest providers

# Features that grow with provider size. The "behavior" model excludes them to test whether
# there is fraud signal beyond "big providers are labelled fraud more often".
VOLUME_FEATURES = [
    "n_claims", "n_ip_claims", "n_benes", "total_reimbursed", "max_reimbursed",
    "std_reimbursed", "n_attending", "n_bene_states", "distinct_dx_per_claim",
]


@dataclass
class Data:
    X: pd.DataFrame
    y: np.ndarray
    providers: np.ndarray
    reimbursed: np.ndarray  # total reimbursed per provider, used for the cost model


def load() -> Data:
    with connect() as conn:
        df = pd.read_sql("SELECT * FROM ml.provider_features ORDER BY provider", conn)
    y = (df.pop("is_fraud").astype(int)).to_numpy()
    providers = df.pop("provider").to_numpy()
    X = df.astype(float).fillna(0.0)
    return Data(X, y, providers, X["total_reimbursed"].to_numpy())


def models(pos_rate: float, seed: int) -> dict:
    return {
        "logreg_baseline": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000, random_state=seed)
        ),
        "xgboost": XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            scale_pos_weight=(1 - pos_rate) / pos_rate,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=8,
        ),
    }


def bootstrap_ci(y, p, metric, n=1000, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(metric(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def precision_recall_at_top(y, p, share) -> tuple[float, float]:
    k = max(1, int(round(len(p) * share)))
    top = np.argsort(-p)[:k]
    tp = y[top].sum()
    return float(tp / k), float(tp / max(1, y.sum()))


def best_threshold_by_cost(y, p, reimbursed) -> dict:
    """Pick the threshold minimising expected cost:
    each flagged provider -> review cost; each missed fraudulent provider -> lost recovery
    (RECOVERY_RATE * its reimbursements)."""
    best = None
    for t in np.unique(np.round(p, 3)):
        flag = p >= t
        fn_loss = (reimbursed * RECOVERY_RATE)[(~flag) & (y == 1)].sum()
        review = flag.sum() * COST_REVIEW  # every flagged provider is audited, fraud or not
        cost = review + fn_loss
        if best is None or cost < best["expected_cost"]:
            tp = (flag & (y == 1)).sum()
            best = {
                "threshold": float(t),
                "expected_cost": float(cost),
                "flagged": int(flag.sum()),
                "precision": float(tp / max(1, flag.sum())),
                "recall": float(tp / max(1, y.sum())),
            }
    no_model = float((reimbursed * RECOVERY_RATE)[y == 1].sum())  # flag nobody
    best["cost_if_no_model"] = no_model
    best["saving_vs_no_model"] = no_model - best["expected_cost"]
    return best


def evaluate(y, p, reimbursed) -> dict:
    pr_auc = average_precision_score(y, p)
    roc = roc_auc_score(y, p)
    prec_k, rec_k = precision_recall_at_top(y, p, CAPACITY_SHARE)
    return {
        "pr_auc": float(pr_auc),
        "pr_auc_ci95": bootstrap_ci(y, p, average_precision_score),
        "roc_auc": float(roc),
        "roc_auc_ci95": bootstrap_ci(y, p, roc_auc_score),
        "brier": float(brier_score_loss(y, p)),
        f"precision_at_top_{int(CAPACITY_SHARE*100)}pct": prec_k,
        f"recall_at_top_{int(CAPACITY_SHARE*100)}pct": rec_k,
        "cost_threshold": best_threshold_by_cost(y, p, reimbursed),
        "positive_rate": float(y.mean()),
        "n": int(len(y)),
    }


def plots(y, preds: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in preds.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax[0].plot(rec, prec, label=f"{name} (AP={average_precision_score(y, p):.3f})")
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax[1].plot(mean_pred, frac_pos, marker="o", label=name)
    ax[0].axhline(y.mean(), ls="--", c="grey", label=f"random ({y.mean():.3f})")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (holdout)")
    ax[1].plot([0, 1], [0, 1], ls="--", c="grey")
    ax[1].set(xlabel="Predicted probability", ylabel="Observed fraud rate", title="Calibration (holdout)")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS / "fraud_pr_calibration.png", dpi=120)
    plt.close(fig)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ML_DIR, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    d = load()
    idx_tr, idx_te = train_test_split(
        np.arange(len(d.y)), test_size=0.2, stratify=d.y, random_state=args.seed
    )
    Xtr, Xte, ytr, yte = d.X.iloc[idx_tr], d.X.iloc[idx_te], d.y[idx_tr], d.y[idx_te]

    results, holdout_preds = {}, {}
    # Rule baseline, no ML: rank providers by total reimbursement. The model must beat "just flag big providers".
    rule_tr, rule_te = Xtr["total_reimbursed"].to_numpy(), Xte["total_reimbursed"].to_numpy()
    rule_p = rule_te / rule_te.max()  # scaled to [0, 1] so it can share the threshold/cost code
    holdout_preds["rule_total_reimbursed"] = rule_p
    results["rule_total_reimbursed"] = {
        "cv_pr_auc": float(average_precision_score(ytr, rule_tr)),
        "cv_roc_auc": float(roc_auc_score(ytr, rule_tr)),
        "holdout": evaluate(yte, rule_p, d.reimbursed[idx_te]),
    }
    print(f"{'rule_total_reimb':16s} PR-AUC train {results['rule_total_reimbursed']['cv_pr_auc']:.3f} | holdout PR-AUC "
          f"{results['rule_total_reimbursed']['holdout']['pr_auc']:.3f}")

    cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    behavior_cols = [c for c in d.X.columns if c not in VOLUME_FEATURES]
    candidates = [(name, m, list(d.X.columns)) for name, m in models(ytr.mean(), args.seed).items()]
    candidates.append(("xgboost_behavior_only", models(ytr.mean(), args.seed)["xgboost"], behavior_cols))
    for name, model, cols in candidates:
        oof = cross_val_predict(model, Xtr[cols], ytr, cv=cv, method="predict_proba")[:, 1]
        model.fit(Xtr[cols], ytr)
        p = model.predict_proba(Xte[cols])[:, 1]
        holdout_preds[name] = p
        results[name] = {
            "cv_pr_auc": float(average_precision_score(ytr, oof)),
            "cv_roc_auc": float(roc_auc_score(ytr, oof)),
            "holdout": evaluate(yte, p, d.reimbursed[idx_te]),
        }
        if name == "xgboost":
            model.save_model(MODELS / "fraud_xgb.json")
        print(f"{name:16s} CV PR-AUC {results[name]['cv_pr_auc']:.3f} | holdout PR-AUC "
              f"{results[name]['holdout']['pr_auc']:.3f} ROC-AUC {results[name]['holdout']['roc_auc']:.3f}")

    plots(yte, holdout_preds)
    meta = {
        "features": list(d.X.columns),
        "volume_features_excluded_in_behavior_model": VOLUME_FEATURES,
        "seed": args.seed,
        "split": {"train": int(len(idx_tr)), "holdout": int(len(idx_te))},
        "assumptions": {"cost_review_usd": COST_REVIEW, "recovery_rate": RECOVERY_RATE,
                        "capacity_share": CAPACITY_SHARE},
        "results": results,
    }
    (REPORTS / "fraud_metrics.json").write_text(json.dumps(meta, indent=2))
    (MODELS / "fraud_xgb_meta.json").write_text(json.dumps({
        "features": list(d.X.columns),
        "threshold": results["xgboost"]["holdout"]["cost_threshold"]["threshold"],
        "holdout_provider_ids": d.providers[idx_te].tolist(),
    }, indent=2))

    with connect() as conn:
        for name, r in results.items():
            conn.execute(
                "INSERT INTO ml.eval_run (component, model_name, dataset, params, metrics, git_commit) "
                "VALUES ('fraud_score', %s, 'kaggle_provider_fraud_train', %s, %s, %s)",
                (name, json.dumps(meta["assumptions"] | {"seed": args.seed}), json.dumps(r), git_commit()),
            )
    print(f"saved {REPORTS/'fraud_metrics.json'} and {MODELS/'fraud_xgb.json'}")


if __name__ == "__main__":
    main()
