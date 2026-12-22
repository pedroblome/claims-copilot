# Claims Copilot

AI-assisted triage for US health insurance claims: **risk scoring**, **document extraction** and **policy Q&A**, each one shipped with a measurable evaluation against public, verifiable data.

> Portfolio project. No real PHI is used: all data is either public research data or synthetic.

## What it does

| Capability | Data | Ground truth | Main metric |
|---|---|---|---|
| Provider fraud risk score | Kaggle *Healthcare Provider Fraud Detection* (Medicare-style claims) | Provider labelled `PotentialFraud` | PR-AUC on a provider-grouped holdout, vs. a rule and a logistic-regression baseline |
| Claim document extraction | CMS-1500 PDFs generated from Synthea patients | We generated the document, so every field value is known | Field-level accuracy, clean vs. noisy scans |
| Policy Q&A (RAG) | Public CMS manuals | Hand-written golden set (question → answer → source passage) | Recall@k, faithfulness, citation accuracy |

## Architecture (target)

```
React + TS (review queue)  →  Spring Boot API  →  Postgres + pgvector
                                     │
                                     ├── model service (Python: scoring + SHAP reasons)
                                     └── LLM (Ollama locally / Claude or Azure OpenAI for eval runs)
```

## Run locally

Requirements: Docker, Java 21, Node 20, Python 3.12.

```bash
docker compose up -d                 # Postgres 17 + pgvector on localhost:5433
./scripts/db_migrate.sh              # applies db/migration/*.sql (Flyway takes over on Day 4)
python3 -m venv .venv && .venv/bin/pip install -r ml/requirements.txt
./scripts/download_fraud_data.sh     # needs a Kaggle API token, see below
./scripts/download_synthea.sh        # downloads Synthea and generates synthetic patients
(cd ml && ../.venv/bin/python -m claims_ml.load_raw)   # loads raw CSVs into Postgres, schema raw
```

Kaggle token: create one at kaggle.com → Settings → API → *Create New Token*, and save it as `~/.kaggle/kaggle.json` (`chmod 600`). Alternatively download the dataset zip manually from the Kaggle page and unzip it into `data/raw/fraud/`.

Defaults (db `claims`, user `claims`, port 5433) live in `docker-compose.yml`; override them with environment variables (see `.env.example`).

> Docker installed as a snap cannot read hidden folders (e.g. under `~/.config`). Keep the repo in a normal folder, or run `docker compose -p claims-copilot -f - up -d < docker-compose.yml`.

## Results: provider fraud score

5,410 providers (506 labelled fraud, 9.4%), 558k inpatient + outpatient claims aggregated into 27 provider features **in SQL** ([features.py](ml/claims_ml/features.py)). Stratified 80/20 holdout (one row per provider, so no provider leaks across the split), 5-fold CV on the training part. Holdout: 1,082 providers, 101 fraud.

| Model | Holdout PR-AUC (95% CI) | ROC-AUC | Precision in top 5% |
|---|---|---|---|
| Random ranking | 0.094 | 0.50 | 0.09 |
| **Rule, no ML:** rank by total reimbursement | 0.743 (0.66–0.82) | 0.954 | 0.85 |
| Logistic regression | 0.761 (0.68–0.83) | 0.962 | 0.87 |
| XGBoost, all features | **0.763** (0.69–0.84) | 0.964 | 0.85 |
| XGBoost, behavior features only (no volume) | 0.619 | 0.945 | n/a |

![PR and calibration curves](ml/reports/fraud_pr_calibration.png)

**What the numbers say (the honest reading):**
1. **The label is dominated by provider size.** A one-line rule (rank by total reimbursed) gets 0.743; the models' gain is inside the confidence interval. SHAP agrees: total reimbursed is ~4.5× more important than any other feature ([importance chart](ml/reports/fraud_shap_importance.png)).
2. **There is real signal beyond size.** With every volume feature removed, XGBoost still reaches 0.619 PR-AUC, 6.6× random. Drivers: length of stay, claims per patient, chronic conditions, share of claims with an operating physician.
3. **Probabilities are over-confident.** Class weighting (`scale_pos_weight` / `class_weight`) shifts probabilities up (calibration curves sit below the diagonal). Fine for ranking a review queue, not for "this provider is 80% likely fraudulent". Next step: isotonic calibration on a separate fold.
4. **Threshold by cost, not 0.5.** Assuming $1,000 per audit and 10% recovery of a fraudulent provider's reimbursements, the cost-optimal XGBoost threshold (0.195) flags 212 holdout providers at 45% precision / 94% recall: expected cost $258k vs. $7.2M with no model. Assumptions are in [train_fraud.py](ml/claims_ml/train_fraud.py) and are the business's call, not the model's.

Every score comes with reason codes (top SHAP contributions in plain English), e.g. `GET /providers/PRV52985/score`:
```json
{"provider": "PRV52985", "probability": 0.999, "flagged": true, "risk_band": "high",
 "reasons": [{"label": "Total amount reimbursed", "value": 1720120.0, "impact": 2.97},
             {"label": "Number of claims", "value": 1403.0, "impact": 1.88},
             {"label": "Number of inpatient claims", "value": 121.0, "impact": 1.17}]}
```

**Limitations:** labels are per provider, of unknown origin, from a single period; no time-based split is possible. Physicians shared between providers could link train and holdout (fraud rings), so a physician-grouped split would be a stricter test. The review queue endpoint also scores training providers (demo only).

Reproduce:
```bash
cd ml
../.venv/bin/python -m claims_ml.features        # SQL feature build -> ml.provider_features
../.venv/bin/python -m claims_ml.train_fraud     # baselines + XGBoost, metrics, eval_run rows
../.venv/bin/python -m claims_ml.explain_report  # SHAP importance + example reason codes
../.venv/bin/python -m pytest -q tests           # 7 tests
../.venv/bin/uvicorn claims_ml.api:app --port 8001
```

## Cost

Everything runs locally with Docker and Ollama (zero cost). Paid LLM APIs are used only for evaluation runs, with cached responses and a spending cap. See [docs/decisions.md](docs/decisions.md).

## Progress

- [x] Day 1: repo, Postgres + pgvector, loader
- [x] Day 1: Synthea loaded (1,149 patients, 129k claims, 1.37M claim transactions)
- [x] Kaggle fraud data loaded (5,410 providers, 558k claims)
- [x] Fraud model: rule + logistic baselines, XGBoost, behavior-only test, SHAP reasons, cost threshold, FastAPI scoring service, 7 tests
- [ ] Fraud model: isotonic calibration, physician-grouped split
- [ ] Day 4: Spring Boot API
- [ ] Days 5-6: CMS-1500 generation + LLM extraction + evaluation
- [ ] Day 7: React review queue
- [ ] Day 8: evals in CI, RAG
- [ ] Day 9: demo video and final metrics
