# Claims Copilot

Triage for US health insurance claims. **Working today:** a provider fraud-risk score with reason codes, evaluated against simple baselines and served by a small API. **Planned, no code yet:** LLM document extraction and policy Q&A.

> Portfolio project. No real PHI is used: all data is either public research data or synthetic.

## Status

### Working today

| Part | What exists | Where |
|---|---|---|
| Data platform | Postgres 17 in Docker, a versioned SQL migration, and a loader for the Kaggle fraud data and Synthea synthetic patients | [docker-compose.yml](docker-compose.yml), [db/migration](db/migration), [load_raw.py](ml/claims_ml/load_raw.py) |
| Provider fraud-risk score | 27 features built in SQL, a no-ML rule, logistic regression and XGBoost, compared on a holdout with one row per provider | [features.py](ml/claims_ml/features.py), [train_fraud.py](ml/claims_ml/train_fraud.py), [metrics](ml/reports/fraud_metrics.json) |
| Reason codes | Top SHAP contributions with readable labels for every score | [scoring.py](ml/claims_ml/scoring.py), [examples](ml/reports/fraud_examples.json) |
| Scoring API | FastAPI: `/health`, `/providers/{provider_id}/score`, `/providers/review-queue` | [api.py](ml/claims_ml/api.py) |
| Tests | 7 unit tests for scoring, thresholds and the API; no database needed | [test_scoring.py](ml/tests/test_scoring.py) |

### Planned (not built, no results yet)

| Part | Plan | How it will be measured |
|---|---|---|
| Fraud model follow-ups | Isotonic calibration and a physician-grouped split | Calibration and PR-AUC on held-out providers |
| CMS-1500 extraction with an LLM | Generate CMS-1500 PDFs from Synthea patients, then extract the fields | Field-level accuracy on clean and noisy scans; every value is known because we generate the document |
| Policy Q&A (RAG) | Answer questions over public Medicare (CMS) manuals, with citations | Recall@k, faithfulness and citation accuracy on a hand-written golden set |
| Spring Boot API | Backend between the UI, the database and the scoring service | n/a |
| React review queue | Screen for investigators, on top of the Spring Boot API | n/a |
| CI | Run tests and evaluations on each change | n/a |
| Demo video | Recorded walkthrough | n/a |

Synthea data can already be loaded, but nothing uses it yet. The `vector` extension is enabled for the RAG part, but no embeddings are stored.

## How it works today

```mermaid
flowchart TD
    K["Kaggle provider fraud CSVs"] --> L["load_raw.py"]
    S["Synthea synthetic CSVs"] --> L
    L --> R[("Postgres: raw schema")]
    R -->|"fraud tables only"| F["features.py (SQL)"]
    F --> P[("Postgres: ml.provider_features")]
    P --> T["train_fraud.py: rule, logistic regression, XGBoost"]
    T --> M["Saved XGBoost model"]
    T --> E["Metrics: JSON report and ml.eval_run"]
    M --> A["FastAPI: score and SHAP reasons"]
    P --> A
```

## Run locally

Requirements: Docker and Python 3.12. Java 21 is needed only for the optional Synthea step.

```bash
docker compose up -d                 # Postgres 17 + pgvector on localhost:5433
./scripts/db_migrate.sh              # applies db/migration/*.sql (Flyway will own them with the Spring Boot API)
python3 -m venv .venv && .venv/bin/pip install -r ml/requirements.txt
./scripts/download_fraud_data.sh     # needs a Kaggle API token, see below
./scripts/download_synthea.sh        # optional, not used by the fraud model: generates synthetic patients
(cd ml && ../.venv/bin/python -m claims_ml.load_raw)   # loads raw CSVs into Postgres, schema raw
```

Kaggle token: create one at kaggle.com → Settings → API → *Create New Token*, and save it as `~/.kaggle/kaggle.json` (`chmod 600`). Alternatively download the dataset zip manually from the Kaggle page and unzip it into `data/raw/fraud/`.

Defaults (db `claims`, user `claims`, port 5433) live in `docker-compose.yml`; override them with environment variables (see `.env.example`).

> Docker installed as a snap cannot read hidden folders (e.g. under `~/.config`). Keep the repo in a normal folder, or run `docker compose -p claims-copilot -f - up -d < docker-compose.yml`.

## Results: provider fraud score

5,410 providers (506 labelled fraud, 9.4%), 558k inpatient + outpatient claims aggregated into 27 provider features **in SQL** ([features.py](ml/claims_ml/features.py)). Stratified 80/20 holdout (one row per provider, so no provider leaks across the split), 5-fold CV on the training part. Holdout: 1,082 providers, 101 fraud.

| Model | Holdout PR-AUC (95% CI) | ROC-AUC | Precision in top 5% |
|---|---|---|---|
| Random ranking | 0.093 | 0.50 | 0.09 |
| **Rule, no ML:** rank by total reimbursement | 0.743 (0.66–0.82) | 0.954 | 0.85 |
| Logistic regression | 0.761 (0.68–0.83) | 0.962 | 0.87 |
| XGBoost, all features | **0.763** (0.69–0.84) | 0.964 | 0.85 |
| XGBoost, behavior features only (no volume) | 0.619 | 0.945 | n/a |

![PR and calibration curves](ml/reports/fraud_pr_calibration.png)

**What the numbers say (the honest reading):**
1. **The label is dominated by provider size.** A one-line rule (rank by total reimbursed) gets 0.743; the models' gain is inside the confidence interval. SHAP agrees: total reimbursed is ~4.5× more important than any other feature ([importance chart](ml/reports/fraud_shap_importance.png)).
2. **There is real signal beyond size.** With every volume feature removed, XGBoost still reaches 0.619 PR-AUC, 6.6× random. In the full model, the strongest non-volume features by SHAP are length of stay, claims per patient, chronic conditions and share of claims with an operating physician.
3. **Probabilities are over-confident.** Class weighting (`scale_pos_weight` / `class_weight`) shifts probabilities up (calibration curves sit below the diagonal). Fine for ranking a review queue, not for "this provider is 80% likely fraudulent". Next step: isotonic calibration on a separate fold.
4. **Threshold by cost, not 0.5.** Assuming $1,000 per audit and 10% recovery of a fraudulent provider's reimbursements, the cost-optimal XGBoost threshold (0.195) flags 212 holdout providers at 45% precision / 94% recall: expected cost $258k vs. $296k for the no-ML rule at its own best threshold and $7.2M with no model. Each threshold was chosen on the same holdout it is reported on, so these costs are optimistic. Assumptions are in [train_fraud.py](ml/claims_ml/train_fraud.py) and are the business's call, not the model's.

Every score comes with reason codes (top SHAP contributions in plain English), e.g. `GET /providers/PRV52985/score` (abridged, values rounded):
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

## Diagnosis and procedure codes: SNOMED CT, not ICD-10 / CPT

This affects the planned CMS-1500 extraction, not the fraud score.

- **What Synthea provides:** diagnosis and procedure codes in SNOMED CT, for example `314529007`.
- **What a real CMS-1500 uses:** ICD-10-CM for diagnoses (box 21) and CPT/HCPCS for procedures (box 24D).
- **What the generated forms will print:** the SNOMED code plus its description. The codes will not be converted, because the official SNOMED-to-ICD-10-CM maps need a UMLS licence.
- **What this means for the metric:** extraction will be scored against what is printed on the form, so field accuracy stays valid. It will not show that the system can assign or validate ICD-10 or CPT codes.

A licensed mapping would be the next step for a real payer. See [decision 004](docs/decisions.md).

## Cost

Everything that exists today runs locally with Docker and Python, with no paid API. For the planned LLM parts, the intent is to develop with Ollama and use paid APIs only for evaluation runs, with cached responses and a spending cap. See [docs/decisions.md](docs/decisions.md).
