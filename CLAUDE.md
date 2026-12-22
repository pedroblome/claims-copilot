# Claims Copilot: notes for Claude Code

## Project rules
- No real PHI, ever. Only public datasets (`data/raw/`) or synthetic data. Never commit `data/`.
- Every AI/ML feature must ship with an evaluation script and a reported metric. No metric, not done.
- Always compare against a simple baseline (logistic regression, regex, BM25) before claiming improvement.
- Splits for the fraud model are grouped by `provider` to avoid leakage. Never split row-wise on claims.
- Record non-obvious decisions in `docs/decisions.md` (short ADR style).

## Layout
- `docker-compose.yml`: Postgres 17 + pgvector, host port 5433.
- `db/migration/`: versioned SQL (`V<n>__name.sql`), applied by `scripts/db_migrate.sh` until the Spring Boot API adds Flyway.
- `ml/claims_ml/`: Python package (data loading, training, evaluation). Run as `python -m claims_ml.<module>` from `ml/`.
- `scripts/`: data download helpers.

## Commands
- Start DB: `docker compose up -d && ./scripts/db_migrate.sh`
- Python env: `.venv/bin/pip install -r ml/requirements.txt`
- Load raw data: `cd ml && ../.venv/bin/python -m claims_ml.load_raw` (all columns TEXT in schema `raw`; type them later)
- Fraud model (from `ml/`): `claims_ml.features` → `claims_ml.train_fraud` → `claims_ml.explain_report`; tests: `../.venv/bin/python -m pytest -q tests`
- Scoring API: `cd ml && ../.venv/bin/uvicorn claims_ml.api:app --port 8001`
- Every new model is compared with `rule_total_reimbursed` and `logreg_baseline` in `reports/fraud_metrics.json`.
