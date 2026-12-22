# Decisions

Short records of choices and why. Useful to explain trade-offs in reviews and interviews.

## 001: Public and synthetic data only
**Context:** a claims AI product needs labelled data to prove accuracy, and real claims contain PHI.
**Decision:** use the Kaggle Healthcare Provider Fraud dataset (labelled at provider level) for scoring, Synthea synthetic patients to generate documents with known ground truth, and public CMS manuals for RAG.
**Consequence:** metrics are reproducible by anyone. Fraud labels are per provider, not per claim, so the model scores providers (claim-level features are aggregated).

## 002: Postgres + pgvector as the single store
**Context:** need relational data and vector search; the job also lists Oracle.
**Decision:** Postgres 17 with pgvector for everything locally. Oracle Database Free can be added later behind the same repository layer.
**Consequence:** one container, zero cost, and a realistic SQL dialect for interview discussion (Oracle vs. Postgres differences).

## 003: Local-first infrastructure
**Decision:** Docker Compose + Ollama for development; paid LLM APIs only for evaluation runs with cached responses and a spending cap. Demo through a recorded video and, optionally, a free-tier VM with precomputed LLM outputs.
**Consequence:** near-zero running cost; the demo never lets visitors trigger paid calls.

## 004: Synthea codes are SNOMED CT, not ICD-10 / CPT
**Context:** Synthea claims carry diagnosis and procedure codes in SNOMED CT (e.g. `314529007`). Real CMS-1500 forms use ICD-10-CM (box 21) and CPT/HCPCS (box 24D). Official SNOMED→ICD-10-CM maps need a UMLS licence.
**Decision:** generated CMS-1500 documents print the SNOMED code plus its description, and the README states it. Extraction accuracy is measured on whatever is printed, so the metric stays valid.
**Consequence:** honest limitation to mention in interviews; a licensed mapping is a clear "next step" for a real payer.

## 005: Score providers, not claims, and compare against a rule
**Context:** the Kaggle labels are per provider. A claim-level model would copy the provider label onto every claim and leak across a row-wise split.
**Decision:** aggregate claims into provider features in SQL; one row per provider makes the split grouped by construction. Always report a no-ML rule (rank by total reimbursed) next to the models.
**Consequence:** the rule turned out almost as good as the models (0.743 vs 0.763 PR-AUC), which exposed that the label tracks provider size. Without the rule this would have been reported as a model win.

## 006: Choose the alert threshold by expected cost
**Decision:** threshold minimises review cost ($1,000 per flagged provider) + missed recovery (10% of a fraudulent provider's reimbursements). Capacity view reported separately (precision in the top 5%).
**Consequence:** the business owns the assumptions; changing them moves the threshold without retraining.

## 007: Keep class weighting for ranking, calibrate before showing probabilities
**Context:** `scale_pos_weight` improves ranking on imbalanced data but inflates probabilities (calibration curve below the diagonal).
**Decision:** use the score as a ranking for the review queue now; add isotonic calibration on a held-out fold before any UI shows "X% likely".

