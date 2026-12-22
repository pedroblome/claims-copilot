# AI-assisted engineering log

How Claude Code was used to build this project: what worked, what it got wrong, what was rejected.
Fill one entry per working session. These become concrete answers for "how do you use AI tools daily?".

| Date | Task | How I used Claude Code | What it got wrong / what I changed | Time saved (est.) |
|---|---|---|---|---|
| 2026-12-18 | Day 1 scaffold | Generated repo layout, compose file, raw loader (COPY streaming, all-TEXT raw layer); wrote CLAUDE.md with project rules (no PHI, eval required, grouped splits) | Compose failed: snap-confined Docker cannot read hidden dirs. Replaced the init bind-mount with a versioned migration script, which also lines up with Flyway later. Tested the loader on a 2-row fixture with a quoted comma value before trusting it. | |
| 2026-12-18 | Synthea data | Ran generator (seed 42, reproducible), loaded 10 tables in ~7s via COPY, then queried columns and codes before planning Day 5 | Found the codes are SNOMED, not ICD-10/CPT as on a real CMS-1500. Recorded as decision 004 instead of silently printing wrong-looking codes. | |
| 2026-12-21 | Fraud score | Wrote the SQL features, training/eval, SHAP reasons, FastAPI and tests while waiting for the dataset, then checked the SQL against the real columns before running | My download script only knew the legacy `kaggle.json`; Kaggle now issues `access_token` files, so the check failed and I extended it. The first results looked like a model win until I added a no-ML rule baseline: the label is mostly provider size. Added a behavior-only model to prove signal beyond size (0.619 PR-AUC vs 0.094 random). Calibration plot showed class weighting inflates probabilities: documented instead of hidden. | |
