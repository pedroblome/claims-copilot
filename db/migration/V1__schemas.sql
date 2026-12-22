-- raw:      public datasets loaded as-is (lower-cased column names, text types)
-- app:      tables used by the Spring Boot API (created on Day 4 via Flyway)
-- ml:       features, predictions, evaluation runs
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS ml;

-- Every evaluation run is stored, so metrics in the README are traceable to a row here.
CREATE TABLE IF NOT EXISTS ml.eval_run (
    id            BIGSERIAL PRIMARY KEY,
    component     TEXT        NOT NULL,          -- 'fraud_score' | 'extraction' | 'rag'
    model_name    TEXT        NOT NULL,
    dataset       TEXT        NOT NULL,
    params        JSONB       NOT NULL DEFAULT '{}',
    metrics       JSONB       NOT NULL,
    git_commit    TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
