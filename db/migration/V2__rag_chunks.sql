-- Passages of the public CMS manuals used by the policy Q&A (RAG).
-- 768 dimensions = nomic-embed-text. A model with another size needs a new migration.
-- No vector index on purpose: a few thousand rows are scanned exactly in milliseconds,
-- and an approximate index (HNSW) would add recall loss to the evaluation.
CREATE TABLE IF NOT EXISTS ml.rag_chunk (
    chunk_id      TEXT PRIMARY KEY,              -- '<doc_id>:<section>:<n>'
    doc_id        TEXT        NOT NULL,
    doc_title     TEXT        NOT NULL,
    url           TEXT        NOT NULL,
    section       TEXT        NOT NULL,          -- e.g. '70.1'
    section_title TEXT        NOT NULL,
    page          INTEGER     NOT NULL,          -- PDF page where the passage starts (1-based)
    text          TEXT        NOT NULL,
    embed_model   TEXT        NOT NULL,
    embedding     vector(768) NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
