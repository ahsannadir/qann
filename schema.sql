-- QANN schema for Cloudflare D1. Keep in sync with db.py's SCHEMA.
-- Apply with:  cf d1 execute qann-db --file schema.sql

CREATE TABLE IF NOT EXISTS users (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    google_sub TEXT NOT NULL UNIQUE,
    email      TEXT NOT NULL,
    name       TEXT,
    picture    TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    task       TEXT NOT NULL CHECK (task IN ('image_classification', 'text_classification', 'object_detection', 'image_generation')),
    model_arch TEXT,
    user_id    INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id   INTEGER NOT NULL,
    name         TEXT NOT NULL,
    filename     TEXT NOT NULL,
    kind         TEXT NOT NULL,
    size_bytes   INTEGER NOT NULL,
    profile_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS versions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id    INTEGER NOT NULL,
    dataset_id    INTEGER NOT NULL,
    number        INTEGER NOT NULL,
    name          TEXT NOT NULL,
    pipeline_json TEXT NOT NULL,
    split_json    TEXT NOT NULL,
    classes_json  TEXT NOT NULL,
    stats_json    TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id   INTEGER NOT NULL,
    version_id   INTEGER NOT NULL,
    name         TEXT NOT NULL,
    architecture TEXT NOT NULL,
    spec_json    TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id   INTEGER NOT NULL,
    model_id     INTEGER NOT NULL,
    dataset_id   INTEGER,
    version_id   INTEGER,
    status       TEXT NOT NULL,
    config_json  TEXT NOT NULL,
    state_json   TEXT NOT NULL,
    results_json TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL,
    model_id    INTEGER NOT NULL,
    engine      TEXT NOT NULL,
    key_hash    TEXT NOT NULL,
    status      TEXT NOT NULL,
    lease_until TEXT,
    worker_json TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    expires_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS inferences (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      INTEGER NOT NULL,
    run_id      INTEGER NOT NULL,
    kind        TEXT NOT NULL,
    filename    TEXT,
    text_value  TEXT,
    status      TEXT NOT NULL,
    result_json TEXT,
    error       TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_run ON jobs (run_id);
CREATE INDEX IF NOT EXISTS idx_inferences_job ON inferences (job_id, status);
CREATE INDEX IF NOT EXISTS idx_runs_model ON runs (model_id);
CREATE INDEX IF NOT EXISTS idx_versions_dataset ON versions (dataset_id);
