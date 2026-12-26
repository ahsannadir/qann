"""QANN stores — sqlite layer for projects, datasets, versions, models, runs.

The hierarchy is Project → Dataset → Version → Model → Run. A dataset is the
file that was uploaded into a project; a version is a frozen preprocessing and
split snapshot of that dataset; every model and run points at the version it
was built for, never at the mutable dataset.
"""

import hashlib
import sqlite3

from . import cloud

TASKS = ("image_classification", "text_classification", "object_detection",
         "image_generation")

PROJECT_TASK_CHECK = (
    "CHECK (task IN ('image_classification', 'text_classification', "
    "'object_detection', 'image_generation'))"
)

SCHEMA = f"""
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
    task       TEXT NOT NULL {PROJECT_TASK_CHECK},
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
CREATE INDEX IF NOT EXISTS idx_inferences_job ON inferences (job_id, status);
"""

DATASET_COLUMNS = ("id", "project_id", "name", "filename", "kind", "size_bytes",
                   "profile_json", "created_at")
VERSION_COLUMNS = ("id", "project_id", "dataset_id", "number", "name",
                   "pipeline_json", "split_json", "classes_json", "stats_json",
                   "created_at")


class _Row(dict):
    """sqlite3.Row-like mapping that also supports integer indexing."""

    def __init__(self, data):
        super().__init__(data)
        self._positions = {key: index for index, key in enumerate(data)}

    def __getitem__(self, key):
        if isinstance(key, int):
            try:
                return list(self.values())[key]
            except IndexError:
                raise IndexError("row index out of range") from None
        if isinstance(key, str) and not dict.__contains__(self, key):
            for name in self.keys():
                if str(name).lower() == key.lower():
                    return dict.__getitem__(self, name)
            raise KeyError(key)
        return dict.__getitem__(self, key)

    def keys(self):
        return list(dict.keys(self))


class _D1Cursor:
    def __init__(self, data):
        self._rows = [_Row(row) for row in data.get("rows") or []]
        self.lastrowid = data.get("last_row_id") or 0

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def __iter__(self):
        return iter(self._rows)


class _D1Connection:
    """Sync sqlite-style facade over the async D1 binding."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def commit(self):
        return None

    def rollback(self):
        return None

    def close(self):
        return None

    def execute(self, sql, params=()):
        return _D1Cursor(cloud.d1_execute(sql, tuple(params or ())))

    def executescript(self, script):
        for statement in str(script).split(";"):
            if statement.strip():
                self.execute(statement)


def connect(path):
    if isinstance(path, cloud.DB):
        return _D1Connection()
    # The detection trainer runs in its own process and writes run state while
    # the web process polls, so wait for a busy writer instead of failing.
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def _migrate_project_tasks(conn):
    """SQLite cannot alter a CHECK, so an older projects table is rebuilt once.

    The rebuild preserves ids, names, tasks, model choice, owner and timestamps;
    every child table points at project ids, which do not change.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'projects'"
    ).fetchone()
    sql = (row["sql"] if row else "") or ""
    if "image_generation" in sql:
        return
    columns = {item["name"] for item in conn.execute("PRAGMA table_info(projects)")}
    model_expr = "model_arch" if "model_arch" in columns else "NULL"
    user_expr = "user_id" if "user_id" in columns else "NULL"
    conn.execute("ALTER TABLE projects RENAME TO projects_legacy")
    conn.execute(
        f"""
        CREATE TABLE projects (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT NOT NULL,
            task       TEXT NOT NULL {PROJECT_TASK_CHECK},
            model_arch TEXT,
            user_id    INTEGER,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO projects (id, name, task, model_arch, user_id, created_at)"
        f" SELECT id, name, task, {model_expr}, {user_expr}, created_at"
        " FROM projects_legacy"
    )
    conn.execute("DROP TABLE projects_legacy")


def _migrate_project_model(conn):
    """Projects now record the model they commit to; older tables lack it."""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(projects)")}
    if "model_arch" not in columns:
        conn.execute("ALTER TABLE projects ADD COLUMN model_arch TEXT")


def _migrate_project_user(conn):
    """Projects now belong to an account; older tables have no owner column."""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(projects)")}
    if "user_id" not in columns:
        conn.execute("ALTER TABLE projects ADD COLUMN user_id INTEGER")


def init_db(path):
    with connect(path) as conn:
        conn.executescript(SCHEMA)
        _migrate_project_tasks(conn)
        _migrate_project_model(conn)
        _migrate_project_user(conn)
    # Training threads die with the server process, so a run left queued or
    # running by a previous process can never make progress again. A run that
    # still has a live Colab job is training elsewhere and must keep going.
    with connect(path) as conn:
        conn.execute(
            "UPDATE runs SET status = 'failed' WHERE status IN ('queued', 'running')"
            " AND id NOT IN (SELECT run_id FROM jobs WHERE status IN"
            " ('awaiting_worker', 'claimed', 'training', 'uploading'))"
        )


# ------------------------------------------------------------------- users

def get_user(path, user_id):
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def upsert_user(path, google_sub, email, name, picture, created_at):
    """Create or refresh the account for a Google subject; returns (id, created)."""
    with connect(path) as conn:
        row = conn.execute(
            "SELECT id FROM users WHERE google_sub = ?", (google_sub,)
        ).fetchone()
        if row is not None:
            conn.execute(
                "UPDATE users SET email = ?, name = ?, picture = ? WHERE id = ?",
                (email, name, picture, row["id"]),
            )
            return int(row["id"]), False
        cur = conn.execute(
            "INSERT INTO users (google_sub, email, name, picture, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (google_sub, email, name, picture, created_at),
        )
        return int(cur.lastrowid), True


def update_user_name(path, user_id, name):
    with connect(path) as conn:
        conn.execute("UPDATE users SET name = ? WHERE id = ?", (name, user_id))


def claim_unowned_projects(path, user_id):
    """Give projects made before accounts existed to the first account."""
    with connect(path) as conn:
        conn.execute("UPDATE projects SET user_id = ? WHERE user_id IS NULL", (user_id,))


# ------------------------------------------------------------------ projects

def insert_project(path, name, task, created_at, model_arch=None, user_id=None):
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO projects (name, task, model_arch, user_id, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (name, task, model_arch, user_id, created_at),
        )
        return cur.lastrowid


def list_projects(path, user_id=None):
    sql = """
            SELECT p.*,
                   (SELECT COUNT(*) FROM datasets d WHERE d.project_id = p.id) AS n_datasets,
                   (SELECT COUNT(*) FROM versions v WHERE v.project_id = p.id) AS n_versions,
                   (SELECT COUNT(*) FROM models m WHERE m.project_id = p.id) AS n_models,
                   (SELECT COALESCE(SUM(d.size_bytes), 0) FROM datasets d
                     WHERE d.project_id = p.id) AS stored_bytes
            FROM projects p
            """
    params = ()
    if user_id is not None:
        sql += " WHERE p.user_id = ?"
        params = (user_id,)
    sql += " ORDER BY p.id DESC"
    with connect(path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def get_project(path, project_id):
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM projects WHERE id = ?", (project_id,)
        ).fetchone()
    return dict(row) if row else None


def delete_project(path, project_id):
    with connect(path) as conn:
        conn.execute(
            "DELETE FROM inferences WHERE run_id IN (SELECT id FROM runs WHERE project_id = ?)",
            (project_id,),
        )
        conn.execute(
            "DELETE FROM jobs WHERE run_id IN (SELECT id FROM runs WHERE project_id = ?)",
            (project_id,),
        )
        conn.execute("DELETE FROM runs WHERE project_id = ?", (project_id,))
        conn.execute("DELETE FROM models WHERE project_id = ?", (project_id,))
        conn.execute("DELETE FROM versions WHERE project_id = ?", (project_id,))
        conn.execute("DELETE FROM datasets WHERE project_id = ?", (project_id,))
        conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))


# ------------------------------------------------------------------ datasets

def insert_dataset(path, project_id, name, filename, kind, size_bytes,
                   profile_json, created_at):
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO datasets (project_id, name, filename, kind, size_bytes,"
            " profile_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (project_id, name, filename, kind, size_bytes, profile_json, created_at),
        )
        return cur.lastrowid


def list_datasets(path, project_id=None):
    cols = ", ".join(DATASET_COLUMNS)
    with connect(path) as conn:
        if project_id is None:
            rows = conn.execute(
                f"SELECT {cols} FROM datasets ORDER BY id DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT {cols} FROM datasets WHERE project_id = ? ORDER BY id DESC",
                (project_id,),
            ).fetchall()
    return [dict(r) for r in rows]


def get_dataset(path, dataset_id):
    with connect(path) as conn:
        row = conn.execute(
            f"SELECT {', '.join(DATASET_COLUMNS)} FROM datasets WHERE id = ?",
            (dataset_id,),
        ).fetchone()
    return dict(row) if row else None


def delete_dataset(path, dataset_id):
    with connect(path) as conn:
        conn.execute("DELETE FROM versions WHERE dataset_id = ?", (dataset_id,))
        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))


def update_dataset_profile(path, dataset_id, kind, profile_json):
    with connect(path) as conn:
        conn.execute(
            "UPDATE datasets SET kind = ?, profile_json = ? WHERE id = ?",
            (kind, profile_json, dataset_id),
        )


# ------------------------------------------------------------------ versions

def insert_version(path, project_id, dataset_id, number, name, pipeline_json,
                   split_json, classes_json, stats_json, created_at):
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO versions (project_id, dataset_id, number, name,"
            " pipeline_json, split_json, classes_json, stats_json, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (project_id, dataset_id, number, name, pipeline_json, split_json,
             classes_json, stats_json, created_at),
        )
        return cur.lastrowid


def update_version_assets(path, version_id, pipeline_json, split_json,
                          classes_json, stats_json):
    with connect(path) as conn:
        conn.execute(
            "UPDATE versions SET pipeline_json = ?, split_json = ?,"
            " classes_json = ?, stats_json = ? WHERE id = ?",
            (pipeline_json, split_json, classes_json, stats_json, version_id),
        )


def get_version(path, version_id):
    with connect(path) as conn:
        row = conn.execute(
            f"SELECT {', '.join(VERSION_COLUMNS)} FROM versions WHERE id = ?",
            (version_id,),
        ).fetchone()
    return dict(row) if row else None


def list_versions(path, project_id=None, dataset_id=None):
    cols = ", ".join(VERSION_COLUMNS)
    clauses, params = [], []
    if project_id is not None:
        clauses.append("project_id = ?")
        params.append(project_id)
    if dataset_id is not None:
        clauses.append("dataset_id = ?")
        params.append(dataset_id)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    with connect(path) as conn:
        rows = conn.execute(
            f"SELECT {cols} FROM versions{where} ORDER BY number DESC, id DESC",
            params,
        ).fetchall()
    return [dict(r) for r in rows]


def delete_version(path, version_id):
    with connect(path) as conn:
        conn.execute("DELETE FROM versions WHERE id = ?", (version_id,))


def latest_version(path, dataset_id):
    with connect(path) as conn:
        row = conn.execute(
            f"SELECT {', '.join(VERSION_COLUMNS)} FROM versions"
            " WHERE dataset_id = ? ORDER BY number DESC, id DESC LIMIT 1",
            (dataset_id,),
        ).fetchone()
    return dict(row) if row else None


def next_version_number(path, project_id):
    with connect(path) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(number), 0) + 1 FROM versions WHERE project_id = ?",
            (project_id,),
        ).fetchone()
    return int(row[0])


# -------------------------------------------------------------------- models

def insert_model(path, project_id, version_id, name, architecture, spec_json,
                 summary_json, created_at):
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO models (project_id, version_id, name, architecture,"
            " spec_json, summary_json, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (project_id, version_id, name, architecture, spec_json, summary_json,
             created_at, created_at),
        )
        return cur.lastrowid


def update_model(path, model_id, name, architecture, spec_json, summary_json,
                 updated_at):
    with connect(path) as conn:
        conn.execute(
            "UPDATE models SET name = ?, architecture = ?, spec_json = ?,"
            " summary_json = ?, updated_at = ? WHERE id = ?",
            (name, architecture, spec_json, summary_json, updated_at, model_id),
        )


def get_model(path, model_id):
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    return dict(row) if row else None


def list_models(path, project_id=None):
    with connect(path) as conn:
        if project_id is None:
            rows = conn.execute(
                "SELECT * FROM models ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM models WHERE project_id = ?"
                " ORDER BY updated_at DESC, id DESC",
                (project_id,),
            ).fetchall()
    return [dict(r) for r in rows]


def delete_model(path, model_id):
    with connect(path) as conn:
        conn.execute(
            "DELETE FROM jobs WHERE run_id IN (SELECT id FROM runs WHERE model_id = ?)",
            (model_id,),
        )
        conn.execute("DELETE FROM runs WHERE model_id = ?", (model_id,))
        conn.execute("DELETE FROM models WHERE id = ?", (model_id,))


# ---------------------------------------------------------------------- runs

RUN_STATUSES = ("queued", "running", "completed", "failed")


def insert_run(path, project_id, model_id, dataset_id, version_id, status,
               config_json, state_json, created_at):
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO runs (project_id, model_id, dataset_id, version_id, status,"
            " config_json, state_json, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (project_id, model_id, dataset_id, version_id, status, config_json,
             state_json, created_at, created_at),
        )
        return cur.lastrowid


def save_run(path, run_id, status, state_json, results_json, updated_at):
    with connect(path) as conn:
        conn.execute(
            "UPDATE runs SET status = ?, state_json = ?, results_json = ?, updated_at = ?"
            " WHERE id = ?",
            (status, state_json, results_json, updated_at, run_id),
        )


def get_run(path, run_id):
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def active_run_for_model(path, model_id):
    """A queued or running run for this model — two trainers must not race."""
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM runs WHERE model_id = ? AND status IN ('queued', 'running')"
            " ORDER BY id DESC LIMIT 1",
            (model_id,),
        ).fetchone()
    return dict(row) if row else None


def list_runs(path, model_id=None, project_id=None):
    clauses, params = [], []
    if model_id is not None:
        clauses.append("model_id = ?")
        params.append(model_id)
    if project_id is not None:
        clauses.append("project_id = ?")
        params.append(project_id)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    with connect(path) as conn:
        rows = conn.execute(
            f"SELECT * FROM runs{where} ORDER BY id DESC", params
        ).fetchall()
    return [dict(r) for r in rows]


def delete_run(path, run_id):
    with connect(path) as conn:
        conn.execute("DELETE FROM inferences WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM jobs WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))


# ---------------------------------------------------------------------- jobs

JOB_STATUSES = ("awaiting_worker", "claimed", "training", "uploading",
                "completed", "failed", "stalled")
JOB_ACTIVE = ("awaiting_worker", "claimed", "training", "uploading")


def hash_job_key(key):
    """Only the hash of a job key is stored; the raw key lives in the snippet."""
    return hashlib.sha256(str(key).encode("utf-8")).hexdigest()


def insert_job(path, run_id, model_id, engine, key_hash, created_at, expires_at,
               status="awaiting_worker"):
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO jobs (run_id, model_id, engine, key_hash, status, lease_until,"
            " worker_json, created_at, updated_at, expires_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, model_id, engine, key_hash, status, None, None,
             created_at, created_at, expires_at),
        )
        return cur.lastrowid


def get_job(path, job_id):
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return dict(row) if row else None


def get_job_for_run(path, run_id):
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE run_id = ? ORDER BY id DESC LIMIT 1", (run_id,)
        ).fetchone()
    return dict(row) if row else None


def update_job(path, job_id, status, lease_until, worker_json, updated_at):
    with connect(path) as conn:
        conn.execute(
            "UPDATE jobs SET status = ?, lease_until = ?, worker_json = ?, updated_at = ?"
            " WHERE id = ?",
            (status, lease_until, worker_json, updated_at, job_id),
        )


def touch_job(path, job_id, lease_until, expires_at, updated_at):
    """Renew the lease of a job whose worker is serving inference requests."""
    with connect(path) as conn:
        conn.execute(
            "UPDATE jobs SET lease_until = ?, expires_at = ?, updated_at = ?"
            " WHERE id = ?",
            (lease_until, expires_at, updated_at, job_id),
        )


# --------------------------------------------------------------- inferences

INFERENCE_STATUSES = ("waiting", "running", "done", "failed")


def insert_inference(path, job_id, run_id, kind, filename, text_value, created_at):
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO inferences (job_id, run_id, kind, filename, text_value,"
            " status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'waiting', ?, ?)",
            (job_id, run_id, kind, filename, text_value, created_at, created_at),
        )
        return cur.lastrowid


def get_inference(path, inference_id):
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM inferences WHERE id = ?", (inference_id,)
        ).fetchone()
    return dict(row) if row else None


def claim_next_inference(path, job_id, updated_at, waiting_cutoff=None,
                         running_cutoff=None):
    """Take the oldest waiting request for this job, or return None.

    Requests that sat unclaimed or running past their cutoff fail instead of
    blocking the queue.
    """
    with connect(path) as conn:
        if waiting_cutoff:
            conn.execute(
                "UPDATE inferences SET status = 'failed', error = ?, updated_at = ?"
                " WHERE job_id = ? AND status = 'waiting' AND updated_at < ?",
                ("This request timed out before Colab answered. Try again.",
                 updated_at, job_id, waiting_cutoff),
            )
        if running_cutoff:
            conn.execute(
                "UPDATE inferences SET status = 'failed', error = ?, updated_at = ?"
                " WHERE job_id = ? AND status = 'running' AND updated_at < ?",
                ("Colab stopped before it answered. Try again.",
                 updated_at, job_id, running_cutoff),
            )
        row = conn.execute(
            "SELECT * FROM inferences WHERE job_id = ? AND status = 'waiting'"
            " ORDER BY id LIMIT 1",
            (job_id,),
        ).fetchone()
        if not row:
            return None
        conn.execute(
            "UPDATE inferences SET status = 'running', updated_at = ?"
            " WHERE id = ? AND status = 'waiting'",
            (updated_at, row["id"]),
        )
    item = dict(row)
    item["status"] = "running"
    item["updated_at"] = updated_at
    return item


def finish_inference(path, inference_id, status, result_json, error, updated_at):
    with connect(path) as conn:
        conn.execute(
            "UPDATE inferences SET status = ?, result_json = ?, error = ?, updated_at = ?"
            " WHERE id = ?",
            (status, result_json, error, updated_at, inference_id),
        )
