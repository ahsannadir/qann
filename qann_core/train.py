"""Run one QANN training job on a local machine or a Colab GPU.

Usage:
    python -m qann_core.train --api https://app.example.com --job 4 --key <key>

The web app creates the run and a job, then shows this command. The job key
can also come from the ``QANN_JOB_KEY`` environment variable (Colab Secrets),
and ``--api`` / ``--job`` fall back to ``QANN_API_URL`` / ``QANN_JOB_ID``.

What happens:
  1. claim the job (single claim, 10 minute lease, renewed by every state post)
  2. download the job bundle (dataset, frozen version, model spec) and unpack it
  3. run the matching trainer from this repository, on CUDA when available
  4. post state and new log lines while it trains (heartbeat thread)
  5. finalize the run with its metrics (the checkpoint stays on this machine)
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qann_core.api_client import JobClient, JobClientError  # noqa: E402

def _stamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _safe_extract(archive: zipfile.ZipFile, dest: Path):
    dest = dest.resolve()
    for info in archive.infolist():
        name = info.filename
        if not name or name.startswith("/") or name.startswith("\\"):
            continue
        target = (dest / name).resolve()
        if dest != target and dest not in target.parents:
            continue
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as src, target.open("wb") as dst:
            dst.write(src.read())


class LogTail:
    """Reads records appended to the trainer's log.jsonl since the last call."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._fh = None

    def read_new(self):
        if self._fh is None:
            if not self.path.exists():
                return []
            self._fh = self.path.open("r", encoding="utf-8", errors="replace")
        events = []
        while True:
            line = self._fh.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                events.append(record)
        return events


def _prepare_yolo_db(workdir: Path, job: dict, data_dir: Path, runs_dir: Path):
    """A throwaway SQLite DB so the YOLO trainer can run off the web app."""
    from qann_app.storage import db as qdb

    db_path = workdir / "job.db"
    if db_path.exists():
        db_path.unlink()
    qdb.init_db(db_path)
    config = dict(job["config"])
    version_id = job["version_id"]
    config["data_root"] = str(
        data_dir / "processed" / "versions" / str(version_id) / "dataset"
    )
    config["runs_dir"] = str(runs_dir)
    weights = data_dir / "weights" / f"{job['spec']['architecture']}.pt"
    config["weights_path"] = str(weights) if weights.exists() else None
    now = _stamp()
    initial = {
        "status": "queued",
        "phase": "queued",
        "message": "",
        "epoch": 0,
        "epochs": int((job["spec"].get("training") or {}).get("epochs") or 0),
        "progress": 0.0,
        "elapsed": 0.0,
        "device": "cpu",
        "history": [],
    }
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO runs (id, project_id, model_id, dataset_id, version_id, status,"
            " config_json, state_json, results_json, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)",
            (
                job["run_id"],
                config.get("project_id") or 0,
                config.get("model_id") or 0,
                config.get("dataset_id"),
                version_id,
                "queued",
                json.dumps(config),
                json.dumps(initial),
                now,
                now,
            ),
        )
    return db_path


def run_job(client: JobClient, workdir: Path, poll_interval: float = 2.0):
    """Claim and run one job. Returns the final status string."""
    # Ultralytics adds runs/detect/ in front of relative project paths, so the
    # weights would land somewhere else than where we look for them.
    workdir = Path(workdir).expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    claim = client.claim()
    print(
        f"claimed job {claim.get('job_id')} · run {claim.get('run_id')} ·"
        f" engine {claim.get('engine')}",
        flush=True,
    )

    bundle = workdir / "bundle.zip"
    client.download_bundle(bundle)
    with zipfile.ZipFile(bundle) as archive:
        _safe_extract(archive, workdir)
    bundle.unlink(missing_ok=True)

    job = json.loads((workdir / "job.json").read_text(encoding="utf-8"))
    engine = job["engine"]
    run_id = int(job["run_id"])
    version_id = job["version_id"]
    data_dir = workdir / "data"
    runs_dir = data_dir / "runs"
    run_dir = runs_dir / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = data_dir / "processed" / "versions" / f"{version_id}.json"
    version_dir = data_dir / "processed" / "versions" / str(version_id)

    lock = threading.Lock()
    post_lock = threading.Lock()
    tail_lock = threading.Lock()
    captured = {"state": {}, "results": None, "error": None}
    tail = LogTail(run_dir / "log.jsonl")

    def flush():
        with lock:
            state = dict(captured["state"] or {})
            results = captured["results"]
        state.pop("results", None)
        with tail_lock:
            events = tail.read_new()
        if not (state or results is not None or events):
            return
        try:
            with post_lock:
                client.post_state(state, results, events)
        except JobClientError as exc:
            print(f"state post failed (will retry): {exc}", flush=True)

    def on_state(state, results=None):
        parsed = results
        if isinstance(results, str):
            try:
                parsed = json.loads(results)
            except ValueError:
                parsed = None
        with lock:
            captured["state"] = dict(state or {})
            if parsed is not None:
                captured["results"] = parsed
        flush()

    def refresh_yolo_state(db_path):
        from qann_app.storage import db as qdb

        row = qdb.get_run(db_path, run_id)
        if not row:
            return
        try:
            state = json.loads(row["state_json"] or "{}")
        except ValueError:
            state = {}
        results = None
        if row["results_json"]:
            try:
                results = json.loads(row["results_json"])
            except ValueError:
                results = None
        with lock:
            captured["state"] = state
            if results is not None:
                captured["results"] = results

    stop = threading.Event()
    yolo_db = {"path": None}

    def heartbeat():
        while not stop.wait(poll_interval):
            if yolo_db["path"] is not None:
                try:
                    refresh_yolo_state(yolo_db["path"])
                except Exception:  # noqa: BLE001 - the trainer owns the DB writer
                    pass
            flush()

    poster = threading.Thread(target=heartbeat, name="qann-job-heartbeat", daemon=True)
    poster.start()

    try:
        if engine == "cnn":
            from qann_app.engines import training as qt

            dataset = job["dataset"]
            upload_path = data_dir / "uploads" / dataset["filename"]
            qt.execute(run_id, job["spec"], dataset, upload_path, meta_path,
                       runs_dir, on_state)
        elif engine == "gan":
            from qann_app.engines import gan_training as qgt

            dataset = job["dataset"]
            upload_path = data_dir / "uploads" / dataset["filename"]
            qgt.execute(run_id, job["spec"], dataset, upload_path, meta_path,
                        runs_dir, on_state)
        elif engine == "text":
            from qann_app.engines import text_training as qtt

            dataset = job["dataset"]
            qtt.execute(run_id, job["spec"], dataset, meta_path, version_dir,
                        runs_dir, on_state)
        elif engine == "yolo":
            from qann_app.engines import detection_training as qdt
            from qann_app import datasets as qd

            # The hosted app only plans a YOLO version (no unzip in the Worker).
            # Extract the archive here, on the training machine, before YOLO runs.
            dataset_root = version_dir / "dataset"
            if not dataset_root.is_dir():
                cfg = ((json.loads(meta_path.read_text(encoding="utf-8")).get("meta") or {})
                       .get("detection") or {})
                upload_path = data_dir / "uploads" / job["dataset"]["filename"]
                qd.prepare_detection(upload_path, dataset_root, meta_path, {
                    "imgsz": cfg.get("imgsz"),
                    "augment": cfg.get("augment"),
                    "val_pct": cfg.get("val_pct"),
                })
            db_path = _prepare_yolo_db(workdir, job, data_dir, runs_dir)
            yolo_db["path"] = db_path
            try:
                qdt.execute(db_path, run_id)
            finally:
                refresh_yolo_state(db_path)
                yolo_db["path"] = None
        else:
            raise RuntimeError(f"Unknown training engine: {engine}")
    except Exception as exc:  # noqa: BLE001 - report the failure to the app
        with lock:
            captured["error"] = f"{exc.__class__.__name__}: {exc}"
            captured["state"] = {**captured["state"], "status": "failed",
                                 "phase": "failed", "message": captured["error"]}
        print(f"training failed: {captured['error']}", flush=True)
    finally:
        stop.set()
        poster.join(timeout=10)

    # Last state, results and log lines.
    flush()

    with lock:
        state = dict(captured["state"] or {})
        results = captured["results"]
        error = captured["error"]
    status = state.get("status") or ("failed" if error else "completed")
    if status not in ("completed", "failed"):
        status = "failed"
        state["status"] = "failed"
        state["phase"] = "failed"
        state["message"] = state.get("message") or "The trainer stopped before it finished."
    message = state.get("message") or error

    checkpoint = run_dir / "model.pt"
    if checkpoint.is_file():
        print(f"checkpoint kept at {checkpoint}", flush=True)

    final = {"status": status, "results": results}
    if message:
        final["message"] = message
    try:
        client.finalize(final["status"], final["results"], final.get("message"))
    except JobClientError as exc:
        print(f"finalize failed: {exc}", flush=True)
        return "failed"

    print(f"job finished · status {status}", flush=True)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one QANN training job")
    parser.add_argument("--api", default=os.environ.get("QANN_API_URL", ""),
                       help="Base URL of the QANN app")
    parser.add_argument("--job", default=os.environ.get("QANN_JOB_ID", ""),
                       help="Job id shown by the app")
    parser.add_argument("--key", default=os.environ.get("QANN_JOB_KEY", ""),
                       help="Job key (or set QANN_JOB_KEY)")
    parser.add_argument("--workdir", default="qann_job",
                       help="Local folder for the dataset, logs and checkpoint")
    parser.add_argument("--poll", type=float, default=2.0,
                       help="Seconds between state posts")
    args = parser.parse_args(argv)

    missing = [name for name, value in (("--api", args.api), ("--job", args.job),
                                        ("--key", args.key)) if not value]
    if missing:
        parser.error("missing " + ", ".join(missing))

    client = JobClient(args.api, args.job, args.key)
    try:
        status = run_job(client, Path(args.workdir), poll_interval=args.poll)
    except JobClientError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
