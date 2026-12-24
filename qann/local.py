"""Download app.py and your QANN data, then run the app on this machine."""

from __future__ import annotations

import io
import json
import shutil
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

from .client import Client, QannError, resolve
from .train import _safe_extract

TABLES = ("projects", "datasets", "versions", "models", "runs")


def _build_db(dest):
    """Turn the exported table rows into data/qann.db with the app's schema."""
    export = dest / "qann-export" / "db.json"
    db_path = dest / "data" / "qann.db"
    counts = {name: 0 for name in TABLES}
    if export.is_file():
        payload = json.loads(export.read_text(encoding="utf-8"))
        schema = (dest / "schema.sql").read_text(encoding="utf-8")
        db_path.parent.mkdir(parents=True, exist_ok=True)
        db_path.unlink(missing_ok=True)
        conn = sqlite3.connect(db_path)
        try:
            conn.executescript(schema)
            for table in TABLES:
                rows = payload.get(table) or []
                counts[table] = len(rows)
                for row in rows:
                    cols = list(row.keys())
                    marks = ", ".join("?" for _ in cols)
                    conn.execute(
                        f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) "
                        f"VALUES ({marks})",
                        [row[col] for col in cols],
                    )
            conn.commit()
        finally:
            conn.close()
        shutil.rmtree(dest / "qann-export", ignore_errors=True)
    for sub in ("uploads", "processed/versions", "runs"):
        (dest / "data" / sub).mkdir(parents=True, exist_ok=True)
    return counts


def app(api="", job="", key="", dest="qann-local", force=False, run=False,
        port=5000, host="127.0.0.1"):
    """Download app.py and your data into dest; set run=True to start the app.

    Returns the folder path, or the app's exit code when run=True.
    """
    api, job, key = resolve(api, job, key)
    payload = Client(api, job, key).app_zip()
    target = Path(dest).expanduser().resolve()
    if target.exists() and any(target.iterdir()) and not force:
        raise QannError(f"{target} is not empty — pick another dest or pass force=True")
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        _safe_extract(archive, target)
    counts = _build_db(target)
    print(f"qann: app.py and data downloaded to {target}")
    print("  " + " ".join(f"{name}={counts[name]}" for name in TABLES))
    if not run:
        print("next:")
        print(f"  cd {target}")
        print("  pip install -r requirements.txt")
        print("  python app.py")
        return target
    return subprocess.call(
        [sys.executable, "-c",
         f"import app; app.app.run(host={host!r}, port={int(port)})"],
        cwd=str(target),
    )
