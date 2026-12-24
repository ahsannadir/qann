"""Run one queued QANN training job on this machine."""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from .client import Client, QannError, resolve


def _cache_root():
    base = os.environ.get("QANN_CACHE") or os.path.join(Path.home(), ".cache", "qann")
    path = Path(base)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_extract(archive, dest):
    dest = Path(dest).resolve()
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
            shutil.copyfileobj(src, dst)


def _runtime_dir(payload):
    """Unpack the trainer source once per version and return its folder."""
    digest = hashlib.sha256(payload).hexdigest()[:12]
    target = _cache_root() / f"runtime-{digest}"
    if (target / "qann_core" / "train.py").is_file():
        return target
    temp = Path(tempfile.mkdtemp(prefix="runtime-", dir=_cache_root()))
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        _safe_extract(archive, temp)
    try:
        temp.replace(target)
    except OSError:  # another process unpacked it first
        shutil.rmtree(temp, ignore_errors=True)
    return target


def train(api="", job="", key="", workdir="qann_job", poll=2.0):
    """Claim a queued job, train it here and send the metrics back. The
    checkpoint stays on this machine.

    ``api``, ``job`` and ``key`` fall back to QANN_API_URL, QANN_JOB_ID and
    QANN_JOB_KEY. Returns the final status: "completed" or "failed".
    """
    api, job, key = resolve(api, job, key)
    client = Client(api, job, key)
    print(f"qann: downloading trainer from {api} ...", flush=True)
    runtime = _runtime_dir(client.code_zip())
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))

    from qann_core.api_client import JobClient, JobClientError
    from qann_core.train import run_job

    try:
        status = run_job(JobClient(api, job, key), Path(workdir), poll_interval=poll)
    except JobClientError as exc:
        raise QannError(str(exc))
    if status != "completed":
        req = runtime / "requirements-colab.txt"
        print(f"qann: install missing packages with: pip install -r {req}", flush=True)
    return status
