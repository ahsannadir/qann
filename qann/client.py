"""HTTP client for the QANN job API (standard library only)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

ENV_API = "QANN_API_URL"
ENV_JOB = "QANN_JOB_ID"
ENV_KEY = "QANN_JOB_KEY"


class QannError(RuntimeError):
    """The QANN site refused a request or could not be reached."""


def resolve(api="", job="", key=""):
    """Fill api/job/key from the arguments, then from QANN_* environment vars."""
    api = str(api or os.environ.get(ENV_API, "")).strip().rstrip("/")
    job = str(job or os.environ.get(ENV_JOB, "")).strip()
    key = str(key or os.environ.get(ENV_KEY, "")).strip()
    missing = [name for name, value in (("api", api), ("job", job), ("key", key)) if not value]
    if missing:
        raise QannError(
            "missing " + ", ".join(missing)
            + " — pass them, or set QANN_API_URL, QANN_JOB_ID and QANN_JOB_KEY"
        )
    try:
        job = int(job)
    except ValueError:
        raise QannError(f"job id must be a number, got {job!r}")
    return api, job, key


class Client:
    def __init__(self, api, job, key, timeout=120):
        self.base = str(api).rstrip("/")
        self.job = int(job)
        self.key = str(key)
        self.timeout = timeout

    def _get(self, suffix, timeout=None):
        url = f"{self.base}/api/jobs/{self.job}{suffix}"
        request = urllib.request.Request(
            url,
            headers={
                "X-Qann-Key": self.key,
                "Accept": "*/*",
                # Cloudflare blocks the default Python-urllib user agent.
                "User-Agent": "qann/0.1.0",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            body = exc.read()
            detail = ""
            try:
                detail = (json.loads(body.decode("utf-8")) or {}).get("error") or ""
            except (ValueError, UnicodeDecodeError):
                detail = body[:200].decode("utf-8", "replace")
            raise QannError(f"GET {url} failed: HTTP {exc.code} {detail}".strip())
        except urllib.error.URLError as exc:
            raise QannError(f"Cannot reach {url}: {exc.reason}")

    def code_zip(self):
        """Trainer source for this job."""
        return self._get("/code", timeout=120)

    def app_zip(self):
        """app.py, its modules and a snapshot of all data."""
        return self._get("/app", timeout=900)
