"""HTTP client for the QANN job API (claim, state, finalize).

Only the standard library is used so the notebook needs no extra packages
before it can talk to the app.
"""

from __future__ import annotations

import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path


class JobClientError(RuntimeError):
    """The job API refused a request or could not be reached."""


class JobClient:
    def __init__(self, api_url, job_id, key, timeout=120):
        self.base = str(api_url).rstrip("/")
        self.job_id = int(job_id)
        self.key = str(key)
        self.timeout = timeout

    # ------------------------------------------------------------------ raw

    def _request(self, method, path, data=None, content_type=None, timeout=None):
        url = f"{self.base}/api/jobs/{self.job_id}{path}"
        headers = {
            "X-Qann-Key": self.key,
            "Accept": "application/json",
            # Cloudflare blocks the default Python-urllib user agent.
            "User-Agent": "qann-trainer/0.1.0",
        }
        if content_type:
            headers["Content-Type"] = content_type
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            body = exc.read()
            detail = ""
            try:
                detail = (json.loads(body.decode("utf-8")) or {}).get("error") or ""
            except (ValueError, UnicodeDecodeError):
                detail = body[:200].decode("utf-8", "replace")
            raise JobClientError(f"{method} {path} failed: HTTP {exc.code} {detail}".strip())
        except urllib.error.URLError as exc:
            raise JobClientError(f"Cannot reach {url}: {exc.reason}")

    def _json(self, method, path, payload=None, timeout=None):
        body = None
        content_type = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            content_type = "application/json"
        status, raw = self._request(method, path, data=body, content_type=content_type,
                                    timeout=timeout)
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise JobClientError(f"{method} {path} returned no JSON: {exc}")

    # ----------------------------------------------------------------- calls

    def claim(self):
        return self._json("POST", "/claim", timeout=60)

    def download_bundle(self, dest_path):
        url = f"{self.base}/api/jobs/{self.job_id}/bundle"
        request = urllib.request.Request(
            url,
            headers={"X-Qann-Key": self.key, "User-Agent": "qann-trainer/0.1.0"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                with open(dest_path, "wb") as out:
                    shutil.copyfileobj(response, out)
        except urllib.error.HTTPError as exc:
            body = exc.read()
            detail = ""
            try:
                detail = (json.loads(body.decode("utf-8")) or {}).get("error") or ""
            except (ValueError, UnicodeDecodeError):
                detail = body[:200].decode("utf-8", "replace")
            raise JobClientError(f"bundle failed: HTTP {exc.code} {detail}".strip())
        except urllib.error.URLError as exc:
            raise JobClientError(f"Cannot reach {url}: {exc.reason}")
        return Path(dest_path)

    def post_state(self, state, results=None, events=()):
        payload = {"state": state or {}, "results": results, "log": list(events or [])}
        return self._json("POST", "/state", payload, timeout=60)

    def finalize(self, status, results=None, message=None):
        payload = {"status": status, "results": results}
        if message:
            payload["message"] = str(message)
        return self._json("POST", "/finalize", payload, timeout=60)

    # ---------------------------------------------------- inference serving

    def next_inference(self):
        """Ask for the next inference request; returns {'ok', 'request'}."""
        return self._json("GET", "/infer/next", timeout=60)

    def inference_input(self, request_id):
        """Download the image bytes of one inference request."""
        _status, raw = self._request(
            "GET", f"/infer/{int(request_id)}/input", timeout=self.timeout
        )
        return raw

    def post_inference_result(self, request_id, ok, result=None, error=None):
        payload = {"ok": bool(ok), "result": result}
        if error:
            payload["error"] = str(error)
        return self._json(
            "POST", f"/infer/{int(request_id)}/result", payload, timeout=60
        )
