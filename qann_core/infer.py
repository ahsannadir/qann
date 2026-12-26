"""Serve inference requests for one finished QANN run while a cell stays alive.

Usage (in the same runtime and workdir that ran ``qann.train``):

    python -m qann_core.infer --api https://app.example.com --job 4 --key <key>

The web page queues each uploaded image or text as a request. This loop asks
the site for the next request, scores it with the local checkpoint, and posts
the result back. The checkpoint never leaves this machine.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qann_core.api_client import JobClient, JobClientError  # noqa: E402

PREDICTOR_ERRORS = ("InferenceError", "TextInferenceError", "DetectionError",
                    "GanInferenceError")


def _predict(client, request, runs_dir):
    run_id = int(request["run_id"])
    engine = request.get("engine") or "cnn"
    kind = request.get("kind") or "image"
    checkpoint = Path(runs_dir) / str(run_id) / "model.pt"
    if not checkpoint.is_file():
        raise RuntimeError(
            f"No checkpoint at {checkpoint}. Run qann.train in this same Colab "
            "session and workdir before qann.serve."
        )
    if engine == "gan":
        from qann_app.engines import gan_inference as qgi

        params = {}
        try:
            params = json.loads(request.get("text") or "{}")
        except ValueError:
            params = {}
        if not isinstance(params, dict):
            params = {}
        return qgi.generate(checkpoint, count=params.get("count", 8),
                            seed=params.get("seed"))
    if kind == "text" or engine == "text":
        from qann_app.engines import text_inference as qti

        return qti.predict(checkpoint, request.get("text") or "")
    blob = client.inference_input(int(request["id"]))
    if not blob:
        raise RuntimeError("The input image was empty or missing.")
    if engine == "yolo":
        from qann_app.engines import detection_inference as qdi

        return qdi.predict(checkpoint, blob, request.get("detection") or {})
    from qann_app.engines import inference as qi

    return qi.predict(checkpoint, blob, request.get("pipeline") or {})


def _error_message(exc):
    if exc.__class__.__name__ in PREDICTOR_ERRORS:
        return str(exc)
    return f"{exc.__class__.__name__}: {exc}"


def serve(client: JobClient, workdir: Path, poll_interval: float = 1.0):
    """Answer inference requests for this job until the cell is stopped."""
    workdir = Path(workdir)
    runs_dir = workdir / "data" / "runs"
    print(
        "qann: serving inference — keep this cell running; "
        "stop the cell to end serving.",
        flush=True,
    )
    while True:
        response = client.next_inference()
        request = response.get("request")
        if not request:
            time.sleep(max(0.2, float(poll_interval)))
            continue
        request_id = int(request["id"])
        try:
            result = _predict(client, request, runs_dir)
        except Exception as exc:  # noqa: BLE001 - report the failure to the page
            message = _error_message(exc)
            print(f"request {request_id} failed: {message}", flush=True)
            try:
                client.post_inference_result(request_id, False, error=message)
            except JobClientError as post_exc:
                print(f"could not post the error: {post_exc}", flush=True)
        else:
            try:
                client.post_inference_result(request_id, True, result=result)
            except JobClientError as post_exc:
                print(f"could not post the prediction: {post_exc}", flush=True)
            else:
                print(f"request {request_id} answered", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serve QANN inference requests")
    parser.add_argument("--api", default=os.environ.get("QANN_API_URL", ""),
                        help="Base URL of the QANN app")
    parser.add_argument("--job", default=os.environ.get("QANN_JOB_ID", ""),
                        help="Job id shown by the app")
    parser.add_argument("--key", default=os.environ.get("QANN_JOB_KEY", ""),
                        help="Job key (or set QANN_JOB_KEY)")
    parser.add_argument("--workdir", default="qann_job",
                        help="Folder that holds the trained checkpoint")
    parser.add_argument("--poll", type=float, default=1.0,
                        help="Seconds between requests for new work")
    args = parser.parse_args(argv)

    missing = [name for name, value in (("--api", args.api), ("--job", args.job),
                                        ("--key", args.key)) if not value]
    if missing:
        parser.error("missing " + ", ".join(missing))

    client = JobClient(args.api, args.job, args.key)
    try:
        serve(client, Path(args.workdir), poll_interval=args.poll)
    except KeyboardInterrupt:
        print("\nqann: inference serving stopped.", flush=True)
        return 0
    except JobClientError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
