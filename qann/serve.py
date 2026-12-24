"""Keep serving inference requests for one finished QANN job."""

from __future__ import annotations

import sys
from pathlib import Path

from .client import Client, QannError, resolve
from .train import _runtime_dir


def serve(api="", job="", key="", workdir="qann_job", poll=1.0):
    """Answer the site's inference requests until this cell is stopped.

    Run it in the same runtime and workdir that ran ``qann.train``, because the
    checkpoint stays on that machine. ``api``, ``job`` and ``key`` fall back to
    QANN_API_URL, QANN_JOB_ID and QANN_JOB_KEY.
    """
    api, job, key = resolve(api, job, key)
    client = Client(api, job, key)
    print(f"qann: downloading inference core from {api} ...", flush=True)
    runtime = _runtime_dir(client.code_zip())
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))

    from qann_core.api_client import JobClient, JobClientError
    from qann_core.infer import serve as serve_job

    try:
        serve_job(JobClient(api, job, key), Path(workdir), poll_interval=poll)
    except KeyboardInterrupt:
        print("\nqann: inference serving stopped.", flush=True)
    except JobClientError as exc:
        raise QannError(str(exc))
