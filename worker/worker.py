"""Cloudflare Python Worker entry for QANN.

Deploy with the Cloudflare CLI (`cf`); see cloudflare.config.ts. The Worker
runs the same Flask app as the local build, with:

  QANN_STORAGE=cloud        -> D1 metadata + R2 files (see cloud.py)
  QANN_TRAIN_BACKEND=colab  -> "start training" creates a job for the `qann`
                               library to run; training never runs inside the
                               Worker.

Bindings declared in cloudflare.config.ts:
  env.DB      D1 database (schema.sql)
  env.FILES   R2 bucket for uploads, versions and run checkpoints
  env.SESSION_SECRET
"""

from __future__ import annotations

import os

os.environ.setdefault("QANN_TRAIN_BACKEND", "colab")
os.environ.setdefault("QANN_STORAGE", "cloud")

from workers import wsgi  # noqa: E402

import app as qann  # noqa: E402

# Flask's `app` is a WSGI callable; entrypoint() adapts it to the Workers fetch API.
Default = wsgi.entrypoint(qann.app)
