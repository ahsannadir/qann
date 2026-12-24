"""QANN client library.

Install it from your QANN site:  pip install "https://<site>/qann.zip"

Use it from Python, a notebook or the terminal:

    import qann
    qann.train(api="https://<site>", job=1, key="...")
    qann.serve(api="https://<site>", job=1, key="...")

``qann.train`` claims a queued run, downloads its dataset and trainer, trains
on CPU or GPU, and sends the metrics back (the checkpoint stays local).
``qann.serve`` keeps the cell running and answers inference requests from the
site with that local checkpoint.
``qann.app`` downloads app.py, the
modules it needs and all your data, so you can run QANN on your own machine.
"""

from .client import QannError
from .local import app
from .serve import serve
from .train import train

__all__ = ["app", "serve", "train", "QannError"]
__version__ = "0.1.0"
