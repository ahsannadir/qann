"""QANN training core — runs one training job on any machine with a GPU or CPU.

The hosted app creates a job and shows a snippet for the ``qann`` library
(``qann.train(...)``). The library downloads this trainer source from the
site and calls :func:`qann_core.train.run_job`. The trainers themselves are
the same modules the local app uses: ``qann_app/engines/training.py`` (image
classification), ``qann_app/engines/text_training.py`` (text classification)
and ``qann_app/engines/detection_training.py`` (YOLO26 detection), so a run
trained on another machine gives the same
checkpoint format as a local CPU run.
"""

__all__ = ["api_client", "train"]
