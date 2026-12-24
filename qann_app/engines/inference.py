"""QANN inference — score one image with a finished run's checkpoint.

A checkpoint carries everything inference needs, so nothing here reads the
database or rebuilds the dataset: the compiled spec, the class order the head
was trained on, the loss its trailing activation was folded into, and the
preprocessing contract (resize, normalization, per-channel statistics).
"""

from __future__ import annotations

import io
import random
import zipfile
from pathlib import Path

import numpy as np

from . import training as qt

try:
    import torch
    from PIL import Image
except ImportError:  # pragma: no cover - depends on the environment
    torch = None
    Image = None

IMAGE_MODES = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}
MAX_PIXELS = 40_000_000  # decompression-bomb guard for a single uploaded image
TOP_K = 8


class InferenceError(RuntimeError):
    """A checkpoint or an image could not be used — the message is shown to the user."""


# ------------------------------------------------------------------ checkpoint

def load_checkpoint(path):
    if torch is None:
        raise InferenceError(
            "PyTorch is not installed in this environment, so inference cannot run. "
            "Install it with `pip install torch`."
        )
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise InferenceError(
            "This run has no saved checkpoint — training must finish before it can predict."
        )
    except Exception as exc:  # noqa: BLE001 - corrupt or foreign file
        raise InferenceError(f"The checkpoint could not be read ({exc.__class__.__name__}).")
    if not isinstance(payload, dict) or "state_dict" not in payload or "spec" not in payload:
        raise InferenceError("That file is not a QANN checkpoint.")
    if not payload.get("classes"):
        raise InferenceError("The checkpoint does not carry its class order.")
    return payload


def pipeline_of(payload, fallback=None):
    """The resize/normalization contract recorded when the run started.

    Checkpoints saved before the contract was embedded fall back to the
    dataset's processed pipeline, then to the spec's input shape.
    """
    spec = payload.get("spec") or {}
    source = spec.get("input") or {}
    pre = payload.get("preprocess") or {}
    fb = fallback or {}
    return {
        "width": int(pre.get("width") or fb.get("width") or source.get("width") or 28),
        "height": int(pre.get("height") or fb.get("height") or source.get("height") or 28),
        "channels": int(pre.get("channels") or source.get("channels") or 3),
        "normalize": pre.get("normalize") or fb.get("normalize") or "minmax",
        "mean": np.asarray(pre.get("mean") or fb.get("mean") or [], dtype=np.float32),
        "std": np.asarray(pre.get("std") or fb.get("std") or [], dtype=np.float32),
    }


def describe(path, fallback=None):
    """What the page shows before an image is chosen."""
    payload = load_checkpoint(path)
    pre = pipeline_of(payload, fallback)
    classes = [str(name) for name in payload["classes"]]
    return {
        "classes": classes,
        "width": pre["width"],
        "height": pre["height"],
        "channels": pre["channels"],
        "normalize": pre["normalize"],
        "epoch": int(payload.get("epoch") or 0),
        "run_id": int(payload.get("run_id") or 0),
        "embedded_pipeline": bool(payload.get("preprocess")),
    }


# --------------------------------------------------------------------- scoring

def prepare_image(blob, pre):
    """Decode an upload with the run's own pipeline and return a C×H×W tensor array."""
    if not blob:
        raise InferenceError("Choose an image file to classify.")
    try:
        with Image.open(io.BytesIO(blob)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise InferenceError("That image is too large to score — resize it below 40 megapixels.")
            mode = IMAGE_MODES.get(pre["channels"], "RGB")
            image = image.convert(mode).resize(
                (pre["width"], pre["height"]), Image.BILINEAR
            )
            pixels = np.asarray(image, dtype=np.uint8)
    except InferenceError:
        raise
    except Exception:
        raise InferenceError("That file could not be read as an image (PNG, JPG, WebP or BMP).")

    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    values = np.asarray(pixels, dtype=np.float32) / 255.0
    if pre["normalize"] == "standard" and pre["mean"].size:
        std = np.where(pre["std"] > 1e-6, pre["std"], 1.0)
        values = (values - pre["mean"].reshape(1, 1, -1)) / std.reshape(1, 1, -1)
    return np.ascontiguousarray(np.transpose(values, (2, 0, 1)), dtype=np.float32)


def predict(checkpoint_path, blob, fallback=None):
    """Score one image; returns the ranked class probabilities plus context."""
    payload = load_checkpoint(checkpoint_path)
    spec = payload["spec"]
    classes = [str(name) for name in payload["classes"]]
    pre = pipeline_of(payload, fallback)
    loss_name = payload.get("loss") or "cross_entropy"

    try:
        model, folded, trailing_softmax = qt.build_network(spec, loss_name)
        model.load_state_dict(payload["state_dict"])
    except Exception as exc:  # noqa: BLE001 - checkpoint/spec drift
        raise InferenceError(
            f"The checkpoint does not match its architecture ({exc.__class__.__name__})."
        )
    model.eval()

    prepared = prepare_image(blob, pre)
    with torch.no_grad():
        logits = model(torch.from_numpy(prepared[None]))
        if folded or not trailing_softmax:
            probabilities = torch.softmax(logits, dim=1)
        else:
            probabilities = logits  # the head already ends in Softmax

    values = [float(value) for value in probabilities[0].tolist()]
    if len(values) != len(classes):
        raise InferenceError("The checkpoint's class order does not match its output size.")

    ranked = sorted(range(len(classes)), key=lambda index: values[index], reverse=True)
    top = [
        {"label": classes[index], "index": index, "probability": round(values[index], 6)}
        for index in ranked[:min(TOP_K, len(classes))]
    ]
    return {
        "prediction": top[0],
        "top": top,
        "classes": len(classes),
        "preprocess": {
            "width": pre["width"],
            "height": pre["height"],
            "channels": pre["channels"],
            "normalize": pre["normalize"],
        },
    }


# ---------------------------------------------------------------------- sample

def sample_image(upload_path, seed=None):
    """One archive image from the test split, with its folder label, for a demo run."""
    path = Path(upload_path)
    if not path.exists():
        raise InferenceError("The dataset's uploaded archive is missing on disk.")
    entries = qt._scan_entries(path)
    pool = entries["test"] or entries["val"] or entries["train"]
    if not pool:
        raise InferenceError("This dataset archive has no images to sample.")
    member, label = random.Random(seed).choice(pool)
    try:
        with zipfile.ZipFile(path) as archive:
            blob = archive.read(member)
    except (KeyError, zipfile.BadZipFile):
        raise InferenceError("The sampled image could not be read from the archive.")

    mime = "image/png"
    try:
        with Image.open(io.BytesIO(blob)) as image:
            fmt = (image.format or "").upper()
        mime = {"PNG": "image/png", "JPEG": "image/jpeg", "JPG": "image/jpeg",
                "WEBP": "image/webp", "BMP": "image/bmp"}.get(fmt, "image/png")
    except Exception:
        pass
    return {"blob": blob, "label": str(label), "mime": mime, "member": member}
