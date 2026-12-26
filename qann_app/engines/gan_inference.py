"""QANN GAN inference — generate a grid of new images from a finished run.

A checkpoint carries the generator weights, the compiled spec and the image
contract (size, channels, latent dimension), so nothing here reads the database
or rebuilds the dataset.
"""

from __future__ import annotations

import base64
import io
import random
from pathlib import Path

from . import gan_training as qgt

try:
    import torch
    from PIL import Image
except ImportError:  # pragma: no cover - depends on the environment
    torch = None
    Image = None

MAX_COUNT = 16
GRID_COLUMNS = 4


class GanInferenceError(RuntimeError):
    """A checkpoint could not be sampled — the message is shown to the user."""


def load_checkpoint(path):
    if torch is None:
        raise GanInferenceError(
            "PyTorch is not installed in this environment, so the GAN cannot generate. "
            "Install it with `pip install torch`."
        )
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise GanInferenceError(
            "This run has no saved checkpoint — training must finish before it can generate."
        )
    except Exception as exc:  # noqa: BLE001 - corrupt or foreign file
        raise GanInferenceError(
            f"The checkpoint could not be read ({exc.__class__.__name__}).")
    if not isinstance(payload, dict) or "state_dict_generator" not in payload \
            or "spec" not in payload:
        raise GanInferenceError("That file is not a QANN GAN checkpoint.")
    return payload


def describe(path):
    """What the page shows before an image is generated."""
    payload = load_checkpoint(path)
    spec = payload["spec"]
    pre = payload.get("preprocess") or {}
    source = spec.get("input") or {}
    return {
        "classes": [],
        "width": int(pre.get("width") or source.get("width") or 64),
        "height": int(pre.get("height") or source.get("height") or 64),
        "channels": int(pre.get("channels") or source.get("channels") or 3),
        "latent_dim": int(payload.get("latent_dim")
                          or (spec.get("gan") or {}).get("latent_dim") or 100),
        "epoch": int(payload.get("epoch") or 0),
        "run_id": int(payload.get("run_id") or 0),
        "architecture": "gan",
        "architecture_label": "GAN",
        "embedded_pipeline": bool(payload.get("preprocess")),
    }


def generate(checkpoint_path, count=8, seed=None):
    """Sample a grid of new images from the generator; returns a PNG data URL."""
    payload = load_checkpoint(checkpoint_path)
    spec = payload["spec"]
    try:
        count = max(1, min(MAX_COUNT, int(count)))
    except (TypeError, ValueError):
        count = 8
    if seed is not None:
        try:
            seed = int(seed) % 2_147_483_647
        except (TypeError, ValueError):
            raise GanInferenceError("Seed must be a whole number.")
    else:
        seed = random.randrange(0, 1_000_000)

    try:
        generator = qgt.build_generator(spec)
        generator.load_state_dict(payload["state_dict_generator"])
    except Exception as exc:  # noqa: BLE001 - checkpoint/spec drift
        raise GanInferenceError(
            f"The checkpoint does not match its architecture ({exc.__class__.__name__}).")
    generator.eval()

    latent = int(payload.get("latent_dim")
                 or (spec.get("gan") or {}).get("latent_dim") or 100)
    torch.manual_seed(seed)
    with torch.no_grad():
        noise = torch.randn(count, latent)
        outputs = generator(noise).clamp(-1.0, 1.0)
        images = ((outputs + 1.0) * 127.5).round().to(torch.uint8).cpu().numpy()

    width = int(images.shape[3])
    height = int(images.shape[2])
    channels = int(images.shape[1])
    columns = min(GRID_COLUMNS, count)
    rows = (count + columns - 1) // columns
    mode = "L" if channels == 1 else "RGB"
    gap = 2
    grid = Image.new(mode, (columns * width + (columns - 1) * gap,
                            rows * height + (rows - 1) * gap))
    for index in range(count):
        array = images[index, 0] if channels == 1 else images[index].transpose(1, 2, 0)
        tile = Image.fromarray(array, mode=mode)
        row, column = divmod(index, columns)
        grid.paste(tile, (column * (width + gap), row * (height + gap)))

    buffer = io.BytesIO()
    grid.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "grid": f"data:image/png;base64,{encoded}",
        "count": count,
        "seed": seed,
        "width": width,
        "height": height,
        "channels": channels,
        "latent_dim": latent,
        "columns": columns,
        "rows": rows,
    }
