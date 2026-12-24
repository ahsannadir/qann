"""QANN detection inference — run a fine-tuned YOLO26 checkpoint on one image.

Boxes are returned in original-image pixels so the browser can draw them over
the preview without knowing the letterbox geometry. Ground truth is optionally
returned for the "try a test image" path, which reads the frozen version's
label file next to the sampled image.
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:  # pragma: no cover - depends on the environment
    Image = None

MAX_PIXELS = 40_000_000
MAX_BOXES = 100
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class DetectionError(RuntimeError):
    """A checkpoint or an image could not be used — the message is shown to the user."""


def _load(path):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise DetectionError(
            "Ultralytics is not installed in this environment, so detection inference "
            "cannot run. Install it with `pip install ultralytics torchvision`."
        )
    try:
        return YOLO(str(path))
    except Exception as exc:  # noqa: BLE001 - corrupt or foreign checkpoint
        raise DetectionError(f"This checkpoint could not be loaded ({exc.__class__.__name__}).")


def _settings(model, spec=None):
    ckpt = getattr(model, "ckpt", None) or {}
    args = ckpt.get("train_args") if isinstance(ckpt, dict) else {}
    args = args if isinstance(args, dict) else {}
    imgsz = args.get("imgsz") or (spec or {}).get("input", {}).get("imgsz") or 640
    if isinstance(imgsz, (list, tuple)):
        imgsz = imgsz[0]
    return {
        "imgsz": int(imgsz),
        "conf": float(args.get("conf") or (spec or {}).get("training", {}).get("conf") or 0.25),
        "iou": float(args.get("iou") or (spec or {}).get("training", {}).get("iou") or 0.7),
    }


def describe(path, spec=None):
    """What the page shows before an image is chosen."""
    model = _load(path)
    names = model.names or {}
    if isinstance(names, dict):
        classes = [str(names[index]) for index in sorted(names)]
    else:
        classes = [str(name) for name in names]
    settings = _settings(model, spec)
    return {
        "classes": classes,
        "width": settings["imgsz"],
        "height": settings["imgsz"],
        "channels": 3,
        "normalize": "letterbox",
        "conf": settings["conf"],
        "iou": settings["iou"],
        "epoch": 0,
        "run_id": 0,
        "embedded_pipeline": True,
        "detection": True,
    }


def predict(checkpoint_path, blob, spec=None):
    if Image is None:
        raise DetectionError("Pillow is not installed, so the image cannot be decoded.")
    if not blob:
        raise DetectionError("Choose an image file to run detection on.")
    try:
        with Image.open(io.BytesIO(blob)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise DetectionError("That image is too large — resize it below 40 megapixels.")
            width, height = image.width, image.height
            pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except DetectionError:
        raise
    except Exception:
        raise DetectionError("That file could not be read as an image (PNG, JPG, WebP or BMP).")

    model = _load(checkpoint_path)
    settings = _settings(model, spec)
    try:
        results = model.predict(
            source=np.ascontiguousarray(pixels),
            imgsz=settings["imgsz"],
            conf=settings["conf"],
            iou=settings["iou"],
            device="cpu",
            verbose=False,
        )
    except Exception as exc:  # noqa: BLE001 - checkpoint/runtime drift
        raise DetectionError(f"The checkpoint could not score this image ({exc.__class__.__name__}).")

    boxes = []
    if results:
        result = results[0]
        names = getattr(result, "names", {}) or {}
        raw = getattr(result, "boxes", None)
        if raw is not None:
            coordinates = raw.xyxy.tolist()
            confidences = raw.conf.tolist()
            classes = raw.cls.tolist()
            for (x1, y1, x2, y2), confidence, class_id in zip(coordinates, confidences, classes):
                index = int(class_id)
                name = names.get(index, f"class_{index}") if isinstance(names, dict) else str(index)
                boxes.append({
                    "x1": round(float(x1), 2),
                    "y1": round(float(y1), 2),
                    "x2": round(float(x2), 2),
                    "y2": round(float(y2), 2),
                    "class_id": index,
                    "label": str(name),
                    "confidence": round(float(confidence), 4),
                })
    boxes.sort(key=lambda box: box["confidence"], reverse=True)
    boxes = boxes[:MAX_BOXES]
    return {
        "detection": True,
        "boxes": boxes,
        "count": len(boxes),
        "width": width,
        "height": height,
        "imgsz": settings["imgsz"],
        "conf": settings["conf"],
        "iou": settings["iou"],
    }


def sample_image(version_root: Path, seed=None):
    """A test/val image from the frozen version plus its ground-truth boxes."""
    root = Path(version_root)
    for split in ("test", "val", "train"):
        folder = root / "images" / split
        if not folder.is_dir():
            continue
        images = sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTS)
        if not images:
            continue
        picked = random.Random(seed).choice(images)
        try:
            blob = picked.read_bytes()
        except OSError:
            continue
        mime = "image/jpeg" if picked.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        labels = []
        label_path = root / "labels" / split / (picked.stem + ".txt")
        if label_path.exists():
            from ..datasets import _yaml_names
            yaml_path = root / "data.yaml"
            names = []
            if yaml_path.exists():
                names, _ = _yaml_names(yaml_path.read_text(encoding="utf-8", errors="replace"))
            try:
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    fields = line.split()
                    if len(fields) < 5:
                        continue
                    index = int(float(fields[0]))
                    values = [float(value) for value in fields[1:5]]
                    labels.append({
                        "label": names[index] if index < len(names) else f"class_{index}",
                        "cx": values[0], "cy": values[1], "w": values[2], "h": values[3],
                    })
            except Exception:
                labels = []
        return {
            "blob": blob, "label": f"{len(labels)} object{'s' if len(labels) != 1 else ''}",
            "mime": mime, "member": str(picked), "ground_truth": labels,
            "width": None, "height": None,
        }
    raise DetectionError("This frozen version has no images to sample.")
