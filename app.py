"""QANN — Flask app: landing, dashboard, task-typed projects, dataset versions.

Workflow: create a project with a task → upload a dataset into it → freeze a
preprocessing version of that dataset → build a model on the version → train,
evaluate and test. Models and runs point at the frozen version, so later
preprocessing changes never rewrite what an earlier run learned from.
"""

import base64
import hashlib
import hmac
import io
import json
import os
import random
import secrets
import subprocess
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

from flask import (Flask, Response, flash, g, jsonify, redirect, render_template, request,
                   session, url_for)

from qann_app import accounts as qa
from qann_app import datasets as qd
from qann_app.specs import detection_spec as qy
from qann_app.specs import gan_spec as qg
from qann_app.specs import model_spec as qm
from qann_app.specs import text_spec as qx
from qann_app.storage import cloud
from qann_app.storage import db as qdb

# Training (torch), inference and text_training are imported only in local mode:
# the Worker has no torch, NumPy or Pillow, and training runs on Colab instead.


def _load_dotenv(path):
    """Local runs read KEY=VALUE pairs from .env; real env vars win."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


if not cloud.ACTIVE:
    _load_dotenv(Path(__file__).resolve().parent / ".env")

app = Flask(__name__, static_folder=("static" if not cloud.ACTIVE else None))
# A Worker may not draw randomness while starting, so cloud mode takes the key
# from the SESSION_SECRET binding on the first request instead.
app.secret_key = (os.environ.get("SESSION_SECRET")
                  or (None if cloud.ACTIVE else "qann-local-dev-secret"))

if cloud.ACTIVE:
    import mimetypes

    import qann_assets
    from jinja2 import DictLoader

    app.jinja_loader = DictLoader(qann_assets.TEMPLATES)

    def _cloud_static(filename):
        data = qann_assets.STATIC.get(filename)
        if data is None:
            return ("Not found", 404)
        mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        return Response(data, mimetype=mime)

    app.add_url_rule("/static/<path:filename>", "static", _cloud_static)

    DATA_DIR = cloud.CloudPath("data")
    UPLOAD_DIR = DATA_DIR / "uploads"
    PROCESSED_DIR = DATA_DIR / "processed"
    VERSIONS_DIR = PROCESSED_DIR / "versions"
    RUNS_DIR = DATA_DIR / "runs"
    INFER_DIR = DATA_DIR / "infer"
    DB_PATH = cloud.DB()

    @app.before_request
    def _cloud_boot():
        cloud.set_env(request.environ.get("workers.env"))
        host = (request.host or "").split(":")[0].lower()
        if not host.startswith(("localhost", "127.0.0.1")) and request.scheme != "https":
            return redirect(request.url.replace("http://", "https://", 1), code=308)
        app.config["SESSION_COOKIE_SECURE"] = request.scheme == "https"
        secret = cloud.env_text("SESSION_SECRET")
        if secret:
            app.secret_key = secret
        elif not app.secret_key:
            app.secret_key = secrets.token_hex(16)
        if not cloud.BOOTED:
            qdb.init_db(DB_PATH)
            cloud.BOOTED = True
else:
    DATA_DIR = Path(app.root_path) / "data"
    UPLOAD_DIR = DATA_DIR / "uploads"
    PROCESSED_DIR = DATA_DIR / "processed"
    VERSIONS_DIR = PROCESSED_DIR / "versions"
    RUNS_DIR = DATA_DIR / "runs"
    INFER_DIR = DATA_DIR / "infer"
    DB_PATH = DATA_DIR / "qann.db"
    for d in (UPLOAD_DIR, VERSIONS_DIR, RUNS_DIR, INFER_DIR):
        d.mkdir(parents=True, exist_ok=True)
    qdb.init_db(DB_PATH)

app.config["MAX_CONTENT_LENGTH"] = qd.CAP

# Training backend: "local" trains in this process on the CPU (or a local GPU);
# "colab" (the hosted Worker) creates a job for the `qann` library to run.
TRAIN_BACKEND = os.environ.get("QANN_TRAIN_BACKEND", "local").strip().lower()
JOB_LEASE_SECONDS = 600
JOB_TTL_HOURS = 24
MAX_TEXT_CHARS = 20_000

# Google sign-in credentials: local runs read the environment (.env), the
# hosted Worker reads bindings from cloudflare.config.ts.
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


def _setting(name):
    if cloud.ACTIVE:
        return (cloud.env_text(name) or "").strip()
    return (os.environ.get(name) or "").strip()


def google_configured():
    return bool(_setting("GOOGLE_CLIENT_ID") and _setting("GOOGLE_CLIENT_SECRET"))

# A project task fixes the data contract: accepted files, preprocessing options,
# model families and the meaning of a class. Modality is derived, never stored.
TASKS = {
    "image_classification": {
        "id": "image_classification",
        "label": "Image classification",
        "modality": "image",
        "engine": "cnn",
        "tag": "Image",
        "exts": {".zip"},
        "blurb": "Assign one label to each image. Upload a ZIP of split class folders.",
        "contract": "ZIP · train/<class>/image.png · test/ and val/ optional",
        "available": True,
    },
    "image_generation": {
        "id": "image_generation",
        "label": "Image generation",
        "modality": "image",
        "engine": "gan",
        "tag": "Generate",
        "exts": {".zip"},
        "blurb": "Generate new images from a collection of examples. Upload a ZIP of images.",
        "contract": "ZIP · images anywhere in the archive · PNG, JPG, BMP or WebP",
        "available": True,
    },
    "object_detection": {
        "id": "object_detection",
        "label": "Object detection",
        "modality": "image",
        "engine": "yolo",
        "tag": "Detect",
        "exts": {".zip"},
        "blurb": "Draw a box around every object. Upload a YOLO-format ZIP of images and labels.",
        "contract": "ZIP · images/train + labels/train · data.yaml optional · YOLO26",
        "available": True,
    },
    "text_classification": {
        "id": "text_classification",
        "label": "Text classification",
        "modality": "text",
        "engine": "text",
        "tag": "Text",
        "exts": {".txt", ".csv", ".tsv", ".zip"},
        "blurb": "Assign one label to a document or a row. Upload a labelled CSV, TSV, text corpus or folder ZIP.",
        "contract": "CSV, TSV, TXT (label<TAB>text) or ZIP of train/<class>/*.txt",
        "available": True,
    },
}

# A project commits to the model it will train, because the model fixes the
# dataset layout the upload must match. These are the Model Studio presets and
# the YOLO26 sizes, kept as plain metadata for the create-project popup.
IMAGE_MODEL_CHOICES = (
    {"id": "cnn", "name": "Custom CNN", "tag": "CNN",
     "note": "Start blank — your own layers set the input.",
     "input": "Input resolution and channels are chosen at preprocessing."},
    {"id": "mlp", "name": "MLP", "tag": "MLP",
     "note": "Fully connected baseline on flattened pixels (28×28×1).",
     "input": "Expects 28×28 single-channel images; preprocessing resizes them."},
    {"id": "mobilenetv2", "name": "MobileNetV2", "tag": "MobileNet",
     "note": "Depthwise-separable blocks · 72.0% ImageNet top-1.",
     "input": "Expects 224×224 RGB images; preprocessing resizes them."},
    {"id": "resnet18", "name": "ResNet-18", "tag": "ResNet",
     "note": "18-layer residual network · 69.8% ImageNet top-1.",
     "input": "Expects 224×224 RGB images; preprocessing resizes them."},
    {"id": "resnet34", "name": "ResNet-34", "tag": "ResNet",
     "note": "34-layer residual network · 73.3% ImageNet top-1.",
     "input": "Expects 224×224 RGB images; preprocessing resizes them."},
    {"id": "resnet50", "name": "ResNet-50", "tag": "ResNet",
     "note": "Bottleneck residual network · 76.1% ImageNet top-1.",
     "input": "Expects 224×224 RGB images; preprocessing resizes them."},
    {"id": "densenet121", "name": "DenseNet-121", "tag": "DenseNet",
     "note": "Dense blocks with 32-channel growth · 74.4% ImageNet top-1.",
     "input": "Expects 224×224 RGB images; preprocessing resizes them."},
    {"id": "vgg16", "name": "VGG-16", "tag": "VGG",
     "note": "13-convolution D configuration · 71.6% ImageNet top-1.",
     "input": "Expects 224×224 RGB images; preprocessing resizes them."},
)

DETECTION_MODEL_CHOICES = tuple(
    {"id": entry["id"], "name": entry["name"], "tag": "YOLO26",
     "note": f"{entry['params_str']} params · {entry['map50_95']} mAP50-95 · {entry['note']}"}
    for entry in qy.YOLO_MODELS
)

TEXT_MODEL_CHOICES = tuple(
    {"id": entry["id"], "name": entry["name"], "tag": entry["family"],
     "note": entry["summary"], "input": entry["note"]}
    for entry in qx.ARCHITECTURES
)

GENERATION_MODEL_CHOICES = tuple(
    {"id": entry["id"], "name": entry["name"], "tag": entry["family"],
     "note": entry["summary"], "input": entry["note"]}
    for entry in qg.ARCHITECTURES
)

MODEL_CHOICES = {
    "image_classification": IMAGE_MODEL_CHOICES,
    "image_generation": GENERATION_MODEL_CHOICES,
    "object_detection": DETECTION_MODEL_CHOICES,
    "text_classification": TEXT_MODEL_CHOICES,
}

IMAGE_CHANNELS = {"L": 1, "LA": 2, "RGB": 3, "RGBA": 4}


def human_size(n):
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n} B"


def _stamp(value):
    return datetime.fromisoformat(value).strftime("%b %d, %H:%M")


def _task_meta(project):
    return TASKS.get(project["task"], TASKS["image_classification"])


def _model_choices(task_id):
    return MODEL_CHOICES.get(task_id, ())


def _project_model_choice(project):
    """The model the project committed to at creation, if any."""
    arch = (project.get("model_arch") or "").strip().lower()
    return next((choice for choice in _model_choices(project.get("task"))
                 if choice["id"] == arch), None)


def _upload_contract(task, model):
    """What the upload page promises and enforces for this model."""
    if task["engine"] == "gan":
        return {
            "model": model["name"] if model else "GAN",
            "accept": ".zip",
            "format": "ZIP · images anywhere in the archive · PNG, JPG, JPEG, BMP or WebP",
            "requirements": [
                "Every image in the ZIP feeds the GAN — folder names and labels are ignored.",
                "Supported formats: .png, .jpg, .jpeg, .bmp and .webp.",
                "At least 10 images are needed to freeze a version with splits.",
                "The frozen version fixes the square image size and channels used by "
                f"{model['name'] if model else 'GAN'}.",
            ],
        }
    if task["engine"] == "yolo":
        return {
            "model": model["name"] if model else "YOLO26",
            "accept": ".zip",
            "format": ("ZIP · images/train/ with labels/train/ · images/val/ and "
                       "labels/val/ optional · data.yaml optional"),
            "requirements": [
                "One label line per object: class cx cy w h, normalized 0–1.",
                "Images at any resolution — training resizes them to the model's image size.",
                "Class names come from data.yaml, or are inferred from the label ids.",
            ],
        }
    if task["engine"] == "text":
        model_name = model["name"] if model else "Text classifier"
        return {
            "model": model_name,
            "accept": ".csv,.tsv,.txt,.zip",
            "format": ("CSV/TSV with text and label columns · label<TAB>text .txt · "
                       "ZIP of train/<class>/*.txt"),
            "requirements": [
                "Every example carries a label and at least two distinct labels exist.",
                "CSV/TSV: a text column (text, sentence, review…) and a label column; "
                "an optional split column is used when freezing.",
                "Without a split column or test/val folders, freezing holds back a "
                "stratified 70/15/15 train/validation/test split.",
                "The frozen version fixes the class order, vocabulary and maximum length "
                f"used by {model_name}."
                + (" Fine-tuned BERT uses its own WordPiece tokenizer."
                   if model and model.get("id") == "bert" else ""),
            ],
        }
    if task["modality"] == "image":
        return {
            "model": model["name"] if model else "Image classifier",
            "accept": ".zip",
            "format": "ZIP · train/<class>/image.png · test/ and val/ optional",
            "requirements": [
                "Classes are the folder names directly inside each split.",
                "Every class needs images in train/; test/ and val/ are optional.",
                model["input"] if model else
                "Input resolution and channels are chosen at preprocessing.",
            ],
        }
    return {
        "model": None,
        "accept": ".txt,.csv,.tsv",
        "format": "UTF-8 .txt, .csv or .tsv",
        "requirements": [
            "Plain text with one example per line, or a CSV/TSV with a label column.",
        ],
    }


def _dataset_layout_error(task, model, raw_kind, kind, profile):
    """Why an uploaded file cannot feed the project's model, or None."""
    name = (model or {}).get("name") or task["label"]
    if task["engine"] == "gan":
        if kind == "image_generation" and profile:
            total = int(profile.get("total_images") or 0)
            if total < 10:
                return (f"{name} needs at least 10 images to build train, validation "
                        f"and test splits — this archive has {total}.")
            return None
        if raw_kind in ("image_archive", "image_train_test", "detection_yolo"):
            return (f"{name} needs image files inside the ZIP — no usable PNG, JPG, "
                    "BMP or WebP images were found in this archive.")
        return (f"{name} needs an image ZIP — pack your images into a .zip "
                "(any folder layout) and upload it again.")
    if task["engine"] == "text":
        if kind != "text" or not profile:
            if raw_kind in ("image_train_test", "image_archive", "detection_yolo"):
                return ("That ZIP is an image archive — this is a text classification "
                        "project. Upload a labelled CSV/TSV, a label<TAB>text .txt file, "
                        "or a ZIP of train/<class>/*.txt folders.")
            return (f"{name} needs text data: a labelled CSV/TSV, label<TAB>text .txt lines, "
                    "or a ZIP laid out as train/<class>/*.txt.")
        layout = profile.get("layout")
        if layout == "lines" and not profile.get("class_labels"):
            return ("That .txt file has no labels — QANN cannot train on unlabelled lines. "
                    "Upload label<TAB>text lines or a labelled CSV/TSV.")
        if layout == "csv" and not profile.get("text_column"):
            return ("No text column could be detected in that table. Name the text column "
                    "text, sentence, review, content or similar.")
        if layout == "csv" and not profile.get("label_column"):
            return (f"{name} needs a label column — add one named label, target, class, "
                    "category or sentiment.")
        if not profile.get("labelled") or int(profile.get("n_classes") or 0) < 2:
            return (f"Text classification needs at least two distinct labels so {name} has "
                    "something to separate.")
        if int(profile.get("rows") or 0) < 4:
            return ("Text classification needs at least four labelled examples across two "
                    "classes to freeze train, validation and test splits.")
        return None
    if task["engine"] == "yolo":
        if kind == "detection_yolo":
            counts = profile.get("counts") or {}
            labelled = profile.get("labelled") or {}
            if not int(counts.get("train") or 0):
                return (f"{name} needs training images inside images/train/ — "
                        "this archive has none.")
            if not int(labelled.get("train") or 0):
                if raw_kind == "image_train_test":
                    return ("That ZIP is laid out for image classification "
                            "(train/<class>/). "
                            f"{name} needs a YOLO archive: images/train/ paired with "
                            "labels/train/, plus images/val/ and labels/val/ when you "
                            "have them.")
                return (f"{name} needs a label file in labels/train/ for each "
                        "training image — no label files were found in this archive.")
            return None
        if raw_kind == "image_train_test":
            return ("That ZIP is laid out for image classification (train/<class>/). "
                    f"{name} needs a YOLO archive: images/train/ paired with "
                    "labels/train/, plus images/val/ and labels/val/ when you have them.")
        return (f"{name} needs a YOLO archive — images/train/ paired with "
                "labels/train/, and optionally a data.yaml. This file has no such layout.")

    if kind == "image_train_test":
        counts = profile.get("counts") or {}
        if not int(counts.get("train") or 0):
            return ("That ZIP's train/ folder holds no images inside class folders. "
                    f"{name} needs train/<class>/image.png.")
        if int(profile.get("n_classes") or 0) < 2:
            return ("Image classification needs at least two class folders inside train/ "
                    f"so {name} has something to separate.")
        return None
    if raw_kind == "detection_yolo" or kind == "detection_yolo":
        return ("That ZIP is a YOLO detection archive (images + labels). "
                f"{name} is a classifier — upload train/<class>/image.png folders instead.")
    if kind == "image_archive":
        return ("That ZIP has images but no split class folders. "
                f"{name} needs train/<class>/image.png; test/ and val/ are optional.")
    return (f"{name} needs an image classification ZIP — train/<class>/image.png "
            "with test/ and val/ folders optional.")


def _decorate_project(project):
    """Templates keep reading `project.modality`; it is derived from the task."""
    if project is None:
        return None
    project = dict(project)
    task = _task_meta(project)
    project["modality"] = task["modality"]
    project["engine"] = task["engine"]
    project["task_label"] = task["label"]
    project["task_note"] = task["contract"]
    project["model_arch"] = (project.get("model_arch") or "").strip().lower() or None
    model = _project_model_choice(project)
    project["model_choice"] = model
    project["model_name"] = model["name"] if model else None
    project["upload_contract"] = _upload_contract(task, model)
    project["created_str"] = _stamp(project["created_at"])
    return project


# ------------------------------------------------------------------ versioning

def _version_ready(version):
    """A version is trainable only while its frozen pipeline assets exist."""
    if version is None:
        return False
    try:
        stats = json.loads(version["stats_json"] or "{}")
    except ValueError:
        stats = {}
    if stats.get("kind") == "gan":
        return (VERSIONS_DIR / f"{version['id']}.json").exists()
    if stats.get("kind") == "detection":
        if cloud.ACTIVE:
            return (VERSIONS_DIR / f"{version['id']}.json").exists()
        return (VERSIONS_DIR / str(version["id"]) / "dataset").is_dir()
    if stats.get("kind") == "text":
        root = VERSIONS_DIR / str(version["id"])
        return (root / "examples.jsonl").exists() and (root / "vocab.json").exists()
    return (VERSIONS_DIR / f"{version['id']}.json").exists()


def _version_data_root(version):
    """Where a frozen detection dataset lives (extracted later on Colab in cloud)."""
    if version is None:
        return None
    root = VERSIONS_DIR / str(version["id"]) / "dataset"
    if cloud.ACTIVE:
        return root if (VERSIONS_DIR / f"{version['id']}.json").exists() else None
    return root if root.is_dir() else None


def _delete_version_files(version_id):
    """Remove both the classification meta/csv and a detection dataset tree."""
    (VERSIONS_DIR / f"{version_id}.json").unlink(missing_ok=True)
    (VERSIONS_DIR / f"{version_id}.csv").unlink(missing_ok=True)
    cloud.rmtree(VERSIONS_DIR / str(version_id), ignore_errors=True)


def _arch_label(spec):
    spec = spec or {}
    engine = spec.get("engine")
    if engine == qy.ENGINE:
        return qy.architecture_label(spec)
    if engine == qg.ENGINE:
        return qg.architecture_label(spec)
    if engine == "text":
        return qx.architecture_label(spec)
    return qm.architecture_label(spec)


def _version_contract(version, dataset):
    """What a frozen version imposes on a model: resolution, channels, classes."""
    stats = json.loads(version["stats_json"] or "{}")
    labels = json.loads(version["classes_json"] or "[]")
    profile = json.loads(dataset["profile_json"]) if dataset else {}

    if stats.get("kind") == "gan":
        meta = {}
        try:
            meta = json.loads((VERSIONS_DIR / f"{version['id']}.json").read_text())
        except (OSError, ValueError):
            meta = {}
        gan = (meta.get("meta") or {}).get("gan") or {}
        counts = gan.get("counts") or stats.get("counts") or profile.get("counts") or {}
        size = int(gan.get("image_size") or stats.get("image_size")
                   or str(stats.get("resize") or "64").split("\u00d7")[0] or 64)
        return {
            "id": version["id"],
            "width": size,
            "height": size,
            "channels": int(gan.get("channels") or stats.get("channels") or 3),
            "classes": None,
            "class_labels": [],
            "counts": {k: int(counts.get(k) or 0) for k in ("train", "val", "test")},
        }

    if stats.get("kind") == "detection":
        meta = {}
        try:
            meta = json.loads((VERSIONS_DIR / f"{version['id']}.json").read_text())
        except (OSError, ValueError):
            meta = {}
        detection = (meta.get("meta") or {}).get("detection") or {}
        class_labels = labels or detection.get("class_labels") or profile.get("class_labels") or []
        counts = detection.get("counts") or stats.get("counts") or profile.get("counts") or {}
        size = detection.get("imgsz") or stats.get("imgsz") or 640
        return {
            "id": version["id"],
            "width": int(size),
            "height": int(size),
            "channels": 3,
            "classes": len(class_labels) or int(profile.get("n_classes") or 0) or None,
            "class_labels": class_labels[:120],
            "counts": {k: int(counts.get(k) or 0) for k in ("train", "val", "test")},
        }

    if stats.get("kind") == "text":
        meta = {}
        try:
            meta = json.loads((VERSIONS_DIR / f"{version['id']}.json").read_text())
        except (OSError, ValueError):
            meta = {}
        text = (meta.get("meta") or {}).get("text") or {}
        class_labels = labels or text.get("class_labels") or profile.get("class_labels") or []
        counts = text.get("counts") or stats.get("counts") or profile.get("counts") or {}
        return {
            "id": version["id"],
            "width": None,
            "height": None,
            "channels": None,
            "classes": len(class_labels) or int(profile.get("n_classes") or 0) or None,
            "class_labels": class_labels[:120],
            "counts": {k: int(counts.get(k) or 0) for k in ("train", "val", "test")},
            "max_length": int(text.get("max_length") or stats.get("max_length") or 128),
            "vocab_size": int(text.get("vocab_size") or stats.get("vocab_size") or 0),
            "tokenizer": text.get("tokenizer") or "regex-word",
            "lowercase": bool(text.get("lowercase", True)),
            "min_freq": int(text.get("min_freq") or stats.get("min_freq") or 1),
        }

    width = height = None
    if _version_ready(version):
        try:
            meta = json.loads((VERSIONS_DIR / f"{version['id']}.json").read_text())
        except (OSError, ValueError):
            meta = {}
        resize = ((meta.get("meta") or {}).get("image") or {}).get("resize") or {}
        width = resize.get("width") or None
        height = resize.get("height") or None

    dims = profile.get("first_dims") or ""
    mode = dims.split("·")[-1].strip().upper() if "·" in dims else "RGB"
    classes = len(labels) or int(profile.get("n_classes") or 0) or None
    counts = stats.get("counts") or {}
    return {
        "id": version["id"],
        "width": width,
        "height": height,
        "channels": IMAGE_CHANNELS.get(mode, 3),
        "classes": classes,
        "class_labels": labels[:60],
        "counts": {k: int(counts.get(k) or 0) for k in ("train", "val", "test")},
    }


def _version_view(row, dataset=None):
    stats = json.loads(row["stats_json"] or "{}")
    pipeline = json.loads(row["pipeline_json"] or "{}")
    labels = json.loads(row["classes_json"] or "[]")
    counts = stats.get("counts") or {}
    name = (dataset or {}).get("name") or "Deleted dataset"
    examples = int(stats.get("images") or sum(int(counts.get(k) or 0)
                                              for k in ("train", "val", "test")))
    return {
        **row,
        "label": f"v{row['number']}",
        "name": f"{name} · v{row['number']}",
        "dataset_name": name,
        "pipeline": pipeline,
        "stats": stats,
        "classes": labels,
        "class_count": len(labels),
        "counts": counts,
        "images": examples,
        "examples": examples,
        "created_str": _stamp(row["created_at"]),
        "ready": _version_ready(row),
    }


def _version_views(rows, datasets=None):
    datasets = datasets or {}
    return [_version_view(row, datasets.get(row["dataset_id"])) for row in rows]


def _dataset_views(rows):
    all_versions = qdb.list_versions(DB_PATH)
    by_dataset = {}
    for version in all_versions:
        by_dataset.setdefault(version["dataset_id"], []).append(version)

    views = []
    for row in rows:
        profile = json.loads(row["profile_json"])
        kind = row["kind"]
        versions = by_dataset.get(row["id"], [])
        latest = versions[0] if versions else None
        views.append({
            **row,
            "kind_label": qd.dataset_kind_label(kind),
            "summary": qd.summarize(profile, kind),
            "split_str": qd.split_str(profile),
            "size_str": human_size(row["size_bytes"]),
            "created_str": _stamp(row["created_at"]),
            "n_versions": len(versions),
            "prepared": bool(versions),
            "pipeline": json.loads(latest["pipeline_json"]) if latest else None,
            "profile": profile,
        })
    return views


def _studio_versions(project_id):
    """Frozen versions offered to the Model Studio, with their input contract."""
    rows = qdb.list_versions(DB_PATH, project_id=project_id)
    datasets = {d["id"]: d for d in qdb.list_datasets(DB_PATH, project_id)}
    views = []
    for row in rows:
        dataset = datasets.get(row["dataset_id"])
        view = _version_view(row, dataset)
        contract = _version_contract(row, dataset)
        view.update({
            "prepared": view["ready"],
            "images": view["images"],
            "counts": contract["counts"],
            "class_count": contract["classes"],
            "classes": contract["classes"],
            "class_labels": contract["class_labels"],
            "width": contract["width"],
            "height": contract["height"],
            "channels": contract["channels"],
            "max_length": contract.get("max_length"),
            "vocab_size": contract.get("vocab_size"),
            "tokenizer": contract.get("tokenizer"),
            "lowercase": contract.get("lowercase"),
            "min_freq": contract.get("min_freq"),
        })
        views.append(view)

    views.sort(key=lambda v: (v["dataset_name"].lower(), -v["number"]))
    groups = []
    for view in views:
        if not groups or groups[-1]["dataset"] != view["dataset_name"]:
            groups.append({"dataset": view["dataset_name"], "versions": []})
        groups[-1]["versions"].append(view)
    return views, groups


def _text_contract_for_version(version_id):
    """The frozen text contract for a version row, or None if it is gone."""
    version = qdb.get_version(DB_PATH, version_id) if version_id else None
    if version is None:
        return None, None, None
    dataset = qdb.get_dataset(DB_PATH, version["dataset_id"])
    return _version_contract(version, dataset), version, dataset


def _model_views(rows=None):
    versions = {row["id"]: row for row in qdb.list_versions(DB_PATH)}
    datasets = {row["id"]: row for row in qdb.list_datasets(DB_PATH)}
    projects = {row["id"]: row for row in qdb.list_projects(DB_PATH, user_id=_account_id())}
    views = []
    if rows is None:
        rows = [row for row in qdb.list_models(DB_PATH) if row["project_id"] in projects]
    for row in rows:
        stats = json.loads(row["summary_json"])
        try:
            spec = json.loads(row["spec_json"])
        except ValueError:
            spec = {}
        version = versions.get(row["version_id"])
        dataset = datasets.get(version["dataset_id"]) if version else None
        project = projects.get(row["project_id"])
        engine = spec.get("engine") or "cnn"
        if engine == qy.ENGINE:
            arch_label = qy.architecture_label(spec)
            meta_label = qy.meta_label(spec)
        elif engine == qg.ENGINE:
            arch_label = qg.architecture_label(spec)
            meta_label = (f"{stats.get('layers', 0)} layers · "
                          f"{stats.get('params', 0):,} params · "
                          f"output {stats.get('output') or '—'}")
        elif engine == "text":
            arch_label = qx.architecture_label(spec)
            meta_label = (f"{stats.get('layers', 0)} layers · "
                          f"{stats.get('params', 0):,} params · "
                          f"output {stats.get('output') or '—'}")
        else:
            arch_label = qm.architecture_label(spec)
            meta_label = (f"{stats.get('layers', 0)} layers · "
                          f"{stats.get('params', 0):,} params · "
                          f"output {stats.get('output') or '—'}")
        views.append({
            **row,
            "architecture": spec.get("architecture") or "cnn",
            "engine": engine,
            "arch_label": arch_label,
            "meta_label": meta_label,
            "layers": stats.get("layers", 0),
            "params_str": f"{stats.get('params', 0):,}",
            "output": stats.get("output") or "—",
            "version_id": row["version_id"],
            "version_label": f"v{version['number']}" if version else None,
            "version_name": (f"{dataset['name']} · v{version['number']}"
                             if version and dataset else None),
            "version_ready": _version_ready(version),
            "dataset_id": version["dataset_id"] if version else None,
            "dataset_name": dataset["name"] if dataset else None,
            "project_name": project["name"] if project else "No project",
            "project_task": project["task"] if project else None,
            "updated_str": _stamp(row["updated_at"]),
        })
    return views


def _project_views():
    views = []
    for row in qdb.list_projects(DB_PATH, user_id=_account_id()):
        view = _decorate_project(row)
        view["stored_str"] = human_size(row["stored_bytes"])
        views.append(view)
    return views


def _project_for_run(run):
    if not run:
        return None
    project = qdb.get_project(DB_PATH, run["project_id"])
    if project is not None:
        return project
    dataset = qdb.get_dataset(DB_PATH, run["dataset_id"]) if run.get("dataset_id") else None
    return qdb.get_project(DB_PATH, dataset["project_id"]) if dataset else None


def _run_view(row):
    try:
        config = json.loads(row["config_json"])
    except ValueError:
        config = {}
    try:
        state = json.loads(row["state_json"])
    except ValueError:
        state = {}
    try:
        results = json.loads(row["results_json"]) if row["results_json"] else None
    except ValueError:
        results = None
    test = (results or {}).get("test") or {}
    if test.get("mAP50_95") is not None:
        primary_value, primary_label = test.get("mAP50_95"), "mAP50-95"
        primary_text = f"{100 * primary_value:.1f}% {primary_label}"
    elif test.get("g_loss") is not None:
        primary_value, primary_label = test.get("g_loss"), "G loss"
        primary_text = f"{primary_value:.3f} G loss"
    elif test.get("accuracy") is not None:
        primary_value, primary_label = test.get("accuracy"), "accuracy"
        primary_text = f"{100 * primary_value:.1f}% {primary_label}"
    else:
        primary_value, primary_label = None, "metric"
        primary_text = ""
    if primary_value is None:
        primary_text = "—"
    return {
        **row,
        "config": config,
        "results": results,
        "engine": config.get("engine") or "cnn",
        "model_name": config.get("model_name") or "Deleted model",
        "dataset_name": config.get("dataset_name") or "Deleted dataset",
        "version_name": config.get("version_name"),
        "accuracy": test.get("accuracy"),
        "macro_f1": test.get("macro_f1"),
        "mAP50": test.get("mAP50"),
        "mAP50_95": test.get("mAP50_95"),
        "primary_value": primary_value,
        "primary_label": primary_label,
        "primary_text": primary_text,
        "samples": test.get("samples"),
        "progress": state.get("progress") or 0,
        "epoch": state.get("epoch") or 0,
        "epochs": state.get("epochs") or 0,
        "created_str": _stamp(row["created_at"]),
        "checkpoint": (RUNS_DIR / str(row["id"]) / "model.pt").exists(),
        "has_results": bool(results),
    }


def _project_pipeline(project):
    """Everything the workspace rail, overview and step pages report."""
    raw_datasets = qdb.list_datasets(DB_PATH, project["id"])
    items = _dataset_views(raw_datasets)
    dataset_map = {row["id"]: row for row in raw_datasets}
    versions = _version_views(qdb.list_versions(DB_PATH, project_id=project["id"]),
                              dataset_map)
    models = _model_views(qdb.list_models(DB_PATH, project_id=project["id"]))
    runs = [_run_view(row) for row in qdb.list_runs(DB_PATH, project_id=project["id"])]
    completed = [run for run in runs if run["status"] == "completed" and run["checkpoint"]]
    evaluated = [run for run in completed if run["has_results"]]
    active_runs = [run for run in runs if run["status"] in ("queued", "running")]
    frozen_datasets = {version["dataset_id"] for version in versions}

    for model in models:
        model_runs = [run for run in runs if run["model_id"] == model["id"]]
        model["latest_run_id"] = model_runs[0]["id"] if model_runs else None
        active = next((run["id"] for run in active_runs if run["model_id"] == model["id"]), None)
        model["active_run_id"] = active

    return {
        "datasets": items,
        "versions": versions,
        "models": models,
        "runs": runs,
        "completed": completed,
        "evaluated": evaluated,
        "active_runs": active_runs,
        "counts": {
            "datasets": len(items),
            "prepared": len(frozen_datasets),
            "versions": len(versions),
            "models": len(models),
            "runs": len(runs),
            "completed": len(completed),
            "evaluated": len(evaluated),
        },
    }


def _project_steps(project, pipeline):
    """The eight pipeline steps, their live state and where they lead."""
    counts = pipeline["counts"]
    n = counts["datasets"]
    versions = counts["versions"]
    models = counts["models"]
    runs = counts["runs"]
    completed = counts["completed"]
    evaluated = counts["evaluated"]
    active = len(pipeline["active_runs"])
    detection = (project.get("engine") == "yolo")
    text = (project.get("engine") == "text")
    generation = (project.get("engine") == "gan")
    chosen = project.get("model_name")
    if detection:
        model_hint = "Build a YOLO26 model on a frozen version"
        infer_hint = "Detect objects with"
    elif generation:
        model_hint = "Build a GAN on a frozen version"
        infer_hint = "Generate images with"
    elif text:
        model_hint = (f"Build a {chosen} model on a frozen version" if chosen
                      else "Build an RNN or BERT model on a frozen version")
        infer_hint = "Classify text with"
    else:
        model_hint = "Build a CNN on a frozen version"
        infer_hint = "Score images with"

    steps = [
        {
            "key": "upload",
            "name": "Upload",
            "detail": (f"{n} file{'s' if n != 1 else ''} profiled"
                       if n else "No data uploaded yet"),
            "state": "done" if n else "next",
            "href": url_for("project_upload", project_id=project["id"]),
        },
        {
            "key": "datasets",
            "name": "Datasets",
            "detail": f"{n} dataset{'s' if n != 1 else ''} in this project" if n
                      else "Waiting for an upload",
            "state": "done" if n else "todo",
            "href": url_for("project_datasets", project_id=project["id"]),
        },
        {
            "key": "preprocess",
            "name": "Preprocess",
            "detail": (f"{versions} frozen version{'s' if versions != 1 else ''}"
                       if versions else ("Dataset uploaded — freeze its first version"
                                         if n else "Waiting for a dataset")),
            "state": "done" if versions else ("active" if n else "todo"),
            "href": url_for("project_preprocess", project_id=project["id"]),
        },
        {
            "key": "models",
            "name": "Models",
            "detail": f"{models} model{'s' if models != 1 else ''} bound to a version"
                      if models else model_hint,
            "state": "done" if models else "todo",
            "href": url_for("project_models", project_id=project["id"]),
        },
        {
            "key": "train",
            "name": "Train",
            "detail": (f"{runs} run{'s' if runs != 1 else ''} · "
                       f"{active} in progress" if active
                       else f"{runs} run{'s' if runs != 1 else ''} · {completed} completed")
                      if runs else "No training run yet",
            "state": "active" if active else ("done" if completed else "todo"),
            "href": url_for("project_train", project_id=project["id"]),
        },
        {
            "key": "evaluate",
            "name": "Evaluate",
            "detail": f"{evaluated} run{'s' if evaluated != 1 else ''} with test metrics"
                      if evaluated else "Waiting for a completed run",
            "state": "done" if evaluated else ("active" if completed else "todo"),
            "href": url_for("project_evaluate", project_id=project["id"]),
        },
        {
            "key": "test",
            "name": "Test",
            "detail": f"{completed} checkpoint{'s' if completed != 1 else ''} ready"
                      if completed else "No checkpoint yet",
            "state": "done" if completed else "todo",
            "href": url_for("project_test", project_id=project["id"]),
        },
        {
            "key": "inference",
            "name": "Inference",
            "detail": f"{infer_hint} {completed} checkpoint{'s' if completed != 1 else ''}"
                      if completed else "Waiting for a trained checkpoint",
            "state": "done" if completed else "todo",
            "href": url_for("project_inference", project_id=project["id"]),
        },
    ]

    labels = {"done": "Ready", "active": "In progress", "next": "Next", "todo": "Not started"}
    if not any(step["state"] in ("next", "active") for step in steps):
        for step in steps:
            if step["state"] == "todo":
                step["state"] = "next"
                break
    for step in steps:
        step["label"] = labels[step["state"]]
    return steps


def _workspace(project, active):
    """Template context for the project rail. Empty for global pages."""
    if project is None:
        return {"project": None, "active": active, "pipeline": None, "counts": None}
    project = _decorate_project(project)
    pipeline = _project_pipeline(project)
    return {
        "project": project,
        "active": active,
        "pipeline": pipeline,
        "counts": pipeline["counts"],
        "steps": _project_steps(project, pipeline),
    }


def _render_project(project_id, template, active, **kwargs):
    project = qdb.get_project(DB_PATH, project_id)
    if project is None:
        flash("That project no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    return render_template(template, **_workspace(project, active), **kwargs)


def _model_studio_href(model):
    return url_for("project_model", project_id=model["project_id"], model_id=model["id"])


# ---------------------------------------------------------------- accounts

# Pages anyone may open without signing in. Job API routes are not listed
# because they carry their own job key and are called by the `qann` library.
PUBLIC_ENDPOINTS = {"index", "login", "google_login", "google_callback",
                    "logout", "static", "qann_zip"}
_UNSET = object()


def _current_user():
    cached = g.get("user", _UNSET)
    if cached is not _UNSET:
        return cached
    user = None
    uid = session.get("user_id")
    if isinstance(uid, int):
        user = qdb.get_user(DB_PATH, uid)
        if user is None:
            session.pop("user_id", None)
    g.user = user
    return user


def _account_id():
    """Current account id, or None outside a signed-in request."""
    try:
        user = _current_user()
    except RuntimeError:
        return None
    return user["id"] if user else None


def _safe_next(target):
    target = (target or "").strip()
    if target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target
    return None


def _owns_project(project_id):
    user = _current_user()
    if user is None or project_id is None:
        return False
    project = qdb.get_project(DB_PATH, project_id)
    if project is None:
        return True  # let the route report "no longer exists"
    return project.get("user_id") == user["id"]


def _route_project_id(view_args):
    """Project a routed resource belongs to, or None when there is no id."""
    if "project_id" in view_args:
        return view_args["project_id"]
    if "model_id" in view_args:
        row = qdb.get_model(DB_PATH, view_args["model_id"])
        return row["project_id"] if row else None
    if "run_id" in view_args:
        row = qdb.get_run(DB_PATH, view_args["run_id"])
        return row["project_id"] if row else None
    if "dataset_id" in view_args:
        row = qdb.get_dataset(DB_PATH, view_args["dataset_id"])
        return row["project_id"] if row else None
    return None


@app.before_request
def _account_guard():
    endpoint = request.endpoint or ""
    if endpoint in PUBLIC_ENDPOINTS or endpoint.startswith("api_job"):
        return None
    user = _current_user()
    if user is None:
        if endpoint == "run_state":
            return jsonify({"error": "Sign in to continue."}), 401
        target = _safe_next(request.full_path.rstrip("?")) if request.method == "GET" else None
        return redirect(url_for("login", next=target) if target else url_for("login"))

    project_id = _route_project_id(request.view_args or {})
    if endpoint == "save_model":
        payload = request.get_json(silent=True) or {}
        model_id = payload.get("id")
        if isinstance(model_id, int):
            row = qdb.get_model(DB_PATH, model_id)
            project_id = row["project_id"] if row else None
            if row is not None and not _owns_project(project_id):
                return jsonify({"ok": False, "errors": [{"index": None,
                    "message": "That model belongs to another account."}]}), 403
        if project_id is None:
            try:
                project_id = int(payload.get("project_id"))
            except (TypeError, ValueError):
                project_id = None
    if project_id is not None and not _owns_project(project_id):
        if endpoint == "save_model":
            return jsonify({"ok": False, "errors": [{"index": None,
                "message": "That project belongs to another account."}]}), 403
        flash("That belongs to another account.", "error")
        return redirect(url_for("dashboard"))
    return None


@app.context_processor
def _account_context():
    return {
        "current_user": _current_user(),
        "google_configured": google_configured(),
    }


@app.route("/login")
def login():
    if _current_user() is not None:
        return redirect(url_for("dashboard"))
    return render_template("login.html", next=_safe_next(request.args.get("next")))


@app.route("/auth/google")
def google_login():
    if not google_configured():
        flash("Google sign-in is not set up on this server yet.", "error")
        return redirect(url_for("login"))
    state = secrets.token_urlsafe(24)
    session["oauth_state"] = state
    session["oauth_next"] = _safe_next(request.args.get("next"))
    redirect_uri = url_for("google_callback", _external=True)
    return redirect(qa.authorize_url(_setting("GOOGLE_CLIENT_ID"), redirect_uri, state))


@app.route("/auth/google/callback")
def google_callback():
    expected = session.pop("oauth_state", None)
    next_url = _safe_next(session.pop("oauth_next", None))
    state = request.args.get("state") or ""
    if request.args.get("error"):
        flash("Google sign-in was cancelled.", "error")
        return redirect(url_for("login"))
    if not expected or not state or not hmac.compare_digest(str(state), str(expected)):
        flash("The sign-in link expired. Try again.", "error")
        return redirect(url_for("login"))
    code = request.args.get("code") or ""
    if not code:
        flash("Google did not return a sign-in code. Try again.", "error")
        return redirect(url_for("login"))
    if not google_configured():
        flash("Google sign-in is not set up on this server yet.", "error")
        return redirect(url_for("login"))
    redirect_uri = url_for("google_callback", _external=True)
    try:
        access_token = qa.exchange_code(
            _setting("GOOGLE_CLIENT_ID"), _setting("GOOGLE_CLIENT_SECRET"),
            redirect_uri, code,
        )
        info = qa.fetch_userinfo(access_token)
    except qa.GoogleAuthError as exc:
        flash(f"Google sign-in failed: {exc}", "error")
        return redirect(url_for("login"))
    google_sub = str(info.get("sub") or "").strip()
    email = str(info.get("email") or "").strip()
    if not google_sub or not email:
        flash("Google did not share an email address for this account.", "error")
        return redirect(url_for("login"))
    if info.get("email_verified") is False:
        flash("This Google email address is not verified.", "error")
        return redirect(url_for("login"))
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    user_id, is_new = qdb.upsert_user(
        DB_PATH, google_sub, email, info.get("name") or email,
        info.get("picture"), created,
    )
    if is_new:
        # Projects made before accounts existed go to the first account.
        qdb.claim_unowned_projects(DB_PATH, user_id)
    session.clear()
    session["user_id"] = user_id
    session.permanent = True
    g.user = qdb.get_user(DB_PATH, user_id)
    flash(f"Signed in as {email}.", "success")
    return redirect(next_url or url_for("dashboard"))


@app.route("/logout", methods=["POST"])
def logout():
    session.pop("user_id", None)
    g.user = None
    return redirect(url_for("index"))


@app.route("/profile", methods=["GET", "POST"])
def profile():
    user = _current_user()
    if request.method == "POST":
        name = " ".join((request.form.get("name") or "").split())
        if not name:
            flash("Give your profile a name.", "error")
            return redirect(url_for("profile"))
        if len(name) > 80:
            flash("Keep your name to 80 characters or fewer.", "error")
            return redirect(url_for("profile"))
        qdb.update_user_name(DB_PATH, user["id"], name)
        g.user = qdb.get_user(DB_PATH, user["id"])
        flash("Profile saved.", "success")
        return redirect(url_for("profile"))
    projects = qdb.list_projects(DB_PATH, user_id=user["id"])
    return render_template(
        "profile.html",
        user=user,
        joined_str=_stamp(user["created_at"]) if user.get("created_at") else "",
        n_projects=len(projects),
        n_datasets=sum(p["n_datasets"] for p in projects),
        n_versions=sum(p["n_versions"] for p in projects),
        n_models=sum(p["n_models"] for p in projects),
    )


# ---------------------------------------------------------------- dashboard

@app.route("/dashboard")
def dashboard():
    projects = _project_views()
    stored = sum(row["stored_bytes"] for row in projects)
    n_datasets = sum(row["n_datasets"] for row in projects)
    n_versions = sum(row["n_versions"] for row in projects)
    models = _model_views()
    return render_template(
        "dashboard.html",
        projects=projects,
        models=models,
        tasks=list(TASKS.values()),
        model_choices=MODEL_CHOICES,
        n_projects=len(projects),
        n_datasets=n_datasets,
        n_versions=n_versions,
        n_models=len(models),
        stored_str=human_size(stored),
    )


# ------------------------------------------------------------- model studio

@app.route("/models")
def models_index():
    return redirect(url_for("dashboard", _anchor="models"))


@app.route("/models/cnn")
def model_studio_new():
    flash("Open a project and build its model from one of its frozen dataset versions.",
          "error")
    return redirect(url_for("dashboard"))


@app.route("/models/<int:model_id>")
def model_studio(model_id):
    row = qdb.get_model(DB_PATH, model_id)
    if row is None:
        flash("That model no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard", _anchor="models"))
    return redirect(url_for("project_model", project_id=row["project_id"], model_id=model_id))


@app.route("/projects/<int:project_id>/models/new")
def project_model_new(project_id):
    project = qdb.get_project(DB_PATH, project_id)
    if project is None:
        flash("That project no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    task = _task_meta(project)
    versions, groups = _studio_versions(project_id)
    ready = [version for version in versions if version["prepared"]]
    if not ready:
        flash("Freeze a preprocessing version of a dataset before building a model.",
              "error")
        return redirect(url_for("project_preprocess", project_id=project_id))

    requested = request.args.get("version", type=int)
    selected = next((v for v in ready if v["id"] == requested), ready[0])

    if task["engine"] == "text":
        fixed_model = _project_model_choice(project)
        arch = fixed_model["id"] if fixed_model else "rnn"
        contract = {
            "classes": selected.get("class_count") or selected.get("classes"),
            "class_labels": selected.get("class_labels") or [],
            "counts": selected.get("counts") or {},
            "max_length": selected.get("max_length") or 128,
            "vocab_size": selected.get("vocab_size") or 0,
            "tokenizer": selected.get("tokenizer") or "regex-word",
            "lowercase": bool(selected.get("lowercase", True)),
        }
        spec = qx.default_spec(arch, contract.get("classes") or 2, contract)
        spec["version_id"] = selected["id"]
        spec["name"] = f"{project['name']} {qx.architecture_label(spec)}"[:80]
        return render_template(
            "text_model.html", spec=spec, model=None,
            versions=versions, version_groups=groups,
            selected_version_id=selected["id"],
            selected_contract=contract,
            analysis=qx.analyze(spec, contract),
            entry=qx.architecture_entry(spec["architecture"]),
            bert_models=list(qx.BERT_MODELS),
            optimizers=list(qx.OPTIMIZERS),
            **_workspace(project, "models"),
        )

    if task["engine"] == "gan":
        contract = {
            "width": selected.get("width") or 64,
            "height": selected.get("height") or selected.get("width") or 64,
            "channels": selected.get("channels") or 3,
            "counts": selected.get("counts") or {},
            "images": selected.get("images") or 0,
        }
        spec = qg.default_spec(contract)
        spec["version_id"] = selected["id"]
        spec["name"] = f"{project['name']} {qg.architecture_label(spec)}"[:80]
        return render_template(
            "gan_model.html", spec=spec, model=None,
            versions=versions, version_groups=groups,
            selected_version_id=selected["id"],
            selected_contract=contract,
            analysis=qg.analyze(spec, contract),
            entry=qg.architecture_entry(spec["architecture"]),
            optimizers=list(qg.OPTIMIZERS),
            **_workspace(project, "models"),
        )

    if task["engine"] == "yolo":
        spec = qy.default_spec(selected.get("class_count") or 1,
                               selected.get("class_labels") or [], selected["id"])
        preferred = (project.get("model_arch") or "").strip().lower()
        if preferred in qy.MODEL_IDS:
            spec = qy.normalize_spec({**spec, "architecture": preferred})
        spec["name"] = f"{project['name']} {qy.architecture_label(spec)}"[:80]
        return render_template("detection_model.html", spec=spec, model=None,
                               versions=versions, version_groups=groups,
                               selected_version_id=selected["id"],
                               models=qy.catalog(spec["classes"]),
                               graph=qy.graph_view(spec),
                               **_workspace(project, "models"))

    fixed_model = _project_model_choice(project)
    spec = (qm.architecture_spec(fixed_model["id"]) if fixed_model else None) \
        or qm.default_spec()
    spec = qm.adapt_to_dataset(spec, selected)
    spec["name"] = f"{project['name']} {qm.architecture_label(spec)}"[:80]
    return render_template("model_studio.html", spec=spec, model=None,
                           versions=versions, version_groups=groups,
                           selected_version_id=selected["id"],
                           **_workspace(project, "models"))


@app.route("/projects/<int:project_id>/models/<int:model_id>")
def project_model(project_id, model_id):
    project = qdb.get_project(DB_PATH, project_id)
    if project is None:
        flash("That project no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    row = qdb.get_model(DB_PATH, model_id)
    if row is None:
        flash("That model no longer exists — it may have been deleted.", "error")
        return redirect(url_for("project_models", project_id=project_id))
    if row["project_id"] != project_id:
        flash("That model belongs to another project.", "error")
        return redirect(url_for("project_models", project_id=project_id))

    raw_spec = json.loads(row["spec_json"])
    if (raw_spec or {}).get("engine") == qy.ENGINE:
        spec = qy.normalize_spec(raw_spec)
        spec["version_id"] = row["version_id"]
        row["updated_str"] = _stamp(row["updated_at"])
        versions, groups = _studio_versions(project_id)
        return render_template("detection_model.html", spec=spec, model=row,
                               versions=versions, version_groups=groups,
                               selected_version_id=row["version_id"],
                               models=qy.catalog(spec["classes"]),
                               graph=qy.graph_view(spec),
                               **_workspace(project, "models"))

    if (raw_spec or {}).get("engine") == qg.ENGINE \
            or _task_meta(project)["engine"] == "gan":
        spec = qg.normalize_spec(raw_spec)
        spec["version_id"] = row["version_id"]
        row["updated_str"] = _stamp(row["updated_at"])
        versions, groups = _studio_versions(project_id)
        version_row = qdb.get_version(DB_PATH, row["version_id"])
        dataset = (qdb.get_dataset(DB_PATH, version_row["dataset_id"])
                   if version_row else None)
        contract = (_version_contract(version_row, dataset)
                    if version_row else {})
        contract = contract or {}
        spec["input"]["width"] = int(contract.get("width") or spec["input"]["width"])
        spec["input"]["height"] = int(contract.get("height") or spec["input"]["height"])
        spec["input"]["channels"] = int(contract.get("channels") or spec["input"]["channels"])
        return render_template(
            "gan_model.html", spec=spec, model=row,
            versions=versions, version_groups=groups,
            selected_version_id=row["version_id"],
            selected_contract=contract,
            analysis=qg.analyze(spec, contract),
            entry=qg.architecture_entry(spec["architecture"]),
            optimizers=list(qg.OPTIMIZERS),
            **_workspace(project, "models"),
        )

    if (raw_spec or {}).get("engine") == "text" \
            or _task_meta(project)["engine"] == "text":
        spec = qx.normalize_spec(raw_spec)
        spec["version_id"] = row["version_id"]
        row["updated_str"] = _stamp(row["updated_at"])
        versions, groups = _studio_versions(project_id)
        contract, _version_row, _dataset = _text_contract_for_version(row["version_id"])
        contract = contract or {}
        spec["classes"] = contract.get("classes") or spec["classes"]
        spec["class_labels"] = contract.get("class_labels") or spec["class_labels"]
        return render_template(
            "text_model.html", spec=spec, model=row,
            versions=versions, version_groups=groups,
            selected_version_id=row["version_id"],
            selected_contract=contract,
            analysis=qx.analyze(spec, contract),
            entry=qx.architecture_entry(spec["architecture"]),
            bert_models=list(qx.BERT_MODELS),
            optimizers=list(qx.OPTIMIZERS),
            **_workspace(project, "models"),
        )

    spec = qm.normalize_spec(raw_spec)
    spec["version_id"] = row["version_id"]
    row["updated_str"] = _stamp(row["updated_at"])
    versions, groups = _studio_versions(project_id)
    selected = next((v for v in versions if v["id"] == row["version_id"]), None)
    contract = None
    if selected is not None:
        version_row = qdb.get_version(DB_PATH, row["version_id"])
        dataset = qdb.get_dataset(DB_PATH, version_row["dataset_id"]) if version_row else None
        contract = _version_contract(version_row, dataset) if version_row else None
    return render_template("model_studio.html", spec=spec, model=row,
                           versions=versions, version_groups=groups,
                           selected_version_id=row["version_id"],
                           selected_contract=contract,
                           **_workspace(project, "models"))


@app.route("/models/save", methods=["POST"])
def save_model():
    payload = request.get_json(silent=True) or {}
    existing = payload.get("id")
    model_row = None
    if isinstance(existing, int) and qdb.get_model(DB_PATH, existing):
        model_row = qdb.get_model(DB_PATH, existing)

    if model_row is not None:
        project_id = model_row["project_id"]
        version_id = model_row["version_id"]
        claimed = payload.get("version_id")
        try:
            claimed = int(claimed) if claimed not in (None, "", 0) else None
        except (TypeError, ValueError):
            claimed = None
        if claimed is not None and claimed != version_id:
            return jsonify({"ok": False, "errors": [{
                "index": None,
                "message": "A model stays linked to the version it was built for — "
                           "duplicate it to train on another version.",
            }]}), 400
    else:
        try:
            project_id = int(payload.get("project_id"))
        except (TypeError, ValueError):
            project_id = None
        try:
            version_id = int(payload.get("version_id"))
        except (TypeError, ValueError):
            version_id = None

    project = qdb.get_project(DB_PATH, project_id) if project_id else None
    if project is None:
        return jsonify({"ok": False, "errors": [{
            "index": None, "message": "Choose a project — every model belongs to one.",
        }]}), 400
    fixed_model = _project_model_choice(dict(project))
    if fixed_model is not None:
        sent_arch = str(payload.get("architecture") or "").strip().lower()
        if sent_arch != fixed_model["id"]:
            return jsonify({"ok": False, "errors": [{
                "index": None,
                "message": f"This project was created for {fixed_model['name']} — its "
                           "architecture is fixed and cannot be changed in Model Studio.",
            }]}), 400
    version = qdb.get_version(DB_PATH, version_id) if version_id else None
    if version is None:
        return jsonify({"ok": False, "errors": [{
            "index": None, "message": "Choose a frozen dataset version to build this model on.",
        }]}), 400
    if version["project_id"] != project["id"]:
        return jsonify({"ok": False, "errors": [{
            "index": None, "message": "That version belongs to another project.",
        }]}), 400
    if not _version_ready(version):
        return jsonify({"ok": False, "errors": [{
            "index": None, "message": "That version has no frozen pipeline files — regenerate it.",
        }]}), 400
    dataset = qdb.get_dataset(DB_PATH, version["dataset_id"])
    if dataset is None:
        return jsonify({"ok": False, "errors": [{
            "index": None,
            "message": "That version lost its dataset — regenerate it.",
        }]}), 400

    contract = _version_contract(version, dataset)
    if _task_meta(project)["engine"] == "yolo":
        if dataset["kind"] != "detection_yolo":
            return jsonify({"ok": False, "errors": [{
                "index": None,
                "message": "YOLO models need a YOLO-format detection version.",
            }]}), 400
        spec = qy.normalize_spec({
            **payload,
            "version_id": version["id"],
            "classes": contract["classes"] or payload.get("classes"),
            "class_labels": contract["class_labels"],
        })
        summary = qy.summary(spec)
    else:
        if not dataset["kind"].startswith("image"):
            return jsonify({"ok": False, "errors": [{
                "index": None,
                "message": "Model Studio needs an image classification version.",
            }]}), 400
        spec = qm.adapt_to_dataset(payload, contract)
        analysis = qm.analyze(spec)
        if analysis["errors"]:
            return jsonify({"ok": False, "errors": analysis["errors"]}), 400
        summary = qm.summary(analysis)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    spec_json = json.dumps(spec)
    summary_json = json.dumps(summary)
    if model_row is not None:
        qdb.update_model(DB_PATH, model_row["id"], spec["name"], spec["architecture"],
                         spec_json, summary_json, now)
        model_id = model_row["id"]
    else:
        model_id = qdb.insert_model(DB_PATH, project["id"], version["id"], spec["name"],
                                    spec["architecture"], spec_json, summary_json, now)
    return jsonify({"ok": True, "id": model_id, "summary": summary,
                    "saved_at": now})


@app.route("/projects/<int:project_id>/detection-models/save", methods=["POST"])
def save_detection_model(project_id):
    """Server-rendered save for the YOLO model page (no layer graph to post)."""
    project = qdb.get_project(DB_PATH, project_id)
    if project is None:
        flash("That project no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    if _task_meta(project)["engine"] != "yolo":
        flash("That project does not train object detectors.", "error")
        return redirect(url_for("project_models", project_id=project_id))

    model_row = None
    existing = request.form.get("model_id", type=int)
    if existing:
        model_row = qdb.get_model(DB_PATH, existing)
        if model_row is None or model_row["project_id"] != project_id:
            flash("That model does not belong to this project.", "error")
            return redirect(url_for("project_models", project_id=project_id))
    version_id = model_row["version_id"] if model_row else request.form.get("version_id", type=int)
    version = qdb.get_version(DB_PATH, version_id) if version_id else None
    if version is None or version["project_id"] != project_id:
        flash("Choose a frozen version from this project.", "error")
        return redirect(url_for("project_models", project_id=project_id))
    if not _version_ready(version):
        flash("That version has no frozen dataset files — regenerate it.", "error")
        return redirect(url_for("project_preprocess", project_id=project_id,
                                dataset=version["dataset_id"]))
    dataset = qdb.get_dataset(DB_PATH, version["dataset_id"])
    if dataset is None or dataset["kind"] != "detection_yolo":
        flash("YOLO models need a YOLO-format detection version.", "error")
        return redirect(url_for("project_models", project_id=project_id))

    contract = _version_contract(version, dataset)
    # The project committed to one YOLO26 size at creation; the studio shows
    # its layers and cannot switch to another size.
    choice = _project_model_choice(project)
    fixed_arch = (model_row["architecture"] if model_row else
                  (choice["id"] if choice else "yolo26n"))
    if fixed_arch not in qy.MODEL_IDS:
        fixed_arch = choice["id"] if choice and choice["id"] in qy.MODEL_IDS else "yolo26n"
    spec = qy.normalize_spec({
        "name": request.form.get("name"),
        "architecture": fixed_arch,
        "version_id": version["id"],
        "classes": contract["classes"],
        "class_labels": contract["class_labels"],
        "input": {"imgsz": request.form.get("imgsz")},
        "training": {
            key: request.form.get(key)
            for key in ("epochs", "batch_size", "patience", "optimizer", "lr",
                        "augment", "conf", "iou")
        },
    })
    fallback_name = f"{project['name']} {qy.architecture_label(spec)}"[:80]
    if len(spec["name"]) < 2:
        spec["name"] = fallback_name
    summary = qy.summary(spec)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

    if model_row is not None:
        qdb.update_model(DB_PATH, model_row["id"], spec["name"], spec["architecture"],
                         json.dumps(spec), json.dumps(summary), now)
        model_id = model_row["id"]
    else:
        model_id = qdb.insert_model(DB_PATH, project["id"], version["id"], spec["name"],
                                    spec["architecture"], json.dumps(spec),
                                    json.dumps(summary), now)
    flash(f"Saved “{spec['name']}” on v{version['number']} — start a run when it looks right.",
          "success")
    return redirect(url_for("project_model", project_id=project_id, model_id=model_id))


@app.route("/projects/<int:project_id>/text-models/save", methods=["POST"])
def save_text_model(project_id):
    """Server-rendered save for the text model page (RNN or BERT)."""
    project = qdb.get_project(DB_PATH, project_id)
    if project is None:
        flash("That project no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    if _task_meta(project)["engine"] != "text":
        flash("That project does not train text classifiers.", "error")
        return redirect(url_for("project_models", project_id=project_id))

    model_row = None
    existing = request.form.get("model_id", type=int)
    if existing:
        model_row = qdb.get_model(DB_PATH, existing)
        if model_row is None or model_row["project_id"] != project_id:
            flash("That model does not belong to this project.", "error")
            return redirect(url_for("project_models", project_id=project_id))
    version_id = model_row["version_id"] if model_row else request.form.get("version_id", type=int)
    version = qdb.get_version(DB_PATH, version_id) if version_id else None
    if version is None or version["project_id"] != project_id:
        flash("Choose a frozen version from this project.", "error")
        return redirect(url_for("project_models", project_id=project_id))
    if not _version_ready(version):
        flash("That version has no frozen text files — regenerate it.", "error")
        return redirect(url_for("project_preprocess", project_id=project_id,
                                dataset=version["dataset_id"]))
    dataset = qdb.get_dataset(DB_PATH, version["dataset_id"])
    if dataset is None or dataset["kind"] != "text":
        flash("Text models need a frozen text classification version.", "error")
        return redirect(url_for("project_models", project_id=project_id))

    contract = _version_contract(version, dataset)
    choice = _project_model_choice(project)
    fixed_arch = (model_row["architecture"] if model_row else
                  (choice["id"] if choice else "rnn"))
    if choice is not None and choice["id"] in qx.ARCHITECTURE_IDS:
        fixed_arch = choice["id"]
    if fixed_arch not in qx.ARCHITECTURE_IDS:
        fixed_arch = "rnn"

    form = request.form
    spec = qx.normalize_spec({
        "name": form.get("name"),
        "architecture": fixed_arch,
        "version_id": version["id"],
        "classes": contract["classes"],
        "class_labels": contract["class_labels"],
        "input": {"max_length": contract.get("max_length")},
        "rnn": {
            "cell": form.get("rnn_cell"),
            "embedding_dim": form.get("rnn_embedding_dim"),
            "hidden_size": form.get("rnn_hidden_size"),
            "num_layers": form.get("rnn_num_layers"),
            "bidirectional": bool(form.get("rnn_bidirectional")),
            "dropout": form.get("rnn_dropout"),
            "pooling": form.get("rnn_pooling"),
        },
        "bert": {
            "model": form.get("bert_model"),
            "max_length": contract.get("max_length"),
            "warmup_ratio": form.get("bert_warmup_ratio"),
            "freeze_encoder": bool(form.get("bert_freeze_encoder")),
        },
        "training": {
            key: form.get(f"train_{key}")
            for key in ("optimizer", "lr", "batch_size", "epochs", "patience",
                        "weight_decay")
        },
    })
    spec["version_id"] = version["id"]
    # The frozen version fixes preprocessing, so the model length follows it.
    length = int(contract.get("max_length") or 128)
    spec["input"]["max_length"] = length
    if spec["architecture"] == "bert":
        spec["bert"]["max_length"] = length
    spec["classes"] = contract["classes"] or spec["classes"]
    spec["class_labels"] = contract["class_labels"]
    fallback_name = f"{project['name']} {qx.architecture_label(spec)}"[:80]
    if len(spec["name"]) < 2:
        spec["name"] = fallback_name

    analysis = qx.analyze(spec, contract)
    if analysis["errors"]:
        flash(analysis["errors"][0]["message"], "error")
        target = (url_for("project_model", project_id=project_id, model_id=model_row["id"])
                  if model_row else
                  url_for("project_model_new", project_id=project_id, version=version["id"]))
        return redirect(target)
    summary = qx.summary(analysis)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    if model_row is not None:
        qdb.update_model(DB_PATH, model_row["id"], spec["name"], spec["architecture"],
                         json.dumps(spec), json.dumps(summary), now)
        model_id = model_row["id"]
    else:
        model_id = qdb.insert_model(DB_PATH, project["id"], version["id"], spec["name"],
                                    spec["architecture"], json.dumps(spec),
                                    json.dumps(summary), now)
    if analysis["warnings"]:
        flash(f"Saved “{spec['name']}” — note: {analysis['warnings'][0]}", "success")
    else:
        flash(f"Saved “{spec['name']}” on v{version['number']} — start a run when it looks right.",
              "success")
    return redirect(url_for("project_model", project_id=project_id, model_id=model_id))


@app.route("/projects/<int:project_id>/gan-models/save", methods=["POST"])
def save_gan_model(project_id):
    """Server-rendered save for the image-generation page (GAN)."""
    project = qdb.get_project(DB_PATH, project_id)
    if project is None:
        flash("That project no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    if _task_meta(project)["engine"] != "gan":
        flash("That project does not train image generators.", "error")
        return redirect(url_for("project_models", project_id=project_id))

    model_row = None
    existing = request.form.get("model_id", type=int)
    if existing:
        model_row = qdb.get_model(DB_PATH, existing)
        if model_row is None or model_row["project_id"] != project_id:
            flash("That model does not belong to this project.", "error")
            return redirect(url_for("project_models", project_id=project_id))
    version_id = model_row["version_id"] if model_row else request.form.get("version_id", type=int)
    version = qdb.get_version(DB_PATH, version_id) if version_id else None
    if version is None or version["project_id"] != project_id:
        flash("Choose a frozen version from this project.", "error")
        return redirect(url_for("project_models", project_id=project_id))
    if not _version_ready(version):
        flash("That version has no frozen GAN metadata — regenerate it.", "error")
        return redirect(url_for("project_preprocess", project_id=project_id,
                                dataset=version["dataset_id"]))
    dataset = qdb.get_dataset(DB_PATH, version["dataset_id"])
    if dataset is None or dataset["kind"] != "image_generation":
        flash("GAN models need a frozen image-generation version.", "error")
        return redirect(url_for("project_models", project_id=project_id))

    contract = _version_contract(version, dataset)
    choice = _project_model_choice(project)
    fixed_arch = "gan"
    if choice is not None and choice["id"] in qg.ARCHITECTURE_IDS:
        fixed_arch = choice["id"]

    form = request.form
    spec = qg.normalize_spec({
        "name": form.get("name"),
        "architecture": fixed_arch,
        "version_id": version["id"],
        "input": {
            "width": contract.get("width"),
            "height": contract.get("height"),
            "channels": contract.get("channels"),
        },
        "gan": {
            "latent_dim": form.get("gan_latent_dim"),
            "generator_channels": form.get("gan_generator_channels"),
            "discriminator_channels": form.get("gan_discriminator_channels"),
            "leaky_slope": form.get("gan_leaky_slope"),
        },
        "training": {
            key: form.get(f"train_{key}")
            for key in ("optimizer", "lr", "batch_size", "epochs", "patience",
                        "weight_decay")
        },
    })
    spec["version_id"] = version["id"]
    spec["input"]["width"] = int(contract.get("width") or spec["input"]["width"])
    spec["input"]["height"] = int(contract.get("height") or spec["input"]["height"])
    spec["input"]["channels"] = int(contract.get("channels") or spec["input"]["channels"])
    fallback_name = f"{project['name']} {qg.architecture_label(spec)}"[:80]
    if len(spec["name"]) < 2:
        spec["name"] = fallback_name

    analysis = qg.analyze(spec, contract)
    if analysis["errors"]:
        flash(analysis["errors"][0]["message"], "error")
        target = (url_for("project_model", project_id=project_id, model_id=model_row["id"])
                  if model_row else
                  url_for("project_model_new", project_id=project_id, version=version["id"]))
        return redirect(target)
    summary = qg.summary(analysis)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    if model_row is not None:
        qdb.update_model(DB_PATH, model_row["id"], spec["name"], spec["architecture"],
                         json.dumps(spec), json.dumps(summary), now)
        model_id = model_row["id"]
    else:
        model_id = qdb.insert_model(DB_PATH, project["id"], version["id"], spec["name"],
                                    spec["architecture"], json.dumps(spec),
                                    json.dumps(summary), now)
    if analysis["warnings"]:
        flash(f"Saved “{spec['name']}” — note: {analysis['warnings'][0]}", "success")
    else:
        flash(f"Saved “{spec['name']}” on v{version['number']} — start a run when it looks right.",
              "success")
    return redirect(url_for("project_model", project_id=project_id, model_id=model_id))


@app.route("/models/<int:model_id>/delete", methods=["POST"])
def delete_model(model_id):
    row = qdb.get_model(DB_PATH, model_id)
    if row is None:
        flash("That model no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard", _anchor="models"))
    for run in qdb.list_runs(DB_PATH, model_id=model_id):
        cloud.rmtree(RUNS_DIR / str(run["id"]), ignore_errors=True)
    project_id = row["project_id"]
    qdb.delete_model(DB_PATH, model_id)
    flash(f"Model “{row['name']}” deleted.", "success")
    return redirect(url_for("project_models", project_id=project_id))


# ----------------------------------------------------------------- colab jobs

def _job_stamp(moment=None):
    return (moment or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%S")


def _parse_stamp(value):
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _job_status(job):
    """Effective status: a claimed job whose lease lapsed reads as stalled."""
    if job is None:
        return None
    status = job["status"]
    if status in ("claimed", "training", "uploading"):
        lease = _parse_stamp(job.get("lease_until"))
        if lease is None or lease < datetime.now(timezone.utc):
            return "stalled"
    return status


def _check_job_key(job, key):
    if not job or not key:
        return False
    return hmac.compare_digest(job["key_hash"], qdb.hash_job_key(key))


def _create_job(run_id, model_id, engine):
    """Create a job for a newly inserted run; returns (job_id, raw key)."""
    now = datetime.now(timezone.utc)
    key = secrets.token_urlsafe(32)
    job_id = qdb.insert_job(
        DB_PATH, run_id, model_id, engine, qdb.hash_job_key(key), _job_stamp(now),
        _job_stamp(now + timedelta(hours=JOB_TTL_HOURS)),
    )
    return job_id, key


def _public_url():
    value = cloud.env_text("QANN_PUBLIC_URL") if cloud.ACTIVE else os.environ.get("QANN_PUBLIC_URL")
    return (value or request.host_url).rstrip("/")


def _read_log(path, after=0):
    events = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                try:
                    if int(record.get("i", 0)) >= after:
                        events.append(record)
                except (TypeError, ValueError):
                    continue
    except OSError:
        return []
    return events


def _job_command(job_id, key, api):
    return (
        "import qann\n"
        f'qann.train(api="{api}", job={job_id}, key="{key}")'
    )


def _app_command(job_id, key, api):
    return f'qann.app(api="{api}", job={job_id}, key="{key}")'


def _serve_command(job_id, key, api):
    return f'qann.serve(api="{api}", job={job_id}, key="{key}")'


def _log_next_index(path):
    last = -1
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict) and record.get("i") is not None:
                    try:
                        last = max(last, int(record["i"]))
                    except (TypeError, ValueError):
                        pass
    except OSError:
        return 0
    return last + 1


def _job_write_log(run_id, events):
    """Append events posted by the Colab worker with server-side indexes."""
    log_path = RUNS_DIR / str(run_id) / "log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    next_index = _log_next_index(log_path)
    written = 0
    with log_path.open("a", encoding="utf-8") as handle:
        for event in events:
            if not isinstance(event, dict):
                continue
            text = event.get("text")
            if text in (None, ""):
                continue
            record = {
                "i": next_index,
                "t": event.get("t") or time.strftime("%H:%M:%S"),
                "kind": event.get("kind") or "info",
                "text": str(text),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            next_index += 1
            written += 1
    return written


def _job_spec(run, job, model, version, dataset, contract):
    """The model spec the trainer needs, rebuilt exactly as a local run does."""
    engine = job["engine"]
    if engine == "yolo":
        spec = qy.normalize_spec(json.loads(model["spec_json"]))
        spec["classes"] = contract["classes"] or spec["classes"]
        spec["class_labels"] = contract["class_labels"]
    elif engine == "gan":
        spec = qg.normalize_spec(json.loads(model["spec_json"]))
        spec["input"]["width"] = int(contract.get("width") or spec["input"]["width"])
        spec["input"]["height"] = int(contract.get("height") or spec["input"]["height"])
        spec["input"]["channels"] = int(contract.get("channels") or spec["input"]["channels"])
    elif engine == "text":
        spec = qx.normalize_spec(json.loads(model["spec_json"]))
        spec["classes"] = contract["classes"] or spec["classes"]
        spec["class_labels"] = contract["class_labels"]
        length = int(contract.get("max_length") or 128)
        spec["input"]["max_length"] = length
        if spec["architecture"] == "bert":
            spec["bert"]["max_length"] = length
    else:
        spec = qm.normalize_spec(json.loads(model["spec_json"]))
    spec["version_id"] = version["id"]
    return spec


def _job_bundle(job, run):
    """Everything the trainer needs, as a ZIP with the data/ layout it expects."""
    engine = job["engine"]
    config = json.loads(run["config_json"])
    model = qdb.get_model(DB_PATH, job["model_id"])
    version = qdb.get_version(DB_PATH, run["version_id"])
    dataset = qdb.get_dataset(DB_PATH, run["dataset_id"])
    if model is None or version is None or dataset is None:
        raise ValueError("The model, version or dataset for this job no longer exists.")
    contract = _version_contract(version, dataset)
    spec = _job_spec(run, job, model, version, dataset, contract)
    dataset_row = {**dataset, "class_labels": contract["class_labels"]}
    meta = {
        "engine": engine,
        "job_id": job["id"],
        "run_id": run["id"],
        "model_id": job["model_id"],
        "version_id": version["id"],
        "config": config,
        "spec": spec,
        "dataset": dataset_row,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("job.json", json.dumps(meta))

        def add_file(path, arcname):
            if path.is_file():
                archive.writestr(arcname, path.read_bytes())

        def add_tree(root, arcroot):
            if not root.is_dir():
                return
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    archive.writestr(f"{arcroot}/{path.relative_to(root).as_posix()}",
                                     path.read_bytes())

        base = "data"
        add_file(VERSIONS_DIR / f"{version['id']}.json",
                 f"{base}/processed/versions/{version['id']}.json")
        if engine in ("cnn", "yolo", "gan"):
            add_file(UPLOAD_DIR / dataset["filename"],
                     f"{base}/uploads/{dataset['filename']}")
        if engine == "text":
            add_tree(VERSIONS_DIR / str(version["id"]),
                     f"{base}/processed/versions/{version['id']}")
        if engine == "yolo":
            add_tree(VERSIONS_DIR / str(version["id"]) / "dataset",
                     f"{base}/processed/versions/{version['id']}/dataset")
            weights = DATA_DIR / "weights" / f"{spec['architecture']}.pt"
            add_file(weights, f"{base}/weights/{spec['architecture']}.pt")
    return buf.getvalue()


def _job_auth(job_id, allow_expired=False):
    """Resolve a job and check the key header; returns (job, None) or (None, response)."""
    job = qdb.get_job(DB_PATH, job_id)
    if job is None:
        return None, (jsonify({"ok": False, "error": "No such job."}), 404)
    key = request.headers.get("X-Qann-Key") or ""
    if not key:
        body = request.get_json(silent=True) or {}
        key = body.get("key") or ""
    if not _check_job_key(job, key):
        return None, (jsonify({"ok": False, "error": "Invalid job key."}), 403)
    expires = _parse_stamp(job["expires_at"])
    if not allow_expired and expires is not None and expires < datetime.now(timezone.utc):
        return None, (jsonify({"ok": False, "error": "This job has expired."}), 410)
    return job, None


@app.route("/api/jobs/<int:job_id>/claim", methods=["POST"])
def api_job_claim(job_id):
    job, error = _job_auth(job_id)
    if error:
        return error
    effective = _job_status(job)
    if effective not in ("awaiting_worker", "stalled"):
        return jsonify({"ok": False, "error": f"This job is already {effective}."}), 409
    now = datetime.now(timezone.utc)
    lease = _job_stamp(now + timedelta(seconds=JOB_LEASE_SECONDS))
    worker = request.headers.get("X-Qann-Worker") or job.get("worker_json")
    qdb.update_job(DB_PATH, job_id, "claimed", lease, worker, _job_stamp(now))
    run = qdb.get_run(DB_PATH, job["run_id"])
    if run is not None and run["status"] == "queued":
        qdb.save_run(DB_PATH, run["id"], "running", run["state_json"],
                     run["results_json"], _job_stamp(now))
    return jsonify({"ok": True, "job_id": job_id, "run_id": job["run_id"],
                    "engine": job["engine"], "lease_seconds": JOB_LEASE_SECONDS})


@app.route("/api/jobs/<int:job_id>/bundle")
def api_job_bundle(job_id):
    job, error = _job_auth(job_id)
    if error:
        return error
    if job["status"] in ("completed", "failed"):
        return jsonify({"ok": False, "error": f"This job is already {job['status']}."}), 409
    run = qdb.get_run(DB_PATH, job["run_id"])
    if run is None:
        return jsonify({"ok": False, "error": "The run no longer exists."}), 404
    try:
        payload = _job_bundle(job, run)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 409
    return Response(
        payload,
        mimetype="application/zip",
        headers={"Content-Disposition": f'attachment; filename="qann-job-{job_id}.zip"'},
    )


@app.route("/api/jobs/<int:job_id>/state", methods=["POST"])
def api_job_state(job_id):
    job, error = _job_auth(job_id)
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    state = payload.get("state") or {}
    results = payload.get("results")
    events = payload.get("log") or []
    now = datetime.now(timezone.utc)
    run = qdb.get_run(DB_PATH, job["run_id"])
    if run is None:
        return jsonify({"ok": False, "error": "The run no longer exists."}), 404
    status = state.get("status") or run["status"]
    if status not in ("queued", "running", "completed", "failed"):
        status = run["status"]
    results_json = json.dumps(results) if results is not None else run["results_json"]
    qdb.save_run(DB_PATH, run["id"], status, json.dumps(state), results_json,
                 _job_stamp(now))
    written = _job_write_log(run["id"], events)
    job_status = job["status"]
    if job_status not in ("completed", "failed"):
        job_status = "training" if status in ("queued", "running") else job_status
    lease = _job_stamp(now + timedelta(seconds=JOB_LEASE_SECONDS))
    qdb.update_job(DB_PATH, job_id, job_status, lease, job["worker_json"],
                   _job_stamp(now))
    return jsonify({"ok": True, "status": status, "events": written})


@app.route("/api/jobs/<int:job_id>/finalize", methods=["POST"])
def api_job_finalize(job_id):
    job, error = _job_auth(job_id)
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    run = qdb.get_run(DB_PATH, job["run_id"])
    if run is None:
        return jsonify({"ok": False, "error": "The run no longer exists."}), 404
    status = payload.get("status") or "completed"
    if status not in ("completed", "failed"):
        status = "failed"
    results = payload.get("results")
    results_json = json.dumps(results) if results is not None else run["results_json"]
    try:
        state = json.loads(run["state_json"] or "{}")
    except ValueError:
        state = {}
    state["status"] = status
    state["phase"] = "complete" if status == "completed" else "failed"
    if status == "completed":
        state["progress"] = 1.0
        state["eta"] = 0.0
    if status == "failed" and payload.get("message"):
        state["message"] = str(payload["message"])
    now = _job_stamp()
    qdb.save_run(DB_PATH, run["id"], status, json.dumps(state), results_json, now)
    qdb.update_job(DB_PATH, job_id, "completed" if status == "completed" else "failed",
                   None, job["worker_json"], now)
    return jsonify({"ok": True, "status": status})


# -------------------------------------------------------- inference jobs
def _job_touch(job):
    """Keep a job lease alive while its Colab worker serves inference."""
    now = datetime.now(timezone.utc)
    lease = _parse_stamp(job.get("lease_until"))
    if lease is not None and lease > now + timedelta(minutes=5):
        return
    qdb.touch_job(
        DB_PATH, job["id"],
        _job_stamp(now + timedelta(seconds=JOB_LEASE_SECONDS)),
        _job_stamp(now + timedelta(hours=JOB_TTL_HOURS)),
        _job_stamp(now),
    )


@app.route("/api/jobs/<int:job_id>/infer/next")
def api_job_infer_next(job_id):
    job, error = _job_auth(job_id)
    if error:
        return error
    run = qdb.get_run(DB_PATH, job["run_id"])
    if run is None:
        return jsonify({"ok": False, "error": "The run no longer exists."}), 404
    if run["status"] != "completed":
        return jsonify({
            "ok": False,
            "error": f"Run {run['id']} is {run['status']} — finish training before serving inference.",
        }), 409
    _job_touch(job)
    now = _job_stamp()
    cutoff_now = datetime.now(timezone.utc)
    item = qdb.claim_next_inference(
        DB_PATH, job_id, now,
        waiting_cutoff=_job_stamp(cutoff_now - timedelta(minutes=10)),
        running_cutoff=_job_stamp(cutoff_now - timedelta(minutes=30)),
    )
    if item is None:
        return jsonify({"ok": True, "request": None})
    engine = job["engine"]
    try:
        config = json.loads(run["config_json"] or "{}")
    except ValueError:
        config = {}
    request = {
        "id": item["id"],
        "run_id": item["run_id"],
        "kind": item["kind"],
        "filename": item.get("filename") or "",
        "engine": engine,
        "text": item.get("text_value") or "",
    }
    if engine == "cnn":
        request["pipeline"] = _version_pipeline(run["version_id"]) or {}
    elif engine == "yolo":
        request["detection"] = config.get("detection") or {}
    return jsonify({"ok": True, "request": request})


@app.route("/api/jobs/<int:job_id>/infer/<int:request_id>/input")
def api_job_infer_input(job_id, request_id):
    job, error = _job_auth(job_id)
    if error:
        return error
    item = qdb.get_inference(DB_PATH, request_id)
    if item is None or int(item["job_id"]) != job_id:
        return jsonify({"ok": False, "error": "No such inference request."}), 404
    if item["kind"] != "image":
        return jsonify({"ok": False, "error": "This request has no image."}), 400
    path = INFER_DIR / f"{item['id']}.bin"
    if not path.is_file():
        return jsonify({"ok": False, "error": "The input image is gone."}), 404
    return Response(path.read_bytes(), mimetype="application/octet-stream")


@app.route("/api/jobs/<int:job_id>/infer/<int:request_id>/result", methods=["POST"])
def api_job_infer_result(job_id, request_id):
    job, error = _job_auth(job_id)
    if error:
        return error
    item = qdb.get_inference(DB_PATH, request_id)
    if item is None or int(item["job_id"]) != job_id:
        return jsonify({"ok": False, "error": "No such inference request."}), 404
    payload = request.get_json(silent=True) or {}
    ok = bool(payload.get("ok"))
    result = payload.get("result")
    result_json = None
    message = None
    if ok and isinstance(result, dict):
        result_json = json.dumps(result)
    else:
        ok = False
        message = str(payload.get("error")
                      or "The predictor could not score that input.")
    status = "done" if ok else "failed"
    now = _job_stamp()
    qdb.finish_inference(DB_PATH, request_id, status, result_json, message, now)
    try:
        (INFER_DIR / f"{item['id']}.bin").unlink(missing_ok=True)
    except Exception:  # noqa: BLE001 - keep the result even if cleanup fails
        pass
    _job_touch(job)
    return jsonify({"ok": True, "status": status})


# ------------------------------------------------------- library downloads

# Files that make up the local app (served as source, never as data).
APP_SOURCE_FILES = (
    "app.py",
    "qann_app/__init__.py", "qann_app/accounts.py", "qann_app/datasets.py",
    "qann_app/storage/__init__.py", "qann_app/storage/cloud.py",
    "qann_app/storage/db.py",
    "qann_app/specs/__init__.py", "qann_app/specs/detection_spec.py",
    "qann_app/specs/gan_spec.py",
    "qann_app/specs/model_spec.py", "qann_app/specs/text_spec.py",
    "qann_app/specs/detection_graphs.json",
    "qann_app/engines/__init__.py", "qann_app/engines/training.py",
    "qann_app/engines/inference.py",
    "qann_app/engines/gan_training.py", "qann_app/engines/gan_inference.py",
    "qann_app/engines/text_training.py", "qann_app/engines/text_inference.py",
    "qann_app/engines/detection_training.py",
    "qann_app/engines/detection_inference.py",
    "schema.sql", "requirements.txt", "pyproject.toml",
)
# The qann client package, so the downloaded app can serve /qann.zip as well.
QANN_LIBRARY_FILES = (
    "qann/__init__.py", "qann/__main__.py", "qann/client.py",
    "qann/local.py", "qann/serve.py", "qann/train.py",
)
# Files the qann library needs to run a training job on another machine.
TRAINER_SOURCE_FILES = (
    "qann_core/__init__.py", "qann_core/api_client.py", "qann_core/infer.py",
    "qann_core/train.py",
    "qann_app/__init__.py", "qann_app/datasets.py",
    "qann_app/storage/__init__.py", "qann_app/storage/cloud.py",
    "qann_app/storage/db.py",
    "qann_app/specs/__init__.py", "qann_app/specs/detection_spec.py",
    "qann_app/specs/gan_spec.py",
    "qann_app/specs/model_spec.py", "qann_app/specs/text_spec.py",
    "qann_app/specs/detection_graphs.json",
    "qann_app/engines/__init__.py", "qann_app/engines/training.py",
    "qann_app/engines/inference.py",
    "qann_app/engines/gan_training.py", "qann_app/engines/gan_inference.py",
    "qann_app/engines/text_training.py", "qann_app/engines/text_inference.py",
    "qann_app/engines/detection_training.py",
    "qann_app/engines/detection_inference.py",
    "requirements-colab.txt",
)
# Tables copied into the local SQLite DB by the qann library.
EXPORT_TABLES = ("projects", "datasets", "versions", "models", "runs")


def _source_bytes(name):
    if cloud.ACTIVE:
        import qann_source
        text = qann_source.FILES.get(name)
        if text is None:
            raise KeyError(name)
        return text.encode("utf-8")
    return (Path(app.root_path) / name).read_bytes()


def _template_static_files():
    if cloud.ACTIVE:
        import qann_assets
        files = {f"templates/{k}": v.encode("utf-8") for k, v in qann_assets.TEMPLATES.items()}
        files.update({f"static/{k}": v for k, v in qann_assets.STATIC.items()})
        return files
    root = Path(app.root_path)
    files = {}
    for path in sorted((root / "templates").glob("*.html")):
        files[f"templates/{path.name}"] = path.read_bytes()
    for path in sorted((root / "static").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            files["static/" + path.relative_to(root / "static").as_posix()] = path.read_bytes()
    return files


def _code_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in TRAINER_SOURCE_FILES:
            archive.writestr(name, _source_bytes(name))
    return buf.getvalue()


def _export_db_rows():
    tables = {}
    if cloud.ACTIVE:
        for name in EXPORT_TABLES:
            result = cloud.d1_execute(f"SELECT * FROM {name} ORDER BY id")
            tables[name] = result.get("rows") or []
        return tables
    import sqlite3
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        for name in EXPORT_TABLES:
            rows = conn.execute(f"SELECT * FROM {name} ORDER BY id").fetchall()
            tables[name] = [dict(row) for row in rows]
    finally:
        conn.close()
    return tables


def _app_zip():
    """app.py + modules + templates + data snapshot, for `qann.app`."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in APP_SOURCE_FILES + QANN_LIBRARY_FILES:
            archive.writestr(name, _source_bytes(name))
        for name, data in _template_static_files().items():
            archive.writestr(name, data)
        archive.writestr("qann-export/db.json", json.dumps(_export_db_rows()))
        if cloud.ACTIVE:
            for key in cloud.r2_list("data/"):
                if key == "data/qann.db":
                    continue
                data = cloud.r2_get(key)
                if data is not None:
                    archive.writestr(key, data)
        else:
            root = Path(DATA_DIR)
            for path in sorted(root.rglob("*")):
                if not path.is_file() or path.name == "qann.db":
                    continue
                archive.writestr("data/" + path.relative_to(root).as_posix(), path.read_bytes())
    return buf.getvalue()


def _qann_zip_bytes():
    """The pip-installable `qann` client package (this repo's qann/ folder)."""
    if cloud.ACTIVE:
        import qann_source
        return base64.b64decode(qann_source.QANN_ZIP_B64)
    root = Path(app.root_path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(root / "pyproject.toml", "pyproject.toml")
        for path in sorted((root / "qann").glob("*.py")):
            archive.write(path, f"qann/{path.name}")
    return buf.getvalue()


@app.route("/qann.zip")
def qann_zip():
    return Response(
        _qann_zip_bytes(),
        mimetype="application/zip",
        headers={"Content-Disposition": 'attachment; filename="qann.zip"'},
    )


@app.route("/api/jobs/<int:job_id>/code")
def api_job_code(job_id):
    job, error = _job_auth(job_id, allow_expired=True)
    if error:
        return error
    return Response(
        _code_zip(),
        mimetype="application/zip",
        headers={"Content-Disposition": f'attachment; filename="qann-code-{job_id}.zip"'},
    )


@app.route("/api/jobs/<int:job_id>/app")
def api_job_app(job_id):
    job, error = _job_auth(job_id, allow_expired=True)
    if error:
        return error
    return Response(
        _app_zip(),
        mimetype="application/zip",
        headers={"Content-Disposition": f'attachment; filename="qann-app-{job_id}.zip"'},
    )


# ------------------------------------------------------------------- training

def _start_detection_run(project, row, version, dataset):
    """Create a queued run and hand it to the YOLO worker subprocess."""
    spec = qy.normalize_spec(json.loads(row["spec_json"]))
    spec["version_id"] = version["id"]
    studio_href = _model_studio_href(row)
    contract = _version_contract(version, dataset)
    spec["classes"] = contract["classes"] or spec["classes"]
    spec["class_labels"] = contract["class_labels"]
    counts = contract["counts"]
    if not counts["train"]:
        flash(f"Version v{version['number']} has no training images.", "error")
        return redirect(studio_href)

    active = qdb.active_run_for_model(DB_PATH, row["id"])
    if active:
        flash("A run for this model is already in progress — this is its page.", "success")
        return redirect(url_for("run_page", run_id=active["id"]))

    data_root = _version_data_root(version)
    if data_root is None:
        flash("That version's extracted dataset is missing — regenerate it.", "error")
        return redirect(studio_href)
    imgsz = int(spec["input"]["imgsz"])
    entry = qy.model_entry(spec["architecture"]) or {}
    layers = int(qy.graph(spec["architecture"]).get("layers") or 0)
    display_name = f"{dataset['name']} · v{version['number']}"
    weights = DATA_DIR / "weights" / f"{spec['architecture']}.pt"
    has_weights = weights.exists() if not cloud.ACTIVE else False
    config = {
        "engine": "yolo",
        "model_id": row["id"],
        "model_name": spec["name"],
        "project_id": project["id"],
        "dataset_id": dataset["id"],
        "dataset_name": display_name,
        "version_id": version["id"],
        "version_name": f"v{version['number']}",
        "classes": spec["classes"],
        "class_labels": spec["class_labels"],
        "counts": counts,
        "layers": layers,
        "params": int(entry.get("params") or 0),
        "input": {"width": imgsz, "height": imgsz, "channels": 3, "imgsz": imgsz},
        "training": {**spec["training"], "loss": "box + cls + dfl"},
        "detection": spec,
        "data_root": str(data_root),
        "runs_dir": str(RUNS_DIR),
        "weights_path": str(weights) if has_weights else None,
    }
    initial = {
        "status": "queued",
        "phase": "queued",
        "message": "",
        "epoch": 0,
        "epochs": spec["training"]["epochs"],
        "batch": 0,
        "batches": 0,
        "progress": 0.0,
        "train_loss": None,
        "train_acc": None,
        "val_loss": None,
        "val_acc": None,
        "best_val_loss": None,
        "best_val_acc": None,
        "best_epoch": None,
        "elapsed": 0.0,
        "eta": None,
        "device": "cpu",
        "params": config["params"],
        "history": [],
        "stopped_early": False,
        "box_loss": None,
        "cls_loss": None,
        "dfl_loss": None,
        "mAP50": None,
        "mAP50_95": None,
        "model": {"name": spec["name"], "layers": layers},
        "dataset": {"name": display_name, "classes": spec["classes"],
                    "labels": spec["class_labels"]},
    }

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    run_id = qdb.insert_run(DB_PATH, project["id"], row["id"], dataset["id"],
                            version["id"], "queued", json.dumps(config),
                            json.dumps(initial), now)
    (RUNS_DIR / str(run_id)).mkdir(parents=True, exist_ok=True)
    if TRAIN_BACKEND == "colab":
        job_id, key = _create_job(run_id, row["id"], "yolo")
        return redirect(url_for("run_page", run_id=run_id, job=job_id, key=key))
    try:
        with (RUNS_DIR / str(run_id) / "worker.out").open("ab") as output:
            subprocess.Popen(
                [sys.executable, "-m", "qann_app.engines.detection_training",
                 "--db", str(DB_PATH), "--run-id", str(run_id)],
                cwd=str(app.root_path),
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except Exception as exc:  # noqa: BLE001 - show the failure on the run page
        initial["status"] = "failed"
        initial["phase"] = "failed"
        initial["message"] = f"The YOLO worker could not start: {exc}"
        qdb.save_run(DB_PATH, run_id, "failed", json.dumps(initial), None, now)
    return redirect(url_for("run_page", run_id=run_id))


def _start_generation_run(project, row, version, dataset):
    """Create a queued run and hand it to the GAN trainer thread."""
    spec = qg.normalize_spec(json.loads(row["spec_json"]))
    spec["version_id"] = version["id"]
    studio_href = _model_studio_href(row)
    contract = _version_contract(version, dataset)
    spec["input"]["width"] = int(contract.get("width") or spec["input"]["width"])
    spec["input"]["height"] = int(contract.get("height") or spec["input"]["height"])
    spec["input"]["channels"] = int(contract.get("channels") or spec["input"]["channels"])

    analysis = qg.analyze(spec, contract)
    if analysis["errors"]:
        flash(f"“{row['name']}” is not trainable yet — {analysis['errors'][0]['message']}",
              "error")
        return redirect(studio_href)
    counts = contract["counts"]
    if int(counts.get("train") or 0) < 2:
        flash(f"Version v{version['number']} has too few training images.", "error")
        return redirect(studio_href)
    if dataset["kind"] != "image_generation":
        flash("GAN models need a frozen image-generation version.", "error")
        return redirect(studio_href)

    active = qdb.active_run_for_model(DB_PATH, row["id"])
    if active:
        flash("A run for this model is already in progress — this is its page.", "success")
        return redirect(url_for("run_page", run_id=active["id"]))

    display_name = f"{dataset['name']} · v{version['number']}"
    latent = int(spec["gan"]["latent_dim"])
    config = {
        "engine": "gan",
        "modality": "image",
        "model_id": row["id"],
        "model_name": spec["name"],
        "project_id": project["id"],
        "dataset_id": dataset["id"],
        "dataset_name": display_name,
        "version_id": version["id"],
        "version_name": f"v{version['number']}",
        "architecture": spec["architecture"],
        "architecture_label": qg.architecture_label(spec),
        "gan": spec,
        "layers": analysis["layers"],
        "params": analysis["params"],
        "generator_params": analysis["generator_params"],
        "discriminator_params": analysis["discriminator_params"],
        "latent_dim": latent,
        "input": {
            "width": int(spec["input"]["width"]),
            "height": int(spec["input"]["height"]),
            "channels": int(spec["input"]["channels"]),
        },
        "training": spec["training"],
        "runs_dir": str(RUNS_DIR),
    }
    initial = {
        "status": "queued",
        "phase": "queued",
        "message": "",
        "modality": "image",
        "epoch": 0,
        "epochs": spec["training"]["epochs"],
        "batch": 0,
        "batches": 0,
        "progress": 0.0,
        "g_loss": None,
        "d_loss": None,
        "d_acc": None,
        "val_g_loss": None,
        "val_d_loss": None,
        "fool_rate": None,
        "real_score": None,
        "fake_score": None,
        "best_g_loss": None,
        "best_fool_rate": None,
        "best_epoch": None,
        "elapsed": 0.0,
        "eta": None,
        "device": "cpu",
        "params": analysis["params"],
        "generator_params": analysis["generator_params"],
        "discriminator_params": analysis["discriminator_params"],
        "history": [],
        "stopped_early": False,
        "model": {"name": spec["name"], "layers": analysis["layers"]},
        "dataset": {"name": display_name, "images": int(contract["counts"].get("train") or 0)
                    + int(contract["counts"].get("val") or 0)
                    + int(contract["counts"].get("test") or 0)},
    }

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    run_id = qdb.insert_run(DB_PATH, project["id"], row["id"], dataset["id"],
                            version["id"], "queued", json.dumps(config),
                            json.dumps(initial), now)
    (RUNS_DIR / str(run_id)).mkdir(parents=True, exist_ok=True)
    if TRAIN_BACKEND == "colab":
        job_id, key = _create_job(run_id, row["id"], "gan")
        return redirect(url_for("run_page", run_id=run_id, job=job_id, key=key))

    def persist(state, results):
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        qdb.save_run(DB_PATH, run_id, state.get("status") or "running",
                     json.dumps(state), results, stamp)

    try:
        from qann_app.engines import gan_training as qgt
        qgt.launch(
            run_id,
            spec,
            {**dataset, "class_labels": []},
            UPLOAD_DIR / dataset["filename"],
            VERSIONS_DIR / f"{version['id']}.json",
            RUNS_DIR,
            persist,
        )
    except Exception as exc:  # noqa: BLE001 - show the failure on the run page
        initial["status"] = "failed"
        initial["phase"] = "failed"
        initial["message"] = f"The GAN trainer could not start: {exc}"
        qdb.save_run(DB_PATH, run_id, "failed", json.dumps(initial), None, now)
    return redirect(url_for("run_page", run_id=run_id))


def _start_text_run(project, row, version, dataset):
    """Create a queued run and hand it to the text trainer thread."""
    spec = qx.normalize_spec(json.loads(row["spec_json"]))
    spec["version_id"] = version["id"]
    studio_href = _model_studio_href(row)
    contract = _version_contract(version, dataset)
    spec["classes"] = contract["classes"] or spec["classes"]
    spec["class_labels"] = contract["class_labels"]
    length = int(contract.get("max_length") or 128)
    spec["input"]["max_length"] = length
    if spec["architecture"] == "bert":
        spec["bert"]["max_length"] = length

    analysis = qx.analyze(spec, contract)
    if analysis["errors"] or analysis["warnings"]:
        message = (analysis["errors"][0]["message"] if analysis["errors"]
                   else analysis["warnings"][0])
        flash(f"“{row['name']}” is not trainable yet — {message}", "error")
        return redirect(studio_href)
    counts = contract["counts"]
    if not counts.get("train"):
        flash(f"Version v{version['number']} has no training examples.", "error")
        return redirect(studio_href)
    if not counts.get("val") or not counts.get("test"):
        flash(f"Version v{version['number']} needs validation and test examples — "
              "regenerate it.", "error")
        return redirect(studio_href)
    if dataset["kind"] != "text":
        flash("Text models need a frozen text classification version.", "error")
        return redirect(studio_href)

    active = qdb.active_run_for_model(DB_PATH, row["id"])
    if active:
        flash("A run for this model is already in progress — this is its page.", "success")
        return redirect(url_for("run_page", run_id=active["id"]))

    class_labels = contract["class_labels"]
    display_name = f"{dataset['name']} · v{version['number']}"
    tokenizer = contract.get("tokenizer") or "regex-word"
    tokenizer_label = ("WordPiece" if spec["architecture"] == "bert"
                       else "word-level tokens")
    analysis_run = analysis
    layers = int(analysis_run["layers"])
    params = int(analysis_run["params"])
    config = {
        "engine": "text",
        "modality": "text",
        "model_id": row["id"],
        "model_name": spec["name"],
        "project_id": project["id"],
        "dataset_id": dataset["id"],
        "dataset_name": display_name,
        "version_id": version["id"],
        "version_name": f"v{version['number']}",
        "classes": spec["classes"],
        "class_labels": class_labels,
        "architecture": spec["architecture"],
        "architecture_label": qx.architecture_label(spec),
        "text": spec,
        "layers": layers,
        "params": params,
        "input": {
            "max_length": length,
            "tokenizer": tokenizer,
            "tokenizer_label": tokenizer_label,
            "lowercase": bool(contract.get("lowercase", True)),
            "vocab_size": (int(contract.get("vocab_size") or 0)
                           if spec["architecture"] == "rnn" else None),
        },
        "training": spec["training"],
        "runs_dir": str(RUNS_DIR),
    }
    initial = {
        "status": "queued",
        "phase": "queued",
        "message": "",
        "modality": "text",
        "epoch": 0,
        "epochs": spec["training"]["epochs"],
        "batch": 0,
        "batches": 0,
        "progress": 0.0,
        "train_loss": None,
        "train_acc": None,
        "val_loss": None,
        "val_acc": None,
        "best_val_loss": None,
        "best_val_acc": None,
        "best_epoch": None,
        "elapsed": 0.0,
        "eta": None,
        "device": "cpu",
        "params": params,
        "history": [],
        "stopped_early": False,
        "model": {"name": spec["name"], "layers": layers},
        "dataset": {"name": display_name, "classes": spec["classes"],
                    "labels": class_labels},
    }

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    run_id = qdb.insert_run(DB_PATH, project["id"], row["id"], dataset["id"],
                            version["id"], "queued", json.dumps(config),
                            json.dumps(initial), now)
    (RUNS_DIR / str(run_id)).mkdir(parents=True, exist_ok=True)
    if TRAIN_BACKEND == "colab":
        job_id, key = _create_job(run_id, row["id"], "text")
        return redirect(url_for("run_page", run_id=run_id, job=job_id, key=key))

    def persist(state, results):
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        qdb.save_run(DB_PATH, run_id, state.get("status") or "running",
                     json.dumps(state), results, stamp)

    try:
        from qann_app.engines import text_training as qtt
        qtt.launch(
            run_id,
            spec,
            {**dataset, "class_labels": class_labels},
            VERSIONS_DIR / f"{version['id']}.json",
            VERSIONS_DIR / str(version["id"]),
            RUNS_DIR,
            persist,
        )
    except Exception as exc:  # noqa: BLE001 - show the failure on the run page
        initial["status"] = "failed"
        initial["phase"] = "failed"
        initial["message"] = f"The text trainer could not start: {exc}"
        qdb.save_run(DB_PATH, run_id, "failed", json.dumps(initial), None, now)
    return redirect(url_for("run_page", run_id=run_id))


@app.route("/models/<int:model_id>/train", methods=["POST"])
def start_training(model_id):
    row = qdb.get_model(DB_PATH, model_id)
    if row is None:
        flash("That model no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard", _anchor="models"))

    project = qdb.get_project(DB_PATH, row["project_id"])
    if project is None:
        flash("That model's project no longer exists.", "error")
        return redirect(url_for("dashboard", _anchor="models"))
    studio_href = _model_studio_href(row)
    version = qdb.get_version(DB_PATH, row["version_id"])
    dataset = qdb.get_dataset(DB_PATH, version["dataset_id"]) if version else None
    if version is None or dataset is None:
        flash("The dataset version this model was built on no longer exists.", "error")
        return redirect(url_for("project_models", project_id=row["project_id"]))
    if not _version_ready(version):
        flash(f"Version v{version['number']} has no frozen pipeline files — regenerate it.",
              "error")
        return redirect(url_for("project_preprocess", project_id=row["project_id"],
                                dataset=dataset["id"]))
    if _task_meta(project)["engine"] == "yolo":
        return _start_detection_run(project, row, version, dataset)
    if _task_meta(project)["engine"] == "gan":
        return _start_generation_run(project, row, version, dataset)
    if _task_meta(project)["engine"] == "text":
        return _start_text_run(project, row, version, dataset)

    spec = qm.normalize_spec(json.loads(row["spec_json"]))
    spec["version_id"] = row["version_id"]
    analysis = qm.analyze(spec)
    if analysis["errors"] or analysis["warnings"]:
        message = (analysis["errors"][0]["message"] if analysis["errors"]
                   else analysis["warnings"][0])
        flash(f"“{row['name']}” is not trainable yet — {message}", "error")
        return redirect(studio_href)
    if not dataset["kind"].startswith("image"):
        flash("Model Studio trains image classification networks only.", "error")
        return redirect(studio_href)

    active = qdb.active_run_for_model(DB_PATH, model_id)
    if active:
        flash("A run for this model is already in progress — this is its page.", "success")
        return redirect(url_for("run_page", run_id=active["id"]))

    contract = _version_contract(version, dataset)
    counts = contract["counts"]
    if not counts["train"]:
        flash(f"Version v{version['number']} has no training images.", "error")
        return redirect(studio_href)

    class_labels = contract["class_labels"]
    display_name = f"{dataset['name']} · v{version['number']}"
    config = {
        "model_id": model_id,
        "model_name": spec["name"],
        "project_id": row["project_id"],
        "dataset_id": dataset["id"],
        "dataset_name": display_name,
        "version_id": version["id"],
        "version_name": f"v{version['number']}",
        "classes": spec["classes"],
        "class_labels": class_labels,
        "layers": analysis["layers_count"],
        "params": analysis["total_params"],
        "input": spec["input"],
        "training": spec["training"],
    }
    initial = {
        "status": "queued",
        "phase": "queued",
        "message": "",
        "epoch": 0,
        "epochs": spec["training"]["epochs"],
        "batch": 0,
        "batches": 0,
        "progress": 0.0,
        "train_loss": None,
        "train_acc": None,
        "val_loss": None,
        "val_acc": None,
        "best_val_loss": None,
        "best_val_acc": None,
        "best_epoch": None,
        "elapsed": 0.0,
        "eta": None,
        "device": "cpu",
        "params": analysis["total_params"],
        "history": [],
        "stopped_early": False,
        "model": {"name": spec["name"], "layers": analysis["layers_count"]},
        "dataset": {"name": display_name, "classes": spec["classes"],
                    "labels": class_labels},
    }

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    run_id = qdb.insert_run(DB_PATH, row["project_id"], model_id, dataset["id"],
                            version["id"], "queued", json.dumps(config),
                            json.dumps(initial), now)
    if TRAIN_BACKEND == "colab":
        (RUNS_DIR / str(run_id)).mkdir(parents=True, exist_ok=True)
        job_id, key = _create_job(run_id, model_id, "cnn")
        return redirect(url_for("run_page", run_id=run_id, job=job_id, key=key))

    def persist(state, results):
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        qdb.save_run(DB_PATH, run_id, state.get("status") or "running",
                     json.dumps(state), results, stamp)

    from qann_app.engines import training as qt
    qt.launch(
        run_id,
        spec,
        {**dataset, "class_labels": class_labels},
        UPLOAD_DIR / dataset["filename"],
        VERSIONS_DIR / f"{version['id']}.json",
        RUNS_DIR,
        persist,
    )
    return redirect(url_for("run_page", run_id=run_id))


@app.route("/runs/<int:run_id>")
def run_page(run_id):
    run = qdb.get_run(DB_PATH, run_id)
    if run is None:
        flash("That run no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard", _anchor="models"))
    model = qdb.get_model(DB_PATH, run["model_id"])
    dataset = qdb.get_dataset(DB_PATH, run["dataset_id"]) if run["dataset_id"] else None
    job = qdb.get_job_for_run(DB_PATH, run_id)
    job_status = _job_status(job) if job else None
    job_snippet = None
    serve_snippet = None
    app_snippet = None
    if job is not None:
        shown_id = request.args.get("job", type=int)
        job_key = request.args.get("key") or ""
        if shown_id == job["id"] and job_key:
            api = _public_url()
            job_snippet = _job_command(job["id"], job_key, api)
            serve_snippet = _serve_command(job["id"], job_key, api)
            app_snippet = _app_command(job["id"], job_key, api)
    return render_template(
        "train.html",
        run=run,
        model=model,
        dataset=dataset,
        config=json.loads(run["config_json"]),
        state=json.loads(run["state_json"]),
        results=json.loads(run["results_json"]) if run["results_json"] else None,
        job=job,
        job_status=job_status,
        job_snippet=job_snippet,
        serve_snippet=serve_snippet,
        app_snippet=app_snippet,
        install_url=f"{_public_url()}/qann.zip",
        **_workspace(_project_for_run(run), "train"),
    )


@app.route("/runs/<int:run_id>/state")
def run_state(run_id):
    run = qdb.get_run(DB_PATH, run_id)
    if run is None:
        return jsonify({"error": "That run no longer exists."}), 404
    after = max(0, request.args.get("after", default=0, type=int) or 0)
    events = _read_log(RUNS_DIR / str(run_id) / "log.jsonl", after)
    next_index = after
    if events:
        next_index = int(events[-1].get("i", after)) + 1
    job = qdb.get_job_for_run(DB_PATH, run_id)
    return jsonify({
        "run_id": run["id"],
        "status": run["status"],
        "state": json.loads(run["state_json"]),
        "results": json.loads(run["results_json"]) if run["results_json"] else None,
        "log": events,
        "after": next_index,
        "job": ({"id": job["id"], "status": _job_status(job)} if job else None),
    })


# ----------------------------------------------------------------- inference

def _version_pipeline(version_id):
    """Read the frozen version's preprocessing recipe for checkpoint fallback."""
    if not version_id:
        return None
    try:
        payload = json.loads((VERSIONS_DIR / f"{version_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    gan = (payload.get("meta") or {}).get("gan") or {}
    if gan:
        resize = gan.get("resize") or {}
        return {
            "width": resize.get("width") or gan.get("image_size"),
            "height": resize.get("height") or gan.get("image_size"),
            "channels": gan.get("channels") or 3,
            "normalize": "tanh",
            "mean": None,
            "std": None,
        }
    image = (payload.get("meta") or {}).get("image") or {}
    resize = image.get("resize") or {}
    standard = image.get("standardize") or {}
    if not (resize or image.get("normalize")):
        return None
    return {
        "width": resize.get("width"),
        "height": resize.get("height"),
        "normalize": image.get("normalize"),
        "mean": standard.get("mean"),
        "std": standard.get("std"),
    }


def _cloud_text_sample(version):
    """Pick a held-out text example straight from the frozen version in R2."""
    path = VERSIONS_DIR / str(version["id"]) / "examples.jsonl"
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        raw = ""
    pools = {"train": [], "val": [], "test": []}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("split") in pools:
            pools[row["split"]].append(row)
    pool = pools["test"] or pools["val"] or pools["train"]
    if not pool:
        return jsonify({"ok": False, "error": "This version has no text examples to sample."}), 400
    row = random.choice(pool)
    labels = []
    try:
        labels = json.loads(version.get("classes_json") or "[]")
    except ValueError:
        labels = []
    index = row.get("label")
    label = (labels[index] if isinstance(index, int) and 0 <= index < len(labels)
             else str(index))
    return jsonify({
        "ok": True,
        "text": str(row.get("text") or ""),
        "label": label,
        "name": f"{row.get('split') or 'train'} example",
    })


def _cloud_image_sample(dataset, engine):
    """Pick one image from the uploaded ZIP stored in R2."""
    path = UPLOAD_DIR / dataset["filename"]
    try:
        archive = zipfile.ZipFile(path)
    except Exception:  # noqa: BLE001 - missing or unreadable archive
        return jsonify({"ok": False, "error": "The dataset archive could not be read."}), 400
    with archive:
        names = [name for name in archive.namelist()
                 if Path(name).suffix.lower() in qd.IMAGE_EXTS and "__MACOSX" not in name]
        picked, label = None, ""
        if engine == "yolo":
            for split in ("test", "val", "train"):
                candidates = []
                for name in names:
                    entry = qd._detection_entry(name)
                    if entry and entry[0] == "image" and entry[1] == split:
                        candidates.append(name)
                if candidates:
                    picked = sorted(candidates)[0]
                    label = "image"
                    break
        else:
            for split in ("test", "val", "train"):
                candidates = []
                for name in sorted(names):
                    got_split, cls = qd._split_and_class(name)
                    if got_split == split:
                        candidates.append((name, cls))
                if candidates:
                    picked, label = candidates[0]
                    break
        if picked is None:
            return jsonify({"ok": False, "error": "This archive has no images to sample."}), 400
        blob = archive.read(picked)
    suffix = Path(picked).suffix.lower()
    mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/png"
    encoded = base64.b64encode(blob).decode("ascii")
    return jsonify({
        "ok": True,
        "label": label,
        "name": Path(picked).name,
        "data_url": f"data:{mime};base64,{encoded}",
    })


def _colab_enabled():
    """Hosted Workers and the colab training backend hand inference to Colab."""
    return cloud.ACTIVE or TRAIN_BACKEND == "colab"


def _colab_description(run, config, engine, fallback=None):
    """Checkpoint contract rebuilt from the run config when the checkpoint is in Colab."""
    labels = [str(label) for label in (config.get("class_labels") or [])]
    try:
        state = json.loads(run["state_json"] or "{}")
    except ValueError:
        state = {}
    epoch = int(state.get("best_epoch") or state.get("epoch") or 0)
    if engine == "text":
        inp = config.get("input") or {}
        architecture = config.get("architecture") or "rnn"
        tokenizer = inp.get("tokenizer") or ("wordpiece" if architecture == "bert"
                                             else "regex-word")
        return {
            "classes": labels,
            "max_length": int(inp.get("max_length") or 128),
            "tokenizer": tokenizer,
            "tokenizer_label": inp.get("tokenizer_label") or (
                "WordPiece" if tokenizer == "wordpiece" else "word-level tokens"),
            "vocab_size": int(inp.get("vocab_size") or 0),
            "lowercase": bool(inp.get("lowercase", True)),
            "architecture": architecture,
            "architecture_label": config.get("architecture_label") or architecture.upper(),
            "epoch": epoch,
            "run_id": int(run["id"]),
            "embedded_pipeline": True,
        }
    if engine == "gan":
        inp = config.get("input") or {}
        return {
            "classes": [],
            "width": int(inp.get("width") or 64),
            "height": int(inp.get("height") or 64),
            "channels": int(inp.get("channels") or 3),
            "latent_dim": int(config.get("latent_dim") or 100),
            "epoch": epoch,
            "run_id": int(run["id"]),
            "architecture": "gan",
            "architecture_label": config.get("architecture_label") or "GAN",
            "embedded_pipeline": True,
            "gan": True,
        }
    if engine == "yolo":
        spec = config.get("detection") or {}
        inp = config.get("input") or {}
        training = config.get("training") or {}
        imgsz = int(inp.get("imgsz") or inp.get("width") or 640)
        return {
            "classes": labels,
            "width": imgsz,
            "height": imgsz,
            "channels": 3,
            "normalize": "letterbox",
            "conf": float(training.get("conf") or (spec.get("training") or {}).get("conf") or 0.25),
            "iou": float(training.get("iou") or (spec.get("training") or {}).get("iou") or 0.7),
            "epoch": epoch,
            "run_id": int(run["id"]),
            "embedded_pipeline": True,
            "detection": True,
        }
    inp = config.get("input") or {}
    fb = fallback or {}
    return {
        "classes": labels,
        "width": int(fb.get("width") or inp.get("width") or 28),
        "height": int(fb.get("height") or inp.get("height") or 28),
        "channels": int(fb.get("channels") or inp.get("channels") or 3),
        "normalize": fb.get("normalize") or "minmax",
        "epoch": epoch,
        "run_id": int(run["id"]),
        "embedded_pipeline": True,
    }


def _queue_inference(run, job, kind, filename=None, text_value=None, blob=None):
    """Store one input and wait for the Colab worker to score it."""
    if job is None:
        return jsonify({"ok": False,
                        "error": "This run has no Colab job — train it with qann.train first."}), 409
    expires = _parse_stamp(job.get("expires_at"))
    if expires is not None and expires < datetime.now(timezone.utc):
        return jsonify({"ok": False,
                        "error": "The Colab job for this run has expired — train the model "
                                 "again to get a new job."}), 410
    now = _job_stamp()
    request_id = qdb.insert_inference(DB_PATH, job["id"], run["id"], kind,
                                      filename, text_value, now)
    if blob is not None:
        path = INFER_DIR / f"{request_id}.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
    return jsonify({
        "ok": True,
        "pending": True,
        "request_id": request_id,
        "status_url": url_for("run_infer_status", run_id=run["id"], request_id=request_id),
    })


@app.route("/runs/<int:run_id>/predict", methods=["GET", "POST"])
def run_predict(run_id):
    run = qdb.get_run(DB_PATH, run_id)
    if run is None:
        flash("That run no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard", _anchor="models"))

    project = _project_for_run(run)
    engine = _task_meta(project)["engine"] if project else "cnn"
    dataset = qdb.get_dataset(DB_PATH, run["dataset_id"]) if run["dataset_id"] else None
    config = json.loads(run["config_json"])
    fallback = _version_pipeline(run["version_id"])
    colab_mode = _colab_enabled()
    job = qdb.get_job_for_run(DB_PATH, run_id) if colab_mode else None
    checkpoint = RUNS_DIR / str(run_id) / "model.pt"
    ready = run["status"] == "completed" and (checkpoint.exists() or job is not None)

    if request.method == "POST":
        if not ready:
            return jsonify({"ok": False,
                            "error": "This run has no checkpoint yet — wait for training to finish."}), 409
        if engine == "gan":
            payload = request.get_json(silent=True) if request.is_json else None
            payload = payload if isinstance(payload, dict) else {}
            try:
                count = int(payload.get("count", request.form.get("count")) or 8)
            except (TypeError, ValueError):
                count = 8
            count = max(1, min(16, count))
            seed_raw = payload.get("seed", request.form.get("seed"))
            seed = None
            if seed_raw not in (None, ""):
                try:
                    seed = int(seed_raw)
                except (TypeError, ValueError):
                    return jsonify({"ok": False,
                                    "error": "Seed must be a whole number."}), 400
            if colab_mode:
                return _queue_inference(run, job, "generate",
                                        text_value=json.dumps({"count": count,
                                                               "seed": seed}))
            from qann_app.engines import gan_inference as qgi
            try:
                result = qgi.generate(checkpoint, count=count, seed=seed)
            except qgi.GanInferenceError as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400
            except Exception as exc:  # noqa: BLE001 - keep the page informative
                return jsonify({"ok": False,
                                "error": f"This checkpoint could not generate images "
                                         f"({exc.__class__.__name__})."}), 500
            result["ok"] = True
            return jsonify(result)
        if engine == "text":
            payload = request.get_json(silent=True) if request.is_json else None
            text_value = (payload or {}).get("text") if isinstance(payload, dict) else None
            if text_value is None:
                text_value = request.form.get("text")
            if text_value is None or not str(text_value).strip():
                return jsonify({"ok": False, "error": "Enter some text to classify."}), 400
            if len(str(text_value)) > MAX_TEXT_CHARS:
                return jsonify({"ok": False,
                                "error": f"That text is longer than {MAX_TEXT_CHARS:,} "
                                         "characters — trim it first."}), 400
            if colab_mode:
                return _queue_inference(run, job, "text", text_value=str(text_value))
            from qann_app.engines import text_inference as qti
            try:
                result = qti.predict(checkpoint, text_value)
            except qti.TextInferenceError as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400
            except Exception as exc:  # noqa: BLE001 - keep the page informative
                return jsonify({"ok": False,
                                "error": f"This checkpoint could not score the text "
                                         f"({exc.__class__.__name__})."}), 500
            result["ok"] = True
            return jsonify(result)
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            return jsonify({"ok": False, "error": "Choose an image file to classify."}), 400
        blob = upload.stream.read(16 * 1024 * 1024 + 1)
        if len(blob) > 16 * 1024 * 1024:
            return jsonify({"ok": False,
                            "error": "That image is larger than 16 MB — resize it first."}), 413
        if colab_mode:
            return _queue_inference(run, job, "image", filename=upload.filename, blob=blob)
        if engine == "yolo":
            from qann_app.engines import detection_inference as qdi
            spec = config.get("detection") or {}
            try:
                result = qdi.predict(checkpoint, blob, spec)
            except qdi.DetectionError as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400
            except Exception as exc:  # noqa: BLE001 - keep the page informative
                return jsonify({"ok": False,
                                "error": f"This checkpoint could not score the image "
                                         f"({exc.__class__.__name__})."}), 500
        else:
            from qann_app.engines import inference as qi
            try:
                result = qi.predict(checkpoint, blob, fallback)
            except qi.InferenceError as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400
            except Exception as exc:  # noqa: BLE001 - keep the page informative
                return jsonify({"ok": False,
                                "error": f"This checkpoint could not score the image "
                                         f"({exc.__class__.__name__})."}), 500
        result["ok"] = True
        result["filename"] = upload.filename
        return jsonify(result)

    description = None
    if ready and not colab_mode:
        try:
            if engine == "yolo":
                from qann_app.engines import detection_inference as qdi
                spec = config.get("detection") or {}
                description = qdi.describe(checkpoint, spec)
            elif engine == "gan":
                from qann_app.engines import gan_inference as qgi
                description = qgi.describe(checkpoint)
            elif engine == "text":
                from qann_app.engines import text_inference as qti
                description = qti.describe(checkpoint)
            else:
                from qann_app.engines import inference as qi
                description = qi.describe(checkpoint, fallback)
        except Exception as exc:  # noqa: BLE001 - keep the page informative
            flash(str(exc), "error")
    if ready and description is None and colab_mode:
        description = _colab_description(run, config, engine, fallback)
    return render_template(
        "predict.html",
        run=run,
        model=qdb.get_model(DB_PATH, run["model_id"]),
        dataset=dataset,
        config=config,
        description=description,
        detection=engine == "yolo",
        text=engine == "text",
        generation=engine == "gan",
        ready=ready,
        colab=colab_mode,
        **_workspace(project, "test"),
    )


@app.route("/runs/<int:run_id>/infer/<int:request_id>")
def run_infer_status(run_id, request_id):
    item = qdb.get_inference(DB_PATH, request_id)
    if item is None or int(item["run_id"]) != run_id:
        return jsonify({"ok": False,
                        "error": "That inference request no longer exists."}), 404
    status = item["status"]
    if status == "done":
        try:
            result = json.loads(item["result_json"] or "{}")
        except ValueError:
            result = {}
        if not isinstance(result, dict):
            result = {}
        result["ok"] = True
        if item.get("filename"):
            result["filename"] = item["filename"]
        return jsonify({"ok": True, "status": "done", "result": result})
    if status == "failed":
        return jsonify({
            "ok": True,
            "status": "failed",
            "error": item.get("error") or "The predictor could not score that input.",
        })
    return jsonify({"ok": True, "status": status})


@app.route("/runs/<int:run_id>/sample")
def run_sample(run_id):
    run = qdb.get_run(DB_PATH, run_id)
    if run is None:
        return jsonify({"ok": False, "error": "That run no longer exists."}), 404
    if run["status"] != "completed":
        return jsonify({"ok": False, "error": "This run has not finished training."}), 409
    project = _project_for_run(run)
    engine = _task_meta(project)["engine"] if project else "cnn"
    dataset = qdb.get_dataset(DB_PATH, run["dataset_id"]) if run["dataset_id"] else None
    if dataset is None:
        return jsonify({"ok": False, "error": "The run's dataset is no longer available."}), 400
    if engine == "gan":
        return jsonify({"ok": False,
                        "error": "GAN runs generate new images from noise — use the Generate button."}), 400
    if engine == "text":
        version = qdb.get_version(DB_PATH, run["version_id"])
        if version is None:
            return jsonify({"ok": False, "error": "The frozen version is no longer available."}), 400
        if cloud.ACTIVE:
            return _cloud_text_sample(version)
        from qann_app.engines import text_inference as qti
        try:
            sample = qti.sample_text(VERSIONS_DIR / str(version["id"]))
        except qti.TextInferenceError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        return jsonify({
            "ok": True,
            "text": sample["text"],
            "label": sample["label"],
            "name": f"{sample['split']} example",
        })
    if cloud.ACTIVE:
        return _cloud_image_sample(dataset, engine)
    if engine == "yolo":
        from qann_app.engines import detection_inference as qdi
        version = qdb.get_version(DB_PATH, run["version_id"])
        root = _version_data_root(version)
        if root is None:
            return jsonify({"ok": False, "error": "The frozen dataset is missing on disk."}), 400
        try:
            sample = qdi.sample_image(root)
        except qdi.DetectionError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        encoded = base64.b64encode(sample["blob"]).decode("ascii")
        return jsonify({
            "ok": True,
            "detection": True,
            "label": sample["label"],
            "name": Path(sample["member"]).name,
            "ground_truth": sample["ground_truth"],
            "data_url": f"data:{sample['mime']};base64,{encoded}",
        })
    from qann_app.engines import inference as qi
    upload_path = UPLOAD_DIR / dataset["filename"]
    try:
        sample = qi.sample_image(upload_path)
    except qi.InferenceError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    encoded = base64.b64encode(sample["blob"]).decode("ascii")
    return jsonify({
        "ok": True,
        "label": sample["label"],
        "name": Path(sample["member"]).name,
        "data_url": f"data:{sample['mime']};base64,{encoded}",
    })


# ---------------------------------------------------------------- projects

@app.route("/projects", methods=["POST"])
def create_project():
    name = (request.form.get("name") or "").strip()
    task = request.form.get("task") or ""
    model_arch = (request.form.get("model_arch") or "").strip().lower() or None
    if not name:
        flash("Give the project a name — anything you'll recognize later.", "error")
        return redirect(url_for("dashboard"))
    if task not in TASKS:
        flash("Pick a project type: Image classification, Image generation, "
              "Object detection or Text classification.", "error")
        return redirect(url_for("dashboard"))
    choices = _model_choices(task)
    choice = next((item for item in choices if item["id"] == model_arch), None)
    if choices and choice is None:
        flash(f"Pick the model this {TASKS[task]['label']} project will train — "
              "its upload format and dataset are checked against it.", "error")
        return redirect(url_for("dashboard"))
    if choice is None:
        model_arch = None
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    project_id = qdb.insert_project(DB_PATH, name, task, created, model_arch,
                                    _current_user()["id"])
    label = TASKS[task]["label"]
    suffix = f" · {choice['name']}" if choice else ""
    flash(f"Project “{name}” created as {label}{suffix} — upload its first dataset.",
          "success")
    return redirect(url_for("project", project_id=project_id))


@app.route("/projects/<int:project_id>")
def project(project_id):
    row = qdb.get_project(DB_PATH, project_id)
    if row is None:
        flash("That project no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    stored = sum(r["size_bytes"] for r in qdb.list_datasets(DB_PATH, project_id))
    return _render_project(project_id, "project.html", "overview",
                           stored_str=human_size(stored))


@app.route("/projects/<int:project_id>/datasets")
def project_datasets(project_id):
    return _render_project(project_id, "project_datasets.html", "datasets")


@app.route("/projects/<int:project_id>/preprocess")
def project_preprocess(project_id):
    row = qdb.get_project(DB_PATH, project_id)
    if row is None:
        flash("That project no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    context = _workspace(row, "preprocess")
    selected_id = request.args.get("dataset", type=int)
    items = context["pipeline"]["datasets"]
    selected = next((item for item in items if item["id"] == selected_id), None)
    if selected is None and items:
        selected = items[0]

    versions = []
    next_number = None
    dataset_rows = {}
    if selected is not None:
        version_rows = qdb.list_versions(DB_PATH, dataset_id=selected["id"])
        dataset_rows[selected["id"]] = qdb.get_dataset(DB_PATH, selected["id"])
        versions = _version_views(version_rows, dataset_rows)
        next_number = qdb.next_version_number(DB_PATH, project_id)
    return render_template("project_preprocess.html", selected=selected,
                           versions=versions, next_number=next_number, **context)


@app.route("/projects/<int:project_id>/models")
def project_models(project_id):
    return _render_project(project_id, "project_models.html", "models")


@app.route("/projects/<int:project_id>/train")
def project_train(project_id):
    return _render_project(project_id, "project_train.html", "train")


@app.route("/projects/<int:project_id>/evaluate")
def project_evaluate(project_id):
    return _render_project(project_id, "project_evaluate.html", "evaluate")


@app.route("/projects/<int:project_id>/test")
def project_test(project_id):
    return _render_project(project_id, "project_test.html", "test")


@app.route("/projects/<int:project_id>/inference")
def project_inference(project_id):
    row = qdb.get_project(DB_PATH, project_id)
    if row is None:
        flash("That project no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    context = _workspace(row, "inference")
    checkpoints = context["pipeline"]["completed"]

    selected_id = request.args.get("run", type=int)
    selected = next((item for item in checkpoints if item["id"] == selected_id), None)
    if selected is None and checkpoints:
        selected = checkpoints[0]

    task = _task_meta(row)
    detection = (task["engine"] == "yolo")
    text = (task["engine"] == "text")
    generation = (task["engine"] == "gan")
    run = qdb.get_run(DB_PATH, selected["id"]) if selected else None
    if run is None:
        return render_template("project_inference.html", run=None, config=None,
                               description=None, detection=detection, text=text,
                               generation=generation, ready=False, dataset=None,
                               **context)

    dataset = qdb.get_dataset(DB_PATH, run["dataset_id"]) if run["dataset_id"] else None
    checkpoint = RUNS_DIR / str(run["id"]) / "model.pt"
    ready = run["status"] == "completed" and checkpoint.exists()
    description = None
    if ready and not cloud.ACTIVE:
        try:
            if detection:
                from qann_app.engines import detection_inference as qdi
                spec = json.loads(run["config_json"]).get("detection") or {}
                description = qdi.describe(checkpoint, spec)
            elif generation:
                from qann_app.engines import gan_inference as qgi
                description = qgi.describe(checkpoint)
            elif text:
                from qann_app.engines import text_inference as qti
                description = qti.describe(checkpoint)
            else:
                from qann_app.engines import inference as qi
                description = qi.describe(checkpoint, _version_pipeline(run["version_id"]))
        except Exception as exc:  # noqa: BLE001 - keep the page informative
            flash(str(exc), "error")
    return render_template(
        "project_inference.html",
        run=run,
        config=json.loads(run["config_json"]),
        dataset=dataset,
        description=description,
        detection=detection,
        text=text,
        generation=generation,
        ready=ready,
        **context,
    )


@app.route("/datasets/<int:dataset_id>")
def dataset_detail(dataset_id):
    row = qdb.get_dataset(DB_PATH, dataset_id)
    if row is None:
        flash("That dataset no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))

    # Archives uploaded before split detection read inside wrapper folders are
    # stored as plain image archives. Re-profile the stored ZIP once so the page
    # shows the real split/class layout instead of "N images".
    if row["kind"] == "image_archive":
        src = UPLOAD_DIR / row["filename"]
        if src.exists():
            kind, profile = qd.profile_dataset(src)
            if profile is not None and kind != row["kind"]:
                qdb.update_dataset_profile(DB_PATH, dataset_id, kind, qd.dumps_json(profile))
                row = qdb.get_dataset(DB_PATH, dataset_id)

    view = _dataset_views([row])[0]
    project = qdb.get_project(DB_PATH, row["project_id"]) if row["project_id"] else None
    profile = view["profile"]
    workspace = _workspace(project, "datasets")

    versions = _version_views(qdb.list_versions(DB_PATH, dataset_id=dataset_id), {row["id"]: row})
    version_ids = {version["id"] for version in versions}

    split_rows = []
    class_max = 0
    total_images = 0
    if view["kind"] in ("image_train_test", "image_generation", "detection_yolo", "text"):
        counts = profile.get("counts") or {}
        total_images = int(profile.get("total_images")
                           or profile.get("rows")
                           or profile.get("lines")
                           or sum(int(counts.get(k) or 0) for k in qd.SPLIT_ORDER))
        for key in qd.SPLIT_ORDER:
            n = int(counts.get(key) or 0)
            split_rows.append({
                "key": key,
                "label": qd.SPLIT_LABEL[key],
                "images": n,
                "pct": round(100 * n / total_images, 1) if total_images else 0.0,
            })
        if view["kind"] == "text":
            class_max = max((c.get("count") or 0)
                            for c in profile.get("class_balance") or []) or 0
        elif view["kind"] != "image_generation":
            class_max = max((c.get("total") or 0) for c in profile.get("classes") or []) or 0

    models = []
    for model in qdb.list_models(DB_PATH):
        if model["version_id"] in version_ids:
            try:
                spec = json.loads(model["spec_json"])
            except ValueError:
                spec = {}
            model["arch_label"] = _arch_label(spec)
            models.append(model)

    return render_template(
        "dataset.html",
        dataset=view,
        versions=versions,
        split_rows=split_rows,
        class_max=class_max,
        total_images=total_images,
        models=models,
        **workspace,
    )


@app.route("/projects/<int:project_id>/delete", methods=["POST"])
def delete_project(project_id):
    row = qdb.get_project(DB_PATH, project_id)
    if row is None:
        flash("That project no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    for ds in qdb.list_datasets(DB_PATH, project_id):
        (UPLOAD_DIR / ds["filename"]).unlink(missing_ok=True)
    for version in qdb.list_versions(DB_PATH, project_id=project_id):
        _delete_version_files(version["id"])
    for run in qdb.list_runs(DB_PATH, project_id=project_id):
        cloud.rmtree(RUNS_DIR / str(run["id"]), ignore_errors=True)
    qdb.delete_project(DB_PATH, project_id)
    flash(f"Project “{row['name']}” and its data, versions, models and runs deleted.",
          "success")
    return redirect(url_for("dashboard"))


@app.route("/projects/<int:project_id>/upload", methods=["GET", "POST"])
def project_upload(project_id):
    proj = qdb.get_project(DB_PATH, project_id)
    if proj is None:
        flash("That project no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    if request.method == "GET":
        return _render_project(project_id, "project_upload.html", "upload")
    back = lambda: redirect(url_for("project_upload", project_id=project_id))

    file = request.files.get("file")
    if file is None or not file.filename:
        flash("No file came through — choose a file and try again.", "error")
        return back()

    display_name = (request.form.get("name") or "").strip() or file.filename
    safe = _safe_filename(Path(file.filename).name)
    ext = Path(safe).suffix.lower()

    task = _task_meta(proj)
    model = _project_model_choice(proj)
    if ext not in task["exts"]:
        wanted = " or ".join(sorted(task["exts"]))
        flash(f"“{ext or safe}” doesn't fit a {task['label']} project — upload {wanted}.",
              "error")
        return back()
    limit = 64 * 1024 * 1024 if task["engine"] in ("cnn", "text") else qd.CAP
    if request.content_length and request.content_length > limit:
        flash(f"That upload is larger than the {human_size(limit)} cap for this "
              f"project type — split it or trim it first.", "error")
        return back()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    dst = UPLOAD_DIR / f"{stamp}_{secrets.token_hex(4)}_{safe}"
    payload = file.read()
    dst.write_bytes(payload)
    size = len(payload)

    kind, profile = qd.profile_dataset(dst, task=task["id"])
    if task["modality"] in ("image", "text"):
        # The project's model fixes the layout: a classifier reads train/<class>/
        # folders, YOLO26 reads images+labels, text reads labelled rows/lines.
        # Anything else is rejected here, before it can be frozen into a version
        # the model cannot train on.
        raw_kind = qd.detect_kind(dst)
        problem = _dataset_layout_error(task, model, raw_kind, kind, profile or {})
        if problem:
            flash(problem, "error")
            dst.unlink()
            return back()
    if profile is None:
        hint = _upload_contract(task, model)["format"]
        flash(f"The file uploaded fine, but it could not be profiled — {hint}.", "error")
        dst.unlink()
        return back()

    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    dataset_id = qdb.insert_dataset(
        DB_PATH, project_id, display_name, dst.name, kind, size,
        qd.dumps_json(profile), created,
    )
    flash(f"Profiled “{display_name}” — {qd.summarize(profile, kind)}. "
          f"Freeze its first version next.", "success")
    return redirect(url_for("project_preprocess", project_id=project_id,
                            dataset=dataset_id))


@app.route("/datasets/<int:dataset_id>/delete", methods=["POST"])
def delete_dataset(dataset_id):
    row = qdb.get_dataset(DB_PATH, dataset_id)
    if row is None:
        flash("That dataset no longer exists — it may have been deleted.", "error")
        return redirect(url_for("dashboard"))
    project_id = row["project_id"]

    versions = qdb.list_versions(DB_PATH, dataset_id=dataset_id)
    version_ids = {version["id"] for version in versions}
    for model in qdb.list_models(DB_PATH):
        if model["version_id"] not in version_ids:
            continue
        for run in qdb.list_runs(DB_PATH, model_id=model["id"]):
            cloud.rmtree(RUNS_DIR / str(run["id"]), ignore_errors=True)
        qdb.delete_model(DB_PATH, model["id"])
    for version in versions:
        _delete_version_files(version["id"])
    (UPLOAD_DIR / row["filename"]).unlink(missing_ok=True)
    qdb.delete_dataset(DB_PATH, dataset_id)
    flash(f"Dataset “{row['name']}” and its versions deleted.", "success")
    return redirect(url_for("project_datasets", project_id=project_id))


def _safe_filename(name):
    keep = [c for c in name if c.isalnum() or c in "._- "]
    return ("".join(keep)).strip().replace(" ", "_") or "dataset"


@app.route("/datasets/<int:dataset_id>/versions", methods=["POST"])
def prepare_dataset(dataset_id):
    """Freeze a new, immutable version of a dataset."""
    row = qdb.get_dataset(DB_PATH, dataset_id)
    if row is None:
        flash("That dataset no longer exists — it may have been removed.", "error")
        return redirect(url_for("dashboard"))
    back = redirect(url_for("project_preprocess", project_id=row["project_id"],
                            dataset=row["id"]))

    kind = row["kind"]
    profile = json.loads(row["profile_json"])
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    number = qdb.next_version_number(DB_PATH, row["project_id"])
    name = f"{row['name']} · v{number}"
    version_id = qdb.insert_version(
        DB_PATH, row["project_id"], row["id"], number, name,
        "{}", "{}", "[]", "{}", created,
    )
    meta_path = VERSIONS_DIR / f"{version_id}.json"

    try:
        if kind == "image_generation":
            cfg = {
                "image_size": request.form.get("image_size"),
                "channels": request.form.get("channels"),
            }
            src = UPLOAD_DIR / row["filename"]
            qd.prepare_generation(src, meta_path, cfg)
        elif kind == "image_train_test":
            cfg = {
                "resize_width": request.form.get("resize_width"),
                "resize_height": request.form.get("resize_height"),
                "normalize": request.form.get("normalize") or "none",
                "aug_fliph": request.form.get("aug_fliph"),
                "aug_rot15": request.form.get("aug_rot15"),
                "aug_shift10": request.form.get("aug_shift10"),
            }
            if cfg["normalize"] == "none" and not any(
                cfg.get(k) for k in ("aug_fliph", "aug_rot15", "aug_shift10")
            ):
                raise ValueError("Pick at least one preprocessing step.")
            src = UPLOAD_DIR / row["filename"]
            qd.prepare_image(src, meta_path, cfg)
        elif kind == "detection_yolo":
            cfg = {
                "imgsz": request.form.get("imgsz"),
                "augment": request.form.get("augment") or "standard",
                "val_pct": request.form.get("val_pct"),
            }
            src = UPLOAD_DIR / row["filename"]
            qd.prepare_detection(src, VERSIONS_DIR / str(version_id) / "dataset",
                                 meta_path, cfg, extract=not cloud.ACTIVE)
        elif kind == "tabular":
            steps = [s for s in qd.STEPS if request.form.get(s)]
            if not steps:
                raise ValueError("Pick at least one preprocessing step.")
            src = UPLOAD_DIR / row["filename"]
            qd.prepare_tabular(src, VERSIONS_DIR / f"{version_id}.csv", meta_path, steps)
        elif kind == "text":
            cfg = {
                "max_length": request.form.get("max_length"),
                "min_freq": request.form.get("min_freq"),
                "vocab_size": request.form.get("vocab_size"),
                "lowercase": request.form.get("lowercase"),
            }
            src = UPLOAD_DIR / row["filename"]
            qd.prepare_text(src, meta_path, cfg)
        else:
            raise ValueError("This archive has no train/<class>/ split layout — "
                             "repackage it before freezing a version.")

        meta = json.loads(meta_path.read_text())
        stats = dict(meta.get("stats") or {})
        counts = stats.get("counts") or profile.get("counts") or profile.get("split") or {}
        images = int(profile.get("total_images")
                     or (profile.get("rows") if kind in ("tabular", "text") else 0)
                     or (profile.get("lines") if kind == "text" else 0)
                     or sum(int(counts.get(k) or 0) for k in ("train", "val", "test")))
        labels = list(stats.get("class_labels") or profile.get("class_labels") or [])
        if not labels and profile.get("class_balance"):
            labels = [str(item["value"]) for item in profile["class_balance"]]

        qdb.update_version_assets(
            DB_PATH, version_id,
            json.dumps(stats),
            json.dumps(counts),
            json.dumps(labels),
            json.dumps({"kind": kind, "images": images, "counts": counts, **stats}),
        )
    except Exception as exc:  # noqa: BLE001 - report the failed pipeline verbatim
        qdb.delete_version(DB_PATH, version_id)
        _delete_version_files(version_id)
        flash(f"Version v{number} could not be frozen: {exc}", "error")
        return back

    flash(f"Froze v{number} of “{row['name']}” — this snapshot now feeds models and runs.",
          "success")
    return back


@app.errorhandler(413)
def too_large(_e):
    flash("That file exceeds this project type's upload cap — trim it or host the "
          "full set on a workstation.", "error")
    return redirect(url_for("dashboard"))


# ---------------------------------------------------------------- landing page

WORKFLOW = [
    ("Create a project", "Choose Image classification, Image generation, Object detection or Text classification. The project type fixes which files it accepts and which models it can build."),
    ("Upload", "CSV, image archives (ZIP), or plain text. QANN detects the data type and reports shape, dtypes, and class balance."),
    ("Freeze a version", "Resize, normalization, augmentation and split are saved as an immutable dataset version — the exact snapshot a model trains on."),
    ("Build", "Add, remove, and configure layers on a visual canvas. Out-of-shape architectures are rejected before any GPU time is spent."),
    ("Train", "Choose loss, optimizer, learning rate, batch size, epochs, and early stopping. Loss and accuracy update epoch by epoch."),
    ("Evaluate", "Metrics and plots suited to the task, computed on the test set. The final checkpoint is saved."),
    ("Infer", "Send a new image, a line of text, or a row of values; get a prediction with its confidence."),
]

ARCHITECTURES = [
    ("Image classification", "CNN, ResNet, DenseNet, VGG, MobileNet, Vision Transformer (ViT)"),
    ("Object detection", "Faster R-CNN, YOLO, Detectron"),
    ("Instance segmentation", "Mask R-CNN"),
    ("Image generation", "GAN"),
    ("Text classification & sentiment", "RNN, LSTM, BERT, Transformers"),
    ("Text-to-text & generation", "T5, Transformers"),
    ("Baseline experiments", "MLP (Multi-Layer Perceptron)"),
]

METRICS = [
    ("Classification", "Accuracy, precision, recall, F1-score, confusion matrix"),
    ("Regression", "MAE, RMSE"),
    ("Detection & segmentation", "mAP"),
    ("Language tasks", "Perplexity"),
    ("Every run", "Time per epoch, inference latency, memory usage"),
]

TARGETS = [
    ("MNIST", "Image classification", "Small CNN", "≥ 98%"),
    ("CIFAR-10", "Image classification", "User-built CNN", "75 – 85%"),
    ("IMDb", "Sentiment analysis", "LSTM", "≥ 85%"),
]

STACK = ["Flask", "PyTorch", "pandas", "scikit-learn", "Chart.js", "Plotly"]

TEAM = ["Ahsan Nadir", "Farheen Zahra", "Shaloona Mary", "Kashaf Fatima"]

REFERENCES = [
    ("PyTorch documentation", "https://docs.pytorch.org/docs/stable/"),
    ("Flask documentation", "https://flask.palletsprojects.com/"),
    ("pandas documentation", "https://pandas.pydata.org/docs/"),
]


@app.route("/")
def index():
    return render_template(
        "index.html",
        workflow=WORKFLOW,
        architectures=ARCHITECTURES,
        metrics=METRICS,
        targets=TARGETS,
        stack=STACK,
        team=TEAM,
        references=REFERENCES,
    )


if __name__ == "__main__":
    app.run(debug=True)
