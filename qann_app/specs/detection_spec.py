"""QANN detection specs — YOLO26 model choices and the training contract.

Detection does not go through Model Studio: the graph is the published YOLO26
network, so the spec records which size is fine-tuned and how, not a layer list.
The same `models` table stores it; `spec_json["engine"] == "ultralytics"` is what
routes a model to the detection trainer instead of the CNN trainer.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..datasets import DETECT_AUGMENTATION

ENGINE = "ultralytics"
TASK = "detect"

# Published COCO numbers from the Ultralytics YOLO26 table. Latency is CPU ONNX
# at 640 px, which is the number that matters on this machine (no CUDA).
YOLO_MODELS = (
    {
        "id": "yolo26n",
        "name": "YOLO26n",
        "params": 2_400_000,
        "params_str": "2.4M",
        "map50_95": "40.9",
        "cpu_ms": "38.9",
        "note": "fastest — the default on CPU",
    },
    {
        "id": "yolo26s",
        "name": "YOLO26s",
        "params": 9_500_000,
        "params_str": "9.5M",
        "map50_95": "48.6",
        "cpu_ms": "87.2",
        "note": "balanced small model",
    },
    {
        "id": "yolo26m",
        "name": "YOLO26m",
        "params": 20_400_000,
        "params_str": "20.4M",
        "map50_95": "53.1",
        "cpu_ms": "220.0",
        "note": "needs a GPU for practical runs",
    },
    {
        "id": "yolo26l",
        "name": "YOLO26l",
        "params": 24_800_000,
        "params_str": "24.8M",
        "map50_95": "55.0",
        "cpu_ms": "286.2",
        "note": "large — GPU recommended",
    },
    {
        "id": "yolo26x",
        "name": "YOLO26x",
        "params": 55_700_000,
        "params_str": "55.7M",
        "map50_95": "57.5",
        "cpu_ms": "525.8",
        "note": "largest — GPU recommended",
    },
)

MODEL_IDS = tuple(model["id"] for model in YOLO_MODELS)
OPTIMIZERS = ("auto", "SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp")

DEFAULT_TRAINING = {
    "epochs": 50,
    "batch_size": 8,
    "patience": 15,
    "optimizer": "auto",
    "lr": 0.0,
    "augment": "standard",
    "conf": 0.25,
    "iou": 0.7,
    "seed": 7,
    "workers": 2,
}


def model_entry(model_id):
    return next((model for model in YOLO_MODELS if model["id"] == model_id), None)


def _int(value, default, lo, hi):
    try:
        out = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, out))


def _float(value, default, lo, hi):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out:
        return default
    return max(lo, min(hi, out))


def _pick(value, options, default):
    return value if value in options else default


def _imgsz(value, default=640):
    size = _int(value, default, 64, 1280)
    return max(64, min(1280, int(round(size / 32.0)) * 32))


def normalize_spec(raw):
    """Coerce a detection model payload into a complete, safe spec."""
    raw = raw if isinstance(raw, dict) else {}
    architecture = str(raw.get("architecture") or "yolo26n").strip().lower()
    if architecture not in MODEL_IDS:
        architecture = "yolo26n"

    source = raw.get("input") if isinstance(raw.get("input"), dict) else {}
    training = raw.get("training") if isinstance(raw.get("training"), dict) else {}
    labels = raw.get("class_labels")
    labels = [str(label) for label in labels] if isinstance(labels, list) else []

    version_id = raw.get("version_id")
    try:
        version_id = int(version_id) if version_id not in (None, "", 0) else None
    except (TypeError, ValueError):
        version_id = None

    return {
        "name": str(raw.get("name") or "").strip()[:80] or "Untitled YOLO26",
        "engine": ENGINE,
        "task": TASK,
        "architecture": architecture,
        "version_id": version_id,
        "classes": _int(raw.get("classes"), len(labels) or 1, 1, 10000),
        "class_labels": labels,
        "input": {
            "imgsz": _imgsz(source.get("imgsz"), 640),
            "channels": 3,
        },
        "weights": f"{architecture}.pt",
        "training": {
            "epochs": _int(training.get("epochs"), 50, 1, 1000),
            "batch_size": _int(training.get("batch_size"), 8, 1, 128),
            "patience": _int(training.get("patience"), 15, 0, 100),
            "optimizer": _pick(str(training.get("optimizer") or "auto"),
                               OPTIMIZERS, "auto"),
            "lr": round(_float(training.get("lr"), 0.0, 0.0, 1.0), 6),
            "augment": _pick(str(training.get("augment") or "standard"),
                             tuple(DETECT_AUGMENTATION), "standard"),
            "conf": round(_float(training.get("conf"), 0.25, 0.01, 0.99), 2),
            "iou": round(_float(training.get("iou"), 0.7, 0.1, 0.95), 2),
            "seed": _int(training.get("seed"), 7, 0, 2 ** 31 - 1),
            "workers": _int(training.get("workers"), 2, 0, 16),
        },
    }


def default_spec(classes=1, class_labels=None, version_id=None):
    return normalize_spec({
        "name": "YOLO26n detector",
        "version_id": version_id,
        "classes": classes,
        "class_labels": class_labels or [],
    })


def summary(spec):
    entry = model_entry(spec.get("architecture")) or YOLO_MODELS[0]
    data = graph(entry["id"])
    return {
        "params": int(entry["params"]),
        "macs": 0,
        "layers": int(data.get("layers") or 0),
        "output": "boxes",
        "warnings": 0,
    }


def architecture_label(spec):
    entry = model_entry((spec or {}).get("architecture"))
    return entry["name"] if entry else "YOLO26"


def catalog(classes=1):
    """Published YOLO26 sizes with the layer count of each fixed graph."""
    cards = []
    for entry in YOLO_MODELS:
        item = dict(entry)
        item["layers"] = int(graph(entry["id"]).get("layers") or 0)
        item["classes"] = classes
        cards.append(item)
    return cards


_GRAPH_CACHE = None
STAGE_LABELS = (("backbone", "Backbone"), ("neck", "Neck"), ("head", "Detect head"))
FAMILIES = {
    "Conv": "conv",
    "C3k2": "res",
    "SPPF": "pool",
    "C2PSA": "act",
    "Upsample": "norm",
    "Concat": "norm",
    "Detect": "linear",
}


def _graphs():
    """Static YOLO26 layer maps, generated from the Ultralytics model configs."""
    global _GRAPH_CACHE
    if _GRAPH_CACHE is None:
        path = Path(__file__).with_name("detection_graphs.json")
        try:
            _GRAPH_CACHE = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Cloudflare Workers have no filesystem: read the copy embedded in
            # the generated qann_source module used by the staged Worker.
            data = {}
            try:
                import qann_source
            except ImportError:
                qann_source = None
            if qann_source is not None:
                raw = qann_source.FILES.get("qann_app/specs/detection_graphs.json")
                if raw:
                    try:
                        data = json.loads(raw)
                    except ValueError:
                        data = {}
            _GRAPH_CACHE = data
    return _GRAPH_CACHE


def graph(architecture):
    data = _graphs()
    return data.get(architecture) or data.get("yolo26n") or {}


def format_params(value):
    value = int(value or 0)
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}".rstrip("0").rstrip(".") + "M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}".rstrip("0").rstrip(".") + "k"
    return str(value)


def graph_view(spec):
    """Layer cards, stage budgets and metadata for the detection Model Studio."""
    spec = spec or {}
    architecture = str(spec.get("architecture") or "yolo26n")
    data = graph(architecture)
    imgsz = int((spec.get("input") or {}).get("imgsz") or 640)
    scale = imgsz / 640.0

    nodes = []
    for raw in data.get("nodes") or []:
        index = int(raw.get("i") or 0)
        shape = raw.get("shape") or {}
        if shape.get("kind") == "boxes":
            grid = [int(g[0]) for g in (shape.get("grid") or []) if g]
            sides = [max(1, int(round(side * scale))) for side in grid]
            shape_text = "boxes · " + " · ".join(f"{side}×{side}" for side in sides)
            shape_kind, shape_c, shape_side, shape_grid = "boxes", 0, 0, grid
        else:
            dims = shape.get("shape") or [0, 0, 0]
            channels = int(dims[0]) if dims else 0
            side = int(dims[1]) if len(dims) > 1 else 0
            scaled = max(1, int(round(side * scale)))
            shape_text = f"{channels}×{scaled}×{scaled}"
            shape_kind, shape_c, shape_side, shape_grid = "tensor", channels, side, []

        sources = []
        for source in raw.get("from") or [-1]:
            source = int(source)
            source = index - 1 if source == -1 else source
            sources.append("image" if source < 0 else f"{source:02d}")
        expected = f"{index - 1:02d}" if index > 0 else "image"
        branch = len(sources) > 1 or (bool(sources) and sources[0] != expected)

        nodes.append({
            "index": f"{index:02d}",
            "type": raw.get("type") or "",
            "family": FAMILIES.get(raw.get("type"), "linear"),
            "detail": raw.get("detail") or "",
            "shape_text": shape_text,
            "shape_kind": shape_kind,
            "shape_c": shape_c,
            "shape_side": shape_side,
            "shape_grid": shape_grid,
            "params_str": format_params(raw.get("params")),
            "leaves": int(raw.get("leaves") or 0),
            "from_text": ", ".join(sources),
            "branch": branch,
            "stage": raw.get("stage") or "backbone",
        })

    total_params = sum(int(raw.get("params") or 0) for raw in data.get("nodes") or []) or 1
    stages = []
    for key, label in STAGE_LABELS:
        group = [node for node in nodes if node["stage"] == key]
        if not group:
            continue
        stage_params = 0
        for raw in data.get("nodes") or []:
            if raw.get("stage") == key:
                stage_params += int(raw.get("params") or 0)
        output = "P3/P4/P5 boxes" if key == "head" else group[-1]["shape_text"]
        stages.append({
            "id": key,
            "name": label,
            "nodes": group,
            "blocks": len(group),
            "layers": sum(node["leaves"] for node in group),
            "params_str": format_params(stage_params),
            "share": round(100.0 * stage_params / total_params, 1),
            "output": output,
        })

    params = int(data.get("params") or sum(node["params"] for node in nodes))
    return {
        "id": data.get("id") or architecture,
        "name": data.get("name") or architecture_label(spec),
        "layers": int(data.get("layers") or len(nodes)),
        "params": params,
        "params_str": format_params(params),
        "gflops": data.get("gflops") or 0,
        "imgsz": imgsz,
        "classes": int(spec.get("classes") or 0),
        "nodes": nodes,
        "stages": stages,
        "output_text": next((node["shape_text"] for node in nodes
                            if node["type"] == "Detect"), "boxes"),
    }


def meta_label(spec):
    entry = model_entry(spec.get("architecture")) or YOLO_MODELS[0]
    size = int((spec.get("input") or {}).get("imgsz") or 640)
    return (f"{entry['params_str']} params · {size}px · "
            f"{int(spec.get('classes') or 0)} classes")
