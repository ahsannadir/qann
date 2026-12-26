"""QANN training engine — runs a saved CNN spec on a prepared image dataset.

A run is a background thread owned by the dev server. It appends one JSON event
per line to ``data/runs/<id>/log.jsonl``, keeps the best-val checkpoint in
``data/runs/<id>/model.pt``, and hands its live state to ``on_state``, which the
app persists so the training page can poll it without holding a request open.

The dataset's preprocessing pipeline (resize, normalization, augmentation) is
applied here, at training time, exactly as ``datasets.prepare_image`` records it.
"""

from __future__ import annotations

import io
import json
import math
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

from .. import datasets as qd

try:  # the web app boots without the engine; starting a run explains what is missing
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - depends on the environment
    torch = None
    nn = None

CACHE_LIMIT_BYTES = 320 * 1024 * 1024
EVAL_BATCH = 128


class TrainingError(RuntimeError):
    """A run cannot start or had to stop — the message is shown to the user."""


# --------------------------------------------------------------------- logging

def _clock(seconds):
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m {rest}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


class RunLog:
    """Append-only JSONL log; the page tails it by index."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.index = 0

    def write(self, text, kind="info"):
        record = {"i": self.index, "t": time.strftime("%H:%M:%S"), "kind": kind, "text": text}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.index += 1


def read_log(path: Path, after=0):
    """Events with an index >= `after`; the poller passes the next index back."""
    events = []
    try:
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if int(record.get("i", 0)) >= after:
                    events.append(record)
    except OSError:
        return []
    return events


# ---------------------------------------------------------------- dataset load

def _scan_entries(zip_path: Path):
    """Split the archive into train/val/test lists of (member, class) tuples.

    Uses the same folder grammar as profiling, so a ZIP laid out as
    `train/<class>/x.jpg` (optionally inside one wrapper folder) reads the same
    way here as it does on the dataset page.
    """
    entries = {"train": [], "val": [], "test": []}
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            split, cls = qd._split_and_class(info.filename)
            if split is None:
                continue
            entries[split].append((info.filename, cls))
    for split in entries:
        entries[split].sort(key=lambda item: item[0])
    return entries


def _carve(source, fraction, seed):
    """Move a deterministic slice of `source` out, returning (kept, carved)."""
    if len(source) < 2:
        return source, []
    take = max(1, int(round(len(source) * fraction)))
    take = min(take, len(source) - 1)
    rng = np.random.RandomState(seed)
    picked = set(rng.permutation(len(source))[:take].tolist())
    kept = [item for i, item in enumerate(source) if i not in picked]
    carved = [source[i] for i in sorted(picked)]
    return kept, carved


def _split_samples(entries):
    """Guarantee a train and a test set; carve from train when folders are missing."""
    train, val, test = entries["train"], entries["val"], entries["test"]
    notes = []
    if not train:
        raise TrainingError("The archive has no train/ images to learn from.")

    if not val:
        train, val = _carve(train, 0.15, 1301)
        notes.append("no val/ folder — 15% of train/ was held back for validation")
    if not test:
        train, test = _carve(train, 0.15, 1302)
        notes.append("no test/ folder — 15% of train/ was held back for evaluation")
    if not train:
        raise TrainingError("Too few training images to split into train, validation and test.")
    return train, val, test, notes


class ImageSource:
    """Decodes archive members once, applies the recorded pipeline per sample."""

    def __init__(self, zip_path: Path, width, height, channels, normalize,
                 mean, std, augmentation, sample_count):
        self.width = int(width)
        self.height = int(height)
        self.channels = int(channels)
        self.normalize = normalize
        self.augmentation = list(augmentation or [])
        # float32 throughout: torch rejects double inputs against float weights.
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.mode = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}.get(self.channels, "RGB")
        self.zf = zipfile.ZipFile(zip_path)
        self.cache = {}
        footprint = sample_count * self.width * self.height * self.channels
        self.cache_enabled = footprint <= CACHE_LIMIT_BYTES

    def close(self):
        try:
            self.zf.close()
        except Exception:
            pass

    def _decode(self, name):
        from PIL import Image

        blob = self.zf.read(name)
        with Image.open(io.BytesIO(blob)) as im:
            im = im.convert(self.mode).resize((self.width, self.height), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        return np.ascontiguousarray(arr)

    def _array(self, name):
        if self.cache_enabled:
            cached = self.cache.get(name)
            if cached is None:
                cached = self._decode(name)
                self.cache[name] = cached
            return cached
        return self._decode(name)

    def _augment(self, arr, rng):
        out = arr
        if "fliph" in self.augmentation and rng.random() < 0.5:
            out = out[:, ::-1]
        if "rot15" in self.augmentation:
            angle = float(rng.uniform(-15.0, 15.0))
            if abs(angle) > 0.05:
                out = self._rotate(out, angle)
        if "shift10" in self.augmentation:
            dx = int(round(rng.uniform(-0.10, 0.10) * out.shape[1]))
            dy = int(round(rng.uniform(-0.10, 0.10) * out.shape[0]))
            if dx or dy:
                out = self._shift(out, dx, dy)
        return out

    @staticmethod
    def _rotate(arr, angle):
        from PIL import Image

        single = arr.shape[2] == 1
        image = Image.fromarray(arr[:, :, 0] if single else arr)
        image = image.rotate(angle, resample=Image.BILINEAR, expand=False)
        turned = np.asarray(image, dtype=np.uint8)
        return turned[:, :, None] if single else turned

    @staticmethod
    def _shift(arr, dx, dy):
        height, width = arr.shape[:2]
        out = np.zeros_like(arr)
        x0, x1 = max(0, dx), min(width, width + dx)
        y0, y1 = max(0, dy), min(height, height + dy)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = arr[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        return out

    def sample(self, name, augment, rng):
        arr = self._array(name)
        if augment:
            arr = self._augment(arr, rng)
        values = np.asarray(arr, dtype=np.float32) / 255.0
        if self.normalize == "standard" and self.mean.size:
            values = (values - self.mean.reshape(1, 1, -1)) / self.std.reshape(1, 1, -1)
        return np.ascontiguousarray(np.transpose(values, (2, 0, 1)), dtype=np.float32)


def _channel_vector(values, channels):
    """Pipeline statistics are per RGB channel; fold them onto the model's input."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return np.zeros(channels)
    if arr.size == channels:
        return arr
    if arr.size > channels:
        arr = arr[:channels] if channels == 1 else arr
    if arr.size == 1 and channels > 1:
        return np.repeat(arr, channels)
    if arr.size != channels:
        return np.repeat(arr.mean(), channels)
    return arr


# ------------------------------------------------------------------ the network

def _activation(fn):
    layers = {
        "relu": lambda: nn.ReLU(),
        "relu6": lambda: nn.ReLU6(),
        "leaky_relu": lambda: nn.LeakyReLU(0.1),
        "elu": lambda: nn.ELU(),
        "sigmoid": lambda: nn.Sigmoid(),
        "tanh": lambda: nn.Tanh(),
        "softmax": lambda: nn.Softmax(dim=1),
    }
    return layers.get(fn, layers["relu"])()


class _ResidualBlock(nn.Module):
    """One ResNet block — two 3×3 convolutions, or the three-conv bottleneck.

    The shortcut is the identity when the stride is 1 and the channel count is
    unchanged; otherwise a 1×1 convolution with its own batch norm projects the
    input onto the block's output shape. Every convolution is bias-free because
    batch norm follows it, which is what the paper's parameter tables assume.
    """

    def __init__(self, in_channels, out_channels, stride, bottleneck=False):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv3 = None
        if bottleneck:
            mid = max(1, out_channels // 4)
            self.conv1 = nn.Conv2d(in_channels, mid, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(mid)
            self.conv2 = nn.Conv2d(mid, mid, 3, stride, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(mid)
            self.conv3 = nn.Conv2d(mid, out_channels, 1, bias=False)
            self.bn3 = nn.BatchNorm2d(out_channels)
        else:
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = None
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = x if self.shortcut is None else self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        if self.conv3 is None:
            out = self.bn2(self.conv2(out))
        else:
            out = self.relu(self.bn2(self.conv2(out)))
            out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class _SeparableBlock(nn.Module):
    """One MobileNetV2 inverted residual: 1×1 expand → 3×3 depthwise → 1×1 project.

    Every convolution is bias-free because batch norm follows it, and the block
    uses ReLU6 exactly as the paper does. The identity shortcut exists only when
    the stride is 1 and the channel count is unchanged; with expansion 1 the
    block degenerates to a plain depthwise separable convolution, which carries
    no shortcut — that is the MobileNetV1 shape.
    """

    def __init__(self, in_channels, out_channels, stride, expansion):
        super().__init__()
        mid = in_channels * expansion
        self.expand = None
        if expansion != 1:
            self.expand = nn.Sequential(
                nn.Conv2d(in_channels, mid, 1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU6(inplace=True),
            )
        self.depthwise = nn.Sequential(
            nn.Conv2d(mid, mid, 3, stride, 1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU6(inplace=True),
        )
        # The projection stays linear: a ReLU here would collapse the block's
        # output, which is the linear-bottleneck point of the paper.
        self.project = nn.Sequential(
            nn.Conv2d(mid, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = expansion != 1 and stride == 1 and in_channels == out_channels

    def forward(self, x):
        out = x if self.expand is None else self.expand(x)
        out = self.project(self.depthwise(out))
        return x + out if self.shortcut else out


class _DenseLayer(nn.Module):
    """BN → ReLU → 1×1 (4g) → BN → ReLU → 3×3 (g), concatenated with its input.

    The concatenation is what makes the graph dense: every layer reads the
    feature maps of all earlier layers in the block, not just the previous one.
    """

    def __init__(self, in_channels, growth):
        super().__init__()
        inner = 4 * growth
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, inner, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(inner)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(inner, growth, 3, 1, 1, bias=False)

    def forward(self, x):
        out = self.conv1(self.relu1(self.bn1(x)))
        out = self.conv2(self.relu2(self.bn2(out)))
        return torch.cat([x, out], 1)


class _DenseBlock(nn.Module):
    """One DenseNet block, plus its transition when one follows.

    A transition is BN → ReLU → 1×1 compression → 2×2 average pool, which halves
    the spatial size and shrinks the channel count by the recorded compression.
    """

    def __init__(self, in_channels, count, growth, transition, compression):
        super().__init__()
        self.layers = nn.ModuleList(
            _DenseLayer(in_channels + index * growth, growth) for index in range(count)
        )
        self.transition = None
        if transition:
            out_channels = in_channels + count * growth
            mid = max(1, int(out_channels * compression))
            self.transition = nn.Sequential(
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, mid, 1, bias=False),
                nn.AvgPool2d(2, 2),
            )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        if self.transition is not None:
            x = self.transition(x)
        return x


PRETRAINED_ARCHITECTURES = {
    "mobilenetv2": "mobilenet_v2",
    "resnet18": "resnet18",
    "resnet34": "resnet34",
    "resnet50": "resnet50",
    "densenet121": "densenet121",
    "vgg16": "vgg16",
}


def _leaf_modules(model):
    """Parameter-bearing leaf modules in the order the graph applies them."""
    return [module for _, module in model.named_modules()
            if list(module.parameters(recurse=False))]


def load_pretrained_weights(model, spec):
    """Copy ImageNet weights into a preset graph, leaving the task head fresh.

    The studio presets rebuild the published torchvision block layouts layer for
    layer, so the leaf modules (Conv2d / BatchNorm / Linear) line up in traversal
    order. The final leaf is the dataset classifier and always keeps its random
    init; any leaf whose shape differs from the reference (VGG's first dense layer
    at a resolution other than 224) is left random too. Returns a log note, or
    None for a custom architecture.
    """
    architecture = (spec or {}).get("architecture")
    builder = PRETRAINED_ARCHITECTURES.get(architecture)
    if builder is None:
        return None
    try:
        import torchvision.models as tv_models
    except ImportError:
        return "pretrained weights skipped — torchvision is not installed"
    try:
        reference = getattr(tv_models, builder)(weights="IMAGENET1K_V1")
    except Exception as exc:  # noqa: BLE001 - offline / corrupt download
        log_note = f"{exc.__class__.__name__}: {exc}"
        if len(log_note) > 120:
            log_note = log_note[:117] + "..."
        return f"pretrained weights unavailable ({log_note}) — starting from random init"

    ours = _leaf_modules(model)
    theirs = _leaf_modules(reference)
    if len(ours) != len(theirs) or any(
        type(left) is not type(right) for left, right in zip(ours, theirs)
    ):
        return (
            f"pretrained weights skipped — this {architecture} graph no longer "
            "matches its published layout"
        )

    loaded = 0
    skipped = 0
    with torch.no_grad():
        for index, (left, right) in enumerate(zip(ours, theirs)):
            if index == len(ours) - 1:
                continue  # dataset classifier: fresh head, not ImageNet classes
            target = left.state_dict()
            source = right.state_dict()
            if list(target) != list(source):
                skipped += 1
                continue
            matched = {}
            for key, value in target.items():
                other = source[key]
                if value.shape != other.shape:
                    continue
                matched[key] = other.to(device=value.device, dtype=value.dtype).clone()
            if not matched:
                skipped += 1
                continue
            if len(matched) != len(target):
                matched = {**target, **matched}
            left.load_state_dict(matched)
            loaded += 1
    if not loaded:
        return f"pretrained weights skipped — no layers matched the {architecture} graph"
    if skipped:
        return (
            f"pretrained ImageNet weights loaded · {loaded} blocks "
            f"({skipped} left random for shape mismatch)"
        )
    return f"pretrained ImageNet weights loaded · {loaded} blocks · classifier head fresh"


def build_network(spec, loss_name):
    """Compile the studio graph into torch modules.

    Shapes were validated by model_spec.analyze before the run started. When the
    loss expects logits, a trailing Softmax (or Sigmoid on a BCE head) is folded
    into the loss instead of the network — the last Dense layer stays linear.
    """
    layers = spec["layers"]
    trailing_softmax = bool(
        layers
        and layers[-1]["type"] == "activation"
        and layers[-1]["fn"] == "softmax"
    )
    last_fn = (layers[-1]["fn"]
               if layers and layers[-1]["type"] == "activation" else None)
    # A logit loss owns the final activation: a trailing Softmax (or a Sigmoid on
    # a BCE head) is folded into the loss so the classifier's last Dense stays
    # linear and the two never apply twice.
    fold = (last_fn if last_fn in ("softmax", "sigmoid")
            and loss_name in ("cross_entropy", "binary_cross_entropy") else None)

    # Track the tensor the way model_spec.analyze does, so BatchNorm and Dense
    # get the feature count their layer receives rather than the last channel count.
    height = int(spec["input"]["height"])
    width = int(spec["input"]["width"])
    channels = int(spec["input"]["channels"])
    rank = 4
    features = channels
    modules = []
    for index, layer in enumerate(layers):
        kind = layer["type"]
        if fold and index == len(layers) - 1:
            continue
        if kind == "conv2d":
            padding = layer["kernel"] // 2 if layer["padding"] == "same" else 0
            modules.append(nn.Conv2d(channels, layer["filters"], layer["kernel"],
                                     layer["stride"], padding, bias=layer["bias"]))
            if padding:
                height = -(-height // layer["stride"])
                width = -(-width // layer["stride"])
            else:
                height = (height - layer["kernel"]) // layer["stride"] + 1
                width = (width - layer["kernel"]) // layer["stride"] + 1
            channels = layer["filters"]
        elif kind == "activation":
            modules.append(_activation(layer["fn"]))
        elif kind == "residual":
            modules.append(_ResidualBlock(channels, layer["filters"], layer["stride"],
                                          layer["variant"] == "bottleneck"))
            height = -(-height // layer["stride"])
            width = -(-width // layer["stride"])
            channels = layer["filters"]
        elif kind == "separable":
            modules.append(_SeparableBlock(channels, layer["filters"], layer["stride"],
                                           layer["expansion"]))
            height = -(-height // layer["stride"])
            width = -(-width // layer["stride"])
            channels = layer["filters"]
        elif kind == "denseblock":
            modules.append(_DenseBlock(channels, layer["layers"], layer["growth"],
                                       layer["transition"], layer["compression"]))
            channels += layer["layers"] * layer["growth"]
            if layer["transition"]:
                channels = max(1, int(channels * layer["compression"]))
                height //= 2
                width //= 2
        elif kind == "maxpool2d":
            pad = layer["kernel"] // 2 if layer.get("padding") == "same" else 0
            modules.append(nn.MaxPool2d(layer["kernel"], layer["stride"], padding=pad))
            height = (height + 2 * pad - layer["kernel"]) // layer["stride"] + 1
            width = (width + 2 * pad - layer["kernel"]) // layer["stride"] + 1
        elif kind == "avgpool2d":
            pad = layer["kernel"] // 2 if layer.get("padding") == "same" else 0
            modules.append(nn.AvgPool2d(layer["kernel"], layer["stride"], padding=pad))
            height = (height + 2 * pad - layer["kernel"]) // layer["stride"] + 1
            width = (width + 2 * pad - layer["kernel"]) // layer["stride"] + 1
        elif kind == "batchnorm":
            modules.append(nn.BatchNorm2d(channels) if rank == 4 else nn.BatchNorm1d(features))
        elif kind == "dropout":
            modules.append(nn.Dropout(float(layer["rate"])))
        elif kind == "globalavgpool":
            modules.append(nn.AdaptiveAvgPool2d(1))
            height = width = 1
        elif kind == "flatten":
            modules.append(nn.Flatten())
            features = height * width * channels
            rank = 2
        elif kind == "dense":
            modules.append(nn.Linear(features, layer["units"], bias=layer["bias"]))
            features = layer["units"]
            channels = layer["units"]
            rank = 2
    return nn.Sequential(*modules), fold, trailing_softmax


def _optimizer(name, parameters, lr):
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9)
    if name == "rmsprop":
        return torch.optim.RMSprop(parameters, lr=lr)
    return torch.optim.Adam(parameters, lr=lr)


def _loss_module(name):
    if name == "binary_cross_entropy":
        return nn.BCEWithLogitsLoss()
    if name == "mse":
        return nn.MSELoss()
    return nn.CrossEntropyLoss()


def _batches(count, batch_size, rng=None, avoid_singleton=False):
    order = rng.permutation(count) if rng is not None else np.arange(count)
    size = max(1, int(batch_size))
    chunks = [order[i:i + size] for i in range(0, count, size)]
    # BatchNorm cannot normalise a batch of one in training mode.
    if avoid_singleton and len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2] = np.concatenate([chunks[-2], chunks[-1]])
        chunks.pop()
    return chunks


def _metrics(y_true, y_pred, n_classes):
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    for truth, guess in zip(y_true, y_pred):
        if 0 <= truth < n_classes and 0 <= guess < n_classes:
            confusion[truth, guess] += 1
    per_class = []
    for index in range(n_classes):
        tp = float(confusion[index, index])
        predicted = float(confusion[:, index].sum())
        actual = float(confusion[index, :].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class.append({
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int(actual),
        })
    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    return {
        "accuracy": (correct / total) if total else 0.0,
        "macro_precision": float(np.mean([c["precision"] for c in per_class])) if per_class else 0.0,
        "macro_recall": float(np.mean([c["recall"] for c in per_class])) if per_class else 0.0,
        "macro_f1": float(np.mean([c["f1"] for c in per_class])) if per_class else 0.0,
        "confusion": confusion.tolist(),
        "per_class": per_class,
        "samples": total,
    }


# ---------------------------------------------------------------------- the run

def execute(run_id, spec, dataset, upload_path, meta_path, runs_dir, on_state):
    """Run one training job to completion. Never raises: failures land in state."""
    run_dir = Path(runs_dir) / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(run_dir / "log.jsonl")
    started = time.time()
    last_emit = [0.0]

    state = {
        "status": "running",
        "phase": "preparing",
        "message": "",
        "epoch": 0,
        "epochs": int(spec["training"]["epochs"]),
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
        "params": 0,
        "history": [],
        "stopped_early": False,
        "model": {"name": spec["name"], "layers": len(spec["layers"])},
        "dataset": {
            "name": dataset["name"],
            "classes": int(spec["classes"]),
            "labels": list(dataset.get("class_labels") or []),
        },
    }

    def emit(force=False):
        now = time.time()
        if not force and now - last_emit[0] < 0.6:
            return
        last_emit[0] = now
        state["elapsed"] = round(now - started, 1)
        try:
            on_state(dict(state), None)
        except Exception:
            pass

    try:
        if torch is None:
            raise TrainingError(
                "PyTorch is not installed in this environment, so the trainer cannot run. "
                "Install it with `pip install torch` and start the run again."
            )

        if not Path(upload_path).exists():
            raise TrainingError(
                "The dataset's uploaded archive is missing on disk — upload it again in its project."
            )

        training = spec["training"]
        epochs = int(training["epochs"])
        batch_size = int(training["batch_size"])
        patience = int(training["patience"])
        loss_name = training["loss"]
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_name)
        state["device"] = device_name
        emit(force=True)

        image_meta = {}
        try:
            image_meta = (json.loads(Path(meta_path).read_text(encoding="utf-8"))
                          .get("meta") or {}).get("image") or {}
        except (OSError, ValueError):
            image_meta = {}

        width = int(spec["input"]["width"])
        height = int(spec["input"]["height"])
        channels = int(spec["input"]["channels"])
        normalize = image_meta.get("normalize") or "none"
        augmentation = image_meta.get("augmentation") or []
        stats = image_meta.get("standardize") or {}
        mean = _channel_vector(stats.get("mean") or [], channels)
        std = _channel_vector(stats.get("std") or [], channels)
        std[std < 1e-6] = 1.0

        entries = _scan_entries(Path(upload_path))
        labels = sorted({cls for split_items in entries.values() for _, cls in split_items})
        n_classes = len(labels)
        if n_classes < 2:
            raise TrainingError("The dataset needs at least two classes to train a classifier.")
        if n_classes != int(spec["classes"]):
            raise TrainingError(
                f"The model emits {int(spec['classes'])} classes but the archive has "
                f"{n_classes} ({', '.join(labels[:6])}). Re-save the model against this dataset."
            )

        train_set, val_set, test_set, split_notes = _split_samples(entries)
        label_of = {name: index for index, name in enumerate(labels)}
        train_items = [(member, label_of[cls]) for member, cls in train_set]
        val_items = [(member, label_of[cls]) for member, cls in val_set]
        test_items = [(member, label_of[cls]) for member, cls in test_set]

        if batch_size < 2 and any(layer["type"] in ("batchnorm", "residual", "separable")
                                  for layer in spec["layers"]):
            raise TrainingError(
                "BatchNorm cannot train on batches of one — raise the batch size to 2 or more."
            )

        source = ImageSource(
            Path(upload_path), width, height, channels, normalize, mean, std,
            augmentation, len(train_items) + len(val_items) + len(test_items),
        )
        try:
            model, folded, trailing_softmax = build_network(spec, loss_name)
            pretrained_note = load_pretrained_weights(model, spec)
            model.to(device)
            params = int(sum(p.numel() for p in model.parameters()))
            state["params"] = params
            has_batchnorm = any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
                                for m in model.modules())

            criterion = _loss_module(loss_name)
            optimizer = _optimizer(training["optimizer"], model.parameters(), float(training["lr"]))
            rng = np.random.RandomState(7)
            torch.manual_seed(7)

            def convert(items, indices):
                arrays = [source.sample(items[i][0], False, rng) for i in indices]
                return (torch.from_numpy(np.stack(arrays)).to(device),
                        torch.tensor([items[i][1] for i in indices], dtype=torch.long,
                                     device=device))

            def augment_batch(items, indices):
                arrays = [source.sample(items[i][0], True, rng) for i in indices]
                return (torch.from_numpy(np.stack(arrays)).to(device),
                        torch.tensor([items[i][1] for i in indices], dtype=torch.long,
                                     device=device))

            def target_for(labels_tensor):
                if loss_name == "cross_entropy":
                    return labels_tensor
                one_hot = torch.zeros((labels_tensor.shape[0], int(spec["classes"])),
                                      dtype=torch.float32, device=device)
                one_hot.scatter_(1, labels_tensor.view(-1, 1), 1.0)
                return one_hot

            def batch_loss(outputs, labels_tensor):
                if loss_name == "mse":
                    probs = outputs if trailing_softmax and not folded else torch.softmax(outputs, dim=1)
                    return criterion(probs, target_for(labels_tensor))
                return criterion(outputs, target_for(labels_tensor))

            # ---------------------------------------------------------- preamble
            aug_labels = [
                {"fliph": "horizontal flip", "rot15": "rotate ±15°", "shift10": "shift ±10%"}
                .get(key, key) for key in augmentation
            ]
            aug_text = ", ".join(aug_labels) or "none"
            norm_text = {
                "minmax": "min-max 0–1",
                "standard": "per-channel μ/σ",
                "none": "raw 0–1 tensors",
            }.get(normalize, normalize)
            log.write(f"run {run_id:03d} · {spec['name']} · started {time.strftime('%H:%M:%S')}")
            log.write(
                f"dataset   {dataset['name']} · {len(labels):,} classes · "
                f"{len(train_items) + len(val_items) + len(test_items):,} images"
            )
            log.write(
                f"split     train {len(train_items):,} · val {len(val_items):,} · "
                f"test {len(test_items):,}"
            )
            log.write(f"image     {width}×{height} · {channels} channel"
                      f"{'s' if channels != 1 else ''} · {norm_text} · aug {aug_text}")
            log.write(f"model     {len(spec['layers'])} layers · {params:,} parameters")
            if pretrained_note:
                log.write(pretrained_note, "note")
            log.write(
                f"optim     {training['optimizer']} · lr {float(training['lr']):g} · "
                f"batch {batch_size} · {epochs} epochs · early stop "
                f"{patience if patience else 'off'}"
            )
            log.write(f"device    {device_name} · torch {torch.__version__}")
            if folded:
                log.write(
                    f"trailing {folded.capitalize()} folded into the loss — the head stays linear",
                    "note",
                )
            for note in split_notes:
                log.write(note, "note")
            emit(force=True)

            # ----------------------------------------------------------- epochs
            # The checkpoint is chosen by validation accuracy, with validation
            # loss breaking ties. Tracking loss alone can restore an early epoch
            # whose accuracy is still climbing while its loss rises on overfit.
            best_loss = math.inf
            best_acc = -1.0
            best_epoch = 0
            best_epoch_acc = 0.0
            best_epoch_loss = math.inf
            best_state = None
            stale = 0
            history = []
            state["phase"] = "training"
            emit(force=True)

            for epoch in range(1, epochs + 1):
                state["epoch"] = epoch
                # A fresh shuffle every epoch; augmentation varies the pixels too.
                batches = _batches(len(train_items), batch_size, rng, has_batchnorm)
                state["batches"] = len(batches)
                model.train()
                running_loss = 0.0
                correct = 0
                seen = 0
                epoch_start = time.time()

                for step, indices in enumerate(batches, start=1):
                    images, targets = augment_batch(train_items, indices)
                    optimizer.zero_grad(set_to_none=True)
                    outputs = model(images)
                    loss = batch_loss(outputs, targets)
                    loss.backward()
                    optimizer.step()

                    count = int(images.shape[0])
                    running_loss += float(loss.item()) * count
                    correct += int((outputs.argmax(dim=1) == targets).sum().item())
                    seen += count

                    state["batch"] = step
                    state["train_loss"] = round(running_loss / seen, 4)
                    state["train_acc"] = round(correct / seen, 4)
                    state["progress"] = round(
                        ((epoch - 1) + step / max(1, len(batches))) / epochs, 4
                    )
                    elapsed = time.time() - started
                    state["eta"] = round(elapsed / max(1e-6, state["progress"]) *
                                         (1 - state["progress"]), 1)
                    if len(batches) > 1 and (step % max(1, len(batches) // 4) == 0
                                             or step == len(batches)):
                        log.write(
                            f"  step {step:>3}/{len(batches)} · "
                            f"loss {state['train_loss']:.4f} · acc {state['train_acc']:.4f}",
                            "step",
                        )
                    emit()

                # ------------------------------------------------------- validate
                model.eval()
                val_loss = 0.0
                val_correct = 0
                val_seen = 0
                with torch.no_grad():
                    for indices in _batches(len(val_items), EVAL_BATCH):
                        images, targets = convert(val_items, indices)
                        outputs = model(images)
                        val_loss += float(batch_loss(outputs, targets).item()) * len(indices)
                        val_correct += int((outputs.argmax(dim=1) == targets).sum().item())
                        val_seen += len(indices)

                train_loss = running_loss / max(1, seen)
                train_acc = correct / max(1, seen)
                epoch_val_loss = val_loss / max(1, val_seen)
                epoch_val_acc = val_correct / max(1, val_seen)
                seconds = time.time() - epoch_start

                state.update({
                    "train_loss": round(train_loss, 4),
                    "train_acc": round(train_acc, 4),
                    "val_loss": round(epoch_val_loss, 4),
                    "val_acc": round(epoch_val_acc, 4),
                    "eta": round((time.time() - started) / epoch * (epochs - epoch), 1),
                })
                history.append({
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "train_acc": round(train_acc, 4),
                    "val_loss": round(epoch_val_loss, 4),
                    "val_acc": round(epoch_val_acc, 4),
                    "seconds": round(seconds, 2),
                })
                state["history"] = history

                improved = (
                    epoch_val_acc > best_acc + 1e-4
                    or (abs(epoch_val_acc - best_acc) <= 1e-4
                        and epoch_val_loss < best_epoch_loss - 1e-4)
                )
                if improved:
                    best_acc = epoch_val_acc
                    best_loss = epoch_val_loss
                    best_epoch = epoch
                    best_epoch_acc = epoch_val_acc
                    best_epoch_loss = epoch_val_loss
                    stale = 0
                    best_state = {key: value.detach().clone()
                                  for key, value in model.state_dict().items()}
                else:
                    stale += 1
                state["best_val_loss"] = round(best_loss, 4)
                state["best_val_acc"] = round(best_acc, 4)
                state["best_epoch"] = best_epoch
                emit(force=True)

                log.write(
                    f"epoch {epoch:>2}/{epochs} · loss {train_loss:.4f} · "
                    f"acc {train_acc:.4f} · val_loss {epoch_val_loss:.4f} · "
                    f"val_acc {epoch_val_acc:.4f} · {seconds:.1f}s"
                    + ("  ↑ best" if improved else ""),
                    "epoch",
                )

                if patience and stale >= patience:
                    state["stopped_early"] = True
                    log.write(
                        f"early stop at epoch {epoch} — val accuracy has not improved in "
                        f"{patience} epoch{'s' if patience != 1 else ''}",
                        "note",
                    )
                    break

            # ------------------------------------------------------- evaluation
            state["phase"] = "evaluating"
            state["progress"] = 0.99
            emit(force=True)

            if best_state is not None:
                model.load_state_dict(best_state)

            test_loss = 0.0
            truths = []
            guesses = []
            with torch.no_grad():
                for indices in _batches(len(test_items), EVAL_BATCH):
                    images, targets = convert(test_items, indices)
                    outputs = model(images)
                    test_loss += float(batch_loss(outputs, targets).item()) * len(indices)
                    truths.extend(targets.tolist())
                    guesses.extend(outputs.argmax(dim=1).tolist())

            scored = _metrics(truths, guesses, int(spec["classes"]))
            test_loss = test_loss / max(1, len(test_items))
            duration = time.time() - started
            checkpoint = run_dir / "model.pt"
            try:
                torch.save({
                    "state_dict": model.state_dict(),
                    "spec": spec,
                    "classes": labels,
                    "loss": loss_name,
                    "epoch": int(best_epoch),
                    "run_id": int(run_id),
                    # Inference must replay the run's input contract exactly.
                    "preprocess": {
                        "width": width,
                        "height": height,
                        "channels": channels,
                        "normalize": normalize,
                        "mean": [float(value) for value in mean.tolist()],
                        "std": [float(value) for value in std.tolist()],
                    },
                }, checkpoint)
                try:
                    checkpoint_text = str(checkpoint.relative_to(Path(runs_dir).parent.parent))
                except ValueError:
                    checkpoint_text = str(checkpoint)
            except Exception:
                checkpoint_text = "not saved"

            log.write(
                f"best epoch {best_epoch} · val_loss {best_loss:.4f} · "
                f"val_acc {best_epoch_acc:.4f} — checkpoint restored",
                "note",
            )
            log.write(
                f"test      loss {test_loss:.4f} · accuracy {scored['accuracy']:.4f} · "
                f"macro F1 {scored['macro_f1']:.4f} · {scored['samples']:,} images",
                "result",
            )
            log.write(f"checkpoint {checkpoint_text}", "note")
            log.write(f"run complete · {_clock(duration)}", "done")

            per_class = []
            for index, name in enumerate(labels):
                entry = dict(scored["per_class"][index])
                entry["name"] = name
                per_class.append(entry)

            history_runs = len(history)
            results = {
                "test": {
                    "loss": round(test_loss, 4),
                    "accuracy": round(scored["accuracy"], 4),
                    "macro_precision": round(scored["macro_precision"], 4),
                    "macro_recall": round(scored["macro_recall"], 4),
                    "macro_f1": round(scored["macro_f1"], 4),
                    "samples": int(scored["samples"]),
                },
                "classes": labels,
                "per_class": per_class,
                "confusion": scored["confusion"],
                "history": history,
                "best": {
                    "epoch": best_epoch,
                    "val_loss": round(best_loss, 4),
                    "val_acc": round(best_epoch_acc, 4),
                },
                "run": {
                    "epochs": history_runs,
                    "planned_epochs": epochs,
                    "stopped_early": bool(state["stopped_early"]),
                    "duration": round(duration, 1),
                    "params": params,
                    "device": device_name,
                    "checkpoint": checkpoint_text,
                    "train": len(train_items),
                    "val": len(val_items),
                    "test": len(test_items),
                    "augmentation": aug_labels,
                    "normalize": normalize,
                },
            }

            state["status"] = "completed"
            state["phase"] = "complete"
            state["progress"] = 1.0
            state["eta"] = 0.0
            state["elapsed"] = round(duration, 1)
            state["results"] = results
            try:
                on_state(dict(state), json.dumps(results))
            except Exception:
                pass
        finally:
            source.close()

    except TrainingError as exc:
        state["status"] = "failed"
        state["phase"] = "failed"
        state["message"] = str(exc)
        state["elapsed"] = round(time.time() - started, 1)
        log.write(f"failed — {exc}", "error")
        try:
            on_state(dict(state), None)
        except Exception:
            pass
    except Exception as exc:  # noqa: BLE001 - the page must show why a run died
        state["status"] = "failed"
        state["phase"] = "failed"
        state["message"] = f"{exc.__class__.__name__}: {exc}"
        state["elapsed"] = round(time.time() - started, 1)
        log.write(f"failed — {state['message']}", "error")
        for line in traceback.format_exc().strip().splitlines()[-4:]:
            log.write(line, "error")
        try:
            on_state(dict(state), None)
        except Exception:
            pass


def launch(run_id, spec, dataset, upload_path, meta_path, runs_dir, on_state):
    """Start a run on a daemon thread; the caller has already created the row."""
    import threading

    worker = threading.Thread(
        target=execute,
        args=(run_id, spec, dataset, upload_path, meta_path, runs_dir, on_state),
        name=f"qann-run-{run_id}",
        daemon=True,
    )
    worker.start()
    return worker
