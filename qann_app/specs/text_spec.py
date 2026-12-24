"""QANN text-classification specs — a custom RNN/GRU/LSTM or a fine-tuned BERT.

Two model families are offered, and a project commits to one at creation:

* ``rnn``  — an embedding table built from the frozen version's vocabulary,
  followed by a stacked (optionally bidirectional) RNN/GRU/LSTM and a linear
  classifier over the last, mean or max hidden state.
* ``bert`` — ``bert-base-uncased`` with a fresh sequence-classification head,
  fine-tuned end to end on the frozen split.

The spec is deliberately small and JSON-safe. It carries the architecture
choices and the training budget; the frozen dataset version owns the class
order, row counts, maximum length and vocabulary size.
"""

from __future__ import annotations

import importlib.util

ARCHITECTURE_IDS = ("rnn", "bert")

ARCHITECTURES = (
    {
        "id": "rnn",
        "name": "RNN (Custom)",
        "family": "RNN",
        "summary": "Word embeddings → stacked RNN/GRU/LSTM → pooled hidden state → linear head.",
        "note": "Trains from scratch on CPU. The vocabulary is frozen with the dataset version.",
    },
    {
        "id": "bert",
        "name": "BERT",
        "family": "Transformer",
        "summary": "bert-base-uncased encoder with a classification head, fine-tuned end to end.",
        "note": "Needs transformers and a one-time model download. Fine-tuning is slower on CPU.",
    },
)

RNN_CELLS = ("rnn", "gru", "lstm")
POOLINGS = ("last", "mean", "max")
OPTIMIZERS = ("adam", "adamw", "sgd", "rmsprop")
LOSSES = ("cross_entropy",)

BERT_MODELS = {
    "bert-base-uncased": {
        "hidden": 768,
        "layers": 12,
        "heads": 12,
        "vocab": 30522,
        # Encoder + embeddings, before the task head. Published total for the
        # base checkpoint; the classifier head is added on top by analyze().
        "base_params": 109_482_240,
    },
}

MAX_LENGTH_LIMIT = 512

DEFAULT_TRAINING = {
    "optimizer": "adam",
    "lr": 0.001,
    "batch_size": 64,
    "epochs": 20,
    "patience": 3,
    "loss": "cross_entropy",
    "weight_decay": 0.0,
}

BERT_TRAINING = {
    "optimizer": "adamw",
    "lr": 0.00002,
    "batch_size": 16,
    "epochs": 3,
    "patience": 2,
    "loss": "cross_entropy",
    "weight_decay": 0.01,
}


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
    if out != out:  # NaN
        return default
    return max(lo, min(hi, out))


def _bool(value, default):
    if isinstance(value, bool):
        return value
    if value in (0, 1, "0", "1", "true", "false", "on", "off"):
        return str(value).lower() in ("1", "true", "on")
    return default


def _pick(value, options, default):
    return value if value in options else default


def normalize_spec(raw):
    """Coerce anything into a complete, safe text-classification spec."""
    raw = raw if isinstance(raw, dict) else {}
    architecture = str(raw.get("architecture") or "rnn").strip().lower()
    if architecture not in ARCHITECTURE_IDS:
        architecture = "rnn"

    source = raw.get("input") if isinstance(raw.get("input"), dict) else {}
    raw_rnn = raw.get("rnn") if isinstance(raw.get("rnn"), dict) else {}
    raw_bert = raw.get("bert") if isinstance(raw.get("bert"), dict) else {}
    raw_training = raw.get("training") if isinstance(raw.get("training"), dict) else {}

    # Both families read one sequence length; keep input and family config in
    # sync so the studio and the trainer never disagree.
    max_length = _int(
        raw_bert.get("max_length") or source.get("max_length"),
        128, 8, MAX_LENGTH_LIMIT,
    )

    classes = _int(raw.get("classes"), 2, 2, 10000)
    version_id = raw.get("version_id")
    try:
        version_id = int(version_id) if version_id not in (None, "", 0) else None
    except (TypeError, ValueError):
        version_id = None

    defaults = BERT_TRAINING if architecture == "bert" else DEFAULT_TRAINING
    training = {
        "optimizer": _pick(str(raw_training.get("optimizer") or defaults["optimizer"]).lower(),
                           OPTIMIZERS, defaults["optimizer"]),
        "loss": _pick(str(raw_training.get("loss") or "cross_entropy").lower(),
                      LOSSES, "cross_entropy"),
        "lr": round(_float(raw_training.get("lr"), defaults["lr"], 1e-7, 1.0), 7),
        "batch_size": _int(raw_training.get("batch_size"), defaults["batch_size"], 1, 1024),
        "epochs": _int(raw_training.get("epochs"), defaults["epochs"], 1, 100),
        "patience": _int(raw_training.get("patience"), defaults["patience"], 0, 50),
        "weight_decay": round(_float(raw_training.get("weight_decay"),
                                     defaults["weight_decay"], 0.0, 1.0), 5),
    }

    spec = {
        "name": str(raw.get("name") or "").strip()[:80] or "Untitled text classifier",
        "engine": "text",
        "architecture": architecture,
        "version_id": version_id,
        "classes": classes,
        "class_labels": [str(label) for label in (raw.get("class_labels") or [])][:1000],
        "input": {"max_length": max_length},
        "training": training,
    }

    if architecture == "rnn":
        spec["rnn"] = {
            "cell": _pick(str(raw_rnn.get("cell") or "lstm").lower(), RNN_CELLS, "lstm"),
            "embedding_dim": _int(raw_rnn.get("embedding_dim"), 128, 8, 1024),
            "hidden_size": _int(raw_rnn.get("hidden_size"), 128, 8, 1024),
            "num_layers": _int(raw_rnn.get("num_layers"), 1, 1, 4),
            "bidirectional": _bool(raw_rnn.get("bidirectional"), True),
            "dropout": round(_float(raw_rnn.get("dropout"), 0.3, 0.0, 0.9), 2),
            "pooling": _pick(str(raw_rnn.get("pooling") or "mean").lower(), POOLINGS, "mean"),
        }
    else:
        model = str(raw_bert.get("model") or "bert-base-uncased").strip().lower()
        spec["bert"] = {
            "model": _pick(model, tuple(BERT_MODELS), "bert-base-uncased"),
            "max_length": max_length,
            "warmup_ratio": round(_float(raw_bert.get("warmup_ratio"), 0.06, 0.0, 0.5), 3),
            "freeze_encoder": _bool(raw_bert.get("freeze_encoder"), False),
        }

    return spec


def default_spec(architecture="rnn", classes=2, contract=None):
    """A ready-to-edit model spec for a freshly opened text studio."""
    contract = contract or {}
    max_length = _int(contract.get("max_length"), 128, 8, MAX_LENGTH_LIMIT)
    labels = [str(label) for label in (contract.get("class_labels") or [])]
    return normalize_spec({
        "name": "Untitled text classifier",
        "architecture": architecture,
        "classes": max(2, _int(classes or contract.get("classes"), 2, 2, 10000)),
        "class_labels": labels,
        "input": {"max_length": max_length},
        "rnn": {
            "cell": "lstm",
            "embedding_dim": 128,
            "hidden_size": 128,
            "num_layers": 1,
            "bidirectional": True,
            "dropout": 0.3,
            "pooling": "mean",
        },
        "bert": {
            "model": "bert-base-uncased",
            "max_length": max_length,
            "warmup_ratio": 0.06,
            "freeze_encoder": False,
        },
        "training": (BERT_TRAINING if architecture == "bert" else DEFAULT_TRAINING),
    })


def _rnn_params(vocab_size, classes, cfg):
    """Embedding + recurrent stack + classifier head, exactly as PyTorch builds it."""
    emb = int(vocab_size) * cfg["embedding_dim"]
    directions = 2 if cfg["bidirectional"] else 1
    gates = {"rnn": 1, "gru": 3, "lstm": 4}[cfg["cell"]]
    hidden = cfg["hidden_size"]
    rnn = 0
    for layer in range(cfg["num_layers"]):
        layer_in = cfg["embedding_dim"] if layer == 0 else hidden * directions
        # Every direction carries an input matrix, a recurrent matrix and two biases.
        rnn += directions * gates * ((layer_in + hidden) * hidden + 2 * hidden)
    head = hidden * directions * int(classes) + int(classes)
    return emb + rnn + head


def analyze(spec, contract=None):
    """Estimate parameters and report why a text model is or is not trainable."""
    spec = normalize_spec(spec)
    contract = contract or {}
    classes = spec["classes"]
    errors, warnings = [], []

    declared = _int(contract.get("classes"), 0, 0, 10000)
    if declared >= 2 and declared != classes:
        warnings.append(f"The version has {declared} classes but the model declares "
                        f"{classes}.")
    max_length = spec["input"]["max_length"]
    if not 8 <= max_length <= MAX_LENGTH_LIMIT:
        errors.append({"index": None,
                       "message": f"Sequence length must be between 8 and "
                                  f"{MAX_LENGTH_LIMIT} tokens."})

    if spec["architecture"] == "rnn":
        cfg = spec["rnn"]
        vocab_size = _int(contract.get("vocab_size"), 0, 0, 10_000_000)
        if vocab_size < 2:
            vocab_size = 2
            warnings.append("The frozen version carries no vocabulary yet — freeze a "
                            "text version before training.")
        params = _rnn_params(vocab_size, classes, cfg)
        directions = "bidirectional" if cfg["bidirectional"] else "unidirectional"
        layers = 2 + cfg["num_layers"]  # embedding + recurrent stack + classifier
        detail = (f"Embedding {vocab_size:,} × {cfg['embedding_dim']} → "
                  f"{cfg['num_layers']}× {cfg['cell'].upper()} "
                  f"({cfg['hidden_size']} {directions}) → "
                  f"{cfg['pooling']} pool → Linear {classes}")
        output = f"{classes} classes"
    else:
        bert = spec["bert"]
        meta = BERT_MODELS.get(bert["model"], BERT_MODELS["bert-base-uncased"])
        head = meta["hidden"] * classes + classes
        params = int(meta["base_params"]) + head
        layers = int(meta["layers"]) + 2  # encoder stack + dropout + classifier
        detail = (f"{bert['model']} · {meta['layers']} transformer layers · "
                  f"{meta['hidden']}-wide → dropout → Linear {classes}")
        output = f"{classes} classes"
        if importlib.util.find_spec("transformers") is None:
            warnings.append("transformers is not installed — BERT training and inference "
                            "need `pip install transformers`.")

    if classes < 2:
        errors.append({"index": None,
                       "message": "Text classification needs at least two classes."})

    return {
        "spec": spec,
        "params": params,
        "layers": layers,
        "output": output,
        "detail": detail,
        "errors": errors,
        "warnings": warnings,
        "valid": not errors,
    }


def summary(analysis):
    """The small blob the dashboard stores beside a saved model."""
    return {
        "params": analysis["params"],
        "layers": analysis["layers"],
        "output": analysis["output"],
        "detail": analysis["detail"],
        "warnings": len(analysis["warnings"]),
    }


def architecture_label(spec):
    arch = (spec or {}).get("architecture") or "rnn"
    entry = next((item for item in ARCHITECTURES if item["id"] == arch), None)
    return entry["name"] if entry else "RNN (Custom)"


def architecture_entry(arch_id):
    return next((item for item in ARCHITECTURES if item["id"] == arch_id), None)
