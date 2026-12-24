"""QANN text inference — score raw text with a finished text checkpoint.

The checkpoint carries the class order, sequence length, word-level vocabulary
(for RNN models) or the saved WordPiece tokenizer directory (for BERT), so
nothing here reads the database or depends on the preprocessing form again.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ..specs import text_spec as qx
from . import text_training as qtt

try:
    import torch
except ImportError:  # pragma: no cover - depends on the environment
    torch = None

MAX_CHARS = 20_000
TOP_K = 8


class TextInferenceError(RuntimeError):
    """A text checkpoint or an input string could not be used."""


def load_checkpoint(path):
    if torch is None:
        raise TextInferenceError(
            "PyTorch is not installed in this environment, so inference cannot run. "
            "Install it with `pip install torch`."
        )
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise TextInferenceError(
            "This run has no saved checkpoint — training must finish before it can predict."
        )
    except Exception as exc:  # noqa: BLE001 - corrupt or foreign file
        raise TextInferenceError(
            f"The checkpoint could not be read ({exc.__class__.__name__}).")
    if not isinstance(payload, dict) or "state_dict" not in payload or "spec" not in payload:
        raise TextInferenceError("That file is not a QANN text checkpoint.")
    if (payload.get("spec") or {}).get("engine") != "text" \
            and payload.get("modality") != "text":
        raise TextInferenceError("That checkpoint does not belong to a text model.")
    if not payload.get("classes"):
        raise TextInferenceError("The checkpoint does not carry its class order.")
    return payload


def pipeline_of(payload):
    spec = payload.get("spec") or {}
    pre = payload.get("preprocess") or {}
    architecture = (spec.get("architecture") or payload.get("architecture")
                    or "rnn")
    tokenizer = pre.get("tokenizer") or ("wordpiece" if architecture == "bert"
                                         else "regex-word")
    max_length = int(pre.get("max_length")
                     or (spec.get("input") or {}).get("max_length") or 128)
    return {
        "max_length": max_length,
        "tokenizer": tokenizer,
        "lowercase": bool(pre.get("lowercase", True)),
        "vocab_size": int(pre.get("vocab_size") or 0)
        if pre.get("vocab_size") is not None else None,
        "architecture": architecture,
    }


def describe(path):
    """What the text inference page shows before a string is typed."""
    payload = load_checkpoint(path)
    spec = payload.get("spec") or {}
    pre = pipeline_of(payload)
    classes = [str(name) for name in payload["classes"]]
    vocab_size = int(pre["vocab_size"] or 0)
    if pre["tokenizer"] == "regex-word":
        vocab_size = len(payload.get("vocab") or {}) or vocab_size
    elif pre["tokenizer"] == "wordpiece":
        model_name = ((payload.get("bert") or {}).get("model")
                      or (spec.get("bert") or {}).get("model")
                      or "bert-base-uncased")
        vocab_size = int((qx.BERT_MODELS.get(model_name) or {}).get("vocab") or 0)
    tokenizer_label = ("WordPiece"
                       if pre["tokenizer"] == "wordpiece"
                       else "word-level tokens")
    return {
        "classes": classes,
        "max_length": pre["max_length"],
        "tokenizer": pre["tokenizer"],
        "tokenizer_label": tokenizer_label,
        "vocab_size": vocab_size,
        "lowercase": pre["lowercase"],
        "architecture": pre["architecture"],
        "architecture_label": qx.architecture_label(spec),
        "epoch": int(payload.get("epoch") or 0),
        "run_id": int(payload.get("run_id") or 0),
        "embedded_pipeline": True,
    }


def _softmax_row(logits):
    values = torch.softmax(logits, dim=1)[0]
    return [float(value) for value in values.tolist()]


def predict(checkpoint_path, text):
    """Score one raw string; returns the ranked class probabilities plus context."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = str(text or "").strip()
    if not text:
        raise TextInferenceError("Enter some text to classify.")
    if len(text) > MAX_CHARS:
        raise TextInferenceError(
            f"That text is longer than {MAX_CHARS:,} characters — trim it first.")

    payload = load_checkpoint(checkpoint_path)
    spec = payload["spec"]
    classes = [str(name) for name in payload["classes"]]
    pre = pipeline_of(payload)
    max_length = pre["max_length"]
    architecture = pre["architecture"]
    run_dir = Path(checkpoint_path).parent

    if architecture == "bert":
        bert_info = payload.get("bert") or {}
        model_name = bert_info.get("model") or (spec.get("bert") or {}).get(
            "model") or "bert-base-uncased"
        tokenizer_dir = None
        if bert_info.get("tokenizer_dir"):
            candidate = run_dir / bert_info["tokenizer_dir"]
            if candidate.is_dir():
                tokenizer_dir = candidate
        try:
            tokenizer, model = qtt.load_bert(model_name, len(classes),
                                             tokenizer_dir=tokenizer_dir,
                                             from_saved_dir=bool(tokenizer_dir))
        except qtt.TrainingError as exc:
            raise TextInferenceError(str(exc)) from exc
        try:
            model.load_state_dict(payload["state_dict"])
        except Exception as exc:  # noqa: BLE001 - checkpoint/spec drift
            raise TextInferenceError(
                f"The checkpoint does not match its BERT architecture "
                f"({exc.__class__.__name__}).") from exc
        model.eval()
        with torch.no_grad():
            encoded = tokenizer([text], padding=True, truncation=True,
                                max_length=max_length, return_tensors="pt")
            outputs = model(**encoded)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            values = _softmax_row(logits)
        vocab_size = int(tokenizer.vocab_size)
    else:
        vocab = payload.get("vocab") or {}
        if not vocab:
            raise TextInferenceError(
                "The checkpoint does not carry its vocabulary — retrain the model.")
        try:
            model = qtt.build_rnn_model(spec, len(vocab))
            model.load_state_dict(payload["state_dict"])
        except Exception as exc:  # noqa: BLE001 - checkpoint/spec drift
            raise TextInferenceError(
                f"The checkpoint does not match its RNN architecture "
                f"({exc.__class__.__name__}).") from exc
        model.eval()
        with torch.no_grad():
            ids = qtt.encode_rnn_text(text, vocab, pre["lowercase"], max_length)
            logits = model(ids)
            values = _softmax_row(logits)
        vocab_size = len(vocab)

    if len(values) != len(classes):
        raise TextInferenceError(
            "The checkpoint's class order does not match its output size.")
    ranked = sorted(range(len(classes)), key=lambda index: values[index], reverse=True)
    top = [
        {"label": classes[index], "index": index, "probability": round(values[index], 6)}
        for index in ranked[:min(TOP_K, len(classes))]
    ]
    return {
        "prediction": top[0],
        "top": top,
        "classes": len(classes),
        "text": text[:240],
        "preprocess": {
            "max_length": max_length,
            "tokenizer": pre["tokenizer"],
            "lowercase": pre["lowercase"],
            "vocab_size": vocab_size,
        },
    }


def sample_text(version_dir):
    """One held-out example from the frozen text version, with its class label."""
    root = Path(version_dir)
    meta_path = root.parent / f"{root.name}.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    text_meta = (meta.get("meta") or {}).get("text") or {}
    class_labels = [str(label) for label in (text_meta.get("class_labels") or [])]
    examples_path = root / (text_meta.get("examples_path") or "examples.jsonl")
    if not examples_path.exists():
        raise TextInferenceError("The frozen text examples are missing on disk.")
    pools = {"train": [], "val": [], "test": []}
    try:
        with examples_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                split = row.get("split")
                if split in pools:
                    pools[split].append(row)
    except (OSError, ValueError):
        raise TextInferenceError("The frozen text examples could not be read.")
    pool = pools["test"] or pools["val"] or pools["train"]
    if not pool:
        raise TextInferenceError("This version has no text examples to sample.")
    row = random.Random(None).choice(pool)
    index = row.get("label")
    label = (class_labels[index] if isinstance(index, int)
             and 0 <= index < len(class_labels) else str(index))
    return {
        "text": str(row.get("text") or ""),
        "label": label,
        "split": row.get("split") or "train",
    }
