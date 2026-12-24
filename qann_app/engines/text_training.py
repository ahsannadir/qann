"""QANN text-classification trainer — custom RNN/GRU/LSTM or fine-tuned BERT.

Reads the frozen text version (splits, class order, vocabulary and examples),
trains in a background daemon thread, streams the same JSONL events and run
state the image trainer writes, and saves a self-contained ``model.pt`` whose
checkpoint carries the vocabulary/tokenizer contract inference needs.
"""

from __future__ import annotations

import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

from .. import datasets as qd
from .training import RunLog, _batches, _clock, _metrics

try:  # the web app boots without the engine; starting a run explains what is missing
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - depends on the environment
    torch = None
    nn = None

PAD_INDEX = 0
UNK_INDEX = 1
EVAL_BATCH = 128


class TrainingError(RuntimeError):
    """A text run cannot start or had to stop — shown on the run page."""


# ----------------------------------------------------------------- tokenizing

def encode_rnn_texts(texts, vocab, lowercase, max_length):
    """Turn raw strings into a padded LongTensor of vocabulary ids."""
    rows = []
    for text in texts:
        tokens = qd.tokenize_text(text, lowercase)
        ids = [int(vocab.get(token, UNK_INDEX)) for token in tokens[:max_length]]
        if not ids:
            ids = [UNK_INDEX]
        rows.append(ids)
    width = max(len(ids) for ids in rows)
    array = np.zeros((len(rows), width), dtype=np.int64)
    for index, ids in enumerate(rows):
        array[index, :len(ids)] = ids
    return torch.from_numpy(array)


def encode_rnn_text(text, vocab, lowercase, max_length):
    """One example for inference — returns a 1×L LongTensor."""
    tokens = qd.tokenize_text(text, lowercase)
    ids = [int(vocab.get(token, UNK_INDEX)) for token in tokens[:max_length]]
    if not ids:
        ids = [UNK_INDEX]
    return torch.tensor([ids], dtype=torch.long)


# ------------------------------------------------------------------- the model

if nn is not None:
    class RNNClassifier(nn.Module):
        """Embedding → recurrent stack → masked pooling → dropout → linear head."""

        def __init__(self, spec, vocab_size):
            super().__init__()
            cfg = spec.get("rnn") or {}
            embedding_dim = int(cfg.get("embedding_dim") or 128)
            hidden_size = int(cfg.get("hidden_size") or 128)
            num_layers = int(cfg.get("num_layers") or 1)
            bidirectional = bool(cfg.get("bidirectional", True))
            dropout = float(cfg.get("dropout") or 0.0)
            self.cell = str(cfg.get("cell") or "lstm")
            self.pooling = str(cfg.get("pooling") or "mean")
            self.pad_index = PAD_INDEX
            self.embedding = nn.Embedding(int(vocab_size), embedding_dim,
                                          padding_idx=PAD_INDEX)
            rnn_cls = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}.get(
                self.cell, nn.LSTM)
            self.rnn = rnn_cls(
                embedding_dim,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.dropout = nn.Dropout(dropout)
            directions = 2 if bidirectional else 1
            self.classifier = nn.Linear(hidden_size * directions, int(spec["classes"]))

        def forward(self, input_ids):
            embedded = self.embedding(input_ids)
            output, _ = self.rnn(embedded)
            mask = input_ids != self.pad_index
            if self.pooling == "mean":
                weights = mask.unsqueeze(-1).to(output.dtype)
                summed = (output * weights).sum(dim=1)
                pooled = summed / weights.sum(dim=1).clamp(min=1.0)
            elif self.pooling == "max":
                masked = output.masked_fill(~mask.unsqueeze(-1),
                                            torch.finfo(output.dtype).min)
                pooled = masked.max(dim=1).values
            else:  # last valid token
                lengths = mask.sum(dim=1).clamp(min=1)
                index = (lengths - 1).view(-1, 1, 1).expand(-1, 1, output.size(-1))
                pooled = output.gather(1, index).squeeze(1)
            return self.classifier(self.dropout(pooled))
else:  # pragma: no cover - torch missing
    RNNClassifier = None


def build_rnn_model(spec, vocab_size):
    if torch is None or RNNClassifier is None:
        raise TrainingError(
            "PyTorch is not installed in this environment, so text training cannot run. "
            "Install it with `pip install torch` and start the run again."
        )
    return RNNClassifier(spec, int(vocab_size))


def load_bert(model_name, num_labels, tokenizer_dir=None, freeze_encoder=False,
              from_saved_dir=False):
    """Load the WordPiece tokenizer and a pretrained BERT classification model.

    With ``from_saved_dir`` the tokenizer directory (which also carries the
    checkpoint's config.json) rebuilds the model from the saved architecture
    instead of downloading the pretrained weights again. The caller loads the
    run's state_dict into the returned model.
    """
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise TrainingError(
            "BERT needs the `transformers` package — install it with "
            "`pip install transformers` and start the run again."
        ) from exc
    tokenizer_source = model_name
    saved_dir = None
    if tokenizer_dir:
        candidate = Path(tokenizer_dir)
        if (candidate / "tokenizer_config.json").exists():
            tokenizer_source = str(candidate)
            saved_dir = candidate
    rebuild = bool(from_saved_dir and saved_dir is not None
                   and (saved_dir / "config.json").exists())
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_source)
        if rebuild:
            config = transformers.AutoConfig.from_pretrained(str(saved_dir))
            config.num_labels = int(num_labels)
            model = transformers.AutoModelForSequenceClassification.from_config(config)
        else:
            model = transformers.AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=int(num_labels))
    except Exception as exc:  # noqa: BLE001 - download/cache problems must be readable
        raise TrainingError(
            f"The BERT checkpoint “{model_name}” could not be loaded "
            f"({exc.__class__.__name__}: {exc}). Check the Hugging Face download "
            "or your network connection."
        ) from exc
    if freeze_encoder:
        for name, parameter in model.named_parameters():
            if not name.startswith("classifier"):
                parameter.requires_grad = False
    return tokenizer, model


def build_optimizer(name, parameters, lr, weight_decay=0.0):
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(parameters, lr=lr, weight_decay=weight_decay)
    return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)


# ---------------------------------------------------------------- version load

def load_version(meta_path, version_dir):
    """Read the frozen version's examples, class order and vocabulary."""
    try:
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrainingError(
            f"The frozen text version could not be read ({exc.__class__.__name__})."
        ) from exc
    text_meta = (meta.get("meta") or {}).get("text") or {}
    root = Path(version_dir)
    vocab_path = root / (text_meta.get("vocab_path") or "vocab.json")
    examples_path = root / (text_meta.get("examples_path") or "examples.jsonl")
    try:
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrainingError(
            "The frozen version's vocabulary is missing — regenerate the version."
        ) from exc
    splits = {"train": [], "val": [], "test": []}
    try:
        with examples_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                split = row.get("split")
                if split in splits:
                    splits[split].append((str(row.get("text") or ""),
                                          int(row.get("label") or 0)))
    except (OSError, ValueError) as exc:
        raise TrainingError(
            "The frozen version's examples are missing — regenerate the version."
        ) from exc
    return text_meta, vocab, splits


# ---------------------------------------------------------------------- the run

def execute(run_id, spec, dataset, meta_path, version_dir, runs_dir, on_state):
    """Run one text training job to completion. Never raises: failures land in state."""
    run_dir = Path(runs_dir) / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(run_dir / "log.jsonl")
    started = time.time()
    last_emit = [0.0]
    best_path = run_dir / ".best.pt"
    architecture = spec.get("architecture") or "rnn"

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
        "modality": "text",
        "model": {"name": spec["name"], "layers": 0},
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

        text_meta, vocab, splits = load_version(meta_path, version_dir)
        train_items = splits["train"]
        val_items = splits["val"]
        test_items = splits["test"]
        if not train_items or not val_items or not test_items:
            raise TrainingError(
                "This frozen version has an empty split — regenerate it from a labelled "
                "text dataset."
            )

        labels = [str(label) for label in (text_meta.get("class_labels")
                                           or dataset.get("class_labels") or [])]
        n_classes = len(labels)
        if n_classes < 2:
            raise TrainingError("The frozen version needs at least two classes.")
        if n_classes != int(spec["classes"]):
            raise TrainingError(
                f"The model emits {int(spec['classes'])} classes but the version has "
                f"{n_classes}. Re-save the model against this version."
            )
        for text, label in train_items + val_items + test_items:
            if label < 0 or label >= n_classes:
                raise TrainingError("A frozen example points outside the class order.")
            if not text.strip():
                continue

        training = spec["training"]
        epochs = int(training["epochs"])
        batch_size = int(training["batch_size"])
        patience = int(training["patience"])
        loss_name = training.get("loss") or "cross_entropy"
        lr = float(training["lr"])
        weight_decay = float(training.get("weight_decay") or 0.0)
        max_length = int(spec["input"]["max_length"])
        lowercase = bool(text_meta.get("lowercase", True))

        device_name = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_name)
        state["device"] = device_name

        torch.manual_seed(7)
        rng = np.random.RandomState(7)

        tokenizer = None
        bert_name = None
        if architecture == "bert":
            bert_cfg = spec.get("bert") or {}
            bert_name = str(bert_cfg.get("model") or "bert-base-uncased")
            tokenizer, model = load_bert(bert_name, n_classes,
                                         freeze_encoder=bool(bert_cfg.get("freeze_encoder")))
        else:
            model = build_rnn_model(spec, len(vocab))
        model.to(device)

        total_params = int(sum(parameter.numel() for parameter in model.parameters()))
        trainable_params = [parameter for parameter in model.parameters()
                            if parameter.requires_grad]
        if not trainable_params:
            raise TrainingError("This model has no trainable parameters — unfreeze its encoder.")
        trainable_count = int(sum(parameter.numel() for parameter in trainable_params))
        state["params"] = total_params
        state["model"] = {
            "name": spec["name"],
            "layers": 4 if architecture == "rnn" else 14,
        }

        optimizer = build_optimizer(training.get("optimizer") or "adam",
                                    trainable_params, lr, weight_decay)
        scheduler = None
        warmup_ratio = float((spec.get("bert") or {}).get("warmup_ratio") or 0.0) \
            if architecture == "bert" else 0.0
        steps_per_epoch = max(1, len(_batches(len(train_items), batch_size)))
        total_steps = max(1, steps_per_epoch * epochs)
        warmup_steps = int(round(total_steps * warmup_ratio))
        if warmup_steps > 0 and architecture == "bert":
            def lr_lambda(step):
                if step < warmup_steps:
                    return float(step + 1) / float(warmup_steps)
                remaining = max(1, total_steps - warmup_steps)
                return max(0.0, float(total_steps - step) / float(remaining))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        criterion = nn.CrossEntropyLoss()

        def make_batch(items, indices):
            texts = [items[i][0] for i in indices]
            targets = torch.tensor([items[i][1] for i in indices],
                                   dtype=torch.long, device=device)
            if architecture == "rnn":
                inputs = encode_rnn_texts(texts, vocab, lowercase, max_length).to(device)
            else:
                encoded = tokenizer(
                    texts, padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt",
                )
                inputs = {key: value.to(device) for key, value in encoded.items()}
            return inputs, targets

        def forward_from(inputs):
            if architecture == "rnn":
                return model(inputs)
            outputs = model(**inputs)
            return outputs.logits if hasattr(outputs, "logits") else outputs

        # ---------------------------------------------------------- preamble
        arch_text = (
            f"RNN · {spec['rnn']['cell'].upper()} {spec['rnn']['hidden_size']}"
            f"{'×2 (bidirectional)' if spec['rnn']['bidirectional'] else ''} · "
            f"pool {spec['rnn']['pooling']}"
            if architecture == "rnn"
            else f"{bert_name} · fine-tune"
        )
        log.write(f"run {run_id:03d} · {spec['name']} · started {time.strftime('%H:%M:%S')}")
        log.write(
            f"dataset   {dataset['name']} · {n_classes:,} classes · "
            f"{len(train_items) + len(val_items) + len(test_items):,} examples"
        )
        log.write(
            f"split     train {len(train_items):,} · val {len(val_items):,} · "
            f"test {len(test_items):,}"
        )
        log.write(
            f"text      max {max_length} tokens · "
            f"{'wordpiece tokenizer' if architecture == 'bert' else f'vocab {len(vocab):,} · lowercase {lowercase}'}"
        )
        log.write(
            f"model     {arch_text} · {total_params:,} parameters"
            + (f" ({trainable_count:,} trainable)" if trainable_count != total_params else "")
        )
        log.write(
            f"optim     {training.get('optimizer') or 'adam'} · lr {lr:g} · "
            f"batch {batch_size} · {epochs} epochs · early stop "
            f"{patience if patience else 'off'}"
        )
        log.write(f"device    {device_name} · torch {torch.__version__}")
        emit(force=True)

        # ----------------------------------------------------------- epochs
        best_loss = math.inf
        best_acc = -1.0
        best_epoch = 0
        best_epoch_acc = 0.0
        have_best = False
        stale = 0
        history = []
        state["phase"] = "training"
        emit(force=True)

        for epoch in range(1, epochs + 1):
            state["epoch"] = epoch
            batches = _batches(len(train_items), batch_size, rng)
            state["batches"] = len(batches)
            model.train()
            running_loss = 0.0
            correct = 0
            seen = 0
            epoch_start = time.time()

            for step, indices in enumerate(batches, start=1):
                inputs, targets = make_batch(train_items, indices)
                optimizer.zero_grad(set_to_none=True)
                outputs = forward_from(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                if architecture == "rnn":
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                count = int(targets.shape[0])
                running_loss += float(loss.item()) * count
                correct += int((outputs.argmax(dim=1) == targets).sum().item())
                seen += count

                state["batch"] = step
                state["train_loss"] = round(running_loss / max(1, seen), 4)
                state["train_acc"] = round(correct / max(1, seen), 4)
                state["progress"] = round(
                    ((epoch - 1) + step / max(1, len(batches))) / epochs, 4
                )
                elapsed = time.time() - started
                state["eta"] = round(
                    elapsed / max(1e-6, state["progress"]) * (1 - state["progress"]), 1
                )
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
                for indices in _batches(len(val_items), min(EVAL_BATCH, batch_size * 2)):
                    inputs, targets = make_batch(val_items, indices)
                    outputs = forward_from(inputs)
                    val_loss += float(criterion(outputs, targets).item()) * len(indices)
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

            improved = epoch_val_loss < best_loss - 1e-4
            if improved:
                best_loss = epoch_val_loss
                best_epoch = epoch
                best_epoch_acc = epoch_val_acc
                stale = 0
                # Saving to disk keeps peak RAM low for large BERT checkpoints.
                torch.save(model.state_dict(), best_path)
                have_best = True
            else:
                stale += 1
            if epoch_val_acc > best_acc:
                best_acc = epoch_val_acc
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
                    f"early stop at epoch {epoch} — val_loss has not improved in "
                    f"{patience} epoch{'s' if patience != 1 else ''}",
                    "note",
                )
                break

        # ------------------------------------------------------- evaluation
        state["phase"] = "evaluating"
        state["progress"] = 0.99
        emit(force=True)

        if have_best and best_path.exists():
            model.load_state_dict(torch.load(best_path, map_location=device,
                                             weights_only=True))

        test_loss = 0.0
        truths = []
        guesses = []
        model.eval()
        with torch.no_grad():
            for indices in _batches(len(test_items), min(EVAL_BATCH, batch_size * 2)):
                inputs, targets = make_batch(test_items, indices)
                outputs = forward_from(inputs)
                test_loss += float(criterion(outputs, targets).item()) * len(indices)
                truths.extend(targets.tolist())
                guesses.extend(outputs.argmax(dim=1).tolist())

        scored = _metrics(truths, guesses, n_classes)
        test_loss = test_loss / max(1, len(test_items))
        duration = time.time() - started
        checkpoint = run_dir / "model.pt"

        tokenizer_saved = False
        if architecture == "bert" and tokenizer is not None:
            try:
                tokenizer.save_pretrained(run_dir / "tokenizer")
                model.config.save_pretrained(run_dir / "tokenizer")
                tokenizer_saved = True
            except Exception:
                tokenizer_saved = False

        payload = {
            "modality": "text",
            "architecture": architecture,
            "state_dict": model.state_dict(),
            "spec": spec,
            "classes": labels,
            "loss": loss_name,
            "epoch": int(best_epoch),
            "run_id": int(run_id),
            "input": {"max_length": max_length},
            "preprocess": {
                "max_length": max_length,
                "tokenizer": "wordpiece" if architecture == "bert" else "regex-word",
                "lowercase": lowercase,
                "vocab_size": len(vocab) if architecture == "rnn" else None,
            },
        }
        if architecture == "rnn":
            payload["vocab"] = vocab
        else:
            payload["bert"] = {
                "model": bert_name,
                "tokenizer_dir": "tokenizer" if tokenizer_saved else None,
            }
        checkpoint_text = "not saved"
        try:
            torch.save(payload, checkpoint)
            best_path.unlink(missing_ok=True)
            try:
                checkpoint_text = str(checkpoint.relative_to(Path(runs_dir).parent.parent))
            except ValueError:
                checkpoint_text = str(checkpoint)
        except Exception:
            checkpoint_text = "not saved"

        best_path.unlink(missing_ok=True)
        log.write(
            f"best epoch {best_epoch} · val_loss {best_loss:.4f} · "
            f"val_acc {best_epoch_acc:.4f} — checkpoint restored",
            "note",
        )
        log.write(
            f"test      loss {test_loss:.4f} · accuracy {scored['accuracy']:.4f} · "
            f"macro F1 {scored['macro_f1']:.4f} · {scored['samples']:,} examples",
            "result",
        )
        log.write(f"checkpoint {checkpoint_text}", "note")
        log.write(f"run complete · {_clock(duration)}", "done")

        per_class = []
        for index, name in enumerate(labels):
            entry = dict(scored["per_class"][index])
            entry["name"] = name
            per_class.append(entry)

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
                "epochs": len(history),
                "planned_epochs": epochs,
                "stopped_early": bool(state["stopped_early"]),
                "duration": round(duration, 1),
                "params": total_params,
                "trainable_params": trainable_count,
                "device": device_name,
                "checkpoint": checkpoint_text,
                "train": len(train_items),
                "val": len(val_items),
                "test": len(test_items),
                "augmentation": [],
                "normalize": "none",
                "max_length": max_length,
                "vocab_size": len(vocab) if architecture == "rnn" else None,
                "architecture": architecture,
                "tokenizer": "wordpiece" if architecture == "bert" else "regex-word",
                "lowercase": lowercase,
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
    finally:
        best_path.unlink(missing_ok=True)


def launch(run_id, spec, dataset, meta_path, version_dir, runs_dir, on_state):
    """Start a text run on a daemon thread; the caller has already created the row."""
    import threading

    worker = threading.Thread(
        target=execute,
        args=(run_id, spec, dataset, meta_path, version_dir, runs_dir, on_state),
        name=f"qann-text-run-{run_id}",
        daemon=True,
    )
    worker.start()
    return worker
