"""QANN detection trainer — fine-tune a YOLO26 detector on a frozen version.

Runs as its own process (``python -m qann_app.engines.detection_training --db … --run-id …``)
because Ultralytics starts DataLoader workers and installs its own signal
handlers; a Flask daemon thread is the wrong place for that. Progress is
persisted to the same ``runs`` row, ``log.jsonl`` and ``model.pt`` that the
classification trainer writes, so the existing run page and poller keep working.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from ..specs import detection_spec as qy
from ..storage import db as qdb
from .training import RunLog


def _stamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _link_tree(src: Path, dst: Path):
    """Hardlink the frozen dataset into the run; fall back to a copy."""
    for path in sorted(src.rglob("*")):
        target = dst / path.relative_to(src)
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)


def _write_yaml(root: Path, names):
    lines = [f"path: {root}", "train: images/train", "val: images/val"]
    test_dir = root / "images" / "test"
    if test_dir.is_dir() and any(test_dir.iterdir()):
        lines.append("test: images/test")
    lines.append(f"nc: {len(names)}")
    lines.append("names:")
    for index, name in enumerate(names):
        lines.append(f"  {index}: '{str(name).replace(chr(39), chr(39) * 2)}'")
    path = root.parent / "data.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


AUGMENT_ARGS = {
    "standard": {},
    "light": {"mosaic": 0.5, "mixup": 0.0, "copy_paste": 0.0, "close_mosaic": 10},
    "none": {
        "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
        "fliplr": 0.0, "flipud": 0.0, "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0,
        "scale": 0.0, "translate": 0.0, "degrees": 0.0, "shear": 0.0,
        "perspective": 0.0,
    },
}


def execute(db_path: Path, run_id: int):
    run = qdb.get_run(db_path, run_id)
    if run is None:
        raise SystemExit(f"run {run_id} does not exist")
    config = json.loads(run["config_json"])
    spec = qy.normalize_spec(config.get("detection") or {})
    training = spec["training"]
    # Resolve so Ultralytics does not prepend runs/detect/ to a relative path.
    run_dir = (Path(config.get("runs_dir") or "data/runs") / str(run_id)).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(run_dir / "log.jsonl")
    started = time.time()

    epochs = int(training["epochs"])
    state = {
        "status": "running",
        "phase": "preparing",
        "message": "",
        "epoch": 0,
        "epochs": epochs,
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
        "box_loss": None,
        "cls_loss": None,
        "dfl_loss": None,
        "mAP50": None,
        "mAP50_95": None,
        "model": {"name": spec["name"], "layers": 0},
        "dataset": {
            "name": config.get("dataset_name"),
            "classes": int(spec["classes"]),
            "labels": list(spec["class_labels"]),
        },
    }
    best = {"mAP50_95": -1.0, "epoch": 0, "mAP50": None}

    def persist(status=None, results=None):
        state["elapsed"] = round(time.time() - started, 1)
        qdb.save_run(db_path, run_id, status or state.get("status") or "running",
                     json.dumps(state), results, _stamp())

    def emit(phase=None):
        if phase:
            state["phase"] = phase
        persist()

    try:
        try:
            from ultralytics import YOLO
        except ImportError:
            raise RuntimeError(
                "Ultralytics is not installed in this environment. "
                "Run `pip install ultralytics torchvision` and start the run again."
            )

        source = Path(config["data_root"])
        if not source.is_dir():
            raise RuntimeError("The frozen version's dataset folder is missing — re-freeze it.")

        dataset_dir = run_dir / "dataset"
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir, ignore_errors=True)
        _link_tree(source, dataset_dir)
        names = list(spec["class_labels"]) or [
            f"class_{index}" for index in range(int(spec["classes"]))
        ]
        data_yaml = _write_yaml(dataset_dir, names)
        counts = config.get("counts") or {}
        log.write(f"run {run_id:03d} · {spec['name']} · started {time.strftime('%H:%M:%S')}")
        log.write(
            f"dataset   {config.get('dataset_name')} · {len(names)} classes · "
            f"train {counts.get('train', 0):,} · val {counts.get('val', 0):,} · "
            f"test {counts.get('test', 0):,}"
        )
        log.write(
            f"model     {spec['architecture']} · imgsz {spec['input']['imgsz']} · "
            f"pretrained {spec.get('weights')}"
        )
        log.write(
            f"optim     {training['optimizer']} · lr {training['lr'] or 'auto'} · "
            f"batch {training['batch_size']} · {epochs} epochs · early stop "
            f"{training['patience'] or 'off'} · aug {training['augment']}"
        )
        emit("training")

        weights = config.get("weights_path")
        model = YOLO(weights or f"{spec['architecture']}.pt")
        try:
            params = int(sum(value.numel() for value in model.model.parameters()))
            state["params"] = params
        except Exception:
            params = 0

        seen_epochs = set()
        batch_counter = {"value": 0}

        def on_train_start(trainer):
            log.write(f"device    {trainer.device} · torch {__import__('torch').__version__}")
            state["batches"] = len(getattr(trainer, "train_loader", []) or [])
            emit("training")

        def on_train_epoch_start(trainer):
            batch_counter["value"] = 0
            state["batch"] = 0

        def on_train_batch_end(trainer):
            batch_counter["value"] += 1
            state["batch"] = batch_counter["value"]

        def on_fit_epoch_end(trainer):
            metrics = dict(getattr(trainer, "metrics", {}) or {})
            # Train losses live on tloss, not in trainer.metrics.
            try:
                losses = trainer.label_loss_items(getattr(trainer, "tloss", None),
                                                  prefix="train")
            except Exception:
                losses = {}
            values = {**losses, **metrics}

            def pick(*keys, default=None):
                for key in keys:
                    value = values.get(key)
                    if isinstance(value, (int, float)):
                        return float(value)
                return default

            epoch = min(epochs, int(getattr(trainer, "epoch", 0)) + 1)
            if epoch in seen_epochs:
                return
            seen_epochs.add(epoch)
            box_loss = pick("train/box_loss")
            cls_loss = pick("train/cls_loss")
            dfl_loss = pick("train/dfl_loss")
            val_box = pick("val/box_loss", default=box_loss)
            map50 = pick("metrics/mAP50(B)")
            map50_95 = pick("metrics/mAP50-95(B)")
            state.update({
                "epoch": epoch,
                "box_loss": round(box_loss, 4) if box_loss is not None else None,
                "cls_loss": round(cls_loss, 4) if cls_loss is not None else None,
                "dfl_loss": round(dfl_loss, 4) if dfl_loss is not None else None,
                "train_loss": round(box_loss, 4) if box_loss is not None else None,
                "val_loss": round(val_box, 4) if val_box is not None else None,
                "train_acc": round(map50, 4) if map50 is not None else None,
                "val_acc": round(map50_95, 4) if map50_95 is not None else None,
                "mAP50": round(map50, 4) if map50 is not None else None,
                "mAP50_95": round(map50_95, 4) if map50_95 is not None else None,
                "progress": round(epoch / max(1, epochs), 4),
                "eta": round((time.time() - started) / max(1, epoch) * max(0, epochs - epoch), 1),
            })
            if map50_95 is not None and map50_95 > best["mAP50_95"]:
                best.update({"mAP50_95": map50_95, "epoch": epoch, "mAP50": map50})
            state["best_epoch"] = best["epoch"]
            state["best_val_acc"] = round(best["mAP50_95"], 4) if best["mAP50_95"] >= 0 else None
            state["best_val_loss"] = state["val_loss"]
            entry = {
                "epoch": epoch,
                "train_loss": state["train_loss"],
                "val_loss": state["val_loss"],
                "train_acc": state["train_acc"],
                "val_acc": state["val_acc"],
                "box_loss": state["box_loss"],
                "cls_loss": state["cls_loss"],
                "dfl_loss": state["dfl_loss"],
                "mAP50": state["mAP50"],
                "mAP50_95": state["mAP50_95"],
                "seconds": round(time.time() - started, 1),
            }
            # Ultralytics fires the hook once more after the final validation;
            # replace that epoch instead of appending a phantom one.
            if state["history"] and state["history"][-1].get("epoch") == epoch:
                state["history"][-1] = entry
            else:
                state["history"].append(entry)
            log.write(
                f"epoch {epoch:>2}/{epochs} · box {state['box_loss']} · cls {state['cls_loss']} · "
                f"mAP50 {state['mAP50']} · mAP50-95 {state['mAP50_95']} · "
                f"{round(time.time() - started, 1)}s"
                + ("  ↑ best" if best["epoch"] == epoch else ""),
                "epoch",
            )
            emit("training")

        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_train_batch_end", on_train_batch_end)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

        train_args = {
            "data": str(data_yaml),
            "epochs": epochs,
            "imgsz": int(spec["input"]["imgsz"]),
            "batch": int(training["batch_size"]),
            "patience": int(training["patience"]),
            "optimizer": training["optimizer"],
            "seed": int(training["seed"]),
            "workers": int(training["workers"]),
            "device": "cpu",
            "amp": False,
            "cache": False,
            "plots": False,
            "verbose": False,
            "project": str(run_dir / "ultralytics"),
            "name": "train",
            "exist_ok": True,
        }
        if float(training["lr"]) > 0:
            train_args["lr0"] = float(training["lr"])
        train_args.update(AUGMENT_ARGS.get(training["augment"], {}))

        model.train(**train_args)

        weights_dir = run_dir / "ultralytics" / "train" / "weights"
        checkpoint = run_dir / "model.pt"
        if (weights_dir / "best.pt").exists():
            shutil.copy2(weights_dir / "best.pt", checkpoint)
        elif (weights_dir / "last.pt").exists():
            shutil.copy2(weights_dir / "last.pt", checkpoint)
        else:
            raise RuntimeError("Training finished but no weights were saved.")

        state["phase"] = "evaluating"
        state["progress"] = 0.99
        emit()

        test_dir = dataset_dir / "images" / "test"
        split = "test" if test_dir.is_dir() and any(test_dir.iterdir()) else "val"
        metrics = model.val(
            data=str(data_yaml), split=split,
            imgsz=int(spec["input"]["imgsz"]), batch=int(training["batch_size"]),
            device="cpu", plots=False, verbose=False,
        )
        box = metrics.box
        names_map = metrics.names if isinstance(metrics.names, dict) else {
            index: name for index, name in enumerate(metrics.names)
        }
        def instances_by_class(split_name):
            counts_by_class = {}
            folder = dataset_dir / "labels" / split_name
            if not folder.is_dir():
                return counts_by_class
            for path in folder.glob("*.txt"):
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    continue
                for line in lines:
                    fields = line.split()
                    if not fields:
                        continue
                    try:
                        index = int(float(fields[0]))
                    except ValueError:
                        continue
                    counts_by_class[index] = counts_by_class.get(index, 0) + 1
            return counts_by_class

        support = instances_by_class(split)
        per_class = []
        ap_index = getattr(box, "ap_class_index", None)
        ap_index = list(ap_index) if ap_index is not None else []
        for position, class_index in enumerate(ap_index):
            class_index = int(class_index)
            entry = {
                "name": str(names_map.get(class_index, f"class_{class_index}")),
                "index": class_index,
                "ap50": round(float(box.ap50[position]), 4) if position < len(box.ap50) else 0.0,
                "ap50_95": round(float(box.ap[position]), 4) if position < len(box.ap) else 0.0,
                "precision": round(float(box.p[position]), 4) if position < len(box.p) else 0.0,
                "recall": round(float(box.r[position]), 4) if position < len(box.r) else 0.0,
                "support": int(support.get(class_index, 0)),
            }
            per_class.append(entry)

        duration = time.time() - started
        state["phase"] = "complete"
        state["status"] = "completed"
        state["progress"] = 1.0
        state["eta"] = 0.0
        state["mAP50"] = round(float(box.map50), 4)
        state["mAP50_95"] = round(float(box.map), 4)
        state["val_acc"] = state["mAP50_95"]
        state["train_acc"] = state["mAP50"]

        results = {
            "task": "detect",
            "test": {
                "mAP50": round(float(box.map50), 4),
                "mAP50_95": round(float(box.map), 4),
                "precision": round(float(box.mp), 4),
                "recall": round(float(box.mr), 4),
                "samples": int(counts.get(split) or 0),
                "instances": int(sum(support.values())),
                "evaluated_on": split,
            },
            "classes": names,
            "per_class": per_class,
            "history": state["history"],
            "best": {
                "epoch": best["epoch"],
                "mAP50": round(best["mAP50"], 4) if best["mAP50"] is not None else None,
                "mAP50_95": round(best["mAP50_95"], 4) if best["mAP50_95"] >= 0 else None,
            },
            "run": {
                "epochs": len(state["history"]),
                "planned_epochs": epochs,
                "stopped_early": len(state["history"]) < epochs,
                "duration": round(duration, 1),
                "params": params,
                "device": "cpu",
                "checkpoint": str(checkpoint),
                "train": int(counts.get("train") or 0),
                "val": int(counts.get("val") or 0),
                "test": int(counts.get("test") or 0),
                "imgsz": int(spec["input"]["imgsz"]),
                "batch": int(training["batch_size"]),
                "model": spec["architecture"],
                "augmentation": [training["augment"]],
                "evaluated_on": split,
            },
        }
        log.write(
            f"{split} mAP50 {results['test']['mAP50']:.4f} · "
            f"mAP50-95 {results['test']['mAP50_95']:.4f} · "
            f"precision {results['test']['precision']:.4f} · "
            f"recall {results['test']['recall']:.4f}",
            "result",
        )
        log.write(f"checkpoint {checkpoint}", "note")
        log.write(f"run complete · {round(duration, 1)}s", "done")
        persist("completed", json.dumps(results))
    except Exception as exc:  # noqa: BLE001 - the run page reports the failure
        state["status"] = "failed"
        state["phase"] = "failed"
        state["message"] = f"{exc.__class__.__name__}: {exc}" if not str(exc) else str(exc)
        try:
            log.write(f"failed — {state['message']}", "error")
            for line in traceback.format_exc().strip().splitlines()[-4:]:
                log.write(line, "error")
        except Exception:
            pass
        state["elapsed"] = round(time.time() - started, 1)
        persist("failed", None)


def main():
    parser = argparse.ArgumentParser(description="QANN YOLO detection trainer")
    parser.add_argument("--db", required=True)
    parser.add_argument("--run-id", type=int, required=True)
    args = parser.parse_args()
    execute(Path(args.db), args.run_id)


if __name__ == "__main__":
    main()
