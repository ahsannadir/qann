"""QANN image-generation trainer — a DCGAN on a ZIP of unlabelled images.

Runs in a background daemon thread owned by the app, streams the same JSONL
events and run state the other trainers write, and saves a self-contained
``model.pt`` carrying the generator and discriminator weights plus the image
contract inference needs.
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
from .training import RunLog, _batches, _clock

try:  # the web app boots without the engine; starting a run explains what is missing
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - depends on the environment
    torch = None
    nn = None
    F = None

CACHE_LIMIT_BYTES = 320 * 1024 * 1024
EVAL_BATCH = 64
IMAGE_MODES = {1: "L", 3: "RGB"}


class TrainingError(RuntimeError):
    """A GAN run cannot start or had to stop — shown on the run page."""


# ------------------------------------------------------------------- networks

def _layout(spec):
    from ..specs import gan_spec as qg

    width = int(spec["input"]["width"])
    channels = int(spec["input"]["channels"])
    cfg = spec["gan"]
    steps, start, g_shapes = qg.generator_shapes(
        width, channels, cfg["generator_channels"])
    d_steps, d_levels = qg.discriminator_shapes(
        width, cfg["discriminator_channels"])
    return steps, start, g_shapes, d_steps, d_levels


if nn is not None:
    class Generator(nn.Module):
        """Latent vector → Linear → reshape 4×4 → ConvTranspose stack → Tanh."""

        def __init__(self, spec):
            super().__init__()
            steps, start, shapes, _d_steps, _levels = _layout(spec)
            latent = int(spec["gan"]["latent_dim"])
            self.latent = latent
            self.start = start
            self.steps = steps
            self.project = nn.Linear(latent, start * 4 * 4)
            blocks = []
            for index, (in_ch, out_ch) in enumerate(shapes):
                layers = [nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False)]
                if index != len(shapes) - 1:
                    layers += [nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
                else:
                    layers += [nn.Tanh()]
                blocks.append(nn.Sequential(*layers))
            self.blocks = nn.ModuleList(blocks)

        def forward(self, noise):
            out = self.project(noise).view(-1, self.start, 4, 4)
            for block in self.blocks:
                out = block(out)
            return out

    class Discriminator(nn.Module):
        """Image → strided Conv2d stack with BatchNorm → one real/fake logit."""

        def __init__(self, spec):
            super().__init__()
            _steps, _start, _shapes, _d_steps, levels = _layout(spec)
            channels = int(spec["input"]["channels"])
            slope = float(spec["gan"].get("leaky_slope") or 0.2)
            self.slope = slope
            layers = [nn.Conv2d(channels, levels[0], 4, 2, 1, bias=True),
                      nn.LeakyReLU(slope, inplace=True)]
            for index in range(1, len(levels)):
                layers += [
                    nn.Conv2d(levels[index - 1], levels[index], 4, 2, 1, bias=False),
                    nn.BatchNorm2d(levels[index]),
                    nn.LeakyReLU(slope, inplace=True),
                ]
            self.features = nn.Sequential(*layers)
            self.head = nn.Linear(levels[-1] * 4 * 4, 1)

        def forward(self, images):
            out = self.features(images)
            return self.head(out.flatten(1))
else:  # pragma: no cover - torch missing
    Generator = None
    Discriminator = None


def build_generator(spec):
    if torch is None or Generator is None:
        raise TrainingError(
            "PyTorch is not installed in this environment, so the GAN cannot run. "
            "Install it with `pip install torch` and start the run again."
        )
    return Generator(spec)


def build_discriminator(spec):
    if torch is None or Discriminator is None:
        raise TrainingError(
            "PyTorch is not installed in this environment, so the GAN cannot run. "
            "Install it with `pip install torch` and start the run again."
        )
    return Discriminator(spec)


# --------------------------------------------------------------- archive load

class ImageBank:
    """Decodes and caches archive images resized to the run's square contract."""

    def __init__(self, zip_path, width, height, channels, count):
        self.zip_path = Path(zip_path)
        self.width = int(width)
        self.height = int(height)
        self.channels = int(channels)
        self.mode = IMAGE_MODES.get(self.channels, "RGB")
        self.zf = zipfile.ZipFile(self.zip_path)
        self.cache = {}
        footprint = int(count) * self.width * self.height * self.channels
        self.cache_enabled = footprint <= CACHE_LIMIT_BYTES

    def close(self):
        try:
            self.zf.close()
        except Exception:
            pass

    def _decode(self, name):
        from PIL import Image

        blob = self.zf.read(name)
        with Image.open(io.BytesIO(blob)) as image:
            image = image.convert(self.mode).resize(
                (self.width, self.height), Image.BILINEAR)
            arr = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        if arr.ndim == 2:
            arr = arr[:, :, None]
        return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)), dtype=np.float32)

    def sample(self, name):
        if self.cache_enabled:
            cached = self.cache.get(name)
            if cached is None:
                cached = self._decode(name)
                self.cache[name] = cached
            return cached
        return self._decode(name)


def _archive_names(zip_path):
    with zipfile.ZipFile(zip_path) as archive:
        return qd.generation_members(archive.namelist())


def _split_names(names):
    counts = qd.generation_split(len(names))
    test = names[:counts["test"]]
    val = names[counts["test"]:counts["test"] + counts["val"]]
    train = names[counts["test"] + counts["val"]:]
    return train, val, test


# ------------------------------------------------------------------- training

def _batch_loss(pred, target_value):
    target = torch.full_like(pred, float(target_value))
    return F.binary_cross_entropy_with_logits(pred, target)


def _evaluate(names, bank, generator, discriminator, device, latent, seed=4321):
    """Score held-out images: G loss, D loss, D scores, fool rate and D accuracy."""
    generator.eval()
    discriminator.eval()
    total = 0
    g_sum = d_sum = real_sum = fake_sum = 0.0
    fool = real_correct = 0
    generator_rng = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        for start in range(0, len(names), EVAL_BATCH):
            chunk = names[start:start + EVAL_BATCH]
            count = len(chunk)
            real = torch.from_numpy(
                np.stack([bank.sample(name) for name in chunk])).to(device)
            noise = torch.randn(count, latent, generator=generator_rng).to(device)
            fake = generator(noise)
            real_logits = discriminator(real)
            fake_logits = discriminator(fake)
            loss_g = _batch_loss(fake_logits, 1.0)
            loss_d = 0.5 * (_batch_loss(real_logits, 1.0) + _batch_loss(fake_logits, 0.0))
            g_sum += float(loss_g.item()) * count
            d_sum += float(loss_d.item()) * count
            real_sum += float(torch.sigmoid(real_logits).sum().item())
            fake_sum += float(torch.sigmoid(fake_logits).sum().item())
            fool += int((fake_logits > 0).sum().item())
            real_correct += int((real_logits > 0).sum().item())
            total += count
    total = max(1, total)
    fool_rate = fool / total
    d_acc = (real_correct + (total - fool)) / (2.0 * total)
    return {
        "g_loss": g_sum / total,
        "d_loss": d_sum / total,
        "real_score": real_sum / total,
        "fake_score": fake_sum / total,
        "fool_rate": fool_rate,
        "d_acc": d_acc,
        "samples": total,
    }


def execute(run_id, spec, dataset, upload_path, meta_path, runs_dir, on_state):
    """Run one GAN job to completion. Never raises: failures land in state."""
    run_dir = Path(runs_dir) / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(run_dir / "log.jsonl")
    started = time.time()
    last_emit = [0.0]
    width = int(spec["input"]["width"])
    height = int(spec["input"]["height"])
    channels = int(spec["input"]["channels"])
    latent = int(spec["gan"]["latent_dim"])

    state = {
        "status": "running",
        "phase": "preparing",
        "message": "",
        "epoch": 0,
        "epochs": int(spec["training"]["epochs"]),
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
        "params": 0,
        "generator_params": 0,
        "discriminator_params": 0,
        "history": [],
        "stopped_early": False,
        "model": {"name": spec["name"], "layers": 0},
        "dataset": {"name": dataset["name"], "images": 0},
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
        batch_size = max(2, int(training["batch_size"]))
        patience = int(training["patience"])
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_name)
        state["device"] = device_name

        names = _archive_names(Path(upload_path))
        if not names:
            raise TrainingError("The archive has no images a GAN could learn from.")
        train_names, val_names, test_names = _split_names(names)
        if len(train_names) < 2:
            raise TrainingError(
                "Image generation needs at least 10 images so train, validation and "
                f"test splits can be formed — this archive has {len(names)}."
            )
        eval_names = test_names or val_names or train_names
        state["dataset"]["images"] = len(names)
        emit(force=True)

        bank = ImageBank(Path(upload_path), width, height, channels, len(names))
        try:
            torch.manual_seed(7)
            generator = build_generator(spec).to(device)
            discriminator = build_discriminator(spec).to(device)
            generator_params = int(sum(p.numel() for p in generator.parameters()))
            discriminator_params = int(sum(p.numel() for p in discriminator.parameters()))
            total_params = generator_params + discriminator_params
            layers = 4 * max(1, int(round(math.log2(width))) - 2) + 3
            state["params"] = total_params
            state["generator_params"] = generator_params
            state["discriminator_params"] = discriminator_params
            state["model"] = {"name": spec["name"], "layers": layers}

            optimizer_name = str(training["optimizer"]).lower()
            lr = float(training["lr"])
            weight_decay = float(training.get("weight_decay") or 0.0)

            def make_optimizer(parameters):
                if optimizer_name == "adamw":
                    return torch.optim.AdamW(parameters, lr=lr, betas=(0.5, 0.999),
                                             weight_decay=weight_decay)
                if optimizer_name == "rmsprop":
                    return torch.optim.RMSprop(parameters, lr=lr, weight_decay=weight_decay)
                if optimizer_name == "sgd":
                    return torch.optim.SGD(parameters, lr=lr, momentum=0.9,
                                           weight_decay=weight_decay)
                return torch.optim.Adam(parameters, lr=lr, betas=(0.5, 0.999),
                                        weight_decay=weight_decay)

            optimizer_g = make_optimizer(generator.parameters())
            optimizer_d = make_optimizer(discriminator.parameters())

            # ---------------------------------------------------------- preamble
            log.write(f"run {run_id:03d} · {spec['name']} · started {time.strftime('%H:%M:%S')}")
            log.write(
                f"dataset   {dataset['name']} · {len(names):,} images · "
                f"{width}×{height} · {channels} channel{'s' if channels != 1 else ''}"
            )
            log.write(
                f"split     train {len(train_names):,} · val {len(val_names):,} · "
                f"test {len(test_names):,}"
            )
            log.write(
                f"model     GAN · latent {latent} · generator {generator_params:,} params · "
                f"discriminator {discriminator_params:,} params"
            )
            log.write(
                f"optim     {optimizer_name} · lr {lr:g} · batch {batch_size} · "
                f"{epochs} epochs · early stop {patience if patience else 'off'}"
            )
            log.write(f"device    {device_name} · torch {torch.__version__}")
            emit(force=True)

            # ----------------------------------------------------------- epochs
            rng = np.random.RandomState(7)
            best_g_loss = math.inf
            best_fool = 0.5
            best_epoch = 0
            best_state = None
            stale = 0
            history = []
            state["phase"] = "training"
            emit(force=True)

            for epoch in range(1, epochs + 1):
                state["epoch"] = epoch
                batches = _batches(len(train_names), batch_size, rng,
                                   avoid_singleton=True)
                state["batches"] = len(batches)
                generator.train()
                discriminator.train()
                epoch_g = epoch_d = 0.0
                epoch_fool = epoch_real = 0
                seen = 0
                epoch_start = time.time()

                for step, indices in enumerate(batches, start=1):
                    names_batch = [train_names[i] for i in indices]
                    count = len(names_batch)
                    real = torch.from_numpy(
                        np.stack([bank.sample(name) for name in names_batch])).to(device)

                    # Discriminator step: real → 1, generated → 0.
                    optimizer_d.zero_grad(set_to_none=True)
                    real_logits = discriminator(real)
                    noise = torch.randn(count, latent, device=device)
                    fake = generator(noise).detach()
                    fake_logits = discriminator(fake)
                    loss_d = 0.5 * (_batch_loss(real_logits, 1.0)
                                    + _batch_loss(fake_logits, 0.0))
                    loss_d.backward()
                    optimizer_d.step()

                    # Generator step: non-saturating loss, D(fake) should read real.
                    optimizer_g.zero_grad(set_to_none=True)
                    discriminator.zero_grad(set_to_none=True)
                    noise = torch.randn(count, latent, device=device)
                    fake = generator(noise)
                    fake_logits = discriminator(fake)
                    loss_g = _batch_loss(fake_logits, 1.0)
                    loss_g.backward()
                    optimizer_g.step()

                    epoch_g += float(loss_g.item()) * count
                    epoch_d += float(loss_d.item()) * count
                    epoch_fool += int((fake_logits > 0).sum().item())
                    epoch_real += int((real_logits > 0).sum().item())
                    seen += count

                    state["batch"] = step
                    state["g_loss"] = round(epoch_g / seen, 4)
                    state["d_loss"] = round(epoch_d / seen, 4)
                    state["d_acc"] = round((epoch_real + seen - epoch_fool) / (2.0 * seen), 4)
                    state["progress"] = round(
                        ((epoch - 1) + step / max(1, len(batches))) / epochs, 4
                    )
                    elapsed = time.time() - started
                    state["eta"] = round(
                        elapsed / max(1e-6, state["progress"]) * (1 - state["progress"]), 1)
                    if len(batches) > 1 and (step % max(1, len(batches) // 4) == 0
                                             or step == len(batches)):
                        log.write(
                            f"  step {step:>3}/{len(batches)} · "
                            f"G {state['g_loss']:.4f} · D {state['d_loss']:.4f}",
                            "step",
                        )
                    emit()

                # ------------------------------------------------------- validate
                val = _evaluate(val_names or train_names, bank, generator,
                                discriminator, device, latent)
                epoch_g = epoch_g / max(1, seen)
                epoch_d = epoch_d / max(1, seen)
                d_acc = (epoch_real + seen - epoch_fool) / (2.0 * max(1, seen))
                seconds = time.time() - epoch_start

                state.update({
                    "g_loss": round(epoch_g, 4),
                    "d_loss": round(epoch_d, 4),
                    "d_acc": round(d_acc, 4),
                    "val_g_loss": round(val["g_loss"], 4),
                    "val_d_loss": round(val["d_loss"], 4),
                    "fool_rate": round(val["fool_rate"], 4),
                    "real_score": round(val["real_score"], 4),
                    "fake_score": round(val["fake_score"], 4),
                    "eta": round((time.time() - started) / epoch * (epochs - epoch), 1),
                })
                history.append({
                    "epoch": epoch,
                    "g_loss": round(epoch_g, 4),
                    "d_loss": round(epoch_d, 4),
                    "d_acc": round(d_acc, 4),
                    "val_g_loss": round(val["g_loss"], 4),
                    "val_d_loss": round(val["d_loss"], 4),
                    "fool_rate": round(val["fool_rate"], 4),
                    "real_score": round(val["real_score"], 4),
                    "fake_score": round(val["fake_score"], 4),
                    "seconds": round(seconds, 2),
                })
                state["history"] = history

                improved = val["g_loss"] < best_g_loss - 1e-4
                if improved:
                    best_g_loss = val["g_loss"]
                    best_fool = val["fool_rate"]
                    best_epoch = epoch
                    stale = 0
                    best_state = (
                        {key: value.detach().clone()
                         for key, value in generator.state_dict().items()},
                        {key: value.detach().clone()
                         for key, value in discriminator.state_dict().items()},
                    )
                else:
                    stale += 1
                state["best_g_loss"] = round(best_g_loss, 4)
                state["best_fool_rate"] = round(best_fool, 4)
                state["best_epoch"] = best_epoch
                emit(force=True)

                log.write(
                    f"epoch {epoch:>2}/{epochs} · G {epoch_g:.4f} · D {epoch_d:.4f} · "
                    f"val G {val['g_loss']:.4f} · fool {val['fool_rate']:.2f} · "
                    f"D acc {val['d_acc']:.2f} · {seconds:.1f}s"
                    + ("  ↑ best" if improved else ""),
                    "epoch",
                )

                if patience and stale >= patience:
                    state["stopped_early"] = True
                    log.write(
                        f"early stop at epoch {epoch} — validation generator loss has not "
                        f"improved in {patience} epoch{'s' if patience != 1 else ''}",
                        "note",
                    )
                    break

            # ------------------------------------------------------- evaluation
            state["phase"] = "evaluating"
            state["progress"] = 0.99
            emit(force=True)

            if best_state is not None:
                generator.load_state_dict(best_state[0])
                discriminator.load_state_dict(best_state[1])

            scored = _evaluate(eval_names, bank, generator, discriminator,
                               device, latent)
            duration = time.time() - started
            checkpoint = run_dir / "model.pt"
            try:
                torch.save({
                    "state_dict_generator": generator.state_dict(),
                    "state_dict_discriminator": discriminator.state_dict(),
                    "spec": spec,
                    "architecture": "gan",
                    "latent_dim": latent,
                    "epoch": int(best_epoch),
                    "run_id": int(run_id),
                    "preprocess": {
                        "width": width,
                        "height": height,
                        "channels": channels,
                    },
                }, checkpoint)
                try:
                    checkpoint_text = str(checkpoint.relative_to(Path(runs_dir).parent.parent))
                except ValueError:
                    checkpoint_text = str(checkpoint)
            except Exception:
                checkpoint_text = "not saved"

            log.write(
                f"best epoch {best_epoch} · val G {best_g_loss:.4f} — generator restored",
                "note",
            )
            log.write(
                f"test      G {scored['g_loss']:.4f} · D {scored['d_loss']:.4f} · "
                f"fool rate {scored['fool_rate']:.2f} · {scored['samples']:,} images",
                "result",
            )
            log.write(f"checkpoint {checkpoint_text}", "note")
            log.write(f"run complete · {_clock(duration)}", "done")

            evaluated_on = ("test" if test_names
                            else "val" if val_names else "train")
            results = {
                "test": {
                    "g_loss": round(scored["g_loss"], 4),
                    "d_loss": round(scored["d_loss"], 4),
                    "real_score": round(scored["real_score"], 4),
                    "fake_score": round(scored["fake_score"], 4),
                    "fool_rate": round(scored["fool_rate"], 4),
                    "d_acc": round(scored["d_acc"], 4),
                    "samples": int(scored["samples"]),
                    "evaluated_on": evaluated_on,
                },
                "classes": [],
                "per_class": [],
                "history": history,
                "best": {
                    "epoch": best_epoch,
                    "g_loss": round(best_g_loss, 4),
                    "fool_rate": round(best_fool, 4),
                },
                "run": {
                    "epochs": len(history),
                    "planned_epochs": epochs,
                    "stopped_early": bool(state["stopped_early"]),
                    "duration": round(duration, 1),
                    "params": total_params,
                    "generator_params": generator_params,
                    "discriminator_params": discriminator_params,
                    "device": device_name,
                    "checkpoint": checkpoint_text,
                    "train": len(train_names),
                    "val": len(val_names),
                    "test": len(test_names),
                    "image_size": width,
                    "channels": channels,
                    "latent_dim": latent,
                    "architecture": "gan",
                    "evaluated_on": evaluated_on,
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
            bank.close()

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
    """Start a GAN run on a daemon thread; the caller has already created the row."""
    import threading

    worker = threading.Thread(
        target=execute,
        args=(run_id, spec, dataset, upload_path, meta_path, runs_dir, on_state),
        name=f"qann-gan-run-{run_id}",
        daemon=True,
    )
    worker.start()
    return worker
