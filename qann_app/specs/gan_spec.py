"""QANN image-generation specs — a Deep Convolutional GAN (DCGAN).

One architecture is offered: ``gan``. A generator maps a random latent vector
to an image with ConvTranspose2d upsampling ending in Tanh, and a discriminator
maps an image to one real/fake logit with strided convolutions. Both networks
are trained together with binary cross-entropy.

The spec is small and JSON-safe. It carries the square image size, channels,
generator/discriminator settings and the training budget; the frozen dataset
version owns the image count, size and channels.
"""

from __future__ import annotations

import math

ENGINE = "gan"
ARCHITECTURE_IDS = ("gan",)
ARCHITECTURES = (
    {
        "id": "gan",
        "name": "GAN",
        "family": "Generative",
        "summary": "DCGAN — latent noise → generator upsamples → discriminator scores real vs fake.",
        "note": "Trains from scratch on CPU or GPU. No labels are needed.",
    },
)
ALLOWED_SIZES = (16, 32, 64, 128, 256)
CHANNEL_OPTIONS = (1, 3)
OPTIMIZERS = ("adam", "adamw", "rmsprop", "sgd")
LOSSES = ("bce",)

DEFAULT_TRAINING = {
    "optimizer": "adam",
    "lr": 0.0002,
    "batch_size": 32,
    "epochs": 40,
    "patience": 15,
    "loss": "bce",
    "weight_decay": 0.0,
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


def _pick(value, options, default):
    return value if value in options else default


def _size(value, default=64):
    try:
        out = int(value)
    except (TypeError, ValueError):
        return default
    if out in ALLOWED_SIZES:
        return out
    # Snap an unexpected number to the nearest allowed size.
    return min(ALLOWED_SIZES, key=lambda item: abs(item - out))


def normalize_spec(raw):
    """Coerce anything into a complete, safe image-generation spec."""
    raw = raw if isinstance(raw, dict) else {}
    architecture = "gan"
    source = raw.get("input") if isinstance(raw.get("input"), dict) else {}
    raw_gan = raw.get("gan") if isinstance(raw.get("gan"), dict) else {}
    raw_training = raw.get("training") if isinstance(raw.get("training"), dict) else {}

    width = _size(source.get("width") or raw.get("image_size"),
                  _size(source.get("height") or raw.get("image_size"), 64))
    channels = int(source.get("channels") or raw.get("channels") or 3)
    if channels not in CHANNEL_OPTIONS:
        channels = 3

    version_id = raw.get("version_id")
    try:
        version_id = int(version_id) if version_id not in (None, "", 0) else None
    except (TypeError, ValueError):
        version_id = None

    training = {
        "optimizer": _pick(str(raw_training.get("optimizer") or "adam").lower(),
                           OPTIMIZERS, "adam"),
        "loss": _pick(str(raw_training.get("loss") or "bce").lower(), LOSSES, "bce"),
        "lr": round(_float(raw_training.get("lr"), DEFAULT_TRAINING["lr"], 1e-6, 1.0), 7),
        "batch_size": _int(raw_training.get("batch_size"), DEFAULT_TRAINING["batch_size"],
                           2, 1024),
        "epochs": _int(raw_training.get("epochs"), DEFAULT_TRAINING["epochs"], 1, 500),
        "patience": _int(raw_training.get("patience"), DEFAULT_TRAINING["patience"], 0, 100),
        "weight_decay": round(_float(raw_training.get("weight_decay"),
                                     DEFAULT_TRAINING["weight_decay"], 0.0, 1.0), 5),
    }

    return {
        "name": str(raw.get("name") or "").strip()[:80] or "Untitled GAN",
        "engine": ENGINE,
        "architecture": architecture,
        "version_id": version_id,
        "input": {"width": width, "height": width, "channels": channels},
        "gan": {
            "latent_dim": _int(raw_gan.get("latent_dim"), 100, 8, 512),
            "generator_channels": _int(raw_gan.get("generator_channels"), 32, 8, 256),
            "discriminator_channels": _int(raw_gan.get("discriminator_channels"), 32, 8, 256),
            "leaky_slope": round(_float(raw_gan.get("leaky_slope"), 0.2, 0.0, 0.5), 2),
        },
        "training": training,
    }


def default_spec(contract=None):
    """A ready-to-edit GAN spec for a freshly opened studio."""
    contract = contract or {}
    width = contract.get("width") or contract.get("height") or 64
    channels = contract.get("channels") or 3
    return normalize_spec({
        "name": "Untitled GAN",
        "architecture": "gan",
        "input": {"width": width, "height": width, "channels": channels},
        "gan": {
            "latent_dim": 100,
            "generator_channels": 32,
            "discriminator_channels": 32,
            "leaky_slope": 0.2,
        },
        "training": DEFAULT_TRAINING,
    })


def _steps_for(size):
    return int(round(math.log2(int(size)))) - 2


def generator_shapes(size, channels, base):
    """(steps, start_channels, [(in, out), ...]) for the transpose-conv stack."""
    steps = max(1, _steps_for(size))
    start = int(base) * 4
    cur = start
    shapes = []
    for step in range(steps):
        last = step == steps - 1
        nxt = int(channels) if last else max(2, start >> (step + 1))
        shapes.append((cur, nxt))
        cur = nxt
    return steps, start, shapes


def discriminator_shapes(size, base):
    """Channel level for each strided convolution, ending at size/2^steps = 4."""
    steps = max(1, _steps_for(size))
    return steps, [int(base) * (2 ** index) for index in range(steps)]


def parameter_counts(spec):
    """Exact parameter counts of the generator and discriminator networks."""
    size = int(spec["input"]["width"])
    channels = int(spec["input"]["channels"])
    cfg = spec["gan"]
    latent = int(cfg["latent_dim"])
    steps, start, shapes = generator_shapes(size, channels, cfg["generator_channels"])
    generator = latent * (start * 16) + (start * 16)
    for index, (in_ch, out_ch) in enumerate(shapes):
        generator += in_ch * out_ch * 4 * 4
        if index != len(shapes) - 1:
            generator += 2 * out_ch  # BatchNorm weight + bias

    d_steps, levels = discriminator_shapes(size, cfg["discriminator_channels"])
    discriminator = channels * levels[0] * 16 + levels[0]  # first conv has bias
    for index in range(1, len(levels)):
        discriminator += levels[index - 1] * levels[index] * 16
        discriminator += 2 * levels[index]  # BatchNorm
    discriminator += levels[-1] * 16 + 1  # final linear logit

    return {
        "generator": int(generator),
        "discriminator": int(discriminator),
        "total": int(generator + discriminator),
        "steps": steps,
        "discriminator_steps": d_steps,
    }


def analyze(spec, contract=None):
    """Estimate parameters and report why a GAN is or is not trainable."""
    spec = normalize_spec(spec)
    contract = contract or {}
    errors, warnings = [], []

    width = int(spec["input"]["width"])
    channels = int(spec["input"]["channels"])
    if width not in ALLOWED_SIZES:
        errors.append({"index": None,
                       "message": "Image size must be one of "
                                  + ", ".join(str(size) for size in ALLOWED_SIZES) + "."})
    if channels not in CHANNEL_OPTIONS:
        errors.append({"index": None,
                       "message": "Image channels must be 1 (grayscale) or 3 (RGB)."})

    declared_w = int(contract.get("width") or 0)
    declared_h = int(contract.get("height") or 0)
    declared_c = int(contract.get("channels") or 0)
    if declared_w and declared_w != width:
        warnings.append(f"The frozen version is {declared_w}×{declared_h} but the model "
                        f"declares {width}×{width}.")
    if declared_c and declared_c != channels:
        warnings.append(f"The frozen version has {declared_c} channel(s) but the model "
                        f"declares {channels}.")

    counts = parameter_counts(spec)
    steps = counts["steps"]
    cfg = spec["gan"]
    layers = (1 + 2 * steps) + (2 * steps + 2)
    detail = (f"z {cfg['latent_dim']} → Linear {generator_shapes(width, channels, cfg['generator_channels'])[1] * 16:,} "
              f"→ {steps}× ConvTranspose up to {width}×{width}×{channels} → Tanh · "
              f"Discriminator {steps}× Conv down → 1 logit")
    output = f"{width}×{width}×{channels} images"

    return {
        "spec": spec,
        "params": counts["total"],
        "generator_params": counts["generator"],
        "discriminator_params": counts["discriminator"],
        "layers": layers,
        "output": output,
        "detail": detail,
        "steps": steps,
        "errors": errors,
        "warnings": warnings,
        "valid": not errors,
    }


def summary(analysis):
    """The small blob the dashboard stores beside a saved model."""
    return {
        "params": analysis["params"],
        "generator_params": analysis.get("generator_params", 0),
        "discriminator_params": analysis.get("discriminator_params", 0),
        "layers": analysis["layers"],
        "output": analysis["output"],
        "detail": analysis["detail"],
        "warnings": len(analysis["warnings"]),
    }


def architecture_label(spec):
    return "GAN"


def architecture_entry(arch_id):
    return next((item for item in ARCHITECTURES if item["id"] == arch_id), None)
