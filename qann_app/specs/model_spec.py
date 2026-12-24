"""QANN model specs — sanitising, tensor-shape inference, parameter and MAC counts.

The presets cover convolutional families (CNN, ResNet, DenseNet, VGG),
MobileNetV2's depthwise-separable stack, and the fully connected MLP baseline,
which flattens its input before the dense stack.

One sequential graph. Shapes are stored and shown H×W×C (the order the studio
draws); PyTorch itself runs C×H×W. Convolutions offer odd kernels only, so
padding "same" resolves to k // 2 and a stride-s convolution returns
ceil(n / s) spatial units; "valid" returns floor((n + 2p - k) / s) + 1.

A `residual` layer is one ResNet block (two 3×3 convolutions, or the three-conv
bottleneck) with its shortcut: identity when stride is 1 and channels match,
otherwise a 1×1 projection. It keeps the graph sequential while still carrying
the skip connection the paper defines. Likewise a `denseblock` is one DenseNet
block (BN-ReLU-1×1 → BN-ReLU-3×3, growth channels concatenated onto the input)
plus its optional compression transition, and a `separable` layer is one
MobileNetV2 inverted residual: 1×1 expansion → 3×3 depthwise → 1×1 projection,
with an identity shortcut when the stride is 1 and the channels match.

The presets at the bottom rebuild the published ResNet-18/34/50, DenseNet-121,
VGG-16 and MobileNetV2 block layouts. Their parameter counts are checked against
torchvision in tests.

The studio's JavaScript mirrors this file for live updates; both must agree, so
change them together.
"""

from __future__ import annotations

MAX_LAYERS = 64

ARCHITECTURE_IDS = ("cnn", "mlp", "mobilenetv2", "resnet18", "resnet34", "resnet50",
                    "densenet121", "vgg16")

TYPE_LABELS = {
    "conv2d": "Conv2D",
    "residual": "Residual",
    "denseblock": "DenseBlock",
    "separable": "DepthwiseSep",
    "activation": "Activation",
    "maxpool2d": "MaxPool2D",
    "avgpool2d": "AvgPool2D",
    "batchnorm": "BatchNorm",
    "dropout": "Dropout",
    "globalavgpool": "GlobalAvgPool",
    "flatten": "Flatten",
    "dense": "Dense",
}

ACTIVATIONS = {
    "relu": "ReLU",
    "relu6": "ReLU6",
    "leaky_relu": "LeakyReLU",
    "elu": "ELU",
    "sigmoid": "Sigmoid",
    "tanh": "Tanh",
    "softmax": "Softmax",
}
OPTIMIZERS = ("adam", "adamw", "sgd", "rmsprop")
LOSSES = ("cross_entropy", "binary_cross_entropy", "mse")
PADDINGS = ("same", "valid")

DEFAULT_TRAINING = {
    "optimizer": "adam",
    "lr": 0.001,
    "batch_size": 64,
    "epochs": 25,
    "patience": 3,
    "loss": "cross_entropy",
}


# --------------------------------------------------------------- sanitising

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


def _base_layer(kind):
    """A fresh layer dict with the defaults for its type."""
    if kind == "conv2d":
        return {"type": kind, "filters": 32, "kernel": 3, "stride": 1,
                "padding": "same", "bias": True}
    if kind == "activation":
        return {"type": kind, "fn": "relu"}
    if kind in ("maxpool2d", "avgpool2d"):
        return {"type": kind, "kernel": 2, "stride": 2, "padding": "valid"}
    if kind == "residual":
        return {"type": kind, "variant": "basic", "filters": 64, "stride": 1}
    if kind == "denseblock":
        return {"type": kind, "layers": 6, "growth": 32, "transition": True,
                "compression": 0.5}
    if kind == "separable":
        return {"type": kind, "expansion": 6, "filters": 32, "stride": 1}
    if kind == "dropout":
        return {"type": kind, "rate": 0.3}
    if kind == "dense":
        return {"type": kind, "units": 128, "bias": True}
    return {"type": kind}


def _normalize_layer(raw):
    if not isinstance(raw, dict) or raw.get("type") not in TYPE_LABELS:
        return None
    kind = raw["type"]
    layer = _base_layer(kind)
    if kind == "conv2d":
        layer["filters"] = _int(raw.get("filters"), 32, 1, 2048)
        layer["kernel"] = _pick(_int(raw.get("kernel"), 3, 1, 7), (1, 3, 5, 7), 3)
        layer["stride"] = _int(raw.get("stride"), 1, 1, 4)
        layer["padding"] = _pick(str(raw.get("padding") or "same").lower(), PADDINGS, "same")
        layer["bias"] = _bool(raw.get("bias"), True)
    elif kind == "activation":
        layer["fn"] = _pick(str(raw.get("fn") or "relu").lower(), tuple(ACTIVATIONS), "relu")
    elif kind in ("maxpool2d", "avgpool2d"):
        layer["kernel"] = _int(raw.get("kernel"), 2, 1, 7)
        layer["stride"] = _int(raw.get("stride"), layer["kernel"], 1, 7)
        layer["padding"] = _pick(str(raw.get("padding") or "valid").lower(), PADDINGS, "valid")
    elif kind == "residual":
        layer["variant"] = _pick(str(raw.get("variant") or "basic").lower(),
                                 ("basic", "bottleneck"), "basic")
        filters = _int(raw.get("filters"), 64, 1, 2048)
        # The bottleneck's 1×1 expander splits the output into four planes.
        layer["filters"] = max(4, filters - filters % 4) if layer["variant"] == "bottleneck" else filters
        layer["stride"] = _int(raw.get("stride"), 1, 1, 2)
    elif kind == "denseblock":
        layer["layers"] = _int(raw.get("layers"), 6, 1, 64)
        layer["growth"] = _int(raw.get("growth"), 32, 1, 512)
        layer["transition"] = _bool(raw.get("transition"), True)
        layer["compression"] = round(_float(raw.get("compression"), 0.5, 0.1, 1.0), 2)
    elif kind == "separable":
        filters = _int(raw.get("filters"), 32, 1, 2048)
        layer["filters"] = max(4, filters - filters % 4)
        layer["expansion"] = _pick(_int(raw.get("expansion"), 6, 1, 8),
                                   (1, 2, 3, 4, 6, 8), 6)
        layer["stride"] = _int(raw.get("stride"), 1, 1, 2)
    elif kind == "dropout":
        layer["rate"] = round(_float(raw.get("rate"), 0.3, 0.0, 0.9), 2)
    elif kind == "dense":
        layer["units"] = _int(raw.get("units"), 128, 1, 8192)
        layer["bias"] = _bool(raw.get("bias"), True)
    return layer


def normalize_spec(raw):
    """Coerce anything into a complete, safe CNN spec."""
    raw = raw if isinstance(raw, dict) else {}

    name = str(raw.get("name") or "").strip()[:80] or "Untitled CNN"
    source = raw.get("input") if isinstance(raw.get("input"), dict) else {}
    height = _int(source.get("height"), 28, 8, 1024)
    width = _int(source.get("width"), 28, 8, 1024)
    channels = _int(source.get("channels"), 1, 1, 4)
    classes = _int(raw.get("classes"), 10, 2, 10000)

    layers = []
    for item in (raw.get("layers") or [])[:MAX_LAYERS]:
        layer = _normalize_layer(item) if isinstance(item, dict) else None
        if layer is not None:
            layers.append(layer)
    for index, layer in enumerate(layers):
        layer["id"] = f"l{index + 1}"

    training = raw.get("training") if isinstance(raw.get("training"), dict) else {}
    version_id = raw.get("version_id")
    try:
        version_id = int(version_id) if version_id not in (None, "", 0) else None
    except (TypeError, ValueError):
        version_id = None
    architecture = str(raw.get("architecture") or "cnn").strip().lower()
    if architecture not in ARCHITECTURE_IDS:
        architecture = "cnn"

    return {
        "name": name,
        "architecture": architecture,
        "version_id": version_id,
        "input": {"height": height, "width": width, "channels": channels},
        "classes": classes,
        "layers": layers,
        "training": {
            "optimizer": _pick(str(training.get("optimizer") or "adam").lower(), OPTIMIZERS, "adam"),
            "loss": _pick(str(training.get("loss") or "cross_entropy").lower(), LOSSES, "cross_entropy"),
            "lr": round(_float(training.get("lr"), 0.001, 1e-6, 1.0), 6),
            "batch_size": _int(training.get("batch_size"), 64, 1, 4096),
            "epochs": _int(training.get("epochs"), 25, 1, 500),
            "patience": _int(training.get("patience"), 3, 0, 50),
        },
    }


def default_spec():
    """The minimal working CNN a new studio session opens with (MNIST-shaped):
    one convolution, one pool, one dense classifier — six layers."""
    layers = [
        {"type": "conv2d", "filters": 32, "kernel": 3, "stride": 1, "padding": "same"},
        {"type": "activation", "fn": "relu"},
        {"type": "maxpool2d", "kernel": 2, "stride": 2},
        {"type": "flatten"},
        {"type": "dense", "units": 10},
        {"type": "activation", "fn": "softmax"},
    ]
    return normalize_spec({
        "name": "Untitled CNN",
        "input": {"height": 28, "width": 28, "channels": 1},
        "classes": 10,
        "layers": layers,
    })


# ------------------------------------------------------- dataset adaptation

def _last_dense(spec):
    for layer in reversed(spec["layers"]):
        if layer["type"] == "dense":
            return layer
    return None


def _retarget_head(spec):
    """Make the classifier emit exactly one score per class."""
    head = _last_dense(spec)
    if head is None:
        return False
    head["units"] = spec["classes"]
    return True


def _ensure_head(spec):
    """Give an unfinished graph a Flatten → Dense(classes) → Softmax head."""
    analysis = analyze(spec)
    if analysis["errors"] or _last_dense(spec) is not None or not spec["layers"]:
        return
    shape = analysis["last_shape"]
    if shape is not None and len(shape) == 3:
        spec["layers"].append({"type": "flatten"})
    spec["layers"].append({"type": "dense", "units": spec["classes"], "bias": True})
    spec["layers"].append({"type": "activation", "fn": "softmax"})
    for index, layer in enumerate(spec["layers"]):
        layer["id"] = f"l{index + 1}"


def _fit_spatial(spec):
    """A smaller resolution can starve the pooling stack: drop the pooling layers
    that no longer fit, and let valid-padded convolutions fall back to same."""
    for _ in range(MAX_LAYERS):
        analysis = analyze(spec)
        error = next((e for e in analysis["errors"] if e["index"] is not None), None)
        if error is None:
            return analysis["valid"]
        layer = spec["layers"][error["index"]]
        if layer["type"] in ("maxpool2d", "avgpool2d"):
            del spec["layers"][error["index"]]
        elif layer["type"] == "conv2d" and layer["padding"] == "valid":
            layer["padding"] = "same"
        elif layer["type"] == "denseblock" and layer.get("transition"):
            # A tiny input cannot afford another halving; keep the block, drop
            # only its transition so the channels keep growing on the same grid.
            layer["transition"] = False
        else:
            return False
    return False


def adapt_to_dataset(raw_spec, dataset):
    """Rewrite a spec so it can run on a frozen dataset version.

    The version owns the input contract: its pipeline resolution and channel
    count replace the hand-set input, its class count replaces `classes`, the
    classifier head is retargeted to emit one score per class, and downsampling
    that no longer fits the new resolution is repaired.
    """
    spec = normalize_spec(raw_spec)
    spec["version_id"] = dataset.get("id")

    width, height = dataset.get("width"), dataset.get("height")
    if width and height:
        spec["input"]["width"] = _int(width, spec["input"]["width"], 8, 1024)
        spec["input"]["height"] = _int(height, spec["input"]["height"], 8, 1024)
    channels = _int(dataset.get("channels"), 0, 0, 4)
    if channels:
        spec["input"]["channels"] = channels
    classes = _int(dataset.get("classes"), 0, 0, 10000)
    if classes >= 2:
        spec["classes"] = classes

    _fit_spatial(spec)
    _ensure_head(spec)
    _retarget_head(spec)
    return spec


# ------------------------------------------------------------------ analysis

def _shape_label(shape):
    if shape is None:
        return "—"
    return "×".join(str(v) for v in shape)


def _detail(layer, before, rank):
    kind = layer["type"]
    if kind == "conv2d":
        return (f"{layer['kernel']}×{layer['kernel']} · {layer['filters']} filters"
                f" · stride {layer['stride']} · {layer['padding']}")
    if kind == "activation":
        return ACTIVATIONS.get(layer["fn"], layer["fn"])
    if kind in ("maxpool2d", "avgpool2d"):
        return (f"{layer['kernel']}×{layer['kernel']} · stride {layer['stride']}"
                + (" · same" if layer.get("padding") == "same" else ""))
    if kind == "residual":
        convs = "1×1 · 3×3 · 1×1" if layer["variant"] == "bottleneck" else "2× 3×3"
        shortcut = "identity"
        if before is not None and (layer["stride"] != 1 or before[2] != layer["filters"]):
            shortcut = "projection"
        return (f"{convs} · {layer['filters']} out · stride {layer['stride']} · {shortcut}")
    if kind == "denseblock":
        return (f"{layer['layers']} layers · growth {layer['growth']}"
                + (f" · transition ×{layer['compression']:.2f}" if layer["transition"]
                   else " · no transition"))
    if kind == "separable":
        shortcut = (layer["expansion"] != 1 and layer["stride"] == 1
                    and before is not None and before[2] == layer["filters"])
        expand = "" if layer["expansion"] == 1 else f"×{layer['expansion']} expand · "
        return (f"{expand}3×3 depthwise · {layer['filters']} out · stride {layer['stride']}"
                f" · {'identity' if shortcut else 'no shortcut'}")
    if kind == "dropout":
        return f"p = {layer['rate']:.2f}"
    if kind == "dense":
        return f"{layer['units']} units"
    if kind == "batchnorm":
        if before is None:
            return "—"
        if rank == 4:
            return f"over {before[2]} channels"
        if rank == 2:
            return f"over {before[0]} features"
        return "—"
    if kind == "globalavgpool":
        return "→ 1×1 spatial"
    if kind == "flatten":
        return "→ 1-D vector"
    return ""


def analyze(raw_spec):
    """Walk the graph. Returns per-layer shapes/params plus errors and warnings."""
    spec = normalize_spec(raw_spec)
    data = spec["input"]
    classes = spec["classes"]

    rank = 4
    shape = (data["height"], data["width"], data["channels"])

    rows = []
    errors = []
    warnings = []
    total_params = 0
    total_macs = 0
    broken = False

    for index, layer in enumerate(spec["layers"]):
        kind = layer["type"]
        before, before_rank = shape, rank
        detail = _detail(layer, before, before_rank)
        params = macs = 0
        error = None
        out_shape = None

        if not broken:
            if kind == "conv2d":
                if rank != 4:
                    error = "Conv2D needs a 4-D image tensor; the tensor is flat at this point."
                else:
                    k, s, f = layer["kernel"], layer["stride"], layer["filters"]
                    if layer["padding"] == "same":
                        oh, ow = -(-before[0] // s), -(-before[1] // s)
                    else:
                        oh, ow = (before[0] - k) // s + 1, (before[1] - k) // s + 1
                    if oh < 1 or ow < 1:
                        error = (f"A {k}×{k} kernel with stride {s} and {layer['padding']} "
                                 f"padding does not fit a {before[0]}×{before[1]} input.")
                    else:
                        shape = (oh, ow, f)
                        params = (k * k * before[2] + (1 if layer["bias"] else 0)) * f
                        macs = oh * ow * f * k * k * before[2]
            elif kind == "residual":
                if rank != 4:
                    error = "A residual block needs a 4-D image tensor."
                else:
                    s, cout = layer["stride"], layer["filters"]
                    cin = before[2]
                    oh, ow = -(-before[0] // s), -(-before[1] // s)
                    projection = s != 1 or cin != cout
                    if layer["variant"] == "bottleneck":
                        mid = max(1, cout // 4)
                        params = cin * mid + 2 * mid + 9 * mid * mid + 2 * mid
                        params += mid * cout + 2 * cout
                        macs = oh * ow * (cin * mid + 9 * mid * mid + cout * mid)
                    else:
                        params = 9 * cin * cout + 2 * cout + 9 * cout * cout + 2 * cout
                        macs = oh * ow * (9 * cin * cout + 9 * cout * cout)
                    if projection:
                        params += cin * cout + 2 * cout
                        macs += oh * ow * cin * cout
                    shape = (oh, ow, cout)
            elif kind == "separable":
                if rank != 4:
                    error = "A depthwise-separable block needs a 4-D image tensor."
                else:
                    s, cout, cin = layer["stride"], layer["filters"], before[2]
                    mid = cin * layer["expansion"]
                    oh, ow = -(-before[0] // s), -(-before[1] // s)
                    # 1×1 expand → depthwise 3×3 → 1×1 project, each followed by
                    # batch norm; the identity shortcut carries no parameters.
                    # Expansion 1 means the expand stage is absent altogether.
                    expand = mid * cin + 2 * mid if layer["expansion"] != 1 else 0
                    params = expand + 9 * mid + 2 * mid + mid * cout + 2 * cout
                    macs = oh * ow * (expand + 9 * mid + mid * cout)
                    shape = (oh, ow, cout)
            elif kind == "denseblock":
                if rank != 4:
                    error = "A dense block needs a 4-D image tensor."
                else:
                    growth, count = layer["growth"], layer["layers"]
                    inner = 4 * growth
                    cin = before[2]
                    for _ in range(count):
                        # BN → ReLU → 1×1 (4g) → BN → ReLU → 3×3 (g), concatenated.
                        params += 2 * cin + cin * inner + 2 * inner + 9 * inner * growth
                        macs += before[0] * before[1] * (cin * inner + 9 * inner * growth)
                        cin += growth
                    if layer["transition"]:
                        cout = max(1, int(cin * layer["compression"]))
                        params += 2 * cin + cin * cout
                        macs += before[0] * before[1] * cin * cout
                        oh, ow = before[0] // 2, before[1] // 2
                        if oh < 1 or ow < 1:
                            error = (f"The transition pool does not fit a {before[0]}×{before[1]} "
                                     "input.")
                        else:
                            shape = (oh, ow, cout)
                    else:
                        shape = (before[0], before[1], cin)
            elif kind in ("maxpool2d", "avgpool2d"):
                if rank != 4:
                    error = "Pooling needs a 4-D image tensor; the tensor is flat at this point."
                else:
                    k, s = layer["kernel"], layer["stride"]
                    pad = k // 2 if layer.get("padding") == "same" else 0
                    oh = (before[0] + 2 * pad - k) // s + 1
                    ow = (before[1] + 2 * pad - k) // s + 1
                    if oh < 1 or ow < 1:
                        error = (f"A {k}×{k} pool with stride {s} does not fit a "
                                 f"{before[0]}×{before[1]} input.")
                    else:
                        shape = (oh, ow, before[2])
            elif kind == "globalavgpool":
                if rank != 4:
                    error = "Global average pool needs a 4-D image tensor."
                else:
                    shape = (1, 1, before[2])
            elif kind == "flatten":
                if rank == 2:
                    error = "The tensor is already flat — remove this Flatten."
                else:
                    shape = (before[0] * before[1] * before[2],)
                    rank = 2
            elif kind == "dense":
                if rank != 2:
                    error = "Dense expects a flat vector — add Flatten or Global average pool first."
                else:
                    shape = (layer["units"],)
                    params = (before[0] + (1 if layer["bias"] else 0)) * layer["units"]
                    macs = before[0] * layer["units"]
            elif kind == "batchnorm":
                if rank == 4:
                    params = 2 * before[2]
                elif rank == 2:
                    params = 2 * before[0]
                else:
                    error = "BatchNorm needs a shaped tensor."

            if error:
                errors.append({"index": index, "message": error})
                broken = True
                shape, rank = None, 0
            else:
                out_shape = shape
                total_params += params
                total_macs += macs

        rows.append({
            "id": layer["id"],
            "index": index,
            "type": kind,
            "label": TYPE_LABELS[kind],
            "detail": detail,
            "in_shape": _shape_label(before),
            "out_shape": _shape_label(out_shape),
            "params": params,
            "macs": macs,
            "error": error,
        })

    last_shape = tuple(shape) if (not broken and shape is not None and rank in (2, 4)) else None

    if not spec["layers"]:
        errors.append({"index": None, "message": "Add at least one layer to start the graph."})
    elif not broken:
        if rank == 4:
            warnings.append("The graph still ends in a 4-D tensor — add a Flatten and a "
                            "Dense layer to emit class scores.")
        elif shape[0] != classes:
            warnings.append(f"The last layer emits {shape[0]} units but the model declares "
                            f"{classes} classes.")
        if not any(layer["type"] == "dense" for layer in spec["layers"]):
            warnings.append("No Dense layer — this graph has no classifier head yet.")

    return {
        "spec": spec,
        "layers": rows,
        "layers_count": len(rows),
        "total_params": total_params,
        "total_macs": total_macs,
        "input_shape": _shape_label((data["height"], data["width"], data["channels"])),
        "output_shape": None if (broken or shape is None) else _shape_label(shape),
        "last_shape": last_shape,
        "classes": classes,
        "errors": errors,
        "warnings": warnings,
        "valid": not errors,
    }


def summary(analysis):
    """The small blob the dashboard shows for a saved model."""
    return {
        "params": analysis["total_params"],
        "macs": analysis["total_macs"],
        "layers": analysis["layers_count"],
        "output": analysis["output_shape"] or "—",
        "warnings": len(analysis["warnings"]),
    }


# ------------------------------------------------------------ architectures
# Block layouts follow the published papers. ResNet: 7×7/2 stem, max-pool /2,
# then four stages whose first block (after stage one) has stride 2. DenseNet-121:
# the same stem, then four dense blocks (6 · 12 · 24 · 16 layers, growth 32) with
# 1×1 → 3×3 pairs concatenated, and a transition halving the channels between
# blocks. VGG-16 is the D configuration: 13 convolutions, max-pool after each
# stage, three dense layers with dropout 0.5 between the first two. MobileNetV2
# keeps the 3×3/2 stem, then runs inverted residuals whose expansion ratio and
# output width follow the paper's table (t=6 everywhere but the first block).
# The MLP is the fully connected baseline: flatten → 512 → 256 → classes, with
# dropout between.

RESNET_STAGES = {
    "resnet18": (2, 2, 2, 2),
    "resnet34": (3, 4, 6, 3),
    "resnet50": (3, 4, 6, 3),
}
RESNET_VARIANTS = {"resnet18": "basic", "resnet34": "basic", "resnet50": "bottleneck"}

VGG16_CONV = (64, 64, 128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 512)
VGG16_POOL_AFTER = frozenset((1, 3, 6, 9, 12))  # zero-based convolution index

DENSENET_BLOCKS = {"densenet121": (6, 12, 24, 16)}
DENSENET_GROWTH = 32

# (expansion ratio, output channels, repeats, stride of the first repeat)
MOBILENET_V2_STAGES = (
    (1, 16, 1, 1),
    (6, 24, 2, 2),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1),
)

ARCHITECTURES = (
    {
        "id": "mlp",
        "name": "MLP",
        "family": "MLP",
        "depth": 3,
        "blocks": "hidden 512 → 256",
        "paper": "Rumelhart, Hinton & Williams, 1986 — Learning representations by back-propagating errors",
        "summary": "Fully connected baseline: flatten the input, two hidden dense layers (512, 256) with dropout, then a softmax head.",
        "meta": "3 weight layers · hidden 512 → 256",
        "note": "No pretrained weights — a 784 → 512 → 256 → classes baseline on flattened pixels.",
    },
    {
        "id": "mobilenetv2",
        "name": "MobileNetV2",
        "family": "MobileNet",
        "depth": 53,
        "blocks": "17 inverted residuals",
        "paper": "Sandler, Howard, Zhu, Zhmoginov & Chen, 2018 — MobileNetV2: Inverted Residuals and Linear Bottlenecks",
        "top1": "72.0%",
        "summary": "Depthwise-separable blocks — 1×1 expansion, 3×3 depthwise, 1×1 linear projection — and a 1280-channel head after the last residual.",
    },
    {
        "id": "resnet18",
        "name": "ResNet-18",
        "family": "ResNet",
        "depth": 18,
        "blocks": "2 · 2 · 2 · 2",
        "paper": "He, Zhang, Ren & Sun, 2015 — Deep Residual Learning for Image Recognition",
        "top1": "69.8%",
        "summary": "7×7 stride-2 stem, four stages of two basic residual blocks, 512-channel head.",
    },
    {
        "id": "resnet34",
        "name": "ResNet-34",
        "family": "ResNet",
        "depth": 34,
        "blocks": "3 · 4 · 6 · 3",
        "paper": "He, Zhang, Ren & Sun, 2015 — Deep Residual Learning for Image Recognition",
        "top1": "73.3%",
        "summary": "The same stem and widths as ResNet-18, with deeper stages of basic blocks.",
    },
    {
        "id": "resnet50",
        "name": "ResNet-50",
        "family": "ResNet",
        "depth": 50,
        "blocks": "3 · 4 · 6 · 3",
        "paper": "He, Zhang, Ren & Sun, 2015 — Deep Residual Learning for Image Recognition",
        "top1": "76.1%",
        "summary": "Bottleneck blocks — 1×1, 3×3, 1×1 — expanding each stage to 4× its planes.",
    },
    {
        "id": "densenet121",
        "name": "DenseNet-121",
        "family": "DenseNet",
        "depth": 121,
        "blocks": "6 · 12 · 24 · 16",
        "paper": "Huang, Liu, van der Maaten & Weinberger, 2017 — Densely Connected Convolutional Networks",
        "top1": "74.4%",
        "summary": "Four dense blocks with 32-channel growth, every layer concatenated onto the next, transitions halving the channels.",
    },
    {
        "id": "vgg16",
        "name": "VGG-16",
        "family": "VGG",
        "depth": 16,
        "blocks": "2 · 2 · 3 · 3 · 3",
        "paper": "Simonyan & Zisserman, 2014 — Very Deep Convolutional Networks for Large-Scale Image Recognition",
        "top1": "71.6%",
        "summary": "The D configuration: 13 convolutions down to 7×7, then 4096 → 4096 → classes.",
    },
)


def _mlp_layers(classes):
    """The proposal's MLP baseline: flattened input, two hidden dense layers
    with dropout, and a softmax classifier head. No spatial layers, so the
    first dense layer owns H×W×C input features."""
    return [
        {"type": "flatten"},
        {"type": "dense", "units": 512, "bias": True},
        {"type": "activation", "fn": "relu"},
        {"type": "dropout", "rate": 0.2},
        {"type": "dense", "units": 256, "bias": True},
        {"type": "activation", "fn": "relu"},
        {"type": "dropout", "rate": 0.2},
        {"type": "dense", "units": classes, "bias": True},
        {"type": "activation", "fn": "softmax"},
    ]


def _mobilenet_layers(classes):
    """MobileNetV2: a 3×3/2 stem, seventeen inverted residuals, then 1×1 → 1280
    with a ReLU6 and a global pool before the classifier. Every convolution is
    bias-free because batch norm follows it, as the paper's tables assume."""
    layers = [
        {"type": "conv2d", "filters": 32, "kernel": 3, "stride": 2,
         "padding": "same", "bias": False},
        {"type": "batchnorm"},
        {"type": "activation", "fn": "relu6"},
    ]
    for expansion, filters, repeats, stride in MOBILENET_V2_STAGES:
        for index in range(repeats):
            layers.append({
                "type": "separable",
                "expansion": expansion,
                "filters": filters,
                "stride": stride if index == 0 else 1,
            })
    layers += [
        {"type": "conv2d", "filters": 1280, "kernel": 1, "stride": 1,
         "padding": "same", "bias": False},
        {"type": "batchnorm"},
        {"type": "activation", "fn": "relu6"},
        {"type": "globalavgpool"},
        {"type": "flatten"},
        {"type": "dense", "units": classes},
        {"type": "activation", "fn": "softmax"},
    ]
    return layers


def _resnet_layers(arch_id, classes):
    layers = [
        {"type": "conv2d", "filters": 64, "kernel": 7, "stride": 2,
         "padding": "same", "bias": False},
        {"type": "batchnorm"},
        {"type": "activation", "fn": "relu"},
        {"type": "maxpool2d", "kernel": 3, "stride": 2, "padding": "same"},
    ]
    variant = RESNET_VARIANTS[arch_id]
    for stage, count in enumerate(RESNET_STAGES[arch_id]):
        # A bottleneck expands its 1×1/3×3 planes by 4, so stage one is 256-wide.
        filters = 64 * (2 ** stage) * (4 if variant == "bottleneck" else 1)
        for block in range(count):
            layers.append({
                "type": "residual",
                "variant": variant,
                "filters": filters,
                "stride": 2 if stage and block == 0 else 1,
            })
    # Global pool leaves a 1×1 spatial tensor; Flatten turns it into the vector
    # the Dense head consumes (the engine keeps rank explicit, like Keras did not).
    layers += [
        {"type": "globalavgpool"},
        {"type": "flatten"},
        {"type": "dense", "units": classes},
        {"type": "activation", "fn": "softmax"},
    ]
    return layers


def _densenet_layers(classes):
    layers = [
        {"type": "conv2d", "filters": 64, "kernel": 7, "stride": 2,
         "padding": "same", "bias": False},
        {"type": "batchnorm"},
        {"type": "activation", "fn": "relu"},
        {"type": "maxpool2d", "kernel": 3, "stride": 2, "padding": "same"},
    ]
    blocks = DENSENET_BLOCKS["densenet121"]
    for index, count in enumerate(blocks):
        layers.append({
            "type": "denseblock",
            "layers": count,
            "growth": DENSENET_GROWTH,
            "transition": index < len(blocks) - 1,
            "compression": 0.5,
        })
    # The paper's final batch norm before the classifier; the head is the usual
    # global pool → flatten → dense, since the engine keeps rank explicit.
    layers += [
        {"type": "batchnorm"},
        {"type": "activation", "fn": "relu"},
        {"type": "globalavgpool"},
        {"type": "flatten"},
        {"type": "dense", "units": classes},
        {"type": "activation", "fn": "softmax"},
    ]
    return layers


def _vgg16_layers(classes):
    layers = []
    for index, filters in enumerate(VGG16_CONV):
        layers.append({"type": "conv2d", "filters": filters, "kernel": 3,
                       "stride": 1, "padding": "same", "bias": True})
        layers.append({"type": "activation", "fn": "relu"})
        if index in VGG16_POOL_AFTER:
            layers.append({"type": "maxpool2d", "kernel": 2, "stride": 2,
                           "padding": "valid"})
    layers += [
        {"type": "flatten"},
        {"type": "dense", "units": 4096},
        {"type": "activation", "fn": "relu"},
        {"type": "dropout", "rate": 0.5},
        {"type": "dense", "units": 4096},
        {"type": "activation", "fn": "relu"},
        {"type": "dropout", "rate": 0.5},
        {"type": "dense", "units": classes},
        {"type": "activation", "fn": "softmax"},
    ]
    return layers


def architecture_spec(arch_id, classes=1000):
    """A preset graph ready to fit onto a dataset: the convolutional families
    (MobileNet included) at 224×224×3 and the MLP baseline at 28×28×1."""
    entry = next((item for item in ARCHITECTURES if item["id"] == arch_id), None)
    if entry is None:
        return None
    if arch_id == "mlp":
        layers = _mlp_layers(classes)
        # An MLP has no weight sharing, so ImageNet resolution would need a
        # 150k-input first layer. The baseline is defined at MNIST resolution.
        source = {"height": 28, "width": 28, "channels": 1}
    elif arch_id.startswith("resnet"):
        layers = _resnet_layers(arch_id, classes)
        source = {"height": 224, "width": 224, "channels": 3}
    elif arch_id == "mobilenetv2":
        layers = _mobilenet_layers(classes)
        source = {"height": 224, "width": 224, "channels": 3}
    elif arch_id == "densenet121":
        layers = _densenet_layers(classes)
        source = {"height": 224, "width": 224, "channels": 3}
    elif arch_id == "vgg16":
        layers = _vgg16_layers(classes)
        source = {"height": 224, "width": 224, "channels": 3}
    else:
        return None
    return normalize_spec({
        "name": entry["name"],
        "architecture": arch_id,
        "input": source,
        "classes": classes,
        "layers": layers,
    })


def architecture_label(spec):
    arch = (spec or {}).get("architecture") or "cnn"
    entry = next((item for item in ARCHITECTURES if item["id"] == arch), None)
    return entry["name"] if entry else "CNN"


def _compact(n):
    for size, suffix in ((1_000_000_000, "G"), (1_000_000, "M"), (1_000, "k")):
        if n >= size:
            return f"{n / size:.1f}".replace(".0", "") + suffix
    return str(n)


def architecture_catalog(classes=1000):
    """Preset metadata plus its fitted graph, for the studio's chooser."""
    catalog = []
    for entry in ARCHITECTURES:
        spec = architecture_spec(entry["id"], classes)
        analysis = analyze(spec)
        item = dict(entry)
        item.update({
            "meta": entry.get("meta") or f"{entry['depth']} weight layers · stages {entry['blocks']}",
            "layers": spec["layers"],
            "input": spec["input"],
            "classes": spec["classes"],
            "count": analysis["layers_count"],
            "params": analysis["total_params"],
            "params_str": _compact(analysis["total_params"]),
            "macs": analysis["total_macs"],
        })
        catalog.append(item)
    return catalog
