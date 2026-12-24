/* QANN Model Studio — architecture builder: state, shape inference, SVG graph.
   The analysis here mirrors qann_app/specs/model_spec.py; both must change together. */

(function () {
  "use strict";

  var root = document.getElementById("studio");
  var specNode = document.getElementById("studio-spec");
  if (!root || !specNode) return;

  var NS = "http://www.w3.org/2000/svg";
  var saveUrl = root.dataset.saveUrl || "/models/save";
  var modelId = root.dataset.modelId ? parseInt(root.dataset.modelId, 10) : null;
  var state = JSON.parse(specNode.textContent);
  var versionSpec = document.getElementById("studio-versions");
  var VERSIONS = versionSpec ? JSON.parse(versionSpec.textContent) : [];
  var versionById = {};
  VERSIONS.forEach(function (version) { versionById[String(version.id)] = version; });
  if (state.version_id && !versionById[String(state.version_id)]) state.version_id = null;
  state.architecture = state.architecture || "cnn";
  var selected = null;
  var dirty = false;
  var leaving = false;
  var idSeq = 0;

  var ACTIVATION_NAMES = {
    relu: "ReLU",
    relu6: "ReLU6",
    leaky_relu: "LeakyReLU",
    elu: "ELU",
    sigmoid: "Sigmoid",
    tanh: "Tanh",
    softmax: "Softmax",
  };

  var TYPES = {
    conv2d: {
      label: "Conv2D",
      family: "conv",
      detail: function (l) {
        return l.kernel + "×" + l.kernel + " · " + l.filters + " filters · stride " +
          l.stride + " · " + l.padding;
      },
      fields: [
        { key: "filters", label: "Filters", kind: "number", min: 1, max: 2048, step: 1 },
        { key: "kernel", label: "Kernel", kind: "select", options: [[1, "1×1"], [3, "3×3"], [5, "5×5"], [7, "7×7"]] },
        { key: "stride", label: "Stride", kind: "select", options: [[1, "1"], [2, "2"], [3, "3"]] },
        { key: "padding", label: "Padding", kind: "select", options: [["same", "same"], ["valid", "valid"]] },
        { key: "bias", label: "Bias", kind: "check" },
      ],
    },
    residual: {
      label: "Residual",
      family: "res",
      detail: function (l) {
        var convs = l.variant === "bottleneck" ? "1×1 · 3×3 · 1×1" : "2× 3×3";
        return convs + " · " + l.filters + " out · stride " + l.stride;
      },
      fields: [
        {
          key: "variant", label: "Block", kind: "select",
          options: [["basic", "Basic · 2 conv"], ["bottleneck", "Bottleneck · 3 conv"]],
        },
        { key: "filters", label: "Output channels", kind: "number", min: 4, max: 2048, step: 4 },
        { key: "stride", label: "Stride", kind: "select", options: [[1, "1"], [2, "2"]] },
      ],
    },
    separable: {
      label: "DepthwiseSep",
      family: "res",
      detail: function (l) {
        return (l.expansion === 1 ? "" : "×" + l.expansion + " expand · ") +
          "3×3 depthwise · " + l.filters + " out · stride " + l.stride;
      },
      fields: [
        { key: "filters", label: "Output channels", kind: "number", min: 4, max: 2048, step: 4 },
        {
          key: "expansion", label: "Expansion", kind: "select",
          options: [[1, "1 · plain depthwise-sep"], [2, "2"], [3, "3"], [4, "4"], [6, "6 · MobileNetV2"], [8, "8"]],
        },
        { key: "stride", label: "Stride", kind: "select", options: [[1, "1"], [2, "2"]] },
      ],
    },
    denseblock: {
      label: "DenseBlock",
      family: "res",
      detail: function (l) {
        return l.layers + " layers · growth " + l.growth +
          (l.transition ? " · transition ×" + Number(l.compression).toFixed(2)
            : " · no transition");
      },
      fields: [
        { key: "layers", label: "Dense layers", kind: "number", min: 1, max: 64, step: 1 },
        { key: "growth", label: "Growth rate", kind: "number", min: 1, max: 512, step: 1 },
        { key: "transition", label: "Transition after block", kind: "check" },
        { key: "compression", label: "Compression", kind: "number", min: 0.1, max: 1, step: 0.05 },
      ],
    },
    activation: {
      label: "Activation",
      family: "act",
      detail: function (l) { return ACTIVATION_NAMES[l.fn] || l.fn; },
      fields: [
        {
          key: "fn", label: "Function", kind: "select",
          options: Object.keys(ACTIVATION_NAMES).map(function (key) {
            return [key, ACTIVATION_NAMES[key]];
          }),
        },
      ],
    },
    maxpool2d: {
      label: "MaxPool2D",
      family: "pool",
      detail: function (l) {
        return l.kernel + "×" + l.kernel + " · stride " + l.stride +
          (l.padding === "same" ? " · same" : "");
      },
      fields: [
        { key: "kernel", label: "Kernel", kind: "select", options: [[2, "2×2"], [3, "3×3"]] },
        { key: "stride", label: "Stride", kind: "select", options: [[1, "1"], [2, "2"], [3, "3"]] },
        { key: "padding", label: "Padding", kind: "select", options: [["valid", "valid"], ["same", "same"]] },
      ],
    },
    avgpool2d: {
      label: "AvgPool2D",
      family: "pool",
      detail: function (l) {
        return l.kernel + "×" + l.kernel + " · stride " + l.stride +
          (l.padding === "same" ? " · same" : "");
      },
      fields: [
        { key: "kernel", label: "Kernel", kind: "select", options: [[2, "2×2"], [3, "3×3"]] },
        { key: "stride", label: "Stride", kind: "select", options: [[1, "1"], [2, "2"], [3, "3"]] },
        { key: "padding", label: "Padding", kind: "select", options: [["valid", "valid"], ["same", "same"]] },
      ],
    },
    batchnorm: { label: "BatchNorm", family: "norm", detail: null, fields: [] },
    dropout: {
      label: "Dropout",
      family: "reg",
      detail: function (l) { return "p = " + Number(l.rate).toFixed(2); },
      fields: [{ key: "rate", label: "Rate", kind: "number", min: 0, max: 0.9, step: 0.05 }],
    },
    globalavgpool: { label: "GlobalAvgPool", family: "pool", detail: function () { return "→ 1×1 spatial"; }, fields: [] },
    flatten: { label: "Flatten", family: "linear", detail: function () { return "→ 1-D vector"; }, fields: [] },
    dense: {
      label: "Dense",
      family: "linear",
      detail: function (l) { return l.units + " units"; },
      fields: [
        { key: "units", label: "Units", kind: "number", min: 1, max: 8192, step: 1 },
        { key: "bias", label: "Bias", kind: "check" },
      ],
    },
  };

  /* ------------------------------------------------------------ utilities */

  function num(value, fallback, lo, hi) {
    var n = parseFloat(value);
    if (!isFinite(n)) n = fallback;
    return Math.max(lo, Math.min(hi, Math.round(n)));
  }

  function fmtInt(n) {
    return Number(n).toLocaleString("en-US");
  }

  function fmtCompact(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(1).replace(/\.0$/, "") + "G";
    if (n >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, "") + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1).replace(/\.0$/, "") + "k";
    return String(n);
  }

  function fmtBytes(bytes) {
    if (bytes >= 1024 * 1024 * 1024) return (bytes / (1024 * 1024 * 1024)).toFixed(2) + " GB";
    if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + " MB";
    if (bytes >= 1024) return (bytes / 1024).toFixed(1) + " KB";
    return bytes + " B";
  }

  function shapeLabel(shape) {
    return shape ? shape.join("×") : "—";
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function findLayer(id) {
    for (var i = 0; i < state.layers.length; i++) {
      if (state.layers[i].id === id) return state.layers[i];
    }
    return null;
  }

  function findIndex(id) {
    for (var i = 0; i < state.layers.length; i++) {
      if (state.layers[i].id === id) return i;
    }
    return -1;
  }

  function newId() {
    idSeq += 1;
    return "l" + idSeq;
  }

  function currentVersion() {
    return state.version_id ? versionById[String(state.version_id)] || null : null;
  }

  function inputShapeLabel() {
    return num(state.input.height, 28, 8, 1024) + "×" +
      num(state.input.width, 28, 8, 1024) + "×" + num(state.input.channels, 1, 1, 4);
  }

  /* Keeps the hand-set contract so unbinding a dataset does not leave its values behind. */
  var manualInput = null;

  function lastDense() {
    for (var i = state.layers.length - 1; i >= 0; i -= 1) {
      if (state.layers[i].type === "dense") return state.layers[i];
    }
    return null;
  }

  /* The classifier must emit exactly one score per class. */
  function retargetHead() {
    var head = lastDense();
    if (!head) return false;
    head.units = state.classes;
    return true;
  }

  /* An unfinished graph gains the head a bound dataset needs. */
  function ensureHead() {
    var data = analyze(state);
    if (data.errors.length || lastDense() || !state.layers.length) return;
    var last = data.rows[data.rows.length - 1];
    if (last && last.outShape && last.outShape.length === 3) {
      var flatten = defaultLayer("flatten");
      flatten.id = newId();
      state.layers.push(flatten);
    }
    var dense = defaultLayer("dense");
    dense.units = state.classes;
    dense.id = newId();
    state.layers.push(dense);
    var softmax = defaultLayer("activation");
    softmax.fn = "softmax";
    softmax.id = newId();
    state.layers.push(softmax);
  }

  /* A smaller resolution can starve the pooling stack: drop the pooling layers
     that no longer fit, and let valid-padded convolutions fall back to same. */
  function fitSpatial() {
    for (var guard = 0; guard < 40; guard += 1) {
      var data = analyze(state);
      var error = null;
      data.errors.forEach(function (item) {
        if (error === null && typeof item.index === "number") error = item;
      });
      if (error === null) return;
      var layer = state.layers[error.index];
      if (!layer) return;
      if (layer.type === "maxpool2d" || layer.type === "avgpool2d") {
        state.layers.splice(error.index, 1);
      } else if (layer.type === "conv2d" && layer.padding === "valid") {
        layer.padding = "same";
      } else if (layer.type === "denseblock" && layer.transition) {
        layer.transition = false;
      } else {
        return;
      }
    }
  }

  /* A frozen version owns the input contract: its resolution, channels and
     class count replace the hand-set values, the classifier head is retargeted
     to that class count, and downsampling that no longer fits is repaired. */
  function adaptToVersion(dataset, remember) {
    if (!dataset || !dataset.prepared) return;
    if (remember && !manualInput) {
      var head = lastDense();
      manualInput = {
        height: state.input.height,
        width: state.input.width,
        channels: state.input.channels,
        classes: state.classes,
        headUnits: head ? head.units : null,
      };
    }
    if (dataset.width && dataset.height) {
      state.input.width = dataset.width;
      state.input.height = dataset.height;
    }
    state.input.channels = dataset.channels;
    if (dataset.classes && dataset.classes >= 2) state.classes = dataset.classes;
    document.getElementById("in-h").value = state.input.height;
    document.getElementById("in-w").value = state.input.width;
    document.getElementById("in-c").value = state.input.channels;
    document.getElementById("classes").value = state.classes;

    fitSpatial();
    ensureHead();
    retargetHead();
  }

  function restoreManualInput() {
    if (!manualInput) return;
    state.input.height = manualInput.height;
    state.input.width = manualInput.width;
    state.input.channels = manualInput.channels;
    state.classes = manualInput.classes;
    var head = lastDense();
    if (head && manualInput.headUnits != null) head.units = manualInput.headUnits;
    document.getElementById("in-h").value = state.input.height;
    document.getElementById("in-w").value = state.input.width;
    document.getElementById("in-c").value = state.input.channels;
    document.getElementById("classes").value = state.classes;
    manualInput = null;
  }

  function versionNotReady() {
    var version = currentVersion();
    return Boolean(version && !version.prepared);
  }

  function syncVersionControls() {
    var dataset = currentVersion();
    var bound = Boolean(dataset && dataset.prepared);

    ["in-h", "in-w", "in-c", "classes"].forEach(function (id) {
      document.getElementById(id).disabled = bound;
    });
    document.querySelectorAll("[data-preset]").forEach(function (btn) {
      btn.disabled = bound;
    });
    document.getElementById("model-source").textContent = bound ? "from version" : "manual input";

    var select = document.getElementById("version-select");
    if (select) select.classList.toggle("has-error", Boolean(dataset && !dataset.prepared));

    var note = document.getElementById("version-note");
    if (!note) return;
    note.classList.toggle("is-error", Boolean(dataset && !dataset.prepared));
    if (!VERSIONS.length) {
      note.textContent = "No frozen versions yet — freeze one in the project first.";
    } else if (!dataset) {
      note.textContent = "Pick a version. It sets the input shape, channel count and " +
        "class count, and retargets the classifier head.";
    } else if (dataset.prepared) {
      var size = dataset.width && dataset.height
        ? dataset.width + "×" + dataset.height
        : "native resolution";
      note.textContent = "Bound to " + dataset.name + " — " + fmtInt(dataset.images) +
        " images, " + size + "×" + dataset.channels + ", " +
        fmtInt(dataset.classes || 0) + " classes. The input and classifier head follow.";
    } else {
      note.textContent = "“" + dataset.name + "” has no frozen pipeline files. Regenerate it " +
        "in its project — this model cannot be saved until the version is ready.";
    }
  }

  /* ------------------------------------------------------- training gate */

  /* Training needs a frozen version, a graph with no shape errors, and a
     classifier head that matches the version's class count. */
  function trainingReadiness(data) {
    var dataset = currentVersion();    if (!VERSIONS.length) {
      return { ok: false, reason: "No frozen versions yet — freeze one in the project first." };
    }

    if (!dataset) {
      return { ok: false, reason: "Pick a frozen dataset version to train." };
    }
    if (!dataset.prepared) {
      return { ok: false, reason: "“" + dataset.name + "” has no frozen pipeline files." };
    }
    if (!dataset.counts || !dataset.counts.train) {
      return { ok: false, reason: "“" + dataset.name + "” has no training images." };
    }
    if (data.errors.length) {
      return { ok: false, reason: "Fix the graph's shape errors before training." };
    }
    if (data.warnings.length) {
      return { ok: false, reason: data.warnings[0] };
    }
    return { ok: true, reason: "" };
  }

  function syncTrainingButton(data) {
    var btn = document.getElementById("start-training");
    if (!btn) return;
    var ready = trainingReadiness(data);
    btn.hidden = !ready.ok;
    btn.title = ready.ok
      ? "Train this graph on “" + currentVersion().name + "”"
      : ready.reason;
    if (!ready.ok) {
      btn.disabled = false;
      btn.textContent = "Start training";
    }
  }

  function resetTrainingButton() {
    var btn = document.getElementById("start-training");
    if (!btn) return;
    btn.disabled = false;
    btn.textContent = "Start training";
  }

  function submitTraining() {
    var form = document.getElementById("train-form");
    if (!form || !modelId) {
      resetTrainingButton();
      return;
    }
    form.action = saveUrl.replace(/\/save\/?$/, "") + "/" + modelId + "/train";
    leaving = true;
    form.submit();
  }

  /* The run needs a saved spec, so an unsaved or edited graph is stored first. */
  function startTraining() {
    var data = analyze(state);
    var ready = trainingReadiness(data);
    if (!ready.ok) {
      setStatus("Not ready to train", "error");
      showSaveError(ready.reason);
      return;
    }
    var btn = document.getElementById("start-training");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Starting…";
    }
    hideSaveError();
    if (!modelId || dirty) {
      saveModel(submitTraining);
    } else {
      submitTraining();
    }
  }

  function defaultLayer(type) {
    if (type === "conv2d") {
      return { type: type, filters: 32, kernel: 3, stride: 1, padding: "same", bias: true };
    }
    if (type === "activation") return { type: type, fn: "relu" };
    if (type === "maxpool2d" || type === "avgpool2d") {
      return { type: type, kernel: 2, stride: 2, padding: "valid" };
    }
    if (type === "residual") return { type: type, variant: "basic", filters: 64, stride: 1 };
    if (type === "separable") return { type: type, expansion: 6, filters: 32, stride: 1 };
    if (type === "denseblock") {
      return { type: type, layers: 6, growth: 32, transition: true, compression: 0.5 };
    }
    if (type === "dropout") return { type: type, rate: 0.3 };
    if (type === "dense") return { type: type, units: 128, bias: true };
    return { type: type };
  }

  /* ------------------------------------------------------------ analysis */

  function detailOf(layer, before, rank) {
    var meta = TYPES[layer.type];
    if (!meta) return "";
    if (layer.type === "batchnorm") {
      if (!before) return "—";
      if (rank === 4) return "over " + before[2] + " channels";
      if (rank === 2) return "over " + before[0] + " features";
      return "—";
    }
    return meta.detail(layer);
  }

  function groupStages(rows) {
    var stages = [];
    var current = null;

    rows.forEach(function (row, index) {
      var head = row.type === "flatten" || row.type === "globalavgpool";
      if (!current || (head && current.kind !== "head")) {
        current = { kind: head ? "head" : "block", idxs: [] };
        stages.push(current);
      }
      current.idxs.push(index);

      var shrunk = row.inShape && row.outShape &&
        row.inShape.length === 3 && row.outShape.length === 3 &&
        (row.outShape[0] < row.inShape[0] || row.outShape[1] < row.inShape[1]);
      if (shrunk) current = null;
    });

    var blockNo = 0;
    stages.forEach(function (stage) {
      stage.name = stage.kind === "head" ? "HEAD" : "BLOCK " + (++blockNo);
      stage.params = 0;
      stage.idxs.forEach(function (i) { stage.params += rows[i].params || 0; });
      var first = rows[stage.idxs[0]];
      var last = rows[stage.idxs[stage.idxs.length - 1]];
      stage.range = shapeLabel(first.inShape) + " → " + shapeLabel(last.outShape);
    });
    return stages;
  }

  function analyze(spec) {
    var input = spec.input || {};
    var height = num(input.height, 28, 8, 1024);
    var width = num(input.width, 28, 8, 1024);
    var channels = num(input.channels, 1, 1, 4);
    var classes = num(spec.classes, 10, 2, 10000);

    var rank = 4;
    var shape = [height, width, channels];
    var rows = [];
    var errors = [];
    var warnings = [];
    var totalParams = 0;
    var totalMacs = 0;
    var broken = false;

    (spec.layers || []).forEach(function (layer, index) {
      var before = shape;
      var beforeRank = rank;
      var detail = detailOf(layer, before, beforeRank);
      var params = 0;
      var macs = 0;
      var error = null;
      var outShape = null;

      if (!broken) {
        if (layer.type === "conv2d") {
          if (rank !== 4) {
            error = "Conv2D needs a 4-D image tensor; the tensor is flat at this point.";
          } else {
            var k = layer.kernel;
            var s = layer.stride;
            var f = layer.filters;
            var oh;
            var ow;
            if (layer.padding === "same") {
              oh = Math.ceil(before[0] / s);
              ow = Math.ceil(before[1] / s);
            } else {
              oh = Math.floor((before[0] - k) / s) + 1;
              ow = Math.floor((before[1] - k) / s) + 1;
            }
            if (oh < 1 || ow < 1) {
              error = "A " + k + "×" + k + " kernel with stride " + s + " and " +
                layer.padding + " padding does not fit a " + before[0] + "×" + before[1] +
                " input.";
            } else {
              shape = [oh, ow, f];
              params = (k * k * before[2] + (layer.bias ? 1 : 0)) * f;
              macs = oh * ow * f * k * k * before[2];
            }
          }
        } else if (layer.type === "residual") {
          if (rank !== 4) {
            error = "A residual block needs a 4-D image tensor.";
          } else {
            var rs = layer.stride;
            var rcout = layer.filters;
            var rcin = before[2];
            var roh = Math.ceil(before[0] / rs);
            var rowW = Math.ceil(before[1] / rs);
            var projection = rs !== 1 || rcin !== rcout;
            if (layer.variant === "bottleneck") {
              var mid = Math.max(1, Math.floor(rcout / 4));
              params = rcin * mid + 2 * mid + 9 * mid * mid + 2 * mid + mid * rcout + 2 * rcout;
              macs = roh * rowW * (rcin * mid + 9 * mid * mid + rcout * mid);
            } else {
              params = 9 * rcin * rcout + 2 * rcout + 9 * rcout * rcout + 2 * rcout;
              macs = roh * rowW * (9 * rcin * rcout + 9 * rcout * rcout);
            }
            if (projection) {
              params += rcin * rcout + 2 * rcout;
              macs += roh * rowW * rcin * rcout;
            }
            shape = [roh, rowW, rcout];
          }
        } else if (layer.type === "separable") {
          if (rank !== 4) {
            error = "A depthwise-separable block needs a 4-D image tensor.";
          } else {
            var ss = layer.stride;
            var scout = layer.filters;
            var scen = before[2];
            var smid = scen * layer.expansion;
            var soh = Math.ceil(before[0] / ss);
            var sow = Math.ceil(before[1] / ss);
            var sexpand = layer.expansion === 1 ? 0 : smid * scen + 2 * smid;
            params = sexpand + 9 * smid + 2 * smid + smid * scout + 2 * scout;
            macs = soh * sow * (sexpand + 9 * smid + smid * scout);
            shape = [soh, sow, scout];
          }
        } else if (layer.type === "denseblock") {
          if (rank !== 4) {
            error = "A dense block needs a 4-D image tensor.";
          } else {
            var dg = layer.growth;
            var din = before[2];
            var dinner = 4 * dg;
            for (var di = 0; di < layer.layers; di += 1) {
              params += 2 * din + din * dinner + 2 * dinner + 9 * dinner * dg;
              macs += before[0] * before[1] * (din * dinner + 9 * dinner * dg);
              din += dg;
            }
            if (layer.transition) {
              var dcout = Math.max(1, Math.floor(din * layer.compression));
              params += 2 * din + din * dcout;
              macs += before[0] * before[1] * din * dcout;
              var doh = Math.floor(before[0] / 2);
              var dow = Math.floor(before[1] / 2);
              if (doh < 1 || dow < 1) {
                error = "The transition pool does not fit a " + before[0] + "×" +
                  before[1] + " input.";
              } else {
                shape = [doh, dow, dcout];
              }
            } else {
              shape = [before[0], before[1], din];
            }
          }
        } else if (layer.type === "maxpool2d" || layer.type === "avgpool2d") {
          if (rank !== 4) {
            error = "Pooling needs a 4-D image tensor; the tensor is flat at this point.";
          } else {
            var pk = layer.kernel;
            var ps = layer.stride;
            var ppad = layer.padding === "same" ? Math.floor(pk / 2) : 0;
            var poh = Math.floor((before[0] + 2 * ppad - pk) / ps) + 1;
            var pow = Math.floor((before[1] + 2 * ppad - pk) / ps) + 1;
            if (poh < 1 || pow < 1) {
              error = "A " + pk + "×" + pk + " pool with stride " + ps +
                " does not fit a " + before[0] + "×" + before[1] + " input.";
            } else {
              shape = [poh, pow, before[2]];
            }
          }
        } else if (layer.type === "globalavgpool") {
          if (rank !== 4) error = "Global average pool needs a 4-D image tensor.";
          else shape = [1, 1, before[2]];
        } else if (layer.type === "flatten") {
          if (rank === 2) {
            error = "The tensor is already flat — remove this Flatten.";
          } else {
            shape = [before[0] * before[1] * before[2]];
            rank = 2;
          }
        } else if (layer.type === "dense") {
          if (rank !== 2) {
            error = "Dense expects a flat vector — add Flatten or Global average pool first.";
          } else {
            shape = [layer.units];
            params = (before[0] + (layer.bias ? 1 : 0)) * layer.units;
            macs = before[0] * layer.units;
          }
        } else if (layer.type === "batchnorm") {
          if (rank === 4) params = 2 * before[2];
          else if (rank === 2) params = 2 * before[0];
          else error = "BatchNorm needs a shaped tensor.";
        }

        if (error) {
          errors.push({ index: index, message: error });
          broken = true;
          shape = null;
          rank = 0;
        } else {
          outShape = shape;
          totalParams += params;
          totalMacs += macs;
        }
      }

      rows.push({
        id: layer.id,
        index: index,
        type: layer.type,
        label: (TYPES[layer.type] || {}).label || layer.type,
        family: (TYPES[layer.type] || {}).family || "linear",
        detail: detail,
        inShape: before ? before.slice() : null,
        outShape: outShape ? outShape.slice() : null,
        params: params,
        macs: macs,
        error: error,
      });
    });

    if (!(spec.layers || []).length) {
      errors.push({ index: null, message: "Add at least one layer to start the graph." });
    } else if (!broken) {
      if (rank === 4) {
        warnings.push("The graph still ends in a 4-D tensor — add a Flatten and a Dense layer to emit class scores.");
      } else {
        if (shape[0] !== classes) {
          warnings.push("The last layer emits " + shape[0] + " units but the model declares " +
            classes + " classes.");
        }
        var hasDense = spec.layers.some(function (l) { return l.type === "dense"; });
        if (!hasDense) warnings.push("No Dense layer — this graph has no classifier head yet.");
      }
    }

    return {
      rows: rows,
      stages: groupStages(rows),
      totalParams: totalParams,
      totalMacs: totalMacs,
      layersCount: rows.length,
      outputShape: (!broken && shape) ? shapeLabel(shape) : null,
      classes: classes,
      errors: errors,
      warnings: warnings,
      valid: errors.length === 0,
    };
  }

  /* ------------------------------------------------------------ map layout */

  var MAP = {
    width: 884,
    top: 46,
    rootX: 18,
    rootW: 190,
    cardX: 298,
    cardW: 292,
    leafX: 662,
    leafW: 204,
    gap: 26,
    leafGap: 10,
    bandPad: 20, /* room above a block's first card for its label */
    cardBase: 43, /* 2px border + 18px padding + 18px head + 5px gap */
    leafBase: 20, /* 2px border + 18px padding */
    rowH: 17,
  };

  var TOOLS = [
    { act: "up", label: "Move up", path: "M2.5 6.2 5 3.6l2.5 2.6" },
    { act: "down", label: "Move down", path: "M2.5 3.8 5 6.4l2.5-2.6" },
    { act: "del", label: "Remove layer", path: "M2.6 2.6l4.8 4.8M7.4 2.6 2.6 7.4" },
  ];

  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pad2(value) {
    return String(value).padStart(2, "0");
  }

  function cardHeight(rows) {
    return MAP.cardBase + rows * MAP.rowH;
  }

  function leafHeight(rows) {
    return MAP.leafBase + rows * MAP.rowH;
  }

  function cardRows(layer, row) {
    if (!layer) return [];
    var kind = layer.type;
    if (kind === "conv2d") {
      return [
        ["filters", fmtInt(layer.filters)],
        ["kernel", layer.kernel + "×" + layer.kernel + " · s" + layer.stride],
        ["padding", layer.padding + (layer.bias ? " · bias" : "")],
      ];
    }
    if (kind === "residual") {
      var shortcut = "identity";
      if (row && row.inShape) {
        shortcut = (layer.stride !== 1 || row.inShape[2] !== layer.filters)
          ? "projection" : "identity";
      }
      return [
        ["block", layer.variant === "bottleneck" ? "bottleneck" : "basic"],
        ["out", fmtInt(layer.filters) + " · s" + layer.stride],
        ["shortcut", shortcut],
      ];
    }
    if (kind === "separable") {
      var sepShortcut = "none";
      var sepMid = "—";
      if (row && row.inShape) {
        sepShortcut = (layer.expansion !== 1 && layer.stride === 1 &&
          row.inShape[2] === layer.filters) ? "identity" : "none";
        sepMid = fmtInt(row.inShape[2] * layer.expansion);
      }
      return [
        ["expand", "×" + layer.expansion + " → " + sepMid],
        ["depthwise", "3×3 · s" + layer.stride],
        ["out", fmtInt(layer.filters) + " · " + sepShortcut],
      ];
    }
    if (kind === "denseblock") {
      return [
        ["depth", layer.layers + " layers · growth " + layer.growth],
        ["transition", layer.transition ? "×" + Number(layer.compression).toFixed(2) + " channels" : "none"],
      ];
    }
    if (kind === "activation") {
      return [["fn", ACTIVATION_NAMES[layer.fn] || layer.fn]];
    }
    if (kind === "maxpool2d" || kind === "avgpool2d") {
      return [
        ["kernel", layer.kernel + "×" + layer.kernel],
        ["stride", layer.stride],
        ["padding", layer.padding === "same" ? "same" : "valid"],
      ];
    }
    if (kind === "dropout") {
      return [["rate", "p = " + Number(layer.rate).toFixed(2)]];
    }
    if (kind === "dense") {
      return [["units", fmtInt(layer.units)], ["bias", layer.bias ? "on" : "off"]];
    }
    if (kind === "batchnorm") {
      var over = "—";
      if (row && row.inShape) {
        over = row.inShape.length === 3
          ? row.inShape[2] + " channels"
          : row.inShape[0] + " features";
      }
      return [["over", over]];
    }
    if (kind === "globalavgpool") {
      return [["reduce", "1×1 spatial"]];
    }
    if (kind === "flatten") {
      var units = "—";
      if (row && row.inShape) units = fmtInt(row.inShape[0] * row.inShape[1] * row.inShape[2]);
      return [["vector", units]];
    }
    return [];
  }

  function rowMarkup(key, value, muted) {
    return '<div class="node-row"><dt>' + esc(key) + "</dt><dd" +
      (muted ? ' class="muted"' : "") + ">" + esc(value) + "</dd></div>";
  }

  function toolsMarkup(index) {
    var html = '<span class="node-tools">';
    TOOLS.forEach(function (tool) {
      html += '<button type="button" class="node-tool" data-act="' + tool.act + '" tabindex="-1"' +
        ' title="' + tool.label + '" aria-label="' + tool.label + " layer " + index + '">' +
        '<svg viewBox="0 0 10 10" aria-hidden="true"><path d="' + tool.path + '"/></svg></button>';
    });
    return html + "</span>";
  }

  /* ---------------------------------------------------------------- wires */

  function wirePath(x0, y0, x1, y1) {
    var mx = (x0 + x1) / 2;
    return "M" + x0 + " " + y0 + " C" + mx + " " + y0 + " " + mx + " " + y1 + " " + x1 + " " + y1;
  }

  /* ------------------------------------------------------------ the map */

  function mapPaneWidth() {
    var pane = document.querySelector(".studio-map");
    return pane ? pane.clientWidth : window.innerWidth;
  }

  function isCompactMap() {
    return mapPaneWidth() < MAP.width;
  }

  function renderMap(data) {
    if (isCompactMap()) {
      renderStack(data);
      return;
    }

    var nodes = document.getElementById("map-nodes");
    var wires = document.getElementById("map-wires");
    var canvas = document.getElementById("map-canvas");

    canvas.classList.remove("is-compact");

    var brokenAt = -1;
    data.errors.forEach(function (error) {
      if (typeof error.index === "number" && brokenAt === -1) brokenAt = error.index;
    });

    var stageByIndex = {};
    data.stages.forEach(function (stage) {
      stage.idxs.forEach(function (index) { stageByIndex[index] = stage; });
    });

    var items = [];
    var y = MAP.top;

    data.rows.forEach(function (row) {
      var rows = cardRows(findLayer(row.id), row);
      var height = cardHeight(row.error ? 1 : rows.length);
      var pair = 2 * leafHeight(2) + MAP.leafGap;
      var block = Math.max(height, pair);
      var center = y + block / 2;
      items.push({
        row: row,
        stage: stageByIndex[row.index] || null,
        height: height,
        top: center - height / 2,
        center: center,
        leafTop: center - pair / 2,
      });
      y += block + MAP.gap;
    });

    var last = items.length ? items[items.length - 1] : null;
    var outputTop = last ? last.top + last.height + MAP.gap : MAP.top + 66;
    var outputRows = [["shape", data.outputShape || "unavailable"], ["classes", fmtInt(data.classes)]];
    var outputHeight = cardHeight(outputRows.length);
    var height = Math.max(outputTop + outputHeight + 34, 280);

    var dataset = currentVersion();
    var rootCenter = items.length ? items[0].center : MAP.top + 26;
    var rootRight = MAP.rootX + MAP.rootW;
    var inputLabel = inputShapeLabel();

    /* ---- stage bands + wires ---- */
    var svg = "";
    var cardRight = MAP.cardX + MAP.cardW;
    var bandX = MAP.cardX - 16;
    var bandW = MAP.leafX + MAP.leafW + 10 - bandX;

    /* Each stage is a tinted field with a label above its first card. The
       blocks give a deep graph its rhythm before the cards are read. */
    var runs = [];
    data.stages.forEach(function (stage) {
      var first = items[stage.idxs[0]];
      var lastItem = items[stage.idxs[stage.idxs.length - 1]];
      if (!first || !lastItem) return;
      runs.push({
        stage: stage,
        top: first.top - MAP.bandPad,
        bottom: lastItem.top + lastItem.height + 8,
      });
    });

    runs.forEach(function (run, index) {
      var head = run.stage.kind === "head";
      var bandCls = "stage-band" + (head ? " is-head" : (index % 2 ? " is-alt" : ""));
      var top = Math.round(run.top);
      svg += '<rect class="' + bandCls + '" x="' + bandX + '" y="' + top + '" width="' +
        bandW + '" height="' + Math.round(run.bottom - run.top) + '" rx="8"/>';
      svg += '<line class="stage-edge' + (head ? " is-head" : "") + '" x1="' + bandX +
        '" y1="' + top + '" x2="' + bandX + '" y2="' + Math.round(run.bottom) + '"/>';
      svg += '<line class="stage-rule' + (head ? " is-head" : "") + '" x1="' + bandX +
        '" y1="' + top + '" x2="' + (bandX + bandW) + '" y2="' + top + '"/>';
      svg += '<rect class="stage-tick' + (head ? " is-head" : "") + '" x="' + (bandX + 11) +
        '" y="' + (top + 9) + '" width="4" height="4" rx="1"/>';
      var count = run.stage.idxs.length + (run.stage.idxs.length === 1 ? " layer" : " layers");
      svg += '<text class="stage-label' + (head ? " is-head" : "") + '" x="' + (bandX + 20) +
        '" y="' + (top + 12.5) + '">' + esc(run.stage.name) +
        '<tspan class="stage-count" dx="8">' + esc(count) + "</tspan></text>";
    });

    if (items.length) {
      var firstItem = items[0];
      svg += '<path class="wire wire-input" data-for="' + esc(firstItem.row.id) +
        '" d="' + wirePath(rootRight, rootCenter, MAP.cardX, firstItem.center) +
        '" marker-end="url(#map-arrow-soft)"/>';
    }

    /* Every layer branches twice to the right: the tensor it emits and what it
       costs. The `tensor` / `compute` captions are gone; the leaf rows say it. */
    items.forEach(function (item) {
      var leafMid = leafHeight(2) / 2;
      var upper = item.leafTop + leafMid;
      var lower = item.leafTop + leafHeight(2) + MAP.leafGap + leafMid;
      var cls = item.row.error ? " wire-error" : "";
      svg += '<path class="wire wire-branch' + cls + '" data-for="' + esc(item.row.id) +
        '" d="' + wirePath(cardRight, item.center, MAP.leafX, upper) + '"/>';
      svg += '<path class="wire wire-branch' + cls + '" data-for="' + esc(item.row.id) +
        '" d="' + wirePath(cardRight, item.center, MAP.leafX, lower) + '"/>';
      svg += '<circle class="port" data-for="' + esc(item.row.id) + '" cx="' + cardRight +
        '" cy="' + (Math.round(item.center * 10) / 10) + '" r="2.2"/>';
      svg += '<circle class="port" data-for="' + esc(item.row.id) + '" cx="' + MAP.leafX +
        '" cy="' + (Math.round(upper * 10) / 10) + '" r="2.2"/>';
      svg += '<circle class="port" data-for="' + esc(item.row.id) + '" cx="' + MAP.leafX +
        '" cy="' + (Math.round(lower * 10) / 10) + '" r="2.2"/>';
    });

    /* One sequential spine: input enters the first layer, each layer hands the
       tensor to the next. The faint pulse moving down it is the only motion. */
    var spineX = MAP.cardX + MAP.cardW / 2;
    items.forEach(function (item, index) {
      var nextTop = index + 1 < items.length ? items[index + 1].top : outputTop;
      var from = item.top + item.height;
      if (nextTop - from < 6) return;
      var nextId = index + 1 < items.length ? items[index + 1].row.id : "";
      var d = "M" + spineX + " " + from + " L" + spineX + " " + (nextTop - 2);
      var link = esc(item.row.id) + (nextId ? " " + esc(nextId) : "");
      svg += '<path class="wire wire-step" data-for="' + link + '" d="' + d +
        '" marker-end="url(#map-arrow)"/>';
      svg += '<path class="wire-flow" d="' + d + '"/>';
    });

    wires.innerHTML =
      '<defs><marker id="map-arrow" viewBox="0 0 10 10" refX="7.5" refY="5" ' +
      'markerWidth="9" markerHeight="9" orient="auto">' +
      '<path d="M2 1.5 7.5 5 2 8.5" fill="none" stroke="#a7b4c0" ' +
      'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>' +
      '</marker><marker id="map-arrow-soft" viewBox="0 0 10 10" refX="7.5" refY="5" ' +
      'markerWidth="8" markerHeight="8" orient="auto">' +
      '<path d="M2 1.5 7.5 5 2 8.5" fill="none" stroke="#5f7f9f" ' +
      'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>' +
      '</marker></defs>' + svg;
    wires.setAttribute("viewBox", "0 0 " + MAP.width + " " + height);
    wires.style.width = MAP.width + "px";
    wires.style.height = height + "px";

    canvas.style.height = height + "px";
    canvas.style.minWidth = MAP.width + "px";
    canvas.setAttribute("aria-label",
      "Architecture map: " + data.layersCount + " layers, " + fmtInt(data.totalParams) +
      " parameters, output " + (data.outputShape || "unavailable"));

    /* ---- nodes ---- */
    var html = "";

    html += '<div class="node node-root' + (dataset && !dataset.prepared ? " has-error" : "") +
      '" style="left:' + MAP.rootX + "px;top:" + Math.round(rootCenter) +
      "px;width:" + MAP.rootW + 'px;transform:translateY(-50%)">' +
      '<div class="node-head"><span class="node-index">in</span>' +
      '<span class="node-title">' + (dataset ? "Dataset" : "Input") + "</span></div>";
    if (dataset) {
      html += rowMarkup("images", fmtInt(dataset.images));
      html += '<p class="node-sub" title="' + esc(dataset.name) + '">' + esc(dataset.name) + "</p>";
      if (dataset.prepared) {
        html += rowMarkup("shape", inputLabel);
        html += rowMarkup("classes", fmtInt(data.classes));
        html += rowMarkup("split", fmtInt(dataset.counts.train) + " / " +
          fmtInt(dataset.counts.val) + " / " + fmtInt(dataset.counts.test));
      } else {
        html += '<p class="node-sub is-error">no preprocessing pipeline</p>';
      }
    } else {
      html += rowMarkup("layers", data.layersCount);
      html += rowMarkup("shape", inputLabel);
      html += rowMarkup("classes", fmtInt(data.classes));
    }
    html += "</div>";

    items.forEach(function (item) {
      var row = item.row;
      var layer = findLayer(row.id);
      var rows = cardRows(layer, row);
      var selectedCls = selected === row.id ? " is-selected" : "";
      var linkedCls = selected === row.id ? " is-linked" : "";
      var staleCls = brokenAt !== -1 && row.index > brokenAt ? " is-stale" : "";
      var leafTop = item.leafTop;

      if (row.error) {
        rows = [["error", "shape unavailable"]];
      }

      html += '<article class="node node-layer kind-' + row.family +
        (row.error ? " has-error" : "") + selectedCls + staleCls + '" data-id="' + esc(row.id) +
        '" tabindex="0" aria-label="Layer ' + (row.index + 1) + " of " + data.rows.length +
        ", " + esc(row.label) + (row.error ? ", shape error" : "") +
        '" style="left:' + MAP.cardX + "px;top:" + Math.round(item.top) + "px;width:" +
        MAP.cardW + 'px">' +
        '<div class="node-head"><span class="node-index">' + pad2(row.index + 1) + "</span>" +
        '<span class="node-title">' + esc(row.label) + "</span>" + toolsMarkup(row.index + 1) +
        '</div><dl class="node-rows">';
      rows.forEach(function (pair) { html += rowMarkup(pair[0], pair[1]); });
      html += "</dl></article>";

      /* leaves */
      html += '<div class="node node-leaf kind-' + row.family + linkedCls + staleCls +
        '" data-for="' + esc(row.id) + '" style="left:' + MAP.leafX + "px;top:" +
        Math.round(leafTop) + "px;width:" + MAP.leafW + 'px"><dl class="node-rows">' +
        rowMarkup("in", shapeLabel(row.inShape)) +
        rowMarkup("out", row.error ? "shape error" : shapeLabel(row.outShape)) +
        "</dl></div>";

      html += '<div class="node node-leaf kind-' + row.family + linkedCls + staleCls +
        '" data-for="' + esc(row.id) + '" style="left:' + MAP.leafX + "px;top:" +
        Math.round(leafTop + leafHeight(2) + MAP.leafGap) + "px;width:" + MAP.leafW +
        'px"><dl class="node-rows">' +
        rowMarkup("params", row.params ? fmtInt(row.params) : "0") +
        rowMarkup("macs", row.macs ? fmtCompact(row.macs) : "0") +
        "</dl></div>";
    });

    if (!items.length) {
      html += '<div class="node node-empty" style="left:' + MAP.cardX + "px;top:" + MAP.top +
        "px;width:" + MAP.cardW + 'px">' +
        '<div class="node-head"><span class="node-title">No layers yet</span></div>' +
        '<p class="node-sub">Pick a layer from the rail to start the graph.</p></div>';
    } else {
      var broken = Boolean(data.errors.length);
      html += '<div class="node node-output' + (broken ? " has-error" : "") +
        '" style="left:' + MAP.cardX + "px;top:" + Math.round(outputTop) + "px;width:" +
        MAP.cardW + 'px">' +
        '<div class="node-head"><span class="node-index">out</span>' +
        '<span class="node-title">Output</span></div><dl class="node-rows">';
      outputRows.forEach(function (pair) {
        var value = pair[0] === "shape" && broken ? "unavailable" : pair[1];
        html += rowMarkup(pair[0], value);
      });
      html += "</dl></div>";
    }

    nodes.innerHTML = html;
  }

  /* ---------------------------------------------------- compact layout */

  function renderStack(data) {
    var nodes = document.getElementById("map-nodes");
    var wires = document.getElementById("map-wires");
    var canvas = document.getElementById("map-canvas");

    canvas.classList.add("is-compact");
    canvas.classList.remove("has-focus");
    canvas.style.minWidth = "0";
    canvas.style.height = "auto";
    wires.innerHTML = "";
    wires.style.width = "0";
    wires.style.height = "0";

    var dataset = currentVersion();
    var inputLabel = inputShapeLabel();
    var stageAt = {};
    data.stages.forEach(function (stage) { stageAt[stage.idxs[0]] = stage; });

    var html = '<div class="map-stack">';
    if (dataset) {
      html += '<p class="stack-root' + (dataset.prepared ? "" : " is-error") + '">version · ' +
        esc(dataset.name) + " · " + fmtInt(dataset.images) + " images · " +
        (dataset.prepared
          ? inputLabel + " → " + fmtInt(data.classes) + " classes"
          : "no preprocessing pipeline") + "</p>";
    } else {
      html += '<p class="stack-root">model · [' + data.layersCount +
        (data.layersCount === 1 ? " layer]" : " layers]") + " · " + inputLabel + " → " +
        (data.outputShape || "—") + "</p>";
    }

    data.rows.forEach(function (row) {
      var layer = findLayer(row.id);
      var rows = cardRows(layer, row);
      if (row.error) rows = [["error", "shape unavailable"]];

      var stage = stageAt[row.index];
      if (stage) {
        html += '<p class="stack-stage' + (stage.kind === "head" ? " is-head" : "") + '">' +
          "<span>" + esc(stage.name) + "</span><span>" + stage.idxs.length +
          (stage.idxs.length === 1 ? " layer" : " layers") + "</span></p>";
      }

      html += '<article class="node node-layer node-stack kind-' + row.family +
        (row.error ? " has-error" : "") + (selected === row.id ? " is-selected" : "") +
        '" data-id="' + esc(row.id) + '" tabindex="0" aria-label="Layer ' +
        (row.index + 1) + " of " + data.rows.length + ", " + esc(row.label) +
        (row.error ? ", shape error" : "") + '">' +
        '<div class="node-head"><span class="node-index">' + pad2(row.index + 1) + "</span>" +
        '<span class="node-title">' + esc(row.label) + "</span>" + toolsMarkup(row.index + 1) +
        '</div><dl class="node-rows">';
      rows.forEach(function (pair) { html += rowMarkup(pair[0], pair[1]); });
      html += '</dl><dl class="node-rows node-metrics">' +
        rowMarkup("shape", shapeLabel(row.inShape) + " → " +
          (row.error ? "shape error" : shapeLabel(row.outShape))) +
        rowMarkup("cost", (row.params ? fmtInt(row.params) + " params" : "0 params") + " · " +
          (row.macs ? fmtCompact(row.macs) + " MACs" : "0 MACs")) +
        "</dl></article>";
    });

    if (!data.rows.length) {
      html += '<div class="node node-empty node-stack">' +
        '<div class="node-head"><span class="node-title">No layers yet</span></div>' +
        '<p class="node-sub">Pick a layer from the palette to start the graph.</p></div>';
    } else {
      html += '<div class="node node-output node-stack' +
        (data.errors.length ? " has-error" : "") + '">' +
        '<div class="node-head"><span class="node-index">out</span>' +
        '<span class="node-title">Output</span></div><dl class="node-rows">' +
        rowMarkup("shape", data.outputShape || "unavailable") +
        rowMarkup("classes", fmtInt(data.classes)) + "</dl></div>";
    }

    nodes.innerHTML = html + "</div>";
    canvas.setAttribute("aria-label",
      "Architecture list: " + data.layersCount + " layers, " + fmtInt(data.totalParams) +
      " parameters, output " + (data.outputShape || "unavailable"));
  }

  /* --------------------------------------------------------------- panels */

  function fieldControl(layer, field) {
    var wrap = document.createElement("label");
    var control;

    if (field.kind === "select") {
      wrap.className = "field";
      var name = document.createElement("span");
      name.textContent = field.label;
      wrap.appendChild(name);
      control = document.createElement("select");
      field.options.forEach(function (option) {
        var node = document.createElement("option");
        node.value = String(option[0]);
        node.textContent = option[1];
        if (String(layer[field.key]) === String(option[0])) node.selected = true;
        control.appendChild(node);
      });
      control.addEventListener("change", function () {
        var probe = field.options[0][0];
        layer[field.key] = typeof probe === "number" ? parseInt(control.value, 10) : control.value;
        layerEdited();
      });
      wrap.appendChild(control);
      return wrap;
    }

    if (field.kind === "check") {
      wrap.className = "field check-field";
      control = document.createElement("input");
      control.type = "checkbox";
      control.checked = !!layer[field.key];
      control.addEventListener("change", function () {
        layer[field.key] = control.checked;
        layerEdited();
      });
      var textLabel = document.createElement("span");
      textLabel.textContent = field.label;
      wrap.appendChild(control);
      wrap.appendChild(textLabel);
      return wrap;
    }

    wrap.className = "field";
    var label = document.createElement("span");
    label.textContent = field.label;
    control = document.createElement("input");
    control.type = "number";
    control.min = field.min;
    control.max = field.max;
    control.step = field.step;
    control.value = layer[field.key];
    control.addEventListener("input", function () {
      if (control.value === "") return;
      var value = Number(control.value);
      if (!isFinite(value)) return;
      layer[field.key] = value;
      layerEdited();
    });
    control.addEventListener("change", function () {
      var value = clamp(Number(control.value), field.min, field.max);
      if (!isFinite(value)) value = field.min;
      control.value = value;
      layer[field.key] = value;
      layerEdited();
    });
    wrap.appendChild(label);
    wrap.appendChild(control);
    return wrap;
  }

  function renderInspector() {
    var block = document.getElementById("inspector-block");
    var box = document.getElementById("inspector");
    var metaEl = document.getElementById("inspector-meta");
    var layer = findLayer(selected);

    if (!layer) {
      block.hidden = true;
      box.innerHTML = "";
      metaEl.textContent = "—";
      return;
    }

    var meta = TYPES[layer.type];
    var index = findIndex(layer.id);
    block.hidden = false;
    metaEl.textContent = pad2(index + 1) + " / " + pad2(state.layers.length);
    box.innerHTML = "";

    var typeLine = document.createElement("p");
    typeLine.className = "node-type-line kind-" + meta.family;
    var dot = document.createElement("span");
    dot.className = "dot";
    typeLine.appendChild(dot);
    typeLine.appendChild(document.createTextNode(meta.label));
    box.appendChild(typeLine);

    var fields = document.createElement("div");
    fields.className = "inspector-fields";
    meta.fields.forEach(function (field) {
      fields.appendChild(fieldControl(layer, field));
    });
    if (!meta.fields.length) {
      var note = document.createElement("p");
      note.className = "inspector-empty";
      note.textContent = "No settings — this layer takes its shape from the tensor flowing in.";
      fields.appendChild(note);
    }
    box.appendChild(fields);

    var actions = document.createElement("div");
    actions.className = "inspector-actions";

    function actionButton(label, act, extra) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-quiet" + (extra || "");
      btn.textContent = label;
      btn.addEventListener("click", function () {
        if (act === "up") moveLayer(layer.id, -1);
        else if (act === "down") moveLayer(layer.id, 1);
        else removeLayer(layer.id);
      });
      return btn;
    }

    var up = actionButton("Move up", "up");
    var down = actionButton("Move down", "down");
    if (index === 0) up.disabled = true;
    if (index === state.layers.length - 1) down.disabled = true;
    actions.appendChild(up);
    actions.appendChild(down);
    actions.appendChild(actionButton("Remove layer", "del", " is-danger"));
    box.appendChild(actions);
  }

  function updateInsertHint() {
    var hint = document.getElementById("insert-hint");
    if (!hint) return;
    if (selected && findIndex(selected) >= 0) {
      hint.textContent = "after " + pad2(findIndex(selected) + 1);
    } else {
      hint.textContent = "appends";
    }
  }

  function renderStages(data) {
    var body = document.getElementById("stage-body");
    var meta = document.getElementById("stage-meta");
    if (!body || !meta) return;

    if (!data.stages.length) {
      body.innerHTML = '<tr><td class="stage-empty" colspan="5">No stages yet — add a ' +
        "layer or pick a preset.</td></tr>";
      meta.textContent = "0 stages";
      return;
    }

    var total = Math.max(1, data.totalParams);
    var html = "";
    data.stages.forEach(function (stage) {
      var share = (stage.params / total) * 100;
      html += '<tr><td class="stage-name">' + esc(stage.name) + "</td>" +
        "<td>" + stage.idxs.length + "</td>" +
        "<td>" + esc(stage.range) + "</td>" +
        "<td>" + fmtInt(stage.params) + "</td>" +
        '<td><span class="stage-share"><i style="width:' + share.toFixed(1) + '%"></i></span>' +
        '<span class="stage-pct">' + (share >= 10 ? share.toFixed(1) : share.toFixed(2)) +
        "%</span></td></tr>";
    });
    body.innerHTML = html;
    meta.textContent = data.stages.length + " stages · " + fmtInt(data.totalParams) + " params";
  }

  function renderSummary(data) {
    var dataset = currentVersion();
    document.getElementById("stat-params").textContent = fmtInt(data.totalParams);
    document.getElementById("stat-images").textContent = dataset ? fmtInt(dataset.images) : "—";
    document.getElementById("stat-size").textContent = fmtBytes(data.totalParams * 4);
    document.getElementById("stat-macs").textContent = data.totalMacs ? fmtCompact(data.totalMacs) : "0";
    document.getElementById("stat-output").textContent =
      data.rows.length ? (data.outputShape || "—") : "—";

    var meta = document.getElementById("arch-meta");
    if (!data.rows.length) {
      meta.textContent = "empty graph · 0 layers";
    } else if (data.errors.length) {
      meta.textContent = "graph broken · " + data.layersCount + " layers";
    } else {
      meta.textContent = data.layersCount + " layers · " + fmtCompact(data.totalParams) + " params";
    }

    var notes = document.getElementById("arch-notes");
    notes.innerHTML = "";
    notes.hidden = !(data.errors.length || data.warnings.length || versionNotReady());

    if (versionNotReady()) {
      var ready = document.createElement("p");
      ready.className = "map-note map-note-error";
      ready.textContent = "“" + dataset.name + "” is not pre-processed — open its project, " +
        "apply a preprocessing pipeline, then save this model.";
      notes.appendChild(ready);
    }

    data.errors.forEach(function (error) {
      var p = document.createElement("p");
      p.className = "map-note " + (error.index == null ? "map-note-warn" : "map-note-error");
      p.textContent = (error.index == null ? "" : "Layer " + (error.index + 1) + " — ") + error.message;
      notes.appendChild(p);
    });
    data.warnings.forEach(function (warning) {
      var p = document.createElement("p");
      p.className = "map-note map-note-warn";
      p.textContent = warning;
      notes.appendChild(p);
    });
  }

  /* ------------------------------------------------------------- actions */

  function setStatus(label, stateName) {
    var el = document.getElementById("save-status");
    el.textContent = label;
    el.dataset.state = stateName;
  }

  function markDirty() {
    dirty = true;
    setStatus("Unsaved changes", "dirty");
  }

  function update(keepInspector) {
    var data = analyze(state);
    renderMap(data);
    renderSummary(data);
    renderStages(data);
    syncTrainingButton(data);
    if (!keepInspector) renderInspector();
    updateInsertHint();
  }

  function graphChanged() {
    markDirty();
    update();
  }

  function layerEdited() {
    markDirty();
    update(true);
  }

  function selectLayer(id) {
    selected = id;
    update();
  }

  function addLayer(type) {
    if (state.layers.length >= 64) {
      setStatus("Layer limit · 64", "error");
      return;
    }
    var layer = defaultLayer(type);
    layer.id = newId();
    var at = selected ? findIndex(selected) + 1 : state.layers.length;
    state.layers.splice(at, 0, layer);
    selected = layer.id;
    graphChanged();
    scrollMapTo(layer.id);
  }

  function scrollMapTo(id) {
    var scroller = document.getElementById("map-scroll");
    var card = document.querySelector('.node-layer[data-id="' + id + '"]');
    if (!card) return;
    if (!scroller || scroller.scrollHeight <= scroller.clientHeight + 4) {
      card.scrollIntoView({ block: "center", inline: "nearest", behavior: "smooth" });
      return;
    }
    var top = card.offsetTop;
    if (top - 40 < scroller.scrollTop ||
        top + card.offsetHeight + 40 > scroller.scrollTop + scroller.clientHeight) {
      scroller.scrollTop = Math.max(0, top - scroller.clientHeight / 2);
    }
  }

  function removeLayer(id) {
    var at = findIndex(id);
    if (at < 0) return;
    state.layers.splice(at, 1);
    if (selected === id) selected = null;
    graphChanged();
  }

  function moveLayer(id, delta) {
    var at = findIndex(id);
    var to = at + delta;
    if (at < 0 || to < 0 || to >= state.layers.length) return;
    var moved = state.layers[at];
    state.layers[at] = state.layers[to];
    state.layers[to] = moved;
    selected = id;
    graphChanged();
    var card = document.querySelector('.node-layer[data-id="' + id + '"]');
    if (card) card.focus();
  }

  function showSaveError(message) {
    var el = document.getElementById("save-error");
    el.textContent = message;
    el.hidden = false;
  }

  function hideSaveError() {
    document.getElementById("save-error").hidden = true;
  }

  function syncDeleteForm() {
    var panel = document.querySelector('.rail-block[data-block="model"]');
    if (!panel || panel.querySelector(".studio-delete")) return;
    var form = document.createElement("form");
    form.method = "post";
    form.className = "studio-delete";
    form.action = "/models/" + modelId + "/delete";
    form.addEventListener("submit", function (event) {
      if (!window.confirm("Delete this model and its architecture?")) {
        event.preventDefault();
        return;
      }
      leaving = true;
    });
    var btn = document.createElement("button");
    btn.type = "submit";
    btn.className = "rail-link";
    btn.textContent = "Delete this model";
    form.appendChild(btn);
    panel.appendChild(form);
  }

  function saveModel(afterSave) {
    var data = analyze(state);
    var studioRoot = document.getElementById("studio");
    var projectId = studioRoot.dataset.projectId
      ? parseInt(studioRoot.dataset.projectId, 10) : null;
    var nameEl = document.getElementById("model-name");
    var name = (nameEl.value || "").trim() || "Untitled CNN";

    if (studioRoot.dataset.requireVersion === "1" && !state.version_id) {
      setStatus("No version", "error");
      showSaveError("Pick a frozen dataset version — a model in a project trains on " +
        "that version's snapshot.");
      document.getElementById("version-note").scrollIntoView({ block: "nearest", behavior: "smooth" });
      return;
    }

    if (versionNotReady()) {
      var unready = currentVersion();
      setStatus("Version not ready", "error");
      showSaveError("“" + unready.name + "” has no frozen pipeline files. Regenerate it " +
        "in its project, then save this model.");
      document.getElementById("version-note").scrollIntoView({ block: "nearest", behavior: "smooth" });
      return;
    }

    if (data.errors.length) {
      setStatus("Fix " + data.errors.length + " shape error" + (data.errors.length === 1 ? "" : "s"),
        "error");
      document.getElementById("arch-notes").scrollIntoView({ block: "nearest", behavior: "smooth" });
      return;
    }

    var btn = document.getElementById("save-model");
    btn.disabled = true;
    btn.textContent = "Saving…";
    hideSaveError();

    var payload = {
      name: name,
      input: {
        height: num(state.input.height, 28, 8, 1024),
        width: num(state.input.width, 28, 8, 1024),
        channels: num(state.input.channels, 1, 1, 4),
      },
      classes: num(state.classes, 10, 2, 10000),
      layers: state.layers,
      training: state.training,
      version_id: state.version_id || null,
      architecture: state.architecture || "cnn",
    };
    if (projectId) payload.project_id = projectId;
    if (modelId) payload.id = modelId;

    fetch(saveUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
      .then(function (response) {
        return response.json().then(function (body) {
          return { ok: response.ok, body: body };
        });
      })
      .then(function (result) {
        btn.disabled = false;
        btn.textContent = "Save model";
        if (!result.ok) {
          var first = result.body.errors && result.body.errors[0];
          showSaveError(first ? first.message : "The server rejected this architecture.");
          setStatus("Not saved", "error");
          resetTrainingButton();
          return;
        }
        modelId = result.body.id;
        state.name = name;
        if (versionSelect) versionSelect.disabled = true;
        dirty = false;
        setStatus("Saved · " + new Date().toLocaleTimeString([], {
          hour: "2-digit", minute: "2-digit",
        }), "saved");
        if (window.history && window.history.replaceState) {
          var base = (studioRoot.dataset.modelBase || "/models").replace(/\/$/, "");
          window.history.replaceState(null, "", base + "/" + modelId);
        }
        syncDeleteForm();
        if (typeof afterSave === "function") afterSave();
      })
      .catch(function () {
        btn.disabled = false;
        btn.textContent = "Save model";
        showSaveError("Could not reach the server — your architecture is still in this page.");
        setStatus("Not saved", "error");
        resetTrainingButton();
      });
  }

  /* -------------------------------------------------------------- wiring */

  var nameInput = document.getElementById("model-name");
  nameInput.addEventListener("input", markDirty);

  function bindInput(id, apply, min, max) {
    var input = document.getElementById(id);
    input.addEventListener("input", function () {
      if (input.value === "") return;
      var value = Number(input.value);
      if (!isFinite(value)) return;
      apply(value);
      graphChanged();
    });
    input.addEventListener("change", function () {
      var value = clamp(Math.round(Number(input.value)), min, max);
      if (!isFinite(value)) value = min;
      input.value = value;
      apply(value);
      graphChanged();
    });
  }

  bindInput("in-h", function (v) { state.input.height = v; }, 8, 1024);
  bindInput("in-w", function (v) { state.input.width = v; }, 8, 1024);
  bindInput("in-c", function (v) { state.input.channels = v; }, 1, 4);
  bindInput("classes", function (v) { state.classes = v; }, 2, 10000);

  document.getElementById("palette").addEventListener("click", function (event) {
    var btn = event.target.closest("button[data-type]");
    if (btn) addLayer(btn.dataset.type);
  });

  var nodes = document.getElementById("map-nodes");

  nodes.addEventListener("click", function (event) {
    var action = event.target.closest("[data-act]");
    if (action) {
      event.stopPropagation();
      var owner = action.closest(".node-layer");
      if (!owner) return;
      if (action.dataset.act === "up") moveLayer(owner.dataset.id, -1);
      else if (action.dataset.act === "down") moveLayer(owner.dataset.id, 1);
      else removeLayer(owner.dataset.id);
      return;
    }
    var leaf = event.target.closest(".node-leaf[data-for]");
    if (leaf) {
      selectLayer(leaf.dataset.for);
      return;
    }
    var card = event.target.closest(".node-layer");
    if (card) selectLayer(card.dataset.id);
  });

  nodes.addEventListener("keydown", function (event) {
    if (event.key !== "Enter" && event.key !== " ") return;
    var card = event.target.closest(".node-layer");
    if (!card) return;
    event.preventDefault();
    selectLayer(card.dataset.id);
  });

  /* Hovering a layer lights its whole branch and lets the rest of the map
     fall back. The class lives on the canvas so one selector dims the graph. */
  function focusNode(id) {
    var canvas = document.getElementById("map-canvas");
    var wires = document.getElementById("map-wires");
    if (!canvas || !wires) return;
    clearFocus();
    var card = nodes.querySelector('.node-layer[data-id="' + id + '"]');
    if (!card) return;

    canvas.classList.add("has-focus");
    card.classList.add("is-focus");
    var leaves = nodes.querySelectorAll('.node-leaf[data-for="' + id + '"]');
    for (var i = 0; i < leaves.length; i++) leaves[i].classList.add("is-focus");
    var hot = wires.querySelectorAll('[data-for~="' + id + '"]');
    for (var j = 0; j < hot.length; j++) hot[j].classList.add("is-hot");
  }

  function clearFocus() {
    var canvas = document.getElementById("map-canvas");
    var wires = document.getElementById("map-wires");
    if (canvas) canvas.classList.remove("has-focus");
    var i;
    var focused = nodes.querySelectorAll(".is-focus");
    for (i = 0; i < focused.length; i++) focused[i].classList.remove("is-focus");
    if (wires) {
      var hot = wires.querySelectorAll(".is-hot");
      for (i = 0; i < hot.length; i++) hot[i].classList.remove("is-hot");
    }
  }

  nodes.addEventListener("mouseover", function (event) {
    var card = event.target.closest(".node-layer");
    if (card) {
      if (!card.contains(event.relatedTarget)) focusNode(card.dataset.id);
      return;
    }
    var leaf = event.target.closest(".node-leaf[data-for]");
    if (leaf && !leaf.contains(event.relatedTarget)) focusNode(leaf.dataset.for);
  });

  nodes.addEventListener("mouseout", function (event) {
    var card = event.target.closest(".node-layer");
    if (card) {
      if (!card.contains(event.relatedTarget)) clearFocus();
      return;
    }
    var leaf = event.target.closest(".node-leaf[data-for]");
    if (leaf && !leaf.contains(event.relatedTarget)) clearFocus();
  });

  nodes.addEventListener("focusin", function (event) {
    var card = event.target.closest(".node-layer");
    if (card) focusNode(card.dataset.id);
  });

  nodes.addEventListener("focusout", function (event) {
    var card = event.target.closest(".node-layer");
    if (card && card.contains(event.relatedTarget)) return;
    clearFocus();
  });

  document.querySelectorAll("[data-preset]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var parts = btn.dataset.preset.split(",").map(Number);
      state.input.height = parts[0];
      state.input.width = parts[1];
      state.input.channels = parts[2];
      state.classes = parts[3];
      document.getElementById("in-h").value = parts[0];
      document.getElementById("in-w").value = parts[1];
      document.getElementById("in-c").value = parts[2];
      document.getElementById("classes").value = parts[3];
      graphChanged();
    });
  });

  document.querySelectorAll("[data-training]").forEach(function (input) {
    function apply() {
      var key = input.dataset.training;
      state.training[key] = input.type === "number" ? Number(input.value) : input.value;
      markDirty();
    }
    input.addEventListener("input", apply);
    input.addEventListener("change", apply);
  });

  var versionSelect = document.getElementById("version-select");
  versionSelect.addEventListener("change", function () {
    state.version_id = versionSelect.value ? parseInt(versionSelect.value, 10) : null;
    if (currentVersion() && currentVersion().prepared) {
      adaptToVersion(currentVersion(), true);
    } else {
      restoreManualInput();
    }
    syncVersionControls();
    markDirty();
    update();
  });

  document.getElementById("save-model").addEventListener("click", function () {
    saveModel();
  });

  var trainButton = document.getElementById("start-training");
  if (trainButton) trainButton.addEventListener("click", startTraining);

  document.addEventListener("keydown", function (event) {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") {
      event.preventDefault();
      saveModel();
    }
  });

  document.querySelectorAll("form.studio-delete").forEach(function (form) {
    form.addEventListener("submit", function (event) {
      if (!event.defaultPrevented) leaving = true;
    });
  });

  window.addEventListener("beforeunload", function (event) {
    if (!dirty || leaving) return;
    event.preventDefault();
    event.returnValue = "";
  });

  var lastCompact = isCompactMap();
  function onLayoutChange() {
    var compact = isCompactMap();
    if (compact === lastCompact) return;
    lastCompact = compact;
    update();
  }

  if (window.ResizeObserver) {
    new ResizeObserver(onLayoutChange).observe(document.querySelector(".studio-map"));
  } else {
    window.addEventListener("resize", onLayoutChange);
  }

  state.architecture = state.architecture || "cnn";
  state.layers.forEach(function (layer) { layer.id = newId(); });
  if (state.layers.length) selected = state.layers[0].id;
  if (state.version_id) {
    versionSelect.value = String(state.version_id);
    var beforeAdapt = JSON.stringify({ input: state.input, classes: state.classes, layers: state.layers });
    adaptToVersion(currentVersion());
    var afterAdapt = JSON.stringify({ input: state.input, classes: state.classes, layers: state.layers });
    if (beforeAdapt !== afterAdapt) markDirty();
  }
  syncVersionControls();
  update();
})();
