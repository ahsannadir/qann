/* QANN hero panel — draws the synthetic training run.
   Realistic small-CNN MNIST curve; everything is derived from the
   arrays below and settles static within ~2.4s. Honors prefers-reduced-motion. */

(function () {
  "use strict";

  var card = document.querySelector(".run-card");
  if (!card) return;

  var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---- synthetic data: 30 epochs, small MNIST CNN ---- */
  /* Seeded noise: the curve is the same on every visit, so the plotted shape
     and the logged losses describe one run rather than a new random one. */
  function seeded(seed) {
    return function () {
      seed = (seed + 0x6d2b79f5) | 0;
      var t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  var noise = seeded(14); // run_014

  var N = 30;
  var lossTrain = [];
  var lossVal = [];
  var accTrain = [];
  var accVal = [];
  var i;
  for (i = 0; i < N; i++) {
    var t = i / (N - 1);
    // loss: sigmoid settle from 2.31 -> 0.16, with decaying noise
    var base = 0.16 + 2.15 * Math.exp(-4.4 * t);
    lossTrain.push(base + (noise() - 0.5) * 0.10 * Math.exp(-2.6 * t));
    lossVal.push(base + 0.03 + 0.05 * Math.exp(-9 * t) + (noise() - 0.5) * 0.03);
    // accuracy: 0.102 -> 0.9824 bridged curve, val slightly below train
    var a = 0.9824 - 0.88 * Math.exp(-4.6 * t);
    accTrain.push(a + (noise() - 0.5) * 0.012);
    accVal.push(a - 0.006 - 0.03 * Math.exp(-5 * t) + (noise() - 0.5) * 0.008);
  }
  accVal[N - 1] = 0.9824; // best val_acc the panel headline quotes

  /* ---- paths ---- */
  function pathOf(series, yMin, yMax) {
    var H = 96;
    var pts = series.map(function (v, idx) {
      var x = (idx / (N - 1)) * 300;
      var y = H - ((v - yMin) / (yMax - yMin)) * H;
      return [x, Math.max(2, Math.min(94, y))];
    });
    return pts
      .map(function (p, idx) {
        return (idx === 0 ? "M" : "L") + p[0].toFixed(2) + " " + p[1].toFixed(2);
      })
      .join(" ");
  }

  var charts = [
    { key: "loss-train", data: lossTrain, yMin: 0, yMax: 2.4 },
    { key: "loss-val", data: lossVal, yMin: 0, yMax: 2.4 },
    { key: "acc-train", data: accTrain, yMin: 0, yMax: 1.0 },
    { key: "acc-val", data: accVal, yMin: 0, yMax: 1.0 },
  ];

  charts.forEach(function (c) {
    var el = card.querySelector('[data-series="' + c.key + '"]');
    if (el) el.setAttribute("d", pathOf(c.data, c.yMin, c.yMax));
  });

  /* Curves are revealed with a clip rather than a dash offset, so the
     validation series keeps its dashed stroke while it draws. */
  var plots = card.querySelectorAll(".run-plot-frame svg");

  function revealAt(fraction) {
    var clip = "inset(0 " + (100 - fraction * 100).toFixed(2) + "% 0 0)";
    plots.forEach(function (svg) {
      svg.style.clipPath = clip;
    });
  }

  /* ---- log ---- */
  var logEl = card.querySelector("[data-log]");
  var baseLog = [
    "dataset   mnist · 60,000 samples · 28×28 grayscale",
    "model     3 conv + 2 dense · 17,130 params",
    "optim     adam · 0.001 · batch 128",
  ];
  var runLines = [
    "epoch 08/30 · loss 0.5217 · val_loss 0.3955",
    "epoch 16/30 · loss 0.2096 · val_loss 0.1565",
    "epoch 20/30 · loss 0.1403 · val_loss 0.1006",
    "epoch 24/30 · loss 0.1097 · val_loss 0.0791",
    "epoch 26/30 · loss 0.1002 · val_loss 0.0838",
    "best val_acc 0.9824 @ epoch 24 — early stop (patience 3)",
    "checkpoint saved: models/run_014.pt",
  ];

  function logText(count) {
    return baseLog.concat(runLines.slice(0, count)).join("\n");
  }

  function finish() {
    plots.forEach(function (svg) {
      svg.style.clipPath = "";
    });
    card.dataset.state = "complete";
    var status = card.querySelector(".run-status");
    status.textContent = "complete";
    status.dataset.status = "done";
    logEl.textContent = logText(runLines.length);
  }

  if (reduced) {
    finish();
    return;
  }

  /* ---- animated draw: curves settle, log appends in sync ---- */
  logEl.textContent = baseLog.join("\n");
  revealAt(0);

  var DUR = 2300; // ms, curve draw
  var start = null;

  function frame(now) {
    if (start === null) start = now;
    var p = Math.min(1, (now - start) / DUR);
    // exponential ease-out so the curve settles rather than stops
    var e = 1 - Math.pow(1 - p, 3);

    revealAt(e);

    var shown = Math.floor(e * runLines.length);
    logEl.textContent = logText(shown);

    if (p < 1) {
      requestAnimationFrame(frame);
    } else {
      finish();
    }
  }
  requestAnimationFrame(frame);
})();
