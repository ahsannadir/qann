/* QANN training console — tails a run, draws its curves, and renders the results.

   The page is server-rendered from the run's saved state, then polls
   /runs/<id>/state for new log events and the current epoch. Nothing here
   controls the trainer: closing the tab leaves the run going. */

(function () {
  "use strict";

  var root = document.getElementById("train");
  if (!root) return;

  var detect = root.dataset.task === "detect";
  var isText = root.dataset.mode === "text";
  var isGan = root.dataset.mode === "generate";
  var stateUrl = root.dataset.stateUrl;
  var state = parseJson(document.getElementById("run-state"), {});
  var results = parseJson(document.getElementById("run-results"), null);
  var status = root.dataset.status || "queued";
  var after = 0;
  var timer = null;
  var resultsBuilt = false;

  var logEl = document.getElementById("run-log");
  var logEmpty = document.getElementById("log-empty");
  var liveEl = document.getElementById("log-live");
  var showBtn = document.getElementById("show-results");
  var gate = document.getElementById("run-gate");
  var gateNote = document.getElementById("gate-note");
  var pill = document.getElementById("status-pill");
  var pillText = document.getElementById("status-text");

  function parseJson(node, fallback) {
    if (!node) return fallback;
    try {
      var value = JSON.parse(node.textContent);
      return value === null ? fallback : value || fallback;
    } catch (error) {
      return fallback;
    }
  }

  function isNum(value) {
    return typeof value === "number" && isFinite(value);
  }

  function fmtInt(value) {
    return Number(value || 0).toLocaleString("en-US");
  }

  function fmtPct(value) {
    return isNum(value) ? (value * 100).toFixed(1) + "%" : "—";
  }

  function fmtLoss(value) {
    return isNum(value) ? value.toFixed(4) : "—";
  }

  function fmtClock(seconds) {
    if (!isNum(seconds)) return "—";
    if (seconds < 60) return seconds.toFixed(1) + "s";
    var total = Math.round(seconds);
    var minutes = Math.floor(total / 60);
    var rest = total % 60;
    if (minutes < 60) return minutes + "m " + String(rest).padStart(2, "0") + "s";
    var hours = Math.floor(minutes / 60);
    return hours + "h " + String(minutes % 60).padStart(2, "0") + "m";
  }

  function setText(id, value) {
    var node = document.getElementById(id);
    if (node) node.textContent = value;
  }

  /* ------------------------------------------------------------- status */

  function statusLabel() {
    if (status === "running") return state.phase === "evaluating" ? "evaluating" : "training";
    if (status === "completed") return "complete";
    return status;
  }

  function renderJob(job) {
    var node = document.getElementById("job-status");
    if (!node || !job || !job.status) return;
    node.textContent = String(job.status).replace("_", " ");
    node.dataset.status = job.status;
  }

  function renderStatus() {
    root.dataset.status = status;
    if (pill) pill.dataset.status = status;
    if (pillText) pillText.textContent = statusLabel();
  }

  function renderStats() {
    var epochs = isNum(state.epochs) ? state.epochs : null;
    var epoch = isNum(state.epoch) ? state.epoch : 0;
    setText("stat-epoch",
      epochs && epoch ? String(epoch).padStart(2, "0") + " / " + epochs : "—");
    if (isGan) {
      setText("stat-train-loss", fmtLoss(state.g_loss));
      setText("stat-train-acc", fmtPct(state.d_acc));
      setText("stat-val-loss", fmtLoss(state.val_d_loss != null ? state.val_d_loss : state.d_loss));
      setText("stat-val-acc", fmtPct(state.fool_rate));
      setText("stat-best", fmtLoss(state.best_g_loss));
    } else {
      setText("stat-train-loss", fmtLoss(state.train_loss));
      setText("stat-train-acc", fmtPct(state.train_acc));
      setText("stat-val-loss", fmtLoss(state.val_loss));
      setText("stat-val-acc", fmtPct(state.val_acc));
      setText("stat-best", fmtPct(state.best_val_acc));
    }
    setText("stat-elapsed", fmtClock(state.elapsed));
    setText("stat-eta", status === "running" || status === "queued"
      ? fmtClock(state.eta) : "—");
  }

  function renderProgress() {
    var bar = document.getElementById("run-progress");
    var fill = document.getElementById("progress-fill");
    var label = document.getElementById("progress-label");
    var progress = isNum(state.progress) ? Math.max(0, Math.min(1, state.progress)) : 0;
    var pct = Math.round(progress * 1000) / 10;
    if (bar) bar.setAttribute("aria-valuenow", String(pct));
    if (fill) fill.style.width = pct + "%";

    var epochs = isNum(state.epochs) ? state.epochs : 0;
    var epoch = isNum(state.epoch) ? state.epoch : 0;
    var text;
    if (status === "completed") {
      text = "complete · " + epoch + " epoch" + (epoch === 1 ? "" : "s") + " · " +
        fmtClock(state.elapsed);
    } else if (status === "failed") {
      text = "run failed";
    } else if (status === "queued") {
      text = "queued — waiting for the trainer";
    } else if (state.phase === "preparing") {
      text = "preparing the split and the network…";
    } else if (state.phase === "evaluating") {
      text = "evaluating on the test split…";
    } else if (state.phase === "training") {
      text = "epoch " + String(epoch).padStart(2, "0") + " / " + epochs +
        " · batch " + fmtInt(state.batch) + " / " + fmtInt(state.batches) +
        " · " + pct.toFixed(0) + "%";
    } else {
      text = "starting…";
    }
    if (label) label.textContent = text;
  }

  /* ------------------------------------------------------------- charts */

  var chartGeo = { loss: null, acc: null };
  var chartHoverX = { loss: null, acc: null };

  function niceMax(value) {
    if (value <= 0) return 1;
    var exponent = Math.pow(10, Math.floor(Math.log10(value)));
    var steps = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];
    for (var i = 0; i < steps.length; i += 1) {
      if (value <= steps[i] * exponent) return steps[i] * exponent;
    }
    return 10 * exponent;
  }

  function chartSvg(kind) {
    return root.querySelector('[data-svg="' + kind + '"]');
  }

  function chartTip(kind) {
    return root.querySelector('[data-tip="' + kind + '"]');
  }

  function chartValue(kind, value) {
    return kind === "acc" ? fmtPct(value) : fmtLoss(value);
  }

  /* Up to six epoch ticks, always including the first and last. */
  function tickIndexes(count, plotW) {
    if (count <= 1) return [0];
    var limit = Math.max(2, Math.min(6, Math.floor(plotW / 78)));
    var slots = Math.min(count, limit);
    var indexes = [];
    for (var slot = 0; slot < slots; slot += 1) {
      var index = Math.round((slot * (count - 1)) / (slots - 1));
      if (indexes.indexOf(index) === -1) indexes.push(index);
    }
    return indexes;
  }

  function drawChart(kind, history) {
    var svg = chartSvg(kind);
    var empty = root.querySelector('[data-empty="' + kind + '"]');
    var tip = chartTip(kind);
    if (!svg) return;

    var points = (history || []).filter(function (entry) {
      return entry && isNum(entry.epoch);
    }).slice().sort(function (a, b) { return a.epoch - b.epoch; });

    chartGeo[kind] = null;
    if (!points.length) {
      svg.innerHTML = "";
      if (tip) tip.hidden = true;
      if (empty) empty.hidden = false;
      return;
    }
    if (empty) empty.hidden = true;

    var width = Math.max(280, Math.round(svg.getBoundingClientRect().width || 520));
    var height = 168;
    var pad = { left: 44, right: 14, top: 12, bottom: 34 };
    var plotW = Math.max(10, width - pad.left - pad.right);
    var plotH = Math.max(10, height - pad.top - pad.bottom);

    var trainKey = isGan
      ? (kind === "loss" ? "g_loss" : "d_acc")
      : (kind === "loss" ? "train_loss" : "train_acc");
    var valKey = isGan
      ? (kind === "loss" ? "d_loss" : "fool_rate")
      : (kind === "loss" ? "val_loss" : "val_acc");
    var values = [];
    points.forEach(function (entry) {
      if (isNum(entry[trainKey])) values.push(entry[trainKey]);
      if (isNum(entry[valKey])) values.push(entry[valKey]);
    });
    var yMax = kind === "acc"
      ? 1
      : niceMax(Math.max.apply(null, values.concat([0.1])));

    function xAt(index) {
      if (points.length === 1) return pad.left + plotW / 2;
      return pad.left + (index / (points.length - 1)) * plotW;
    }

    function yAt(value) {
      return pad.top + plotH - (value / yMax) * plotH;
    }

    /* A missing validation value breaks the line rather than bridging it. */
    function pathFor(key) {
      var d = "";
      var open = false;
      points.forEach(function (entry, index) {
        var value = entry[key];
        if (!isNum(value)) {
          open = false;
          return;
        }
        d += (open ? "L" : "M") + xAt(index).toFixed(1) + " " + yAt(value).toFixed(1);
        open = true;
      });
      return d;
    }

    var color = kind === "loss" ? "#ff6d38" : "#7a78ff";
    var parts = [];

    for (var grid = 0; grid <= 4; grid += 1) {
      var gy = pad.top + (plotH * grid) / 4;
      parts.push('<line class="grid-line" x1="' + pad.left + '" y1="' + gy.toFixed(1) +
        '" x2="' + (width - pad.right) + '" y2="' + gy.toFixed(1) + '"/>');
      var tickValue = yMax * (1 - grid / 4);
      var tickLabel = kind === "acc"
        ? Math.round(tickValue * 100) + "%"
        : tickValue.toFixed(2);
      parts.push('<text class="axis-label" x="' + (pad.left - 7) + '" y="' +
        (gy + 3).toFixed(1) + '" text-anchor="end">' + tickLabel + "</text>");
    }

    var indexes = tickIndexes(points.length, plotW);
    indexes.forEach(function (index, slot) {
      var x = xAt(index);
      var anchor = points.length === 1 ? "middle"
        : index === 0 ? "start"
          : index === points.length - 1 ? "end" : "middle";
      if (slot > 0 && slot < indexes.length - 1) {
        parts.push('<line class="x-grid" x1="' + x.toFixed(1) + '" y1="' + pad.top +
          '" x2="' + x.toFixed(1) + '" y2="' + (pad.top + plotH) + '"/>');
      }
      parts.push('<line class="x-tick" x1="' + x.toFixed(1) + '" y1="' + (pad.top + plotH) +
        '" x2="' + x.toFixed(1) + '" y2="' + (pad.top + plotH + 4) + '"/>');
      parts.push('<text class="axis-label" x="' + x.toFixed(1) + '" y="' + (height - 18) +
        '" text-anchor="' + anchor + '">' + points[index].epoch + "</text>");
    });
    parts.push('<text class="axis-title" x="' +
      ((pad.left + width - pad.right) / 2).toFixed(1) + '" y="' + (height - 4) +
      '" text-anchor="middle">EPOCH</text>');

    var trainPath = pathFor(trainKey);
    if (trainPath) {
      parts.push('<path class="series" d="' + trainPath + '" stroke="' + color + '"/>');
    }
    var valPath = pathFor(valKey);
    if (valPath) {
      parts.push('<path class="series series-val" d="' + valPath + '" stroke="' + color +
        '"/>');
    }

    var dotIndexes = points.length <= 12
      ? points.map(function (_, index) { return index; })
      : [points.length - 1];
    dotIndexes.forEach(function (index) {
      var lastPoint = index === points.length - 1;
      var trainValue = points[index][trainKey];
      var valValue = points[index][valKey];
      if (isNum(trainValue)) {
        parts.push('<circle class="point" cx="' + xAt(index).toFixed(1) + '" cy="' +
          yAt(trainValue).toFixed(1) + '" r="' + (lastPoint ? 2.8 : 1.5) + '" fill="' +
          color + '"/>');
      }
      if (isNum(valValue)) {
        parts.push('<circle class="point" cx="' + xAt(index).toFixed(1) + '" cy="' +
          yAt(valValue).toFixed(1) + '" r="' + (lastPoint ? 2.5 : 1.4) + '" fill="' + color +
          '" opacity="0.7"/>');
      }
    });

    parts.push('<g class="chart-cursor" visibility="hidden">' +
      '<line class="cursor-line"/>' +
      '<circle class="cursor-dot" data-cursor="train" r="3.2"/>' +
      '<circle class="cursor-dot" data-cursor="val" r="3.2"/>' +
      "</g>");

    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.innerHTML = parts.join("");

    chartGeo[kind] = {
      points: points,
      xAt: xAt,
      yAt: yAt,
      pad: pad,
      plotW: plotW,
      plotH: plotH,
      width: width,
      trainKey: trainKey,
      valKey: valKey,
    };
    if (tip) tip.hidden = true;
    if (chartHoverX[kind] !== null) showChartHover(kind, chartHoverX[kind]);
  }

  function drawCharts() {
    drawChart("loss", state.history);
    drawChart("acc", state.history);
  }

  /* Hover reads out the epoch under the pointer; the line and dots are part of
     the SVG so a redraw picks up the same styling. */
  function showChartHover(kind, clientX) {
    var svg = chartSvg(kind);
    var tip = chartTip(kind);
    var geo = chartGeo[kind];
    if (!svg || !tip || !geo || !geo.points.length) return;

    var rect = svg.getBoundingClientRect();
    if (!rect.width) return;

    var x = (clientX - rect.left) * (geo.width / rect.width);
    var index = Math.round(((x - geo.pad.left) / geo.plotW) * (geo.points.length - 1));
    index = Math.max(0, Math.min(geo.points.length - 1, index));
    var point = geo.points[index];
    var px = geo.xAt(index);

    var cursor = svg.querySelector(".chart-cursor");
    if (!cursor) return;
    cursor.setAttribute("visibility", "visible");

    var line = cursor.querySelector(".cursor-line");
    if (line) {
      line.setAttribute("x1", px.toFixed(1));
      line.setAttribute("y1", geo.pad.top);
      line.setAttribute("x2", px.toFixed(1));
      line.setAttribute("y2", geo.pad.top + geo.plotH);
    }

    function place(selector, key) {
      var dot = cursor.querySelector(selector);
      var value = point[key];
      if (!dot) return;
      if (!isNum(value)) {
        dot.setAttribute("visibility", "hidden");
        return;
      }
      dot.removeAttribute("visibility");
      dot.setAttribute("cx", px.toFixed(1));
      dot.setAttribute("cy", geo.yAt(value).toFixed(1));
    }
    place('[data-cursor="train"]', geo.trainKey);
    place('[data-cursor="val"]', geo.valKey);

    var bits = ["epoch " + point.epoch];
    var trainLabel = isGan ? (kind === "loss" ? "G" : "D acc") : "train";
    var valLabel = isGan ? (kind === "loss" ? "D" : "fool") : "val";
    if (isNum(point[geo.trainKey])) bits.push(trainLabel + " " + chartValue(kind, point[geo.trainKey]));
    if (isNum(point[geo.valKey])) bits.push(valLabel + " " + chartValue(kind, point[geo.valKey]));
    tip.textContent = bits.join(" · ");
    tip.hidden = false;

    var half = Math.min(tip.offsetWidth / 2 + 2, rect.width / 2);
    var left = Math.max(half, Math.min(rect.width - half, px * rect.width / geo.width));
    tip.style.left = left + "px";
    chartHoverX[kind] = clientX;
  }

  function hideChartHover(kind) {
    chartHoverX[kind] = null;
    var svg = chartSvg(kind);
    var tip = chartTip(kind);
    if (tip) tip.hidden = true;
    if (!svg) return;
    var cursor = svg.querySelector(".chart-cursor");
    if (cursor) cursor.setAttribute("visibility", "hidden");
  }

  function bindChartHover(kind) {
    var svg = chartSvg(kind);
    if (!svg) return;
    svg.addEventListener("pointermove", function (event) {
      if (event.pointerType === "touch") return;
      showChartHover(kind, event.clientX);
    });
    svg.addEventListener("pointerleave", function () { hideChartHover(kind); });
    svg.addEventListener("pointercancel", function () { hideChartHover(kind); });
  }

  /* ---------------------------------------------------------------- log */

  function appendLog(events) {
    if (!logEl || !events || !events.length) return;
    if (logEmpty) {
      logEmpty.remove();
      logEmpty = null;
    }
    var stick = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 80;
    var fragment = document.createDocumentFragment();

    events.forEach(function (event) {
      var line = document.createElement("div");
      line.className = "log-line";
      line.dataset.kind = event.kind || "info";

      var time = document.createElement("span");
      time.className = "log-time";
      time.textContent = event.t || "";

      var text = document.createElement("span");
      text.className = "log-text";
      text.textContent = event.text || "";

      line.appendChild(time);
      line.appendChild(text);
      fragment.appendChild(line);
    });

    logEl.appendChild(fragment);
    while (logEl.children.length > 1200) {
      logEl.removeChild(logEl.firstElementChild);
    }
    if (stick) logEl.scrollTop = logEl.scrollHeight;
  }

  /* -------------------------------------------------------------- gate */

  function renderGate() {
    if (!gate) return;
    gate.classList.toggle("is-ready", status === "completed" && !!results);
    gate.classList.toggle("is-failed", status === "failed");

    var inferLink = document.getElementById("infer-link");
    if (inferLink) inferLink.hidden = status !== "completed";

    if (status === "completed" && results) {
      var metric = detect
        ? (results.test && results.test.mAP50_95)
        : (isGan ? (results.test && results.test.g_loss)
          : (results.test && results.test.accuracy));
      gateNote.textContent = "Training finished · " +
        (detect ? "mAP50-95 " : (isGan ? "test G loss " : "test accuracy ")) +
        (isGan ? fmtLoss(metric) : fmtPct(metric)) + " on " +
        fmtInt(results.test && results.test.samples) +
        (isText ? " held-out examples" : " held-out images");
      if (showBtn) showBtn.hidden = false;
    } else if (status === "completed") {
      gateNote.textContent = "Training finished, but its results were not saved.";
      if (showBtn) showBtn.hidden = true;
    } else if (status === "failed") {
      gateNote.textContent = state.message
        ? "Run failed — " + state.message
        : "Run failed before finishing. Start it again from the Model Studio.";
      if (showBtn) showBtn.hidden = true;
    } else {
      gateNote.textContent = "Metrics and plots unlock when the last epoch finishes. " +
        "You can close this tab — the run keeps going.";
      if (showBtn) showBtn.hidden = true;
    }

    if (liveEl) {
      liveEl.dataset.state = status === "completed" ? "done"
        : status === "failed" ? "failed" : "";
      liveEl.textContent = status === "completed" ? "complete"
        : status === "failed" ? "stopped" : "streaming";
    }
  }

  /* ------------------------------------------------------------ results */

  function addStat(container, label, value, headline) {
    var wrap = document.createElement("div");
    if (headline) wrap.className = "is-headline";
    var dt = document.createElement("dt");
    dt.textContent = label;
    var dd = document.createElement("dd");
    dd.textContent = value;
    wrap.appendChild(dt);
    wrap.appendChild(dd);
    container.appendChild(wrap);
  }

  function addFact(container, label, value) {
    var wrap = document.createElement("div");
    var dt = document.createElement("dt");
    dt.textContent = label;
    var dd = document.createElement("dd");
    dd.textContent = value;
    wrap.appendChild(dt);
    wrap.appendChild(dd);
    container.appendChild(wrap);
  }

  function renderConfusion(data) {
    if (detect || isGan) return;
    var host = document.getElementById("confusion");
    if (!host) return;
    host.innerHTML = "";

    var classes = data.classes || [];
    var matrix = data.confusion || [];
    var maximum = 0;
    matrix.forEach(function (row) {
      row.forEach(function (value) {
        if (isNum(value) && value > maximum) maximum = value;
      });
    });

    var table = document.createElement("table");
    table.className = "cm";

    var thead = document.createElement("thead");
    var headRow = document.createElement("tr");
    var corner = document.createElement("th");
    corner.className = "cm-corner";
    corner.scope = "col";
    corner.textContent = "true / pred";
    headRow.appendChild(corner);
    classes.forEach(function (name) {
      var th = document.createElement("th");
      th.scope = "col";
      th.textContent = name;
      th.title = name;
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    var tbody = document.createElement("tbody");
    matrix.forEach(function (row, rowIndex) {
      var tr = document.createElement("tr");
      var rowHead = document.createElement("th");
      rowHead.scope = "row";
      rowHead.textContent = classes[rowIndex] != null ? classes[rowIndex] : String(rowIndex);
      rowHead.title = rowHead.textContent;
      tr.appendChild(rowHead);

      row.forEach(function (value, colIndex) {
        var td = document.createElement("td");
        var share = maximum ? value / maximum : 0;
        td.style.background = "rgba(61, 140, 230, " + (0.06 + share * 0.52).toFixed(3) + ")";
        if (rowIndex === colIndex) td.className = "cm-hit";
        if (!value) td.className = "cm-zero";
        td.textContent = fmtInt(value);
        td.title = "actual " + classes[rowIndex] + " · predicted " +
          classes[colIndex] + " · " + fmtInt(value) +
          (isText ? " examples" : " images");
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    host.appendChild(table);
  }

  function renderPerClass(data) {
    if (isGan) return;
    var host = document.getElementById("per-class");
    if (!host) return;
    host.innerHTML = "";

    var table = document.createElement("table");
    table.className = "result-table";

    var thead = document.createElement("thead");
    var headRow = document.createElement("tr");
    var columns = detect
      ? ["class", "AP50", "AP50-95", "precision", "recall", "instances"]
      : ["class", "precision", "recall", "f1", "support"];
    columns.forEach(function (label) {
      var th = document.createElement("th");
      th.scope = "col";
      th.textContent = label;
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    var tbody = document.createElement("tbody");
    (data.per_class || []).forEach(function (entry) {
      var tr = document.createElement("tr");
      var name = document.createElement("td");
      name.textContent = entry.name;
      name.title = entry.name;
      tr.appendChild(name);

      if (detect) {
        [entry.ap50, entry.ap50_95, entry.precision, entry.recall].forEach(function (value) {
          var td = document.createElement("td");
          td.textContent = fmtPct(value);
          tr.appendChild(td);
        });
        var boxes = document.createElement("td");
        boxes.textContent = fmtInt(entry.support);
        tr.appendChild(boxes);
      } else {
        [entry.precision, entry.recall].forEach(function (value) {
          var td = document.createElement("td");
          td.textContent = fmtPct(value);
          tr.appendChild(td);
        });

        var f1 = document.createElement("td");
        var cell = document.createElement("span");
        cell.className = "f1-cell";
        var track = document.createElement("span");
        track.className = "f1-track";
        var bar = document.createElement("span");
        bar.className = "f1-bar";
        bar.style.width = Math.round((isNum(entry.f1) ? entry.f1 : 0) * 100) + "%";
        track.appendChild(bar);
        var value = document.createElement("span");
        value.textContent = fmtPct(entry.f1);
        cell.appendChild(track);
        cell.appendChild(value);
        f1.appendChild(cell);
        tr.appendChild(f1);

        var support = document.createElement("td");
        support.textContent = fmtInt(entry.support);
        tr.appendChild(support);
      }

      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    host.appendChild(table);
  }

  function renderFacts(data) {
    var host = document.getElementById("run-facts");
    if (!host) return;
    host.innerHTML = "";
    var run = data.run || {};
    var best = data.best || {};

    if (detect) {
      addFact(host, "epochs run", fmtInt(run.epochs) + " / " + fmtInt(run.planned_epochs));
      addFact(host, "best epoch",
        (best.epoch ? "#" + best.epoch : "—") + " · mAP50-95 " + fmtPct(best.mAP50_95));
      addFact(host, "early stop", run.stopped_early ? "yes" : "no");
      addFact(host, "duration", fmtClock(run.duration));
      addFact(host, "parameters", fmtInt(run.params));
      addFact(host, "device", run.device || "—");
      addFact(host, "train / val / test",
        fmtInt(run.train) + " / " + fmtInt(run.val) + " / " + fmtInt(run.test));
      addFact(host, "image size", fmtInt(run.imgsz) + " px · batch " + fmtInt(run.batch));
      addFact(host, "model", run.model || "—");
      addFact(host, "evaluated on", run.evaluated_on || "test");
      addFact(host, "checkpoint", run.checkpoint || "—");
      return;
    }

    if (isGan) {
      addFact(host, "epochs run", fmtInt(run.epochs) + " / " + fmtInt(run.planned_epochs));
      addFact(host, "best epoch",
        (best.epoch ? "#" + best.epoch : "—") + " · G loss " + fmtLoss(best.g_loss));
      addFact(host, "early stop", run.stopped_early ? "yes" : "no");
      addFact(host, "duration", fmtClock(run.duration));
      addFact(host, "parameters", fmtInt(run.params));
      addFact(host, "generator / discriminator",
        fmtInt(run.generator_params) + " / " + fmtInt(run.discriminator_params));
      addFact(host, "device", run.device || "—");
      addFact(host, "train / val / test",
        fmtInt(run.train) + " / " + fmtInt(run.val) + " / " + fmtInt(run.test));
      addFact(host, "architecture", "GAN (DCGAN)");
      addFact(host, "latent dimension", fmtInt(run.latent_dim));
      addFact(host, "image size", fmtInt(run.image_size) + "×" + fmtInt(run.image_size) +
        "×" + fmtInt(run.channels));
      addFact(host, "evaluated on", run.evaluated_on || "test");
      addFact(host, "checkpoint", run.checkpoint || "—");
      return;
    }

    addFact(host, "epochs run", fmtInt(run.epochs) + " / " + fmtInt(run.planned_epochs));
    addFact(host, "best epoch",
      (best.epoch ? "#" + best.epoch : "—") + " · val acc " + fmtPct(best.val_acc));
    addFact(host, "early stop", run.stopped_early ? "yes" : "no");
    addFact(host, "duration", fmtClock(run.duration));
    addFact(host, "parameters", fmtInt(run.params));
    addFact(host, "device", run.device || "—");
    addFact(host, "train / val / test",
      fmtInt(run.train) + " / " + fmtInt(run.val) + " / " + fmtInt(run.test));
    if (isText) {
      addFact(host, "architecture",
        run.architecture === "bert" ? "BERT (fine-tuned)" : "Custom RNN");
      addFact(host, "max length", fmtInt(run.max_length) + " tokens");
      addFact(host, "tokenizer",
        run.tokenizer === "wordpiece" ? "WordPiece" : "word-level tokens");
      if (isNum(run.vocab_size)) addFact(host, "vocab", fmtInt(run.vocab_size));
    } else {
      addFact(host, "augmentation",
        (run.augmentation && run.augmentation.length) ? run.augmentation.join(", ") : "none");
      addFact(host, "normalization", run.normalize || "none");
    }
    addFact(host, "checkpoint", run.checkpoint || "—");
  }

  function renderResults(data) {
    var test = data.test || {};
    var sub = document.getElementById("results-sub");
    if (sub) {
      sub.textContent = isGan
        ? fmtInt(test.samples) + " held-out images · GAN · " +
          fmtInt((data.run || {}).params) + " parameters"
        : fmtInt(test.samples) + (isText ? " test examples · " : " test images · ") +
          (data.classes || []).length + " classes · " +
          fmtInt((data.run || {}).params) + " parameters";
    }

    var stats = document.getElementById("result-stats");
    if (stats) {
      stats.innerHTML = "";
      if (isGan) {
        addStat(stats, "test G loss", fmtLoss(test.g_loss), true);
        addStat(stats, "test D loss", fmtLoss(test.d_loss));
        addStat(stats, "real score", isNum(test.real_score) ? test.real_score.toFixed(3) : "—");
        addStat(stats, "fake score", isNum(test.fake_score) ? test.fake_score.toFixed(3) : "—");
        addStat(stats, "fool rate", fmtPct(test.fool_rate));
        addStat(stats, "D accuracy", fmtPct(test.d_acc));
        addStat(stats, "best G loss", fmtLoss((data.best || {}).g_loss));
        addStat(stats, "evaluated on", test.evaluated_on || "test");
      } else if (detect) {
        addStat(stats, "test mAP50-95", fmtPct(test.mAP50_95), true);
        addStat(stats, "test mAP50", fmtPct(test.mAP50));
        addStat(stats, "precision", fmtPct(test.precision));
        addStat(stats, "recall", fmtPct(test.recall));
        addStat(stats, "best mAP50-95", fmtPct((data.best || {}).mAP50_95));
        addStat(stats, "evaluated on", test.evaluated_on || "test");
      } else {
        addStat(stats, "test accuracy", fmtPct(test.accuracy), true);
        addStat(stats, "test loss", fmtLoss(test.loss));
        addStat(stats, "macro precision", fmtPct(test.macro_precision));
        addStat(stats, "macro recall", fmtPct(test.macro_recall));
        addStat(stats, "macro F1", fmtPct(test.macro_f1));
        addStat(stats, "best val acc", fmtPct((data.best || {}).val_acc));
      }
    }

    renderConfusion(data);
    renderPerClass(data);
    renderFacts(data);
  }

  if (showBtn) {
    showBtn.addEventListener("click", function () {
      var section = document.getElementById("results");
      if (!section) return;
      var opening = section.hidden;
      section.hidden = !opening;
      showBtn.textContent = opening ? "Hide results" : "Show results";
      if (opening) section.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  /* -------------------------------------------------- colab snippets */

  var PY_KEYWORDS = {
    import: 1, from: 1, as: 1, def: 1, return: 1, for: 1, in: 1, while: 1,
    if: 1, else: 1, elif: 1, not: 1, and: 1, or: 1, with: 1,
    lambda: 1, pass: 1, break: 1, continue: 1, raise: 1, try: 1, except: 1,
    None: 1, True: 1, False: 1
  };
  var SH_KEYWORDS = { install: 1, uninstall: 1, upgrade: 1 };

  function escapeHtml(value) {
    return value.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  /* Small tokenizer for the Colab snippets: enough for imports, calls,
     strings, numbers and shell commands. It never changes the text, so a
     copy reads the same code that is shown. */
  function highlightCode(source, lang) {
    var python = lang !== "shell";
    var out = "";
    var i = 0;
    var length = source.length;

    function isWord(ch) { return /[A-Za-z0-9_]/.test(ch); }

    while (i < length) {
      var ch = source.charAt(i);

      if (python && ch === "#") {
        var stop = source.indexOf("\n", i);
        if (stop === -1) stop = length;
        out += '<span class="tok-comment">' + escapeHtml(source.slice(i, stop)) + "</span>";
        i = stop;
        continue;
      }

      if (ch === '"' || ch === "'") {
        var j = i + 1;
        while (j < length) {
          var c = source.charAt(j);
          if (c === "\\") { j += 2; continue; }
          if (c === ch) { j += 1; break; }
          if (c === "\n") break;
          j += 1;
        }
        out += '<span class="tok-str">' + escapeHtml(source.slice(i, j)) + "</span>";
        i = j;
        continue;
      }

      if (/[0-9]/.test(ch) && (i === 0 || !isWord(source.charAt(i - 1)))) {
        var k = i;
        while (k < length && /[0-9._]/.test(source.charAt(k))) k += 1;
        out += '<span class="tok-num">' + escapeHtml(source.slice(i, k)) + "</span>";
        i = k;
        continue;
      }

      if (/[A-Za-z_]/.test(ch)) {
        var m = i;
        while (m < length && isWord(source.charAt(m))) m += 1;
        var word = source.slice(i, m);
        var next = source.charAt(m);
        var cls = "";
        if (python) {
          if (PY_KEYWORDS[word]) cls = "tok-kw";
          else if (next === ".") cls = "tok-mod";
          else if (next === "(") cls = "tok-fn";
        } else {
          var line = source.slice(source.lastIndexOf("\n", i - 1) + 1, i);
          if (SH_KEYWORDS[word]) cls = "tok-kw";
          else if (/^\s*!?\s*$/.test(line)) cls = "tok-cmd";
        }
        out += cls
          ? '<span class="' + cls + '">' + escapeHtml(word) + "</span>"
          : escapeHtml(word);
        i = m;
        continue;
      }

      out += escapeHtml(ch);
      i += 1;
    }
    return out;
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise(function (resolve, reject) {
      var area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.top = "-9999px";
      document.body.appendChild(area);
      area.select();
      var ok = false;
      try { ok = document.execCommand("copy"); } catch (error) { ok = false; }
      document.body.removeChild(area);
      if (ok) resolve();
      else reject(new Error("copy failed"));
    });
  }

  function flashCopy(button, state, label) {
    button.dataset.state = state;
    button.textContent = label;
    window.clearTimeout(button.copyTimer);
    button.copyTimer = window.setTimeout(function () {
      delete button.dataset.state;
      button.textContent = "Copy";
    }, 1800);
  }

  function enhanceSnippets() {
    var blocks = root.querySelectorAll(".code-block");
    Array.prototype.forEach.call(blocks, function (block) {
      var codeEl = block.querySelector("pre code");
      if (!codeEl) return;
      var source = codeEl.textContent.replace(/\n+$/, "");
      codeEl.innerHTML = highlightCode(source, block.dataset.lang || "python");
    });

    var buttons = root.querySelectorAll(".code-copy");
    Array.prototype.forEach.call(buttons, function (button) {
      button.addEventListener("click", function () {
        var block = button.closest(".code-block");
        var codeEl = block && block.querySelector("pre code");
        if (!codeEl) return;
        copyText(codeEl.textContent).then(function () {
          flashCopy(button, "copied", "Copied");
        }, function () {
          flashCopy(button, "failed", "Copy failed");
        });
      });
    });
  }

  /* ------------------------------------------------------------- polling */

  function render() {
    renderStatus();
    renderStats();
    renderProgress();
    drawCharts();
    renderGate();
    if (results && !resultsBuilt) {
      renderResults(results);
      resultsBuilt = true;
    }
  }

  function poll() {
    timer = null;
    fetch(stateUrl + "?after=" + after, { cache: "no-store" })
      .then(function (response) {
        if (response.status === 404) {
          var gone = new Error("run unavailable");
          gone.gone = true;
          throw gone;
        }
        if (!response.ok) throw new Error("state " + response.status);
        return response.json();
      })
      .then(function (payload) {
        if (typeof payload.after === "number") after = payload.after;
        if (payload.status) status = payload.status;
        if (payload.state) state = payload.state;
        if (payload.results) results = payload.results;
        renderJob(payload.job);
        appendLog(payload.log);
        render();
        if (status === "queued" || status === "running") {
          timer = setTimeout(poll, 1200);
        }
      })
      .catch(function (error) {
        if (error && error.gone) {
          if (liveEl) {
            liveEl.textContent = "run unavailable";
            liveEl.dataset.state = "failed";
          }
          return;
        }
        if (liveEl) {
          liveEl.textContent = "reconnecting";
          liveEl.dataset.state = "";
        }
        if (status === "queued" || status === "running") {
          timer = setTimeout(poll, 3000);
        }
      });
  }

  var resizeFrame = null;
  window.addEventListener("resize", function () {
    if (resizeFrame) return;
    resizeFrame = window.requestAnimationFrame(function () {
      resizeFrame = null;
      drawCharts();
    });
  });

  ["loss", "acc"].forEach(bindChartHover);

  enhanceSnippets();
  render();
  poll();

  // Evaluation links open the run page with #results; show the panel in place.
  if (window.location.hash === "#results" && showBtn && !showBtn.hidden) {
    showBtn.click();
  }
})();
