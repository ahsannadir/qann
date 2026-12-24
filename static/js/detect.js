/* QANN detection inference — draw returned boxes over the uploaded image.

   Boxes arrive in original-image pixels; the canvas uses the image's natural
   size and CSS scales the pair together, so no coordinate math is needed here. */

(function () {
  "use strict";

  var root = document.getElementById("infer");
  if (!root) return;

  var predictUrl = root.dataset.predictUrl;
  var sampleUrl = root.dataset.sampleUrl;

  var dropzone = document.getElementById("dropzone");
  var fileInput = document.getElementById("infer-file");
  var preview = document.getElementById("infer-preview");
  var frame = document.getElementById("detect-frame");
  var canvas = document.getElementById("detect-canvas");
  var prompt = document.getElementById("dropzone-prompt");
  var empty = document.getElementById("infer-empty");
  var result = document.getElementById("infer-result");
  var stateEl = document.getElementById("infer-state");
  var countEl = document.getElementById("detect-count");
  var summaryEl = document.getElementById("detect-summary");
  var listEl = document.getElementById("detect-list");
  var errorEl = document.getElementById("infer-error");
  var truthEl = document.getElementById("infer-truth");
  var sampleBtn = document.getElementById("sample-image");

  if (!dropzone || !fileInput || !preview || !canvas) return;

  var previewUrl = null;
  var busy = false;
  var groundTruth = null;
  var normalizedTruth = null;

  function setState(text) {
    if (stateEl) stateEl.textContent = text;
  }

  function setBusy(on) {
    busy = on;
    dropzone.classList.toggle("is-busy", on);
    if (sampleBtn) sampleBtn.disabled = on;
  }

  function colorFor(index) {
    var hue = (index * 67) % 360;
    return "hsl(" + hue + ", 78%, 58%)";
  }

  function clearCanvas() {
    var ctx = canvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function sizeCanvas() {
    var width = preview.naturalWidth || 0;
    var height = preview.naturalHeight || 0;
    if (!width || !height) return false;
    canvas.width = width;
    canvas.height = height;
    return true;
  }

  function drawBoxes(boxes, dashed) {
    if (!sizeCanvas()) return;
    var ctx = canvas.getContext("2d");
    if (!ctx) return;
    var line = Math.max(2, Math.round(canvas.width / 420));
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.lineWidth = line;
    ctx.font = Math.max(12, Math.round(canvas.width / 52)) + "px ui-monospace, monospace";
    ctx.textBaseline = "top";

    (boxes || []).forEach(function (box, position) {
      var color = colorFor(box.class_id != null ? box.class_id : position);
      ctx.strokeStyle = color;
      ctx.setLineDash(dashed ? [line * 2, line * 2] : []);
      ctx.strokeRect(box.x1, box.y1, Math.max(1, box.x2 - box.x1), Math.max(1, box.y2 - box.y1));
      ctx.setLineDash([]);

      var label = box.label + (box.confidence != null
        ? " " + (box.confidence * 100).toFixed(0) + "%" : "");
      var padding = line * 2;
      var textWidth = ctx.measureText(label).width;
      var textHeight = parseInt(ctx.font, 10) || 14;
      var top = Math.max(0, box.y1 - textHeight - padding);
      ctx.fillStyle = color;
      ctx.fillRect(box.x1, top, textWidth + padding * 2, textHeight + padding);
      ctx.fillStyle = "#08090b";
      ctx.fillText(label, box.x1 + padding, top + padding / 2);
    });
  }

  function showError(message) {
    if (errorEl) {
      errorEl.textContent = message || "The image could not be scored.";
      errorEl.hidden = false;
    }
    if (result) result.hidden = true;
    if (empty) empty.hidden = false;
    setState("not scored");
  }

  function readJson(response) {
    return response.text().then(function (text) {
      try {
        return JSON.parse(text);
      } catch (error) {
        return {
          ok: false,
          error: response.status === 413
            ? "That upload is too large."
            : "The server could not score that image.",
        };
      }
    });
  }

  function waitForResult(statusUrl) {
    var deadline = Date.now() + 5 * 60 * 1000;
    return new Promise(function (resolve, reject) {
      function poll() {
        if (Date.now() > deadline) {
          reject(new Error("Colab did not answer in time — check that the qann.serve cell is still running."));
          return;
        }
        fetch(statusUrl, { cache: "no-store" })
          .then(readJson)
          .then(function (body) {
            if (!body.ok) throw new Error(body.error || "The inference request failed.");
            if (body.status === "done") { resolve(body.result); return; }
            if (body.status === "failed") {
              throw new Error(body.error || "The predictor could not score that image.");
            }
            setState(body.status === "running" ? "scoring in Colab…" : "waiting for Colab…");
            setTimeout(poll, 1000);
          })
          .catch(reject);
      }
      poll();
    });
  }

  function resolvePending(body) {
    if (body && body.ok && body.pending && body.status_url) {
      return waitForResult(body.status_url);
    }
    return body;
  }

  function truthInPixels() {
    var width = preview.naturalWidth || 0;
    var height = preview.naturalHeight || 0;
    if (!normalizedTruth || !width || !height) return null;
    return normalizedTruth.map(function (box) {
      return {
        x1: (box.cx - box.w / 2) * width,
        y1: (box.cy - box.h / 2) * height,
        x2: (box.cx + box.w / 2) * width,
        y2: (box.cy + box.h / 2) * height,
        label: box.label,
        class_id: 0,
      };
    });
  }

  function showPreview(source) {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    preview.onload = function () {
      if (normalizedTruth) drawBoxes(truthInPixels(), true);
      else if (groundTruth) drawBoxes(groundTruth, true);
      else clearCanvas();
    };
    if (typeof source === "string") {
      preview.src = source;
    } else {
      previewUrl = URL.createObjectURL(source);
      preview.src = previewUrl;
    }
    if (frame) frame.hidden = false;
    if (prompt) prompt.hidden = true;
    dropzone.classList.add("has-image");
  }

  function renderRow(box) {
    var row = document.createElement("li");
    row.className = "detect-row";

    var swatch = document.createElement("span");
    swatch.className = "detect-swatch";
    swatch.style.background = colorFor(box.class_id);

    var name = document.createElement("span");
    name.className = "detect-name";
    name.textContent = box.label;

    var confidence = document.createElement("span");
    confidence.className = "detect-confidence";
    confidence.textContent = (box.confidence * 100).toFixed(1) + "%";

    var coords = document.createElement("span");
    coords.className = "detect-coords";
    coords.textContent = [box.x1, box.y1, box.x2, box.y2]
      .map(function (value) { return Math.round(value); }).join(", ");

    row.appendChild(swatch);
    row.appendChild(name);
    row.appendChild(confidence);
    row.appendChild(coords);
    return row;
  }

  function render(scored) {
    if (errorEl) errorEl.hidden = true;
    if (empty) empty.hidden = true;
    if (result) result.hidden = false;
    groundTruth = null;

    var boxes = scored.boxes || [];
    normalizedTruth = null;
    drawBoxes(boxes, false);
    if (countEl) countEl.textContent = String(boxes.length);
    if (summaryEl) {
      summaryEl.textContent = boxes.length
        ? "highest confidence " + (boxes[0].confidence * 100).toFixed(1) + "%"
        : "nothing above the confidence floor";
    }
    if (listEl) {
      listEl.innerHTML = "";
      boxes.forEach(function (box) { listEl.appendChild(renderRow(box)); });
    }
    setState("scored " + new Date().toLocaleTimeString([], {
      hour: "2-digit", minute: "2-digit",
    }));
  }

  function score(blob, filename) {
    var form = new FormData();
    form.append("image", blob, filename || "image");

    setBusy(true);
    setState("scoring…");
    if (errorEl) errorEl.hidden = true;

    fetch(predictUrl, { method: "POST", body: form })
      .then(readJson)
      .then(resolvePending)
      .then(function (body) {
        if (!body.ok) throw new Error(body.error || "The checkpoint could not score the image.");
        render(body);
      })
      .catch(function (error) {
        showError(error && error.message ? error.message : "Could not reach the server.");
      })
      .then(function () { setBusy(false); });
  }

  function acceptFile(file) {
    if (!file || busy) return;
    if (!file.type || file.type.indexOf("image/") !== 0) {
      showError("Choose an image file — PNG, JPG, WebP or BMP.");
      return;
    }
    if (file.size > 16 * 1024 * 1024) {
      showError("That image is larger than 16 MB — resize it first.");
      return;
    }
    groundTruth = null;
    normalizedTruth = null;
    if (truthEl) truthEl.hidden = true;
    showPreview(file);
    score(file, file.name);
  }

  fileInput.addEventListener("change", function () {
    var file = fileInput.files && fileInput.files[0];
    fileInput.value = "";
    acceptFile(file);
  });

  ["dragenter", "dragover"].forEach(function (name) {
    dropzone.addEventListener(name, function (event) {
      event.preventDefault();
      if (!busy) dropzone.classList.add("is-dragging");
    });
  });

  ["dragleave", "dragend", "drop"].forEach(function (name) {
    dropzone.addEventListener(name, function (event) {
      event.preventDefault();
      dropzone.classList.remove("is-dragging");
    });
  });

  dropzone.addEventListener("drop", function (event) {
    if (busy) return;
    var files = event.dataTransfer && event.dataTransfer.files;
    if (files && files.length) acceptFile(files[0]);
  });

  if (sampleBtn) {
    sampleBtn.addEventListener("click", function () {
      if (busy) return;
      setBusy(true);
      setState("fetching a test image…");
      if (errorEl) errorEl.hidden = true;
      groundTruth = null;

      fetch(sampleUrl, { cache: "no-store" })
        .then(readJson)
        .then(function (body) {
          if (!body.ok) throw new Error(body.error || "No test image is available.");
          groundTruth = null;
          normalizedTruth = body.ground_truth || [];
          showPreview(body.data_url);
          if (truthEl) {
            truthEl.textContent = "test image “" + (body.name || "sample") + "” · " +
              body.label + " in the label file";
            truthEl.hidden = false;
          }
          return fetch(body.data_url).then(function (response) { return response.blob(); });
        })
        .then(function (blob) {
          setBusy(false);
          score(blob, "sample");
        })
        .catch(function (error) {
          setBusy(false);
          showError(error && error.message ? error.message : "Could not fetch a test image.");
        });
    });
  }

})();
