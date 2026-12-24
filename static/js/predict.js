/* QANN inference — send one image or piece of text to a run's checkpoint and
   rank the classes. The checkpoint is the authority on preprocessing: the image
   page sends the original bytes, and the text page sends the raw string.
   Everything is scored server-side. */

(function () {
  "use strict";

  var root = document.getElementById("infer");
  if (!root) return;

  var predictUrl = root.dataset.predictUrl;
  var sampleUrl = root.dataset.sampleUrl;
  var mode = root.dataset.mode || "image";
  var isText = mode === "text";

  var empty = document.getElementById("infer-empty");
  var result = document.getElementById("infer-result");
  var stateEl = document.getElementById("infer-state");
  var classEl = document.getElementById("infer-class");
  var confidenceEl = document.getElementById("infer-confidence");
  var probList = document.getElementById("prob-list");
  var errorEl = document.getElementById("infer-error");
  var truthEl = document.getElementById("infer-truth");

  var trueLabel = null;
  var busy = false;

  function fmtPct(value) {
    if (typeof value !== "number" || !isFinite(value)) return "—";
    var pct = value * 100;
    if (pct > 0 && pct < 0.1) return "<0.1%";
    return pct.toFixed(1) + "%";
  }

  function setState(text) {
    if (stateEl) stateEl.textContent = text;
  }

  function clearTruth() {
    trueLabel = null;
    if (truthEl) {
      truthEl.hidden = true;
      truthEl.textContent = "";
      truthEl.dataset.state = "";
    }
  }

  function showError(message) {
    if (errorEl) {
      errorEl.textContent = message || (isText
        ? "The text could not be scored."
        : "The image could not be scored.");
      errorEl.hidden = false;
    }
    if (result) result.hidden = true;
    if (empty) empty.hidden = false;
    setState(isText ? "not scored" : "not scored");
  }

  function readJson(response) {
    return response.text().then(function (text) {
      var body;
      try {
        body = JSON.parse(text);
      } catch (error) {
        body = {
          ok: false,
          error: response.status === 413
            ? "That input is too large."
            : (isText ? "The server could not score that text."
                      : "The server could not score that image."),
        };
      }
      return body;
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
              throw new Error(body.error || "The predictor could not score that input.");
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

  function renderRow(entry, top) {
    var row = document.createElement("li");
    row.className = "prob-row" + (top ? " is-top" : "");

    var label = document.createElement("span");
    label.className = "prob-label";
    label.textContent = entry.label;
    label.title = entry.label;

    var value = document.createElement("span");
    value.className = "prob-value";
    value.textContent = fmtPct(entry.probability);

    var track = document.createElement("span");
    track.className = "prob-track";
    var bar = document.createElement("span");
    bar.className = "prob-bar";
    bar.style.width = Math.max(0.5, Math.min(100, entry.probability * 100)) + "%";
    track.appendChild(bar);

    row.appendChild(label);
    row.appendChild(value);
    row.appendChild(track);
    return row;
  }

  function render(scored) {
    if (!scored.prediction) {
      showError("The checkpoint returned no prediction.");
      return;
    }
    if (errorEl) errorEl.hidden = true;
    if (empty) empty.hidden = true;
    result.hidden = false;

    classEl.textContent = scored.prediction.label;
    confidenceEl.textContent = fmtPct(scored.prediction.probability);

    probList.innerHTML = "";
    (scored.top || []).forEach(function (entry, index) {
      probList.appendChild(renderRow(entry, index === 0));
    });

    if (trueLabel && truthEl) {
      var hit = trueLabel === scored.prediction.label;
      truthEl.hidden = false;
      truthEl.textContent = "true class “" + trueLabel + "” · " +
        (hit ? "correct" : "missed");
      truthEl.dataset.state = hit ? "hit" : "miss";
    }

    setState("scored " + new Date().toLocaleTimeString([], {
      hour: "2-digit", minute: "2-digit",
    }));
  }

  /* --------------------------------------------------------------- text */

  if (isText) {
    var textInput = document.getElementById("infer-text");
    var scoreBtn = document.getElementById("score-text");
    var textSampleBtn = document.getElementById("sample-text");
    if (!textInput || !scoreBtn || !result) return;

    var setTextBusy = function (on) {
      busy = on;
      scoreBtn.disabled = on;
      textInput.disabled = on;
      if (textSampleBtn) textSampleBtn.disabled = on;
    };

    var scoreText = function (value) {
      var text = String(value || "").trim();
      if (!text) {
        showError("Enter some text to classify.");
        return;
      }
      setTextBusy(true);
      setState("scoring…");
      if (errorEl) errorEl.hidden = true;

      fetch(predictUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text }),
      })
        .then(readJson)
        .then(resolvePending)
        .then(function (body) {
          if (!body.ok) throw new Error(body.error || "The checkpoint could not score the text.");
          render(body);
        })
        .catch(function (error) {
          showError(error && error.message
            ? error.message
            : "Could not reach the server — try again.");
        })
        .then(function () {
          setTextBusy(false);
        });
    };

    scoreBtn.addEventListener("click", function () {
      if (!busy) scoreText(textInput.value);
    });
    textInput.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        if (!busy) scoreText(textInput.value);
      }
    });
    textInput.addEventListener("input", clearTruth);

    if (textSampleBtn) {
      textSampleBtn.addEventListener("click", function () {
        if (busy) return;
        setTextBusy(true);
        setState("fetching a test example…");
        if (errorEl) errorEl.hidden = true;
        clearTruth();

        fetch(sampleUrl, { cache: "no-store" })
          .then(readJson)
          .then(function (body) {
            if (!body.ok) throw new Error(body.error || "No test example is available.");
            textInput.value = body.text || "";
            trueLabel = body.label;
            if (truthEl) {
              truthEl.textContent = (body.name || "sample") + " · true class “" +
                body.label + "”";
              truthEl.dataset.state = "";
              truthEl.hidden = false;
            }
            setTextBusy(false);
            scoreText(textInput.value);
          })
          .catch(function (error) {
            setTextBusy(false);
            showError(error && error.message
              ? error.message
              : "Could not fetch a test example.");
          });
      });
    }
    return;
  }

  /* -------------------------------------------------------------- image */

  var dropzone = document.getElementById("dropzone");
  var fileInput = document.getElementById("infer-file");
  var preview = document.getElementById("infer-preview");
  var prompt = document.getElementById("dropzone-prompt");
  var sampleBtn = document.getElementById("sample-image");

  if (!dropzone || !fileInput || !preview || !result) return;

  var previewUrl = null;

  function setBusy(on) {
    busy = on;
    dropzone.classList.toggle("is-busy", on);
    if (sampleBtn) sampleBtn.disabled = on;
  }

  function showPreview(source) {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    if (typeof source === "string") {
      preview.src = source;
    } else {
      previewUrl = URL.createObjectURL(source);
      preview.src = previewUrl;
    }
    preview.hidden = false;
    if (prompt) prompt.hidden = true;
    dropzone.classList.add("has-image");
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
        showError(error && error.message
          ? error.message
          : "Could not reach the server — try the image again.");
      })
      .then(function () {
        setBusy(false);
      });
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
    clearTruth();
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
      clearTruth();

      fetch(sampleUrl, { cache: "no-store" })
        .then(readJson)
        .then(function (body) {
          if (!body.ok) throw new Error(body.error || "No test image is available.");
          showPreview(body.data_url);
          trueLabel = body.label;
          if (truthEl) {
            truthEl.textContent = "test image “" + (body.name || "sample") +
              "” · true class “" + body.label + "”";
            truthEl.dataset.state = "";
            truthEl.hidden = false;
          }
          return fetch(body.data_url).then(function (response) {
            return response.blob();
          });
        })
        .then(function (blob) {
          setBusy(false);
          score(blob, "sample");
        })
        .catch(function (error) {
          setBusy(false);
          showError(error && error.message
            ? error.message
            : "Could not fetch a test image.");
        });
    });
  }
})();
