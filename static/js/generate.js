/* QANN image generation — ask a GAN checkpoint for a grid of new images.
   The page sends only the count and optional seed; sampling runs with the
   checkpoint on the server (or in Colab when the run uses a remote job). */

(function () {
  "use strict";

  var root = document.getElementById("infer");
  if (!root) return;

  var predictUrl = root.dataset.predictUrl;
  var button = document.getElementById("generate-images");
  var countInput = document.getElementById("gen-count");
  var seedInput = document.getElementById("gen-seed");
  var result = document.getElementById("infer-result");
  var grid = document.getElementById("gen-grid");
  var meta = document.getElementById("gen-meta");
  var stateEl = document.getElementById("infer-state");
  var errorEl = document.getElementById("infer-error");
  var busy = false;

  if (!button || !countInput || !result || !grid) return;

  function setState(text) {
    if (stateEl) stateEl.textContent = text;
  }

  function showError(message) {
    if (errorEl) {
      errorEl.textContent = message || "The generator could not sample images.";
      errorEl.hidden = false;
    }
    setState("not generated");
  }

  function readJson(response) {
    return response.text().then(function (text) {
      var body;
      try {
        body = JSON.parse(text);
      } catch (error) {
        body = { ok: false, error: "The server could not generate images." };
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
              throw new Error(body.error || "The generator could not sample images.");
            }
            setState(body.status === "running" ? "sampling in Colab…" : "waiting for Colab…");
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

  function render(body) {
    if (!body.grid) {
      showError("The checkpoint returned no images.");
      return;
    }
    if (errorEl) errorEl.hidden = true;
    result.hidden = false;
    grid.src = body.grid;
    if (meta) {
      meta.textContent = body.count + " images · " + body.width + "×" + body.height +
        " · seed " + body.seed;
    }
    setState("generated " + new Date().toLocaleTimeString([], {
      hour: "2-digit", minute: "2-digit",
    }));
  }

  function generate() {
    if (busy) return;
    busy = true;
    button.disabled = true;
    setState("sampling…");
    if (errorEl) errorEl.hidden = true;

    var payload = { count: parseInt(countInput.value, 10) || 8 };
    var seedText = String(seedInput && seedInput.value || "").trim();
    if (seedText !== "") {
      if (!/^-?\d+$/.test(seedText)) {
        busy = false;
        button.disabled = false;
        showError("Seed must be a whole number.");
        return;
      }
      payload.seed = parseInt(seedText, 10);
    }

    fetch(predictUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
      .then(readJson)
      .then(resolvePending)
      .then(function (body) {
        if (!body.ok) throw new Error(body.error || "The generator could not sample images.");
        render(body);
      })
      .catch(function (error) {
        showError(error && error.message
          ? error.message
          : "Could not reach the server — try again.");
      })
      .then(function () {
        busy = false;
        button.disabled = false;
      });
  }

  button.addEventListener("click", generate);
})();
