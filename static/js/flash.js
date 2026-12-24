/* QANN flash messages — dismiss after they have had time to be read.
   Success clears after 6s, errors after 10s. Hovering or focusing a message
   pauses its timer; reduced-motion users get an immediate, quiet removal. */

(function () {
  "use strict";

  var LIFETIME = { success: 6000, error: 10000 };
  var DEFAULT_LIFETIME = 7000;
  var REMOVE_DELAY = 320;
  var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function dismiss(note) {
    if (note.dataset.dismissing === "1") return;
    note.dataset.dismissing = "1";
    note.classList.add("flash-dismissing");

    function remove() {
      if (note.parentNode) note.parentNode.removeChild(note);
    }

    if (reduced) {
      remove();
    } else {
      window.setTimeout(remove, REMOVE_DELAY);
    }
  }

  function arm(note) {
    var lifetime = note.classList.contains("flash-error") ? LIFETIME.error
      : note.classList.contains("flash-success") ? LIFETIME.success
      : DEFAULT_LIFETIME;
    var remaining = lifetime;
    var startedAt = 0;
    var timer = null;

    function start() {
      if (timer !== null || note.dataset.dismissing === "1") return;
      startedAt = Date.now();
      timer = window.setTimeout(function () {
        timer = null;
        dismiss(note);
      }, remaining);
    }

    function pause() {
      if (timer === null) return;
      window.clearTimeout(timer);
      timer = null;
      remaining = Math.max(0, remaining - (Date.now() - startedAt));
      if (remaining === 0) dismiss(note);
    }

    note.addEventListener("mouseenter", pause);
    note.addEventListener("mouseleave", start);
    note.addEventListener("focusin", pause);
    note.addEventListener("focusout", function (event) {
      if (!note.contains(event.relatedTarget)) start();
    });

    start();
  }

  document.querySelectorAll(".flash").forEach(function (note) {
    // The studio's inline validation line reuses .flash but is not a page alert.
    if (note.hidden || note.id === "save-error") return;
    arm(note);
  });
})();
