/* Theme — one stored choice on <html data-theme>, applied before paint by the
   inline head script. This module only flips that attribute, remembers the
   choice, and keeps the toggle's label naming the mode it switches to. */
(function () {
  "use strict";

  var KEY = "qann-theme";
  var root = document.documentElement;

  function current() {
    return root.getAttribute("data-theme") === "light" ? "light" : "dark";
  }

  function labelFor(theme) {
    return theme === "light" ? "Dark mode" : "Light mode";
  }

  function apply(theme) {
    var target = labelFor(theme);
    root.setAttribute("data-theme", theme);
    var buttons = document.querySelectorAll("[data-theme-toggle]");
    for (var i = 0; i < buttons.length; i += 1) {
      buttons[i].textContent = target;
      buttons[i].setAttribute("aria-label", "Switch to " + target.toLowerCase());
    }
  }

  function remember(theme) {
    try {
      localStorage.setItem(KEY, theme);
    } catch (err) {
      /* Storage can be blocked; the choice then lasts for this page only. */
    }
  }

  document.addEventListener("click", function (event) {
    var node = event.target;
    if (!node || !node.closest) return;
    var button = node.closest("[data-theme-toggle]");
    if (!button) return;
    var next = current() === "light" ? "dark" : "light";
    apply(next);
    remember(next);
  });

  apply(current());
})();
