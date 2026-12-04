// The update notice (design §13). Every page asks /api/status every few seconds and
// shows one bar: a planned update, the app being away, or a new version running.
// It never reloads the page itself — typed text, filters and scroll stay where they
// are (CLAUDE.md "never lose the user's place"); Reload is the viewer's choice.
(() => {
  const POLL_MS = 3000;
  const bar = document.getElementById("update-notice");
  let pageVersion = null;
  let away = false;
  const waiters = [];

  function show(text, withReload) {
    if (!bar) return;
    bar.replaceChildren(document.createTextNode(text));
    if (withReload) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = t("Reload");
      button.addEventListener("click", () => location.reload());
      bar.append(button);
    }
    bar.hidden = false;
  }

  function hide() {
    if (bar) bar.hidden = true;
  }

  function backAgain() {
    away = false;
    waiters.splice(0).forEach((resolve) => resolve());
  }

  async function tick() {
    let status;
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) throw new Error(`status ${response.status}`);
      status = await response.json();
    } catch (_) {
      away = true;
      show(t("Applying a new version — reconnecting…"), false);
      return;
    }
    if (pageVersion === null) pageVersion = status.version;
    backAgain();
    if (status.version !== pageVersion) {
      show(t("A new version is running. Your work on this page is kept."), true);
    } else if (status.update_at) {
      const seconds = Math.max(0, Math.round((Date.parse(status.update_at) - Date.now()) / 1000));
      show(t("A new version will be applied in about {seconds} s. Your work on this page is kept.", { seconds }), false);
    } else {
      hide();
    }
  }

  // For long work on the page (upload.js): resolves once the app answers again.
  window.ivmsStatus = {
    waitUntilBack() {
      if (!away) return Promise.resolve();
      return new Promise((resolve) => waiters.push(resolve));
    },
    markAway() {
      away = true;
      show(t("Applying a new version — reconnecting…"), false);
    },
  };

  tick();
  setInterval(tick, POLL_MS);
})();
