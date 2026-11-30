// The page scripts' lookup of the UI language (design §13.2).
//
// The page carries its Russian catalog as JSON in <script id="i18n-catalog">; an
// English page carries `{}`. The English text is the key, so with no catalog — an
// English page, or a script run outside a page — every lookup returns its own text.
// `t(text, { name: … , context: "…" })` fills `{name}`; `tn(one, other, count, …)`
// picks the plural form of `count` and fills `{count}`.
(() => {
  const SEPARATOR = "\u0004";
  // Through globalThis, not the bare names: a script that declares its own `document`
  // or `window` later (a test harness) must not make this file throw.
  const page = globalThis.document;
  const win = globalThis.window;
  let catalog = {};
  try {
    const node = page ? page.getElementById("i18n-catalog") : null;
    if (node) { catalog = JSON.parse(node.textContent) || {}; }
  } catch (error) {
    catalog = {};
  }

  const keyOf = (text, context) => (context ? `${context}${SEPARATOR}${text}` : text);
  const fill = (text, params) => text.replace(/\{(\w+)\}/g, (whole, name) =>
    (params && Object.prototype.hasOwnProperty.call(params, name) ? String(params[name]) : whole));

  function russianForm(count) {
    const tens = count % 100;
    const ones = count % 10;
    if (ones === 1 && tens !== 11) { return 0; }
    if (ones >= 2 && ones <= 4 && !(tens >= 12 && tens <= 14)) { return 1; }
    return 2;
  }

  function translate(text, params = {}) {
    const found = catalog[keyOf(text, params.context)];
    return fill(typeof found === "string" ? found : text, params);
  }

  function translatePlural(one, other, count, params = {}) {
    const found = catalog[keyOf(one, params.context)];
    const form = Array.isArray(found) ? found[russianForm(count)] : (count === 1 ? one : other);
    return fill(form, { ...params, count });
  }

  globalThis.t = translate;
  globalThis.tn = translatePlural;

  // Work the page must not lose to a language reload (an upload): `pageWork.begin(name)`
  // when it starts, `pageWork.end(name)` when it ends. While any runs, the page stays
  // as it is, in its own language (design §13.2).
  const work = new Set();
  globalThis.pageWork = { begin: (name) => work.add(name), end: (name) => work.delete(name) };

  // A page the browser brings back without asking the server — the bfcache on Back,
  // or htmx's own history cache — still shows the language it was made in. When the
  // owner chose another one meanwhile, reload it at the same URL (design §13.2).
  async function reloadWhenStale() {
    try {
      const response = await fetch("/settings/language", { cache: "no-store" });
      const { language } = await response.json();
      if (language && language !== page.documentElement.lang && !work.size) { location.reload(); }
    } catch (error) {
      // The next htmx request corrects the page instead (StalePageLanguage).
    }
  }

  if (win && typeof win.addEventListener === "function" && page && page.documentElement) {
    win.addEventListener("pageshow", (event) => { if (event.persisted) { reloadWhenStale(); } });
    page.addEventListener("htmx:historyRestore", reloadWhenStale);
    // A nav click from a page another tab moved to a new language: the server marks the
    // answer, and the URL clicked is loaded in full, so no part of the page keeps the
    // old language. Only a nav click is marked; a poll never moves the page.
    page.addEventListener("htmx:beforeSwap", (event) => {
      const { xhr, pathInfo } = event.detail || {};
      if (!xhr || !xhr.getResponseHeader("X-UI-Language-Stale") || work.size) { return; }
      event.detail.shouldSwap = false;
      location.assign(pathInfo.requestPath);
    });
  }
})();
