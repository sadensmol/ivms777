// The page scripts' lookup of the UI language (design §13.2).
//
// The page carries its Russian catalog as JSON in <script id="i18n-catalog">; an
// English page carries `{}`. The English text is the key, so with no catalog — an
// English page, or a script run outside a page — every lookup returns its own text.
// `t(text, { name: … , context: "…" })` fills `{name}`; `tn(one, other, count, …)`
// picks the plural form of `count` and fills `{count}`.
(() => {
  const SEPARATOR = "\u0004";
  let catalog = {};
  try {
    const node = typeof document === "undefined" ? null : document.getElementById("i18n-catalog");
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
})();
