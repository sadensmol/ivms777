"""The faces layer in the browser (design §13 `/photo/{id}`, §13.1): the real photo page, its
inline scripts and `web/static/photo-faces.js` run under node against a small DOM built from the
page the app serves. The layer's fragment comes from the app too. The tests click, type and
press keys, then read the toggle's `aria-pressed`, the requests the page sent, the navigation
and history calls, and the browser storage."""

import json
import pathlib
import subprocess

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from embedding.fakes import FakeEmbedder
from embedding.store import write_vector
from tests.face_viewer import conn_of, group_with_faces, photo
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.test_web_voices import needs_node
from web.app import create_app

OWNER = 1
PAGE_QUERY = "?ctx=library"
STORAGE_KEY = "ivms777.facesLayer"
FACES_JS = pathlib.Path(__file__).resolve().parent.parent / "web/static/photo-faces.js"
TOGGLE = "#faces-toggle"
NAME_FIELD = "#photo-faces input[name=\"name\"]"
PERSON_SELECT = "#photo-faces select"

HARNESS = r"""
const DATA = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const errors = [];
const note = (e) => errors.push(String((e && e.stack) || e));
process.on('uncaughtException', note);
process.on('unhandledRejection', note);

const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link',
  'meta', 'source', 'track', 'wbr']);
const RAW = new Set(['script', 'style', 'textarea', 'title']);
const ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };
const decode = (s) => s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, c) => {
  if (c[0] === '#') {
    return String.fromCodePoint(c[1] === 'x' || c[1] === 'X' ? parseInt(c.slice(2), 16) : +c.slice(1));
  }
  return ENTITIES[c.toLowerCase()] ?? m;
});
const escText = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const escAttr = (s) => String(s).replace(/&/g, '&amp;').replace(/"/g, '&quot;');

class Target {
  constructor() { this._listeners = []; }
  addEventListener(type, fn, opts) {
    if (!fn) { return; }
    const capture = typeof opts === 'boolean' ? opts : !!(opts && opts.capture);
    this._listeners.push({ type, fn, capture, once: !!(opts && opts.once) });
  }
  removeEventListener(type, fn, opts) {
    const capture = typeof opts === 'boolean' ? opts : !!(opts && opts.capture);
    this._listeners = this._listeners.filter(
      (l) => !(l.type === type && l.fn === fn && l.capture === capture));
  }
  _fire(event, phase) {
    for (const l of [...this._listeners]) {
      if (l.type !== event.type || event._stopNow) { continue; }
      if (phase === 'capture' && !l.capture) { continue; }
      if (phase === 'bubble' && l.capture) { continue; }
      if (l.once) { this.removeEventListener(l.type, l.fn, l.capture); }
      event.currentTarget = this;
      try {
        if (typeof l.fn === 'function') { l.fn.call(this, event); } else { l.fn.handleEvent(event); }
      } catch (e) { note(e); }
    }
    if (phase === 'capture' || event._stopNow) { return; }
    const prop = this['on' + event.type];
    const code = this.getAttribute ? this.getAttribute('on' + event.type) : null;
    try {
      event.currentTarget = this;
      let result;
      if (typeof prop === 'function') { result = prop.call(this, event); }
      else if (code) { result = new Function('event', code).call(this, event); }
      if (result === false) { event.preventDefault(); }
    } catch (e) { note(e); }
  }
  dispatchEvent(event) {
    event.target = this;
    const path = [];
    for (let n = this; n; n = n === document ? win : n.parentNode) { path.push(n); }
    event._path = path;
    for (let i = path.length - 1; i > 0 && !event._stop; i--) { path[i]._fire(event, 'capture'); }
    if (!event._stop) { path[0]._fire(event, 'target'); }
    if (event.bubbles) {
      for (let i = 1; i < path.length && !event._stop; i++) { path[i]._fire(event, 'bubble'); }
    }
    return !event.defaultPrevented;
  }
}

class Ev {
  constructor(type, init = {}) {
    Object.assign(this, init);
    this.type = type;
    this.bubbles = !!init.bubbles;
    this.cancelable = init.cancelable !== false;
    this.defaultPrevented = false;
  }
  preventDefault() { if (this.cancelable) { this.defaultPrevented = true; } }
  stopPropagation() { this._stop = true; }
  stopImmediatePropagation() { this._stop = true; this._stopNow = true; }
  composedPath() { return this._path || []; }
}
class CustomEv extends Ev {}

class TextNode {
  constructor(data) { this.nodeType = 3; this.nodeName = '#text'; this.data = data; this.parentNode = null; }
  get textContent() { return this.data; }
  set textContent(v) { this.data = String(v); }
  get nodeValue() { return this.data; }
  remove() { if (this.parentNode) { this.parentNode.removeChild(this); } }
  cloneNode() { return new TextNode(this.data); }
  _html() { return escText(this.data); }
}

function parseSelectorList(sel) {
  const groups = []; let depth = 0; let cur = '';
  for (const ch of sel) {
    if (ch === '(' || ch === '[') { depth++; } else if (ch === ')' || ch === ']') { depth--; }
    if (ch === ',' && depth === 0) { groups.push(cur); cur = ''; } else { cur += ch; }
  }
  groups.push(cur);
  return groups.map((g) => parseComplex(g.trim()));
}
function parseComplex(sel) {
  const parts = []; let depth = 0; let cur = ''; let comb = null; let quote = null;
  const flush = () => { if (cur) { parts.push({ comb, compound: cur }); cur = ''; comb = null; } };
  for (let i = 0; i < sel.length; i++) {
    const ch = sel[i];
    if (quote) { cur += ch; if (ch === quote) { quote = null; } continue; }
    if (ch === '"' || ch === "'") { quote = ch; cur += ch; continue; }
    if (ch === '(' || ch === '[') { depth++; } else if (ch === ')' || ch === ']') { depth--; }
    if (depth === 0 && /[\s>+~]/.test(ch)) {
      if (cur) { flush(); comb = ' '; }
      if (ch !== ' ' && ch !== '\n' && ch !== '\t') { comb = ch; }
      continue;
    }
    cur += ch;
  }
  flush();
  return parts.map((p) => ({ comb: p.comb, tests: parseCompound(p.compound) }));
}
function parseCompound(s) {
  const tests = []; let rest = s;
  const re = /^(?:(\*|[a-zA-Z][\w-]*)|#([\w-]+)|\.([\w-]+)|\[\s*([\w:-]+)\s*(?:([~|^$*]?=)\s*(?:"([^"]*)"|'([^']*)'|([^\]\s]+)))?\s*\]|:not\(((?:[^()]|\([^()]*\))*)\)|:([\w-]+))/;
  while (rest) {
    const m = rest.match(re);
    if (!m) { throw new Error('unsupported selector: ' + s); }
    rest = rest.slice(m[0].length);
    if (m[1]) { if (m[1] !== '*') { const t = m[1].toUpperCase(); tests.push((el) => el.tagName === t); } }
    else if (m[2]) { tests.push((el) => el.getAttribute('id') === m[2]); }
    else if (m[3]) { tests.push((el) => el.classList.contains(m[3])); }
    else if (m[4]) {
      const name = m[4].toLowerCase(); const op = m[5]; const v = m[6] ?? m[7] ?? m[8];
      tests.push((el) => {
        const a = el.getAttribute(name);
        if (a === null) { return false; }
        if (!op) { return true; }
        if (op === '=') { return a === v; }
        if (op === '~=') { return a.split(/\s+/).includes(v); }
        if (op === '^=') { return a.startsWith(v); }
        if (op === '$=') { return a.endsWith(v); }
        if (op === '*=') { return a.includes(v); }
        return a === v || a.startsWith(v + '-');
      });
    } else if (m[9] !== undefined) {
      const inner = parseSelectorList(m[9]);
      tests.push((el, scope) => !inner.some((c) => matchComplex(el, c, c.length - 1, scope)));
    } else {
      const pseudo = m[10];
      const known = {
        scope: (el, scope) => el === scope,
        checked: (el) => !!el.checked,
        disabled: (el) => el.hasAttribute('disabled'),
        enabled: (el) => !el.hasAttribute('disabled'),
        focus: (el) => document.activeElement === el,
        'first-child': (el) => el.parentNode && el.parentNode.children[0] === el,
        'last-child': (el) => el.parentNode && el.parentNode.children.at(-1) === el,
      };
      if (!known[pseudo]) { throw new Error('unsupported selector: ' + s); }
      tests.push(known[pseudo]);
    }
  }
  return tests;
}
function matchCompound(el, tests, scope) { return tests.every((t) => t(el, scope)); }
function matchComplex(el, parts, i, scope) {
  if (!el || el.nodeType !== 1 || !matchCompound(el, parts[i].tests, scope)) { return false; }
  if (i === 0) { return true; }
  const comb = parts[i].comb;
  const up = (n) => (n.parentNode && n.parentNode.nodeType === 1 ? n.parentNode : null);
  if (comb === '>') { return matchComplex(up(el), parts, i - 1, scope); }
  if (comb === '+') { return matchComplex(el.previousElementSibling, parts, i - 1, scope); }
  if (comb === '~') {
    for (let s = el.previousElementSibling; s; s = s.previousElementSibling) {
      if (matchComplex(s, parts, i - 1, scope)) { return true; }
    }
    return false;
  }
  for (let a = up(el); a; a = up(a)) { if (matchComplex(a, parts, i - 1, scope)) { return true; } }
  return false;
}

class Parent extends Target {
  constructor() { super(); this.childNodes = []; this.parentNode = null; }
  get children() { return this.childNodes.filter((n) => n.nodeType === 1); }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children.at(-1) || null; }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes.at(-1) || null; }
  get childElementCount() { return this.children.length; }
  get textContent() { return this.childNodes.map((n) => n.textContent).join(''); }
  set textContent(v) { this.replaceChildren(); if (v !== '' && v != null) { this.appendChild(new TextNode(String(v))); } }
  _adopt(node) {
    if (typeof node === 'string') { return [new TextNode(node)]; }
    if (node.nodeType === 11) { const kids = [...node.childNodes]; node.childNodes = []; kids.forEach((k) => { k.parentNode = null; }); return kids; }
    if (node.parentNode) { node.parentNode.removeChild(node); }
    return [node];
  }
  insertBefore(node, ref) {
    const nodes = this._adopt(node);
    const at = ref ? this.childNodes.indexOf(ref) : -1;
    this.childNodes.splice(at < 0 ? this.childNodes.length : at, 0, ...nodes);
    nodes.forEach((n) => { n.parentNode = this; });
    return node;
  }
  appendChild(node) { return this.insertBefore(node, null); }
  append(...nodes) { nodes.forEach((n) => this.appendChild(n)); }
  prepend(...nodes) { const first = this.firstChild; nodes.forEach((n) => this.insertBefore(n, first)); }
  removeChild(node) { const i = this.childNodes.indexOf(node); if (i >= 0) { this.childNodes.splice(i, 1); node.parentNode = null; } return node; }
  replaceChild(next, old) { this.insertBefore(next, old); this.removeChild(old); return old; }
  replaceChildren(...nodes) { this.childNodes.forEach((n) => { n.parentNode = null; }); this.childNodes = []; this.append(...nodes); }
  _descendants() {
    const out = [];
    const walk = (n) => { for (const c of n.childNodes) { if (c.nodeType === 1) { out.push(c); walk(c); if (c._content) { walk(c._content); } } } };
    walk(this);
    return out;
  }
  querySelectorAll(sel) {
    const list = parseSelectorList(sel);
    const found = this._descendants().filter((el) => list.some((c) => matchComplex(el, c, c.length - 1, this)));
    found.item = (i) => found[i] || null;
    return found;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  getElementsByTagName(tag) { return this.querySelectorAll(tag); }
  getElementsByClassName(names) { return this.querySelectorAll(names.trim().split(/\s+/).map((c) => '.' + c).join('')); }
  getElementById(id) { return this._descendants().find((el) => el.getAttribute('id') === id) || null; }
  contains(node) { for (let n = node; n; n = n.parentNode) { if (n === this) { return true; } } return false; }
  get innerHTML() { return this.childNodes.map((n) => n._html()).join(''); }
  set innerHTML(html) { const frag = parseFragment(String(html)); this.replaceChildren(frag); }
}

class Fragment extends Parent {
  constructor() { super(); this.nodeType = 11; this.nodeName = '#document-fragment'; }
  cloneNode(deep) { const f = new Fragment(); if (deep) { this.childNodes.forEach((c) => f.appendChild(c.cloneNode(true))); } return f; }
}

const FIELD_TAGS = new Set(['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON']);
class El extends Parent {
  constructor(tag) {
    super();
    this.nodeType = 1;
    this.localName = tag.toLowerCase();
    this.tagName = tag.toUpperCase();
    this.nodeName = this.tagName;
    this._attrs = new Map();
    this.style = makeStyle();
    if (this.localName === 'template') { this._content = new Fragment(); }
  }
  get content() { return this._content; }
  getAttribute(n) { const v = this._attrs.get(String(n).toLowerCase()); return v === undefined ? null : v; }
  setAttribute(n, v) { this._attrs.set(String(n).toLowerCase(), String(v)); }
  removeAttribute(n) { this._attrs.delete(String(n).toLowerCase()); }
  hasAttribute(n) { return this._attrs.has(String(n).toLowerCase()); }
  toggleAttribute(n, force) {
    const want = force === undefined ? !this.hasAttribute(n) : !!force;
    if (want) { this.setAttribute(n, ''); } else { this.removeAttribute(n); }
    return want;
  }
  getAttributeNames() { return [...this._attrs.keys()]; }
  get attributes() { return [...this._attrs].map(([name, value]) => ({ name, value })); }
  get id() { return this.getAttribute('id') || ''; }
  set id(v) { this.setAttribute('id', v); }
  get className() { return this.getAttribute('class') || ''; }
  set className(v) { this.setAttribute('class', v); }
  get classList() {
    const el = this;
    const list = () => (el.getAttribute('class') || '').split(/\s+/).filter(Boolean);
    const write = (a) => el.setAttribute('class', a.join(' '));
    return {
      add: (...c) => write([...new Set([...list(), ...c])]),
      remove: (...c) => write(list().filter((x) => !c.includes(x))),
      contains: (c) => list().includes(c),
      toggle: (c, force) => {
        const has = list().includes(c); const want = force === undefined ? !has : !!force;
        if (want && !has) { write([...list(), c]); }
        if (!want && has) { write(list().filter((x) => x !== c)); }
        return want;
      },
      replace: (a, b) => { const l = list(); const i = l.indexOf(a); if (i < 0) { return false; } l[i] = b; write(l); return true; },
      item: (i) => list()[i] ?? null,
      get length() { return list().length; },
      get value() { return list().join(' '); },
      toString: () => list().join(' '),
      [Symbol.iterator]: () => list()[Symbol.iterator](),
    };
  }
  get dataset() {
    const el = this;
    const attr = (k) => 'data-' + String(k).replace(/[A-Z]/g, (c) => '-' + c.toLowerCase());
    return new Proxy({}, {
      get: (t, k) => (typeof k === 'string' && el.hasAttribute(attr(k)) ? el.getAttribute(attr(k)) : undefined),
      set: (t, k, v) => { el.setAttribute(attr(k), v); return true; },
      has: (t, k) => el.hasAttribute(attr(k)),
      deleteProperty: (t, k) => { el.removeAttribute(attr(k)); return true; },
      ownKeys: () => el.getAttributeNames().filter((n) => n.startsWith('data-'))
        .map((n) => n.slice(5).replace(/-([a-z])/g, (m, c) => c.toUpperCase())),
      getOwnPropertyDescriptor: () => ({ enumerable: true, configurable: true }),
    });
  }
  get hidden() { return this.hasAttribute('hidden'); }
  set hidden(v) { this.toggleAttribute('hidden', !!v); }
  get disabled() { return this.hasAttribute('disabled'); }
  set disabled(v) { this.toggleAttribute('disabled', !!v); }
  get open() { return this.hasAttribute('open'); }
  set open(v) { this.toggleAttribute('open', !!v); }
  get name() { return this.getAttribute('name') || ''; }
  set name(v) { this.setAttribute('name', v); }
  get type() {
    if (this.tagName === 'BUTTON') { return (this.getAttribute('type') || 'submit').toLowerCase(); }
    if (this.tagName === 'SELECT') { return 'select-one'; }
    return (this.getAttribute('type') || 'text').toLowerCase();
  }
  set type(v) { this.setAttribute('type', v); }
  get href() { const h = this.getAttribute('href'); return h === null ? '' : new URL(h, location.href).href; }
  set href(v) { this.setAttribute('href', v); }
  get action() { return new URL(this.getAttribute('action') || location.href, location.href).href; }
  set action(v) { this.setAttribute('action', v); }
  get method() { return (this.getAttribute('method') || 'get').toLowerCase(); }
  set method(v) { this.setAttribute('method', v); }
  get placeholder() { return this.getAttribute('placeholder') || ''; }
  get options() { return this.querySelectorAll('option'); }
  get selectedIndex() { return this.options.findIndex((o) => o.value === this.value); }
  set selectedIndex(i) { const o = this.options[i]; this._value = o ? o.value : ''; }
  get selectedOptions() { return this.options.filter((o) => o.value === this.value); }
  get value() {
    if (this.tagName === 'SELECT') {
      const opts = this.options;
      if (this._value !== undefined && opts.some((o) => o.value === this._value)) { return this._value; }
      const chosen = opts.find((o) => o.hasAttribute('selected')) || opts[0];
      return chosen ? chosen.value : '';
    }
    if (this.tagName === 'OPTION') { const v = this.getAttribute('value'); return v === null ? this.textContent.trim() : v; }
    if (this.tagName === 'TEXTAREA') { return this._value ?? this.textContent; }
    return this._value ?? (this.getAttribute('value') || '');
  }
  set value(v) { this._value = String(v); }
  get defaultValue() { return this.getAttribute('value') || ''; }
  get checked() { return this._checked ?? this.hasAttribute('checked'); }
  set checked(v) { this._checked = !!v; }
  get form() { return this.closest('form'); }
  get elements() {
    const fields = this.querySelectorAll('input, select, textarea, button');
    fields.namedItem = (n) => fields.find((f) => f.getAttribute('name') === n || f.id === n) || null;
    for (const f of fields) { const n = f.getAttribute('name'); if (n && !(n in fields)) { fields[n] = f; } }
    return fields;
  }
  get parentElement() { return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null; }
  get nextElementSibling() { const s = this.parentNode ? this.parentNode.children : []; return s[s.indexOf(this) + 1] || null; }
  get previousElementSibling() { const s = this.parentNode ? this.parentNode.children : []; return s[s.indexOf(this) - 1] || null; }
  get isConnected() { return document.contains(this); }
  get innerText() { return this.textContent; }
  set innerText(v) { this.textContent = v; }
  get innerHTML() { return (this._content || this).childNodes.map((n) => n._html()).join(''); }
  set innerHTML(html) {
    const frag = parseFragment(String(html));
    if (this._content) { this._content.replaceChildren(frag); } else { this.replaceChildren(frag); }
  }
  get outerHTML() { return this._html(); }
  set outerHTML(html) { this.replaceWith(parseFragment(String(html))); }
  _html() {
    const attrs = [...this._attrs].map(([k, v]) => (v === '' ? ` ${k}` : ` ${k}="${escAttr(v)}"`)).join('');
    if (VOID.has(this.localName)) { return `<${this.localName}${attrs}>`; }
    const inner = RAW.has(this.localName) && this.localName !== 'textarea' && this.localName !== 'title'
      ? this.textContent : this.innerHTML;
    return `<${this.localName}${attrs}>${inner}</${this.localName}>`;
  }
  matches(sel) { return parseSelectorList(sel).some((c) => matchComplex(this, c, c.length - 1, this)); }
  closest(sel) { for (let n = this; n && n.nodeType === 1; n = n.parentNode) { if (n.matches(sel)) { return n; } } return null; }
  remove() { if (this.parentNode) { this.parentNode.removeChild(this); } }
  replaceWith(...nodes) {
    const p = this.parentNode; if (!p) { return; }
    nodes.forEach((n) => p.insertBefore(n, this)); p.removeChild(this);
  }
  before(...nodes) { const p = this.parentNode; nodes.forEach((n) => p.insertBefore(n, this)); }
  after(...nodes) { const p = this.parentNode; const next = this.nextSibling; nodes.forEach((n) => p.insertBefore(n, next)); }
  get nextSibling() { const s = this.parentNode ? this.parentNode.childNodes : []; return s[s.indexOf(this) + 1] || null; }
  insertAdjacentHTML(pos, html) { this.insertAdjacentElement(pos, parseFragment(String(html))); }
  insertAdjacentElement(pos, node) {
    const p = pos.toLowerCase();
    if (p === 'beforebegin') { this.before(node); } else if (p === 'afterend') { this.after(node); }
    else if (p === 'afterbegin') { this.prepend(node); } else { this.appendChild(node); }
    return node;
  }
  cloneNode(deep) {
    const c = new El(this.localName);
    this._attrs.forEach((v, k) => c._attrs.set(k, v));
    if (deep) {
      this.childNodes.forEach((n) => c.appendChild(n.cloneNode(true)));
      if (this._content) { c._content = this._content.cloneNode(true); }
    }
    return c;
  }
  focus() {
    const before = document.activeElement;
    if (before === this) { return; }
    document.activeElement = this;
    if (before && before.dispatchEvent) { before.dispatchEvent(new Ev('blur')); before.dispatchEvent(new Ev('focusout', { bubbles: true })); }
    this.dispatchEvent(new Ev('focus'));
    this.dispatchEvent(new Ev('focusin', { bubbles: true }));
  }
  blur() { if (document.activeElement === this) { document.activeElement = document.body; this.dispatchEvent(new Ev('blur')); } }
  select() {}
  setSelectionRange() {}
  scrollIntoView() {}
  getBoundingClientRect() { return { x: 0, y: 0, top: 0, left: 0, right: 0, bottom: 0, width: 0, height: 0 }; }
  get offsetWidth() { return 0; }
  get offsetHeight() { return 0; }
  showModal() { this.setAttribute('open', ''); }
  show() { this.setAttribute('open', ''); }
  close() { this.removeAttribute('open'); }
  reset() { this.querySelectorAll('input, select, textarea').forEach((f) => { f._value = undefined; f._checked = undefined; }); }
  submit() { nav.formSubmits.push(this.action); }
  requestSubmit(submitter) {
    const ok = this.dispatchEvent(new Ev('submit', { bubbles: true, cancelable: true, submitter: submitter || null }));
    if (ok && !htmxSubmit(this)) { nav.formSubmits.push(this.action); }
  }
  click() {
    if (this.disabled && FIELD_TAGS.has(this.tagName)) { return; }
    const ok = this.dispatchEvent(new Ev('click', { bubbles: true, cancelable: true, button: 0 }));
    if (!ok) { return; }
    const link = this.closest('a[href]');
    if (link) { nav.assigned.push(link.href); return; }
    const summary = this.closest('summary');
    if (summary && summary.parentNode && summary.parentNode.tagName === 'DETAILS') {
      summary.parentNode.open = !summary.parentNode.open;
      summary.parentNode.dispatchEvent(new Ev('toggle'));
      return;
    }
    const button = this.closest('button, input[type="submit"]');
    if (button && button.type === 'submit' && button.form) { button.form.requestSubmit(button); }
  }
}

function makeStyle() {
  const style = {};
  Object.defineProperties(style, {
    setProperty: { value: (k, v) => { style[k] = v; } },
    removeProperty: { value: (k) => { delete style[k]; } },
    getPropertyValue: { value: (k) => style[k] ?? '' },
  });
  return style;
}

const TAG_RE = /<([a-zA-Z][\w:-]*)((?:\s+[^\s"'>\/=]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?)*)\s*(\/?)>/y;
const END_RE = /<\/([a-zA-Z][\w:-]*)\s*>/y;
const ATTR_RE = /([^\s"'>\/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
function parseInto(root, html) {
  const stack = [root];
  const top = () => { const t = stack.at(-1); return t._content || t; };
  let i = 0;
  while (i < html.length) {
    const lt = html.indexOf('<', i);
    if (lt < 0) { top().appendChild(new TextNode(decode(html.slice(i)))); break; }
    if (lt > i) { top().appendChild(new TextNode(decode(html.slice(i, lt)))); }
    i = lt;
    if (html.startsWith('<!--', i)) { const e = html.indexOf('-->', i); i = e < 0 ? html.length : e + 3; continue; }
    if (html.startsWith('<!', i)) { const e = html.indexOf('>', i); i = e < 0 ? html.length : e + 1; continue; }
    END_RE.lastIndex = i;
    const end = END_RE.exec(html);
    if (end) {
      const tag = end[1].toLowerCase();
      for (let d = stack.length - 1; d > 0; d--) { if (stack[d].localName === tag) { stack.length = d; break; } }
      i = END_RE.lastIndex;
      continue;
    }
    TAG_RE.lastIndex = i;
    const start = TAG_RE.exec(html);
    if (!start) { top().appendChild(new TextNode('<')); i += 1; continue; }
    i = TAG_RE.lastIndex;
    const el = new El(start[1]);
    for (const a of start[2].matchAll(ATTR_RE)) { el.setAttribute(a[1], decode(a[2] ?? a[3] ?? a[4] ?? '')); }
    top().appendChild(el);
    const tag = el.localName;
    if (RAW.has(tag)) {
      const close = html.toLowerCase().indexOf('</' + tag, i);
      const text = html.slice(i, close < 0 ? html.length : close);
      if (text) { el.appendChild(new TextNode(tag === 'script' || tag === 'style' ? text : decode(text))); }
      i = close < 0 ? html.length : html.indexOf('>', close) + 1;
      continue;
    }
    if (!VOID.has(tag) && !start[3]) { stack.push(el); }
  }
}
function parseFragment(html) { const f = new Fragment(); parseInto(f, html); return f; }

class Doc extends Parent {
  constructor() {
    super();
    this.nodeType = 9;
    this.nodeName = '#document';
    this.readyState = 'loading';
    this.cookie = '';
    this.hidden = false;
    this.visibilityState = 'visible';
    this.currentScript = null;
  }
  get documentElement() { return this.children.find((c) => c.localName === 'html') || null; }
  get head() { return this.querySelector('head'); }
  get body() { return this.querySelector('body'); }
  get location() { return location; }
  get defaultView() { return win; }
  get title() { const t = this.querySelector('title'); return t ? t.textContent : ''; }
  createElement(tag) { return new El(tag); }
  createTextNode(text) { return new TextNode(String(text)); }
  createDocumentFragment() { return new Fragment(); }
  createComment() { return new TextNode(''); }
  importNode(node, deep) { return node.cloneNode(deep); }
  elementFromPoint() { return null; }
}
function makeDocument(html) {
  const d = new Doc();
  parseInto(d, html);
  if (!d.documentElement) {
    const root = new El('html'); const head = new El('head'); const body = new El('body');
    const kids = [...d.childNodes];
    root.append(head, body); d.replaceChildren(root); kids.forEach((k) => body.appendChild(k));
  }
  return d;
}

const nav = { replaced: [], assigned: [], formSubmits: [], backs: 0, gos: [], pushes: [], replaceStates: [], reloads: 0 };
const startHref = 'http://testserver' + DATA.path;
const location = {
  get href() { return startHref; },
  set href(v) { nav.assigned.push(String(v)); },
  assign(v) { nav.assigned.push(String(v)); },
  replace(v) { nav.replaced.push(String(v)); },
  reload() { nav.reloads += 1; },
  get origin() { return new URL(startHref).origin; },
  get protocol() { return 'http:'; },
  get host() { return 'testserver'; },
  get hostname() { return 'testserver'; },
  get port() { return ''; },
  get pathname() { return new URL(startHref).pathname; },
  get search() { return new URL(startHref).search; },
  get hash() { return ''; },
  set hash(v) { nav.assigned.push('#' + v); },
  toString() { return startHref; },
};
const history = {
  length: 2,
  state: null,
  scrollRestoration: 'auto',
  back() { nav.backs += 1; },
  forward() {},
  go(n) { nav.gos.push(n); },
  pushState(state, title, url) { nav.pushes.push(url === undefined ? null : String(url)); this.length += 1; },
  replaceState(state, title, url) { nav.replaceStates.push(url === undefined || url === null ? null : String(url)); },
};

class Store {
  constructor(items) { this._items = new Map(Object.entries(items || {})); }
  get length() { return this._items.size; }
  key(i) { return [...this._items.keys()][i] ?? null; }
  getItem(k) { return this._items.has(String(k)) ? this._items.get(String(k)) : null; }
  setItem(k, v) { this._items.set(String(k), String(v)); }
  removeItem(k) { this._items.delete(String(k)); }
  clear() { this._items.clear(); }
  toJSON() { return Object.fromEntries(this._items); }
}
const store = DATA.storage === null ? null : new Store(DATA.storage);
const refused = () => { const e = new Error('The operation is insecure.'); e.name = 'SecurityError'; throw e; };

const NativeFormData = globalThis.FormData;
class FormDataFromForm extends NativeFormData {
  constructor(form, submitter) {
    super();
    if (!form) { return; }
    for (const f of form.querySelectorAll('input, select, textarea, button')) {
      const n = f.getAttribute('name');
      if (!n || f.disabled) { continue; }
      if (f.tagName === 'BUTTON' || ['submit', 'button', 'reset', 'image'].includes(f.type)) {
        if (f === submitter) { this.append(n, f.value); }
        continue;
      }
      if ((f.type === 'checkbox' || f.type === 'radio') && !f.checked) { continue; }
      if (f.type === 'file') { continue; }
      this.append(n, f.value);
    }
  }
}

const requests = [];
async function fakeFetch(input, init = {}) {
  const raw = typeof input === 'string' ? input : (input && input.url) || String(input);
  const url = new URL(raw, startHref);
  const method = String(init.method || (input && input.method) || 'GET').toUpperCase();
  let fields = null;
  const body = init.body;
  if (body instanceof NativeFormData || body instanceof URLSearchParams) { fields = [...body].map(([k, v]) => [k, String(v)]); }
  else if (typeof body === 'string') {
    try { fields = Object.entries(JSON.parse(body)).map(([k, v]) => [k, String(v)]); }
    catch { fields = [...new URLSearchParams(body)]; }
  }
  requests.push({ method, path: url.pathname, fields });
  const html = { 'content-type': 'text/html; charset=utf-8' };
  if (method === 'GET' && Object.hasOwn(DATA.fragments, url.pathname)) {
    return new Response(DATA.fragments[url.pathname], { status: 200, headers: html });
  }
  const naming = url.pathname.match(/^(\/photo\/\d+\/faces)\/\d+\/(assign|person)$/);
  if (method === 'POST' && naming && Object.hasOwn(DATA.fragments, naming[1])) {
    return new Response(DATA.fragments[naming[1]], { status: 200, headers: html });
  }
  return new Response('{"detail":"Not Found"}', { status: 404, headers: { 'content-type': 'application/json' } });
}

function swap(target, html, how) {
  const mode = (how || 'innerHTML').split(/\s+/)[0];
  const frag = parseFragment(html);
  const added = frag.children;
  if (mode === 'outerHTML') { target.replaceWith(frag); }
  else if (mode === 'beforeend') { target.appendChild(frag); }
  else if (mode === 'afterbegin') { target.prepend(frag); }
  else { target.replaceChildren(frag); }
  return added;
}
function htmxTarget(el) {
  const sel = el.getAttribute('hx-target');
  if (!sel || sel === 'this') { return el; }
  if (sel.startsWith('closest ')) { return el.closest(sel.slice(8)); }
  return document.querySelector(sel);
}
async function htmxRequest(el, method, url, values) {
  const init = { method };
  if (values) { init.body = values; }
  const response = await fakeFetch(url, init);
  if (!response.ok) { return; }
  const target = htmxTarget(el);
  const added = swap(target, await response.text(), el.getAttribute('hx-swap'));
  for (const node of added) { runScripts(node); htmxProcess(node); }
  (target.isConnected ? target : document.body).dispatchEvent(new CustomEv('htmx:afterSwap', { bubbles: true }));
}
function htmxProcess(root) {
  const all = [root, ...root.querySelectorAll('[hx-get]')];
  for (const el of all) {
    if (!el.getAttribute || !el.getAttribute('hx-get')) { continue; }
    if (!/\bload\b/.test(el.getAttribute('hx-trigger') || '')) { continue; }
    htmxRequest(el, 'GET', el.getAttribute('hx-get'));
  }
}
function htmxSubmit(form) {
  const url = form.getAttribute('hx-post');
  if (!url) { return false; }
  htmxRequest(form, 'POST', url, new FormDataFromForm(form));
  return true;
}

function runScripts(root) {
  const scripts = root.tagName === 'SCRIPT' ? [root] : root.querySelectorAll('script');
  for (const s of scripts) {
    const src = s.getAttribute('src');
    let code = null;
    if (src === null) { code = s.textContent; }
    else if (new URL(src, startHref).pathname === '/static/photo-faces.js') { code = DATA.facesJs; }
    // The UI-language lookup the page loads before its scripts (design §13.2).
    else if (new URL(src, startHref).pathname === '/static/i18n.js') { code = DATA.i18nJs; }
    if (code === null) { continue; }
    document.currentScript = s;
    try { (0, eval)(code); } catch (e) { note(e); }
    document.currentScript = null;
  }
}

const win = new Target();
const document = makeDocument(DATA.page);
document.activeElement = document.body;
const anyEl = (tag) => ({ [Symbol.hasInstance]: (o) => o instanceof El && (!tag || o.tagName === tag) });
const globals = {
  window: globalThis, self: globalThis, document, location, history,
  sessionStorage: new Store({}),
  fetch: fakeFetch,
  FormData: FormDataFromForm,
  Event: Ev, CustomEvent: CustomEv, KeyboardEvent: Ev, MouseEvent: Ev, SubmitEvent: Ev, FocusEvent: Ev, InputEvent: Ev,
  Node: { ELEMENT_NODE: 1, TEXT_NODE: 3, DOCUMENT_FRAGMENT_NODE: 11, [Symbol.hasInstance]: (o) => o instanceof El || o instanceof TextNode || o instanceof Parent },
  Element: anyEl(), HTMLElement: anyEl(),
  HTMLInputElement: anyEl('INPUT'), HTMLSelectElement: anyEl('SELECT'), HTMLTextAreaElement: anyEl('TEXTAREA'),
  HTMLButtonElement: anyEl('BUTTON'), HTMLFormElement: anyEl('FORM'), HTMLAnchorElement: anyEl('A'),
  HTMLImageElement: anyEl('IMG'), HTMLDetailsElement: anyEl('DETAILS'), HTMLTemplateElement: anyEl('TEMPLATE'),
  HTMLDialogElement: anyEl('DIALOG'),
  DOMParser: class { parseFromString(html) { return makeDocument(String(html)); } },
  MutationObserver: class { observe() {} disconnect() {} takeRecords() { return []; } },
  ResizeObserver: class { observe() {} unobserve() {} disconnect() {} },
  IntersectionObserver: class { observe() {} unobserve() {} disconnect() {} },
  CSS: { escape: (s) => String(s).replace(/[^\w-]/g, (c) => '\\' + c) },
  requestAnimationFrame: (cb) => setTimeout(() => cb(Date.now()), 0),
  cancelAnimationFrame: (id) => clearTimeout(id),
  matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} }),
  getComputedStyle: (el) => el.style,
  scrollTo() {}, scrollBy() {}, scrollX: 0, scrollY: 0, pageXOffset: 0, pageYOffset: 0,
  innerWidth: 1280, innerHeight: 800, devicePixelRatio: 1,
  alert() {}, confirm: () => true, prompt: () => null,
  addEventListener: win.addEventListener.bind(win),
  removeEventListener: win.removeEventListener.bind(win),
  dispatchEvent: win.dispatchEvent.bind(win),
  htmx: {
    process: (el) => htmxProcess(el),
    ajax: (method, url, spec) => {
      const target = typeof spec === 'string' ? document.querySelector(spec) : (spec && spec.target) || spec;
      const holder = { getAttribute: (n) => (n === 'hx-swap' ? (spec && spec.swap) || null : null) };
      return fakeFetch(url, { method }).then(async (r) => { if (r.ok) { swap(typeof target === 'string' ? document.querySelector(target) : target, await r.text(), holder.getAttribute('hx-swap')); } });
    },
  },
};
for (const [k, v] of Object.entries(globals)) {
  Object.defineProperty(globalThis, k, { value: v, writable: true, configurable: true });
}
Object.defineProperty(globalThis, 'localStorage', {
  configurable: true,
  get: () => (store === null ? refused() : store),
});

const settle = async () => {
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 20; j++) { await new Promise((r) => setImmediate(r)); }
    await new Promise((r) => setTimeout(r, 2));
  }
};
const textOf = (el) => (el.textContent || el.value || '').replace(/\s+/g, ' ').trim();
function byText(text) {
  const root = document.getElementById('photo-faces') || document.body;
  const clickable = root.querySelectorAll('button, a, summary, label, input[type="submit"], [role="button"]');
  const exact = clickable.filter((el) => textOf(el) === text);
  if (exact.length) { return exact[0]; }
  const loose = clickable.filter((el) => textOf(el).includes(text));
  loose.sort((a, b) => textOf(a).length - textOf(b).length);
  return loose[0] || null;
}

(async () => {
  runScripts(document);
  document.readyState = 'interactive';
  document.dispatchEvent(new Ev('DOMContentLoaded', { bubbles: true, cancelable: false }));
  document.readyState = 'complete';
  htmxProcess(document.body);
  win.dispatchEvent(new Ev('load', { cancelable: false }));
  win.dispatchEvent(new Ev('pageshow', { cancelable: false, persisted: false }));
  await settle();
  const startLength = history.length;
  const missing = [];
  const snapshots = [];
  for (const step of DATA.steps) {
    const [kind, arg, value] = step;
    let el = null;
    if (kind === 'state') {
      const toggle = document.querySelector('#faces-toggle');
      snapshots.push(toggle ? toggle.getAttribute('aria-pressed') : null);
      continue;
    }
    if (kind === 'nav') { snapshots.push({ backs: nav.backs, assigned: nav.assigned.length, replaced: nav.replaced.length }); continue; }
    if (kind === 'key') {
      el = arg ? document.querySelector(arg) : document.activeElement || document.body;
      if (!el) { missing.push(step); continue; }
      el.dispatchEvent(new Ev('keydown', { key: value, bubbles: true, cancelable: true }));
      await settle();
      continue;
    }
    el = kind === 'clickText' ? byText(arg) : document.querySelector(arg);
    if (!el) { missing.push(step); continue; }
    if (kind === 'click' || kind === 'clickText') { el.focus(); el.click(); }
    else if (kind === 'focus') { el.focus(); }
    else if (kind === 'fill') {
      el.focus();
      el.value = value;
      el.dispatchEvent(new Ev('input', { bubbles: true }));
      el.dispatchEvent(new Ev('change', { bubbles: true }));
    }
    await settle();
  }
  console.log(JSON.stringify({
    snapshots, missing, requests, nav, errors,
    historyLength: history.length, startLength,
    storage: store === null ? null : store.toJSON(),
  }));
})();
"""


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3, 4):
        add_photo(conn, photo_id=pid, content_hash=f"h{pid}", thumb_key=f"{pid}.jpg",
                  caption="x", shot_at=f"2025-07-1{pid}T10:00:00")
    replace_memories(conn, OWNER, [Memory("Beach day", "By the water.", [1, 2, 3], "sig")])
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def scene(client) -> dict[str, int]:
    """Photos 2 and 3 each hold one unknown face of one group; the owner has the person Ann."""
    conn = client.app.state.context.conn
    group = add_face_group(conn)
    return {
        "ann": add_person(conn, name="Ann"),
        "face2": add_face(conn, photo_id=2, group_id=group, vector=(1.0, 0.0)),
        "face3": add_face(conn, photo_id=3, group_id=group, vector=(1.0, 0.0)),
    }


def _run(client, photo: int, steps: list, *, storage: dict[str, str] | None) -> dict:
    """Open `/photo/{photo}?ctx=library` in the node DOM; `storage` None = storage refused."""
    path = f"/photo/{photo}{PAGE_QUERY}"
    page = client.get(path)
    assert page.status_code == 200
    fragments = {f"/photo/{pid}/faces": client.get(f"/photo/{pid}/faces").text for pid in (2, 3)}
    data = {
        "path": path, "page": page.text, "fragments": fragments,
        "facesJs": FACES_JS.read_text(encoding="utf-8"),
        "i18nJs": (FACES_JS.parent / "i18n.js").read_text(encoding="utf-8"),
        "storage": storage, "steps": steps,
    }
    done = subprocess.run(["node", "-e", HARNESS], input=json.dumps(data),
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def _assert_stayed(out: dict) -> None:
    nav = out["nav"]
    assert nav["pushes"] == []
    assert nav["replaced"] == []
    assert nav["assigned"] == []
    assert nav["formSubmits"] == []
    assert nav["backs"] == 0 and nav["gos"] == [] and nav["reloads"] == 0
    assert all(url is None or url.endswith(f"{PAGE_QUERY}") for url in nav["replaceStates"])
    assert out["historyLength"] == out["startLength"]


def _posts(out: dict) -> list[dict]:
    return [r for r in out["requests"] if r["method"] == "POST"]


# Show/hide every box; the choice is kept in the browser.

@needs_node
def test_the_layer_is_shown_by_default_and_the_toggle_hides_and_shows_it(client, scene):
    out = _run(client, 2, [["state"], ["click", TOGGLE], ["state"], ["click", TOGGLE],
                           ["state"]], storage={})

    assert out["missing"] == []
    assert out["snapshots"] == ["true", "false", "true"]
    assert out["errors"] == []


@needs_node
def test_the_hidden_choice_applies_to_the_next_photo_opened(client, scene):
    first = _run(client, 2, [["click", TOGGLE], ["state"]], storage={})
    assert first["missing"] == []
    assert first["snapshots"] == ["false"]
    assert STORAGE_KEY in first["storage"]

    reopened = _run(client, 3, [["state"]], storage=first["storage"])

    assert reopened["snapshots"] == ["false"]


@needs_node
def test_a_browser_that_refuses_storage_still_shows_and_hides_the_boxes(client, scene):
    out = _run(client, 2, [["state"], ["click", TOGGLE], ["state"], ["click", TOGGLE],
                           ["state"]], storage=None)

    assert out["missing"] == []
    assert out["snapshots"] == ["true", "false", "true"]
    assert out["errors"] == []


# No history entry; the form is a level of the leaf for Esc and the arrow keys.

@needs_node
def test_showing_hiding_and_attaching_push_no_history(client, scene):
    out = _run(client, 2, [
        ["click", TOGGLE], ["click", TOGGLE], ["clickText", "Add to person"],
        ["fill", PERSON_SELECT, str(scene["ann"])], ["clickText", "Attach"],
    ], storage={})

    assert out["missing"] == []
    assert [(p["path"], dict(p["fields"] or [])) for p in _posts(out)] == [
        (f"/photo/2/faces/{scene['face2']}/assign", {"person_id": str(scene["ann"])})]
    _assert_stayed(out)
    assert out["errors"] == []


@needs_node
def test_create_posts_in_place_and_pushes_no_history(client, scene):
    out = _run(client, 2, [
        ["clickText", "Add to person"], ["fill", NAME_FIELD, "Grandma"], ["clickText", "Create"],
    ], storage={})

    assert out["missing"] == []
    posts = _posts(out)
    assert [p["path"] for p in posts] == [f"/photo/2/faces/{scene['face2']}/person"]
    assert dict(posts[0]["fields"] or []).get("name") == "Grandma"
    _assert_stayed(out)
    assert out["errors"] == []


@needs_node
def test_the_arrow_keys_do_not_page_while_a_form_field_has_focus(client, scene):
    out = _run(client, 2, [
        ["clickText", "Add to person"], ["focus", NAME_FIELD],
        ["key", NAME_FIELD, "ArrowLeft"], ["key", NAME_FIELD, "ArrowRight"],
        ["focus", PERSON_SELECT],
        ["key", PERSON_SELECT, "ArrowLeft"], ["key", PERSON_SELECT, "ArrowRight"],
    ], storage={})

    assert out["missing"] == []
    _assert_stayed(out)


@needs_node
def test_esc_closes_the_open_form_first_and_then_the_photo(client, scene):
    out = _run(client, 2, [
        ["clickText", "Add to person"], ["key", None, "Escape"], ["nav"],
        ["key", None, "Escape"], ["nav"],
    ], storage={})

    assert out["missing"] == []
    after_form, after_photo = out["snapshots"]
    assert after_form == {"backs": 0, "assigned": 0, "replaced": 0}
    assert after_photo == {"backs": 1, "assigned": 0, "replaced": 0}



def _run_leaf(client, path: str, steps: list) -> dict:
    """Open any photo leaf `path` in the node DOM and run `steps` with no faces layer form."""
    page = client.get(path)
    assert page.status_code == 200
    photo_id = int(path.split("?", 1)[0].rsplit("/", 1)[1])
    data = {
        "path": path, "page": page.text,
        "fragments": {f"/photo/{photo_id}/faces": client.get(f"/photo/{photo_id}/faces").text},
        "facesJs": FACES_JS.read_text(encoding="utf-8"),
        "i18nJs": (FACES_JS.parent / "i18n.js").read_text(encoding="utf-8"),
        "storage": {}, "steps": steps,
    }
    done = subprocess.run(["node", "-e", HARNESS], input=json.dumps(data),
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


@needs_node
class TestPhotoLeafKeys:
    """The photo leaf's keys keep history at [grid, leaf] (§13.1): the arrows replace the
    entry with the neighbour in the same layer, and Esc goes up one level."""

    @pytest.mark.parametrize(("key", "target"), [
        pytest.param("ArrowLeft", "/photo/3?ctx=library", id="left-newer"),
        pytest.param("ArrowRight", "/photo/1?ctx=library", id="right-older"),
    ])
    def test_an_arrow_replaces_the_leaf_with_its_neighbour_in_the_layer(self, client, key,
                                                                         target):
        out = _run_leaf(client, "/photo/2?ctx=library", [["key", None, key], ["nav"]])

        assert out["missing"] == []
        assert out["nav"]["replaced"] == [target]
        assert out["nav"]["pushes"] == [] and out["nav"]["assigned"] == []
        assert out["nav"]["backs"] == 0

    def test_esc_on_a_grid_leaf_goes_back_to_the_grid(self, client):
        out = _run_leaf(client, "/photo/2?ctx=library", [["key", None, "Escape"], ["nav"]])

        assert out["snapshots"] == [{"backs": 1, "assigned": 0, "replaced": 0}]
        assert out["nav"]["pushes"] == []

    def test_an_arrow_at_the_end_of_the_layer_stays(self, client):
        out = _run_leaf(client, "/photo/4?ctx=library", [["key", None, "ArrowLeft"], ["nav"]])

        assert out["snapshots"] == [{"backs": 0, "assigned": 0, "replaced": 0}]

    def test_esc_on_a_similar_leaf_replaces_it_with_the_origin_photo(self, client):
        vector = FakeEmbedder().embed_texts(["a"])[0]
        for photo_id in (2, 3):
            write_vector(client.app.state.context.conn, photo_id, vector)

        out = _run_leaf(client, "/photo/3?ctx=similar:2", [["key", None, "Escape"], ["nav"]])

        assert out["nav"]["replaced"] == ["/photo/2?ctx=library"]
        assert out["nav"]["backs"] == 0 and out["nav"]["pushes"] == []

STATIC = pathlib.Path(__file__).resolve().parents[1] / "web" / "static"
PAGE_SCRIPTS = ("face-viewer.js", "people.js", "faces.js")
VIEWER = "#face-viewer"
START = ".face-viewer-start"
NEXT = "#face-viewer .face-viewer-next"
PREV = "#face-viewer .face-viewer-prev"
VIEWER_PERSON_SELECT = "#face-viewer-person"
RELEASE = "#face-viewer .face-viewer-release button"
DELETE = "#face-viewer .face-viewer-delete button"
ATTACH = "#face-viewer .face-viewer-link button"
_VIEWER_SNAPSHOT = r"""
    if (kind === 'viewer') {
      const v = document.getElementById('face-viewer');
      const text = (sel) => { const n = v && v.querySelector(sel); return n ? n.textContent : null; };
      const attr = (sel, name) => { const n = v && v.querySelector(sel); return n ? (n[name] ?? n.getAttribute(name)) : null; };
      const error = v && v.querySelector('.face-viewer-error');
      snapshots.push(v ? {
        open: v.hasAttribute('open'),
        face: v.getAttribute('data-face-id'),
        position: text('.face-viewer-position'),
        crop: attr('.face-viewer-crop', 'src'),
        photo: attr('.face-viewer-photo', 'src'),
        prevDisabled: v.querySelector('.face-viewer-prev') ? v.querySelector('.face-viewer-prev').hasAttribute('disabled') : null,
        nextDisabled: v.querySelector('.face-viewer-next') ? v.querySelector('.face-viewer-next').hasAttribute('disabled') : null,
        actions: v.querySelectorAll('.js-face-viewer-form').map((f) => f.getAttribute('action')),
        error: error && !error.hasAttribute('hidden') ? error.textContent : null,
      } : null);
      continue;
    }
    if (kind === 'nav') {"""
_SCRIPT_BY_PATH = r"""
    else if (Object.hasOwn(DATA.scripts, new URL(src, startHref).pathname)) {
      code = DATA.scripts[new URL(src, startHref).pathname];
    }"""
_REPLY_FROM_APP = r"""  requests.push({ method, path: url.pathname, fields });
  const queued = DATA.responses[method + ' ' + url.pathname];
  if (queued && queued.length) {
    const r = queued.length > 1 ? queued.shift() : queued[0];
    const body = r.status === 204 ? null : r.body;
    return new Response(body, { status: r.status, headers: { 'content-type': r.type } });
  }"""
_ESC_CLOSES_A_MODAL = r"""      const keyEvent = new Ev('keydown', { key: value, bubbles: true, cancelable: true });
      el.dispatchEvent(keyEvent);
      const modal = document.querySelector('dialog[open]');
      if (value === 'Escape' && !keyEvent.defaultPrevented && modal) {
        modal.dispatchEvent(new Ev('cancel'));
        modal.close();
        modal.dispatchEvent(new Ev('close'));
      }"""
_PATCHES = (
    (
        (
            "else if (new URL(src, startHref).pathname === '/static/photo-faces.js')"
            " { code = DATA.facesJs; }"
        ),
        _SCRIPT_BY_PATH.strip(),
    ),
    ("const requests = [];", "const requests = [];\nconst confirms = [];"),
    ("  runScripts(document);", "  document.referrer = DATA.referrer || '';\n  runScripts(document);"),
    ("  requests.push({ method, path: url.pathname, fields });", _REPLY_FROM_APP),
    ("confirm: () => true,", "confirm: (q) => { confirms.push(String(q)); return true; },"),
    (
        "      el.dispatchEvent(new Ev('keydown', { key: value, bubbles: true, cancelable: true }));",
        _ESC_CLOSES_A_MODAL,
    ),
    ("    if (kind === 'nav') {", _VIEWER_SNAPSHOT),
    (
        "snapshots, missing, requests, nav, errors,",
        "snapshots, missing, requests, nav, errors, confirms,",
    ),
)


def _harness() -> str:
    """The photo faces harness, made to load the People scripts, answer with the app's
    replies, record confirm questions, close a modal dialog on an unhandled Esc like a
    browser, and snapshot the face viewer."""
    harness = HARNESS
    for old, new in _PATCHES:
        assert harness.count(old) == 1, f"the photo faces harness changed: {old!r}"
        harness = harness.replace(old, new)
    return harness


VIEWER_HARNESS = _harness()


def _reply(response) -> dict:
    return {
        "status": response.status_code,
        "body": response.text,
        "type": response.headers.get("content-type", "text/plain"),
    }


def _run_viewer(path: str, page: str, steps: list, responses: dict | None = None, *,
                referrer: str = "") -> dict:
    """Open `page`, served at `path` and reached from `referrer`, in the node DOM and take
    `steps`."""
    data = {
        "path": path,
        "referrer": referrer,
        "page": page,
        "fragments": {},
        "storage": {},
        "steps": steps,
        "responses": responses or {},
        "scripts": {
            f"/static/{name}": (STATIC / name).read_text(encoding="utf-8") for name in PAGE_SCRIPTS
        },
        "i18nJs": (STATIC / "i18n.js").read_text(encoding="utf-8"),
    }
    done = subprocess.run(
        ["node", "-e", VIEWER_HARNESS],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def _page(client, path: str) -> str:
    response = client.get(path)
    assert response.status_code == 200
    return response.text


def _act(client, path: str, action: str, fields: dict | None = None) -> tuple[str, dict]:
    """Take `action` (a face POST path) through the app; the page before, and the replies the
    page will get: the action's own and the page's after it."""
    before = _page(client, path)
    post = client.post(action, data=fields or {})
    after = client.get(path)
    return before, {f"POST {action}": [_reply(post)], f"GET {path}": [_reply(after)]}


def _opener(face: int) -> str:
    return f'.face-viewer-open[data-face-id="{face}"]'


def _shows(state: dict, face: int, photo_id: int, position: str) -> bool:
    return (state["open"], state["face"], state["position"], state["crop"], state["photo"]) == (
        True,
        str(face),
        position,
        f"/faces/crop/{face}",
        f"/thumb/{photo_id}",
    )


def _stayed(out: dict) -> bool:
    nav = out["nav"]
    return (
        nav["pushes"],
        nav["replaceStates"],
        nav["replaced"],
        nav["assigned"],
        nav["formSubmits"],
        nav["backs"],
    ) == ([], [], [], [], [], 0)


def _viewer_posts(out: dict) -> list[tuple[str, dict]]:
    return [(r["path"], dict(r["fields"] or [])) for r in out["requests"] if r["method"] == "POST"]


def _group_of(client, face: int) -> int:
    return conn_of(client).execute("SELECT group_id FROM faces WHERE id = ?", (face,)).fetchone()[0]


class TestFaceViewerScript:
    """The shared face viewer in the browser (design §13, §13.1)."""

    @pytest.fixture
    def ann(self, client) -> dict:
        """Ann's faces: two in her first group, one in her second, each on its own photo; the
    owner also has Bob."""
        conn = conn_of(client)
        person = add_person(conn, name="Ann")
        bob = add_person(conn, name="Bob")
        photos = [photo(client) for _ in range(3)]
        _, first = group_with_faces(client, photos[:2], person_id=person)
        _, second = group_with_faces(client, photos[2:], person_id=person)
        return {"path": f"/people/{person}", "bob": bob, "faces": [*first, *second], "photos": photos}

    @needs_node
    def test_a_crop_opens_the_viewer_at_its_face_with_its_place(self, client, ann):
        faces, photos = ann["faces"], ann["photos"]

        out = _run_viewer(ann["path"], _page(client, ann["path"]), [["click", _opener(faces[1])], ["viewer"]])

        assert out["missing"] == []
        [state] = out["snapshots"]
        assert _shows(state, faces[1], photos[1], "2 / 3")
        assert all(action.startswith(f"/faces/face/{faces[1]}/") for action in state["actions"])
        assert _stayed(out)
        assert out["errors"] == []

    @needs_node
    def test_go_through_faces_steps_with_buttons_and_keys_and_stops_at_both_ends(self, client, ann):
        faces, photos = ann["faces"], ann["photos"]

        out = _run_viewer(
            ann["path"],
            _page(client, ann["path"]),
            [
                ["click", START],
                ["viewer"],
                ["click", PREV],
                ["viewer"],
                ["click", NEXT],
                ["key", None, "ArrowRight"],
                ["viewer"],
                ["click", NEXT],
                ["key", None, "ArrowRight"],
                ["viewer"],
                ["key", None, "ArrowLeft"],
                ["viewer"],
            ],
        )

        assert out["missing"] == []
        first, still_first, last, still_last, back = out["snapshots"]
        assert _shows(first, faces[0], photos[0], "1 / 3") and first["prevDisabled"]
        assert _shows(still_first, faces[0], photos[0], "1 / 3")
        assert _shows(last, faces[2], photos[2], "3 / 3") and last["nextDisabled"]
        assert _shows(still_last, faces[2], photos[2], "3 / 3")
        assert _shows(back, faces[1], photos[1], "2 / 3")
        assert _stayed(out)
        assert out["errors"] == []

    @needs_node
    def test_the_face_group_viewer_steps_through_the_groups_faces(self, client):
        photos = [photo(client) for _ in range(3)]
        group, faces = group_with_faces(client, photos)
        path = f"/faces/{group}"

        out = _run_viewer(
            path,
            _page(client, path),
            [
                ["click", _opener(faces[1])],
                ["viewer"],
                ["key", None, "ArrowRight"],
                ["viewer"],
            ],
        )

        assert out["missing"] == []
        opened, stepped = out["snapshots"]
        assert _shows(opened, faces[1], photos[1], "2 / 3")
        assert _shows(stepped, faces[2], photos[2], "3 / 3")
        assert _stayed(out)
        assert out["errors"] == []

    @needs_node
    @pytest.mark.parametrize("page", ["person", "group"])
    def test_esc_closes_the_viewer_first_and_then_the_page(self, client, ann, page):
        path = ann["path"] if page == "person" else f"/faces/{_group_of(client, ann['faces'][0])}"

        out = _run_viewer(
            path,
            _page(client, path),
            [
                ["click", _opener(ann["faces"][0])],
                ["key", None, "Escape"],
                ["viewer"],
                ["nav"],
                ["key", None, "Escape"],
                ["nav"],
            ],
        )

        assert out["missing"] == []
        closed, after_viewer, after_page = out["snapshots"]
        assert closed["open"] is False
        assert after_viewer == {"backs": 0, "assigned": 0, "replaced": 0}
        assert after_page == {"backs": 0, "assigned": 0, "replaced": 1}
        assert [url.removeprefix("http://testserver") for url in out["nav"]["replaced"]] == ["/people"]

    @needs_node
    @pytest.mark.parametrize(("referrer", "backs", "replaced"), [
        pytest.param("http://testserver/people", 1, [], id="from-the-grid"),
        pytest.param("", 0, ["/people"], id="deep-link"),
        pytest.param("http://elsewhere.test/people", 0, ["/people"], id="foreign-referrer"),
    ])
    def test_esc_on_the_group_page_goes_up_to_people_and_never_pushes(self, client, ann,
                                                                     referrer, backs, replaced):
        path = f"/faces/{_group_of(client, ann['faces'][0])}"

        out = _run_viewer(path, _page(client, path), [["key", None, "Escape"], ["nav"]],
                          referrer=referrer)

        assert out["nav"]["backs"] == backs
        assert [url.removeprefix("http://testserver") for url in out["nav"]["replaced"]] == replaced
        assert out["nav"]["pushes"] == [] and out["nav"]["assigned"] == []

    @needs_node
    def test_the_arrow_keys_do_not_step_while_the_person_select_has_focus(self, client, ann):
        out = _run_viewer(
            ann["path"],
            _page(client, ann["path"]),
            [
                ["click", _opener(ann["faces"][1])],
                ["focus", VIEWER_PERSON_SELECT],
                ["key", VIEWER_PERSON_SELECT, "ArrowLeft"],
                ["key", VIEWER_PERSON_SELECT, "ArrowRight"],
                ["viewer"],
            ],
        )

        assert out["missing"] == []
        [state] = out["snapshots"]
        assert _shows(state, ann["faces"][1], ann["photos"][1], "2 / 3")
        assert _stayed(out)

    @needs_node
    def test_not_this_person_in_the_viewer_posts_the_face_shown_and_moves_on(self, client, ann):
        faces, photos = ann["faces"], ann["photos"]
        before, replies = _act(client, ann["path"], f"/faces/face/{faces[0]}/release")

        out = _run_viewer(
            ann["path"], before, [["click", _opener(faces[0])], ["click", RELEASE], ["viewer"]], replies
        )

        assert out["missing"] == []
        assert [path for path, _ in _viewer_posts(out)] == [f"/faces/face/{faces[0]}/release"]
        [state] = out["snapshots"]
        assert _shows(state, faces[1], photos[1], "1 / 2")
        assert _stayed(out)
        assert out["errors"] == []

    @needs_node
    def test_delete_in_the_viewer_asks_then_refreshes_and_shows_the_face_now_at_that_place(self, client, ann):
        faces, photos = ann["faces"], ann["photos"]
        before, replies = _act(client, ann["path"], f"/faces/face/{faces[1]}/delete")

        out = _run_viewer(
            ann["path"], before, [["click", _opener(faces[1])], ["click", DELETE], ["viewer"]], replies
        )

        assert out["missing"] == []
        assert len(out["confirms"]) == 1
        assert [path for path, _ in _viewer_posts(out)] == [f"/faces/face/{faces[1]}/delete"]
        [state] = out["snapshots"]
        assert _shows(state, faces[2], photos[2], "2 / 2")
        assert all(action.startswith(f"/faces/face/{faces[2]}/") for action in state["actions"])
        assert _stayed(out)
        assert out["errors"] == []

    @needs_node
    def test_a_link_that_keeps_the_face_listed_keeps_the_viewer_on_it(self, client):
        bob = add_person(conn_of(client), name="Bob")
        lone_photo = photo(client)
        group, (lone,) = group_with_faces(client, [lone_photo], pinned=True)
        path = f"/faces/{group}"
        before, replies = _act(client, path, f"/faces/face/{lone}/link", {"person_id": str(bob)})

        out = _run_viewer(
            path,
            before,
            [
                ["click", _opener(lone)],
                ["fill", VIEWER_PERSON_SELECT, str(bob)],
                ["click", ATTACH],
                ["viewer"],
            ],
            replies,
        )

        assert out["missing"] == []
        assert _viewer_posts(out) == [(f"/faces/face/{lone}/link", {"person_id": str(bob)})]
        [state] = out["snapshots"]
        assert _shows(state, lone, lone_photo, "1 / 1")
        assert _stayed(out)
        assert out["errors"] == []

    @needs_node
    def test_deleting_the_only_face_of_the_person_closes_the_viewer_and_stays_on_the_page(self, client):
        person = add_person(conn_of(client), name="Ann")
        _, (only,) = group_with_faces(client, [photo(client)], person_id=person)
        path = f"/people/{person}"
        before, replies = _act(client, path, f"/faces/face/{only}/delete")

        out = _run_viewer(path, before, [["click", _opener(only)], ["click", DELETE], ["viewer"]], replies)

        assert out["missing"] == []
        assert [p for p, _ in _viewer_posts(out)] == [f"/faces/face/{only}/delete"]
        [state] = out["snapshots"]
        assert state["open"] is False
        assert _stayed(out)
        assert out["errors"] == []

    @needs_node
    def test_deleting_the_last_face_of_a_group_closes_the_group_page_up_to_people(self, client):
        group, (only,) = group_with_faces(client, [photo(client)], pinned=True)
        path = f"/faces/{group}"
        before, replies = _act(client, path, f"/faces/face/{only}/delete")

        out = _run_viewer(path, before, [["click", _opener(only)], ["click", DELETE], ["viewer"]], replies)

        assert out["missing"] == []
        assert replies[f"GET {path}"][0]["status"] == 404
        [state] = out["snapshots"]
        assert state["open"] is False
        assert out["nav"]["pushes"] == [] and out["nav"]["replaceStates"] == []
        assert [url.removeprefix("http://testserver") for url in out["nav"]["replaced"]] == ["/people"]
        assert out["errors"] == []

    @needs_node
    def test_a_refused_action_shows_its_reason_in_the_viewer_error_line(self, client, ann):
        faces, photos = ann["faces"], ann["photos"]
        before = _page(client, ann["path"])
        conn_of(client).execute("DELETE FROM people WHERE id = ?", (ann["bob"],))
        refused = client.post(f"/faces/face/{faces[0]}/link", data={"person_id": str(ann["bob"])})
        replies = {f"POST /faces/face/{faces[0]}/link": [_reply(refused)]}

        out = _run_viewer(
            ann["path"],
            before,
            [
                ["click", _opener(faces[0])],
                ["fill", VIEWER_PERSON_SELECT, str(ann["bob"])],
                ["click", ATTACH],
                ["viewer"],
            ],
            replies,
        )

        assert out["missing"] == []
        assert refused.status_code == 404
        [state] = out["snapshots"]
        assert state["error"] == refused.json()["detail"]
        assert _shows(state, faces[0], photos[0], "1 / 3")
        assert [r for r in out["requests"] if r["method"] == "GET"] == []
        assert _stayed(out)
        assert out["errors"] == []

    @pytest.fixture
    def client(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        with TestClient(create_app(settings)) as test_client:
            yield test_client
