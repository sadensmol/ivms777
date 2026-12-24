// Drives the three steps in spec section 3.2b: hash locally, ask what is new,
// send only that.

const CONCURRENCY = 4;

// Every still-image format worth ingesting, including phone and camera RAW.
// The server opens what it can and rejects the rest, so this list only has to
// keep obvious non-photos out of the upload.
const IMAGE_PATTERN =
  /\.(jpe?g|jpe|jfif|png|gif|bmp|webp|tiff?|heic|heif|hif|avif|jxl|dng|cr2|cr3|nef|nrw|arw|sr2|srf|raf|orf|rw2|pef|raw|3fr|erf|kdc|mos|mrw|x3f|gpr)$/i;
// The camera clip containers the library takes (design §3.2b). Other video
// formats stay out of the upload.
const CLIP_PATTERN = /\.(mp4|mov|m4v)$/i;

const picker = document.getElementById('picker');
const startButton = document.getElementById('start');
const clearButton = document.getElementById('clear');
const status = document.getElementById('status');
const bar = document.getElementById('bar');
const failures = document.getElementById('upload-failures');

// Accumulates across picks so several folders upload as one batch. Keyed by
// relative path so re-picking the same folder does not queue it twice.
const selectedByPath = new Map();

function selectedEntries() {
  return Array.from(selectedByPath.values());
}

function say(text) {
  status.textContent = text;
}

function setProgress(done, total) {
  bar.max = total || 1;
  bar.value = done;
}

function noteFailure(relPath, message) {
  const item = document.createElement('li');
  item.textContent = `${relPath} — ${message}`;
  failures.appendChild(item);
}

function isClip(name) {
  return CLIP_PATTERN.test(name);
}

function isMedia(name) {
  return IMAGE_PATTERN.test(name) || isClip(name);
}

picker.addEventListener('change', () => {
  let photos = 0;
  let added = 0;
  for (const file of picker.files) {
    if (!isMedia(file.name)) continue;
    photos += 1;
    const relPath = file.webkitRelativePath || file.name;
    if (selectedByPath.has(relPath)) continue;
    selectedByPath.set(relPath, { file, relPath });
    added += 1;
  }
  // Reset the input so picking the very same folder again still fires 'change'.
  picker.value = '';
  const total = selectedByPath.size;
  if (photos === 0) {
    say(t('no photos found in the chosen folder or its subfolders — {count} photos selected',
      { count: total }));
  } else if (added === 0) {
    say(t('{count} photos selected (folder already added) — pick more folders or start',
      { count: total }));
  } else {
    say(t('{count} photos selected — pick more folders or start', { count: total }));
  }
  startButton.disabled = total === 0;
  clearButton.disabled = total === 0;
});

clearButton.addEventListener('click', () => {
  selectedByPath.clear();
  failures.replaceChildren();
  setProgress(0, 1);
  say(t('selection cleared'));
  startButton.disabled = true;
  clearButton.disabled = true;
});

function hashAll(entries) {
  return new Promise((resolve) => {
    // Use the mtime-versioned URL the template supplies, so a rebuilt worker is
    // never served stale from cache (the hardcoded URL bypassed static_v).
    const workerSrc =
      document.querySelector('.upload-shell')?.dataset.hashWorker ||
      '/static/hash-worker.js';
    const worker = new Worker(workerSrc);
    const hashes = new Array(entries.length).fill(null);
    let done = 0;
    worker.onmessage = (event) => {
      const message = event.data;
      if (message.type === 'hashed') {
        hashes[message.index] = message.hash;
      } else if (message.type === 'error') {
        noteFailure(entries[message.index].relPath, message.message);
      } else if (message.type === 'done') {
        worker.terminate();
        resolve(hashes);
        return;
      }
      done += 1;
      setProgress(done, entries.length);
      say(t('hashing {done} / {total}', { done, total: entries.length }));
    };
    worker.postMessage({ files: entries });
  });
}

// The answers a proxy gives while the app restarts: not the file's fault.
const AWAY_STATUSES = new Set([502, 503, 504]);
// How often one request waits for the app to come back before it fails as it is.
const MAX_OUTAGES = 5;

// Whether the app answers its status call now: a failed request then was not an outage.
async function appAnswers() {
  try {
    return (await fetch('/api/status', { cache: 'no-store' })).ok;
  } catch (_) {
    return false;
  }
}

// A request that the app could not answer — a restart or a redeploy (§13) — waits
// until the app is back and goes again, so an upload survives an update. Only a real
// outage waits: while the app answers its status call, the request is sent once more
// (a restart that ended meanwhile), then fails as it is — a file the browser cannot
// send (it changed or went away after it was picked) or an error a proxy keeps
// answering never loops and never shows the update notice. A refusal (any other
// status) is returned as it is.
async function fetchThroughRestarts(url, options) {
  let outages = 0;
  let sentAgain = false;
  for (;;) {
    let response = null;
    try {
      response = await fetch(url, options());
    } catch (_) {
      response = null;
    }
    if (response !== null && !AWAY_STATUSES.has(response.status)) return response;
    const fail = () => {
      if (response !== null) return response;
      throw new Error(`${url}: no answer`);
    };
    if (!window.ivmsStatus) return fail();
    if (await appAnswers()) {
      if (sentAgain) return fail();
      sentAgain = true;
      continue;
    }
    if (outages >= MAX_OUTAGES) return fail();
    outages += 1;
    say(t('the app is applying a new version — the upload continues when it is back'));
    window.ivmsStatus.markAway();
    await window.ivmsStatus.waitUntilBack();
  }
}

async function postJSON(url, body) {
  const response = await fetchThroughRestarts(url, () => ({
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }));
  if (!response.ok) throw new Error(`${url} returned ${response.status}`);
  return response.json();
}

async function sendOne(uploadId, entry, hash) {
  let response;
  try {
    response = await fetchThroughRestarts('/api/upload/file', () => {
      const form = new FormData();
      form.append('upload_id', uploadId);
      form.append('rel_path', entry.relPath);
      form.append('content_hash', hash);
      form.append('file', entry.file, entry.file.name);
      return { method: 'POST', body: form };
    });
  } catch (_) {
    // The browser could not send this file: it fails alone, the upload goes on.
    noteFailure(entry.relPath, t('the browser could not send this file'));
    return;
  }
  if (!response.ok) {
    const detail = await response.json().catch(() => ({ detail: response.status }));
    noteFailure(entry.relPath, detail.detail);
  }
}

async function run() {
  startButton.disabled = true;
  clearButton.disabled = true;
  failures.replaceChildren();

  const selected = selectedEntries();
  const rootLabel = selected[0]?.relPath.split('/')[0] || 'photos';
  const hashes = await hashAll(selected);

  const { upload_id: uploadId } = await postJSON('/api/upload/start', {
    root_label: rootLabel,
  });

  const pairs = selected
    .map((entry, index) => ({ entry, hash: hashes[index] }))
    .filter((pair) => pair.hash !== null);

  const { needed } = await postJSON('/api/upload/probe', {
    upload_id: uploadId,
    files: pairs.map((pair) => ({ hash: pair.hash, rel_path: pair.entry.relPath })),
  });

  const needSet = new Set(needed);
  // One file per hash: the rest are copies whose paths the probe already recorded.
  const seen = new Set();
  const queue = pairs.filter((pair) => {
    if (!needSet.has(pair.hash) || seen.has(pair.hash)) return false;
    seen.add(pair.hash);
    return true;
  });

  const total = queue.length;
  say(t('{count} of {total} need uploading', { count: total, total: pairs.length }));
  let done = 0;
  setProgress(0, total);

  // Clips go one at a time, so several large transfers never compete for the link.
  let clipTurn = Promise.resolve();
  function send(pair) {
    if (!isClip(pair.entry.relPath)) return sendOne(uploadId, pair.entry, pair.hash);
    clipTurn = clipTurn.then(() => sendOne(uploadId, pair.entry, pair.hash));
    return clipTurn;
  }

  async function drain() {
    while (queue.length > 0) {
      const pair = queue.shift();
      await send(pair);
      done += 1;
      setProgress(done, total);
      say(t('uploading {done} / {total}', { done, total }));
    }
  }
  await Promise.all(Array.from({ length: CONCURRENCY }, drain));

  const summary = await postJSON('/api/upload/finish', { upload_id: uploadId });
  say(t('done — {sent} uploaded, {seen} seen, {failed} failed',
    { sent: summary.sent, seen: summary.offered, failed: summary.failed }));
  selectedByPath.clear();
  if (window.htmx) htmx.trigger('#progress', 'refresh');
}

startButton.addEventListener('click', () => {
  // A language switch in another tab must not reload this page while it sends (§13.2).
  globalThis.pageWork?.begin('upload');
  run().catch((error) => {
    say(t('upload failed: {reason}', { reason: error.message }));
    startButton.disabled = false;
    clearButton.disabled = selectedByPath.size === 0;
  }).finally(() => {
    // The folder list is rendered once with the page: reload it, so the folder of
    // this upload and its new count show without a page reload (§3.2c).
    if (window.htmx) htmx.trigger('#folders', 'refresh');
    globalThis.pageWork?.end('upload');
  });
});
