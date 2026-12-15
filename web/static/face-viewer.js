// The face viewer (design §13 `/people/{id}`, `/faces/{id}`, §13.1): one dialog shared by the
// person leaf and the face-group leaf, built by `_face_viewer.html`.
//
// The page lists the faces the viewer steps through in `[data-face-viewer] .face-viewer-list`,
// inside the page part it swaps (`data-face-viewer-swap`). A `.face-viewer-open` crop opens
// the viewer at its face, `.face-viewer-start` at the first. ‹ / › and ← / → step, but not
// while a field of the viewer has focus. Each `.js-face-viewer-form` acts on the face shown:
// a fetch POST to /faces/face/<id>/<data-action>, asked first when it carries `data-confirm`.
// After a 2xx the page is fetched again and its part and #face-viewer-actions are swapped in
// place; the viewer stays on the face when it is still listed, else shows the face now at
// that place, and closes when none is left. A page that answers 404 (its face group is gone)
// closes the viewer and fires `faceviewer:gone` on the document. A 4xx/5xx reply shows its
// `detail` in the viewer's error line. Nothing here touches history or the URL; the dialog
// is modal, so Esc closes it first and the page's own Esc skips while it is open.
//
// htmx runs this script again on a boosted nav and on a history restore, so the wiring
// happens ONCE (`window.__faceViewerWired`) and every listener resolves its nodes at event time.
(() => {
  if (window.__faceViewerWired) { return; }
  window.__faceViewerWired = true;

  let index = 0;

  function viewer() {
    return document.getElementById('face-viewer');
  }

  function host() {
    return document.querySelector('[data-face-viewer]');
  }

  function faces() {
    const root = host();
    return root ? [...root.querySelectorAll('.face-viewer-list [data-face-id]')] : [];
  }

  function errorLine() {
    const view = viewer();
    return view ? view.querySelector('.face-viewer-error') : null;
  }

  function showError(text) {
    const line = errorLine();
    if (!line) { return; }
    line.textContent = text;
    line.hidden = false;
  }

  function clearError() {
    const line = errorLine();
    if (line) { line.hidden = true; line.textContent = ''; }
  }

  function close() {
    const view = viewer();
    if (view && view.open) { view.close(); }
  }

  function show(at) {
    const view = viewer();
    const list = faces();
    if (!view) { return; }
    if (list.length === 0) {
      close();
      return;
    }
    index = Math.max(0, Math.min(at, list.length - 1));
    const face = list[index];
    const faceId = face.dataset.faceId;
    view.dataset.faceId = faceId;
    view.querySelector('.face-viewer-crop').src = `/faces/crop/${faceId}`;
    view.querySelector('.face-viewer-photo').src = `/thumb/${face.dataset.photoId}`;
    view.querySelector('.face-viewer-position').textContent = `${index + 1} / ${list.length}`;
    view.querySelector('.face-viewer-prev').disabled = index === 0;
    view.querySelector('.face-viewer-next').disabled = index === list.length - 1;
    for (const form of view.querySelectorAll('.js-face-viewer-form')) {
      form.setAttribute('action', `/faces/face/${faceId}/${form.dataset.action}`);
    }
    clearError();
  }

  function open(faceId) {
    const view = viewer();
    const list = faces();
    if (!view || list.length === 0) { return; }
    const at = faceId ? list.findIndex((face) => face.dataset.faceId === faceId) : 0;
    show(Math.max(at, 0));
    if (!view.open) { view.showModal(); }
  }

  async function detailOf(response) {
    try {
      const body = await response.json();
      if (typeof body.detail === 'string') { return body.detail; }
    } catch (_) {
      // Not JSON: the status line says enough.
    }
    return t('The server answered {status}.', { status: response.status });
  }

  function swapById(doc, id) {
    const fresh = doc.getElementById(id);
    const current = document.getElementById(id);
    if (fresh && current) { current.replaceWith(fresh); }
  }

  async function refresh(faceId, at) {
    const part = host() ? host().dataset.faceViewerSwap : null;
    const page = await fetch(location.pathname + location.search, { cache: 'no-store' });
    if (page.status === 404) {
      close();
      document.dispatchEvent(new CustomEvent('faceviewer:gone'));
      return;
    }
    if (!page.ok) {
      showError(await detailOf(page));
      return;
    }
    const doc = new DOMParser().parseFromString(await page.text(), 'text/html');
    if (part) { swapById(doc, part); }
    swapById(doc, 'face-viewer-actions');
    const list = faces();
    const still = list.findIndex((face) => face.dataset.faceId === faceId);
    show(still >= 0 ? still : Math.min(at, list.length - 1));
  }

  async function act(form) {
    const view = viewer();
    const faceId = view.dataset.faceId;
    const at = index;
    clearError();
    let response;
    try {
      response = await fetch(form.getAttribute('action'), {
        method: 'POST',
        body: new FormData(form),
        cache: 'no-store',
      });
    } catch (_) {
      showError(t('The server did not answer. Try again.'));
      return;
    }
    if (!response.ok) {
      showError(await detailOf(response));
      return;
    }
    try {
      await refresh(faceId, at);
    } catch (_) {
      showError(t('The server did not answer. Try again.'));
    }
  }

  function inField(target) {
    return Boolean(target && target.closest && target.closest('input, select, textarea'));
  }

  document.addEventListener('click', (event) => {
    if (!event.target.closest) { return; }
    const opener = event.target.closest('.face-viewer-open');
    if (opener) {
      open(opener.dataset.faceId);
      return;
    }
    if (event.target.closest('.face-viewer-start')) {
      open(null);
      return;
    }
    if (!viewer() || !viewer().open) { return; }
    if (event.target.closest('#face-viewer .face-viewer-prev')) { show(index - 1); }
    else if (event.target.closest('#face-viewer .face-viewer-next')) { show(index + 1); }
    else if (event.target.closest('#face-viewer .face-viewer-close')) { close(); }
  });

  document.addEventListener('keydown', (event) => {
    const view = viewer();
    if (!view || !view.open || inField(event.target)) { return; }
    if (event.key === 'ArrowLeft') {
      event.preventDefault();
      show(index - 1);
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      show(index + 1);
    }
  });

  document.addEventListener('submit', (event) => {
    const form = event.target;
    if (!form.matches || !form.matches('.js-face-viewer-form')) { return; }
    event.preventDefault();
    const question = form.dataset.confirm;
    if (question && !confirm(question)) { return; }
    act(form);
  });
})();
