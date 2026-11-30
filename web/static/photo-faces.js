// The faces layer of the photo page (design §13 `/photo/{id}`, §13.1).
//
// After load the layer comes from GET /photo/{id}/faces: its #photo-faces replaces the empty
// one in the photo frame, and its #photo-people replaces the People line of the panel. The
// Faces (N) button shows and hides the boxes; the choice is kept in local storage, so it holds
// on the next photo and after a reload. Add to person opens the form of its face; Attach and
// Create are fetch POSTs answered with the same layer, swapped in place. Nothing here touches
// history or the URL. A 4xx/5xx reply shows its `detail` in the form's error line.
//
// `window.photoFaces.escape()` closes an open form and answers true; it answers false when
// nothing was open, and the page then closes as before (§13.1 rule 4).
//
// htmx runs this script again on a history restore, so the wiring happens ONCE
// (`window.__photoFacesWired`) and every listener resolves its nodes at event time.
(() => {
  if (window.__photoFacesWired) { return; }
  window.__photoFacesWired = true;

  const STORAGE_KEY = 'ivms777.facesLayer';
  const HIDDEN = 'hidden';
  // The choice of this page view, for a browser that refuses storage.
  let shownHere = true;

  function storedShown() {
    try {
      const stored = localStorage.getItem(STORAGE_KEY);
      if (stored !== null) { shownHere = stored !== HIDDEN; }
    } catch (_) {
      // Storage refused: keep this view's choice.
    }
    return shownHere;
  }

  function storeShown(shown) {
    shownHere = shown;
    try {
      localStorage.setItem(STORAGE_KEY, shown ? 'shown' : HIDDEN);
    } catch (_) {
      // Storage refused: the choice lasts for this page only.
    }
  }

  function layer() {
    return document.getElementById('photo-faces');
  }

  function applyShown(shown) {
    const root = layer();
    if (!root) { return; }
    const toggle = root.querySelector('#faces-toggle');
    const boxes = root.querySelector('.face-boxes');
    if (toggle) { toggle.setAttribute('aria-pressed', shown ? 'true' : 'false'); }
    if (boxes) { boxes.hidden = !shown; }
  }

  function swap(html) {
    const fresh = new DOMParser().parseFromString(html, 'text/html');
    for (const id of ['photo-faces', 'photo-people']) {
      const next = fresh.getElementById(id);
      const current = document.getElementById(id);
      if (next && current) { current.replaceWith(next); }
    }
    applyShown(storedShown());
  }

  async function load() {
    const frame = document.querySelector('.photo-frame[data-photo-id]');
    if (!frame) { return; }
    let response;
    try {
      response = await fetch(`/photo/${frame.dataset.photoId}/faces`, { cache: 'no-store' });
    } catch (_) {
      return;
    }
    if (response.ok) { swap(await response.text()); }
  }

  function openForm() {
    const root = layer();
    return root ? root.querySelector('.face-form:not([hidden])') : null;
  }

  function closeForm(form) {
    form.hidden = true;
    const add = form.closest('.face-box').querySelector('.face-add');
    if (add) { add.focus(); }
  }

  function openFormOf(add) {
    const current = openForm();
    if (current) { current.hidden = true; }
    const form = add.closest('.face-box').querySelector('.face-form');
    if (!form) { return; }
    form.hidden = false;
    const field = form.querySelector('select, input');
    if (field) { field.focus(); }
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

  function showError(form, text) {
    const line = form.closest('.face-form').querySelector('.face-error');
    if (!line) { return; }
    line.textContent = text;
    line.hidden = false;
  }

  document.addEventListener('click', (event) => {
    if (!layer() || !event.target.closest) { return; }
    if (event.target.closest('#faces-toggle')) {
      const shown = !storedShown();
      storeShown(shown);
      applyShown(shown);
      return;
    }
    const add = event.target.closest('.face-add');
    if (add) { openFormOf(add); }
  });

  document.addEventListener('submit', async (event) => {
    const form = event.target;
    if (!form.matches || !form.matches('.js-photo-face-form')) { return; }
    event.preventDefault();
    let response;
    try {
      response = await fetch(form.getAttribute('action'), {
        method: 'POST',
        body: new FormData(form),
        cache: 'no-store',
      });
    } catch (_) {
      showError(form, t('The server did not answer. Try again.'));
      return;
    }
    if (!response.ok) {
      showError(form, await detailOf(response));
      return;
    }
    swap(await response.text());
  });

  window.photoFaces = {
    escape() {
      const form = openForm();
      if (!form) { return false; }
      closeForm(form);
      return true;
    },
  };

  document.addEventListener('htmx:historyRestore', load);
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', load);
  } else {
    load();
  }
})();
