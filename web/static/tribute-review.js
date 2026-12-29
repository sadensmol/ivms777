// The tribute review page (design §11, §13, §13.1): a leaf of the Tributes grid.
//
// Up one level (×, the "Tributes" link, Esc, and a Create the server accepted):
// history.back() when the page was opened from the grid, so history stays [grid, leaf]
// and the grid comes back with its scroll; else location.replace to the grid. Create is a
// fetch POST that pushes nothing; the form's own POST + redirect is the no-JS fallback.
// A refused Create or Suggest shows its reason in the page's error line (htmx swaps only
// a 2xx answer).
//
// Create and every Suggest button work only on 2 to 24 checked photos; outside that, a
// line beside Create says why. A click on a suggested story card puts it in the story
// field; the card whose text is in the field is the one marked. The field grows with
// its text, also when the window resizes, and counts its characters; without this
// script it scrolls.
(() => {
  const GRID = '/organize?by=tributes';

  function cameFromGrid(referrer, origin) {
    let url;
    try {
      url = new URL(referrer);
    } catch (_) {
      return false;
    }
    return url.origin === origin && url.pathname === '/organize';
  }

  function detailOf(text) {
    try {
      const detail = JSON.parse(text).detail;
      return typeof detail === 'string' ? detail : '';
    } catch (_) {
      return '';
    }
  }

  function mount() {
    const page = document.getElementById('tribute-review-page');
    if (!page) { return; }
    const fromGrid = cameFromGrid(document.referrer, location.origin);

    function up() {
      if (fromGrid) {
        history.back();
      } else {
        location.replace(GRID);
      }
    }

    for (const link of page.querySelectorAll('.tribute-close, .tribute-up')) {
      link.addEventListener('click', (event) => { event.preventDefault(); up(); });
    }
    document.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape' || document.querySelector('dialog[open]')) { return; }
      event.preventDefault();
      up();
    });

    const form = document.getElementById('tribute-review');
    if (!form) { return; }
    const min = Number(form.dataset.min);
    const max = Number(form.dataset.max);
    const error = form.querySelector('.tribute-error');
    const field = form.querySelector('textarea[name="prompt"]');

    function showError(text) {
      error.textContent = text;
      error.hidden = !text;
    }

    function syncStory() {
      field.style.height = 'auto';
      field.style.height = `${field.scrollHeight}px`;
      for (const count of form.querySelectorAll('.tribute-story-count')) {
        count.textContent = `${field.value.length} / ${field.maxLength}`;
      }
      for (const card of form.querySelectorAll('button[data-prompt]')) {
        card.setAttribute('aria-pressed', String(card.dataset.prompt === field.value));
      }
    }

    function recount() {
      const chosen = form.querySelectorAll('input[name="photo_ids"]:checked').length;
      for (const count of form.querySelectorAll('.tribute-count')) { count.textContent = chosen; }
      const outside = chosen < min || chosen > max;
      form.querySelector('.tribute-create').disabled = outside;
      for (const button of form.querySelectorAll('.tribute-suggest')) { button.disabled = outside; }
      for (const hint of form.querySelectorAll('.tribute-create-hint')) { hint.hidden = !outside; }
    }

    form.addEventListener('change', recount);
    field.addEventListener('input', syncStory);
    document.defaultView?.addEventListener('resize', syncStory);
    form.addEventListener('htmx:afterSwap', () => { showError(''); recount(); syncStory(); });
    form.addEventListener('htmx:responseError', (event) => {
      showError(detailOf(event.detail.xhr.responseText) || event.detail.xhr.statusText);
    });
    form.addEventListener('click', (event) => {
      const story = event.target.closest('button[data-prompt]');
      if (!story) { return; }
      field.value = story.dataset.prompt;
      field.focus();
      syncStory();
    });
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      showError('');
      let response;
      try {
        response = await fetch(form.action, {
          method: 'POST',
          body: new URLSearchParams(new FormData(form)),
          redirect: 'manual',
        });
      } catch (_) {
        form.submit();  // the network failed: the plain POST still makes the tribute
        return;
      }
      if (response.type === 'opaqueredirect' || response.ok) {
        up();
        return;
      }
      showError(detailOf(await response.text()) || response.statusText);
    });
    field.style.overflowY = 'hidden';
    recount();
    syncStory();
  }

  mount();
})();
