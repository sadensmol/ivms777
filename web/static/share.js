// The viewer's shared pages (design §3.2, §13.1). No dependency, no owner route.
//
// The grid (/s/<token>): Play film opens the film over the page; Esc stops the playback
// first, then closes the overlay; another film language replaces the page, never pushes.
// The leaf (/s/<token>/photo/<id>): prev/next replace the history entry, so history stays
// [grid, leaf]; close and Esc go back to the grid, or to it in place when the leaf was
// opened cold.
(() => {
  const body = document.body;

  // The film player's text lookup, from the page's catalog (design §13.2). The shared
  // page does not load i18n.js: its language check fetches an owner route.
  if (typeof globalThis.t !== 'function') {
    let catalog = {};
    try {
      const node = document.getElementById('i18n-catalog');
      if (node) { catalog = JSON.parse(node.textContent) || {}; }
    } catch (_) {
      catalog = {};
    }
    globalThis.t = (text, params = {}) => {
      const found = catalog[text];
      return (typeof found === 'string' ? found : text).replace(/\{(\w+)\}/g, (whole, name) =>
        (Object.prototype.hasOwnProperty.call(params, name) ? String(params[name]) : whole));
    };
  }

  const FROM_GRID = '#from-grid';
  const grid = body.dataset.grid;
  if (grid) {
    // Opened from the grid: the same-origin referrer is the grid, or prev/next carried
    // the mark here as `#from-grid` (their referrer is the previous photo). Marked at mount
    // and kept in the DOM, so a bfcache restore keeps it; the hash is removed in place.
    if (body.dataset.fromGrid === undefined) {
      let fromGrid = location.hash === FROM_GRID;
      try {
        const origin = new URL(document.referrer);
        fromGrid = fromGrid || (origin.origin === location.origin && origin.pathname === grid);
      } catch (_) {
        // No referrer: the leaf was opened cold, unless the hash says otherwise.
      }
      body.dataset.fromGrid = fromGrid ? '1' : '';
      if (location.hash === FROM_GRID) {
        history.replaceState(history.state, '', location.pathname + location.search);
      }
    }
    const close = () => {
      if (body.dataset.fromGrid) { history.back(); } else { location.replace(grid); }
    };
    const move = (link) => {
      location.replace(link.href + (body.dataset.fromGrid ? FROM_GRID : ''));
    };
    const page = (selector) => {
      const link = document.querySelector(selector);
      if (link) { move(link); }
    };
    document.querySelector('.share-close').addEventListener('click', (event) => {
      event.preventDefault();
      close();
    });
    for (const link of document.querySelectorAll('.share-prev, .share-next')) {
      link.addEventListener('click', (event) => {
        event.preventDefault();
        move(link);
      });
    }
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') { close(); }
      if (event.key === 'ArrowLeft') { page('.share-prev'); }
      if (event.key === 'ArrowRight') { page('.share-next'); }
    });
    return;
  }

  for (const link of document.querySelectorAll('.share-lang')) {
    link.addEventListener('click', (event) => {
      event.preventDefault();
      location.replace(link.href);
    });
  }
  const film = document.getElementById('share-film');
  if (!film) { return; }
  const open = () => { film.hidden = false; };
  const shut = () => {
    // Undo every level the film holds (a playback), then hide it.
    let levels = 3;
    while (levels > 0 && window.feedFilm && window.feedFilm.escape()) { levels -= 1; }
    film.hidden = true;
  };
  document.getElementById('share-play').addEventListener('click', open);
  document.getElementById('share-film-close').addEventListener('click', shut);
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || film.hidden) { return; }
    if (window.feedFilm && window.feedFilm.escape()) { return; }
    film.hidden = true;
  });
})();
