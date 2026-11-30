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

  const grid = body.dataset.grid;
  if (grid) {
    // Marked at mount and kept in the DOM, so a bfcache restore keeps it too.
    if (body.dataset.fromGrid === undefined) {
      let fromGrid = false;
      try {
        const origin = new URL(document.referrer);
        fromGrid = origin.origin === location.origin && origin.pathname === grid;
      } catch (_) {
        fromGrid = false;
      }
      body.dataset.fromGrid = fromGrid ? '1' : '';
    }
    const close = () => {
      if (body.dataset.fromGrid) { history.back(); } else { location.replace(grid); }
    };
    const page = (selector) => {
      const link = document.querySelector(selector);
      if (link) { location.replace(link.href); }
    };
    document.querySelector('.share-close').addEventListener('click', (event) => {
      event.preventDefault();
      close();
    });
    for (const link of document.querySelectorAll('.share-prev, .share-next')) {
      link.addEventListener('click', (event) => {
        event.preventDefault();
        location.replace(link.href);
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
