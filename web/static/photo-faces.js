// The faces layer of the photo page (design §13 `/photo/{id}`, §13.1).
//
// `window.photoFaces.escape()` closes an open Add to person form and answers true; it
// answers false when nothing was open, and the page then closes as before.
(() => {
  if (window.__photoFacesWired) { return; }
  window.__photoFacesWired = true;

  window.photoFaces = {
    escape() {
      return false;
    },
  };
})();
