// The face viewer (design §13 `/people/{id}`, `/faces/{id}`, §13.1): one dialog shared by the
// person leaf and the face-group leaf, built by `_face_viewer.html`.
//
// htmx runs this script again on a boosted nav and on a history restore, so the wiring
// happens ONCE (`window.__faceViewerWired`) and every listener resolves its nodes at event time.
(() => {
  if (window.__faceViewerWired) { return; }
  window.__faceViewerWired = true;
})();
