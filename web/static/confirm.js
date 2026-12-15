// A button with class `js-confirm` asks its `data-confirm` question before it acts
// (design §13). The question stays data: a name in it never becomes script source.
// One listener on the document, so buttons in fragments htmx swaps in ask too.
document.addEventListener('click', (event) => {
  const asker = event.target.closest?.('.js-confirm[data-confirm]');
  if (asker && !confirm(asker.dataset.confirm)) event.preventDefault();
});
