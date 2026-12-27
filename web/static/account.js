// The account forms (design §3.2): a button beside each password field shows and hides
// what is typed, and a repeat field says at once when it differs from its password.
(() => {
  for (const button of document.querySelectorAll(".password-toggle")) {
    const input = button.parentElement.querySelector("input");
    button.addEventListener("click", () => {
      const shown = input.type === "password";
      input.type = shown ? "text" : "password";
      button.setAttribute("aria-pressed", shown ? "true" : "false");
      button.setAttribute("aria-label", shown ? button.dataset.hide : button.dataset.show);
      button.textContent = shown ? button.dataset.hideText : button.dataset.showText;
      input.focus();
    });
  }
  for (const repeat of document.querySelectorAll("input[data-repeat-of]")) {
    const original = repeat.form.elements.namedItem(repeat.dataset.repeatOf);
    const check = () => {
      repeat.setCustomValidity(repeat.value && repeat.value !== original.value
        ? repeat.dataset.mismatch : "");
    };
    repeat.addEventListener("input", check);
    original.addEventListener("input", check);
  }
})();
