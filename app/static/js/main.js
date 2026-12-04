(() => {
  const menuToggle = document.querySelector("[data-menu-toggle]");
  const siteNav = document.querySelector("[data-site-nav]");

  if (menuToggle && siteNav) {
    menuToggle.addEventListener("click", () => {
      const isExpanded = menuToggle.getAttribute("aria-expanded") === "true";
      menuToggle.setAttribute("aria-expanded", String(!isExpanded));
      menuToggle.setAttribute(
        "aria-label",
        isExpanded ? "Open navigation menu" : "Close navigation menu",
      );
      siteNav.classList.toggle("is-open", !isExpanded);
    });

    siteNav.addEventListener("click", (event) => {
      if (event.target.closest("a")) {
        menuToggle.setAttribute("aria-expanded", "false");
        menuToggle.setAttribute("aria-label", "Open navigation menu");
        siteNav.classList.remove("is-open");
      }
    });
  }

  const form = document.querySelector("[data-prediction-form]");
  if (!form) return;

  const feedback = document.querySelector("[data-form-feedback]");
  const currentYear = Number(form.dataset.currentYear);
  const yearInput = form.elements.Year;
  const priceInput = form.elements.Present_Price;
  const distanceInput = form.elements.Kms_Driven;
  const ownerInput = form.elements.Owner;

  function validateField(input) {
    input.setCustomValidity("");
    if (input.value === "") return;

    const value = Number(input.value);
    if (input === yearInput && (!Number.isInteger(value) || value < 1900 || value > currentYear)) {
      input.setCustomValidity(`Enter a whole year from 1900 to ${currentYear}.`);
    } else if (input === priceInput && (!Number.isFinite(value) || value <= 0)) {
      input.setCustomValidity("Enter a price greater than zero.");
    } else if (
      (input === distanceInput || input === ownerInput) &&
      (!Number.isSafeInteger(value) || value < 0)
    ) {
      input.setCustomValidity("Enter a non-negative whole number.");
    }
  }

  [yearInput, priceInput, distanceInput, ownerInput].forEach((input) => {
    input.addEventListener("input", () => {
      validateField(input);
      if (feedback) feedback.textContent = "";
    });
  });

  form.addEventListener("submit", (event) => {
    [yearInput, priceInput, distanceInput, ownerInput].forEach(validateField);
    if (!form.checkValidity()) {
      event.preventDefault();
      form.reportValidity();
      if (feedback) feedback.textContent = "Check the highlighted details and try again.";
    }
  });
})();