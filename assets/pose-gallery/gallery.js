(() => {
  "use strict";
  const gallery = document.querySelector("[data-pose-gallery]");
  if (!gallery) return;

  // Atlas rows are in reading order. All are from the December set except
  // the first two Open poses, which come from the October set.
  // Pinch 036/042/043, Envelope 018/022/059, Open 047/059/059,
  // Small gap 011/035/054, Other 032/057/059.
  const caption = gallery.querySelector("caption");
  const choices = gallery.querySelectorAll('input[name="pose-category"]');

  function showCategory() {
    const choice = gallery.querySelector('input[name="pose-category"]:checked');
    if (!choice) return;
    gallery.dataset.category = choice.value;
    const type = choice.parentElement.textContent.trim().toLowerCase();
    caption.textContent = "Three poses in the " + type + " category, each shown on a human hand and decoded onto four robot hands.";
  }

  choices.forEach(choice => choice.addEventListener("change", showCategory));
  window.addEventListener("pageshow", showCategory);
  showCategory();
})();
