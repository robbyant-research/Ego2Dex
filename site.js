(() => {
  "use strict";

  const publication = window.Ego2DexPublication;
  const dialog = document.getElementById("release-dialog");
  const resourceInfo = {
    arxiv: {
      url: publication.arxivUrl,
      title: "arXiv preprint",
      status: "The arXiv record will be linked here when the preprint is posted.",
      next: "Read the manuscript",
      href: "assets/paper/ego2dex.pdf"
    },
    github: {
      url: publication.githubUrl,
      title: "Code on GitHub",
      status: "The project repository will be linked here when the code is released.",
      next: "Explore the architecture",
      href: "#architecture"
    }
  };

  for (const link of document.querySelectorAll("[data-resource]")) {
    const info = resourceInfo[link.dataset.resource];
    if (info.url) {
      link.href = info.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      continue;
    }
    link.setAttribute("aria-haspopup", "dialog");
    link.title = info.title + " · link pending";
    link.addEventListener("click", (event) => {
      if (typeof dialog.showModal !== "function") return;
      event.preventDefault();
      dialog.querySelector("h2").textContent = info.title;
      dialog.querySelector("[data-release-status]").textContent = info.status;
      const next = dialog.querySelector("[data-release-next]");
      next.textContent = info.next;
      next.href = info.href;
      next.hidden = info.href.endsWith(".pdf") && !document.querySelector('a.resource[href$=".pdf"]:not([hidden])');
      if (info.href.endsWith(".pdf")) {
        next.target = "_blank";
        next.rel = "noopener";
      } else {
        next.removeAttribute("target");
      }
      dialog.showModal();
    });
  }
  dialog.querySelector("[data-close]").addEventListener("click", () => dialog.close());
  dialog.querySelector("[data-release-next]").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => {
    if (event.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right ||
        event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  });

  const motionExample = document.getElementById("motion-example");
  const staticExamples = document.getElementById("static-examples");
  const exampleInputs = document.querySelectorAll('input[name="hand-study-view"]');
  function showSelectedExample() {
    const selected = document.querySelector('input[name="hand-study-view"]:checked');
    const showRecording = selected.value === "recording";
    motionExample.hidden = !showRecording;
    staticExamples.hidden = showRecording;
  }
  for (const input of exampleInputs) input.addEventListener("change", showSelectedExample);
  window.addEventListener("pageshow", showSelectedExample);
  showSelectedExample();

  const bib = document.getElementById("bibtex-entry");
  const citationMessage = document.querySelector("[data-citation-status]");
  const arxivId = (publication.arxivUrl.match(/\/(?:abs|pdf)\/(\d{4}\.\d{4,5}(?:v\d+)?)/) || [])[1];
  const bibFields = [
    "  title  = {" + publication.title.replace("Ego2Dex:", "{Ego2Dex}:").replace("–", "--") + "}",
    "  author = {" + publication.authors.join(" and ") + "}",
    "  year   = {" + publication.year + "}"
  ];
  if (arxivId) {
    bibFields.push("  eprint = {" + arxivId + "}", "  archivePrefix = {arXiv}");
  }
  if (publication.arxivUrl) {
    bibFields.push("  url    = {" + publication.arxivUrl + "}");
  } else {
    bibFields.push("  note   = {Manuscript. arXiv identifier pending.}");
  }
  const explicitBib = publication.bibtex.trim();
  const bibtex = explicitBib || ("@misc{" + publication.citationKey + ",\n" + bibFields.join(",\n") + "\n}");
  bib.textContent = bibtex;
  if (explicitBib || publication.arxivUrl) document.getElementById("citation-preview").hidden = true;

  function selectEntry() {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(bib);
    selection.removeAllRanges();
    selection.addRange(range);
    return selection;
  }
  document.querySelector("[data-copy]").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(bibtex);
      citationMessage.textContent = "Copied to clipboard.";
    } catch {
      const selection = selectEntry();
      let copied = false;
      try { copied = document.execCommand("copy"); } catch { /* Leave the entry selected. */ }
      if (copied) selection.removeAllRanges();
      citationMessage.textContent = copied ? "Copied to clipboard." : "Entry selected. Use your browser’s Copy command.";
    }
  });
  document.querySelector("[data-download]").addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([bibtex + "\n"], { type: "application/x-bibtex" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "ego2dex.bib";
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  const nav = document.getElementById("site-nav");
  const menuButton = document.querySelector(".menu-toggle");
  function closeMenu() {
    nav.classList.remove("is-open");
    menuButton.setAttribute("aria-expanded", "false");
  }
  menuButton.addEventListener("click", () => {
    const open = nav.classList.toggle("is-open");
    menuButton.setAttribute("aria-expanded", String(open));
  });
  nav.addEventListener("click", closeMenu);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && nav.classList.contains("is-open")) {
      closeMenu();
      menuButton.focus();
    }
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".topbar")) closeMenu();
  });

  const hero = document.querySelector(".opening");
  const heroVideo = hero.querySelector("video");
  const heroToggle = hero.querySelector(".opening-toggle");
  const film = document.querySelector(".project-film");
  const header = document.querySelector(".topbar");
  const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
  let wantsHeroMotion = !motionPreference.matches;
  let visible = true;
  let playRequest = 0;
  let pendingPlay = false;

  function showHeroState() {
    const isPlaying = !heroVideo.paused && !heroVideo.ended;
    heroToggle.dataset.playing = String(isPlaying);
    const label = isPlaying ? "Pause background video" : "Play background video";
    heroToggle.setAttribute("aria-label", label);
    heroToggle.title = label;
  }
  function updateHero() {
    if (!wantsHeroMotion || !visible || document.hidden || !film.paused) {
      ++playRequest;
      pendingPlay = false;
      heroVideo.pause();
      showHeroState();
      return;
    }
    if (!heroVideo.paused || pendingPlay) return;
    if (!heroVideo.hasAttribute("src")) heroVideo.src = heroVideo.dataset.videoSrc;
    heroVideo.muted = true;
    pendingPlay = true;
    const request = ++playRequest;
    heroVideo.play().catch(() => {
      if (playRequest === request) showHeroState();
    }).finally(() => {
      if (playRequest === request) pendingPlay = false;
    });
  }
  heroVideo.addEventListener("play", showHeroState);
  heroVideo.addEventListener("pause", showHeroState);
  heroToggle.addEventListener("click", () => {
    wantsHeroMotion = heroVideo.paused && !pendingPlay;
    if (wantsHeroMotion) film.pause();
    updateHero();
  });
  motionPreference.addEventListener("change", event => {
    wantsHeroMotion = !event.matches;
    updateHero();
  });
  film.addEventListener("play", updateHero);
  film.addEventListener("pause", updateHero);
  document.addEventListener("visibilitychange", updateHero);

  function syncViewport() {
    const bottom = hero.getBoundingClientRect().bottom;
    header.classList.toggle("is-paper", bottom <= header.offsetHeight);
    const onScreen = bottom > 1;
    if (onScreen === visible) return;
    visible = onScreen;
    updateHero();
  }
  // The header and film use two different cutoffs as the opening leaves the screen.
  if ("IntersectionObserver" in window) {
    const filmObserver = new IntersectionObserver(syncViewport);
    filmObserver.observe(hero);
    let headerObserver;
    function observeHeader() {
      headerObserver?.disconnect();
      headerObserver = new IntersectionObserver(syncViewport, {
        rootMargin: "-" + header.offsetHeight + "px 0px 0px 0px"
      });
      headerObserver.observe(hero);
      syncViewport();
    }
    observeHeader();
    window.addEventListener("resize", observeHeader);
  } else {
    window.addEventListener("scroll", syncViewport, {passive: true});
    window.addEventListener("resize", syncViewport);
  }
  window.addEventListener("pageshow", () => { syncViewport(); updateHero(); });
  syncViewport();
  updateHero();
})();
