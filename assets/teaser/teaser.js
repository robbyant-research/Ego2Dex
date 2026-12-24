(() => {
  "use strict";
  const figure = document.querySelector("[data-teaser]");
  if (!figure) return;
  const videos = Array.from(figure.querySelectorAll("video"));
  const button = figure.querySelector("[data-teaser-motion]");
  const label = figure.querySelector("[data-teaser-label]");
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const canvas = figure.querySelector(".teaser-canvas");
  let enabled = !motion.matches;
  let visible = false;
  let generation = 0;

  function setPlaying(playing) {
    figure.dataset.motionState = playing ? "playing" : "paused";
    button.classList.toggle("is-playing", playing);
    label.textContent = playing ? "Pause motion" : "Play motion";
  }

  function reconcile() {
    const run = ++generation;
    if (!enabled || !visible || document.hidden) {
      videos.forEach(video => video.pause());
      setPlaying(false);
      return;
    }
    for (const video of videos) {
      if (!video.hasAttribute("src")) video.src = video.dataset.src;
    }
    Promise.allSettled(videos.map(video => video.play())).then(results => {
      if (run !== generation) return;
      const playing = results.some(result => result.status === "fulfilled");
      if (!playing) enabled = false;
      setPlaying(playing);
    });
  }

  videos.forEach(video => {
    video.muted = true;
    video.addEventListener("playing", () => {
      video.classList.add("teaser-ready");
      if (enabled && visible && !document.hidden) setPlaying(true);
    });
    video.addEventListener("error", () => video.classList.remove("teaser-ready"));
  });
  button.hidden = false;
  button.addEventListener("click", () => {
    enabled = !enabled;
    reconcile();
  });
  document.addEventListener("visibilitychange", reconcile);
  function setPreference() {
    enabled = !motion.matches;
    reconcile();
  }
  if (motion.addEventListener) motion.addEventListener("change", setPreference);
  else motion.addListener(setPreference);

  if ("IntersectionObserver" in window) {
    new IntersectionObserver(entries => {
      visible = entries[0].isIntersecting;
      reconcile();
    }).observe(canvas);
  } else {
    const update = () => {
      const rect = canvas.getBoundingClientRect();
      const onScreen = rect.bottom > 0 && rect.top < window.innerHeight;
      if (visible !== onScreen) {
        visible = onScreen;
        reconcile();
      }
    };
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    update();
  }
})();
