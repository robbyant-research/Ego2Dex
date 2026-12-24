(() => {
  'use strict';
  const study = document.querySelector('[data-hand-study]');
  if (!study) return;

  const recordings = window.Ego2DexRecordings;
  const choices = [...study.querySelectorAll('input[name="recorded-clip"]')];
  const plot = study.querySelector('.hand-study__plot');
  const photo = study.querySelector('.hand-study__photo');
  const poses = [...study.querySelectorAll('[data-hand]')];
  const cameraName = study.querySelector('[data-camera-name]');
  const caption = study.querySelector('[data-clip-caption]');
  const range = study.querySelector('input[type="range"]');
  const output = study.querySelector('output');
  const play = study.querySelector('[data-play]');
  const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');

  // Use one vertical scale so latent components can be compared across recordings.
  const maxMagnitude = Math.max(...Object.values(recordings).flatMap(recording =>
    recording.latents.flat().map(Math.abs)
  ));
  const bars = recordings.phone.latents[0].map((_, i) => {
    const bar = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    bar.setAttribute('x', 10 * i + 1);
    bar.setAttribute('width', 7.4);
    plot.append(bar);
    return bar;
  });

  let clip;
  let frame = 0;
  let poseRows;
  let wantsMotion = !motionPreference.matches;
  let isVisible = false;
  let timer;

  function render(index) {
    frame = index;
    // Each atlas row holds three consecutive poses, each rendered on five hands.
    study.style.setProperty('--pose-frame', (Math.floor(frame / 3) * 100 / (poseRows - 1)) + '%');
    poses.forEach(pose => {
      const column = (frame % 3) * 5 + Number(pose.dataset.hand);
      pose.style.setProperty('--hand-x', (100 * column / 14) + '%');
    });
    let photoRow = 0;
    while (photoRow + 1 < clip.rgbFrames.length && clip.rgbFrames[photoRow + 1] <= frame) photoRow++;
    photo.style.backgroundPositionY = (100 * photoRow / (clip.rgbFrames.length - 1)) + '%';
    clip.latents[frame].forEach((value, i) => {
      const height = Math.abs(value) / maxMagnitude * 40;
      bars[i].setAttribute('height', height);
      bars[i].setAttribute('y', value < 0 ? 44 : 44 - height);
    });
    range.value = frame;
    range.setAttribute('aria-valuetext', 'Frame ' + (frame + 1) + ' of ' + clip.latents.length);
    output.textContent = String(frame + 1).padStart(2, '0') + ' / ' + clip.latents.length;
  }

  function advance() {
    render((frame + 1) % clip.latents.length);
    timer = window.setTimeout(advance, frame === clip.latents.length - 1 ? 900 : 135);
  }

  function updatePlayback() {
    window.clearTimeout(timer);
    timer = undefined;
    const playing = wantsMotion && isVisible && !document.hidden;
    const verb = playing ? 'Pause' : 'Play';
    play.dataset.playing = String(playing);
    play.querySelector('[data-label]').textContent = verb;
    play.setAttribute('aria-label', verb + ' hand motion');
    play.title = verb + ' hand motion';
    if (playing) timer = window.setTimeout(advance, 135);
  }

  function selectRecording() {
    const next = recordings[choices.find(input => input.checked).value];
    if (next === clip) return;
    clip = next;
    poseRows = Math.ceil(clip.latents.length / 3);
    study.style.setProperty('--pose-height', (poseRows * 100) + '%');
    poses.forEach(pose => { pose.style.backgroundImage = 'url("assets/overview/' + clip.poses + '")'; });
    photo.style.backgroundImage = 'url("assets/overview/' + clip.rgb + '")';
    photo.style.backgroundSize = '100% ' + (clip.rgbFrames.length * 100) + '%';
    photo.setAttribute('aria-label', clip.scene);
    cameraName.textContent = clip.dataset + ' RGB';
    caption.textContent = clip.caption;
    range.max = clip.latents.length - 1;
    render(0);
    updatePlayback();
  }

  function checkVisibility() {
    const bounds = study.getBoundingClientRect();
    isVisible = bounds.height > 0 && bounds.bottom > 0 && bounds.top < window.innerHeight;
    updatePlayback();
  }

  choices.forEach(input => input.addEventListener('change', selectRecording));
  range.addEventListener('input', () => {
    wantsMotion = false;
    render(Number(range.value));
    updatePlayback();
  });
  play.addEventListener('click', () => {
    wantsMotion = timer === undefined;
    if (wantsMotion && frame === clip.latents.length - 1) render(0);
    checkVisibility();
  });
  document.addEventListener('visibilitychange', updatePlayback);
  window.addEventListener('pagehide', () => {
    isVisible = false;
    updatePlayback();
  });
  window.addEventListener('pageshow', () => {
    selectRecording();
    checkVisibility();
  });
  for (const input of document.querySelectorAll('input[name="hand-study-view"]')) {
    input.addEventListener('change', checkVisibility);
  }
  motionPreference.addEventListener('change', event => {
    wantsMotion = !event.matches;
    updatePlayback();
  });

  selectRecording();
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(entries => {
      isVisible = entries[0].isIntersecting;
      updatePlayback();
    }).observe(study);
  } else {
    window.addEventListener('scroll', checkVisibility, { passive: true });
    window.addEventListener('resize', checkVisibility);
    checkVisibility();
  }
})();
