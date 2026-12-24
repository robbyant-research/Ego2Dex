(() => {
  const root = document.querySelector('[data-architecture]');
  if (!root) return;

  const tabs = [...root.querySelectorAll('.ac-tab')];
  const panels = [...root.querySelectorAll('.ac-panel')];
  const routeButtons = [...root.querySelectorAll('.ac-matrix button')];
  const routeDetail = root.querySelector('.ac-route-detail');
  const source = root.querySelector('[data-node="source"]');
  const target = root.querySelector('[data-node="target"]');
  const motionButton = root.querySelector('.ac-motion');
  const media = window.matchMedia('(prefers-reduced-motion: reduce)');
  const hands = ['Human', 'Sharpa', 'Allegro', 'Shadow', 'Wuji'];
  let motionEnabled = !media.matches;
  let manualMotion = false;
  let isInView = !('IntersectionObserver' in window);

  function setStage(tab) {
    for (const item of tabs) {
      const active = item === tab;
      item.setAttribute('aria-selected', String(active));
      item.tabIndex = active ? 0 : -1;
    }
    const selectedId = tab.getAttribute('aria-controls');
    for (const panel of panels) panel.hidden = panel.id !== selectedId;
  }

  for (const [index, tab] of tabs.entries()) {
    tab.addEventListener('click', () => setStage(tab));
    tab.addEventListener('keydown', event => {
      const nextIndex = {
        ArrowRight: (index + 1) % tabs.length,
        ArrowLeft: (index + tabs.length - 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1
      }[event.key];
      if (nextIndex === undefined) return;
      event.preventDefault();
      tabs[nextIndex].focus();
      setStage(tabs[nextIndex]);
    });
  }

  function updateHand(node, hand) {
    node.dataset.kind = hand === 'Human' ? 'human' : 'robot';
    node.querySelector('[data-hand-name]').textContent = hand;
    node.querySelector('[data-hand-sub]').textContent = hand.toLowerCase();
  }

  function showRoute(button) {
    for (const item of routeButtons) {
      item.setAttribute('aria-pressed', String(item === button));
      item.tabIndex = item === button ? 0 : -1;
    }
    const {from, to} = button.dataset;
    updateHand(source, from);
    updateHand(target, to);
    const input = from === 'Human' ? '21 wrist-local 3D keypoints' : from + ' joint angles';
    routeDetail.textContent = from === to
      ? 'The decoder reconstructs ' + input + '.'
      : 'Encode ' + input + ', then decode the latent into ' + to + ' joint angles.';
  }

  for (const button of routeButtons) {
    button.addEventListener('click', () => showRoute(button));
    button.addEventListener('keydown', event => {
      const {from, to} = button.dataset;
      const horizontal = event.key === 'ArrowLeft' || event.key === 'ArrowRight';
      const vertical = event.key === 'ArrowUp' || event.key === 'ArrowDown';
      if (!horizontal && !vertical && event.key !== 'Home' && event.key !== 'End') return;
      event.preventDefault();
      let next;
      if (event.key === 'Home' || event.key === 'End') {
        next = event.key === 'Home' ? routeButtons[0] : routeButtons[routeButtons.length - 1];
      } else {
        const delta = event.key === 'ArrowLeft' || event.key === 'ArrowUp' ? -1 : 1;
        const origin = hands.indexOf(horizontal ? to : from);
        for (let offset = 1; offset <= hands.length; offset++) {
          const name = hands[(origin + delta * offset + hands.length) % hands.length];
          next = routeButtons.find(item =>
            item.dataset.from === (horizontal ? from : name) && item.dataset.to === (horizontal ? name : to));
          if (next) break;
        }
      }
      if (next) {
        next.focus();
        showRoute(next);
      }
    });
  }

  function updateMotion() {
    root.classList.toggle('ac-visible', isInView && !document.hidden);
    root.classList.toggle('ac-paused', !motionEnabled);
    root.classList.toggle('ac-user-motion', manualMotion && motionEnabled);
    motionButton.dataset.paused = String(!motionEnabled);
    motionButton.querySelector('span').textContent = motionEnabled ? 'Pause' : 'Play';
    motionButton.setAttribute('aria-label', motionEnabled ? 'Pause diagram motion' : 'Play diagram motion');
  }

  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(([entry]) => {
      isInView = entry.isIntersecting;
      updateMotion();
    });
    observer.observe(root);
  }
  motionButton.addEventListener('click', () => {
    manualMotion = true;
    motionEnabled = !motionEnabled;
    updateMotion();
  });
  media.addEventListener('change', () => {
    manualMotion = false;
    motionEnabled = !media.matches;
    updateMotion();
  });
  document.addEventListener('visibilitychange', updateMotion);
  updateMotion();
})();
