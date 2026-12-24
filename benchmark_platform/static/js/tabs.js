// tabs.js — left sidebar: switches between the "Add new submission" and
// "Results" sections.

const SECTIONS = ['run', 'metric'];

let onResultsShown = null;

// Show one section ("run" or "metric") and hide the other.
export function showSection(name) {
  SECTIONS.forEach((s) => {
    const btn = document.getElementById(`tab-btn-${s}`);
    if (s === name) btn.setAttribute('aria-current', 'page');
    else btn.removeAttribute('aria-current');
    document.getElementById(`tab-${s}`).classList.toggle('is-active', s === name);
  });
  // Let the caller react (used to load the metrics table).
  if (name === 'metric' && onResultsShown) onResultsShown();
}

export function initTabs({ onMetricTabShown } = {}) {
  onResultsShown = onMetricTabShown;
  SECTIONS.forEach((s) => {
    document.getElementById(`tab-btn-${s}`).addEventListener('click', () => showSection(s));
  });
}
