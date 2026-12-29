// tabs.js — left sidebar: switches between the "Add new submission",
// "Results" and "Data" sections.

const SECTIONS = ['run', 'metric', 'data'];

let onShown = {}; // section name -> function called each time it is shown

// Show one section (a name of SECTIONS) and hide the others.
export function showSection(name) {
  SECTIONS.forEach((s) => {
    const btn = document.getElementById(`tab-btn-${s}`);
    if (s === name) btn.setAttribute('aria-current', 'page');
    else btn.removeAttribute('aria-current');
    document.getElementById(`tab-${s}`).classList.toggle('is-active', s === name);
  });
  // Let the caller react (used to load the content of a section).
  if (onShown[name]) onShown[name]();
}

export function initTabs({ onMetricTabShown, onDataTabShown } = {}) {
  onShown = { metric: onMetricTabShown, data: onDataTabShown };
  SECTIONS.forEach((s) => {
    document.getElementById(`tab-btn-${s}`).addEventListener('click', () => showSection(s));
  });
}
