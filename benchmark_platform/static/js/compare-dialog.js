// compare-dialog.js — pop-up to compare runs of the same system and track: choose
// the runs and the metrics, and see them in a radar chart and in bar charts.

import { MAX_COMPARED_RUNS, TRACK_LABELS } from './config.js';
import { drawBars, drawMarker, drawRadar } from './compare-charts.js';
import { el } from './svg-utils.js';
import { buildColumns, escapeHtml, metricLabel } from './utils.js';

let ui = null;      // DOM references, set by initCompareDialog()
let entries = [];   // every entry of the results table
let group = [];     // the entries of the chosen system and track
let drawnWidth = 0;
const selected = new Map();      // run id -> slot (color and marker) of the ticked runs
const hiddenMetrics = new Set(); // metrics unticked by the user

const byId = (id) => document.getElementById(id);
const groupMetrics = () => buildColumns(group).scalarCols;

// ---------------------------------------------------------------
// Selection
// ---------------------------------------------------------------

// Tick a run with the first free slot. The others keep theirs, so no run changes
// color while it stays selected.
function selectRun(id) {
  const used = [...selected.values()];
  let slot = 0;
  while (used.includes(slot)) slot += 1;
  if (slot < MAX_COMPARED_RUNS) selected.set(id, slot);
}

function fillSelect(select, values, value, labels = {}) {
  select.innerHTML = [...new Set(values)].sort().map((v) =>
    `<option value="${escapeHtml(v)}">${escapeHtml(labels[v] || v || 'Unknown')}</option>`).join('');
  select.value = value;
}

// Name of a run: its method, with the run id if another run of the group shares it.
function runLabel(e) {
  if (!e.method) return e.id;
  return group.some((x) => x !== e && x.method === e.method) ? `${e.method} (${e.id})` : e.method;
}

// Switch to a system and track, starting with its two most recent runs.
function setGroup(system, track) {
  group = entries.filter((e) => e.system === system && e.track === track);
  fillSelect(ui.system, entries.map((e) => e.system), system);
  fillSelect(ui.track, entries.filter((e) => e.system === system).map((e) => e.track), track, TRACK_LABELS);
  selected.clear();
  group.slice(-2).forEach((e) => selectRun(e.id));
  render();
}

// ---------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------
function checkbox(value, label, checked, disabled) {
  return `<label class="bm-metrics__option"><input type="checkbox" value="${escapeHtml(value)}"` +
    `${checked ? ' checked' : ''}${disabled ? ' disabled' : ''}>${escapeHtml(label)}</label>`;
}

function setText(node, text) {
  node.textContent = text;
  node.hidden = !text;
}

// Fade the other runs while one is pointed at in the legend.
function highlight(slot) {
  ui.charts.querySelectorAll('[data-slot]').forEach((node) => {
    node.classList.toggle('is-dimmed', slot !== null && node.getAttribute('data-slot') !== String(slot));
  });
}

function renderLegend(series) {
  ui.legend.innerHTML = '';
  series.forEach((s) => {
    const item = document.createElement('span');
    item.className = 'compare__legend-item';
    item.tabIndex = 0;
    drawMarker(el('svg', { width: 14, height: 14, 'aria-hidden': 'true' }, item), s.slot, 7, 7);
    item.append(s.diverged ? `${s.label} (diverged)` : s.label);
    ['pointerenter', 'focus'].forEach((name) => item.addEventListener(name, () => highlight(s.slot)));
    ['pointerleave', 'blur'].forEach((name) => item.addEventListener(name, () => highlight(null)));
    ui.legend.appendChild(item);
  });
}

function renderCharts() {
  const metrics = groupMetrics().filter((key) => !hiddenMetrics.has(key));
  const series = group.filter((e) => selected.has(e.id))
    .map((e) => ({ label: runLabel(e), slot: selected.get(e.id), diverged: e.diverged, metrics: e.metrics }));

  let message = '';
  if (!entries.length) message = 'There are no results to compare yet.';
  else if (group.length < 2) message = 'This system and track has only one run. Add another submission to compare it.';
  else if (series.length < 2) message = 'Select at least two runs.';
  else if (!metrics.length) message = 'Select at least one metric.';
  setText(ui.message, message);
  ui.charts.hidden = Boolean(message);
  if (message) return;

  const radar = metrics.length >= 3;
  ui.radar.hidden = !radar;
  ui.radarNote.textContent = radar
    ? 'Score = best value / value of the run. The best of the selected runs is at the outer edge (1), so a larger shape is better. Scores change with the runs you select.'
    : 'The radar chart needs at least three metrics.';
  renderLegend(series);
  if (radar) drawRadar(ui.radar, series, metrics);
  drawBars(ui.bars, series, metrics);
  drawnWidth = ui.charts.clientWidth;
}

function render() {
  const full = selected.size >= MAX_COMPARED_RUNS;
  // Most recent first, so that the default selection is in view.
  ui.runs.innerHTML = [...group].reverse().map((e) =>
    checkbox(e.id, e.diverged ? `${runLabel(e)} (diverged)` : runLabel(e), selected.has(e.id), full && !selected.has(e.id))).join('');
  setText(ui.runsNote, full && group.length > selected.size
    ? `At most ${MAX_COMPARED_RUNS} runs can be compared. Untick one to choose another.` : '');
  ui.metrics.innerHTML = groupMetrics().map((key) =>
    checkbox(key, metricLabel(key), !hiddenMetrics.has(key), false)).join('');
  renderCharts();
}

// The checkboxes were rebuilt: give the focus back to the one that was used.
function renderAndRefocus(box, value) {
  render();
  const input = [...box.querySelectorAll('input')].find((i) => i.value === value);
  if (input) input.focus();
}

// ---------------------------------------------------------------
// Public API
// ---------------------------------------------------------------

// Called once at startup.
export function initCompareDialog() {
  ui = {
    dialog: byId('compare-dialog'),
    system: byId('compare-system'),
    track: byId('compare-track'),
    runs: byId('compare-runs'),
    runsNote: byId('compare-runs-note'),
    metrics: byId('compare-metrics'),
    message: byId('compare-message'),
    charts: byId('compare-charts'),
    legend: byId('compare-legend'),
    radar: byId('compare-radar'),
    radarNote: byId('compare-radar-note'),
    bars: byId('compare-bars'),
  };
  byId('compare-close').addEventListener('click', () => ui.dialog.close());

  ui.system.addEventListener('change', () => {
    const system = ui.system.value;
    const runs = entries.filter((e) => e.system === system);
    // Keep the track if the new system has runs on it.
    const track = runs.some((e) => e.track === ui.track.value) ? ui.track.value : runs[runs.length - 1].track;
    setGroup(system, track);
  });
  ui.track.addEventListener('change', () => setGroup(ui.system.value, ui.track.value));

  ui.runs.addEventListener('change', (e) => {
    const { value, checked } = e.target;
    if (checked) selectRun(value);
    else selected.delete(value);
    renderAndRefocus(ui.runs, value);
  });
  ui.metrics.addEventListener('change', (e) => {
    const { value, checked } = e.target;
    if (checked) hiddenMetrics.delete(value);
    else hiddenMetrics.add(value);
    renderAndRefocus(ui.metrics, value);
  });

  new ResizeObserver(() => {
    if (ui.dialog.open && ui.charts.clientWidth !== drawnWidth) renderCharts();
  }).observe(ui.charts);
}

// Open the dialog. It starts from the filters of the table when they are set, and
// otherwise from the system and track of the most recent run.
export function openCompare(allEntries, { system, track }) {
  entries = allEntries;
  if (!ui.dialog.open) ui.dialog.showModal();
  const matching = entries.filter((e) => (!system || e.system === system) && (!track || e.track === track));
  const from = matching.length ? matching : entries;
  const last = from[from.length - 1] || { system: '', track: '' };
  setGroup(last.system, last.track);
}
