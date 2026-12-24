
// metrics-tab.js — the "Results" section.
//
// Loads a metrics JSON (see BENCHMARK_METRICS_PATH in config.js), normalizes
// it into a list of entries, and renders it as a table that can be filtered
// by system and track, with a choice of the metrics shown.

import {
  BENCHMARK_METRICS_PATH,
  METRIC_COLUMN_ORDER,
  METRIC_LABELS,
  PER_DIM_LABELS,
  TRACK_LABELS,
} from './config.js';
import { openHistory } from './history-dialog.js';
import { escapeHtml, fmtNumber } from './utils.js';

// ---------------------------------------------------------------
// DOM references
// ---------------------------------------------------------------
const bmContent = document.getElementById('bm-content');
const bmSystemFilter = document.getElementById('bm-system-filter');
const bmTrackFilter = document.getElementById('bm-track-filter');
const bmMetricFilter = document.getElementById('bm-metric-filter');
const bmMetricSummary = document.getElementById('bm-metric-summary');
const bmMetricOptions = document.getElementById('bm-metric-options');
const bmMetricAll = document.getElementById('bm-metric-all');

// ---------------------------------------------------------------
// State
// ---------------------------------------------------------------
let loadedOnce = false; // true once the table has been loaded (reset on failure)
let allEntries = [];    // every entry from the JSON, before filtering
const hiddenMetrics = new Set(); // metrics unticked by the user; the rest are shown

// ---------------------------------------------------------------
// Data normalization
// ---------------------------------------------------------------

function toEntry(id, entry) {
  const e = entry || {};
  return {
    id,
    system: e.system !== undefined ? String(e.system) : '',
    track: e.track !== undefined ? String(e.track) : '',
    submissionId: e.submission_id ? String(e.submission_id) : '',
    diverged: e.diverged === true,
    metrics: e.metrics || {},
    metadata: e.metadata || {},
  };
}

// Accepts either:
//   [ { id, system, track, metrics, metadata }, ... ]
// or:
//   { "run_1": { system, track, metrics, metadata }, ... }
// or a single snapshot:
//   { system, track, metrics, metadata }
// and normalizes all of them into an array of { id, system, track, metrics, metadata }.
function normalizeEntries(json) {
  // Case 1: array of entries.
  if (Array.isArray(json)) {
    return json.map((entry, i) =>
      toEntry(entry && entry.id !== undefined ? String(entry.id) : `#${i}`, entry));
  }

  if (json && typeof json === 'object') {
    // Case 2: single snapshot (no id, has metrics directly) — wrap as one entry.
    if (json.metrics && !Object.values(json).every((v) => v && typeof v === 'object')) {
      return [toEntry('#0', json)];
    }

    // Case 3: dict keyed by submission id.
    return Object.entries(json).map(([id, entry]) => toEntry(id, entry));
  }

  return [];
}

// ---------------------------------------------------------------
// Filters
// ---------------------------------------------------------------

// Rebuild a filter dropdown from the values present in the data, keeping the
// previous selection if it is still valid.
function populateFilter(select, allLabel, values, labels = {}) {
  const options = [...new Set(values.filter((v) => v !== ''))].sort();
  const current = select.value;

  select.innerHTML = `<option value="">${allLabel}</option>` +
    options.map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(labels[v] || v)}</option>`).join('');
  select.value = options.includes(current) ? current : '';
}

function populateFilters() {
  populateFilter(bmSystemFilter, 'All systems', allEntries.map((e) => e.system));
  populateFilter(bmTrackFilter, 'All tracks', allEntries.map((e) => e.track), TRACK_LABELS);
}

// Entries left by the system and track filters.
function visibleEntries() {
  const system = bmSystemFilter.value;
  const track = bmTrackFilter.value;
  return allEntries.filter((e) => (!system || e.system === system) && (!track || e.track === track));
}

const metricLabel = (key) => METRIC_LABELS[key] || PER_DIM_LABELS[key] || key;

// One checkbox per metric that has a value in the visible entries.
function renderMetricOptions(keys) {
  bmMetricOptions.innerHTML = keys.map((key) =>
    `<label class="bm-metrics__option"><input type="checkbox" value="${escapeHtml(key)}"` +
    `${hiddenMetrics.has(key) ? '' : ' checked'}>${escapeHtml(metricLabel(key))}</label>`).join('');
}

// ---------------------------------------------------------------
// Table rendering
// ---------------------------------------------------------------

const isMissing = (v) => v === undefined || v === null;

// Work out which columns to show: known scalar metrics first (in the
// preferred order), then any other scalar metrics, then per-dimension ones.
// A metric that is null/missing in every visible entry gets no column.
function buildColumns(entries) {
  const scalarSeen = new Set();
  const perDimSeen = new Set();

  entries.forEach(({ metrics }) => {
    Object.entries(metrics).forEach(([key, val]) => {
      if (isMissing(val)) return;
      if (key.endsWith('_per_dim')) perDimSeen.add(key);
      else scalarSeen.add(key);
    });
  });

  const scalarCols = [
    ...METRIC_COLUMN_ORDER.filter((k) => scalarSeen.has(k)),
    ...[...scalarSeen].filter((k) => !METRIC_COLUMN_ORDER.includes(k)),
  ];
  const perDimCols = [...perDimSeen];

  return { scalarCols, perDimCols };
}

// Tooltip text for the ID cell, built from the entry's metadata.
function metadataTooltip(metadata) {
  if (!Object.keys(metadata).length) return '';
  const text = Object.entries(metadata)
    .map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(', ') : v}`)
    .join('\n');
  return escapeHtml(text);
}

// "Script | Hyperparameters" download links for a submission. Runs that were
// saved before submission ids existed have no files to offer.
function filesCell(submissionId) {
  if (!submissionId) return '<td>—</td>';
  const base = `/download-submission?id=${encodeURIComponent(submissionId)}`;
  return `<td class="bm-table__files">` +
    `<a class="bm-link" href="${base}&file=script" download>Script</a>` +
    `<a class="bm-link" href="${base}&file=hparams" download>Hparams</a></td>`;
}

// Button that opens the training history of a submission.
function trainingCell(submissionId) {
  if (!submissionId) return '<td>—</td>';
  return `<td><button type="button" class="secondary-btn bm-table__btn" ` +
    `data-submission="${escapeHtml(submissionId)}">View</button></td>`;
}

function renderTable(entries, columns) {
  if (!entries.length) {
    bmContent.innerHTML = '<div class="bm-empty">No submissions match these filters.</div>';
    return;
  }

  const shown = (key) => !hiddenMetrics.has(key);
  const scalarCols = columns.scalarCols.filter(shown);
  const perDimCols = columns.perDimCols.filter(shown);

  // Header row.
  let html = '<div class="bm-table-wrap"><table class="bm-table"><thead><tr>';
  html += '<th>ID</th><th>System</th><th>Track</th>';
  [...scalarCols, ...perDimCols].forEach((key) => {
    html += `<th>${escapeHtml(metricLabel(key))}</th>`;
  });
  html += '<th>Files</th><th>Training</th></tr></thead><tbody>';

  // One row per entry.
  entries.forEach(({ id, system, track, submissionId, diverged, metrics, metadata }) => {
    const title = metadataTooltip(metadata);
    html += `<tr><td class="bm-table__id" ${title ? `title="${title}"` : ''}>${escapeHtml(id)}${diverged ? ' (diverged)' : ''}</td>`;
    html += `<td>${system ? escapeHtml(system) : '—'}</td>`;
    html += `<td>${track ? escapeHtml(TRACK_LABELS[track] || track) : '—'}</td>`;

    // Metrics that do not apply to the entry's track are null -> "—".
    scalarCols.forEach((key) => {
      const val = metrics[key];
      html += `<td>${isMissing(val) ? '—' : escapeHtml(fmtNumber(val))}</td>`;
    });

    // Per-dimension metrics are arrays, shown as "a / b / c".
    perDimCols.forEach((key) => {
      const val = metrics[key];
      html += `<td>${Array.isArray(val) ? escapeHtml(val.map(fmtNumber).join(' / ')) : '—'}</td>`;
    });

    html += filesCell(submissionId);
    html += trainingCell(submissionId);
    html += '</tr>';
  });

  html += '</tbody></table></div>';
  bmContent.innerHTML = html;
}

// Apply every filter to the loaded entries. The checkboxes are left alone when
// one of them caused the change, so it keeps the keyboard focus.
function refreshTable({ keepOptions = false } = {}) {
  const entries = visibleEntries();
  const columns = buildColumns(entries);
  const keys = [...columns.scalarCols, ...columns.perDimCols];

  if (!keepOptions) renderMetricOptions(keys);
  const count = keys.filter((key) => !hiddenMetrics.has(key)).length;
  bmMetricSummary.textContent = `${count} of ${keys.length} shown`;
  renderTable(entries, columns);
}

function renderMetrics(json) {
  allEntries = normalizeEntries(json);

  populateFilters();
  refreshTable();
  if (!allEntries.length) {
    bmContent.innerHTML = '<div class="bm-empty">No submissions found in this file.</div>';
  }
}

// ---------------------------------------------------------------
// Loading
// ---------------------------------------------------------------
async function loadBenchmarkMetrics() {
  // On a refresh, the current table stays visible until the new one arrives.
  if (!loadedOnce) bmContent.innerHTML = '<div class="bm-empty">Loading metrics…</div>';

  try {
    const res = await fetch(BENCHMARK_METRICS_PATH);
    if (res.status === 404) { // the file is created by the first evaluation
      bmContent.innerHTML = '<div class="bm-empty">No results yet. Add a submission to see its metrics here.</div>';
      return;
    }
    if (!res.ok) {
      throw new Error(`Server responded with ${res.status}`);
    }
    renderMetrics(await res.json());
    loadedOnce = true;
  } catch (err) {
    loadedOnce = false;
    bmContent.innerHTML = `<div class="bm-error">Could not load metrics: ${escapeHtml(err.message)}</div>`;
  }
}

// ---------------------------------------------------------------
// Public API
// ---------------------------------------------------------------

// Called once at startup: re-render the table when a filter changes, and open
// the training history of a run from its button.
export function initMetricsTab() {
  bmSystemFilter.addEventListener('change', () => refreshTable());
  bmTrackFilter.addEventListener('change', () => refreshTable());

  bmMetricOptions.addEventListener('change', (e) => {
    if (e.target.checked) hiddenMetrics.delete(e.target.value);
    else hiddenMetrics.add(e.target.value);
    refreshTable({ keepOptions: true });
  });
  bmMetricAll.addEventListener('click', () => {
    hiddenMetrics.clear();
    refreshTable();
  });
  // Close the list of metrics like a normal dropdown.
  document.addEventListener('click', (e) => {
    if (!bmMetricFilter.contains(e.target)) bmMetricFilter.open = false;
  });
  bmMetricFilter.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    bmMetricFilter.open = false;
    bmMetricSummary.focus();
  });

  // The table is rebuilt on every change, so listen on its container.
  bmContent.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-submission]');
    const entry = btn && allEntries.find((x) => x.submissionId === btn.dataset.submission);
    if (entry) openHistory(entry);
  });
}

// Called each time the section is shown. Always fetches, so that runs finished
// since the last visit appear.
export function ensureMetricsLoaded() {
  loadBenchmarkMetrics();
}
