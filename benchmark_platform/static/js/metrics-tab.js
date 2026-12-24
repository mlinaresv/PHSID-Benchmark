
// metrics-tab.js — the "Results" section.
//
// Loads a metrics JSON (see BENCHMARK_METRICS_PATH in config.js), normalizes
// it into a list of entries, and renders it as a table that can be filtered
// by system.

import {
  BENCHMARK_METRICS_PATH,
  METRIC_COLUMN_ORDER,
  METRIC_LABELS,
  PER_DIM_LABELS,
  TRACK_LABELS,
} from './config.js';
import { escapeHtml, fmtNumber } from './utils.js';

// ---------------------------------------------------------------
// DOM references
// ---------------------------------------------------------------
const bmContent = document.getElementById('bm-content');
const bmSystemFilter = document.getElementById('bm-system-filter');

// ---------------------------------------------------------------
// State
// ---------------------------------------------------------------
let loadedOnce = false; // true once the table has been loaded (reset on failure)
let allEntries = [];    // every entry from the JSON, before filtering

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
// System filter
// ---------------------------------------------------------------

// Rebuild the filter dropdown from the systems present in the data,
// keeping the previous selection if it is still valid.
function populateSystemFilter(entries) {
  const systems = [...new Set(entries.map((e) => e.system).filter((s) => s !== ''))].sort();
  const current = bmSystemFilter.value;

  bmSystemFilter.innerHTML = '<option value="">All systems</option>' +
    systems.map((s) => `<option value="${escapeHtml(s)}">${escapeHtml(s)}</option>`).join('');

  if (systems.includes(current)) {
    bmSystemFilter.value = current;
  }
}

function filterEntries(entries, system) {
  if (!system) return entries;
  return entries.filter((e) => e.system === system);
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

function renderTable(entries) {
  if (!entries.length) {
    bmContent.innerHTML = '<div class="bm-empty">No submissions match this filter.</div>';
    return;
  }

  const { scalarCols, perDimCols } = buildColumns(entries);

  // Header row.
  let html = '<div class="bm-table-wrap"><table class="bm-table"><thead><tr>';
  html += '<th>ID</th><th>System</th><th>Track</th>';
  scalarCols.forEach((key) => {
    html += `<th>${escapeHtml(METRIC_LABELS[key] || key)}</th>`;
  });
  perDimCols.forEach((key) => {
    html += `<th>${escapeHtml(PER_DIM_LABELS[key] || key)}</th>`;
  });
  html += '<th>Files</th></tr></thead><tbody>';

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
    html += '</tr>';
  });

  html += '</tbody></table></div>';
  bmContent.innerHTML = html;
}

function renderMetrics(json) {
  allEntries = normalizeEntries(json);

  if (!allEntries.length) {
    bmSystemFilter.innerHTML = '<option value="">All systems</option>';
    bmContent.innerHTML = '<div class="bm-empty">No submissions found in this file.</div>';
    return;
  }

  populateSystemFilter(allEntries);
  renderTable(filterEntries(allEntries, bmSystemFilter.value));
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

// Called once at startup: re-render the table when the filter changes.
export function initMetricsTab() {
  bmSystemFilter.addEventListener('change', () => {
    renderTable(filterEntries(allEntries, bmSystemFilter.value));
  });
}

// Called each time the section is shown. Always fetches, so that runs finished
// since the last visit appear.
export function ensureMetricsLoaded() {
  loadBenchmarkMetrics();
}
