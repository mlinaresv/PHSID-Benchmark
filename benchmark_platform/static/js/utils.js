// utils.js — small helpers shared by several modules.

import { METRIC_COLUMN_ORDER, METRIC_LABELS, PER_DIM_LABELS } from './config.js';

// Escape a string so it can be safely inserted into innerHTML, also inside a quoted attribute.
export function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML.replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
  
  // Format a metric value: integers as-is, floats with 8 decimals,
  // anything non-numeric converted to a string.
  export function fmtNumber(n) {
    if (typeof n !== 'number') return String(n);
    if (Number.isInteger(n)) return String(n);
    return n.toFixed(8);
  }

export const isMissing = (v) => v === undefined || v === null;

export const metricLabel = (key) => METRIC_LABELS[key] || PER_DIM_LABELS[key] || key;

// Work out which columns to show: known scalar metrics first (in the
// preferred order), then any other scalar metrics, then per-dimension ones.
// A metric that is null/missing in every visible entry gets no column.
export function buildColumns(entries) {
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

// A UTC time from the server (ISO 8601) as the date and hour of the visitor, with the
// UTC time to show in a tooltip.
export function fmtTime(iso) {
  const time = new Date(iso || NaN);
  if (Number.isNaN(time.getTime())) return { text: '—', title: 'Not recorded' };
  return {
    text: time.toLocaleString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' }),
    title: `${time.toISOString().slice(0, 16).replace('T', ' ')} UTC`,
  };
}
