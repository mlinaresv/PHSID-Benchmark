// compare-charts.js — the bar charts of the "Compare runs" dialog (SVG).
//
// They take a list of series, one per run:
//   { label, slot, diverged, metrics: { <metric>: value|null } }
// where slot picks the color and the marker shape of the run.

import { RUN_COLORS } from './config.js';
import { el, fmtLoss, logTicks } from './svg-utils.js';
import { isMissing, metricLabel } from './utils.js';

const BAR_SLOT = 54;  // smallest width per bar, so the values above do not collide
const BAR_PAD = { top: 22, right: 6, bottom: 24, left: 58 };
const BAR_HEIGHT = 210;

// ---------------------------------------------------------------
// Markers: one shape per slot, so a run is not identified by color alone
// ---------------------------------------------------------------
const polygon = (n, r, turn) => Array.from({ length: n }, (_, i) => {
  const a = ((i / n) + turn) * 2 * Math.PI - Math.PI / 2;
  return `${(r * Math.cos(a)).toFixed(2)},${(r * Math.sin(a)).toFixed(2)}`;
}).join(' ');

const SHAPES = [
  null,                // circle
  polygon(4, 6, 0.125), // square
  polygon(3, 6.5, 0),   // triangle
  polygon(4, 6.5, 0),   // diamond
  polygon(3, 6.5, 0.5), // triangle pointing down
  polygon(5, 6, 0),     // pentagon
];

export function drawMarker(parent, slot, x, y) {
  const attrs = { class: 'compare__marker', fill: RUN_COLORS[slot], transform: `translate(${x} ${y})` };
  if (SHAPES[slot]) el('polygon', { ...attrs, points: SHAPES[slot] }, parent);
  else el('circle', { ...attrs, r: 4.5 }, parent);
}

// ---------------------------------------------------------------
// Shared pieces
// ---------------------------------------------------------------
function addTooltip(container) {
  const tooltip = document.createElement('div');
  tooltip.className = 'loss-chart__tooltip compare__tooltip';
  tooltip.hidden = true;
  container.appendChild(tooltip);
  return {
    show(text, x, y) {
      tooltip.textContent = text;
      tooltip.hidden = false;
      const half = tooltip.offsetWidth / 2;
      tooltip.style.left = `${Math.max(half, Math.min(x, container.clientWidth - half))}px`;
      tooltip.style.top = `${y}px`;
    },
    hide() { tooltip.hidden = true; },
  };
}

const valueText = (s, key) => {
  if (!isMissing(s.metrics[key])) return fmtLoss(s.metrics[key]);
  return s.diverged ? 'no value (diverged)' : 'no value';
};

// ---------------------------------------------------------------
// Bar charts: one panel per metric, one bar per run, on a logarithmic axis
// ---------------------------------------------------------------

// Range of the axis, or null when no value is positive. It starts at a power of ten
// clearly below the smallest value, so that every bar has a visible height.
export function logRange(values) {
  const positive = values.filter((v) => !isMissing(v) && v > 0);
  if (!positive.length) return null;
  const min = Math.min(...positive);
  let from = Math.floor(Math.log10(min));
  if (min < 1.5 * 10 ** from) from -= 1;
  return [10 ** from, Math.max(...positive)];
}

function drawBarPanel(panel, series, key) {
  const minWidth = BAR_PAD.left + BAR_PAD.right + series.length * BAR_SLOT;
  const width = Math.max(panel.clientWidth, minWidth);
  const values = series.map((s) => s.metrics[key]);
  const svg = el('svg', { width, height: BAR_HEIGHT, role: 'img',
    'aria-label': `${metricLabel(key)}. ${series.map((s) => `${s.label}: ${valueText(s, key)}`).join(', ')}.` });
  panel.appendChild(svg);

  const plotW = width - BAR_PAD.left - BAR_PAD.right;
  const plotH = BAR_HEIGHT - BAR_PAD.top - BAR_PAD.bottom;
  const bottom = BAR_PAD.top + plotH;
  const range = logRange(values);
  // A logarithmic axis has no place for 0: it gets its value on the axis and no bar.
  const y = (v) => (v > 0 ? bottom - (Math.log10(v / range[0]) / Math.log10(range[1] / range[0])) * plotH : bottom);

  (range ? logTicks(...range) : []).forEach((t) => {
    el('line', { class: 'loss-chart__grid', x1: BAR_PAD.left, x2: width - BAR_PAD.right, y1: y(t), y2: y(t) }, svg);
    el('text', { class: 'loss-chart__tick', x: BAR_PAD.left - 8, y: y(t) + 4, 'text-anchor': 'end' }, svg, fmtLoss(t));
  });
  el('line', { class: 'loss-chart__axis', x1: BAR_PAD.left, x2: width - BAR_PAD.right, y1: bottom, y2: bottom }, svg);

  const tooltip = addTooltip(panel);
  const slotW = plotW / series.length;
  const barW = Math.min(36, slotW * 0.62);
  series.forEach((s, i) => {
    const mid = BAR_PAD.left + slotW * (i + 0.5);
    const v = values[i];
    const g = el('g', { 'data-slot': s.slot }, svg);
    if (!isMissing(v) && v > 0) {
      const h = bottom - y(v);
      const r = Math.min(4, h);
      el('path', {
        fill: RUN_COLORS[s.slot],
        d: `M${mid - barW / 2} ${bottom}v${-(h - r)}q0 ${-r} ${r} ${-r}h${barW - 2 * r}q${r} 0 ${r} ${r}v${h - r}z`,
      }, g);
    }
    el('text', { class: 'compare__value', x: mid, y: (isMissing(v) ? bottom : y(v)) - 6, 'text-anchor': 'middle' }, g, isMissing(v) ? '—' : fmtLoss(v));
    // A name that does not fit is replaced by the marker of the run in the legend.
    if (s.label.length > 8) drawMarker(g, s.slot, mid, bottom + 13);
    else el('text', { class: 'loss-chart__tick', x: mid, y: bottom + 17, 'text-anchor': 'middle' }, g, s.label);

    const hit = el('rect', { x: mid - slotW / 2, y: 0, width: slotW, height: BAR_HEIGHT, fill: 'transparent' }, g);
    hit.addEventListener('pointerenter', () => {
      const exact = isMissing(v) ? valueText(s, key) : String(Number(v.toPrecision(8)));
      tooltip.show(`${s.label}: ${exact}`, mid, 0);
    });
    hit.addEventListener('pointerleave', () => tooltip.hide());
  });
}

export function drawBars(container, series, metrics) {
  container.innerHTML = '';
  if (!container.clientWidth) return; // hidden
  const minWidth = Math.max(220, BAR_PAD.left + BAR_PAD.right + series.length * BAR_SLOT);
  container.style.gridTemplateColumns = `repeat(auto-fill, minmax(min(100%, ${minWidth}px), 1fr))`;

  const panels = metrics.map((key) => {
    const figure = document.createElement('div');
    const title = document.createElement('div');
    title.className = 'compare__panel-title';
    title.textContent = metricLabel(key);
    const panel = document.createElement('div');
    panel.className = 'compare__panel';
    figure.append(title, panel);
    container.appendChild(figure);
    return panel;
  });
  // Drawn once every panel is in place, so that their widths are final.
  panels.forEach((panel, i) => drawBarPanel(panel, series, metrics[i]));
}
