// compare-charts.js — the two charts of the "Compare runs" dialog (SVG).
//
// Both take a list of series, one per run:
//   { label, slot, diverged, metrics: { <metric>: value|null } }
// where slot picks the color and the marker shape of the run.

import { RUN_COLORS } from './config.js';
import { el, fmtLoss, linearTicks } from './svg-utils.js';
import { isMissing, metricLabel } from './utils.js';

const BAR_SLOT = 54;  // smallest width per bar, so the values above do not collide
const BAR_PAD = { top: 22, right: 6, bottom: 24, left: 58 };
const BAR_HEIGHT = 210;
const RADAR_HEIGHT = 380;
const RINGS = [0.25, 0.5, 0.75, 1];

// Score of every run on every metric: best value / value of the run, so that the
// best run gets 1. All the metrics are errors: lower is better. Missing values
// give null. When the best value is 0, it gets 1 and any other value gets 0.
export function scores(series, metrics) {
  const best = {};
  metrics.forEach((key) => {
    const values = series.map((s) => s.metrics[key]).filter((v) => !isMissing(v));
    best[key] = values.length ? Math.min(...values) : null;
  });
  return series.map((s) => {
    const out = {};
    metrics.forEach((key) => {
      const v = s.metrics[key];
      if (isMissing(v)) out[key] = null;
      else out[key] = v === best[key] ? 1 : best[key] / v;
    });
    return out;
  });
}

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

// Break a metric name into lines of at most `width` characters.
function wrap(text, width) {
  const lines = [''];
  text.split(' ').forEach((word) => {
    const joined = `${lines[lines.length - 1]} ${word}`.trim();
    if (joined.length <= width) lines[lines.length - 1] = joined;
    else lines.push(word);
  });
  return lines.filter(Boolean);
}

// ---------------------------------------------------------------
// Radar chart
// ---------------------------------------------------------------
export function drawRadar(container, series, metrics) {
  container.innerHTML = '';
  const width = container.clientWidth;
  if (!width) return; // hidden

  const svg = el('svg', { width, height: RADAR_HEIGHT, role: 'img',
    'aria-label': `Radar chart of ${metrics.length} metrics for ${series.map((s) => s.label).join(', ')}. The values are in the bar charts below.` });
  container.appendChild(svg);

  const n = metrics.length;
  const cx = width / 2;
  const cy = RADAR_HEIGHT / 2 + 8;
  const radius = Math.max(60, Math.min(RADAR_HEIGHT / 2 - 48, width / 2 - 110));
  const angle = (i) => (i / n) * 2 * Math.PI - Math.PI / 2;
  const at = (i, r) => [cx + r * radius * Math.cos(angle(i)), cy + r * radius * Math.sin(angle(i))];
  const join = (points) => points.map((p) => p.map((v) => v.toFixed(1)).join(',')).join(' ');

  // Rings, axes and metric names.
  RINGS.forEach((r) => {
    el('polygon', { class: 'compare__ring', points: join(metrics.map((_, i) => at(i, r))) }, svg);
  });
  metrics.forEach((key, i) => {
    const [x, y] = at(i, 1);
    el('line', { class: 'compare__ring', x1: cx, y1: cy, x2: x, y2: y }, svg);
    const cos = Math.cos(angle(i));
    const sin = Math.sin(angle(i));
    const side = Math.abs(cos) < 0.1 ? 'middle' : (cos > 0 ? 'start' : 'end');
    const lines = wrap(metricLabel(key), side === 'middle' ? 30 : 16);
    const lx = x + 14 * cos;
    // First baseline: above the top axis, below the bottom one, centered at the sides.
    const ly = y + 14 * sin + 4 + ((sin - 1) / 2) * 14 * (lines.length - 1);
    lines.forEach((line, k) => {
      el('text', { class: 'loss-chart__tick', x: lx, y: ly + 14 * k, 'text-anchor': side }, svg, line);
    });
  });

  // One outline per run, broken at the metrics without a value.
  const all = scores(series, metrics);
  series.forEach((s, k) => {
    const color = RUN_COLORS[s.slot];
    const g = el('g', { 'data-slot': s.slot }, svg);
    const points = metrics.map((key, i) => (all[k][key] === null ? null : at(i, all[k][key])));
    if (points.every(Boolean)) {
      el('polygon', { class: 'compare__outline', points: join(points), stroke: color, fill: color }, g);
    } else {
      points.forEach((p, i) => {
        const next = points[(i + 1) % n];
        if (p && next) el('polyline', { class: 'compare__outline', points: join([p, next]), stroke: color, fill: 'none' }, g);
      });
    }
    points.forEach((p) => p && drawMarker(g, s.slot, p[0], p[1]));
  });

  // Ring values, halfway between the first two axes and over the outlines. Only
  // two of them: with three metrics the rings are close together there.
  [0.5, 1].forEach((r) => {
    const [a, b] = [at(0, r), at(1, r)];
    el('text', { class: 'loss-chart__tick compare__ring-label', x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2 + 4, 'text-anchor': 'middle' }, svg, r);
  });

  // Tooltip of the axis nearest to the pointer, with every run: markers overlap
  // too often to point at a single one.
  const cursor = el('line', { class: 'loss-chart__cursor', x1: cx, y1: cy, visibility: 'hidden' }, svg);
  const tooltip = addTooltip(container);
  const hide = () => {
    cursor.setAttribute('visibility', 'hidden');
    tooltip.hide();
  };
  svg.addEventListener('pointermove', (e) => {
    const box = svg.getBoundingClientRect();
    const dx = e.clientX - box.left - cx;
    const dy = e.clientY - box.top - cy;
    if (Math.hypot(dx, dy) > radius + 40) {
      hide();
      return;
    }
    const turn = (Math.atan2(dy, dx) + Math.PI / 2) / (2 * Math.PI);
    const i = ((Math.round(turn * n) % n) + n) % n;
    const [x, y] = at(i, 1);
    cursor.setAttribute('x2', x);
    cursor.setAttribute('y2', y);
    cursor.setAttribute('visibility', 'visible');
    const rows = series.map((s, k) => {
      const score = all[k][metrics[i]];
      return `${s.label}: ${score === null ? '' : `score ${score.toFixed(2)} · `}${valueText(s, metrics[i])}`;
    });
    tooltip.show([metricLabel(metrics[i]), ...rows].join('\n'), cx + dx, cy + dy + 18);
  });
  svg.addEventListener('pointerleave', hide);
}

// ---------------------------------------------------------------
// Bar charts: one panel per metric, one bar per run
// ---------------------------------------------------------------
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
  const max = Math.max(0, ...values.filter((v) => !isMissing(v)));
  const y = (v) => bottom - (max ? v / max : 0) * plotH;

  (max ? linearTicks(0, max, 3) : [0]).forEach((t) => {
    el('line', { class: t === 0 ? 'loss-chart__axis' : 'loss-chart__grid', x1: BAR_PAD.left, x2: width - BAR_PAD.right, y1: y(t), y2: y(t) }, svg);
    el('text', { class: 'loss-chart__tick', x: BAR_PAD.left - 8, y: y(t) + 4, 'text-anchor': 'end' }, svg, fmtLoss(t));
  });

  const tooltip = addTooltip(panel);
  const slotW = plotW / series.length;
  const barW = Math.min(36, slotW * 0.62);
  series.forEach((s, i) => {
    const mid = BAR_PAD.left + slotW * (i + 0.5);
    const v = values[i];
    const g = el('g', { 'data-slot': s.slot }, svg);
    if (!isMissing(v) && v > 0) {
      const h = Math.max(bottom - y(v), 1); // a tiny value still shows as a line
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
