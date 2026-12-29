// phase-plot.js — trajectories of a system with two states in phase space (SVG).
//
// createPhasePlot(container, { trajectories, labels }) draws one line per
// trajectory ({ run_id, x: [[x1, x2], ...] }), with a marker at its start.
// labels are the names of the two axes. Returns { highlight(index|null) }.

import { RUN_COLORS } from './config.js';
import { drawMarker } from './compare-charts.js';
import { el, fmtLoss, linearTicks } from './svg-utils.js';

const HEIGHT = 400;
const PAD = { top: 14, right: 16, bottom: 42, left: 62 };

// Lowest and highest value of one state, with a margin.
function range(trajectories, k) {
  let lo = Infinity;
  let hi = -Infinity;
  trajectories.forEach(({ x }) => x.forEach((p) => {
    lo = Math.min(lo, p[k]);
    hi = Math.max(hi, p[k]);
  }));
  const margin = (hi - lo) * 0.06 || 1;
  return [lo - margin, hi + margin];
}

export function createPhasePlot(container, { trajectories, labels }) {
  const [xLo, xHi] = range(trajectories, 0);
  const [yLo, yHi] = range(trajectories, 1);
  const svg = el('svg', {
    class: 'loss-chart__svg', height: HEIGHT, role: 'img',
    'aria-label': `Phase plot of ${trajectories.length} training trajectories, ${labels[1]} against ${labels[0]}.`,
  }, container);
  let highlighted = null;

  function dim() {
    svg.querySelectorAll('[data-slot]').forEach((g) => {
      g.classList.toggle('is-dimmed', highlighted !== null && Number(g.dataset.slot) !== highlighted);
    });
  }

  function draw() {
    const width = container.clientWidth;
    svg.innerHTML = '';
    if (!width) return; // hidden section
    svg.setAttribute('width', width);

    const plotW = width - PAD.left - PAD.right;
    const plotH = HEIGHT - PAD.top - PAD.bottom;
    const bottom = PAD.top + plotH;
    const x = (v) => PAD.left + ((v - xLo) / (xHi - xLo)) * plotW;
    const y = (v) => bottom - ((v - yLo) / (yHi - yLo)) * plotH;

    linearTicks(xLo, xHi, Math.max(2, Math.floor(plotW / 90))).forEach((t) => {
      el('line', { class: 'loss-chart__grid', x1: x(t), x2: x(t), y1: PAD.top, y2: bottom }, svg);
      el('text', { class: 'loss-chart__tick', x: x(t), y: bottom + 17, 'text-anchor': 'middle' }, svg, fmtLoss(t));
    });
    linearTicks(yLo, yHi, 6).forEach((t) => {
      el('line', { class: 'loss-chart__grid', x1: PAD.left, x2: width - PAD.right, y1: y(t), y2: y(t) }, svg);
      el('text', { class: 'loss-chart__tick', x: PAD.left - 8, y: y(t) + 4, 'text-anchor': 'end' }, svg, fmtLoss(t));
    });
    el('text', { class: 'loss-chart__tick', x: PAD.left + plotW / 2, y: HEIGHT - 4, 'text-anchor': 'middle' }, svg, labels[0]);
    el('text', {
      class: 'loss-chart__tick', 'text-anchor': 'middle',
      transform: `translate(12 ${PAD.top + plotH / 2}) rotate(-90)`,
    }, svg, labels[1]);

    trajectories.forEach((run, i) => {
      const points = run.x.map((p) => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join(' ');
      el('polyline', { class: 'data__line', points, stroke: RUN_COLORS[i % RUN_COLORS.length] },
        el('g', { 'data-slot': i }, svg));
    });
    // On top of every line, so that no start is hidden.
    trajectories.forEach((run, i) => {
      drawMarker(el('g', { 'data-slot': i }, svg), i % RUN_COLORS.length, x(run.x[0][0]), y(run.x[0][1]));
    });
    dim();
  }

  // Also fires when the section becomes visible again.
  new ResizeObserver(draw).observe(container);

  return {
    highlight(index) {
      highlighted = index;
      dim();
    },
  };
}
