// loss-chart.js — line chart of a value per optimizer step (SVG): the training
// loss by default, also used for the learning rate.
//
// createLossChart(container, options) returns { render(points, totalSteps) },
// where points is [[step, value|null], ...]. The value axis is logarithmic while
// every value is positive, and linear otherwise or with the option linear: true.

const NS = 'http://www.w3.org/2000/svg';
const HEIGHT = 300;
const PAD = { top: 14, right: 16, bottom: 40, left: 66 };

function el(name, attrs, parent, text) {
  const node = document.createElementNS(NS, name);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  if (text !== undefined) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}

export function fmtLoss(v) {
  if (v === null || v === undefined) return 'not finite';
  if (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e4)) return v.toExponential(2);
  return String(Number(v.toPrecision(4)));
}

// Round values (1, 2 or 5 times a power of ten) covering [lo, hi].
function linearTicks(lo, hi, count) {
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const size = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw * 0.999);
  const ticks = [];
  for (let i = Math.ceil(lo / size); i * size <= hi * (1 + 1e-9); i += 1) ticks.push(i * size);
  return ticks;
}

function logTicks(lo, hi) {
  const from = Math.floor(Math.log10(lo));
  const to = Math.ceil(Math.log10(hi));
  const mults = to - from <= 2 ? [1, 2, 5] : [1];
  const every = Math.ceil((to - from) / 6);
  const ticks = [];
  for (let e = from; e <= to; e += every) {
    mults.forEach((m) => ticks.push(m * 10 ** e));
  }
  return ticks.filter((t) => t >= lo && t <= hi);
}

// Keep the lowest and highest loss of each pixel column, so long runs stay
// fast to draw and no spike is lost. Non-finite losses are kept as gaps.
function thin(points, maxStep, columns) {
  if (points.length <= columns * 2) return points;
  const out = [];
  let col = -1;
  let group = [];
  const flush = () => {
    const finite = group.filter((p) => p[1] !== null);
    if (finite.length < group.length) out.push([group[0][0], null]);
    if (!finite.length) return;
    const min = finite.reduce((a, b) => (b[1] < a[1] ? b : a));
    const max = finite.reduce((a, b) => (b[1] > a[1] ? b : a));
    out.push(...(min[0] <= max[0] ? [min, max] : [max, min]));
  };
  points.forEach((p) => {
    const c = Math.floor((p[0] / maxStep) * columns);
    if (c !== col) {
      if (group.length) flush();
      group = [];
      col = c;
    }
    group.push(p);
  });
  flush();
  return out;
}

export function createLossChart(container, {
  label = 'Loss',                // axis title and tooltip
  description = 'Training loss', // for screen readers
  missing = 'not finite',        // shown in place of a null value
  linear = false,
} = {}) {
  const fmtValue = (v) => (v === null ? missing : fmtLoss(v));
  let points = [];
  let totalSteps = null;
  let pointerX = null; // pointer position inside the chart, null when outside

  const svg = el('svg', { class: 'loss-chart__svg', height: HEIGHT, role: 'img' });
  const tooltip = document.createElement('div');
  tooltip.className = 'loss-chart__tooltip';
  tooltip.hidden = true;
  container.append(svg, tooltip);

  function draw() {
    const width = container.clientWidth;
    svg.innerHTML = '';
    tooltip.hidden = true;
    const values = points.map((p) => p[1]).filter((v) => v !== null);
    if (!width || !values.length) return; // hidden section, or nothing to plot
    svg.setAttribute('width', width);

    const plotW = width - PAD.left - PAD.right;
    const plotH = HEIGHT - PAD.top - PAD.bottom;
    const last = points[points.length - 1];
    // Fixed to the full run, so the empty part of the plot is what is left to do.
    const maxStep = Math.max(totalSteps || 0, last[0], 1);

    let lo = values.reduce((a, b) => Math.min(a, b));
    let hi = values.reduce((a, b) => Math.max(a, b));
    const log = !linear && lo > 0;
    if (log) {
      lo /= 1.3;
      hi *= 1.3;
    } else {
      const margin = (hi - lo) * 0.05 || Math.abs(hi) * 0.1 || 1;
      lo -= margin;
      hi += margin;
    }
    const scale = log ? Math.log10 : (v) => v;
    const x = (step) => PAD.left + (step / maxStep) * plotW;
    const y = (v) => PAD.top + (1 - (scale(v) - scale(lo)) / (scale(hi) - scale(lo))) * plotH;
    const bottom = PAD.top + plotH;

    svg.setAttribute('aria-label',
      `${description} per optimizer step. Step ${last[0]} of ${maxStep}, ${label.toLowerCase()} ${fmtValue(last[1])}.`);

    // Grid, ticks and axis titles.
    (log ? logTicks(lo, hi) : linearTicks(lo, hi, 5)).forEach((t) => {
      el('line', { class: 'loss-chart__grid', x1: PAD.left, x2: width - PAD.right, y1: y(t), y2: y(t) }, svg);
      el('text', { class: 'loss-chart__tick', x: PAD.left - 8, y: y(t) + 4, 'text-anchor': 'end' }, svg, fmtLoss(t));
    });
    linearTicks(0, maxStep, Math.max(2, Math.floor(plotW / 110)))
      .filter(Number.isInteger)
      .forEach((t) => {
        el('text', { class: 'loss-chart__tick', x: x(t), y: bottom + 17, 'text-anchor': 'middle' }, svg, t);
      });
    el('line', { class: 'loss-chart__axis', x1: PAD.left, x2: width - PAD.right, y1: bottom, y2: bottom }, svg);
    el('text', { class: 'loss-chart__tick', x: PAD.left + plotW / 2, y: HEIGHT - 4, 'text-anchor': 'middle' }, svg, 'Optimizer step');
    el('text', {
      class: 'loss-chart__tick', 'text-anchor': 'middle',
      transform: `translate(12 ${PAD.top + plotH / 2}) rotate(-90)`,
    }, svg, log ? `${label} (log scale)` : label);

    // Line, broken where the value is not finite.
    let path = '';
    let pen = 'M';
    thin(points, maxStep, Math.floor(plotW)).forEach(([step, v]) => {
      if (v === null) {
        pen = 'M';
        return;
      }
      path += `${pen}${x(step).toFixed(1)} ${y(v).toFixed(1)}`;
      pen = 'L';
    });
    el('path', { class: 'loss-chart__line', d: path }, svg);

    // Marker on the hovered step, or on the latest one.
    let marked = last;
    if (pointerX !== null) {
      const step = ((pointerX - PAD.left) / plotW) * maxStep;
      let a = 0;
      let b = points.length - 1;
      while (a < b) { // first point at or after the pointer
        const mid = (a + b) >> 1;
        if (points[mid][0] < step) a = mid + 1;
        else b = mid;
      }
      if (a > 0 && step - points[a - 1][0] < points[a][0] - step) a -= 1;
      marked = points[a];
      const px = x(marked[0]);
      el('line', { class: 'loss-chart__cursor', x1: px, x2: px, y1: PAD.top, y2: bottom }, svg);
      tooltip.textContent = `Step ${marked[0]} · ${label.toLowerCase()} ${fmtValue(marked[1])}`;
      tooltip.hidden = false;
      const half = tooltip.offsetWidth / 2;
      tooltip.style.left = `${Math.min(Math.max(px, half), width - half)}px`;
    }
    if (marked[1] !== null) {
      el('circle', { class: 'loss-chart__dot', cx: x(marked[0]), cy: y(marked[1]), r: 4 }, svg);
    }
  }

  svg.addEventListener('pointermove', (e) => {
    pointerX = e.clientX - svg.getBoundingClientRect().left;
    draw();
  });
  svg.addEventListener('pointerleave', () => {
    pointerX = null;
    draw();
  });
  // Also fires when the section becomes visible again.
  new ResizeObserver(draw).observe(container);

  return {
    render(newPoints, newTotal) {
      points = newPoints;
      totalSteps = newTotal;
      draw();
    },
  };
}
