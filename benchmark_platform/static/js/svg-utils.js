// svg-utils.js — helpers shared by the charts (loss-chart.js, compare-charts.js).

const NS = 'http://www.w3.org/2000/svg';

// Create an SVG element, optionally with a parent and a text content.
export function el(name, attrs, parent, text) {
  const node = document.createElementNS(NS, name);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  if (text !== undefined) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}

// Short form of a value for axes and labels.
export function fmtLoss(v) {
  if (v === null || v === undefined) return 'not finite';
  if (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e4)) return v.toExponential(2);
  return String(Number(v.toPrecision(4)));
}

// Round values (1, 2 or 5 times a power of ten) covering [lo, hi].
export function linearTicks(lo, hi, count) {
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const size = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw * 0.999);
  const ticks = [];
  for (let i = Math.ceil(lo / size); i * size <= hi * (1 + 1e-9); i += 1) ticks.push(i * size);
  return ticks;
}

// Powers of ten in [lo, hi], with 2 and 5 times each one when the range is short.
export function logTicks(lo, hi) {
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
