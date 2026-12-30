// leaderboard.js — the public leaderboard page. scripts/build_leaderboard.py puts it next
// to the modules of the app that it reuses, and writes leaderboard.json.
//
// Names, descriptions and links come from other people, so they are only ever inserted
// with textContent and setAttribute, never as HTML.

import { TRACK_LABELS } from './config.js';
import { initCompareDialog, openCompare } from './compare-dialog.js';
import { initHparamsDialog, openHparams } from './hparams-dialog.js';
import { initSummaryDialog, openSummary } from './summary-dialog.js';
import { buildColumns, fmtNumber, fmtTime, isMissing, metricLabel } from './utils.js';

const byId = (id) => document.getElementById(id);
const FILES = [['Script', 'train.py'], ['Hparams', 'hparams.yaml'], ['Model', 'model.pth']];

let entries = [];
let sortKey = null; // metric the table is sorted by

function node(tag, { text, className, ...attrs } = {}, ...children) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (className) n.className = className;
  Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
  children.forEach((c) => n.appendChild(c));
  return n;
}

function fillSelect(select, values, labels = {}) {
  const previous = select.value;
  const options = [...new Set(values)].sort();
  select.textContent = '';
  options.forEach((v) => select.appendChild(node('option', { value: v, text: labels[v] || v })));
  select.value = options.includes(previous) ? previous : options[0];
}

// Lowest value first; entries without the metric go last.
export function sorted(list, key) {
  const value = (e) => (isMissing(e.metrics[key]) ? Infinity : e.metrics[key]);
  return [...list].sort((a, b) => (value(a) === value(b) ? 0 : value(a) - value(b)));
}

function methodCell(e) {
  const name = /^https?:\/\//.test(e.link)
    ? node('a', { text: e.id, href: e.link, rel: 'noopener nofollow', target: '_blank' })
    : node('span', { text: e.id });
  const cell = node('td', { className: 'bm-table__id lb-method' }, name);
  if (e.description) cell.appendChild(node('div', { className: 'hint', text: e.description }));
  return cell;
}

function render() {
  const system = byId('lb-system').value;
  const track = byId('lb-track').value;
  const group = entries.filter((e) => e.system === system && e.track === track);
  const { scalarCols } = buildColumns(group);
  if (!scalarCols.includes(sortKey)) [sortKey] = scalarCols;

  const head = node('tr', {}, node('th', { text: '#' }), node('th', { text: 'Method' }), node('th', { text: 'Author' }),
    node('th', { text: 'Submitted' }));
  scalarCols.forEach((key) => {
    const button = node('button', { type: 'button', className: 'lb-sort', text: metricLabel(key) + (key === sortKey ? ' ▲' : '') });
    button.addEventListener('click', () => { sortKey = key; render(); });
    head.appendChild(node('th', key === sortKey ? { 'aria-sort': 'ascending' } : {}, button));
  });
  head.appendChild(node('th', { text: 'Summary' }));
  head.appendChild(node('th', { text: 'Hyperparameters' }));
  head.appendChild(node('th', { text: 'Files' }));

  const body = node('tbody');
  sorted(group, sortKey).forEach((e, i) => {
    const row = node('tr', {}, node('td', { text: String(i + 1) }), methodCell(e), node('td', { text: e.author }),
      node('td', { className: 'bm-table__time', ...fmtTime(e.submitted_at) }));
    scalarCols.forEach((key) => {
      row.appendChild(node('td', { text: isMissing(e.metrics[key]) ? '—' : fmtNumber(e.metrics[key]) }));
    });
    [[openSummary, 'train.py'], [openHparams, 'hparams.yaml']].forEach(([open, file]) => {
      const view = node('button', { type: 'button', className: 'secondary-btn bm-table__btn', text: 'View' });
      view.addEventListener('click', () => open(e, `${e.path}/${file}`));
      row.appendChild(node('td', {}, view));
    });
    const links = FILES.map(([text, file]) => node('a', { text, href: `${e.path}/${file}`, download: '' }));
    row.appendChild(node('td', { className: 'lb-links' }, ...links));
    body.appendChild(row);
  });

  const content = byId('lb-content');
  content.textContent = '';
  content.appendChild(node('div', { className: 'bm-table-wrap' },
    node('table', { className: 'bm-table' }, node('thead', {}, head), body)));
}

function showMessage(text, className = 'bm-empty') {
  byId('lb-content').textContent = '';
  byId('lb-content').appendChild(node('div', { className, text }));
}

function updateTracks() {
  const system = byId('lb-system').value;
  fillSelect(byId('lb-track'), entries.filter((e) => e.system === system).map((e) => e.track), TRACK_LABELS);
  render();
}

export async function start() {
  initCompareDialog();
  initSummaryDialog();
  initHparamsDialog();
  byId('lb-compare').addEventListener('click', () => {
    openCompare(entries, { system: byId('lb-system').value, track: byId('lb-track').value });
  });
  byId('lb-system').addEventListener('change', updateTracks);
  byId('lb-track').addEventListener('change', render);
  try {
    const res = await fetch('leaderboard.json');
    if (!res.ok) throw new Error(`Server responded with ${res.status}`);
    entries = await res.json();
  } catch (err) {
    showMessage(`Could not load the results: ${err.message}`, 'bm-error');
    return;
  }
  if (!entries.length) {
    showMessage('No results yet.');
    return;
  }
  fillSelect(byId('lb-system'), entries.map((e) => e.system));
  updateTracks();
}

start();
