// data-tab.js — the "Data" section.
//
// One tab per system of  GET /systems . Each one shows what
// GET /dataset-info?system=<name>  returns: the port-Hamiltonian system, its
// training set and a few training trajectories. The test set is never sent.

import { drawMarker } from './compare-charts.js';
import { createPhasePlot } from './phase-plot.js';
import { el } from './svg-utils.js';
import { escapeHtml, isMissing } from './utils.js';

const systemsBar = document.getElementById('data-systems');
const content = document.getElementById('data-content');

const loaded = {};     // system name -> response of /dataset-info
let systems = null;    // system names, once loaded
let current = null;    // name of the system shown
let chosen = null;     // system to show the next time the section is opened

// ---------------------------------------------------------------
// Formulas (MathML)
// ---------------------------------------------------------------
// Parentheses keep the height of the text, also next to a fraction.
const math = (body, display = '') => `<math${display && ' display="block"'}>${
  body.replace(/<mo>([()])<\/mo>/g, '<mo stretchy="false">$1</mo>')}</math>`;

// An entry such as "0", "-1" or "c".
function mathEntry(entry) {
  const value = entry.replace(/^-/, '');
  const tag = /^[0-9.]+$/.test(value) ? 'mn' : 'mi';
  return `${entry === value ? '' : '<mo>−</mo>'}<${tag}>${escapeHtml(value)}</${tag}>`;
}

function mathMatrix(name, rows) {
  const body = rows.map((row) =>
    `<mtr>${row.map((v) => `<mtd><mrow>${mathEntry(v)}</mrow></mtd>`).join('')}</mtr>`).join('');
  return math(`<mi>${name}</mi><mo>=</mo><mrow><mo>[</mo><mtable>${body}</mtable><mo>]</mo></mrow>`);
}

const GRADIENT = '<mo>∇</mo><mi>H</mi><mo>(</mo><mi>x</mi><mo>)</mo>';
const DYNAMICS = '<mover><mi>x</mi><mo>˙</mo></mover><mo>=</mo>' +
  `<mo>(</mo><mi>J</mi><mo>−</mo><mi>R</mi><mo>)</mo>${GRADIENT}<mo>+</mo><mi>G</mi><mi>u</mi>`;
const OUTPUT = `<mi>y</mi><mo>=</mo><msup><mi>G</mi><mi>T</mi></msup>${GRADIENT}`;

// ---------------------------------------------------------------
// Text
// ---------------------------------------------------------------
function inputText(control) {
  const { type, ...options } = control;
  const { amplitude: a, freq, phase, n_harmonics: n, max_freq: max } = options;
  if (type === 'zero') return 'None';
  if (type === 'random_excitation' && a !== undefined && n && max) {
    return `Random sum of ${n} sinusoids up to ${max} Hz, with values within ±${a}. Different in every trajectory.`;
  }
  if (type === 'sine' && a !== undefined && freq && !phase) {
    return `Sine of ${freq} Hz and amplitude ${a}. The same in every trajectory.`;
  }
  const rest = Object.entries(options).map(([k, v]) => `${k} ${v}`).join(', ');
  return rest ? `${type} (${rest})` : type;
}

function initialStateText(specs, symbolOf) {
  return specs.map((s) => `${symbolOf(s.name)}: ${s.type === 'fixed'
    ? s.value : `uniform in [${s.low}, ${s.high}]`}`).join('; ');
}

const table = (rows) => `<table class="data__table"><tbody>${rows.map((cells) =>
  `<tr><th scope="row">${cells[0]}</th>${cells.slice(1).map((c) => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`;

// ---------------------------------------------------------------
// One system
// ---------------------------------------------------------------
function systemHtml({ info }) {
  if (!info) return '<p class="hint">This system has no description.</p>';
  const variables = (kind, rows) => rows.map((r) => [
    math(`<mi>${escapeHtml(r.symbol)}</mi>`), escapeHtml(r.meaning), kind]);
  return `<p class="data__text">${escapeHtml(info.description)}</p>
    <h3 class="train__heading">Port-Hamiltonian form</h3>
    <div class="data__math">${math(DYNAMICS, 'block')}${math(OUTPUT, 'block')}</div>
    <h3 class="train__heading">Hamiltonian and matrices</h3>
    <div class="data__math">${math(info.hamiltonian, 'block')}
      <div class="data__matrices">${['J', 'R', 'G'].map((k) => mathMatrix(k, info[k])).join('')}</div></div>
    <h3 class="train__heading">Variables</h3>
    ${table([...variables('state', info.states), ...variables('input', info.inputs), ...variables('output', info.outputs)])}
    <h3 class="train__heading">Parameters</h3>
    ${table(info.params.map((p) => [math(`<mi>${escapeHtml(p.symbol)}</mi>`), escapeHtml(p.meaning), isMissing(p.value) ? '—' : escapeHtml(String(p.value))]))}`;
}

// The description of a state, or undefined.
const stateInfo = (data, name) => data.info && data.info.states.find((s) => s.name === name);

function trainingSetHtml(data) {
  const symbolOf = (name) => (stateInfo(data, name) || { symbol: name }).symbol;
  const rows = [
    ['Trajectories', data.n_trajectories],
    ['Duration', `${data.duration} s`],
    ['Time step', `${data.dt} s (${data.n_samples} samples)`],
  ];
  if (data.initial_state.length) rows.push(['Initial state', escapeHtml(initialStateText(data.initial_state, symbolOf))]);
  if (data.control) rows.push(['Input', escapeHtml(inputText(data.control))]);
  return table(rows);
}

function renderPlot(data) {
  const container = document.getElementById('data-plot');
  if (data.state_names.length !== 2) {
    container.innerHTML = '<p class="hint">The phase plot is only available for systems with two states.</p>';
    return;
  }
  const labels = data.state_names.map((name) => {
    const state = stateInfo(data, name);
    return state ? `${state.symbol} (${state.meaning})` : name;
  });
  const plot = createPhasePlot(container, { trajectories: data.trajectories, labels });

  const legend = document.getElementById('data-legend');
  data.trajectories.forEach((run, i) => {
    const item = document.createElement('span');
    item.className = 'compare__legend-item';
    drawMarker(el('svg', { width: 14, height: 14, 'aria-hidden': 'true' }, item), i, 7, 7);
    item.append(`Run ${run.run_id}`);
    item.addEventListener('pointerenter', () => plot.highlight(i));
    item.addEventListener('pointerleave', () => plot.highlight(null));
    legend.appendChild(item);
  });
}

function render(data) {
  const url = `/download-data?system=${encodeURIComponent(data.name)}`;
  content.innerHTML = `
    <div class="history__header">
      <h2 class="history__title">${escapeHtml(data.info ? data.info.title : data.name)}</h2>
      <a class="secondary-btn data__download" href="${escapeHtml(url)}" download>Download training data (${(data.file_size / 1e6).toFixed(0)} MB)</a>
    </div>
    <div class="data__columns">
      <div>${systemHtml(data)}</div>
      <div>
        <h3 class="train__heading">Training trajectories in phase space</h3>
        <div class="data__plot" id="data-plot"></div>
        <div class="compare__legend" id="data-legend"></div>
        <p class="hint">The first ${data.trajectories.length} of ${data.n_trajectories} training trajectories. The markers show where each one starts.</p>
        <h3 class="train__heading">Training set</h3>
        ${trainingSetHtml(data)}
        <p class="hint">HDF5 file with one group per trajectory. The test set used to score the submissions is not available.</p>
      </div>
    </div>`;
  renderPlot(data);
}

// ---------------------------------------------------------------
// Loading
// ---------------------------------------------------------------
async function fetchJson(url) {
  const res = await fetch(url);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Server responded with ${res.status}`);
  return data;
}

function showError(err) {
  content.innerHTML = `<div class="bm-error">Could not load the data: ${escapeHtml(err.message)}</div>`;
}

async function showSystem(name) {
  current = name;
  [...systemsBar.children].forEach((btn) => {
    btn.setAttribute('aria-pressed', String(btn.textContent === name));
  });
  try {
    if (!loaded[name]) {
      content.innerHTML = '<div class="bm-empty">Loading data…</div>';
      loaded[name] = await fetchJson(`/dataset-info?system=${encodeURIComponent(name)}`);
    }
    // Another system may have been chosen in the meantime.
    if (current === name) render(loaded[name]);
  } catch (err) {
    if (current === name) showError(err);
  }
}

// Show this system the next time the section is opened. Nothing is loaded before.
export function chooseSystem(name) {
  chosen = name;
}

// Called each time the section is shown. Loads what is missing, so that opening
// the section again retries after an error.
export async function ensureDataLoaded() {
  if (!systems) {
    try {
      const names = (await fetchJson('/systems')).systems.map((s) => s.name);
      if (systems) return; // opened twice while loading
      systems = names;
    } catch (err) {
      showError(err);
      return;
    }
    systems.forEach((name) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'data__system';
      btn.textContent = name;
      btn.addEventListener('click', () => showSystem(name));
      systemsBar.appendChild(btn);
    });
  }
  const name = chosen || current || systems[0];
  chosen = null; // a system clicked in this section is kept from now on
  if (name && (name !== current || !loaded[name])) await showSystem(name);
}
