// history-dialog.js — pop-up with the training history of one submission:
// optimizer steps taken, training loss and learning rate.

import { TRACK_LABELS } from './config.js';
import { createLossChart } from './loss-chart.js';
import { fmtLoss } from './svg-utils.js';

const NO_HISTORY = 'No training history was saved for this run. Submit it again to record one.';
const NO_REPORT = 'This script did not report its training. Call report(loss, step, total_steps, learning_rate) after every optimizer step to see it here.';
const NO_LOSS = 'Every reported loss is NaN or infinite.';
const NO_LEARNING_RATE = 'This script did not report its learning rate. Pass it as the fourth argument: report(loss, step, total_steps, learning_rate).';

let ui = null;     // DOM references and charts, set by initHistoryDialog()
let requestId = 0; // identifies the latest opened run, to ignore late responses

const byId = (id) => document.getElementById(id);

// Called once at startup.
export function initHistoryDialog() {
  ui = {
    dialog: byId('history-dialog'),
    run: byId('history-run'),
    message: byId('history-message'),
    body: byId('history-body'),
    steps: byId('history-steps'),
    loss: byId('history-loss'),
    lr: byId('history-lr'),
    lossPlaceholder: byId('history-loss-placeholder'),
    lrPlaceholder: byId('history-lr-placeholder'),
    lossChart: createLossChart(byId('history-loss-chart')),
    lrChart: createLossChart(byId('history-lr-chart'), {
      label: 'Learning rate',
      description: 'Learning rate',
      missing: 'not available',
      linear: true, // schedules often decay to almost zero
    }),
  };
  byId('history-close').addEventListener('click', () => ui.dialog.close());
}

function showMessage(text) {
  ui.message.textContent = text;
  ui.message.hidden = false;
  ui.body.hidden = true;
}

function showHistory({ steps, total_steps: total }) {
  if (!steps.length) {
    showMessage(NO_REPORT);
    return;
  }
  const last = steps[steps.length - 1];
  const hasLoss = steps.some((s) => s[1] !== null);
  const hasRate = steps.some((s) => s[2] !== null);

  ui.message.hidden = true;
  ui.body.hidden = false;
  ui.steps.textContent = `${last[0]} / ${total}`;
  ui.loss.textContent = fmtLoss(last[1]);
  ui.lr.textContent = last[2] === null ? '—' : fmtLoss(last[2]);

  ui.lossPlaceholder.textContent = NO_LOSS;
  ui.lossPlaceholder.hidden = hasLoss;
  ui.lrPlaceholder.textContent = NO_LEARNING_RATE;
  ui.lrPlaceholder.hidden = hasRate;
  ui.lossChart.render(steps.map((s) => [s[0], s[1]]), total);
  ui.lrChart.render(steps.map((s) => [s[0], s[2]]), total);
}

// Open the dialog for one entry of the results table.
export async function openHistory({ id, method, submissionId, system, track }) {
  requestId += 1;
  const request = requestId;

  ui.run.textContent = [method, id, system, TRACK_LABELS[track] || track].filter(Boolean).join(' · ');
  showMessage('Loading training history…');
  if (!ui.dialog.open) ui.dialog.showModal();

  let show;
  try {
    const res = await fetch(`/training-history?id=${encodeURIComponent(submissionId)}`);
    if (res.status === 404) {
      show = () => showMessage(NO_HISTORY);
    } else if (!res.ok) {
      throw new Error(`Server responded with ${res.status}`);
    } else {
      const history = await res.json();
      show = () => showHistory(history);
    }
  } catch (err) {
    show = () => showMessage(`Could not load the training history: ${err.message}`);
  }
  if (request === requestId) show();
}
