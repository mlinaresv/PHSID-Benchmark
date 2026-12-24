// training-view.js — what the "Add new submission" section shows during a run:
// status, percentage of the training completed, loss curve and console output.

import { PHASE_LABELS, STATUS_LABELS } from './config.js';
import { createLossChart } from './loss-chart.js';
import { fmtLoss } from './svg-utils.js';

export function createTrainingView() {
  const byId = (id) => document.getElementById(id);
  const badge = byId('status-badge');
  const phaseText = byId('train-phase');
  const summary = byId('train-summary');
  const percentText = byId('train-percent');
  const stepText = byId('train-step');
  const lossText = byId('train-loss');
  const bar = byId('train-progress');
  const barFill = byId('train-progress-fill');
  const placeholder = byId('loss-placeholder');
  const consoleBox = byId('console');
  const consoleBody = byId('console-body');
  const actions = byId('train-actions');
  const resultsBtn = byId('view-results-btn');
  const chart = createLossChart(byId('loss-chart'));

  function setPercent(percent) {
    const known = percent !== null;
    percentText.textContent = known ? `${percent}%` : '—';
    barFill.style.width = `${known ? percent : 0}%`;
    if (known) bar.setAttribute('aria-valuenow', percent);
    else bar.removeAttribute('aria-valuenow');
  }

  // job: { status, phase, steps, total_steps, log, error }, with every step so far.
  function update(job) {
    const { status, phase, steps, total_steps: total, log } = job;
    const finished = status === 'success' || status === 'error';
    const trained = phase === 'evaluating'; // train() has returned

    badge.dataset.status = status;
    badge.textContent = STATUS_LABELS[status] || status;
    if (status === 'success') phaseText.textContent = 'Training and evaluation finished';
    else if (status === 'error') phaseText.textContent = job.error || 'The run failed';
    else phaseText.textContent = PHASE_LABELS[phase] || phase;

    // 100% is only shown once train() has returned, also if it stopped early.
    const last = steps[steps.length - 1];
    if (trained) setPercent(100);
    else if (last) setPercent(Math.min(99, Math.floor((100 * last[0]) / total)));
    else setPercent(null);
    stepText.textContent = last ? `${last[0]} / ${total}` : '—';
    lossText.textContent = last ? fmtLoss(last[1]) : '—';

    chart.render(steps, total);
    placeholder.hidden = steps.some((s) => s[1] !== null);
    if (steps.length) placeholder.textContent = 'Every loss reported so far is NaN or infinite.';
    else if (trained || finished) placeholder.textContent = 'This script did not report its loss. Call report(loss, step, total_steps, learning_rate) after every optimizer step to see it here; learning_rate is optional.';
    else placeholder.textContent = 'Waiting for the first optimizer step…';

    if (log.length) {
      const atEnd = consoleBody.scrollHeight - consoleBody.scrollTop - consoleBody.clientHeight < 30;
      consoleBody.textContent = log.join('\n');
      if (atEnd) consoleBody.scrollTop = consoleBody.scrollHeight;
    }

    actions.hidden = !finished;
    resultsBtn.hidden = status !== 'success';
    if (status === 'error') {
      consoleBox.open = true; // the traceback is at the end of the log
      consoleBody.scrollTop = consoleBody.scrollHeight;
    }
  }

  return {
    update,
    // Clear the previous run and describe the new one.
    start(description) {
      summary.textContent = description;
      consoleBox.open = false;
      consoleBody.textContent = '';
      update({ status: 'running', phase: 'preparing', steps: [], total_steps: null, log: [], error: null });
    },
  };
}
