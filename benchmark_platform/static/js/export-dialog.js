// export-dialog.js — pop-up that downloads a run as a submission for the online leaderboard.

import { TRACK_LABELS } from './config.js';

let ui = null;    // DOM references, set by initExportDialog()
let entry = null; // the run being exported

const byId = (id) => document.getElementById(id);

function showMessage(text, isError) {
  ui.message.textContent = text;
  ui.message.className = isError ? 'form-error' : 'hint';
  ui.message.hidden = !text;
}

async function download() {
  const res = await fetch('/export-submission', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      id: entry.submissionId,
      method: ui.method.value,
      author: ui.author.value,
      description: ui.description.value,
      link: ui.link.value,
    }),
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.error || `Server responded with ${res.status}`);
  }
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement('a');
  a.href = url;
  a.download = 'phs-submission.zip';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Called once at startup.
export function initExportDialog() {
  ui = {
    dialog: byId('export-dialog'),
    form: byId('export-form'),
    run: byId('export-run'),
    method: byId('export-method'),
    author: byId('export-author'),
    description: byId('export-description'),
    link: byId('export-link'),
    message: byId('export-message'),
  };
  byId('export-close').addEventListener('click', () => ui.dialog.close());
  ui.form.addEventListener('submit', async (e) => {
    e.preventDefault();
    showMessage('', false);
    try {
      await download();
      showMessage('Downloaded. Unzip it and follow the steps above to open a pull request.', false);
    } catch (err) {
      showMessage(err.message, true);
    }
  });
}

// Open the dialog for one entry of the results table.
export function openExport(chosen) {
  entry = chosen;
  ui.run.textContent = [entry.method, entry.id, entry.system, TRACK_LABELS[entry.track] || entry.track].filter(Boolean).join(' · ');
  ui.method.value = entry.method || '';
  showMessage('', false);
  ui.dialog.showModal();
}
