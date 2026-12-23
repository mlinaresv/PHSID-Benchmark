// run-tab.js — the "Run" tab.
//
// Flow:
//   1. On load, fetch the list of systems from  GET /systems  and fill the dropdown.
//   2. The user picks a local .py script and a local .yaml hyperparameter file
//      (Browse), a system and a track (input-output / input-state-output).
//   3. On submit:  POST /upload-script   (sends the script, returns its server path)
//                  POST /upload-hparams  (sends the YAML, returns its server path)
//                  POST /run             (starts the job, returns a job_id)
//                  GET  /status/<id>     (polled until the job succeeds or fails)
//   4. "Download" fetches the selected system's dataset via  GET /download-data.
 
import { POLL_INTERVAL_MS, STATUS_LABELS } from './config.js';
 
export function initRunTab() {
  // ---------------------------------------------------------------
  // DOM references
  // ---------------------------------------------------------------
  const form = document.getElementById('run-form');
  const runBtn = document.getElementById('run-btn');
  const runBtnLabel = document.getElementById('run-btn-label');
  const statusBadge = document.getElementById('status-badge');
  const consoleBody = document.getElementById('console-body');
  const filePickerBtn = document.getElementById('file-picker-btn');
  const trainScriptInput = document.getElementById('train_script');
  const hparamsPickerBtn = document.getElementById('hparams-picker-btn');
  const hparamsInput = document.getElementById('hparams');
  const systemSelect = document.getElementById('train_data_path');
  const trackSelect = document.getElementById('track');
  const downloadDataBtn = document.getElementById('download-data-btn');
 
  // ---------------------------------------------------------------
  // State
  // ---------------------------------------------------------------
  let pollTimer = null;       // setInterval handle while a job is being polled
  let selectedFile = null;    // training script File chosen with the file picker
  let selectedHparams = null; // hyperparameter YAML File chosen with the file picker
 
  // ---------------------------------------------------------------
  // UI helpers
  // ---------------------------------------------------------------
 
  // Update the status badge (idle / running / success / error).
  function setStatus(status) {
    statusBadge.dataset.status = status;
    statusBadge.textContent = STATUS_LABELS[status] || status;
  }
 
  // Replace the console content with the given log lines and scroll to the end.
  function renderLog(lines) {
    if (!lines || lines.length === 0) return;
    consoleBody.textContent = lines.join('\n');
    consoleBody.scrollTop = consoleBody.scrollHeight;
  }
 
  // Put the run button back into its idle state.
  function resetButton() {
    runBtn.disabled = false;
    runBtnLabel.textContent = 'Run training';
    runBtn.classList.remove('is-running');
  }
 
  // Show an error in the badge and console, and re-enable the button.
  function showError(message) {
    setStatus('error');
    if (message) consoleBody.textContent = message;
    resetButton();
  }
 
  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }
 
  // ---------------------------------------------------------------
  // Job status polling
  // ---------------------------------------------------------------
  function pollStatus(jobId) {
    pollTimer = setInterval(async () => {
      try {
        const res = await fetch(`/status/${jobId}`);
        const data = await res.json();
 
        // Server-side error without a job status (e.g. unknown job id).
        if (data.error && !data.status) {
          stopPolling();
          showError(data.error);
          return;
        }
 
        renderLog(data.log);
 
        // Terminal states: stop polling and show the final status.
        if (data.status === 'success' || data.status === 'error') {
          stopPolling();
          setStatus(data.status);
          resetButton();
        }
      } catch (err) {
        stopPolling();
        showError();
      }
    }, POLL_INTERVAL_MS);
  }
 
  // ---------------------------------------------------------------
  // Local file pickers (script and hyperparameters)
  // ---------------------------------------------------------------
 
  // A throwaway <input type="file"> is used so the visible text input
  // can stay read-only and only display the file name.
  function pickLocalFile(accept, onPick) {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = accept;
    input.onchange = (e) => {
      const file = e.target.files[0];
      if (file) onPick(file);
    };
    input.click();
  }
 
  filePickerBtn.addEventListener('click', () => {
    pickLocalFile('.py', (file) => {
      selectedFile = file;
      trainScriptInput.value = file.name;
    });
  });
 
  hparamsPickerBtn.addEventListener('click', () => {
    pickLocalFile('.yaml,.yml', (file) => {
      selectedHparams = file;
      hparamsInput.value = file.name;
    });
  });
 
  // Upload a File to the given endpoint. Returns { ok, data }.
  async function uploadFile(url, file) {
    const body = new FormData();
    body.append('file', file);
    const res = await fetch(url, { method: 'POST', body });
    return { ok: res.ok, data: await res.json() };
  }
 
  // ---------------------------------------------------------------
  // System dropdown + dataset download
  // ---------------------------------------------------------------
 
  // The Download button is only enabled once a system is selected.
  systemSelect.addEventListener('change', () => {
    downloadDataBtn.disabled = !systemSelect.value;
  });
 
  downloadDataBtn.addEventListener('click', () => {
    const selectedOption = systemSelect.options[systemSelect.selectedIndex];
    const systemName = selectedOption && selectedOption.dataset.systemName;
    if (!systemName) return;
    // Navigating triggers the browser's file download.
    window.location.href = `/download-data?system=${encodeURIComponent(systemName)}`;
  });
 
  // Fill the dropdown from the server. Each option's value is the dataset
  // path on the server; the system name is kept in a data attribute.
  async function loadSystems() {
    try {
      const res = await fetch('/systems');
      const data = await res.json();
      data.systems.forEach((sys) => {
        const opt = document.createElement('option');
        opt.value = sys.path;
        opt.textContent = sys.name;
        opt.dataset.systemName = sys.name;
        systemSelect.appendChild(opt);
      });
    } catch (err) {
      console.error('Failed to load systems:', err);
    }
  }
 
  // ---------------------------------------------------------------
  // Submit: upload script + hyperparameters, then start the training job
  // ---------------------------------------------------------------
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    stopPolling();
 
    if (!selectedFile) {
      showError('Please select a training script file first.');
      return;
    }
    if (!selectedHparams) {
      showError('Please select a hyperparameter YAML file first.');
      return;
    }
 
    const trainDataPath = systemSelect.value;
    const track = trackSelect.value;
 
    // Lock the UI while the job is being set up.
    runBtn.disabled = true;
    runBtnLabel.textContent = 'Uploading…';
    runBtn.classList.add('is-running');
    setStatus('running');
    consoleBody.textContent = '';
 
    try {
      // Step 1: upload the script and the hyperparameter files.
      const script = await uploadFile('/upload-script', selectedFile);
      if (!script.ok) {
        showError(script.data.error || 'Failed to upload script.');
        return;
      }
 
      const hparams = await uploadFile('/upload-hparams', selectedHparams);
      if (!hparams.ok) {
        showError(hparams.data.error || 'Failed to upload hyperparameters.');
        return;
      }
 
      runBtnLabel.textContent = 'Running…';
 
      // Step 2: start the training job using the uploaded files' server paths.
      const res = await fetch('/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          train_script: script.data.path,
          hparams_path: hparams.data.path,
          train_data_path: trainDataPath,
          track,
        }),
      });
      const data = await res.json();
 
      if (!res.ok) {
        showError(data.error || 'Something went wrong starting the job.');
        return;
      }
 
      // Step 3: follow the job's progress until it finishes.
      pollStatus(data.job_id);
    } catch (err) {
      showError('Could not reach the server.');
    }
  });
 
  // ---------------------------------------------------------------
  // Initial load
  // ---------------------------------------------------------------
  loadSystems();
}