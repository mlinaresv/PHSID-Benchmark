// run-tab.js — the "Add new submission" section.
//
// Flow:
//   1. On load, fetch the list of systems from  GET /systems  and fill the dropdown.
//   2. The user picks a local .py script and a local .yaml hyperparameter file
//      (Browse), a system and a track (input-output / input-state-output).
//   3. On submit:  POST /upload-script   (sends the script, returns its server path)
//                  POST /upload-hparams  (sends the YAML, returns its server path)
//                  POST /run             (starts the job, returns a job_id)
//                  GET  /status/<id>     (polled until the job succeeds or fails)
//      Once the job has started, the form is replaced by the training view.
//   4. "Download" fetches the selected system's dataset via  GET /download-data.
 
import { POLL_INTERVAL_MS } from './config.js';
import { showSection } from './tabs.js';
import { createTrainingView } from './training-view.js';
 
// onSystemChosen(name) is called when a system is picked in the dropdown.
export function initRunTab({ onSystemChosen } = {}) {
  // ---------------------------------------------------------------
  // DOM references
  // ---------------------------------------------------------------
  const form = document.getElementById('run-form');
  const runBtn = document.getElementById('run-btn');
  const runBtnLabel = document.getElementById('run-btn-label');
  const formError = document.getElementById('form-error');
  const trainingSection = document.getElementById('training-view');
  const newSubmissionBtn = document.getElementById('new-submission-btn');
  const viewResultsBtn = document.getElementById('view-results-btn');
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
  const trainingView = createTrainingView();
  let selectedFile = null;    // training script File chosen with the file picker
  let selectedHparams = null; // hyperparameter YAML File chosen with the file picker
 
  // ---------------------------------------------------------------
  // UI helpers
  // ---------------------------------------------------------------
 
  // Show either the form or the training view.
  function showTraining(visible) {
    form.hidden = visible;
    trainingSection.hidden = !visible;
  }
 
  // Put the run button back into its idle state.
  function resetButton() {
    runBtn.disabled = false;
    runBtnLabel.textContent = 'Run training';
    runBtn.classList.remove('is-running');
  }
 
  // Show an error under the form, and re-enable the button.
  function showError(message) {
    formError.textContent = message;
    formError.hidden = false;
    resetButton();
  }
 
  // ---------------------------------------------------------------
  // Job status polling
  // ---------------------------------------------------------------
 
  // Follow a job until it ends. The next request is only sent once the previous
  // one has been handled, since each asks for the steps not received yet.
  function pollStatus(jobId) {
    let job = { status: 'running', phase: 'preparing', steps: [], total_steps: null, log: [], error: null };
 
    const poll = async () => {
      try {
        const res = await fetch(`/status/${jobId}?since=${job.steps.length}`);
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `Server responded with ${res.status}`);
        job = { ...data, steps: job.steps.concat(data.steps) };
      } catch (err) {
        job = { ...job, status: 'error', error: `Lost track of the run: ${err.message}` };
      }
      trainingView.update(job);
      if (job.status === 'running') setTimeout(poll, POLL_INTERVAL_MS);
    };
    poll();
  }
 
  newSubmissionBtn.addEventListener('click', () => showTraining(false));
  viewResultsBtn.addEventListener('click', () => showSection('metric'));
 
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
    const option = systemSelect.options[systemSelect.selectedIndex];
    const name = option && option.dataset.systemName;
    if (name && onSystemChosen) onSystemChosen(name);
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
    formError.hidden = true;
 
    if (!selectedFile) {
      showError('Please select a training script file first.');
      return;
    }
    if (!selectedHparams) {
      showError('Please select a hyperparameter YAML file first.');
      return;
    }
 
    if (!systemSelect.value) {
      showError('Please select a system first.');
      return;
    }
 
    const trainDataPath = systemSelect.value;
    const track = trackSelect.value;
 
    // Lock the UI while the job is being set up.
    runBtn.disabled = true;
    runBtnLabel.textContent = 'Uploading…';
    runBtn.classList.add('is-running');
 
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
 
      // Step 3: replace the form with the training view and follow the job.
      const optionText = (select) => select.options[select.selectedIndex].textContent;
      trainingView.start([
        selectedFile.name, selectedHparams.name, optionText(systemSelect), optionText(trackSelect),
      ].join(' · '));
      showTraining(true);
      resetButton();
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
