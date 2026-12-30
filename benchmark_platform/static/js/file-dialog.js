// file-dialog.js — pop-up with text from a file of one run. Used by the app and by the
// public leaderboard page, for the hyperparameters and for the summary of the script.
//
// On the leaderboard the files come from other people: their text is only ever
// inserted with textContent.

import { TRACK_LABELS } from './config.js';

const byId = (id) => document.getElementById(id);

// Dialog on the elements whose ids start with `prefix`. `file` and `what` name the file and
// its content in the messages. toLines(text) gives the lines to show, each one a list of
// [text, 'key' | 'comment' | null] parts, or a message (string) to show instead.
export function createFileDialog(prefix, { file, what, toLines }) {
  let ui = null;     // DOM references, set by init()
  let requestId = 0; // identifies the latest opened run, to ignore late responses

  function showMessage(text) {
    ui.message.textContent = text;
    ui.message.hidden = false;
    ui.code.hidden = true;
  }

  function showFile(text) {
    const lines = toLines(text);
    if (typeof lines === 'string') {
      showMessage(lines);
      return;
    }
    ui.code.textContent = '';
    lines.forEach((parts) => {
      [...parts, ['\n', null]].forEach(([part, kind]) => {
        const span = document.createElement('span');
        span.textContent = part;
        if (kind) span.className = `hparams__${kind}`;
        ui.code.appendChild(span);
      });
    });
    ui.message.hidden = true;
    ui.code.hidden = false;
  }

  return {
    // Called once at startup.
    init() {
      ui = {
        dialog: byId(`${prefix}-dialog`),
        run: byId(`${prefix}-run`),
        message: byId(`${prefix}-message`),
        code: byId(`${prefix}-code`),
      };
      byId(`${prefix}-close`).addEventListener('click', () => ui.dialog.close());
    },

    // Open the dialog for one entry of a table. `url` is the address of the file.
    async open({ id, method, system, track }, url) {
      requestId += 1;
      const request = requestId;

      ui.run.textContent = [method, id, system, TRACK_LABELS[track] || track].filter(Boolean).join(' · ');
      showMessage(`Loading ${what}…`);
      if (!ui.dialog.open) ui.dialog.showModal();

      let show;
      try {
        const res = await fetch(url);
        if (res.status === 404) {
          show = () => showMessage(`The ${file} of this run was not found.`);
        } else if (!res.ok) {
          throw new Error(`Server responded with ${res.status}`);
        } else {
          const text = await res.text();
          show = () => showFile(text);
        }
      } catch (err) {
        show = () => showMessage(`Could not load the ${what}: ${err.message}`);
      }
      if (request === requestId) show();
    },
  };
}
