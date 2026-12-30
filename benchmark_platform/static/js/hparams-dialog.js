// hparams-dialog.js — pop-up with the hyperparameter file of one run. Used by the
// app and by the public leaderboard page.
//
// The file is shown as it was written, so its comments and order are kept. On the
// leaderboard it comes from other people: it is only ever inserted with textContent.

import { TRACK_LABELS } from './config.js';

let ui = null;     // DOM references, set by initHparamsDialog()
let requestId = 0; // identifies the latest opened run, to ignore late responses

const byId = (id) => document.getElementById(id);

// Position of the comment of a line, or its length if there is none. A # starts a
// comment only at the start or after a space, and outside quotes.
function commentStart(line) {
  let quote = null;
  for (let i = 0; i < line.length; i += 1) {
    const c = line[i];
    const startsToken = i === 0 || /[\s[{,]/.test(line[i - 1]);
    if (quote) {
      if (c === '\\' && quote === '"') i += 1;
      else if (c === quote) quote = null;
    } else if ((c === '"' || c === "'") && startsToken) {
      quote = c;
    } else if (c === '#' && (i === 0 || /\s/.test(line[i - 1]))) {
      return i;
    }
  }
  return line.length;
}

// Split a line of YAML into [text, 'key' | 'comment' | null] parts, only to color it.
// The texts always add up to the line.
export function colorParts(line) {
  const end = commentStart(line);
  const code = line.slice(0, end);
  const key = code.match(/^(\s*(?:- +)*)([^\s:][^:]*)(?=:(?:\s|$))/);
  const parts = key
    ? [[key[1], null], [key[2], 'key'], [code.slice(key[0].length), null]]
    : [[code, null]];
  return [...parts, [line.slice(end), 'comment']].filter(([text]) => text);
}

function showMessage(text) {
  ui.message.textContent = text;
  ui.message.hidden = false;
  ui.code.hidden = true;
}

function showFile(text) {
  if (!text.trim()) {
    showMessage('The hyperparameter file of this run is empty.');
    return;
  }
  ui.code.textContent = '';
  text.trimEnd().split(/\r?\n/).forEach((line) => {
    [...colorParts(line), ['\n', null]].forEach(([part, kind]) => {
      const span = document.createElement('span');
      span.textContent = part;
      if (kind) span.className = `hparams__${kind}`;
      ui.code.appendChild(span);
    });
  });
  ui.message.hidden = true;
  ui.code.hidden = false;
}

// Called once at startup.
export function initHparamsDialog() {
  ui = {
    dialog: byId('hparams-dialog'),
    run: byId('hparams-run'),
    message: byId('hparams-message'),
    code: byId('hparams-code'),
  };
  byId('hparams-close').addEventListener('click', () => ui.dialog.close());
}

// Open the dialog for one entry of a table. `url` is the address of its YAML file.
export async function openHparams({ id, method, system, track }, url) {
  requestId += 1;
  const request = requestId;

  ui.run.textContent = [method, id, system, TRACK_LABELS[track] || track].filter(Boolean).join(' · ');
  showMessage('Loading hyperparameters…');
  if (!ui.dialog.open) ui.dialog.showModal();

  let show;
  try {
    const res = await fetch(url);
    if (res.status === 404) {
      show = () => showMessage('The hyperparameter file of this run was not found.');
    } else if (!res.ok) {
      throw new Error(`Server responded with ${res.status}`);
    } else {
      const text = await res.text();
      show = () => showFile(text);
    }
  } catch (err) {
    show = () => showMessage(`Could not load the hyperparameters: ${err.message}`);
  }
  if (request === requestId) show();
}
