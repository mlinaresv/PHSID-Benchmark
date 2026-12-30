// summary-dialog.js — pop-up with a short summary of the training script of one run. Used
// by the app and by the public leaderboard page.
//
// The author writes it in the docstring at the top of the script, after a line "Summary:".
// Without that line, the whole docstring is shown. The script is only read, never run.

import { createFileDialog } from './file-dialog.js';

// The docstring at the start of a script. Only blank lines and comments may come before it.
const DOCSTRING = /^\uFEFF?\s*(?:#.*\n\s*)*[rR]?("""|''')([\s\S]*?)\1/;

const indentOf = (line) => line.length - line.trimStart().length;

// The lines of the summary of a script, or null if it does not describe itself.
export function summaryLines(script) {
  const match = script.replace(/\r\n?/g, '\n').match(DOCSTRING);
  if (!match || !match[2].trim()) return null;

  const all = match[2].trim().split('\n').map((line) => line.trimEnd());
  const start = all.findIndex((line) => /^\s*summary:$/i.test(line)) + 1;
  if (!start) return all;

  // Up to the next blank line, without the common indentation.
  const rest = all.slice(start);
  const end = rest.indexOf('');
  const lines = end < 0 ? rest : rest.slice(0, end);
  const indent = Math.min(...lines.map(indentOf));
  return lines.length ? lines.map((line) => line.slice(indent)) : all;
}

// Color the label that starts a line, such as "Model:".
function labelParts(line) {
  const label = line.match(/^[A-Z][A-Za-z ]{0,19}:(?=\s)/);
  return label ? [[label[0], 'key'], [line.slice(label[0].length), null]] : [[line, null]];
}

function toLines(script) {
  const lines = summaryLines(script);
  return lines ? lines.map(labelParts) : 'The script of this run does not have a description at the top.';
}

const dialog = createFileDialog('summary', { file: 'training script', what: 'summary', toLines });

export const initSummaryDialog = dialog.init;
export const openSummary = dialog.open;
