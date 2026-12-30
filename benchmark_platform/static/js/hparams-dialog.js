// hparams-dialog.js — pop-up with the hyperparameter file of one run. Used by the
// app and by the public leaderboard page.
//
// The file is shown as it was written, so its comments and order are kept.

import { createFileDialog } from './file-dialog.js';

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

function toLines(text) {
  if (!text.trim()) return 'The hyperparameter file of this run is empty.';
  return text.trimEnd().split(/\r?\n/).map(colorParts);
}

const dialog = createFileDialog('hparams', { file: 'hyperparameter file', what: 'hyperparameters', toLines });

export const initHparamsDialog = dialog.init;
export const openHparams = dialog.open;
