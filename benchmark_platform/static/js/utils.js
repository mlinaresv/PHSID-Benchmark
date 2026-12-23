// utils.js — small helpers shared by several modules.

// Escape a string so it can be safely inserted into innerHTML.
export function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
  }
  
  // Format a metric value: integers as-is, floats with 4 decimals,
  // anything non-numeric converted to a string.
  export function fmtNumber(n) {
    if (typeof n !== 'number') return String(n);
    if (Number.isInteger(n)) return String(n);
    return n.toFixed(8);
  }