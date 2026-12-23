// main.js — entry point, loaded from templates/index.html as a module.
//
// Module overview (all in static/js/):
//   config.js       constants and settings (metrics path, labels, poll interval)
//   utils.js        small shared helpers (escapeHtml, fmtNumber)
//   tabs.js         tab switching
//   run-tab.js      "Run" tab: pick script + system, start job, show live log
//   metrics-tab.js  "Benchmark metric" tab: load JSON, filter, render table
 
import { initTabs } from './tabs.js';
import { initRunTab } from './run-tab.js';
import { initMetricsTab, ensureMetricsLoaded } from './metrics-tab.js';
 
initRunTab();
initMetricsTab();
initTabs({ onMetricTabShown: ensureMetricsLoaded });