// main.js — entry point, loaded from templates/index.html as a module.
//
// Module overview (all in static/js/):
//   config.js       constants and settings (metrics path, labels, poll interval)
//   utils.js        small shared helpers (escapeHtml, fmtNumber)
//   tabs.js         sidebar navigation between the sections
//   run-tab.js      "Add new submission": pick script + system, start and follow the job
//   training-view.js  percentage, loss curve and log of the current run
//   loss-chart.js   loss per optimizer step, drawn as SVG
//   metrics-tab.js  "Results": load JSON, filter, render table
//   history-dialog.js  "Results": loss, learning rate and steps of one run
//   summary-dialog.js  "Results": what the training script of one run does
//   hparams-dialog.js  "Results": hyperparameter file of one run
//   file-dialog.js  the pop-up that those two share
//   export-dialog.js  "Results": download a run as a leaderboard submission
//   compare-dialog.js  "Results": choose runs and metrics to compare
//   compare-charts.js  bar charts of that comparison
//   data-tab.js     "Data": description, plot and download of each training set
//   phase-plot.js   training trajectories in phase space
//   svg-utils.js    helpers shared by the charts
 
import { initTabs } from './tabs.js';
import { initRunTab } from './run-tab.js';
import { initMetricsTab, ensureMetricsLoaded } from './metrics-tab.js';
import { initHistoryDialog } from './history-dialog.js';
import { initSummaryDialog } from './summary-dialog.js';
import { initHparamsDialog } from './hparams-dialog.js';
import { initExportDialog } from './export-dialog.js';
import { initCompareDialog } from './compare-dialog.js';
import { chooseSystem, ensureDataLoaded } from './data-tab.js';
 
initRunTab({ onSystemChosen: chooseSystem });
initMetricsTab();
initHistoryDialog();
initSummaryDialog();
initHparamsDialog();
initExportDialog();
initCompareDialog();
initTabs({ onMetricTabShown: ensureMetricsLoaded, onDataTabShown: ensureDataLoaded });