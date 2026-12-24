// config.js — all tweakable settings and constants in one place.
 
// Metrics JSON shown in the "Results" section.
// Can be a same-origin static path (e.g. "/static/evaluation_results.json")
// or a public http(s) URL with CORS enabled. Arbitrary server filesystem
// paths (e.g. /data2/...) are NOT reachable from the browser — for those,
// add a Flask route that reads the file and returns JSON, then point this
// constant at that route (e.g. "/metrics-file").
export const BENCHMARK_METRICS_PATH = '/static/evaluation_results.json';
 
// How often (ms) the submission section polls /status/<job_id>.
export const POLL_INTERVAL_MS = 700;
 
// Preferred column order for known scalar metrics; any other metric found
// in the data is appended after these, in first-seen order.
export const METRIC_COLUMN_ORDER = [
  'sim_rmse',
  'passivity_violation',
  'power_balance_residual',
  'state_rmse',
  'hamiltonian_error',
];
 
// Human-readable column headers for scalar metrics.
export const METRIC_LABELS = {
  sim_rmse: 'Output trajectory error',
  passivity_violation: 'Passivity violation',
  power_balance_residual: 'Power balance residual',
  state_rmse: 'State trajectory error',
  hamiltonian_error: 'Hamiltonian error',
};
 
// Column headers for per-dimension metrics (keys ending in "_per_dim").
// None of the current metrics are per-dimension; kept for future ones.
export const PER_DIM_LABELS = {};
 
// "Compare runs" dialog: one color per run. The order was checked for color
// blindness on the panel background, so keep it if you add or replace a color.
export const RUN_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23'];
export const MAX_COMPARED_RUNS = RUN_COLORS.length;

// Display names for the benchmark tracks.
export const TRACK_LABELS = {
  io: 'Input-output',
  ios: 'Input-state-output',
};
 
// Label shown on the status badge for each job state.
export const STATUS_LABELS = {
  idle: 'Idle',
  running: 'Running',
  success: 'Finished',
  error: 'Failed',
};
 
// Text shown next to the badge while a job is running, for each phase.
export const PHASE_LABELS = {
  preparing: 'Preparing the run',
  training: 'Training',
  evaluating: 'Training finished, evaluating on the test set',
};
