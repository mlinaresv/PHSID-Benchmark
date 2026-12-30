"""Runs the metrics tab's JavaScript under Node with a minimal fake DOM."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS_DIR = Path(__file__).resolve().parent.parent / "benchmark_platform" / "static" / "js"

# Prints the table after loading, then after each action. An action is
# [element id, event name, properties to set on the element / event target].
SCRIPT = """
const elements = {};
function element() {
  return {
    value: '', innerHTML: '', textContent: '', listeners: {},
    addEventListener(name, f) { this.listeners[name] = f; },
  };
}
global.document = {
  getElementById: (id) => (elements[id] = elements[id] || element()),
  addEventListener: () => {},
  createElement: () => ({
    set textContent(s) { this.innerHTML = String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;'); },
  }),
};
const body = process.argv[2];
const actions = JSON.parse(process.argv[3]);
global.fetch = async () => ({ ok: true, json: async () => JSON.parse(body) });
const snapshot = () => ({
  table: elements['bm-content'].innerHTML,
  options: elements['bm-metric-options'].innerHTML,
  summary: elements['bm-metric-summary'].textContent,
});
const pause = () => new Promise((done) => setTimeout(done, 50));
import('./metrics-tab.js').then(async (tab) => {
  tab.initMetricsTab();
  tab.ensureMetricsLoaded();
  await pause();
  const out = [snapshot()];
  for (const [id, event, props] of actions) {
    if (id === 'reload') {
      tab.ensureMetricsLoaded();
      await pause();
    } else {
      const target = id === 'bm-metric-options' ? props : Object.assign(elements[id], props);
      elements[id].listeners[event]({ target });
    }
    out.push(snapshot());
  }
  console.log(JSON.stringify(out));
});
"""

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")

RESULTS = {
    "run_1": {"system": "a", "track": "ios", "submission_id": "f" * 32,
              "metrics": {"state_rmse": 0.5, "sim_rmse": None, "passivity_violation": 0.1}},
    "run_2": {"system": "a", "track": "io",
              "metrics": {"state_rmse": None, "sim_rmse": 0.2, "passivity_violation": 0.1}},
    "run_3": {"system": "b", "track": "io",
              "metrics": {"state_rmse": None, "sim_rmse": 0.3, "passivity_violation": 0.1}},
}


@pytest.fixture
def tab(tmp_path):
    """Load results in the tab, apply actions and return the state after each one."""
    shutil.copytree(JS_DIR, tmp_path / "js")
    (tmp_path / "js" / "package.json").write_text('{"type": "module"}')
    (tmp_path / "js" / "check.js").write_text(SCRIPT)

    def run(results, *actions):
        out = subprocess.run(["node", "check.js", json.dumps(results), json.dumps(actions)],
                             cwd=tmp_path / "js", capture_output=True, text=True, check=True).stdout
        return json.loads(out)

    return run


def runs(state):
    return [run for run in RESULTS if f">{run}<" in state["table"]]


def test_diverged_run_is_marked_in_the_table(tab):
    [state] = tab({
        "run_1": {"system": "a", "track": "ios", "diverged": True, "metrics": {"state_rmse": None}},
        "run_2": {"system": "a", "track": "ios", "diverged": False, "metrics": {"state_rmse": 0.5}},
    })
    rows = state["table"].split("<tr>")
    assert "diverged" in next(r for r in rows if "run_1" in r)
    assert "diverged" not in next(r for r in rows if "run_2" in r)


def test_track_and_system_filters_combine_and_survive_a_reload(tab):
    start, track, both, reloaded = tab(
        RESULTS,
        ["bm-track-filter", "change", {"value": "io"}],
        ["bm-system-filter", "change", {"value": "a"}],
        ["reload", None, None],
    )
    assert runs(start) == ["run_1", "run_2", "run_3"]
    assert runs(track) == ["run_2", "run_3"]
    assert runs(both) == runs(reloaded) == ["run_2"]
    # State metrics have no values on the input-output track.
    assert "state_rmse" in start["options"]
    assert "state_rmse" not in track["options"]


def test_metrics_can_be_hidden_and_shown_again(tab):
    start, hidden, reloaded, shown = tab(
        RESULTS,
        ["bm-metric-options", "change", {"value": "passivity_violation", "checked": False}],
        ["reload", None, None],
        ["bm-metric-all", "click", {}],
    )
    assert "Passivity violation" in start["table"]
    assert start["summary"] == "3 of 3 shown"
    for state in (hidden, reloaded):
        assert "Passivity violation" not in state["table"]
        assert "State trajectory error" in state["table"]
        assert state["summary"] == "2 of 3 shown"
    assert shown == start


def test_only_runs_with_a_submission_offer_their_details(tab):
    [state] = tab(RESULTS)
    rows = state["table"].split("<tr>")
    assert "<th>Files</th><th>Summary</th><th>Training</th>" in state["table"]
    assert f'data-submission="{"f" * 32}"' in next(r for r in rows if "run_1" in r)
    assert "data-submission" not in next(r for r in rows if "run_2" in r)
    assert f'data-hparams="{"f" * 32}"' in next(r for r in rows if "run_1" in r)
    assert "data-hparams" not in next(r for r in rows if "run_2" in r)
    assert f'data-summary="{"f" * 32}"' in next(r for r in rows if "run_1" in r)
    assert "data-summary" not in next(r for r in rows if "run_2" in r)


def test_the_method_is_shown_instead_of_the_run_id(tab):
    [state] = tab({"run_1": {**RESULTS["run_1"], "method": "GP-PHS"}, "run_2": RESULTS["run_2"]})
    assert "<th>Method</th>" in state["table"]
    assert ">GP-PHS<" in state["table"] and ">run_1<" not in state["table"]
    assert 'title="run: run_1' in state["table"]
    assert ">run_2<" in state["table"]  # its script does not name a method


def test_the_submission_time_is_shown_in_the_time_zone_of_the_visitor(tab, monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Madrid")
    [state] = tab({"run_1": {**RESULTS["run_1"], "submitted_at": "2026-12-30T23:05:00+00:00"},
                   "run_2": {**RESULTS["run_2"], "submitted_at": "<b>"}})
    assert "<th>Submitted</th>" in state["table"]
    assert 'title="2026-12-30 23:05 UTC">31 Dec 2026, 00:05<' in state["table"]
    assert 'title="Not recorded">—<' in state["table"] and "<b>" not in state["table"]


def test_names_cannot_leave_their_attribute(tab):
    results = {"run_1": {**RESULTS["run_1"], "submission_id": '" onclick="x', "system": "a"}}
    [state] = tab(results)
    assert 'onclick="x' not in state["table"]
    assert state["table"].count("&quot;") >= 2
    assert "Export" in state["table"]
