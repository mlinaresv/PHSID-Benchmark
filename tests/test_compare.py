"""Runs the "Compare runs" dialog under Node with a minimal fake DOM. Hidden elements
have no width, so the charts themselves are not drawn."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

JS_DIR = Path(__file__).resolve().parent.parent / "benchmark_platform" / "static" / "js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")

SETUP = """
const elements = {};
function element() {
  return {
    value: '', textContent: '', html: '', hidden: false, listeners: {}, children: [], attrs: {},
    set innerHTML(s) { this.html = s; this.children = []; },
    get innerHTML() { return this.html; },
    addEventListener(name, f) { this.listeners[name] = f; },
    setAttribute(k, v) { this.attrs[k] = v; },
    appendChild(c) { this.children.push(c); },
    append(...c) { this.children.push(...c); },
    querySelectorAll: () => [],
    showModal() { this.open = true; },
  };
}
global.ResizeObserver = class { observe() {} };
global.document = {
  getElementById: (id) => (elements[id] = elements[id] || element()),
  createElementNS: element,
  createElement: () => {
    const e = element();
    Object.defineProperty(e, 'textContent', { set(s) { this.html = String(s); } });
    return e;
  },
};
const [a, b] = process.argv.slice(2).map((s) => JSON.parse(s));
"""

SCORES = SETUP + """
import('./compare-charts.js').then((m) => console.log(JSON.stringify(m.scores(a, b))));
"""

# Prints the state after opening the dialog, then after each [element, value, checked].
DIALOG = SETUP + """
const get = (id) => elements['compare-' + id];
const snapshot = () => ({
  system: get('system').value, systems: get('system').innerHTML,
  track: get('track').value, tracks: get('track').innerHTML,
  runs: get('runs').innerHTML, runsNote: get('runs-note').textContent,
  message: get('message').textContent, chartsHidden: get('charts').hidden,
  radarHidden: get('radar').hidden, radarNote: get('radar-note').textContent,
  // Run -> color of its marker.
  legend: get('legend').children.map((c) => [c.children[1], c.children[0].children[0].attrs.fill]),
});
import('./compare-dialog.js').then((m) => {
  m.initCompareDialog();
  m.openCompare(a.entries, a.filters);
  const out = [snapshot()];
  b.forEach(([id, value, checked]) => {
    if (id === 'system' || id === 'track') get(id).value = value;
    get(id).listeners.change({ target: { value, checked } });
    out.push(snapshot());
  });
  console.log(JSON.stringify(out));
});
"""


@pytest.fixture
def node(tmp_path):
    shutil.copytree(JS_DIR, tmp_path / "js")
    (tmp_path / "js" / "package.json").write_text('{"type": "module"}')

    def run(script, *args):
        (tmp_path / "js" / "check.js").write_text(script)
        done = subprocess.run(["node", "check.js", *map(json.dumps, args)], cwd=tmp_path / "js",
                              capture_output=True, text=True)
        assert done.returncode == 0 and done.stdout, done.stderr
        return json.loads(done.stdout)

    return run


def entry(run, system="a", track="ios", **metrics):
    metrics = metrics or {"sim_rmse": 1, "passivity_violation": 1, "state_rmse": 1}
    return {"id": run, "system": system, "track": track, "diverged": False, "metrics": metrics}


ENTRIES = [
    *(entry(f"r{i}") for i in range(1, 8)),
    entry("io_1", track="io", sim_rmse=1), entry("io_2", track="io", sim_rmse=1),
    entry("b_1", system="b"),
]


def open_dialog(node, *actions, entries=ENTRIES, system="", track=""):
    return node(DIALOG, {"entries": entries, "filters": {"system": system, "track": track}}, actions)


def ticked(state):
    return re.findall(r'value="(\w+)" checked', state["runs"])


def test_scores_are_relative_to_the_best_run(node):
    series = [{"metrics": m} for m in (
        {"plain": 0.2, "zero": 0, "missing": None, "none": None, "zeros": 0},
        {"plain": 0.4, "zero": 0.1, "missing": 3, "none": None, "zeros": 0},
    )]
    first, second = node(SCORES, series, ["plain", "zero", "missing", "none", "zeros"])
    assert first == {"plain": 1, "zero": 1, "missing": None, "none": None, "zeros": 1}
    assert second == {"plain": 0.5, "zero": 0, "missing": 1, "none": None, "zeros": 1}


def test_only_runs_of_one_system_and_track_are_offered(node):
    start, other_track, other_system = open_dialog(
        node, ["track", "io", None], ["system", "b", None], system="a", track="ios")
    assert (start["system"], start["track"]) == ("a", "ios")
    assert ticked(start) == ["r7", "r6"]  # the two most recent
    assert "io_1" not in start["runs"] and "b_1" not in start["runs"]
    assert ticked(other_track) == ["io_2", "io_1"] and "r1" not in other_track["runs"]
    # System b has no input-output runs: the track follows.
    assert other_system["track"] == "ios" and 'value="io"' not in other_system["tracks"]
    assert "only one run" in other_system["message"] and other_system["chartsHidden"]


def test_it_starts_from_the_most_recent_run_without_filters(node):
    assert open_dialog(node)[0]["system"] == "b"
    assert open_dialog(node, system="a")[0]["track"] == "io"
    assert "no results" in open_dialog(node, entries=[])[0]["message"]


def test_runs_are_limited_and_keep_their_color(node):
    states = open_dialog(
        node, *(["runs", f"r{i}", True] for i in range(1, 5)),
        ["runs", "r7", False], ["runs", "r5", True], system="a", track="ios")
    full, removed, replaced = states[4:]
    assert len(full["legend"]) == 6 and "At most 6" in full["runsNote"]
    assert re.search(r'value="r5" disabled', full["runs"])
    colors = dict(full["legend"])
    assert len(set(colors.values())) == 6
    assert "disabled" not in removed["runs"] and removed["runsNote"] == ""
    assert dict(removed["legend"]) == {k: v for k, v in colors.items() if k != "r7"}
    assert dict(replaced["legend"])["r5"] == colors["r7"]


def test_runs_are_named_by_method(node):
    runs = [{**entry(f"r{i}"), "method": m} for i, m in enumerate(("GP-PHS", "GP-PHS", "ISO-PHNN"), 1)]
    [state] = open_dialog(node, entries=runs)
    assert [name for name, _ in state["legend"]] == ["GP-PHS (r2)", "ISO-PHNN"]
    assert "GP-PHS (r1)" in state["runs"]
    assert ticked(state) == ["r3", "r2"]


def test_messages_for_too_few_runs_or_metrics(node):
    start, two_metrics, one_run = open_dialog(
        node, ["metrics", "sim_rmse", False], ["runs", "r7", False], system="a", track="ios")
    assert start["message"] == "" and not start["chartsHidden"] and not start["radarHidden"]
    assert two_metrics["radarHidden"] and "at least three" in two_metrics["radarNote"]
    assert not two_metrics["chartsHidden"]
    assert "at least two runs" in one_run["message"] and one_run["chartsHidden"]
