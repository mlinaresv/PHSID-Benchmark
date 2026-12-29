"""The "Data" section describes the training sets and never exposes the test sets."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import phgen  # noqa: F401  (registers all built-in systems)
from benchmark_platform import app as app_module
from phgen.core.registry import SYSTEM_REGISTRY
from phgen.io.dataset_reader import DatasetReader
from tests.test_evaluator import msd_data

JS_DIR = Path(app_module.__file__).parent / "static" / "js"


@pytest.fixture
def train_path(tmp_path, monkeypatch):
    """A small training set of "Mass spring". There is no test set next to it."""
    path = tmp_path / "data" / "mass_spring" / "train" / "data.h5"
    path.parent.mkdir(parents=True)
    msd_data(path, t_end=2.0)
    monkeypatch.setitem(app_module.AVAILABLE_SYSTEMS, "Mass spring", str(path))
    return path


@pytest.fixture
def client():
    return app_module.app.test_client()


def test_info_describes_the_training_set(client, train_path):
    response = client.get("/dataset-info?system=Mass spring")
    assert response.status_code == 200
    data = response.get_json()
    with DatasetReader(train_path) as reader:
        runs = {i: reader.read_run(i) for i in reader.run_ids()}

    shown = data["trajectories"]
    assert [r["run_id"] for r in shown] == list(runs)[:app_module.N_PREVIEW_RUNS]
    for run in shown:
        np.testing.assert_allclose(run["x"], runs[run["run_id"]]["x"], rtol=1e-4)
    assert data["n_trajectories"] == len(runs)
    assert data["duration"] == 2.0
    assert {p["name"]: p["value"] for p in data["info"]["params"]} == runs[0]["params"]
    assert str(train_path.parent) not in response.get_data(as_text=True)


def test_states_keep_their_order():
    """The columns of x follow the state names, and jsonify sorts dictionaries."""
    info = app_module._describe(SYSTEM_REGISTRY["pendulum"].info, {})
    assert [s["name"] for s in info["states"]] == ["theta", "p"]


def test_unknown_system_and_missing_file(client, train_path):
    assert client.get("/dataset-info?system=../test").status_code == 404
    train_path.unlink()
    response = client.get("/dataset-info?system=Mass spring")
    assert response.status_code == 404
    assert str(train_path.parent) not in response.get_json()["error"]


def test_download_is_the_training_file(client, train_path):
    test_path = Path(str(train_path).replace("/train/", "/test/"))
    test_path.parent.mkdir()
    test_path.write_bytes(b"secret")
    assert client.get("/download-data?system=Mass spring").data == train_path.read_bytes()


@pytest.mark.parametrize("name", sorted(SYSTEM_REGISTRY))
def test_described_system_matches_the_simulated_one(name):
    cls = SYSTEM_REGISTRY[name]
    info = cls.info
    assert info is not None
    assert tuple(info.states) == cls.state_names
    assert tuple(info.inputs) == cls.input_names
    assert tuple(info.outputs) == cls.output_names
    assert set(info.symbols) == set(cls.required_params)

    params = {key: 1.5 + i for i, key in enumerate(cls.required_params)}
    system = cls(params)
    values = {symbol: params[key] for key, (symbol, _) in info.symbols.items()}

    def number(entry):
        value = entry.lstrip("-")
        value = values[value] if value in values else float(value)
        return -value if entry.startswith("-") else value

    x = np.array([0.3, -0.7])
    for matrix in "JRG":
        shown = [[number(e) for e in row] for row in getattr(info, matrix)]
        np.testing.assert_allclose(shown, getattr(system, matrix)(x), err_msg=matrix)

    # Turn the MathML of H into Python, with "*" between adjacent factors.
    text = info.hamiltonian.split("<mo>=</mo>", 1)[1]
    text = re.sub(r"<mfrac><mrow>(.*?)</mrow><mrow>(.*?)</mrow></mfrac>", r" ((\1)/(\2)) ", text)
    text = re.sub(r"<msup><mi>(.)</mi><mn>2</mn></msup>", r" (\1**2) ", text)
    text = text.replace("<mi>cos</mi><mi>θ</mi>", " cos(θ) ").replace("−", "-")
    text = re.sub(r"<m[in]>(.*?)</m[in]>", r" \1 ", text)
    text = re.sub(r"<mo>(.*?)</mo>", r"\1", text)
    text = re.sub(r"(?<=[\w)])\s+(?=[\w(])", "*", text)
    states = {symbol: v for (symbol, _), v in zip(info.states.values(), x)}
    shown = eval(text, {"cos": np.cos}, {**values, **states})
    assert shown == pytest.approx(system.hamiltonian(x)), text


# Opens the section, then clicks on the given systems; prints the requests and
# the content after each step.
SCRIPT = """
const node = () => ({
  innerHTML: '', textContent: '', attrs: {}, children: [], dataset: {}, listeners: {}, clientWidth: 500,
  classList: { toggle() {} },
  setAttribute(k, v) { this.attrs[k] = v; },
  addEventListener(name, f) { this.listeners[name] = f; },
  appendChild(c) { this.children.push(c); },
  append(...c) { this.children.push(...c); },
  querySelectorAll: () => [],
});
const elements = {};
global.document = {
  getElementById: (id) => (elements[id] = elements[id] || node()),
  createElement: (tag) => (tag === 'div' ? {
    set textContent(s) { this.innerHTML = String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;'); },
  } : node()),
  createElementNS: node,
};
global.ResizeObserver = class { constructor(f) { this.f = f; } observe() { this.f(); } };
const [responses, clicks] = JSON.parse(process.argv[2]);
const requests = [];
global.fetch = async (url) => {
  requests.push(url);
  const body = responses[decodeURIComponent(url)];
  return { ok: !body.error, status: body.error ? 404 : 200, json: async () => body };
};
import('./data-tab.js').then(async (tab) => {
  const bar = () => elements['data-systems'].children;
  const out = [];
  const snapshot = () => out.push({
    content: elements['data-content'].innerHTML,
    pressed: bar().filter((b) => b.attrs['aria-pressed'] === 'true').map((b) => b.textContent),
    requests: [...requests],
    legend: (elements['data-legend'] || node()).children.length,
  });
  await tab.ensureDataLoaded();
  snapshot();
  for (const name of clicks) {
    if (name.startsWith('choose ')) tab.chooseSystem(name.slice(7));
    else if (name === 'reopen') await tab.ensureDataLoaded();
    else bar().find((b) => b.textContent === name).listeners.click();
    await new Promise((done) => setTimeout(done, 20));
    snapshot();
  }
  console.log(JSON.stringify(out));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_tabs_load_each_system_once_and_show_errors(client, train_path, tmp_path):
    good = client.get("/dataset-info?system=Mass spring").get_json()
    responses = {
        "/systems": {"systems": [{"name": n} for n in ("Mass spring", "Pendulum")]},
        "/dataset-info?system=Mass spring": good,
        "/dataset-info?system=Pendulum": {"error": "gone <b>"},
    }
    js = tmp_path / "js"
    shutil.copytree(JS_DIR, js)
    (js / "package.json").write_text('{"type": "module"}')
    (js / "check.js").write_text(SCRIPT)
    clicks = ["Pendulum", "Mass spring", "reopen", "Pendulum"]
    result = subprocess.run(["node", "--unhandled-rejections=strict", "check.js", json.dumps([responses, clicks])],
                            cwd=js, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    first, error, back, reopened, retried = json.loads(result.stdout)

    assert first["pressed"] == ["Mass spring"]
    assert "Mass-spring-damper" in first["content"]
    assert "/download-data?system=Mass%20spring" in first["content"]
    assert first["legend"] == len(good["trajectories"])
    assert error["pressed"] == ["Pendulum"]
    assert "gone &lt;b>" in error["content"]
    assert back["content"] == reopened["content"] == first["content"]
    assert sum("Mass" in url for url in reopened["requests"]) == 1
    # A failed system is requested again.
    assert sum("Pendulum" in url for url in retried["requests"]) == 2


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_system_chosen_in_the_run_section_is_shown_on_opening(client, train_path, tmp_path):
    good = client.get("/dataset-info?system=Mass spring").get_json()
    responses = {
        "/systems": {"systems": [{"name": n} for n in ("Mass spring", "Pendulum")]},
        "/dataset-info?system=Mass spring": good,
        "/dataset-info?system=Pendulum": {**good, "name": "Pendulum"},
    }
    js = tmp_path / "js"
    shutil.copytree(JS_DIR, js)
    (js / "package.json").write_text('{"type": "module"}')
    (js / "check.js").write_text(SCRIPT)
    clicks = ["choose Pendulum", "reopen", "Mass spring", "reopen", "choose Pendulum", "reopen"]
    result = subprocess.run(["node", "--unhandled-rejections=strict", "check.js", json.dumps([responses, clicks])],
                            cwd=js, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    _, chosen, opened, _, kept, _, again = json.loads(result.stdout)

    # Choosing loads nothing until the section is opened.
    assert not any("Pendulum" in url for url in chosen["requests"])
    assert opened["pressed"] == ["Pendulum"]
    assert "/download-data?system=Pendulum" in opened["content"]
    # A system clicked in the section stays until another one is chosen.
    assert kept["pressed"] == ["Mass spring"]
    # Already loaded, but it has to be drawn again.
    assert again["pressed"] == ["Pendulum"]
    assert "/download-data?system=Pendulum" in again["content"]
    assert sum("Pendulum" in url for url in again["requests"]) == 1
