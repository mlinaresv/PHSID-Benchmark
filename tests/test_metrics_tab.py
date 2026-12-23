"""Runs the metrics tab's JavaScript under Node with a minimal fake DOM."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS_DIR = Path(__file__).resolve().parent.parent / "benchmark_platform" / "static" / "js"

SCRIPT = """
const elements = {};
global.document = {
  getElementById: (id) => (elements[id] = elements[id] || { value: '', innerHTML: '' }),
  createElement: () => ({
    set textContent(s) { this.innerHTML = String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;'); },
  }),
};
const body = process.argv[2];
global.fetch = async () => ({ ok: true, json: async () => JSON.parse(body) });
import('./metrics-tab.js').then((tab) => {
  tab.ensureMetricsLoaded();
  setTimeout(() => console.log(elements['bm-content'].innerHTML), 50);
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_diverged_run_is_marked_in_the_table(tmp_path):
    shutil.copytree(JS_DIR, tmp_path / "js")
    (tmp_path / "js" / "package.json").write_text('{"type": "module"}')
    (tmp_path / "js" / "check.js").write_text(SCRIPT)
    results = {
        "run_1": {"system": "a", "track": "ios", "diverged": True, "metrics": {"state_rmse": None}},
        "run_2": {"system": "a", "track": "ios", "diverged": False, "metrics": {"state_rmse": 0.5}},
    }
    out = subprocess.run(["node", "check.js", json.dumps(results)], cwd=tmp_path / "js",
                         capture_output=True, text=True, check=True).stdout
    rows = out.split("<tr>")
    assert "diverged" in next(r for r in rows if "run_1" in r)
    assert "diverged" not in next(r for r in rows if "run_2" in r)
