"""Runs the hyperparameter and script summary dialogs' JavaScript under Node with a minimal fake DOM."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from tests.test_metrics_tab import JS_DIR
from tests.test_training_progress import EXAMPLES

SUBMISSIONS = EXAMPLES.parents[1] / "leaderboard" / "submissions"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")

# Opens the dialog on a file and prints the message, or the text of each colored part.
SCRIPT = """
const node = () => ({
  children: [], text: '', hidden: false, listeners: {},
  set textContent(s) { this.text = String(s); this.children = []; },
  get textContent() { return this.text; },
  set innerHTML(s) { throw new Error('innerHTML is not allowed here'); },
  appendChild(c) { this.children.push(c); },
  addEventListener(name, f) { this.listeners[name] = f; },
  showModal() { this.open = true; },
});
const elements = {};
global.document = { getElementById: (id) => (elements[id] = elements[id] || node()), createElement: node };
const [name, status, text] = JSON.parse(process.argv[2]);
global.fetch = async () => ({ status, ok: status === 200, text: async () => text });
import(`./${name}-dialog.js`).then(async (dialog) => {
  const suffix = name === 'hparams' ? 'Hparams' : 'Summary';
  dialog[`init${suffix}Dialog`]();
  await dialog[`open${suffix}`]({ id: 'run_1', system: 'a', track: 'io' }, 'x');
  const message = elements[`${name}-message`];
  const code = elements[`${name}-code`];
  console.log(JSON.stringify({
    open: elements[`${name}-dialog`].open,
    message: message.hidden ? null : message.text,
    parts: code.hidden ? null : code.children.map((c) => [c.text, c.className || null]),
  }));
});
"""


@pytest.fixture
def show(tmp_path):
    shutil.copytree(JS_DIR, tmp_path / "js")
    (tmp_path / "js" / "package.json").write_text('{"type": "module"}')
    (tmp_path / "js" / "check.js").write_text(SCRIPT)

    def run(text, status=200, name="hparams"):
        out = subprocess.run(["node", "check.js", json.dumps([name, status, text])], cwd=tmp_path / "js",
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        return json.loads(out.stdout)

    return run


def test_file_is_shown_unchanged_with_keys_and_comments_marked(show):
    text = ('# Model\nhidden: [64, 64]   # units\nname: "a # b: c"  # it\'s\nurl: http://x#y\n'
            'nested:\n  - lr: 0.002\n\nhtml: <b>x</b>\n')
    state = show(text)
    assert state["open"] and state["message"] is None
    assert "".join(t for t, _ in state["parts"]) == text
    marked = {kind: [t for t, k in state["parts"] if k == f"hparams__{kind}"]
              for kind in ("key", "comment")}
    assert marked["key"] == ["hidden", "name", "url", "nested", "lr", "html"]
    assert marked["comment"] == ["# Model", "# units", "# it's"]


@pytest.mark.parametrize("text, status, message", [
    ("", 200, "is empty"), ("", 404, "was not found"), ("", 500, "responded with 500")])
def test_missing_or_empty_file_gives_a_message(show, text, status, message):
    state = show(text, status)
    assert message in state["message"] and state["parts"] is None


@pytest.mark.parametrize("script, expected", [
    ('# x\n\n"""A submission: b.\n\nSummary:\n    Model:  <b>\n      more\n\nRest.\n"""\nx = 1', "Model:  <b>\n  more\n"),
    ("'''A.\r\n\r\nsummary:\r\n  one'''", "one\n"),
    ('"""A.\n\nNo block."""\ny = """Summary:\n no"""', "A.\n\nNo block.\n"),  # the whole docstring
    ("import x\n\"\"\"Summary:\n  not at the top\"\"\"", None),
    ("", None),
])
def test_summary_comes_from_the_docstring(show, script, expected):
    state = show(script, name="summary")
    if expected is None:
        assert "does not have a description" in state["message"]
    else:
        assert "".join(t for t, _ in state["parts"]) == expected


@pytest.mark.parametrize("script", [*EXAMPLES.rglob("train.py"), *SUBMISSIONS.rglob("train.py")],
                         ids=lambda p: "/".join(p.parts[-4:-1]))
def test_shipped_scripts_have_a_compact_summary(show, script):
    parts = show(script.read_text(encoding="utf-8"), name="summary")["parts"]
    assert [t for t, kind in parts if kind] == ["Model:", "Learns:", "Data:", "Loss:", "Training:"]
    assert "".join(t for t, _ in parts).count("\n") == 5
