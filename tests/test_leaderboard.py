"""Export of a run, check of a submission, and the public site."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch

from benchmark_platform import leaderboard
from benchmark_platform.leaderboard import LeaderboardError, load_submission, verify
from phgen.io.dataset_reader import DatasetReader
from tests.test_training_progress import EXAMPLES, example_hparams, submit  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build_leaderboard import build  # noqa: E402
import check_pull_request  # noqa: E402
from check_pull_request import changed_folders  # noqa: E402

INFO = {"method": "PHNN (small)", "author": "Ada", "description": "", "link": ""}


@pytest.fixture
def run(submit, tmp_path, monkeypatch):  # noqa: F811
    """A finished run, on small data that counts as the reference. Returns export(**info)."""
    test_data = tmp_path / "data" / "mass_spring" / "test" / "data.h5"
    client, _, job = submit((EXAMPLES / "train.py").read_bytes(), example_hparams(steps=3), "ios")
    assert job["status"] == "success", job["log"]
    with DatasetReader(test_data) as reader:
        monkeypatch.setattr(leaderboard, "reference_data_id", lambda *_, i=reader.data_id: i)
    results_file = tmp_path / "results" / "evaluation_results.json"
    sid = json.loads(results_file.read_text())["run_1"]["submission_id"]

    def export(**changes):
        return client.post("/export-submission", json={"id": sid, **INFO, **changes})

    export.results_file, export.test_data = results_file, test_data
    export.upload = tmp_path / "uploads" / sid
    return export


@pytest.fixture
def bundle(run, tmp_path):
    """The exported submission, unzipped."""
    response = run()
    assert response.status_code == 200, response.get_json()
    zipfile.ZipFile(io.BytesIO(response.data)).extractall(tmp_path / "repo")
    folder = tmp_path / "repo" / "leaderboard" / "submissions" / "mass_spring" / "ios" / "phnn-small"
    assert sorted(p.name for p in folder.iterdir()) == [
        "hparams.yaml", "model.pth", "submission.json", "train.py", "training_history.json"]
    return folder


def edit(folder, **changes):
    path = folder / "submission.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


def test_exported_run_is_reproduced_and_has_no_local_paths(bundle, run, tmp_path):
    assert verify(bundle, run.test_data)["method"] == INFO["method"]
    for name in ("submission.json", "training_history.json", "hparams.yaml"):
        assert str(tmp_path) not in (bundle / name).read_text()
    assert str(tmp_path).encode() not in (bundle / "model.pth").read_bytes()


def test_submission_time_is_exported_checked_and_optional(bundle, run, tmp_path):
    saved = json.loads(run.results_file.read_text())
    submitted_at = saved["run_1"].pop("submitted_at")
    assert load_submission(bundle)["submitted_at"] == submitted_at
    for bad in ("yesterday", "2026-13-01T00:00:00+00:00", "2026-01-01T00:00:00", None):
        edit(bundle, submitted_at=bad)
        with pytest.raises(LeaderboardError, match="submitted_at"):
            load_submission(bundle)

    # A run of an older version: the time at which its script was uploaded.
    run.results_file.write_text(json.dumps(saved))
    os.utime(run.upload / "train.py", (1_700_000_000, 1_700_000_000))
    archive = zipfile.ZipFile(io.BytesIO(run().data))
    [name] = [n for n in archive.namelist() if n.endswith("submission.json")]
    info = json.loads(archive.read(name))
    assert info["submitted_at"] == "2023-11-14T22:13:20+00:00"

    # An older submission, without the field.
    del info["submitted_at"]
    (bundle / "submission.json").write_text(json.dumps(info))
    [entry] = build(bundle.parents[2], tmp_path / "site")
    assert entry["submitted_at"] is None


def test_verifying_leaves_the_folder_as_it_was(bundle, run, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", False)  # the default of Python
    before = sorted(p.name for p in bundle.iterdir())
    for _ in range(2):
        verify(bundle, run.test_data)
        assert sorted(p.name for p in bundle.iterdir()) == before


def test_changed_metrics_or_weights_are_rejected(bundle, run):
    good = json.loads((bundle / "submission.json").read_text())["metrics"]
    for metrics in ({**good, "state_rmse": good["state_rmse"] * 0.9}, {**good, "sim_rmse": None}):
        edit(bundle, metrics=metrics)
        with pytest.raises(LeaderboardError, match="not reproduced"):
            verify(bundle, run.test_data)
    edit(bundle, metrics=good)
    checkpoint = torch.load(bundle / "model.pth", weights_only=False)
    checkpoint["state_dict"]["J_raw"] *= 1.5
    torch.save(checkpoint, bundle / "model.pth")
    with pytest.raises(LeaderboardError, match="not reproduced"):
        verify(bundle, run.test_data)


@pytest.mark.parametrize("change, message", [
    ({"method": '"><img src=x>'}, "method name"),
    ({"method": "../../x"}, "method name"),
    ({"author": " "}, "author"),
    ({"link": "javascript:alert(1)"}, "link"),
    ({"link": 'https://x" onclick="y'}, "link"),
])
def test_export_refuses_bad_text(run, change, message):
    response = run(**change)
    assert response.status_code == 400 and message in response.get_json()["error"]


def test_export_refuses_runs_that_do_not_count(run):
    saved = run.results_file.read_text()

    def refuse(change, message):
        results = json.loads(saved)
        change(results["run_1"])
        run.results_file.write_text(json.dumps(results))
        response = run()
        assert response.status_code == 400 and message in response.get_json()["error"]

    refuse(lambda r: r.update(diverged=True), "diverged")
    refuse(lambda r: r["metadata"].pop("test_data_id"), "reference test set")
    refuse(lambda r: r["metadata"].update(train_data_id="other"), "reference train set")
    refuse(lambda r: r["metadata"].update(benchmark_version="0"), "benchmark version")
    run.results_file.write_text(saved)
    with open(run.upload / "model.pth", "ab") as f:
        f.write(bytes(10_000_000))
    assert "limit" in run().get_json()["error"]
    (run.upload / "model.pth").unlink()
    assert "model.pth" in run().get_json()["error"]


def test_submission_files_are_checked_without_running_them(bundle, tmp_path):
    (bundle / "train.py").write_text("raise SystemExit('was run')")
    load_submission(bundle)
    moved = bundle.with_name("other")
    shutil.copytree(bundle, moved)
    with pytest.raises(LeaderboardError, match="folder must be"):
        load_submission(moved)
    (bundle / "extra.sh").write_text("")
    with pytest.raises(LeaderboardError, match="Unexpected file"):
        load_submission(bundle)
    (bundle / "extra.sh").unlink()
    (bundle / "hparams.yaml").unlink()
    (bundle / "hparams.yaml").symlink_to(tmp_path / "results")
    with pytest.raises(LeaderboardError, match="normal file"):
        load_submission(bundle)


def test_pull_request_may_only_change_submissions():
    folder = "leaderboard/submissions/mass_spring/ios/phnn"
    assert changed_folders([f"{folder}/train.py", f"{folder}/model.pth"]) == [folder]
    for path in ("README.md", ".github/workflows/x.yml", "leaderboard/submissions/x.py",
                 f"{folder}/../../x", f"{folder}/sub/train.py"):
        with pytest.raises(SystemExit):
            changed_folders([f"{folder}/train.py", path])


@pytest.mark.parametrize("method, author, accepted", [
    ("PHNN (small)", "Ada", True),
    ("PHNN (small)", " ada ", True),
    ("phnn small", "Bob", False),  # the same folder
    ("PHNN (Bob)", "Bob", True),
])
def test_pull_request_cannot_replace_the_entry_of_another_author(
        bundle, run, tmp_path, monkeypatch, capsys, method, author, accepted):
    repo = tmp_path / "repo"

    def commit():
        for command in (["add", "."], ["-c", "user.name=x", "-c", "user.email=x@x", "-c", "commit.gpgsign=false",
                                       "commit", "-qm", "x", "--allow-empty"]):
            subprocess.run(["git", *command], cwd=repo, check=True)
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True,
                              text=True).stdout.strip()

    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    base = commit()
    response = run(method=method, author=author, description="An update")
    zipfile.ZipFile(io.BytesIO(response.data)).extractall(repo)
    if author.strip() != author:
        edit(bundle, author=author)
    head = commit()

    monkeypatch.chdir(repo)
    monkeypatch.setattr(sys, "executable", shutil.which("true"))  # the evaluation has its own tests
    if accepted:
        check_pull_request.main(base, head)
        assert "NOT ACCEPTED" not in capsys.readouterr().out
    else:
        with pytest.raises(SystemExit):
            check_pull_request.main(base, head)
        assert "already an entry of 'Ada'" in capsys.readouterr().out


SITE = """
const node = (tag) => ({
  tag, children: [], attrs: {}, listeners: {}, text: '', value: '',
  set textContent(s) { this.text = String(s); this.children = []; },
  get textContent() { return this.text; },
  set innerHTML(s) { throw new Error('innerHTML is not allowed here'); },
  setAttribute(k, v) { this.attrs[k] = v; },
  appendChild(c) { this.children.push(c); },
  addEventListener(name, f) { this.listeners[name] = f; },
});
const elements = {};
global.ResizeObserver = class { observe() {} };
global.document = { getElementById: (id) => (elements[id] = elements[id] || node(id)), createElement: node };
global.fetch = async () => ({ ok: true, json: async () => JSON.parse(process.argv[2]) });
import('./leaderboard.js').then(async () => {
  await new Promise((done) => setTimeout(done, 50));
  const all = [];
  const walk = (n) => { all.push({ tag: n.tag, text: n.text, href: n.attrs.href }); n.children.forEach(walk); };
  walk(elements['lb-content']);
  console.log(JSON.stringify(all));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_site_lists_the_submissions_safely(bundle, tmp_path):
    output = tmp_path / "site"
    [entry] = build(bundle.parents[2], output)
    assert (output / entry["path"] / "model.pth").is_file()
    assert entry["id"] == "PHNN (SMALL)"
    assert "submissions" in entry["path"] and str(tmp_path) not in (output / "leaderboard.json").read_text()

    (output / "js" / "package.json").write_text('{"type": "module"}')
    (output / "js" / "check.js").write_text(SITE)
    entry["submitted_at"] = "2026-12-30T12:05:00+00:00"
    best = {**entry, "submitted_at": None, "id": "Best", "metrics": {k: 0 for k in entry["metrics"]}}
    evil = {**entry, "id": "Evil", "author": "<b>x</b>", "link": "javascript:alert(1)",
            "metrics": {k: None for k in entry["metrics"]}}
    out = subprocess.run(["node", "check.js", json.dumps([evil, entry, best])], cwd=output / "js",
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    nodes = json.loads(out.stdout)
    methods = [n["text"] for n in nodes if n["text"] in ("Best", "Evil", entry["id"])]
    times = [n["text"] for n in nodes if n["text"] == "—" or n["text"].startswith("30 Dec 2026, ")]
    assert times.count("—") >= 1 and len(times) - times.count("—") == 2
    assert methods == ["Best", entry["id"], "Evil"]  # lowest error first, missing values last
    assert "<b>x</b>" in [n["text"] for n in nodes]  # shown as text
    hrefs = [n["href"] for n in nodes if n.get("href")]
    assert [n["text"] for n in nodes if n["tag"] == "button"].count("View") == 2 * 3  # summary and hyperparameters
    assert f"{entry['path']}/train.py" in hrefs and not any("javascript" in h for h in hrefs)


def test_site_without_submissions(tmp_path):
    (tmp_path / "submissions").mkdir()
    assert build(tmp_path / "submissions", tmp_path / "site") == []
    assert json.loads((tmp_path / "site" / "leaderboard.json").read_text()) == []


def test_site_leaves_out_invalid_submissions(bundle, tmp_path, capsys):
    edit(bundle, benchmark_version="0")
    assert build(bundle.parents[2], tmp_path / "site") == []
    assert "Left out" in capsys.readouterr().out
