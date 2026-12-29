#!/usr/bin/env python
"""Use the platform as a new user would: install it, run the app, export and verify a run.

Everything happens in a temporary folder: a new virtual environment, an empty PHS_HOME, and
the package built from this checkout (or --install another one). Only needs Python.

Usage:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --install git+https://github.com/mlinaresv/PHSID-Benchmark
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import venv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CPU_TORCH = "https://download.pytorch.org/whl/cpu"
started = time.time()


def step(text):
    print(f"[{time.time() - started:5.0f} s] {text}", flush=True)


def request(url, body=None, content_type="application/json"):
    headers = {"Content-Type": content_type} if body is not None else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=60) as r:
            return r.read()
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"{url} failed with {exc.code}: {exc.read().decode(errors='replace')}")


def upload(url, path):
    boundary = uuid.uuid4().hex
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n")
    body = head.encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    return json.loads(request(url, body, f"multipart/form-data; boundary={boundary}"))["path"]


def check_pages(base):
    """Load the page, and every script and style that it uses."""
    page = request(base + "/").decode()
    todo = re.findall(r'(?:src|href)="(/static/[^"]+)"', page)
    assert len(todo) == 2, todo
    seen = set()
    while todo:
        url = todo.pop()
        if url not in seen:
            seen.add(url)
            text = request(base + url).decode()
            todo += [url.rsplit("/", 1)[0] + "/" + m for m in re.findall(r"from '\./([\w-]+\.js)'", text)]
    assert len(seen) > 10, seen


def train(base, folder, track):
    systems = json.loads(request(base + "/systems"))["systems"]
    job = json.loads(request(base + "/run", json.dumps({
        "train_script": upload(base + "/upload-script", folder / "train.py"),
        "hparams_path": upload(base + "/upload-hparams", folder / "hparams.yaml"),
        "train_data_path": next(s["path"] for s in systems if s["name"] == "Mass spring"),
        "track": track,
    }).encode()))["job_id"]
    for _ in range(600):
        status = json.loads(request(f"{base}/status/{job}"))
        if status["status"] != "running":
            break
        time.sleep(0.5)
    assert status["status"] == "success", "\n".join(status["log"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", help="what to give to pip install (default: this checkout)")
    parser.add_argument("--port", type=int, default=6116)
    args = parser.parse_args()

    # The user's own packages and settings must not help.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "PHS_DATA_DIR", "VIRTUAL_ENV")}
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp).resolve()
        work = temp / "work"
        work.mkdir()
        env.update(PHS_HOME=str(temp / "home"), PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="")
        env.setdefault("OMP_NUM_THREADS", "2")

        def run(*command, ok=True):
            done = subprocess.run([str(c) for c in command], cwd=work, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            assert (done.returncode == 0) == ok, f"{command} ended with {done.returncode}:\n{done.stdout}"
            return done.stdout

        step("Installing in a new environment")
        venv.create(temp / "venv", with_pip=True)
        scripts = temp / "venv" / ("Scripts" if os.name == "nt" else "bin")
        python, phs = scripts / "python", scripts / "phs-benchmark"
        target = args.install
        if not target:
            source = temp / "source"
            for folder in ("phgen", "benchmark_platform"):
                shutil.copytree(ROOT / folder, source / folder, ignore=shutil.ignore_patterns("__pycache__"))
            for file in ("pyproject.toml", "README.md", "LICENSE"):
                shutil.copy(ROOT / file, source)
            run(python, "-m", "pip", "wheel", "--no-deps", "-w", temp / "dist", source)
            [target] = (temp / "dist").glob("*.whl")
        run(python, "-m", "pip", "install", "torch", "--index-url", CPU_TORCH)
        run(python, "-m", "pip", "install", target)

        step("Generating the datasets")
        run(phs, "data", "--system", "mass_spring")
        assert "Already there" in run(phs, "data", "--system", "mass_spring")
        run(phs, "examples", "examples")
        hparams = work / "examples" / "hparams.yaml"
        hparams.write_text(re.sub(r"(?m)^steps: \d+", "steps: 60", hparams.read_text(encoding="utf-8")),
                           encoding="utf-8")

        step("Starting the app")
        base = f"http://localhost:{args.port}"
        log = open(temp / "server.log", "w")
        server = subprocess.Popen([str(phs), "serve", "--port", str(args.port)], cwd=work, env=env,
                                  stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                assert server.poll() is None, (temp / "server.log").read_text()
                try:
                    urllib.request.urlopen(base, timeout=5).close()
                    break
                except OSError:
                    time.sleep(0.5)
            check_pages(base)
            try:
                urllib.request.urlopen(base + "/results", timeout=60).close()
                raise AssertionError("A new installation already has results.")
            except urllib.error.HTTPError as exc:
                assert exc.code == 404, exc
            for track in ("ios", "io"):
                step(f"Training the example on the {track} track")
                train(base, work / "examples", track)
            results = json.loads(request(base + "/results"))
            assert [r["track"] for r in results.values()] == ["ios", "io"]
            sid = results["run_1"]["submission_id"]
            assert len(json.loads(request(f"{base}/training-history?id={sid}"))["steps"]) == 60

            step("Exporting and verifying")
            archive = request(base + "/export-submission", json.dumps(
                {"id": sid, "method": "Smoke test", "author": "Nobody"}).encode())
        finally:
            server.terminate()
            server.wait()
            log.close()
        zipfile.ZipFile(io.BytesIO(archive)).extractall(work)
        run(phs, "export", "run_2", "--method", "Smoke test", "--author", "Nobody")
        submissions = work / "leaderboard" / "submissions"
        ios, io_track = (submissions / "mass_spring" / t / "smoke-test" for t in ("ios", "io"))
        run(phs, "verify", ios)
        run(phs, "verify", io_track)

        info_file = ios / "submission.json"
        saved = info_file.read_text(encoding="utf-8")
        info = json.loads(saved)
        info["metrics"]["state_rmse"] *= 0.9
        info_file.write_text(json.dumps(info), encoding="utf-8")
        assert "not reproduced" in run(phs, "verify", ios, ok=False)
        info_file.write_text(saved, encoding="utf-8")

        good = (ios / "model.pth").read_bytes()
        run(python, "-c", "import sys, torch; p = sys.argv[1]; c = torch.load(p, weights_only=False);"
            "c['state_dict']['J_raw'] *= 1.5; torch.save(c, p)", ios / "model.pth")
        assert "not reproduced" in run(phs, "verify", ios, ok=False)
        (ios / "model.pth").write_bytes(good)

        step("Building the leaderboard site")
        run(python, ROOT / "scripts" / "build_leaderboard.py", "--submissions", submissions,
            "--output", temp / "site")
        entries = json.loads((temp / "site" / "leaderboard.json").read_text(encoding="utf-8"))
        assert [e["id"] for e in entries] == ["Smoke test"] * 2
        step("Everything works")


if __name__ == "__main__":
    main()
