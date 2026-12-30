"""
Training Runner UI
------------------
A small Flask app that wraps benchmark_platform.train.runner.run_training behind
a form: the user uploads a training script and a hyperparameter YAML file,
picks a system and a track (input-output or input-state-output), hits "Run",
and watches the training loss, the percentage completed and the console output
live until the job finishes (or fails).

Run with:
    phs-benchmark serve
Then open http://localhost:6006

Uploaded scripts run as normal Python code, with your permissions. Only submit
scripts that you trust.
"""

import io
import re
import json
import uuid
import shutil
import zipfile
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from contextlib import redirect_stdout, redirect_stderr
from flask import Flask, jsonify, render_template, request, send_file

from benchmark_platform.paths import (
    CONFIG_DIR, LEADERBOARD_URL, PREDICTIONS_DIR, REPOSITORY_URL, RESULTS_DIR, RESULTS_FILE,
    SUBMISSIONS_DIR, SYSTEMS, data_path,
)

app = Flask(__name__)

# The server runs uploaded code, so only pages of the app itself may use it.
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

# Uploaded scripts and hyperparameters, one folder per submission.
UPLOAD_FOLDER = SUBMISSIONS_DIR

# Training history of a submission, stored in its upload folder.
HISTORY_FILE = "training_history.json"

# Benchmark tracks: input-output (latent states, no access to reference states)
# or input-state-output (states available).
TRACKS = {"io": "Input-output", "ios": "Input-state-output"}

# Available systems and their training sets.
AVAILABLE_SYSTEMS = {
    name: str(data_path(system.folder, "train")) for name, system in SYSTEMS.items()
}

# Number of training trajectories plotted in the "Data" section.
N_PREVIEW_RUNS = 5

# In-memory job store. Fine for a single-user / internal tool.
# job = {"status": "running"|"success"|"error", "log": [str, ...], "error": str|None,
#        "phase": "preparing"|"training"|"evaluating",
#        "steps": [[step, loss|None], ...],   one entry per reported optimizer step
#        "learning_rates": [float|None, ...],  parallel to "steps"
#        "total_steps": int|None}
JOBS = {}
JOBS_LOCK = threading.Lock()


class _LiveLogWriter(io.TextIOBase):
    """A file-like object that appends written text to a job's log list
    line-by-line, so the frontend can poll and see output as it happens."""

    def __init__(self, job_id):
        self.job_id = job_id
        self._buffer = ""

    def write(self, s):
        self._buffer += s
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            with JOBS_LOCK:
                JOBS[self.job_id]["log"].append(line)
        return len(s)

    def flush(self):
        pass


def _new_job():
    return {"status": "running", "log": [], "error": None,
            "phase": "preparing", "steps": [], "learning_rates": [], "total_steps": None}


def _save_history(job_id, save_path):
    """Write the training history of a job next to its script, so the results
    section can still show it after the server restarts."""
    with JOBS_LOCK:
        job = JOBS[job_id]
        history = {
            "total_steps": job["total_steps"],
            "steps": [[step, loss, lr] for (step, loss), lr
                      in zip(job["steps"], job["learning_rates"])],
        }
    with open(Path(save_path) / HISTORY_FILE, "w") as f:
        json.dump(history, f, allow_nan=False)


def _run_job(job_id, train_script, train_data_path, hparams_path, track, save_path, submitted_at):
    writer = _LiveLogWriter(job_id)

    def set_phase(phase):
        with JOBS_LOCK:
            JOBS[job_id]["phase"] = phase

    def on_step(loss, step, total_steps, learning_rate):
        with JOBS_LOCK:
            JOBS[job_id]["steps"].append([step, loss])
            JOBS[job_id]["learning_rates"].append(learning_rate)
            JOBS[job_id]["total_steps"] = total_steps

    try:
        with redirect_stdout(writer), redirect_stderr(writer):
            # Imported here so the app can still start even if
            # benchmark_platform isn't on the path until the env is right.
            from benchmark_platform.train.runner import run_training

            from phgen.io.dataset_reader import DatasetReader

            train_path = Path(train_data_path)
            with DatasetReader(train_path) as reader:
                train_data_id = reader.data_id

            print("Initializing training!")
            set_phase("training")

            model = run_training(
                train_script=Path(train_script),
                train_data_path=train_path,
                hparams_path=Path(hparams_path),
                track=track,
                on_step=on_step,
            )

            print("Training finished!")
            _save_history(job_id, save_path)
            set_phase("evaluating")

            from benchmark_platform.train.runner import save_model, load_model

            save_model(model, f'{save_path}/model.pth')

            print('Model saved!')
            print("=" * 70)
            print('EVALUATION')
            print("=" * 70)

            eval_model = load_model(Path(train_script), f'{save_path}/model.pth')
            print("Model loaded successfully")

            from benchmark_platform.test.evaluator import evaluate_model

            evaluate_model(
                model=eval_model,
                test_data_path=train_path.parent.parent / "test" / train_path.name,
                track=track,
                submission_id=Path(save_path).name,
                train_data_id=train_data_id,
                submitted_at=submitted_at,
                output_dir=RESULTS_DIR,
                save_predictions=True,
                predictions_dir=PREDICTIONS_DIR,
                input_key='u',
                output_key='y',
            )

        with JOBS_LOCK:
            if writer._buffer:
                JOBS[job_id]["log"].append(writer._buffer)
            JOBS[job_id]["status"] = "success"

    except Exception as exc:
        tb = traceback.format_exc()
        with JOBS_LOCK:
            if writer._buffer:
                JOBS[job_id]["log"].append(writer._buffer)
            JOBS[job_id]["log"].append(tb)
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(exc)


@app.before_request
def refuse_other_sites():
    """Keep other websites open in the browser from using the server. The host check
    stops sites whose name was pointed at this computer (DNS rebinding)."""
    try:
        host = urlsplit(f"//{request.host}").hostname
    except ValueError:
        host = None
    if host not in LOCAL_HOSTS:
        return jsonify({"error": "This server only accepts local requests."}), 403
    origin = request.headers.get("Origin")
    if request.method not in ("GET", "HEAD") and origin and urlsplit(origin).netloc != request.host:
        return jsonify({"error": "Requests from other sites are not allowed."}), 403


@app.route("/")
def index():
    return render_template("index.html", leaderboard_url=LEADERBOARD_URL,
                           repository_url=REPOSITORY_URL)


def _has_history(run):
    sid = str(run.get("submission_id"))
    return bool(_SUBMISSION_ID_RE.fullmatch(sid)) and (Path(UPLOAD_FOLDER) / sid / HISTORY_FILE).is_file()


def _with_details(run):
    """The run with its submission time and the name of its method, if they are known."""
    from benchmark_platform.leaderboard import script_method, submission_time

    scripts = sorted((Path(UPLOAD_FOLDER) / run["submission_id"]).glob("*.py"))
    script = scripts[0] if scripts else None
    details = {"method": script and script_method(script), "submitted_at": submission_time(run, script)}
    return {**run, **{k: v for k, v in details.items() if v}}


@app.route("/results")
def results():
    """The metrics of the runs made on this computer: those that still have their
    training history, which the app saves for every run before evaluating it."""
    path = Path(RESULTS_DIR) / RESULTS_FILE
    runs = {}
    if path.is_file():
        with open(path) as f:
            runs = {run_id: _with_details(run) for run_id, run in json.load(f).items() if _has_history(run)}
    if not runs:
        return jsonify({"error": "There are no results yet."}), 404
    # Not jsonify, which would sort the runs by name (run_10 before run_2).
    response = app.response_class(json.dumps(runs), mimetype="application/json")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/systems")
def get_systems():
    """Return the list of available systems."""
    return jsonify({
        "systems": [
            {"name": name, "path": path}
            for name, path in AVAILABLE_SYSTEMS.items()
        ]
    })


@app.route("/tracks")
def get_tracks():
    """Return the available benchmark tracks."""
    return jsonify({
        "tracks": [{"id": k, "name": v} for k, v in TRACKS.items()]
    })


@app.route("/download-data")
def download_data():
    """Stream a system's training data file to the client.

    Expects ?system=<name> where <name> is one of the keys in
    AVAILABLE_SYSTEMS. We deliberately look the path up from that trusted
    dict rather than accepting a raw filesystem path from the query string,
    so this endpoint can't be used to fetch arbitrary files off the server.
    """
    system_name = request.args.get("system", "")
    data_path = AVAILABLE_SYSTEMS.get(system_name)

    if not data_path:
        return jsonify({"error": f"Unknown system: {system_name}"}), 404

    p = Path(data_path)
    if not p.exists() or not p.is_file():
        return jsonify({"error": f"Data file not found on server: {p}"}), 404

    return send_file(
        str(p),
        as_attachment=True,
        download_name=f"{system_name.replace(' ', '_').lower()}_{p.name}",
    )


def _generation_config(system_name):
    """The config that generates a system's dataset, or {} if there is none."""
    import yaml
    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        with open(path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        if isinstance(config, dict) and config.get("system") == system_name:
            return config
    return {}


def _describe(info, params):
    """A SystemInfo as JSON data. Lists, because jsonify sorts the keys of dicts."""
    def rows(names):
        return [{"name": n, "symbol": symbol, "meaning": meaning}
                for n, (symbol, meaning) in names.items()]

    return {
        "title": info.title,
        "description": info.description,
        "states": rows(info.states),
        "inputs": rows(info.inputs),
        "outputs": rows(info.outputs),
        "params": [{**row, "value": params.get(row["name"])} for row in rows(info.symbols)],
        "hamiltonian": info.hamiltonian,
        "J": info.J, "R": info.R, "G": info.G,
    }


@app.route("/dataset-info")
def dataset_info():
    """Describe a system (?system=<name>) and its training set, with the states of
    a few training trajectories. The test set is never opened."""
    name = request.args.get("system", "")
    data_path = AVAILABLE_SYSTEMS.get(name)
    if not data_path:
        return jsonify({"error": f"Unknown system: {name}"}), 404
    if not Path(data_path).is_file():
        return jsonify({"error": f"The training data of {name} is missing. Run: phs-benchmark data"}), 404

    from phgen.core.registry import SYSTEM_REGISTRY
    import phgen.systems  # noqa: F401  (registers the systems)
    from phgen.io.dataset_reader import DatasetReader

    with DatasetReader(data_path) as reader:
        run_ids = [row["run_id"] for row in reader.manifest() if row["success"]]
        runs = [reader.read_run(i) for i in run_ids[:N_PREVIEW_RUNS]]
    if not runs:
        return jsonify({"error": f"The training data of {name} has no trajectories."}), 404

    first = runs[0]
    system_cls = SYSTEM_REGISTRY.get(first["system_name"])
    info = system_cls.info if system_cls else None
    config = _generation_config(first["system_name"])
    t = first["t"]
    return jsonify({
        "name": name,
        "info": _describe(info, first["params"]) if info else None,
        "state_names": first["state_names"],
        "n_trajectories": len(run_ids),
        "n_samples": len(t),
        "duration": float(f"{t[-1] - t[0]:.6g}"),
        "dt": float(f"{t[1] - t[0]:.6g}") if len(t) > 1 else None,
        "file_size": Path(data_path).stat().st_size,
        # Not stored in the data file, so taken from the config.
        "control": config.get("control"),
        "initial_state": [{"name": n, **config["initial_state_spec"][n]}
                          for n in first["state_names"]
                          if n in (config.get("initial_state_spec") or {})],
        "trajectories": [
            {"run_id": i, "x": [[float(f"{v:.5g}") for v in row] for row in run["x"]]}
            for i, run in zip(run_ids, runs)
        ],
    })


def _save_upload(allowed_extensions):
    """Shared upload logic: validate the extension, save the file in a fresh
    unique folder and return (response, status)."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    if not file.filename.lower().endswith(allowed_extensions):
        allowed = ", ".join(allowed_extensions)
        return jsonify({"error": f"Only {allowed} files are allowed."}), 400

    # Save with a unique folder to avoid collisions. Use the basename only so a
    # crafted filename can't escape the folder.
    submission_folder = UPLOAD_FOLDER / uuid.uuid4().hex
    submission_folder.mkdir(parents=True)
    save_path = submission_folder / Path(file.filename).name
    file.save(str(save_path))

    return jsonify({"path": str(save_path)}), 200


@app.route("/upload-script", methods=["POST"])
def upload_script():
    """Receive a training script uploaded from the user's local machine,
    save it to the server, and return the server-side path."""
    return _save_upload((".py",))


@app.route("/upload-hparams", methods=["POST"])
def upload_hparams():
    """Receive a hyperparameter YAML file, validate that it parses to a
    mapping, save it to the server and return the server-side path."""
    response, status = _save_upload((".yaml", ".yml"))
    if status != 200:
        return response, status

    import yaml
    path = Path(response.get_json()["path"])
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        return jsonify({"error": f"Invalid YAML: {exc}"}), 400
    if content is not None and not isinstance(content, dict):
        return jsonify({"error": "The YAML must contain a mapping (key: value pairs)."}), 400

    return response, status


_SUBMISSION_ID_RE = re.compile(r"^[0-9a-f]{32}$")


@app.route("/download-submission")
def download_submission():
    """Download the training script or hyperparameter file of a submission.

    Expects ?id=<submission_id>&file=script|hparams. The id is the name of the
    submission's upload folder (a uuid hex), validated with a strict regex so
    the endpoint can't be used to read arbitrary files off the server.
    """
    sid = request.args.get("id", "")
    kind = request.args.get("file", "")

    if not _SUBMISSION_ID_RE.match(sid):
        return jsonify({"error": "Invalid submission id."}), 400

    folder = UPLOAD_FOLDER / sid
    if kind == "hparams":
        candidate = folder / "hparams.yaml"
    elif kind == "script":
        scripts = sorted(folder.glob("*.py"))
        candidate = scripts[0] if scripts else None
    else:
        return jsonify({"error": "file must be 'script' or 'hparams'."}), 400

    if candidate is None or not candidate.is_file():
        return jsonify({"error": "File not found for this submission."}), 404

    return send_file(str(candidate), as_attachment=True, download_name=candidate.name)


@app.route("/training-history")
def training_history():
    """Return the training history of a submission (?id=<submission_id>) as
    {"total_steps": int|None, "steps": [[step, loss|None, learning_rate|None], ...]}."""
    sid = request.args.get("id", "")
    if not _SUBMISSION_ID_RE.fullmatch(sid):
        return jsonify({"error": "Invalid submission id."}), 400

    path = UPLOAD_FOLDER / sid / HISTORY_FILE
    if not path.is_file():
        return jsonify({"error": "No training history was saved for this submission."}), 404
    return send_file(str(path.resolve()), mimetype="application/json")


@app.route("/export-submission", methods=["POST"])
def export_submission():
    """Download a run as a zip for the online leaderboard. Expects JSON with the
    submission id, method and author, and optionally a description and a link."""
    from benchmark_platform.leaderboard import LeaderboardError, export_run

    data = request.get_json(force=True)
    fields = {k: str(data.get(k) or "") for k in ("method", "author", "description", "link")}
    sid = str(data.get("id") or "")
    if not _SUBMISSION_ID_RE.fullmatch(sid):
        return jsonify({"error": "Invalid submission id."}), 400
    try:
        files = export_run(sid, **fields, submissions_dir=UPLOAD_FOLDER, results_dir=RESULTS_DIR)
    except LeaderboardError as exc:
        return jsonify({"error": str(exc)}), 400

    content = io.BytesIO()
    with zipfile.ZipFile(content, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    content.seek(0)
    return send_file(content, mimetype="application/zip", as_attachment=True,
                     download_name="phs-submission.zip")


def _inside_uploads(p: Path) -> bool:
    """True if p resolves to a location inside UPLOAD_FOLDER."""
    try:
        p.resolve().relative_to(UPLOAD_FOLDER.resolve())
        return True
    except ValueError:
        return False


@app.route("/run", methods=["POST"])
def run():
    data = request.get_json(force=True)
    train_script = (data.get("train_script") or "").strip()
    train_data_path = (data.get("train_data_path") or "").strip()
    hparams_path = (data.get("hparams_path") or "").strip()
    track = (data.get("track") or "").strip().lower()

    if not train_script:
        return jsonify({"error": "Training script path is required"}), 400
    if not hparams_path:
        return jsonify({"error": "Hyperparameter YAML path is required"}), 400
    if track not in TRACKS:
        return jsonify({"error": f"Track must be one of: {', '.join(TRACKS)}"}), 400

    script_path = Path(train_script)
    hparams_src = Path(hparams_path)

    # Only files that came through the upload endpoints are accepted.
    if not (_inside_uploads(script_path) and _inside_uploads(hparams_src)):
        return jsonify({"error": "Files must come from the upload endpoints."}), 400
    if not script_path.is_file() or not hparams_src.is_file():
        return jsonify({"error": "Uploaded file not found on the server."}), 400

    if not train_data_path or not Path(train_data_path).is_file():
        return jsonify({"error": "The dataset is missing. Run: phs-benchmark data"}), 400

    # Everything of a submission lives in the script's folder:
    #   <script>.py, hparams.yaml, model.pth, training_history.json
    save_path = script_path.parent
    hparams_dst = save_path / "hparams.yaml"

    if hparams_src.resolve() != hparams_dst.resolve():
        try:
            shutil.move(str(hparams_src), str(hparams_dst))
        except OSError as exc:
            return jsonify({"error": f"Could not store hyperparameters: {exc}"}), 400
        try:
            hparams_src.parent.rmdir()   # remove the now-empty upload folder
        except OSError:
            pass

    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = _new_job()

    thread = threading.Thread(
        target=_run_job,
        args=(job_id, train_script, train_data_path, str(hparams_dst), track, save_path,
              datetime.now(timezone.utc).isoformat(timespec="seconds")),
        daemon=True
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/status/<job_id>")
def status(job_id):
    """Current state of a job. ?since=<n> skips the first n reported steps, so
    the frontend only downloads the part of the loss curve it does not have."""
    since = max(request.args.get("since", 0, type=int), 0)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return jsonify({"error": "Unknown job id"}), 404
        # Return a shallow copy so we're not holding the lock during JSON encoding.
        return jsonify({
            "status": job["status"],
            "log": list(job["log"]),
            "error": job["error"],
            "phase": job["phase"],
            "steps": job["steps"][since:],
            "total_steps": job["total_steps"],
        })


def serve(port=6006):
    """Start the server, reachable from this computer only."""
    app.run(host="127.0.0.1", debug=False, port=port, threaded=True)


if __name__ == '__main__':
    serve()
