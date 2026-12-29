"""
Training Runner UI
------------------
A small Flask app that wraps benchmark_platform.train.runner.run_training behind
a form: the user uploads a training script and a hyperparameter YAML file,
picks a system and a track (input-output or input-state-output), hits "Run",
and watches the training loss, the percentage completed and the console output
live until the job finishes (or fails).

Run with:
    python -m benchmark_platform.app
Then open http://localhost:6006

Requires that 'benchmark_platform' (and PyYAML) is importable in whatever Python
environment you launch this app with (e.g. activate the right conda/venv first).
"""

import io
import os
import re
import json
import uuid
import shutil
import threading
import traceback
from pathlib import Path
from flask_cors import CORS
from contextlib import redirect_stdout, redirect_stderr
from flask import Flask, jsonify, render_template, request, send_file

app = Flask(__name__)

CORS(app)

# Where the uploaded training scripts / hyperparameter files are stored on the server.
UPLOAD_FOLDER = Path(__file__).parent / "uploaded_scripts"
UPLOAD_FOLDER.mkdir(exist_ok=True)

# Where the file browser starts if no path has been picked yet.
DEFAULT_BROWSE_DIR = str(Path.home())

# Where evaluation_results.json is written. Everything in it is public.
RESULTS_DIR = Path(__file__).parent / "static"

# Where predictions.npz is written. It contains the reference test trajectories,
# so this folder must never be served.
PREDICTIONS_DIR = Path(__file__).parent / "private_results"

# Training history of a submission, stored in its upload folder.
HISTORY_FILE = "training_history.json"

# Benchmark tracks: input-output (latent states, no access to reference states)
# or input-state-output (states available).
TRACKS = {"io": "Input-output", "ios": "Input-state-output"}

# Root folder of the datasets. Set PHS_DATA_DIR to use another location.
DATA_DIR = Path(os.environ.get("PHS_DATA_DIR") or Path(__file__).resolve().parent.parent / "data")

# Available systems and their training sets, laid out as
# <DATA_DIR>/<system>/train/data.h5, with the test set in <system>/test/data.h5.
AVAILABLE_SYSTEMS = {
    "Mass spring": str(DATA_DIR / "mass_spring" / "train" / "data.h5"),
    "Pendulum": str(DATA_DIR / "pendulum" / "train" / "data.h5"),
    "RLC circuit": str(DATA_DIR / "rlc_circuit" / "train" / "data.h5")
}

# Configs the datasets were generated from, see scripts/generate_dataset.py.
CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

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


def _run_job(job_id, train_script, train_data_path, hparams_path, track, save_path):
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

            print("Initializing training!")
            set_phase("training")

            model = run_training(
                train_script=Path(train_script),
                train_data_path=Path(train_data_path) if train_data_path else None,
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
                test_data_path=Path(train_data_path.replace('/train/', '/test/')),
                track=track,
                submission_id=Path(save_path).name,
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


@app.route("/")
def index():
    return render_template("index.html")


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
        with open(path) as f:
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
        return jsonify({"error": f"The training data of {name} is not on the server."}), 404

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
    submission_folder.mkdir(exist_ok=True)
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
        with open(path, "r") as f:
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
        args=(job_id, train_script, train_data_path, str(hparams_dst), track, save_path),
        daemon=True
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/browse")
def browse():
    """
    List a directory on the server so the frontend can render a simple file 
    browser. 'path' is the directory to list (defaults to DEFAULT_BROWSE_DIR);
    'filter' restricts files to a single extension, e.g. filter=py to only 
    show .py files (directories always show).
    """
    raw_path = request.args.get("path") or DEFAULT_BROWSE_DIR
    file_filter = (request.args.get("filter") or "").lstrip(".").lower()

    try:
        target = Path(raw_path).expanduser().resolve()
    except (OSError, RuntimeError):
        return jsonify({"error": f"Invalid path: {raw_path}"}), 400

    if not target.exists():
        return jsonify({"error": f"Path does not exist: {target}"}), 404

    # Browsing a file just shows its containing folder.
    if target.is_file():
        target = target.parent

    try:
        raw_entries = list(target.iterdir())
    except PermissionError:
        return jsonify({"error": f"Permission denied: {target}"}), 403
    except OSError as exc:
        return jsonify({"error": str(exc)}), 400

    dirs, files = [], []
    for entry in raw_entries:
        if entry.name.startswith("."):
            continue
        try:
            is_dir = entry.is_dir()
        except OSError:
            continue
        if is_dir:
            dirs.append(entry)
        elif not file_filter or entry.name.lower().endswith(f".{file_filter}"):
            files.append(entry)

    dirs.sort(key=lambda p: p.name.lower())
    files.sort(key=lambda p: p.name.lower())

    entries = [{"name": p.name, "path": str(p), "type": "dir"} for p in dirs]
    entries += [{"name": p.name, "path": str(p), "type": "file"} for p in files]

    parent = str(target.parent) if target.parent != target else None

    return jsonify({"path": str(target), "parent": parent, "entries": entries})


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


if __name__ == '__main__':
    app.run(debug=False, port=6006, threaded=True)
