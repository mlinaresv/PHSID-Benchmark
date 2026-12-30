# runner.py
 
import sys
import math
import yaml
import torch
import inspect
import functools
import torch.nn as nn
from pathlib import Path
import importlib.util
from typing import Callable, Optional
from benchmark_platform.test.dataset import H5TrajectoryDataset
 
TRACKS = ("io", "ios")  # input-output  /  input-state-output
 
 
class TrainingError(Exception):
    pass
 
 
def _record_init_args(cls):
    """Wrap cls.__init__ so instances remember their outermost constructor call."""
    orig_init = cls.__init__
 
    @functools.wraps(orig_init)
    def wrapped(self, *args, **kwargs):
        if not hasattr(self, "_init_record"):
            object.__setattr__(self, "_init_record", (args, kwargs))
        orig_init(self, *args, **kwargs)
 
    cls.__init__ = wrapped
 
 
def load_train_module(train_script: Path):
    """
    Dynamically import user's train.py.
    """
    module_name = "user_train"
    spec = importlib.util.spec_from_file_location(module_name, train_script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
 
    for _, cls in inspect.getmembers(module, inspect.isclass):
        if issubclass(cls, nn.Module) and cls.__module__ == module.__name__:
            _record_init_args(cls)
    return module
 
 
def save_model(model, path):
    if not hasattr(model, "_init_record"):
        raise RuntimeError(
            "Model class was not instrumented. Load train.py with load_train_module()"
        )
    args, kwargs = model._init_record
    # torch.save writes the whole storage behind a tensor. A weight that is a view of a
    # larger tensor, such as a training batch, would take all of it into the file.
    state_dict = {key: value.clone() if torch.is_tensor(value) else value
                  for key, value in model.state_dict().items()}
    torch.save(
        {
            "class_name": type(model).__name__,
            "init_args": args,
            "init_kwargs": kwargs,
            "state_dict": state_dict,
        },
        path,
    )
 
 
def load_model(train_script: Path, path, device="cpu"):
    module = load_train_module(train_script)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cls = getattr(module, ckpt["class_name"])
    model = cls(*ckpt["init_args"], **ckpt["init_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()
 
 
def load_hparams(hparams_path: Optional[Path]) -> dict:
    """Read the hyperparameter YAML file. The top level must be a mapping."""
    if hparams_path is None:
        return {}
    hparams_path = Path(hparams_path)
    if not hparams_path.is_file():
        raise TrainingError(f"Hyperparameter file not found: {hparams_path}")
    try:
        with open(hparams_path, "r", encoding="utf-8") as f:
            hparams = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise TrainingError(f"Could not parse hyperparameter YAML:\n{e}")
    if hparams is None:
        hparams = {}
    if not isinstance(hparams, dict):
        raise TrainingError("The hyperparameter YAML must contain a mapping (key: value pairs).")
    return hparams
 
 
class _IOTrackView(torch.utils.data.Dataset):
    """Dataset view for the input-output track: the user's training code only
    sees inputs and outputs, never the (physical) states.
 
    NOTE: this assumes H5TrajectoryDataset returns the states under
    'trajectory' / 'initial_condition' (as evaluator.py uses them). Adjust
    STATE_KEYS if your dataset uses other names."""
 
    STATE_KEYS = ("trajectory", "initial_condition", "states", "x")
 
    def __init__(self, dataset):
        self.dataset = dataset
 
    def __len__(self):
        return len(self.dataset)
 
    def __getitem__(self, idx):
        sample = dict(self.dataset[idx])
        for k in self.STATE_KEYS:
            sample.pop(k, None)
        return sample
 
    def __getattr__(self, name):
        if name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)
 
 
def _make_report(on_step: Callable):
    """Build the report() function handed to the user's train(). It checks and
    converts the values, then calls on_step(loss, step, total_steps, learning_rate).
    A script that does not pass its learning rate gets None there."""

    def report(loss, step, total_steps, learning_rate=None):
        loss, step, total_steps = float(loss), int(step), int(total_steps)
        if total_steps < 1 or step < 1:
            raise ValueError(
                f"report() needs step >= 1 and total_steps >= 1, got {step} and {total_steps}"
            )
        if learning_rate is not None:
            learning_rate = float(learning_rate)
            if not math.isfinite(learning_rate):
                learning_rate = None
        # NaN and Infinity are not valid JSON: a diverged loss is passed on as None.
        on_step(loss if math.isfinite(loss) else None, step, total_steps, learning_rate)

    return report
 
 
def run_training(
        train_script: Path,
        train_data_path: Path,
        hparams_path: Optional[Path] = None,
        track: str = "ios",
        on_step: Optional[Callable] = None,
):
    """
    Execute user's train.py and return the trained model.
 
    The user's script must define:
        train(train_data, hparams=None, track=None, report=None) -> nn.Module
    `hparams` is the dict loaded from the YAML file, `track` is "io" or "ios".
    On the IO track the model should also define initial_state(u, y), see evaluator.py.
    `report` is a function to call once after every optimizer step, as
    report(loss, step, total_steps, learning_rate), with step counted from 1. It
    feeds the loss curve and the percentage shown in the app, through `on_step`.
    learning_rate is optional: the rate used in that step, shown in the results.
    These arguments are optional in the signature; hparams is required if a
    YAML file was provided.
    """
    if track not in TRACKS:
        raise TrainingError(f"Unknown track '{track}'. Expected one of {TRACKS}.")
 
    # Load user's code
    print("=" * 70)
    print("# Loading the user's train module...")
    train_module = load_train_module(train_script)
 
    if not hasattr(train_module, "train"):
        raise TrainingError(
            "train.py must contain a train(train_data, hparams) function"
        )
 
    # Hyperparameters
    print("## Loading the hyperparameters...")
    hparams = load_hparams(hparams_path)
    print(f"   Hyperparameters: {hparams}")
    print(f"   Track: {'input-output' if track == 'io' else 'input-state-output'}")
 
    # Decide which arguments the user's train() accepts
    params = inspect.signature(train_module.train).parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    call_kwargs = {}
    if "hparams" in params or accepts_kwargs:
        call_kwargs["hparams"] = hparams
    elif hparams_path is not None:
        raise TrainingError(
            "A hyperparameter file was provided but train() has no 'hparams' argument. "
            "Use: def train(train_data, hparams): ..."
        )
    if "track" in params or accepts_kwargs:
        call_kwargs["track"] = track
    if "report" in params or accepts_kwargs:
        call_kwargs["report"] = _make_report(on_step or (lambda *_: None))
    else:
        print("   [note] train() has no 'report' argument: loss and progress will not be shown.")
 
    # Load dataset.....
    print("## Loading the training data...")
    data = H5TrajectoryDataset(
        h5_path=train_data_path,
        state_key='x',
        input_key='u',
        output_key='y',
    )
    if track == "io":
        data = _IOTrackView(data)
 
    try:
        # Train and receive model object
        print("### Executing the user's training protocol on the training data...")
        print("=" * 70)
        model = train_module.train(data, **call_kwargs)
 
    except Exception as e:
        raise TrainingError(
            f"Training failed:\n{e}"
        )
 
    return model