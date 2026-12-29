"""Evaluator tests. Most score a model that has the true physics, so the right answer is known."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from scipy.linalg import expm

from benchmark_platform.test.evaluator import evaluate_model
from phgen.generate import generate_dataset
from phgen.io.dataset_reader import DatasetReader
from tests.true_model import TrueModel

ROOT = Path(__file__).resolve().parent.parent
MSD_PARAMS = {"mass": 1.0, "stiffness": 5.0, "damping": 0.25}
RANDOM_INPUT = {"type": "random_excitation", "amplitude": 0.5, "n_harmonics": 4, "max_freq": 1.5}


def msd_data(path, control=RANDOM_INPUT, dt=0.01, t_end=5.0):
    return generate_dataset({
        "system": "mass_spring_damper",
        "n_instances": 3,
        "seed": 0,
        "output_path": str(path),
        "t_span": [0.0, t_end],
        "dt": dt,
        "param_spec": {k: {"type": "fixed", "value": v} for k, v in MSD_PARAMS.items()},
        "initial_state_spec": {
            "q": {"type": "uniform", "low": -1.0, "high": 1.0},
            "p": {"type": "uniform", "low": -1.0, "high": 1.0},
        },
        "control": control,
    })


def config_data(name, path, n_instances=4):
    """A small dataset from one of the shipped configs, and the parameters of its first run."""
    config = yaml.safe_load((ROOT / "phgen" / "configs" / f"{name}.yaml").read_text())
    config.update(n_instances=n_instances, output_path=str(path))
    generate_dataset(config)
    with DatasetReader(path) as reader:
        return config, reader.read_run(0)["params"]


def score(model, path, track="ios", **kwargs):
    return evaluate_model(model, path, track=track, **kwargs)["metrics"]


@pytest.fixture
def msd(tmp_path):
    return msd_data(tmp_path / "msd.h5")


# ---------------------------------------------------------------- 1.3
class AutogradModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([5.0, 1.0]))
        self.graph_inputs = 0

    def _grad(self, x):
        if x.requires_grad:
            self.graph_inputs += 1
        x = x.detach().requires_grad_(True) if not x.requires_grad else x
        return torch.autograd.grad((0.5 * self.w * x**2).sum(), x, create_graph=True)[0]

    def forward(self, x, u):
        g = self._grad(x)
        return x + 0.01 * torch.stack([g[:, 1], -g[:, 0] - 0.25 * g[:, 1] + u[:, 0]], -1)

    def output(self, x, u):
        return self._grad(x)[:, 1:]


def test_autograd_inside_forward_and_output(msd):
    model = AutogradModel()
    metrics = score(model, msd)
    assert np.isfinite(metrics["state_rmse"]) and np.isfinite(metrics["sim_rmse"])
    # No step receives a state attached to the previous step's graph, so
    # memory does not grow with the rollout length.
    assert model.graph_inputs == 0


# ---------------------------------------------------------------- 1.4
def test_io_track_accepts_other_latent_size(msd):
    class Latent(torch.nn.Module):
        state_dim = 4

        def forward(self, x, u):
            return 0.9 * x + u

        def output(self, x, u):
            return x[:, :1]

    metrics = score(Latent(), msd, track="io")
    assert metrics["state_rmse"] is None
    assert np.isfinite(metrics["sim_rmse"])


# ---------------------------------------------------------------- 2.1
@pytest.mark.parametrize("name", ["mass_spring_damper", "pendulum", "rlc_circuit"])
def test_true_model_fits_whole_config_dataset(name, tmp_path):
    config, params = config_data(name, tmp_path / "data.h5", n_instances=8)
    model = TrueModel(name, params, config["dt"])
    with DatasetReader(tmp_path / "data.h5") as reader:
        scale = np.std(np.concatenate([reader.read_run(i)["x"] for i in reader.run_ids()]))
    assert score(model, tmp_path / "data.h5")["state_rmse"] < 0.02 * scale


# ---------------------------------------------------------------- 2.2
class ObserverModel(TrueModel):
    """Fits the state at the start of the window to y, then runs it to the window's last sample."""

    def initial_state(self, u, y):
        A = (self(torch.eye(2), torch.zeros(2, 1))).T.double()
        b = self(torch.zeros(1, 2), torch.ones(1, 1)).T.double()
        C = torch.tensor([[0.0, 1.0 / self.params["mass"]]]).double()
        u, y = u.double(), y.double()
        W = u.shape[1]
        rows, forced = [], []
        Ak, xf = torch.eye(2).double(), torch.zeros(u.shape[0], 2).double()
        for k in range(W):
            rows.append(C @ Ak)
            forced.append(xf @ C.T)
            if k < W - 1:
                xf = xf @ A.T + u[:, k] @ b.T
                Ak = A @ Ak
        rhs = (y - torch.stack(forced, 1))[:, :, 0].T
        x_first = torch.linalg.lstsq(torch.cat(rows), rhs).solution.T
        return (x_first @ Ak.T + xf).float()


def test_true_model_with_observer_on_io_track(msd):
    model = ObserverModel("mass_spring_damper", MSD_PARAMS, 0.01)
    assert score(model, msd, track="io")["sim_rmse"] < 5e-3


# ---------------------------------------------------------------- 2.3
def test_rollout_uses_the_input_of_the_same_step(tmp_path):
    dt = 0.01
    path = msd_data(tmp_path / "step.h5", {"type": "step", "amplitude": 1.0, "t_on": 0.5}, dt)
    m, k, c = MSD_PARAMS.values()
    M = expm(np.array([[0, 1 / m, 0], [-k, -c / m, 1], [0, 0, 0]]) * dt)

    class ExactDiscrete(torch.nn.Module):
        def forward(self, x, u):
            step = torch.cat([x, u], 1).double() @ torch.tensor(M[:2]).T
            return step.float()

    assert score(ExactDiscrete(), path)["state_rmse"] < 1e-5


def test_output_is_scored_with_the_input_of_its_own_sample(tmp_path):
    """y_{k+1} is compared with output(x_{k+1}, u_{k+1})."""
    path = msd_data(tmp_path / "step.h5", {"type": "step", "amplitude": 1.0, "t_on": 0.5})
    seen = []

    class Recorder(TrueModel):
        def output(self, x, u):
            seen.append(u.clone())
            return super().output(x, u)

    evaluate_model(Recorder("mass_spring_damper", MSD_PARAMS, 0.01), path, track="ios")
    with DatasetReader(path) as reader:
        u = np.concatenate([reader.read_run(i)["u"][1:] for i in reader.run_ids()])
    assert np.array_equal(seen[0].numpy(), u.astype(np.float32))


# ---------------------------------------------------------------- 2.4
def test_power_balance_residual_converges_faster_than_first_order(tmp_path):
    pbr = {}
    for dt in (0.04, 0.02):
        path = msd_data(tmp_path / f"{dt}.h5", dt=dt)
        pbr[dt] = score(TrueModel("mass_spring_damper", MSD_PARAMS, dt), path)["power_balance_residual"]
    assert pbr[0.02] < 1e-3
    assert pbr[0.04] / pbr[0.02] > 3


# ---------------------------------------------------------------- 2.5
class NonPassive(TrueModel):
    def output(self, x, u):
        return -super().output(x, u)


def test_non_passive_model_is_detected_on_the_pendulum(tmp_path):
    config, params = config_data("pendulum", tmp_path / "data.h5")
    model = NonPassive("pendulum", params, config["dt"])
    assert score(model, tmp_path / "data.h5")["passivity_violation"] > 0.1


def test_passivity_is_null_without_input(tmp_path):
    path = msd_data(tmp_path / "zero.h5", {"type": "zero"})
    model = NonPassive("mass_spring_damper", MSD_PARAMS, 0.01)
    assert score(model, path)["passivity_violation"] is None


# ---------------------------------------------------------------- 2.7
def test_hamiltonian_constant_is_not_penalised(msd):
    class Shifted(TrueModel):
        def hamiltonian(self, x):
            return super().hamiltonian(x) + 5.0

    args = ("mass_spring_damper", MSD_PARAMS, 0.01)
    plain = score(TrueModel(*args), msd)["hamiltonian_error"]
    shifted = score(Shifted(*args), msd)["hamiltonian_error"]
    assert shifted == pytest.approx(plain, abs=1e-5)
    assert shifted < 0.05


# ---------------------------------------------------------------- 2.10
def _reject(constant):
    raise ValueError(f"not valid JSON: {constant}")


def test_diverged_run_is_saved_as_strict_json(msd, tmp_path):
    class Diverging(TrueModel):
        def forward(self, x, u):
            return x * 10

    args = ("mass_spring_damper", MSD_PARAMS, 0.01)
    results_file = tmp_path / "evaluation_results.json"
    # A row written before the fix must not block later runs.
    results_file.write_text('{"run_1": {"metrics": {"state_rmse": Infinity}}}')
    evaluate_model(Diverging(*args), msd, output_dir=tmp_path)
    evaluate_model(TrueModel(*args), msd, output_dir=tmp_path)

    results = json.loads(results_file.read_text(), parse_constant=_reject)
    assert results["run_1"]["metrics"]["state_rmse"] is None
    assert results["run_2"]["diverged"] is True
    assert results["run_2"]["metrics"]["state_rmse"] is None
    assert results["run_3"]["diverged"] is False
