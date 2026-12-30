"""The GP-PHS submission must work with the runner, the evaluator and the app."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("gpytorch")

from benchmark_platform.test.evaluator import evaluate_model
from benchmark_platform.train.runner import (
    TrainingError, load_model, load_train_module, run_training, save_model,
)
from tests.test_evaluator import msd_data
from tests.test_training_progress import submit  # noqa: F401  (fixture)

FOLDER = Path(__file__).resolve().parent.parent / "benchmark_platform" / "examples" / "gp-phs"
SCRIPT = FOLDER / "train.py"
SHIPPED = yaml.safe_load((FOLDER / "hparams.yaml").read_text())
SMALL = {**SHIPPED, "num_points": 30, "steps": 12}
JR = torch.tensor([[0.3, 1.2], [-0.7, -0.4]], dtype=torch.float64)


@pytest.fixture(scope="module")
def data_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "mass_spring" / "train" / "data.h5"
    path.parent.mkdir(parents=True)
    msd_data(path, t_end=2.0)
    return path


def fit(data_path, tmp_path, track="ios", on_step=None, **changes):
    hparams = tmp_path / "hparams.yaml"
    hparams.write_text(yaml.safe_dump({**SMALL, **changes}))
    return run_training(SCRIPT, data_path, hparams, track, on_step)


@pytest.fixture(scope="module", params=["known B", "learned B"])
def model(request, data_path, tmp_path_factory):
    B = SHIPPED["B_known"] if request.param == "known B" else None
    fitted = fit(data_path, tmp_path_factory.mktemp("run"), B_known=B)
    fitted.B_known = B
    return fitted


def points(dtype=torch.float32):
    generator = torch.Generator().manual_seed(0)
    return [torch.randn(20, d, generator=generator, dtype=dtype) for d in (2, 1)]


def test_kernel_matches_autograd():
    module = load_train_module(SCRIPT)
    kernel = module.PHSKernel(JR, torch.ones(2, 2, dtype=torch.bool)).double()
    scale = torch.tensor([0.8, 1.7], dtype=torch.float64)
    kernel.lengthscale = scale
    x1, x2 = points(torch.float64)[0][:4], points(torch.float64)[0][4:9]

    def rbf(a, b):
        return torch.exp(-0.5 * (((a - b) / scale) ** 2).sum())

    K = kernel(x1, x2).to_dense().view(4, 3, 5, 3)
    for i, a in enumerate(x1):
        for j, b in enumerate(x2):
            grad_a, grad_b = torch.autograd.functional.jacobian(rbf, (a, b))
            mixed = torch.autograd.functional.hessian(rbf, (a, b))[0][1]
            expected = torch.zeros(3, 3, dtype=torch.float64)
            expected[0, 0] = rbf(a, b)
            expected[1:, 0], expected[0, 1:] = JR @ grad_a, JR @ grad_b
            expected[1:, 1:] = JR @ mixed @ JR.T
            torch.testing.assert_close(K[i, :, j], expected)
    torch.testing.assert_close(kernel(x1, diag=True), kernel(x1).to_dense().diagonal())


def test_saved_model_is_the_posterior_mean_of_the_gp():
    module = load_train_module(SCRIPT)
    x, u = points(torch.float64)
    xdot = torch.stack([x[:, 1], -5 * x[:, 0] - 0.25 * x[:, 1] + u[:, 0]], dim=-1)
    # A small function_noise and a constant mean, so that every term of the formula counts.
    gp, likelihood = module.build_gp(x, xdot, u, {**SMALL, "function_noise": 2.0})
    gp.mean_module.constant.data.fill_(0.7)
    model = module.GPPHS(2, 1, len(x), 0.01)
    model.set_posterior(gp, likelihood)

    gp.eval()
    new = x[:7] + 0.1
    mean = gp(new).mean
    torch.testing.assert_close(model.hamiltonian(new), mean[:, 0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(model.vector_field(new, 0 * u[:7]), mean[:, 1:], rtol=1e-6, atol=1e-6)


def test_reloaded_model_is_identical(model, tmp_path):
    save_model(model, tmp_path / "model.pth")
    reloaded = load_model(SCRIPT, tmp_path / "model.pth")
    x, u = points()
    for name in ("forward", "output"):
        a, b = getattr(model, name)(x, u), getattr(reloaded, name)(x, u)
        assert a.dtype == torch.float32 and torch.isfinite(a).all()
        assert torch.equal(a, b)
    assert torch.equal(model.hamiltonian(x), reloaded.hamiltonian(x))


def test_evaluator_gets_every_ios_metric(model, data_path):
    metrics = evaluate_model(model, data_path, track="ios", num_steps=50)["metrics"]
    assert all(v is not None and np.isfinite(v) for v in metrics.values()), metrics


def test_port_hamiltonian_structure(model):
    x, u = points(torch.float64)
    x.requires_grad_(True)
    grad = torch.autograd.grad(model.hamiltonian(x).sum(), x)[0]
    J, R, G = model.J(x), model.R(x), model.G(x)
    expected = torch.einsum("bij,bj->bi", J - R, grad) + torch.einsum("bij,bj->bi", G, u)
    torch.testing.assert_close(model.vector_field(x, u), expected)
    torch.testing.assert_close(model.output(x, u), torch.einsum("bij,bi->bj", G, grad))
    torch.testing.assert_close(J, -J.transpose(1, 2))
    torch.testing.assert_close(R, R.transpose(1, 2))
    if model.B_known is None:
        assert G[0].abs().min() > 0  # learned, from zero
    else:
        assert G[0].tolist() == model.B_known


def test_only_the_free_entries_of_JR_are_learned(model):
    initial, free = torch.tensor(SHIPPED["JR_initial"]).double(), torch.tensor(SHIPPED["JR_trainable"])
    torch.testing.assert_close(model.JR[~free], initial[~free], rtol=0, atol=1e-7)
    assert (model.JR[free] != initial[free]).all()


@pytest.mark.parametrize("B", [SHIPPED["B_known"], None])
def test_learns_the_mass_spring(data_path, tmp_path, B):
    model = fit(data_path, tmp_path, num_points=60, steps=200, B_known=B)
    torch.testing.assert_close(model.B, torch.tensor([[0.0], [1.0]]).double(), rtol=0, atol=0.02)
    assert -model.JR[1, 1].item() == pytest.approx(0.25, abs=0.03)
    assert evaluate_model(model, data_path, track="ios")["metrics"]["state_rmse"] < 0.02


def test_chosen_points_include_the_extremes():
    module = load_train_module(SCRIPT)
    x = torch.cat([0.01 * points(torch.float64)[0], torch.tensor([[5.0, 0.0], [0.0, -300.0]])])
    chosen = module.covering_points(x, 4, seed=0).tolist()
    assert len(set(chosen)) == 4 and {20, 21} <= set(chosen)


def test_every_step_is_reported(data_path, tmp_path):
    reports = []
    fit(data_path, tmp_path, on_step=lambda *args: reports.append(args))
    assert [(step, total) for _, step, total, _ in reports] == [(i, 12) for i in range(1, 13)]
    assert all(loss is not None and lr == SMALL["learning_rate"] for loss, _, _, lr in reports)


def test_training_is_repeatable_and_keeps_global_torch_state(data_path, tmp_path, model):
    torch.manual_seed(1)
    expected = torch.rand(3)
    torch.manual_seed(1)
    again = fit(data_path, tmp_path, B_known=model.B_known)
    assert torch.get_default_dtype() == torch.float32
    assert torch.equal(torch.rand(3), expected)
    x, u = points()
    torch.testing.assert_close(again(x, u), model(x, u))


@pytest.mark.parametrize("changes, message", [
    ({"track": "io"}, "input-state-output"),
    ({"epochs": 5}, "epochs"),
    ({"function_noise": "1e8"}, "function_noise"),
    ({"B_known": [[1.0]]}, "2 rows and 1 columns"),
    ({"JR_trainable": [[0, 0], [0, 1]]}, "true and false"),
    ({"num_points": 100000}, "num_points"),
])
def test_wrong_settings_are_explained(data_path, tmp_path, changes, message):
    with pytest.raises(TrainingError, match=message):
        fit(data_path, tmp_path, **changes)


def test_submission_runs_in_the_app(submit):
    _, _, status = submit(SCRIPT.read_bytes(), SMALL, "ios")
    assert status["status"] == "success", status["error"]
    assert len(status["steps"]) == SMALL["steps"]
