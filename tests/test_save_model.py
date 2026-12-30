"""The saved model contains its weights and nothing else."""

import torch

from benchmark_platform.train.runner import load_model, load_train_module, save_model

SCRIPT = """
import torch
from torch import nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(3))
        self.register_buffer("grid", torch.zeros(2, 3))
"""


def test_weights_that_are_views_do_not_save_the_tensor_behind_them(tmp_path):
    script, path = tmp_path / "train.py", tmp_path / "model.pth"
    script.write_text(SCRIPT)
    model = load_train_module(script).Model()
    batch = torch.rand(100_000, 3)
    model.weight.data = batch[5]
    model.grid = batch[:2]

    save_model(model, path)
    assert path.stat().st_size < 10_000
    reloaded = load_model(script, path)
    assert torch.equal(reloaded.weight, batch[5]) and torch.equal(reloaded.grid, batch[:2])
