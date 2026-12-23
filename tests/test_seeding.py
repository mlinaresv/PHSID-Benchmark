"""Random draws must be independent within a run and between datasets."""

from __future__ import annotations

import numpy as np

from phgen.generate import generate_dataset
from phgen.io.dataset_reader import DatasetReader


def _runs(path, seed, n_instances=60):
    generate_dataset({
        "system": "mass_spring_damper",
        "n_instances": n_instances,
        "seed": seed,
        "output_path": str(path),
        "t_span": [0.0, 0.1],
        "dt": 0.05,
        "param_spec": {
            "mass": {"type": "fixed", "value": 1.0},
            "stiffness": {"type": "fixed", "value": 5.0},
            "damping": {"type": "fixed", "value": 0.2},
        },
        "initial_state_spec": {
            "q": {"type": "uniform", "low": -1.0, "high": 1.0},
            "p": {"type": "fixed", "value": 0.0},
        },
        "control": {"type": "random_excitation", "amplitude": 1.0, "n_harmonics": 1},
    })
    with DatasetReader(path) as reader:
        return [reader.read_run(i) for i in reader.run_ids()]


def test_initial_state_and_input_are_not_correlated(tmp_path, monkeypatch):
    from phgen.control import policies

    freqs = []
    original = policies.RandomExcitation.__init__

    def spy(self, *args, **kwargs):
        original(self, *args, **kwargs)
        freqs.append(self._freqs[0, 0])

    monkeypatch.setattr(policies.RandomExcitation, "__init__", spy)
    runs = _runs(tmp_path / "a.h5", seed=42, n_instances=200)
    q0 = [r["x"][0, 0] for r in runs]
    assert abs(np.corrcoef(q0, freqs)[0, 1]) < 0.2


def test_neighbouring_seeds_share_nothing(tmp_path):
    a = _runs(tmp_path / "a.h5", seed=42)
    b = _runs(tmp_path / "b.h5", seed=43)
    assert not {r["u"].tobytes() for r in a} & {r["u"].tobytes() for r in b}
    assert not {r["x"][0].tobytes() for r in a} & {r["x"][0].tobytes() for r in b}


def test_same_seed_gives_same_data(tmp_path):
    a = _runs(tmp_path / "a.h5", seed=42, n_instances=5)
    b = _runs(tmp_path / "b.h5", seed=42, n_instances=5)
    for ra, rb in zip(a, b):
        assert np.array_equal(ra["u"], rb["u"]) and np.array_equal(ra["x"], rb["x"])
