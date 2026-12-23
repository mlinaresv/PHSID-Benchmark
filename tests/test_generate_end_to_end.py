from __future__ import annotations

import numpy as np

from phgen.generate import generate_dataset
from phgen.io.dataset_reader import DatasetReader


def test_end_to_end_generation(tmp_path):
    output_path = tmp_path / "msd.h5"
    config = {
        "system": "mass_spring_damper",
        "n_instances": 5,
        "seed": 0,
        "output_path": str(output_path),
        "t_span": [0.0, 2.0],
        "dt": 0.05,
        "param_spec": {
            "mass": {"type": "uniform", "low": 0.5, "high": 2.0},
            "stiffness": {"type": "uniform", "low": 1.0, "high": 5.0},
            "damping": {"type": "uniform", "low": 0.0, "high": 0.5},
        },
        "control": {"type": "random_excitation", "amplitude": 0.3, "n_harmonics": 3},
    }

    generate_dataset(config)

    with DatasetReader(output_path) as reader:
        assert reader.n_runs == 5
        manifest = reader.manifest()
        assert len(manifest) == 5
        assert all(row["success"] for row in manifest)

        run = reader.read_run(0)
        assert run["x"].shape[1] == 2  # q, p
        assert run["u"].shape[1] == 1
        assert np.max(np.abs(run["power_residual"])) < 1e-6
