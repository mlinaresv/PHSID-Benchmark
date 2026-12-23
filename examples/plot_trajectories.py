#!/usr/bin/env python
"""Plots a handful of trajectories from a generated dataset.

Usage:
    python examples/plot_trajectories.py data/mass_spring/train/data.h5
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt

from phgen.io.dataset_reader import DatasetReader


def main(path: str, n_runs_to_plot: int = 5) -> None:
    with DatasetReader(path) as reader:
        run_ids = reader.run_ids()[:n_runs_to_plot]
        runs = [reader.read_run(rid) for rid in run_ids]

    state_names = runs[0]["state_names"]
    n_states = len(state_names)

    fig, axes = plt.subplots(n_states + 2, 1, figsize=(8, 2.5 * (n_states + 2)), sharex=True)

    for run in runs:
        label = ", ".join(f"{k}={v:.2f}" for k, v in run["params"].items())
        for i, name in enumerate(state_names):
            axes[i].plot(run["t"], run["x"][:, i], label=label, alpha=0.8)
            axes[i].set_ylabel(name)
        axes[n_states].plot(run["t"], run["H"], alpha=0.8)
        axes[n_states + 1].plot(run["t"], run["power_residual"], alpha=0.8)

    axes[n_states].set_ylabel("H(x)  (energy)")
    axes[n_states + 1].set_ylabel("power residual\n(~0 if correct)")
    axes[-1].set_xlabel("t")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"{runs[0]['system_name']}: {len(runs)} sampled instances")
    fig.tight_layout()

    out_path = path.rsplit(".", 1)[0] + "_trajectories.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/mass_spring/train/data.h5"
    main(path)
