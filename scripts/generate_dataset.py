#!/usr/bin/env python
"""CLI: generate HDF5 datasets of port-Hamiltonian trajectories from a YAML config.

If the config has `splits`, one file is written per split (e.g. train and test).

For the datasets of the benchmark, use `phs-benchmark data` instead.

Usage:
    python scripts/generate_dataset.py --config phgen/configs/mass_spring_damper.yaml
    python scripts/generate_dataset.py --config phgen/configs/pendulum.yaml --n-instances 50
"""

from __future__ import annotations

import argparse
import logging

import yaml

from phgen.generate import generate_dataset, split_jobs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="Path to a YAML dataset-generation config."
    )
    parser.add_argument(
        "--n-instances", type=int, default=None, help="Override the number of runs (of every split)."
    )
    parser.add_argument(
        "--output-path", type=str, default=None, help="Override config's output_path."
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Override config's seed."
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Enable INFO-level logging."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.output_path is not None:
        config["output_path"] = args.output_path
    if args.seed is not None:
        config["seed"] = args.seed

    try:
        jobs = split_jobs(config, args.n_instances)
    except ValueError as exc:
        raise SystemExit(str(exc))

    for job in jobs.values():
        output_path = generate_dataset(job)
        print(f"Dataset written to: {output_path}")


if __name__ == "__main__":
    main()
