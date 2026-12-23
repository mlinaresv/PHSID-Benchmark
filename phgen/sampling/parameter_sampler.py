"""Samples the "natural parameters" theta of a system (mass, stiffness, ...).

A parameter spec is a dict of the form:

    {
        "mass":      {"type": "uniform",    "low": 0.5, "high": 2.0},
        "stiffness": {"type": "loguniform", "low": 1.0, "high": 100.0},
        "damping":   {"type": "choice",     "values": [0.0, 0.1, 0.5]},
        "gravity":   {"type": "fixed",      "value": 9.81},
    }

Continuous parameters (uniform / loguniform) are jointly drawn with a Latin
Hypercube for good coverage of the parameter space; choice/fixed parameters
are drawn independently on top.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from scipy.stats import qmc

    _HAS_QMC = True
except ImportError:  # pragma: no cover
    _HAS_QMC = False


ParamSpec = dict[str, dict[str, Any]]


class ParameterSampler:
    def __init__(self, param_spec: ParamSpec, method: str = "lhs"):
        self.param_spec = param_spec
        self.method = method

        self._continuous = {
            name: spec
            for name, spec in param_spec.items()
            if spec["type"] in ("uniform", "loguniform")
        }
        self._discrete = {
            name: spec for name, spec in param_spec.items() if spec["type"] == "choice"
        }
        self._fixed = {
            name: spec for name, spec in param_spec.items() if spec["type"] == "fixed"
        }

        unknown = set(param_spec) - set(self._continuous) - set(self._discrete) - set(
            self._fixed
        )
        if unknown:
            raise ValueError(f"Unknown parameter spec type(s) for: {unknown}")

    def sample(self, n: int, seed: int | None = None) -> list[dict[str, float]]:
        rng = np.random.default_rng(seed)
        samples: list[dict[str, float]] = [dict() for _ in range(n)]

        if self._continuous:
            unit_cube = self._sample_unit_cube(n, rng)
            names = list(self._continuous.keys())
            for j, name in enumerate(names):
                spec = self._continuous[name]
                col = unit_cube[:, j]
                values = self._transform(col, spec)
                for i in range(n):
                    samples[i][name] = float(values[i])

        for name, spec in self._discrete.items():
            choices = spec["values"]
            idx = rng.integers(0, len(choices), size=n)
            for i in range(n):
                samples[i][name] = choices[idx[i]]

        for name, spec in self._fixed.items():
            for i in range(n):
                samples[i][name] = spec["value"]

        return samples

    # ------------------------------------------------------------------
    def _sample_unit_cube(self, n: int, rng: np.random.Generator) -> np.ndarray:
        d = len(self._continuous)
        if self.method == "lhs" and _HAS_QMC:
            sampler = qmc.LatinHypercube(d=d, seed=rng)
            return sampler.random(n=n)
        # fallback: plain uniform i.i.d. sampling in the unit cube
        return rng.random(size=(n, d))

    @staticmethod
    def _transform(col: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
        low, high = spec["low"], spec["high"]
        if spec["type"] == "uniform":
            return low + col * (high - low)
        if spec["type"] == "loguniform":
            log_low, log_high = np.log(low), np.log(high)
            return np.exp(log_low + col * (log_high - log_low))
        raise ValueError(f"Unsupported continuous spec type: {spec['type']}")
