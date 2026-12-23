"""Samples initial states x0 for a given system.

Same spec style as ParameterSampler but keyed by state name and returning
arrays ordered according to `system.state_names`, since the simulator needs
x0 as a plain vector.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from phgen.core.base import PortHamiltonianSystem

StateSpec = dict[str, dict[str, Any]]


class InitialStateSampler:
    def __init__(self, system: PortHamiltonianSystem, state_spec: StateSpec | None = None):
        """If state_spec is None, always returns system.default_initial_state()."""
        self.system = system
        self.state_spec = state_spec

    def sample(self, n: int, seed: int | np.random.SeedSequence | None = None) -> list[np.ndarray]:
        if self.state_spec is None:
            return [self.system.default_initial_state().copy() for _ in range(n)]

        rng = np.random.default_rng(seed)
        names = self.system.state_names
        missing = set(names) - set(self.state_spec)
        if missing:
            raise ValueError(f"state_spec is missing entries for: {missing}")

        x0_list = []
        for _ in range(n):
            x0 = np.zeros(len(names))
            for j, name in enumerate(names):
                spec = self.state_spec[name]
                if spec["type"] == "fixed":
                    x0[j] = spec["value"]
                elif spec["type"] == "uniform":
                    x0[j] = rng.uniform(spec["low"], spec["high"])
                else:
                    raise ValueError(f"Unsupported state spec type: {spec['type']}")
            x0_list.append(x0)
        return x0_list
