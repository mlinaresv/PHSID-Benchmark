from __future__ import annotations

import numpy as np

from phgen.sampling.parameter_sampler import ParameterSampler


def test_uniform_bounds_respected():
    spec = {"a": {"type": "uniform", "low": 1.0, "high": 3.0}}
    sampler = ParameterSampler(spec)
    samples = sampler.sample(50, seed=0)
    values = np.array([s["a"] for s in samples])
    assert values.min() >= 1.0
    assert values.max() <= 3.0


def test_loguniform_bounds_respected():
    spec = {"a": {"type": "loguniform", "low": 1e-2, "high": 1e2}}
    sampler = ParameterSampler(spec)
    samples = sampler.sample(50, seed=0)
    values = np.array([s["a"] for s in samples])
    assert values.min() >= 1e-2
    assert values.max() <= 1e2


def test_fixed_and_choice():
    spec = {
        "a": {"type": "fixed", "value": 42.0},
        "b": {"type": "choice", "values": [0.0, 1.0, 2.0]},
    }
    sampler = ParameterSampler(spec)
    samples = sampler.sample(30, seed=0)
    assert all(s["a"] == 42.0 for s in samples)
    assert all(s["b"] in (0.0, 1.0, 2.0) for s in samples)


def test_reproducible_with_seed():
    spec = {"a": {"type": "uniform", "low": 0.0, "high": 1.0}}
    sampler = ParameterSampler(spec)
    s1 = sampler.sample(20, seed=123)
    s2 = sampler.sample(20, seed=123)
    assert [s["a"] for s in s1] == [s["a"] for s in s2]
