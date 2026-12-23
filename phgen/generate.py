"""Ties together sampling + simulation + storage into one call.

This is the only place that needs to know about *all* the pieces; everything
else (a new physical system, a new control policy, a new parameter
distribution) plugs into it without modification.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from phgen.core.registry import get_system_class
from phgen.control import policies as control_policies
from phgen.sampling.parameter_sampler import ParameterSampler
from phgen.sampling.initial_state_sampler import InitialStateSampler
from phgen.simulation.simulator import Simulator
from phgen.io.dataset_writer import DatasetWriter

logger = logging.getLogger(__name__)

_POLICY_REGISTRY = {
    "zero": control_policies.ZeroInput,
    "step": control_policies.StepInput,
    "sine": control_policies.SineInput,
    "random_excitation": control_policies.RandomExcitation,
}


def _build_control_policy(spec: dict[str, Any] | None, m: int, seed: int | np.random.SeedSequence | None):
    if not spec:
        return control_policies.ZeroInput(m=m)
    spec = dict(spec)
    policy_type = spec.pop("type")
    if policy_type not in _POLICY_REGISTRY:
        raise ValueError(
            f"Unknown control policy '{policy_type}'. "
            f"Available: {list(_POLICY_REGISTRY)}"
        )
    cls = _POLICY_REGISTRY[policy_type]
    if cls is control_policies.RandomExcitation and "seed" not in spec:
        spec["seed"] = seed
    return cls(m=m, **spec)


def generate_dataset(config: dict[str, Any]) -> str:
    """Generates a full dataset from a config dict and writes it to HDF5.

    See config/mass_spring_damper.yaml for a documented example of the
    expected schema. Returns the output path.
    """
    system_cls = get_system_class(config["system"])
    n_instances = config["n_instances"]
    seed = config.get("seed")
    output_path = config["output_path"]
    t_span = tuple(config["t_span"])
    dt = config["dt"]
    solver_kwargs = config.get("solver", {})

    param_sampler = ParameterSampler(config["param_spec"], method=config.get("sampling_method", "lhs"))
    param_samples = param_sampler.sample(n_instances, seed=seed)

    # Independent random streams for every run, and within a run for x0 and u.
    run_seeds = np.random.SeedSequence(seed).spawn(n_instances)

    n_success, n_fail = 0, 0
    with DatasetWriter(output_path, mode="w") as writer:
        for i, theta in enumerate(param_samples):
            state_seed, control_seed = run_seeds[i].spawn(2)

            system = system_cls(theta)
            m = system.input_dim(system.default_initial_state())
            system.control = _build_control_policy(config.get("control"), m, control_seed)

            state_sampler = InitialStateSampler(system, config.get("initial_state_spec"))
            x0 = state_sampler.sample(1, seed=state_seed)[0]

            sim = Simulator(system, t_span, dt, x0=x0, solver_kwargs=solver_kwargs)
            result = sim.run()

            if not result.success:
                n_fail += 1
                logger.warning("Run %d failed to integrate: %s", i, result.message)
            else:
                n_success += 1

            writer.write_run(result, run_id=i)

            if (i + 1) % max(1, n_instances // 10) == 0:
                logger.info("Generated %d/%d runs", i + 1, n_instances)

    logger.info(
        "Done: %d runs written to %s (%d succeeded, %d failed to integrate)",
        n_instances,
        output_path,
        n_success,
        n_fail,
    )
    return output_path
