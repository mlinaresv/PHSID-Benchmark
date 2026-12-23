"""Structural tests every PortHamiltonianSystem subclass must satisfy.

Because the pH formalism guarantees dH/dt = u^T y - dH^T R dH, this residual
being ~0 at random states is a strong, generic correctness check that
requires no reference trajectory or analytical solution -- it just needs
J, R, G, H to be mutually consistent. Any new system added to
`phgen/systems/` is automatically covered here via SYSTEM_REGISTRY.
"""

from __future__ import annotations

import numpy as np
import pytest

import phgen  # noqa: F401  (registers all built-in systems)
from phgen.core.registry import SYSTEM_REGISTRY

# Minimal, physically valid parameter sets for each registered system, used
# only to instantiate a system for structural testing.
_TEST_PARAMS = {
    "mass_spring_damper": {"mass": 1.3, "stiffness": 4.0, "damping": 0.7},
    "pendulum": {"mass": 0.9, "length": 1.1, "gravity": 9.81, "damping": 0.2},
    "rlc_circuit": {"inductance": 0.5, "capacitance": 0.02, "resistance": 1.5},
}


@pytest.mark.parametrize("name", sorted(SYSTEM_REGISTRY.keys()))
def test_J_is_skew_symmetric(name):
    cls = SYSTEM_REGISTRY[name]
    system = cls(_TEST_PARAMS[name])
    x = system.default_initial_state()
    J = system.J(x)
    assert np.allclose(J, -J.T), f"{name}: J is not skew-symmetric"


@pytest.mark.parametrize("name", sorted(SYSTEM_REGISTRY.keys()))
def test_R_is_symmetric_positive_semidefinite(name):
    cls = SYSTEM_REGISTRY[name]
    system = cls(_TEST_PARAMS[name])
    x = system.default_initial_state()
    R = system.R(x)
    assert np.allclose(R, R.T), f"{name}: R is not symmetric"
    eigvals = np.linalg.eigvalsh(R)
    assert np.all(eigvals >= -1e-10), f"{name}: R is not positive semi-definite"


@pytest.mark.parametrize("name", sorted(SYSTEM_REGISTRY.keys()))
def test_power_balance_holds_at_random_states(name):
    cls = SYSTEM_REGISTRY[name]
    system = cls(_TEST_PARAMS[name])
    rng = np.random.default_rng(0)
    n = len(system.state_names)
    for _ in range(20):
        x = rng.uniform(-2, 2, size=n)
        residual = system.power_balance_residual(t=0.0, x=x)
        assert abs(residual) < 1e-8, f"{name}: power balance violated at x={x}"


@pytest.mark.parametrize("name", sorted(SYSTEM_REGISTRY.keys()))
def test_grad_hamiltonian_matches_finite_differences(name):
    cls = SYSTEM_REGISTRY[name]
    system = cls(_TEST_PARAMS[name])
    rng = np.random.default_rng(1)
    n = len(system.state_names)
    eps = 1e-6
    for _ in range(10):
        x = rng.uniform(-1, 1, size=n)
        analytic = system.grad_hamiltonian(x)
        numeric = np.zeros(n)
        for i in range(n):
            dx = np.zeros(n)
            dx[i] = eps
            numeric[i] = (
                system.hamiltonian(x + dx) - system.hamiltonian(x - dx)
            ) / (2 * eps)
        assert np.allclose(analytic, numeric, atol=1e-4), (
            f"{name}: closed-form grad_hamiltonian does not match finite "
            f"differences at x={x} (analytic={analytic}, numeric={numeric})"
        )
