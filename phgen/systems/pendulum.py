"""Damped, actuated pendulum -- a nonlinear port-Hamiltonian system.

State x = (theta, p): angle, angular momentum.
H(x) = p^2 / (2 * m * l^2) + m * g * l * (1 - cos(theta))
J    = [[0, 1], [-1, 0]]
R    = [[0, 0], [0, b]]        (viscous friction on the angular momentum)
G    = [[0], [1]]              (external torque)

This illustrates that nonlinearity in H only affects `hamiltonian` /
`grad_hamiltonian`; the rest of the pipeline is untouched.
"""

from __future__ import annotations

import numpy as np

from phgen.core.base import PortHamiltonianSystem
from phgen.core.registry import register_system


@register_system("pendulum")
class Pendulum(PortHamiltonianSystem):
    state_names = ("theta", "p")
    input_names = ("tau_ext",)
    output_names = ("theta_dot",)

    required_params = ("mass", "length", "gravity", "damping")

    def _validate_params(self) -> None:
        for key in self.required_params:
            if key not in self.params:
                raise ValueError(f"Pendulum requires parameter '{key}'")
        if self.params["mass"] <= 0 or self.params["length"] <= 0:
            raise ValueError("mass and length must be > 0")
        if self.params["damping"] < 0:
            raise ValueError("damping must be >= 0")

    def hamiltonian(self, x: np.ndarray) -> float:
        theta, p = x
        m, l, g = self.params["mass"], self.params["length"], self.params["gravity"]
        return p**2 / (2 * m * l**2) + m * g * l * (1 - np.cos(theta))

    def grad_hamiltonian(self, x: np.ndarray) -> np.ndarray:
        theta, p = x
        m, l, g = self.params["mass"], self.params["length"], self.params["gravity"]
        dH_dtheta = m * g * l * np.sin(theta)
        dH_dp = p / (m * l**2)
        return np.array([dH_dtheta, dH_dp])

    def J(self, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [-1.0, 0.0]])

    def R(self, x: np.ndarray) -> np.ndarray:
        b = self.params["damping"]
        return np.array([[0.0, 0.0], [0.0, b]])

    def G(self, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0], [1.0]])

    def default_initial_state(self) -> np.ndarray:
        return np.array([np.pi / 4, 0.0])
