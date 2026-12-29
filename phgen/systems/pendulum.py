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

from phgen.core.base import PortHamiltonianSystem, SystemInfo
from phgen.core.registry import register_system


@register_system("pendulum")
class Pendulum(PortHamiltonianSystem):
    state_names = ("theta", "p")
    input_names = ("tau_ext",)
    output_names = ("theta_dot",)

    required_params = ("mass", "length", "gravity", "damping")

    info = SystemInfo(
        title="Damped pendulum",
        description=(
            "A pendulum with viscous friction, driven by an external torque. The gravity term "
            "makes it nonlinear: the period depends on the amplitude of the swing."
        ),
        states={
            "theta": ("θ", "angle from the downward vertical"),
            "p": ("p", "angular momentum"),
        },
        inputs={
            "tau_ext": ("τ", "external torque"),
        },
        outputs={
            "theta_dot": ("ω", "angular velocity"),
        },
        symbols={
            "mass": ("m", "mass"),
            "length": ("l", "length"),
            "gravity": ("g", "gravitational acceleration"),
            "damping": ("b", "friction coefficient"),
        },
        hamiltonian=(
            "<mi>H</mi><mo>(</mo><mi>θ</mi><mo>,</mo><mi>p</mi><mo>)</mo><mo>=</mo>"
            "<mfrac><mrow><msup><mi>p</mi><mn>2</mn></msup></mrow><mrow><mn>2</mn><mi>m</mi><msup><mi>l</mi><mn>2</mn></msup></mrow></mfrac>"
            "<mo>+</mo><mi>m</mi><mi>g</mi><mi>l</mi><mo>(</mo><mn>1</mn><mo>−</mo><mi>cos</mi><mi>θ</mi><mo>)</mo>"
        ),
        J=[["0", "1"], ["-1", "0"]],
        R=[["0", "0"], ["0", "b"]],
        G=[["0"], ["1"]],
    )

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
