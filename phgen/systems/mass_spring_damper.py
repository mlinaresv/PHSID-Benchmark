"""Mass-spring-damper: the canonical 1-DOF mechanical port-Hamiltonian system.

State x = (q, p): position, momentum.
H(x) = 0.5 * k * q^2 + 0.5 * p^2 / m        (potential + kinetic energy)
J    = [[0, 1], [-1, 0]]                     (canonical symplectic structure)
R    = [[0, 0], [0, c]]                      (viscous friction on momentum)
G    = [[0], [1]]                            (external force acts on momentum)
"""

from __future__ import annotations

import numpy as np

from phgen.core.base import PortHamiltonianSystem, SystemInfo
from phgen.core.registry import register_system


@register_system("mass_spring_damper")
class MassSpringDamper(PortHamiltonianSystem):
    state_names = ("q", "p")
    input_names = ("F_ext",)
    output_names = ("v",)  # velocity, the power-conjugate output to F_ext

    required_params = ("mass", "stiffness", "damping")

    info = SystemInfo(
        title="Mass-spring-damper",
        description=(
            "A mass attached to a linear spring and a viscous damper, pushed by an external "
            "force. It is a linear system: without input, it oscillates and settles at rest."
        ),
        states={
            "q": ("q", "position"),
            "p": ("p", "momentum"),
        },
        inputs={
            "F_ext": ("F", "external force"),
        },
        outputs={
            "v": ("v", "velocity"),
        },
        symbols={
            "mass": ("m", "mass"),
            "stiffness": ("k", "spring stiffness"),
            "damping": ("c", "damping coefficient"),
        },
        hamiltonian=(
            "<mi>H</mi><mo>(</mo><mi>q</mi><mo>,</mo><mi>p</mi><mo>)</mo><mo>=</mo>"
            "<mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mi>k</mi><msup><mi>q</mi><mn>2</mn></msup>"
            "<mo>+</mo><mfrac><mrow><msup><mi>p</mi><mn>2</mn></msup></mrow><mrow><mn>2</mn><mi>m</mi></mrow></mfrac>"
        ),
        J=[["0", "1"], ["-1", "0"]],
        R=[["0", "0"], ["0", "c"]],
        G=[["0"], ["1"]],
    )

    def _validate_params(self) -> None:
        for key in self.required_params:
            if key not in self.params:
                raise ValueError(f"MassSpringDamper requires parameter '{key}'")
        if self.params["mass"] <= 0:
            raise ValueError("mass must be > 0")
        if self.params["stiffness"] < 0:
            raise ValueError("stiffness must be >= 0")
        if self.params["damping"] < 0:
            raise ValueError("damping must be >= 0")

    def hamiltonian(self, x: np.ndarray) -> float:
        q, p = x
        m, k = self.params["mass"], self.params["stiffness"]
        return 0.5 * k * q**2 + 0.5 * p**2 / m

    def grad_hamiltonian(self, x: np.ndarray) -> np.ndarray:
        q, p = x
        m, k = self.params["mass"], self.params["stiffness"]
        return np.array([k * q, p / m])

    def J(self, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [-1.0, 0.0]])

    def R(self, x: np.ndarray) -> np.ndarray:
        c = self.params["damping"]
        return np.array([[0.0, 0.0], [0.0, c]])

    def G(self, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0], [1.0]])

    def default_initial_state(self) -> np.ndarray:
        # small displacement at rest, in units consistent with the params
        return np.array([1.0, 0.0])
