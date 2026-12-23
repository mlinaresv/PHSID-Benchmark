"""Series RLC circuit -- the electrical analogue of the mass-spring-damper.

State x = (q, phi): capacitor charge, inductor flux linkage.
H(x) = q^2 / (2*C) + phi^2 / (2*L)
J    = [[0, 1], [-1, 0]]
R    = [[0, 0], [0, R]]        (resistive dissipation on the flux/current port)
G    = [[0], [1]]              (external voltage source)

Structurally identical to MassSpringDamper (L <-> m, 1/C <-> k, R <-> c),
which is exactly the point: the *shape* of J, R, G is what defines the
system's port-Hamiltonian class, while H's parameters carry the physics.
"""

from __future__ import annotations

import numpy as np

from phgen.core.base import PortHamiltonianSystem
from phgen.core.registry import register_system


@register_system("rlc_circuit")
class RLCCircuit(PortHamiltonianSystem):
    state_names = ("q", "phi")
    input_names = ("V_source",)
    output_names = ("current",)

    required_params = ("inductance", "capacitance", "resistance")

    def _validate_params(self) -> None:
        for key in self.required_params:
            if key not in self.params:
                raise ValueError(f"RLCCircuit requires parameter '{key}'")
        if self.params["inductance"] <= 0 or self.params["capacitance"] <= 0:
            raise ValueError("inductance and capacitance must be > 0")
        if self.params["resistance"] < 0:
            raise ValueError("resistance must be >= 0")

    def hamiltonian(self, x: np.ndarray) -> float:
        q, phi = x
        L, C = self.params["inductance"], self.params["capacitance"]
        return q**2 / (2 * C) + phi**2 / (2 * L)

    def grad_hamiltonian(self, x: np.ndarray) -> np.ndarray:
        q, phi = x
        L, C = self.params["inductance"], self.params["capacitance"]
        return np.array([q / C, phi / L])

    def J(self, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [-1.0, 0.0]])

    def R(self, x: np.ndarray) -> np.ndarray:
        Rr = self.params["resistance"]
        return np.array([[0.0, 0.0], [0.0, Rr]])

    def G(self, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0], [1.0]])

    def default_initial_state(self) -> np.ndarray:
        return np.array([1.0, 0.0])
