"""Torch versions of the phgen systems, used to score a model with the true physics."""

from __future__ import annotations

import numpy as np
import torch

from phgen.core.registry import get_system_class


class TrueModel(torch.nn.Module):
    """One RK4 step of the true dynamics, with the input held over the step."""

    def __init__(self, system: str, params: dict, dt: float):
        super().__init__()
        self.system = system
        self.params = params
        self.dt = dt
        phys = get_system_class(system)(params)
        x = np.zeros(2)
        self.register_buffer("_J", torch.tensor(phys.J(x), dtype=torch.float32))
        self.register_buffer("_R", torch.tensor(phys.R(x), dtype=torch.float32))
        self.register_buffer("_G", torch.tensor(phys.G(x), dtype=torch.float32))

    def hamiltonian(self, x):
        a, b = x[..., 0], x[..., 1]
        p = self.params
        if self.system == "mass_spring_damper":
            return 0.5 * p["stiffness"] * a**2 + 0.5 * b**2 / p["mass"]
        if self.system == "pendulum":
            m, l, g = p["mass"], p["length"], p["gravity"]
            return b**2 / (2 * m * l**2) + m * g * l * (1 - torch.cos(a))
        return a**2 / (2 * p["capacitance"]) + b**2 / (2 * p["inductance"])

    def grad_h(self, x):
        a, b = x[..., 0], x[..., 1]
        p = self.params
        if self.system == "mass_spring_damper":
            return torch.stack([p["stiffness"] * a, b / p["mass"]], -1)
        if self.system == "pendulum":
            m, l, g = p["mass"], p["length"], p["gravity"]
            return torch.stack([m * g * l * torch.sin(a), b / (m * l**2)], -1)
        return torch.stack([a / p["capacitance"], b / p["inductance"]], -1)

    def R(self, x):
        return self._R.expand(x.shape[0], -1, -1)

    def G(self, x):
        return self._G.expand(x.shape[0], -1, -1)

    def output(self, x, u):
        return self.grad_h(x) @ self._G

    def _f(self, x, u):
        return self.grad_h(x) @ (self._J - self._R).T + u @ self._G.T

    def forward(self, x, u):
        dt = self.dt
        k1 = self._f(x, u)
        k2 = self._f(x + dt / 2 * k1, u)
        k3 = self._f(x + dt / 2 * k2, u)
        k4 = self._f(x + dt * k3, u)
        return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
