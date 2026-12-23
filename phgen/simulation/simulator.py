"""Generic simulation driver.

This never needs to change per physical system: it only talks to a
PortHamiltonianSystem through `system.dynamics(t, x)`, which every subclass
gets for free from the base class once J, R, G, H are defined.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from phgen.core.base import PortHamiltonianSystem, PHSystemMetadata


@dataclass
class TrajectoryResult:
    """Everything about one simulated trajectory, ready to be persisted."""

    t: np.ndarray  # (T,)
    x: np.ndarray  # (T, n)      states
    x_dot: np.ndarray  # (T, n)      state derivatives
    u: np.ndarray  # (T, m)      inputs
    y: np.ndarray  # (T, m)      outputs
    dH: np.ndarray  # (T, n)      gradient of the Hamiltonian
    H: np.ndarray  # (T,)        Hamiltonian / total energy
    power_residual: np.ndarray  # (T,) power-balance residual (~0 if correct)
    metadata: PHSystemMetadata
    success: bool
    message: str = ""
    extra: dict = field(default_factory=dict)  # room for system-specific extras


class Simulator:
    def __init__(
        self,
        system: PortHamiltonianSystem,
        t_span: tuple[float, float],
        dt: float,
        x0: np.ndarray | None = None,
        solver_kwargs: dict | None = None,
    ):
        self.system = system
        self.t_span = t_span
        self.dt = dt
        self.x0 = np.asarray(x0 if x0 is not None else system.default_initial_state(), dtype=float)
        self.solver_kwargs = solver_kwargs or {}

    def run(self) -> TrajectoryResult:
        t0, t1 = self.t_span
        t_eval = np.arange(t0, t1 + self.dt / 2, self.dt)

        def rhs(t, x):
            return self.system.dynamics(t, x)["x_dot"]

        default_solver_kwargs = dict(method="RK45", rtol=1e-8, atol=1e-10)
        default_solver_kwargs.update(self.solver_kwargs)

        sol = solve_ivp(rhs, (t0, t1), self.x0, t_eval=t_eval, **default_solver_kwargs)

        n_t = len(sol.t)
        n = self.x0.shape[0]
        m = self.system.input_dim(self.x0)

        x_arr = sol.y.T  # (T, n)
        x_dot_arr = np.zeros((n_t, n))
        u_arr = np.zeros((n_t, m))
        y_arr = np.zeros((n_t, m))
        dH_arr = np.zeros((n_t, n))
        H_arr = np.zeros(n_t)
        residual_arr = np.zeros(n_t)

        for i, (t, x) in enumerate(zip(sol.t, x_arr)):
            d = self.system.dynamics(t, x)
            x_dot_arr[i] = d["x_dot"]
            u_arr[i] = d["u"]
            y_arr[i] = d["y"]
            dH_arr[i] = d["dH"]
            H_arr[i] = d["H"]
            dH_dt = d["dH"] @ d["x_dot"]
            supplied = d["u"] @ d["y"] - d["dH"] @ d["R"] @ d["dH"]
            residual_arr[i] = dH_dt - supplied

        return TrajectoryResult(
            t=sol.t,
            x=x_arr,
            x_dot=x_dot_arr,
            u=u_arr,
            y=y_arr,
            dH=dH_arr,
            H=H_arr,
            power_residual=residual_arr,
            metadata=self.system.metadata(),
            success=sol.success,
            message=sol.message,
        )
