"""Abstract interface every physical port-Hamiltonian system must implement.

A port-Hamiltonian system is fully specified by

    x_dot = (J(x) - R(x)) @ dH(x) + G(x) @ u(t, x)
    y     = G(x).T @ dH(x)

where H is the (scalar) Hamiltonian (total stored energy), J is skew-symmetric
(interconnection), R is symmetric positive semi-definite (dissipation), and
G maps inputs into the state space (ports).

Everything generic (assembling x_dot/y, checking structural properties,
running the simulation) lives in the core package and never needs to change.
Everything system-specific lives in a small subclass that only fills in
`hamiltonian`, `grad_hamiltonian`, `J`, `R`, `G`, and optionally `control`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PHSystemMetadata:
    """Free-form bookkeeping about a system instance, saved alongside data."""

    name: str
    state_names: list[str]
    input_names: list[str]
    output_names: list[str]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SystemInfo:
    """Readable description of a system, shown in the "Data" section of the app.

    `J`, `R` and `G` are written with the symbols of `symbols`; an entry is "0",
    "1" or a symbol, optionally with a leading "-".
    """

    title: str
    description: str
    #: Component name -> (symbol, meaning), in the order of `state_names`, etc.
    states: dict[str, tuple[str, str]]
    inputs: dict[str, tuple[str, str]]
    outputs: dict[str, tuple[str, str]]
    #: Parameter name -> (symbol, meaning).
    symbols: dict[str, tuple[str, str]]
    #: H(x) as the content of a MathML <math> element.
    hamiltonian: str
    J: list[list[str]]
    R: list[list[str]]
    G: list[list[str]]


class PortHamiltonianSystem(ABC):
    """Abstract base class for a physical port-Hamiltonian system.

    Subclasses represent *one instance* of a system, i.e. one fixed choice of
    physical parameters (mass, stiffness, resistance, ...). Generating many
    instances just means constructing many objects of the same subclass with
    different `params`.
    """

    #: Human readable name, overridden by subclasses.
    name: str = "generic_port_hamiltonian_system"
    #: Names of state / input / output components, overridden by subclasses.
    state_names: tuple[str, ...] = ()
    input_names: tuple[str, ...] = ()
    output_names: tuple[str, ...] = ()
    #: Optional description for people, overridden by subclasses.
    info: SystemInfo | None = None

    def __init__(self, params: dict[str, Any]):
        self.params = dict(params)
        self._validate_params()

    # ------------------------------------------------------------------
    # Methods that MUST be particularized by a concrete physical system
    # ------------------------------------------------------------------
    @abstractmethod
    def hamiltonian(self, x: np.ndarray) -> float:
        """Scalar total energy H(x)."""

    @abstractmethod
    def grad_hamiltonian(self, x: np.ndarray) -> np.ndarray:
        """Closed-form gradient dH/dx, shape (n,)."""

    @abstractmethod
    def J(self, x: np.ndarray) -> np.ndarray:
        """Skew-symmetric interconnection matrix, shape (n, n)."""

    @abstractmethod
    def R(self, x: np.ndarray) -> np.ndarray:
        """Symmetric positive semi-definite dissipation matrix, shape (n, n)."""

    @abstractmethod
    def G(self, x: np.ndarray) -> np.ndarray:
        """Input matrix, shape (n, m)."""

    # ------------------------------------------------------------------
    # Methods that MAY be overridden (sensible defaults provided)
    # ------------------------------------------------------------------
    def control(self, t: float, x: np.ndarray) -> np.ndarray:
        """Input signal u(t, x). Default: zero input (autonomous system).

        In practice this is usually overwritten by injecting a callable
        policy object (see `phgen.control.policies`) rather than subclassing.
        """
        m = self.G(x).shape[1]
        return np.zeros(m)

    def state_dim(self) -> int:
        return len(self.state_names) if self.state_names else self.grad_hamiltonian(
            np.zeros(self._infer_state_dim())
        ).shape[0]

    def input_dim(self, x: np.ndarray | None = None) -> int:
        if x is None:
            x = np.zeros(self.state_dim())
        return self.G(x).shape[1]

    def default_initial_state(self) -> np.ndarray:
        """Fallback x0 if none is supplied. Override for physically sensible defaults."""
        return np.zeros(self.state_dim())

    def _validate_params(self) -> None:
        """Optional hook: raise ValueError on physically invalid parameters
        (negative mass, negative capacitance, etc). No-op by default.
        """
        return None

    def _infer_state_dim(self) -> int:
        raise NotImplementedError(
            "state_names must be set by the subclass, or state_dim() overridden."
        )

    # ------------------------------------------------------------------
    # Generic machinery -- identical for every system, do not override
    # ------------------------------------------------------------------
    def dynamics(self, t: float, x: np.ndarray) -> dict[str, np.ndarray]:
        """Evaluate everything of interest at a single (t, x) point.

        Returns a dict with x_dot, u, y, dH, H, and the structural matrices,
        so the simulator can log the full physical picture without having
        to know anything about the specific system.
        """
        x = np.asarray(x, dtype=float)
        dH = self.grad_hamiltonian(x)
        J = self.J(x)
        R = self.R(x)
        G = self.G(x)
        u = np.asarray(self.control(t, x), dtype=float).reshape(-1)

        x_dot = (J - R) @ dH + G @ u
        y = G.T @ dH
        H = self.hamiltonian(x)

        return {
            "x_dot": x_dot,
            "u": u,
            "y": y,
            "dH": dH,
            "H": np.asarray(H, dtype=float).reshape(()),
            "J": J,
            "R": R,
            "G": G,
        }

    def power_balance_residual(self, t: float, x: np.ndarray) -> float:
        """dH/dt - (u^T y - dH^T R dH) ; should be ~0 for a correct implementation.

        Useful as a sanity check / unit test for every new system: the
        dissipation inequality dH/dt <= u^T y must hold, with equality up to
        R's contribution.
        """
        d = self.dynamics(t, x)
        dH_dt = d["dH"] @ d["x_dot"]
        supplied = d["u"] @ d["y"] - d["dH"] @ d["R"] @ d["dH"]
        return float(dH_dt - supplied)

    def metadata(self) -> PHSystemMetadata:
        return PHSystemMetadata(
            name=self.name,
            state_names=list(self.state_names),
            input_names=list(self.input_names),
            output_names=list(self.output_names),
            params=dict(self.params),
        )
