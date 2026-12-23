"""Control policies: callables u(t, x) -> np.ndarray, injected into a system.

Usage:
    system = MassSpringDamper(params)
    system.control = RandomExcitation(m=1, amplitude=0.5, seed=0)
    ...

Keeping policies as separate injectable objects (rather than methods on the
system subclass) means the excitation signal used to generate data varies
independently of the physical system being simulated.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ControlPolicy(ABC):
    """Base class for input signals u(t, x)."""

    @abstractmethod
    def __call__(self, t: float, x: np.ndarray) -> np.ndarray: ...


class ZeroInput(ControlPolicy):
    """No external input; the system evolves autonomously (dissipates to equilibrium)."""

    def __init__(self, m: int):
        self.m = m

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.zeros(self.m)


class StepInput(ControlPolicy):
    """u(t) = amplitude for t >= t_on, else 0. Good for step-response data."""

    def __init__(self, m: int, amplitude: float | np.ndarray, t_on: float = 0.0):
        self.m = m
        self.amplitude = np.broadcast_to(np.asarray(amplitude, dtype=float), (m,))
        self.t_on = t_on

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        return self.amplitude.copy() if t >= self.t_on else np.zeros(self.m)


class SineInput(ControlPolicy):
    """u(t) = amplitude * sin(2*pi*freq*t + phase). Good for frequency-response data."""

    def __init__(
        self,
        m: int,
        amplitude: float | np.ndarray = 1.0,
        freq: float | np.ndarray = 1.0,
        phase: float | np.ndarray = 0.0,
    ):
        self.m = m
        self.amplitude = np.broadcast_to(np.asarray(amplitude, dtype=float), (m,))
        self.freq = np.broadcast_to(np.asarray(freq, dtype=float), (m,))
        self.phase = np.broadcast_to(np.asarray(phase, dtype=float), (m,))

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        return self.amplitude * np.sin(2 * np.pi * self.freq * t + self.phase)


class RandomExcitation(ControlPolicy):
    """Smooth, band-limited random signal: a random sum of a few sinusoids.

    Cheap to evaluate at any t (needed since adaptive ODE solvers query the
    RHS at arbitrary, non-uniform times) while still producing a rich,
    varied input signal -- useful for covering a wide region of state space
    when generating training data.
    """

    def __init__(
        self,
        m: int,
        amplitude: float = 1.0,
        n_harmonics: int = 5,
        max_freq: float = 2.0,
        seed: int | None = None,
    ):
        rng = np.random.default_rng(seed)
        self.m = m
        self.amplitude = amplitude
        # shape (m, n_harmonics)
        self._freqs = rng.uniform(0.05, max_freq, size=(m, n_harmonics))
        self._phases = rng.uniform(0, 2 * np.pi, size=(m, n_harmonics))
        self._weights = rng.uniform(0.2, 1.0, size=(m, n_harmonics))
        self._weights /= self._weights.sum(axis=1, keepdims=True)

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        signal = np.sum(
            self._weights * np.sin(2 * np.pi * self._freqs * t + self._phases), axis=1
        )
        return self.amplitude * signal


class RandomMultisineInput(ControlPolicy):
    """Random-phase multisine excitation.

    u_i(t) = sum_{k=1}^N a * sin(2*pi*k*f0*t + phi_i^k)

    Each input channel has independently sampled random phases
    phi_i^k ~ Uniform(0, 2*pi).

    Default parameters reproduce the excitation described in the paper:
        f0 = 0.1 Hz
        N = 40
    """

    def __init__(
        self,
        m: int,
        amplitude: float = 1.0,
        f0: float = 0.1,
        n_harmonics: int = 40,
        seed: int | None = None,
    ):
        self.m = m
        self.amplitude = amplitude
        self.f0 = f0
        self.n_harmonics = n_harmonics

        rng = np.random.default_rng(seed)

        # Frequencies: f0, 2*f0, ..., N*f0
        self._freqs = f0 * np.arange(1, n_harmonics + 1)

        # Independent random phase phi_i^k for every input/channel
        # Shape: (m, n_harmonics)
        self._phases = rng.uniform(
            0.0,
            2.0 * np.pi,
            size=(m, n_harmonics),
        )

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        # Shape: (m, n_harmonics)
        phases = (
            2.0 * np.pi * self._freqs[None, :] * t
            + self._phases
        )

        # Sum over k -> one value per input channel i
        return self.amplitude * np.sum(
            np.sin(phases),
            axis=1,
        )
