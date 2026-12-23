"""Concrete physical port-Hamiltonian systems.

Importing this package registers every system defined below into
`phgen.core.registry.SYSTEM_REGISTRY`, so they become available by name in
config files (e.g. `system: mass_spring_damper`).
"""

from phgen.systems.mass_spring_damper import MassSpringDamper
from phgen.systems.pendulum import Pendulum
from phgen.systems.rlc_circuit import RLCCircuit

__all__ = ["MassSpringDamper", "Pendulum", "RLCCircuit"]
