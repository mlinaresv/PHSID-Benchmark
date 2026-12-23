"""A tiny registry mapping string names -> PortHamiltonianSystem subclasses.

This lets config (YAML) files drive dataset generation by name, e.g.

    system: mass_spring_damper

instead of importing Python classes directly.
"""

from __future__ import annotations

from typing import Type

from phgen.core.base import PortHamiltonianSystem

SYSTEM_REGISTRY: dict[str, Type[PortHamiltonianSystem]] = {}


def register_system(name: str):
    """Class decorator: @register_system("mass_spring_damper")"""

    def _decorator(cls: Type[PortHamiltonianSystem]):
        if name in SYSTEM_REGISTRY:
            raise ValueError(f"System '{name}' is already registered.")
        SYSTEM_REGISTRY[name] = cls
        cls.name = name
        return cls

    return _decorator


def get_system_class(name: str) -> Type[PortHamiltonianSystem]:
    try:
        return SYSTEM_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(SYSTEM_REGISTRY)) or "<none registered>"
        raise KeyError(
            f"Unknown system '{name}'. Available systems: {available}"
        ) from exc
