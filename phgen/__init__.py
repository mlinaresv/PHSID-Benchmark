"""phgen: a modular data generator for port-Hamiltonian systems."""

__version__ = "0.1.0"

# Importing phgen.systems registers all built-in systems into
# phgen.core.registry.SYSTEM_REGISTRY, so `get_system_class("pendulum")`
# etc. works right after `import phgen`.
import phgen.systems  # noqa: E402,F401
from phgen.generate import generate_dataset  # noqa: E402

__all__ = ["generate_dataset", "__version__"]

