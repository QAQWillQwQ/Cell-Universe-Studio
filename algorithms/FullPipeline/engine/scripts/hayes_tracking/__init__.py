"""Image proposals and spatially compatible assignment for Hayes tracking."""
from .proposals import extra_seeds
from .assignment import solve_assignment

__all__ = ["extra_seeds", "solve_assignment"]
