"""
Local OED solvers.

This module provides solvers for finding optimal experimental designs
by minimizing criteria subject to simplex constraints.

Classes
-------
LocalOEDSolverBase
    Base class with simplex constraint setup.
LocalOEDSolver
    For scalar criteria (D, A, C, I-optimal).
MinimaxLocalOEDSolver
    For G-optimal designs (minimax prediction variance).
AVaRLocalOEDSolver
    For R-optimal designs (risk-based AVaR).
"""

from .avar_solver import AVaRLocalOEDSolver
from .base import LocalOEDSolverBase
from .minimax_solver import MinimaxLocalOEDSolver
from .scalar_solver import LocalOEDSolver

__all__ = [
    "LocalOEDSolverBase",
    "LocalOEDSolver",
    "MinimaxLocalOEDSolver",
    "AVaRLocalOEDSolver",
]
