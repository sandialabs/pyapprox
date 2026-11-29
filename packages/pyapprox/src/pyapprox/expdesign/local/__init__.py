"""
Local optimal experimental design module.

This module provides functionality for computing locally optimal experimental
designs for linear regression models. Local OED criteria include:

- D-optimal: Minimize log det of covariance matrix
- A-optimal: Minimize trace of covariance matrix
- C-optimal: Minimize variance of linear combination
- I-optimal: Minimize integrated prediction variance
- G-optimal: Minimize maximum prediction variance
- R-optimal: Minimize risk-based (AVaR) prediction variance

Example
-------
Basic D-optimal design:

    >>> from pyapprox.expdesign.local import (
    ...     DOptimalCriterion,
    ...     LeastSquaresDesignMatrices,
    ...     ScipyLocalOEDSolver,
    ... )
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> import numpy as np
    >>>
    >>> bkd = NumpyBkd()
    >>> # Design factors: basis function values at design points
    >>> # Shape: (ndesign_pts, ndesign_vars)
    >>> design_factors = bkd.asarray([[1, -1], [1, 0], [1, 1]])
    >>>
    >>> # Create design matrices
    >>> design_matrices = LeastSquaresDesignMatrices(design_factors, bkd)
    >>>
    >>> # Create criterion
    >>> criterion = DOptimalCriterion(design_matrices, bkd)
    >>>
    >>> # Create solver and find optimal design
    >>> solver = ScipyLocalOEDSolver(criterion, bkd)
    >>> optimal_weights = solver.construct()
"""

# Each name from its leaf module, never through a sub-package init.
from .criteria.a_optimal import (
    AOptimalCriterion,
    AOptimalLeastSquaresCriterion,
    AOptimalQuantileCriterion,
)
from .criteria.base import LocalOEDCriterionBase
from .criteria.c_optimal import (
    COptimalCriterion,
    COptimalLeastSquaresCriterion,
    COptimalQuantileCriterion,
)
from .criteria.d_optimal import (
    DOptimalCriterion,
    DOptimalLeastSquaresCriterion,
    DOptimalQuantileCriterion,
)
from .criteria.g_optimal import GOptimalCriterion, GOptimalLeastSquaresCriterion
from .criteria.i_optimal import IOptimalCriterion, IOptimalLeastSquaresCriterion
from .criteria.r_optimal import ROptimalCriterion, ROptimalLeastSquaresCriterion
from .design_matrices.base import DesignMatricesBase
from .design_matrices.least_squares import LeastSquaresDesignMatrices
from .design_matrices.quantile import QuantileDesignMatrices
from .protocols.criterion import LocalOEDCriterionProtocol
from .protocols.design_matrices import DesignMatricesProtocol
from .protocols.solver import (
    LocalOEDSolverProtocol,
    OEDOptimizationResultProtocol,
    OEDOptimizerProtocol,
)
from .solver.avar_solver import AVaRLocalOEDSolver
from .solver.base import LocalOEDSolverBase
from .solver.minimax_solver import MinimaxLocalOEDSolver
from .solver.scipy_solver import ScipyLocalOEDSolver

__all__ = [
    # Protocols
    "LocalOEDCriterionProtocol",
    "DesignMatricesProtocol",
    "OEDOptimizationResultProtocol",
    "OEDOptimizerProtocol",
    "LocalOEDSolverProtocol",
    # Design matrices
    "DesignMatricesBase",
    "LeastSquaresDesignMatrices",
    "QuantileDesignMatrices",
    # Criteria base
    "LocalOEDCriterionBase",
    # D-optimal
    "DOptimalCriterion",
    "DOptimalLeastSquaresCriterion",
    "DOptimalQuantileCriterion",
    # C-optimal
    "COptimalCriterion",
    "COptimalLeastSquaresCriterion",
    "COptimalQuantileCriterion",
    # A-optimal
    "AOptimalCriterion",
    "AOptimalLeastSquaresCriterion",
    "AOptimalQuantileCriterion",
    # I-optimal
    "IOptimalCriterion",
    "IOptimalLeastSquaresCriterion",
    # G-optimal (minimax)
    "GOptimalCriterion",
    "GOptimalLeastSquaresCriterion",
    # R-optimal (AVaR)
    "ROptimalCriterion",
    "ROptimalLeastSquaresCriterion",
    # Solvers
    "LocalOEDSolverBase",
    "ScipyLocalOEDSolver",
    "MinimaxLocalOEDSolver",
    "AVaRLocalOEDSolver",
]
