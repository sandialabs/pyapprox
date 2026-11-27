"""Linear system solvers for fitting.

This module provides various solvers for finding coefficients
that minimize different objectives involving basis matrices.

.. note::
    This module may be renamed to ``regression`` in a future release
    to better describe its purpose and distinguish it from the exact
    Ax=b solvers in ``pyapprox.linalg.operators``.

Solver Categories
-----------------
Least Squares
    - LeastSquaresSolver: Standard least squares
    - RidgeRegressionSolver: L2 regularized (Tikhonov)
    - LinearlyConstrainedLstSqSolver: With equality constraints

Sparse
    - OMPSolver: Orthogonal Matching Pursuit
    - BasisPursuitSolver: L1 minimization
    - BasisPursuitDenoisingSolver: LASSO / L1 regularized

Quantile
    - QuantileRegressionSolver: Quantile regression via LP
    - ExpectileRegressionSolver: Expectile regression via IRLS
"""

# TODO: Consider renaming this module to 'regression' or affineregression
# to distinguish it from the exact Ax=b solvers in linalg.operators.

from pyapprox.optimization.linear.base import (
    LinearSystemSolver,
    SingleQoiSolverMixin,
)
from pyapprox.optimization.linear.least_squares import (
    LeastSquaresSolver,
    LinearlyConstrainedLstSqSolver,
    RidgeRegressionSolver,
)
from pyapprox.optimization.linear.quantile import (
    ExpectileRegressionSolver,
    QuantileRegressionSolver,
)
from pyapprox.optimization.linear.sparse import (
    BasisPursuitDenoisingSolver,
    BasisPursuitSolver,
    OMPSolver,
    OMPTerminationFlag,
)

__all__ = [
    # Base
    "LinearSystemSolver",
    "SingleQoiSolverMixin",
    # Least squares
    "LeastSquaresSolver",
    "RidgeRegressionSolver",
    "LinearlyConstrainedLstSqSolver",
    # Sparse
    "OMPSolver",
    "OMPTerminationFlag",
    "BasisPursuitSolver",
    "BasisPursuitDenoisingSolver",
    # Quantile
    "QuantileRegressionSolver",
    "ExpectileRegressionSolver",
]
