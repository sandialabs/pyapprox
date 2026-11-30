"""
A-optimal design criterion.

A-optimal designs minimize the trace of the covariance matrix:
    J(w) = trace(Cov(w)) = trace(M1^{-1} @ M0 @ M1^{-1})

This is equivalent to sum_i e_i^T @ Cov @ e_i where e_i are unit vectors.
"""

from typing import Generic, Optional

from pyapprox.expdesign.local.criteria.steady_criterion import (
    ScalarSteadyDesignCriterion,
    require_design_matrices,
)
from pyapprox.expdesign.local.protocols.design_matrices import (
    DesignMatricesProtocol,
)
from pyapprox.linalg.backend_block_diagonal import BlockDiagonalFormat
from pyapprox.linalg.operators import LinearSolverProtocol
from pyapprox.util.backends.protocols import Array, Backend


class AOptimalCriterion(ScalarSteadyDesignCriterion[Array], Generic[Array]):
    """
    A-optimal design criterion.

    Minimizes the trace of the parameter covariance matrix: the summed
    column forms of :math:`X = M_1^{-1} I`.

    Parameters
    ----------
    design_matrices : DesignMatricesProtocol[Array]
        Supplies the per-point matrices M0_k and M1_k.
    bkd : Backend[Array]
        Computational backend.
    solver : LinearSolverProtocol, optional
        Factors the block-diagonal state Jacobian. Default:
        ``BlockDiagonalLU``.

    Notes
    -----
    The objective is:
        J(w) = trace(Cov(w))
             = trace(M1(w)^{-1} @ M0(w) @ M1(w)^{-1})
             = sum_i x_i(w)^T @ M0(w) @ x_i(w)

    where x_i(w) = M1(w)^{-1} @ e_i and e_i is the i-th unit vector.
    """

    def __init__(
        self,
        design_matrices: DesignMatricesProtocol[Array],
        bkd: Backend[Array],
        solver: Optional[
            LinearSolverProtocol[Array, BlockDiagonalFormat[Array]]
        ] = None,
    ) -> None:
        identity = bkd.eye(require_design_matrices(design_matrices).ndesign_vars())
        super().__init__(design_matrices, identity, bkd, solver)


class AOptimalLeastSquaresCriterion(AOptimalCriterion[Array], Generic[Array]):
    """
    A-optimal criterion for least squares regression.

    Alias for AOptimalCriterion when used with LeastSquaresDesignMatrices.
    """

    pass


class AOptimalQuantileCriterion(AOptimalCriterion[Array], Generic[Array]):
    """
    A-optimal criterion for quantile regression.

    Uses the same formula as AOptimalCriterion but with different
    design matrices (QuantileDesignMatrices).
    """

    pass
