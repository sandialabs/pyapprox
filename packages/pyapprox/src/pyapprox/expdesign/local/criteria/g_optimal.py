"""
G-optimal design criterion.

G-optimal designs minimize the maximum prediction variance:
    J(w) = max_j phi_j^T @ Cov(w) @ phi_j

This is formulated as a minimax problem where each prediction point
contributes one objective value.
"""

from typing import Generic, Optional

from pyapprox.expdesign.local.criteria.steady_criterion import (
    SteadyDesignCriterion,
)
from pyapprox.expdesign.local.protocols.design_matrices import (
    DesignMatricesProtocol,
)
from pyapprox.linalg.backend_block_diagonal import BlockDiagonalFormat
from pyapprox.linalg.operators import LinearSolverProtocol
from pyapprox.util.backends.protocols import Array, Backend


class GOptimalCriterion(SteadyDesignCriterion[Array], Generic[Array]):
    """
    G-optimal design criterion.

    Minimizes the maximum prediction variance over prediction points.
    Returns a vector of prediction variances, one for each prediction point:
    the column forms of :math:`X = M_1^{-1} \\Phi^\\top`, unsummed.

    Parameters
    ----------
    design_matrices : DesignMatricesProtocol[Array]
        Supplies the per-point matrices M0_k and M1_k.
    pred_factors : Array
        Basis function values at prediction points. Shape: (npred_pts, ndesign_vars)
    bkd : Backend[Array]
        Computational backend.
    solver : LinearSolverProtocol, optional
        Factors the block-diagonal state Jacobian. Default:
        ``BlockDiagonalLU``.

    Notes
    -----
    The objective returns a vector of prediction variances:
        J_j(w) = phi_j^T @ Cov(w) @ phi_j

    for each prediction point j. This is used with a minimax optimizer
    to minimize max_j J_j(w).

    Unlike I-optimal which integrates/averages, G-optimal returns individual
    values for minimax optimization. Having several entries, it has no
    plain ``hvp`` method; its derivatives bundle carries the weighted
    Hessian-vector product ``whvp``.
    """

    def __init__(
        self,
        design_matrices: DesignMatricesProtocol[Array],
        pred_factors: Array,
        bkd: Backend[Array],
        solver: Optional[
            LinearSolverProtocol[Array, BlockDiagonalFormat[Array]]
        ] = None,
    ) -> None:
        self._pred_factors = pred_factors
        super().__init__(design_matrices, pred_factors.T, bkd, False, solver)


class GOptimalLeastSquaresCriterion(GOptimalCriterion[Array], Generic[Array]):
    """
    G-optimal criterion for least squares regression.

    Alias for GOptimalCriterion when used with LeastSquaresDesignMatrices.
    """

    pass
