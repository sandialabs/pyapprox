"""
I-optimal design criterion.

I-optimal designs minimize the integrated prediction variance:
    J(w) = integral phi(x)^T @ Cov(w) @ phi(x) dP(x)
         = trace(Cov(w) @ B)

where B = integral phi(x) @ phi(x)^T dP(x) is the integrated basis matrix.
"""

from typing import Generic, Optional

from pyapprox.expdesign.local.criteria.steady_criterion import (
    ScalarSteadyDesignCriterion,
)
from pyapprox.expdesign.local.protocols.design_matrices import (
    DesignMatricesProtocol,
)
from pyapprox.linalg.backend_block_diagonal import BlockDiagonalFormat
from pyapprox.linalg.operators import LinearSolverProtocol
from pyapprox.util.backends.protocols import Array, Backend


def _cholesky_of_prediction_matrix(
    pred_factors: Array, pred_weights: Array, bkd: Backend[Array]
) -> Array:
    """The Cholesky factor L of B = pred_factors^T diag(pred_weights)
    pred_factors."""
    weighted_factors = bkd.reshape(pred_weights, (-1, 1)) * pred_factors
    return bkd.cholesky(pred_factors.T @ weighted_factors)


class IOptimalCriterion(ScalarSteadyDesignCriterion[Array], Generic[Array]):
    """
    I-optimal design criterion.

    Minimizes the integrated prediction variance over a prediction domain.
    The integral is represented by prediction factors and optional weights;
    the value is the summed column forms of :math:`X = M_1^{-1} L`.

    Parameters
    ----------
    design_matrices : DesignMatricesProtocol[Array]
        Supplies the per-point matrices M0_k and M1_k.
    pred_factors : Array
        Basis function values at prediction points. Shape: (npred_pts, ndesign_vars)
    bkd : Backend[Array]
        Computational backend.
    pred_weights : Array, optional
        Weights for prediction points. Shape: (npred_pts,)
        If None, uses uniform weights 1/npred_pts.
    solver : LinearSolverProtocol, optional
        Factors the block-diagonal state Jacobian. Default:
        ``BlockDiagonalLU``.

    Notes
    -----
    The objective is:
        J(w) = trace(Cov(w) @ B)
             = trace(M1^{-1} @ M0 @ M1^{-1} @ B)

    where B = sum_j w_j * phi_j @ phi_j^T (integrated prediction matrix).

    This can be written as sum over Cholesky factors:
        J(w) = sum_i L_i^T @ M1^{-1} @ M0 @ M1^{-1} @ L_i

    where B = L @ L^T is the Cholesky decomposition.
    """

    def __init__(
        self,
        design_matrices: DesignMatricesProtocol[Array],
        pred_factors: Array,
        bkd: Backend[Array],
        pred_weights: Optional[Array] = None,
        solver: Optional[
            LinearSolverProtocol[Array, BlockDiagonalFormat[Array]]
        ] = None,
    ) -> None:
        npred_pts = pred_factors.shape[0]
        if pred_weights is None:
            pred_weights = bkd.full((npred_pts,), 1.0 / npred_pts)
        self._pred_factors = pred_factors
        self._pred_weights = pred_weights
        cholesky = _cholesky_of_prediction_matrix(pred_factors, pred_weights, bkd)
        super().__init__(design_matrices, cholesky, bkd, solver)


class IOptimalLeastSquaresCriterion(IOptimalCriterion[Array], Generic[Array]):
    """
    I-optimal criterion for least squares regression.

    Alias for IOptimalCriterion when used with LeastSquaresDesignMatrices.
    """

    pass
