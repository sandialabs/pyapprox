"""
C-optimal design criterion.

C-optimal designs minimize the variance of a linear combination of parameters:
    J(w) = c^T @ Cov(w) @ c = c^T @ M1^{-1} @ M0 @ M1^{-1} @ c

This is equivalent to x^T @ M0 @ x where M1 @ x = c.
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


class COptimalCriterion(ScalarSteadyDesignCriterion[Array], Generic[Array]):
    """
    C-optimal design criterion.

    Minimizes the variance of a linear combination c^T @ theta, where
    theta are the regression parameters: the column form of
    :math:`x = M_1^{-1} c`, with adjoint gradients and Hessian-vector
    products.

    Parameters
    ----------
    design_matrices : DesignMatricesProtocol[Array]
        Supplies the per-point matrices M0_k and M1_k.
    vec : Array
        Linear combination vector. Shape: (ndesign_vars,)
    bkd : Backend[Array]
        Computational backend.
    solver : LinearSolverProtocol, optional
        Factors the block-diagonal state Jacobian. Default:
        ``BlockDiagonalLU``.

    Notes
    -----
    The objective is:
        J(w) = c^T @ Cov(w) @ c
             = c^T @ M1(w)^{-1} @ M0(w) @ M1(w)^{-1} @ c
             = x(w)^T @ M0(w) @ x(w)

    where x(w) = M1(w)^{-1} @ c.

    Raises
    ------
    ValueError
        If ``vec`` does not have shape ``(ndesign_vars,)``.
    """

    def __init__(
        self,
        design_matrices: DesignMatricesProtocol[Array],
        vec: Array,
        bkd: Backend[Array],
        solver: Optional[
            LinearSolverProtocol[Array, BlockDiagonalFormat[Array]]
        ] = None,
    ) -> None:
        nvars = require_design_matrices(design_matrices).ndesign_vars()
        if tuple(vec.shape) != (nvars,):
            raise ValueError(f"vec must have shape ({nvars},), got {tuple(vec.shape)}")
        self._vec = vec
        super().__init__(design_matrices, bkd.reshape(vec, (nvars, 1)), bkd, solver)


class COptimalLeastSquaresCriterion(COptimalCriterion[Array], Generic[Array]):
    """
    C-optimal criterion for least squares regression.

    Alias for COptimalCriterion when used with LeastSquaresDesignMatrices.
    """

    pass


class COptimalQuantileCriterion(COptimalCriterion[Array], Generic[Array]):
    """
    C-optimal criterion for quantile regression.

    Uses the same formula as COptimalCriterion but with different
    design matrices (QuantileDesignMatrices).
    """

    pass
